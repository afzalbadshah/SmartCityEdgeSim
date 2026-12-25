import numpy as np

import config.config as cfg
from scheduler.common.common_action import (
    ACTION_MEC,
    ACTION_MEC_COLLAB,
    ACTION_UAV_BS,
)
from scheduler.common.common_servers import server_utilization


class CommonReward:
    """
    Target-driven, outcome-only reward (multi-objective, option B).

    The reward states WHAT we want per traffic class and lets every model
    discover HOW to achieve it -- it contains no hand-authored tier ladder,
    no skip penalty, no rank/alignment bonus and no forced-choice term. The
    signal is a per-class weighted average of realized physical OUTCOMES:

      - delay_score          : latency margin vs the class SLA deadline
      - device_battery_score : device battery preserved (less depletion)
      - server_battery_score : UAV/server battery preserved
      - compute_score        : server headroom obtained (throughput proxy)
      - cost_pen             : monetary/tariff cost (subtracted)
      - mobility_pen         : task cannot finish before the device leaves
                               coverage (subtracted)

    Per-class emphasis comes solely from ``objective_weights`` in
    config.PRIORITY_PROFILES (URLLC -> delay/mobility, mMTC -> device
    battery, eMBB -> compute), so the tier ranking is an OUTPUT the agent
    learns, never an input. Realized delivery failure and infeasible
    (masked) actions are the only hard penalties.
    """

    # Reward magnitude. The weighted objective is bounded to [-1, 1]; scaling
    # to [-REWARD_SCALE, REWARD_SCALE] keeps the reward logs on the familiar
    # [-10, 10] range and makes the failure floor the unique worst outcome.
    REWARD_SCALE = 10.0
    INVALID_PENALTY = 4.0

    @staticmethod
    def _device_battery_ratio(task):
        capacity = float(getattr(task, "battery_capacity_j", 0.0) or 0.0)
        if capacity <= 0.0:
            return 1.0
        remaining = float(getattr(task, "battery_remaining_j", 0.0) or 0.0)
        return max(0.0, min(1.0, remaining / capacity))

    @staticmethod
    def _weight(profile, name, default):
        weights = profile.get("objective_weights", {}) or {}
        return float(weights.get(name, default))

    @staticmethod
    def _resource_availability(util_percent):
        # 50% resource step: a tier under half its capacity reads as FULLY
        # available (full weight); past 50% its usable headroom decays linearly
        # to 0 at 100%. Applied uniformly to every tier (including LOCAL, whose
        # utilization is the device's own load for this task). Effect: a busy
        # MEC (>50%) stops looking attractive so the agent escalates to a
        # still-free Metro/Cloud, and a big task on a small device reads as
        # saturated -- all learned, none masked.
        u = max(0.0, float(util_percent))
        if u <= 50.0:
            return 1.0
        return max(0.0, (100.0 - u) / 50.0)

    @staticmethod
    def _compute_score(action, context, future_util):
        # How well the chosen tier serves this task's COMPUTE need, from two
        # observable signals provided by common_state (no physics here):
        #   availability -- the 50% congestion step on projected utilization
        #                   (a tier past 50% used reads as low-resource);
        #   resource_fit -- absolute free capacity vs task demand (a tiny device
        #                   is scarce for a large eMBB task even when idle).
        # Their product means a tier scores high only if it is BOTH uncongested
        # AND actually big enough -> eMBB avoids LOCAL and a busy MEC on its own.
        availability = CommonReward._resource_availability(future_util)
        resource_fit = float((context.get("resource_fit", {}) or {}).get(action, 1.0))
        return max(0.0, min(1.0, availability * resource_fit))

    def explain(self, action, task, context, mask=None):
        action = int(action)
        priority = int(getattr(task, "priority", 2) or 2)
        profile = (getattr(cfg, "PRIORITY_PROFILES", {}) or {}).get(priority, {})
        deadline_ms = float(context.get("deadline_ms", profile.get("deadline_ms", 300.0)) or 300.0)
        delay = float(context.get("total_delay", {}).get(action, deadline_ms * 2.0))
        cost = float(context.get("cost", {}).get(action, 0.0))
        energy = float(context.get("energy", {}).get(action, 0.0))
        future_util_map = context.get("future_util", {}) or {}
        future_util = float(future_util_map.get(action, 100.0))
        energy_breakdown = (context.get("energy_breakdown", {}) or {}).get(action, {}) or {}
        device_energy = float(energy_breakdown.get("device_battery_energy_j", 0.0) or 0.0)
        if device_energy <= 0.0:
            device_energy = (
                float(energy_breakdown.get("device_tx_energy_j", 0.0) or 0.0)
                + float(energy_breakdown.get("device_rx_energy_j", 0.0) or 0.0)
                + float(energy_breakdown.get("device_local_compute_energy_j", 0.0) or 0.0)
                + float(energy_breakdown.get("device_propulsion_energy_j", 0.0) or 0.0)
            )
        server_battery_ratio = float((context.get("server_battery_ratio", {}) or {}).get(action, 1.0))
        projected_server_battery_ratio = float((context.get("projected_server_battery_ratio", {}) or {}).get(action, server_battery_ratio))
        device_battery_ratio = self._device_battery_ratio(task)

        # Mobility: a shared-infra action whose completion would land after the
        # device has already left coverage is a realized handover failure.
        dwell_ms = float(getattr(task, "remaining_dwell_time_ms", 0.0) or 0.0)
        mobility_pen = 0.0
        if dwell_ms > 0.0 and action in (ACTION_MEC, ACTION_MEC_COLLAB, ACTION_UAV_BS):
            mobility_pen = 1.0 if delay > dwell_ms else 0.0

        # ---- Realized outcome scores (the targets) ----
        deadline_pen = float(np.clip(delay / max(deadline_ms, 1.0), 0.0, 4.0))
        deadline_success = 1.0 if delay <= deadline_ms else 0.0
        delay_score = float(np.clip(1.0 - (delay / max(deadline_ms, 1.0)), -1.0, 1.0))
        util_reward = float(np.clip((100.0 - future_util) / 100.0, 0.0, 1.0))
        cost_pen = float(np.clip(cost / 10.0, 0.0, 3.0))
        energy_pen = float(np.clip(energy / 20.0, 0.0, 3.0))
        # Sensitivity raised (0.00005 -> 0.00001 constant, lower floor) so that a
        # heavy on-device COMPUTE draw registers as real battery drain instead of
        # rounding to ~0 against the full battery. This lets the battery-weighted
        # mMTC objective actually feel (and learn to avoid) local computation.
        # NOTE: full local-vs-offload separation also depends on the energy model
        # reporting local compute > tx energy (Codex's accounting); this only
        # makes the reward sensitive to whatever the model reports.
        battery_norm = max(0.05, float(getattr(task, "battery_capacity_j", 0.0) or 0.0) * 0.00001)
        device_energy_pen = float(np.clip(device_energy / battery_norm, 0.0, 3.0))
        device_battery_score = float(np.clip(device_battery_ratio - (device_energy_pen / 3.0), -1.0, 1.0))
        server_battery_pen = max(0.0, float(getattr(cfg, "UAV_BS_MIN_BATTERY_RATIO", 0.25)) - projected_server_battery_ratio) * 4.0
        server_battery_score = float(np.clip(projected_server_battery_ratio - (server_battery_pen / 4.0), -1.0, 1.0))
        compute_score = self._compute_score(action, context, future_util)
        invalid_pen = self.INVALID_PENALTY if mask is not None and (action >= len(mask) or int(mask[action]) == 0) else 0.0

        # ---- Per-class objective weights (multi-objective; no forcing term) ----
        delay_weight = self._weight(profile, "delay", float(profile.get("deadline_weight", 1.0)))
        device_battery_weight = self._weight(profile, "device_battery", float(profile.get("energy_weight", 0.5)))
        server_battery_weight = self._weight(profile, "server_battery", 0.5)
        compute_weight = self._weight(profile, "compute", 1.0)
        cost_weight = self._weight(profile, "cost", float(profile.get("cost_weight", 0.5)))
        mobility_weight = self._weight(profile, "mobility", 1.0)

        # Weighted AVERAGE of the outcomes -> bounded objective in [-1, 1]
        # regardless of the individual weight magnitudes, so a large per-class
        # weight (e.g. mMTC device_battery=4.0) sets emphasis, not scale.
        weight_sum = (
            abs(delay_weight) + abs(device_battery_weight) + abs(server_battery_weight)
            + abs(compute_weight) + abs(cost_weight) + abs(mobility_weight)
        )
        objective = (
            delay_weight * delay_score
            + device_battery_weight * device_battery_score
            + server_battery_weight * server_battery_score
            + compute_weight * compute_score
            - cost_weight * cost_pen
            - mobility_weight * mobility_pen
        ) / max(weight_sum, 1e-6)
        objective = float(np.clip(objective, -1.0, 1.0))

        reward = self.REWARD_SCALE * objective - invalid_pen
        clipped_reward = float(np.clip(reward, -self.REWARD_SCALE, self.REWARD_SCALE))
        execution_failed = bool(context.get("execution_failed", False))
        if execution_failed:
            # Realized delivery failure (dropped/expired before completion) is
            # the terminal worst outcome and takes the clip floor.
            reward = min(float(reward), -self.REWARD_SCALE)
            clipped_reward = -self.REWARD_SCALE

        return {
            "reward": clipped_reward,
            "raw_reward": float(reward),
            # Forcing-era diagnostics retained as neutral values so the CSV
            # schema and downstream readers stay stable; they no longer feed
            # the reward.
            "case_base": 0.0,
            "skip_violation": False,
            "alignment": 0.0,
            "avoid_pen": 0.0,
            "cloud_pen": 0.0,
            "local_bonus": 0.0,
            "local_pen": 0.0,
            "mec_reservation_pen": 0.0,
            "embb_compute_fit": 0.0,
            "class_policy_bonus": 0.0,
            # Live outcome diagnostics
            "objective": objective,
            "deadline_pen": float(deadline_pen),
            "deadline_success": float(deadline_success),
            "delay_score": float(delay_score),
            "util_reward": float(util_reward),
            "cost_pen": float(cost_pen),
            "energy_pen": float(energy_pen),
            "device_energy_pen": float(device_energy_pen),
            "device_battery_score": float(device_battery_score),
            "server_battery_pen": float(server_battery_pen),
            "server_battery_score": float(server_battery_score),
            "compute_score": float(compute_score),
            "invalid_pen": float(invalid_pen),
            "execution_failed": execution_failed,
            "mobility_pen": float(mobility_pen),
            "deadline_weight": float(delay_weight),
            "cost_weight": float(cost_weight),
            "energy_weight": float(device_battery_weight),
            "device_battery_weight": float(device_battery_weight),
            "server_battery_weight": float(server_battery_weight),
            "compute_weight": float(compute_weight),
            "mobility_weight": float(mobility_weight),
            "policy_weight": 0.0,
            "delay_ms": delay,
            "deadline_ms": deadline_ms,
            "cost": cost,
            "energy": energy,
            "device_energy": device_energy,
            "communication_energy_j": float(energy_breakdown.get("communication_energy_j", 0.0) or 0.0),
            "device_propulsion_energy_j": float(energy_breakdown.get("device_propulsion_energy_j", 0.0) or 0.0),
            "server_hover_energy_j": float(energy_breakdown.get("server_hover_energy_j", 0.0) or 0.0),
            "future_util": future_util,
            "device_battery_ratio": device_battery_ratio,
            "server_battery_ratio": server_battery_ratio,
            "projected_server_battery_ratio": projected_server_battery_ratio,
        }

    def compute(self, action, task, context, mask=None):
        return self.explain(action, task, context, mask=mask)["reward"]
