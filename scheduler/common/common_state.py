"""Build scheduler observations (the RL state) from OBSERVABLE quantities only.

This module deliberately contains NO physics formulas. Delay, energy and cost are
calculated once, in the matrix (``metrics/`` + ``network/`` via
``core/task_execution``), and the realized results are written back into the
decision context after the chosen action executes. The reward reads those
realized values. Here we only:

  * read observable signals off the task/server objects (utilization, free
    capacity, battery, distance, demand);
  * decide which actions are STRUCTURALLY possible (server exists, device has
    onboard compute, a declared route reaches the tier);
  * assemble the fixed-width feature vector for the policies.

How to extend: add an OBSERVABLE feature in one place and keep the fixed state
schema expected by saved policies. Never add a delay/energy/cost formula here --
put it in its metrics module and let the matrix compute it.
"""

import math

import numpy as np

import config.config as cfg
from scheduler.common.common_action import (
    ACTION_CLOUD,
    ACTION_LABELS,
    ACTION_LOCAL,
    ACTION_MEC,
    ACTION_METRO,
    ACTION_UAV_BS,
    label_to_action,
)
from scheduler.common.common_servers import action_server, projected_utilization, server_utilization


# Named layout of the state vector built below: a task/mobility prefix followed
# by one block of ACTION_FEATURES per action. Read positions through
# action_feature_index() so consumers cannot drift from the builder.
TASK_FEATURE_COUNT = 22
ACTION_FEATURES = (
    "feasible",
    "future_util",
    "congestion",
    "headroom",
    "resource_fit",
    "tier_capacity",
    "server_battery",
    "server_battery_low",
    "tier_enabled",
    "is_local",
)


def action_feature_index(action, name):
    """Return the state position of one named per-action feature."""
    return TASK_FEATURE_COUNT + len(ACTION_FEATURES) * int(action) + ACTION_FEATURES.index(name)


class CommonStateBuilder:
    def __init__(self, state_dim=None):
        self.state_dim = int(state_dim or getattr(cfg, "STATE_DIM", 32))
        self.action_dim = len(ACTION_LABELS)
        self.train_mode = False
        # {source_node_id: set(reachable destination_node_id)} from the deployed
        # topology's declared routes. When set, compute actions are gated to
        # tiers the packet engine can actually route to from the device's radio
        # attachment. None -> no route gating (legacy / no access layer).
        self.reachability = None

    def set_train_mode(self, is_training):
        self.train_mode = bool(is_training)

    def set_reachability(self, reachability):
        """Install the topology reachability map {source: set(destinations)}."""
        if reachability is None:
            self.reachability = None
            return
        self.reachability = {
            str(src): {str(d) for d in dests}
            for src, dests in dict(reachability).items()
        }

    # ---- small observable helpers (no physics) ----
    @staticmethod
    def _safe_norm(value, denom):
        norm = float(value or 0.0) / max(float(denom or 1.0), 1e-9)
        if norm < 0.0:
            return 0.0
        if norm > 1.0:
            return 1.0
        return norm

    @staticmethod
    def _priority_profile(priority):
        profiles = getattr(cfg, "PRIORITY_PROFILES", {}) or {}
        return profiles.get(int(priority), profiles.get(2, {}))

    @staticmethod
    def _battery_ratio(obj):
        capacity = float(getattr(obj, "battery_capacity_j", 0.0) or 0.0)
        if capacity <= 0.0:
            return 1.0
        remaining = float(getattr(obj, "battery_remaining_j", 0.0) or 0.0)
        return max(0.0, min(1.0, remaining / capacity))

    @classmethod
    def _server_battery_ratio(cls, server):
        return cls._battery_ratio(server) if server is not None else 1.0

    @staticmethod
    def _tier_capacity_cps(task, server, action):
        """Absolute compute capacity (cycles/s) of a tier -- read, not computed.

        LOCAL is the device's own (small) rate; a server tier is its configured
        compute rate. This is the number that makes a small device read as
        scarce for a large eMBB task even when idle.
        """
        if int(action) == ACTION_LOCAL:
            return float(getattr(task, "local_compute_rate_cycles_per_s", 0.0) or 0.0)
        if server is None:
            return 0.0
        return float(
            getattr(server, "compute_rate_cycles_per_s", 0.0)
            or getattr(server, "cpu_capacity", 0.0)
            or 0.0
        )

    @staticmethod
    def _task_demand_cps(task):
        return float(
            getattr(task, "compute_rate_demand_cycles_per_s", 0.0)
            or getattr(task, "compute_work_cycles", 0.0)
            or 0.0
        )

    def policy_order(self, task):
        priority = int(getattr(task, "priority", 2) or 2)
        order = self._priority_profile(priority).get("tier_order") or ["MEC", "METRO", "CLOUD"]
        profile = getattr(task, "device_profile", {}) or {}
        if bool(getattr(task, "local_compute_capable", False)) and bool(profile.get("prefer_local_compute", False)):
            order = ["LOCAL_DEVICE", *[tier for tier in order if tier != "LOCAL_DEVICE"]]
        out = []
        for label in order:
            try:
                action = label_to_action(label)
            except Exception:
                continue
            if action == ACTION_LOCAL and not bool(getattr(task, "local_compute_capable", False)):
                continue
            if action not in out:
                out.append(action)
        return out or [ACTION_MEC, ACTION_METRO, ACTION_CLOUD]

    def policy_thresholds(self, priority):
        profile = self._priority_profile(priority)
        raw = profile.get("tier_thresholds", {}) or {}
        thresholds = {}
        for label, value in raw.items():
            try:
                thresholds[label_to_action(label)] = float(value)
            except Exception:
                continue
        return thresholds

    def _priority_rule_mask(self, capacity_mask, policy_order, future_util, policy_thresholds):
        # Used ONLY by the standalone rule-based baseline, never by the learners.
        physical = [int(x) for x in capacity_mask]
        if not self._use_strict_mask():
            return physical
        gated = [0] * len(physical)
        last_physical = None
        for action in policy_order:
            if action < 0 or action >= len(physical) or int(physical[action]) == 0:
                continue
            last_physical = action
            threshold = float(policy_thresholds.get(action, 100.0))
            projected = float(future_util.get(action, 100.0))
            if projected < threshold:
                gated[action] = 1
                return gated
        if last_physical is not None:
            gated[last_physical] = 1
            return gated
        return physical

    def _use_strict_mask(self):
        if not bool(getattr(cfg, "RL_ENABLE_STRICT_PRIORITY_GATE", True)):
            return False
        if self.train_mode:
            return bool(getattr(cfg, "DQN_STRICT_MASK_TRAIN", False))
        return bool(getattr(cfg, "DQN_STRICT_MASK_EVAL", True))

    def build(self, task, servers, mobility=None):
        priority = int(getattr(task, "priority", 2) or 2)
        deadline_ms = float(getattr(task, "deadline_ms", 0.0) or self._priority_profile(priority).get("deadline_ms", 300.0))
        policy_order = self.policy_order(task)
        policy_thresholds = self.policy_thresholds(priority)
        action_servers = {action: action_server(action, servers, task) for action in range(self.action_dim)}

        demand_cps = self._task_demand_cps(task)
        capacity_mask = []
        future_util = {}
        congestion = {}
        server_battery_ratio = {}
        tier_capacity = {}
        resource_fit = {}
        tier_enabled = {}

        for action in range(self.action_dim):
            server = action_servers.get(action)
            tier_enabled[action] = 1 if action == ACTION_LOCAL or server is not None else 0
            server_battery_ratio[action] = self._server_battery_ratio(server)
            compute_queue = getattr(server, "compute_queue", None)
            if compute_queue is None:
                congestion[action] = float(server_utilization(server).get("congestion", 0.0))
            else:
                # With server queues on, congestion is the expected wait as a
                # percentage of this task's deadline (same feature position).
                congestion[action] = 100.0 * self._safe_norm(
                    compute_queue.estimated_wait_ms(), deadline_ms
                )

            if action == ACTION_LOCAL:
                # STRUCTURAL feasibility only: does the device physically have
                # onboard compute? Whether a big task fits WELL is a learned
                # outcome, not a mask.
                feasible = (
                    bool(getattr(cfg, "LOCAL_DEVICE_ENABLED", True))
                    and bool(getattr(task, "local_compute_capable", False))
                )
                rate = self._tier_capacity_cps(task, server, action)
                future_util[action] = (100.0 * demand_cps / rate) if rate > 0.0 else 100.0
            else:
                feasible = server is not None
                future_util[action] = projected_utilization(server, task)["peak"] if server is not None else 100.0

            # Absolute-capacity view: a tier is a good "resource fit" only if its
            # REAL free capacity can hold this task's demand. A tiny device is
            # scarce for a large eMBB task even at low utilization; a datacenter
            # is not. Pure observation (capacity x free-fraction / demand).
            cap = self._tier_capacity_cps(task, server, action)
            tier_capacity[action] = cap
            free_cap = cap * max(0.0, 1.0 - float(future_util[action]) / 100.0)
            resource_fit[action] = min(1.0, free_cap / demand_cps) if demand_cps > 0.0 else 1.0
            capacity_mask.append(int(feasible))

        # ROUTE-BASED reachability (structural connectivity). A compute tier is
        # selectable only if the topology declares a route from the device's
        # radio attachment to it (see core/deployment_builder): a ground BS
        # backhauls to MEC/metro/cloud/UAV; a UAV-BS backhauls to metro/cloud
        # (no fibre to a ground MEC). Prevents offering an unroutable action.
        attached_access_id = str(getattr(task, "wireless_ap", "") or "")
        if self.reachability is not None and attached_access_id:
            reachable = self.reachability.get(attached_access_id, set())
            for action in range(len(capacity_mask)):
                if action == ACTION_LOCAL:
                    continue
                cand_name = str(getattr(action_servers.get(action), "name", "") or "")
                if cand_name and cand_name != attached_access_id and cand_name not in reachable:
                    capacity_mask[action] = 0

        # Optional: a device without coverage can only compute on board.
        outage_blocked = bool(getattr(cfg, "OUTAGE_ACTION_MASK_ENABLED", False)) and bool(
            getattr(task, "coverage_outage_flag", 0)
        )
        if outage_blocked:
            capacity_mask = [
                int(feasible) if action == ACTION_LOCAL else 0
                for action, feasible in enumerate(capacity_mask)
            ]

        # Structural mask is the learning mask -- no class-domain, no dynamic
        # gating. Fall back to the first present compute tier if nothing is
        # structurally feasible, so the agent always has one legal action.
        learning_mask = [int(x) for x in capacity_mask]
        if sum(learning_mask) == 0 and not outage_blocked:
            for action in (ACTION_CLOUD, ACTION_METRO, ACTION_UAV_BS, ACTION_MEC):
                if action_servers.get(action) is not None:
                    learning_mask[action] = 1
                    break
        rule_mask = self._priority_rule_mask(learning_mask, policy_order, future_util, policy_thresholds)

        # ---- feature vector: 22 task/context features + per-action block ----
        max_data = float(getattr(cfg, "WORKLOAD", {}).get("data_per_device_kb", 10000.0) or 10000.0) * 2.5
        mobility_metrics = mobility.get_metrics() if mobility is not None and hasattr(mobility, "get_metrics") else {}
        device_battery_ratio = self._battery_ratio(task)
        low = float(getattr(cfg, "BATTERY_LOW_RATIO", 0.30) or 0.30)
        diag = max(1.0, math.hypot(cfg.CITY_AREA["xmax"], cfg.CITY_AREA["ymax"]))
        features = [
            self._safe_norm(getattr(task, "data_size_kb", 0.0), max_data),
            self._safe_norm(getattr(task, "cpu_demand", 0.0), max_data),
            self._safe_norm(getattr(task, "memory_demand", 0.0), max_data),
            self._safe_norm(getattr(task, "storage_demand", 0.0), max_data),
            self._safe_norm(priority, 3.0),
            self._safe_norm(deadline_ms, 1000.0),
            self._safe_norm(getattr(task, "distance_to_bs", 0.0) or 0.0, diag),
            self._safe_norm(abs(float(getattr(task, "signal_dbm", -80.0) or -80.0)), 120.0),
            1.0 if getattr(task, "local_compute_capable", False) else 0.0,
            self._safe_norm(getattr(task, "handover_delay_ms", 0.0), 500.0),
            self._safe_norm(getattr(task, "movement_speed_m_s", 0.0), 30.0),
            self._safe_norm(getattr(task, "predicted_dwell_time_ms", 0.0) or 0.0, 60_000.0),
            self._safe_norm(getattr(task, "handover_risk", 0.0), 1.0),
            device_battery_ratio,
            self._safe_norm(mobility_metrics.get("ho_count", 0), max(1, getattr(cfg, "WORKLOAD", {}).get("max_devices", 1))),
            self._safe_norm(mobility_metrics.get("ho_delay", 0.0), 1000.0),
            self._safe_norm(mobility_metrics.get("avg_pos", 0.0), diag),
            self._safe_norm(getattr(task, "pos_x", 0.0), max(1.0, cfg.CITY_AREA["xmax"])),
            1.0 if device_battery_ratio < low else 0.0,
            1.0 if priority == 1 else 0.0,
            1.0 if priority == 2 else 0.0,
            1.0 if priority == 3 else 0.0,
        ]
        # Absolute-capacity normalizer for this decision (largest tier present).
        cap_ref = max([c for c in tier_capacity.values() if c > 0.0], default=1.0)
        for action in range(self.action_dim):
            features.extend([
                int(capacity_mask[action]),                                     # structural feasible
                self._safe_norm(future_util[action], 100.0),                    # projected utilization
                self._safe_norm(congestion[action], 100.0),                     # congestion
                max(0.0, 1.0 - self._safe_norm(future_util[action], 100.0)),    # free headroom
                float(resource_fit[action]),                                    # free capacity vs demand
                self._safe_norm(tier_capacity[action], cap_ref),               # absolute tier capacity
                self._safe_norm(server_battery_ratio[action], 1.0),            # server battery
                1.0 if server_battery_ratio[action] < low else 0.0,            # server battery low
                int(tier_enabled[action]),                                      # tier present
                1.0 if action == ACTION_LOCAL else 0.0,                         # is-local marker
            ])

        if len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))
        state = np.asarray(features[: self.state_dim], dtype=np.float32)

        context = {
            "action_servers": action_servers,
            "capacity_mask": capacity_mask,
            "physical_mask": list(capacity_mask),
            "policy_capacity_mask": list(learning_mask),
            "hard_allowed_tiers": [ACTION_LABELS[ACTION_LOCAL]] if outage_blocked else [],
            "outage_blocked": outage_blocked,
            "rule_mask": list(rule_mask),
            "learning_mask": list(learning_mask),
            "mask": list(learning_mask),
            "train_mode": bool(self.train_mode),
            "policy_order": policy_order,
            "policy_thresholds": policy_thresholds,
            "deadline_ms": deadline_ms,
            # Physics dicts start EMPTY: the matrix (core/task_execution) fills
            # them with realized delay/energy/cost for the chosen action, and the
            # reward reads those realized values. common_state computes none of it.
            "total_delay": {},
            "delay_components": {},
            "cost": {},
            "cost_breakdown": {},
            "energy": {},
            "energy_breakdown": {},
            # Observable per-tier signals (read, not computed):
            "future_util": future_util,
            "resource_fit": resource_fit,
            "tier_capacity_cps": tier_capacity,
            "server_battery_ratio": server_battery_ratio,
            "projected_server_battery_ratio": dict(server_battery_ratio),
            "device_battery_ratio": device_battery_ratio,
            "tier_enabled": tier_enabled,
            "attached_access_id": attached_access_id,
            "mobility": mobility_metrics,
        }
        return state, context
