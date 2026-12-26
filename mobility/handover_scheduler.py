"""
mobility/handover_scheduler.py

RL-based handover (wireless-attachment) scheduler, ported and adapted from
DriveNetSim's mobility/acmobility.py::HandoverScheduler.

Responsibility (and only responsibility): decide, each round, which wireless
point (ground MEC *or* aerial UAV-BS) each mobile device is attached to,
execute the handover, and expose a rich set of mobility/RF decision-quality
signals (RSSI, SNR/SINR, oracle-vs-chosen regret, ping-pong, dwell-time
prediction, coverage outage, handover failure/interruption) so the main
offloading scheduler and the CSV reporters consume real numbers instead of
placeholders.

Adaptation notes vs. DriveNetSim (and vs. the first port of this file):
  - DriveNetSim vehicles move on a 1D circular road against a FIXED RSU
    array; the basic decision rule (RSSI thresholds, hysteresis, ping-pong
    avoidance, dwell-time-triggered handover) is unchanged from there --
    only the underlying distance/signal metrics needed new formulations:
      * Candidates now include UAV-BS, not just ground MEC -- both are
        genuine "cellular points" a device can attach to.
      * Any link touching an airborne endpoint (task-generating UAV or
        UAV-BS) uses a real 3D distance (adds altitude) and an
        air-to-ground path-loss exponent, instead of the 2D-only,
        ground-multipath model that's appropriate for MEC-only links.
      * UAV-BS is itself mobile (unlike every base station DriveNetSim or
        the first port ever had to model) -- dwell-time/urgency estimates
        now use the *relative* speed between device and serving node, not
        just the device's own speed, since a moving BS changes the
        distance on its own even for a stationary device.
      * Handover hysteresis thresholds now scale with device speed: a
        pedestrian (0.5-2.2 m/s) and a vehicle (10-33 m/s) shouldn't be
        held to the same dB-gap bar tuned implicitly around vehicular RSSI
        change rates in DriveNetSim -- faster devices get a wider margin
        (avoid ping-pong while crossing cells quickly), slower devices get
        a narrower one (little ping-pong risk, so snap to the objectively
        better cell sooner).
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import config.config as cfg
from config.metrics import (
    _euclid,
    _euclid3d,
    calculate_rssi_dbm,
    calculate_noise_power_dbm,
    calculate_interference_power_dbm,
    calculate_snr_db,
    calculate_sinr_db,
    select_best_server_by_rssi,
    max_coverage_radius_m,
    air_ground_path_loss_exponent,
)
from scheduler.common.common_servers import server_utilization
from scheduler.common.policy_utils import load_checkpoint, save_checkpoint
from core.reporter import TrainingReporter



class _Actor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, output_dim), nn.Softmax(dim=-1),
        )

    def forward(self, x):
        return self.net(x)


class _Critic(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


# Access-only ground BSs and aerial UAV-BSs are genuine cellular attachment
# points.  Ground MECs are direct radio candidates only in the legacy sparse
# profile where no access-only BS layer has been deployed.
def _candidate_servers(servers):
    all_servers = list(servers or [])
    access_points = [s for s in all_servers if bool(getattr(s, "is_access_only", False))]
    out = []
    for s in all_servers:
        tier = str(getattr(s, "tier", "") or "").upper()
        name = str(getattr(s, "name", "") or "")
        is_uav = tier == "UAV_BS" or name.startswith("UAV_BS_")
        is_ground_mec = tier == "MEC" or name.startswith("MEC_")
        # Once explicit ground access exists, never bypass it by attaching a
        # device directly to a compute MEC.  The BS's declared anchor/backbone
        # route carries traffic to that MEC instead.
        if (access_points and bool(getattr(s, "is_access_only", False))) or is_uav:
            out.append(s)
        elif not access_points and is_ground_mec:
            out.append(s)
    return out


def _entity_altitude_m(obj):
    """Height above ground (m): task-generating UAVs and UAV-BS servers
    carry this on their mobility model (.z); anything ground-level (MEC,
    vehicles, pedestrians, stationary devices) has none, so 0.0."""
    z = getattr(obj, "z", None)
    if z is None:
        z = getattr(getattr(obj, "mobility", None), "z", None)
    return float(z) if z is not None else 0.0


def _entity_speed_m_s(obj):
    """Own movement speed (m/s) of a server, if it has any mobility at all
    (UAV-BS patrols at a steady speed; MEC/Metro/Cloud have none)."""
    speed = getattr(getattr(obj, "mobility", None), "speed", None)
    return float(speed) if speed is not None else 0.0


class HandoverScheduler:
    """Actor-Critic RL agent whose only job is wireless-point attachment.

    A dense deployment exposes radio-only ground BSs and UAV-BSs.  A sparse
    legacy deployment falls back to ground MECs as its radio points.
    """

    FEATURES_PER_CANDIDATE = 5

    def __init__(self, servers):
        candidates = _candidate_servers(servers)
        self.num_candidates = max(1, len(candidates))
        self.state_dim = self.FEATURES_PER_CANDIDATE * self.num_candidates
        self.action_dim = self.num_candidates

        self.out_dir = None
        self.model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "trained_model"))
        self.checkpoint_prefix = "handover"

        # The agent's own exploration never touches the environment's `random`
        # stream or the offloading policy's Torch stream.
        agent_seed = random.getrandbits(63)
        self._agent_rng = random.Random(agent_seed)
        self._torch_rng = torch.Generator().manual_seed(agent_seed)

        self.gamma = float(getattr(cfg, "DISCOUNT_FACTOR", 0.95))
        self.lr = 5e-4
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(agent_seed)
            self.actor = _Actor(self.state_dim, self.action_dim)
            self.critic = _Critic(self.state_dim)
        self.optim_actor = optim.Adam(self.actor.parameters(), lr=self.lr)
        self.optim_critic = optim.Adam(self.critic.parameters(), lr=self.lr)

        self.train_mode = False
        self.reward_log, self.loss_log, self.action_dist_log = [], [], []

        # Per-device runtime state (keyed by device.id)
        self.prev_bs_for_log = {}
        self.prev_prev_bs = {}
        self.predicted_dwell_time_ms = {}
        self.true_dwell_time_ms = {}
        self.remaining_dwell_time_ms = {}

        # Per-device cached (state, action) for the pending actor-critic update
        self._last_state = {}
        self._last_action = {}
        self._current_step = 0

        # Gradient steps (forward+backward+optimizer.step on actor & critic)
        # dominate wall-clock at high device counts far more than collecting
        # the (state, action, reward) tuple itself. Instead of one single-
        # sample update per device, accumulate a small batch and take one
        # batched update -- fewer, larger gradient steps, closer to the
        # textbook multi-sample Advantage Actor-Critic update than N separate
        # single-sample ones.
        self.learn_every = max(1, int(getattr(cfg, "LEARN_EVERY_N_DECISIONS", 1)))
        self._pending_updates = []

        self._max_coverage_radius_m = float(max_coverage_radius_m())
        self._air_ground_exponent = float(air_ground_path_loss_exponent())

    # ------------------------------------------------------------ utils --
    def set_train_mode(self, mode: bool):
        self.train_mode = bool(mode)
        self.actor.train(self.train_mode)
        self.critic.train(self.train_mode)

    def set_checkpoint(self, model_dir, model_name):
        """Keep the handover weights of each seed folder and offloading model apart."""

        self.model_dir = str(model_dir)
        self.checkpoint_prefix = f"{model_name}_handover"

    def _checkpoint_path(self, network, directory=None):
        return os.path.join(directory or self.model_dir, f"{self.checkpoint_prefix}_{network}.pth")

    def save(self):
        try:
            os.makedirs(self.model_dir, exist_ok=True)
            save_checkpoint(self._checkpoint_path("actor"), self.actor.state_dict())
            save_checkpoint(self._checkpoint_path("critic"), self.critic.state_dict())
        except Exception as e:
            print(f"[HANDOVER][ERROR] Failed to save models: {e}")

    def load(self, path=None):
        path = path or self.model_dir
        try:
            self.actor.load_state_dict(load_checkpoint(self._checkpoint_path("actor", path), map_location="cpu"))
            self.critic.load_state_dict(load_checkpoint(self._checkpoint_path("critic", path), map_location="cpu"))
            self.set_train_mode(False)
        except Exception as e:
            print(f"[HANDOVER][ERROR] Failed to load models: {e}")

    # ------------------------------------------------------ link metrics --
    def _link_distance_and_pl_exponent(self, dev_xyz, srv, dev_is_airborne):
        """
        Real link distance (m) and the path-loss exponent to use for it.
        Any link where either end is airborne (task-generating UAV device,
        or a UAV-BS server) gets a true 3D distance and the air-to-ground
        exponent; a plain ground device <-> ground MEC link keeps the
        original 2D/ground-multipath model unchanged.
        """
        x, y, z = dev_xyz
        sx, sy = float(getattr(srv, "x", 0.0)), float(getattr(srv, "y", 0.0))
        srv_is_airborne = str(getattr(srv, "tier", "")).upper() == "UAV_BS"
        if dev_is_airborne or srv_is_airborne:
            sz = _entity_altitude_m(srv)
            dist = _euclid3d(x, y, z, sx, sy, sz)
            return dist, self._air_ground_exponent
        return _euclid(x, y, sx, sy), None

    # ------------------------------------------------------ state build --
    def _build_state(self, dev_xyz, cur_idx, candidates, speed_m_s, dev_is_airborne):
        feats = []
        speed_norm = min(abs(float(speed_m_s or 0.0)) / 25.0, 1.0)  # ~25 m/s ~ fast vehicle/drone

        rssi_values = np.empty(len(candidates), dtype=float)
        distances = np.empty(len(candidates), dtype=float)
        cpu_utils, mem_utils, loads = [], [], []
        for i, s in enumerate(candidates):
            dist, pl_exp = self._link_distance_and_pl_exponent(dev_xyz, s, dev_is_airborne)
            rssi_values[i] = calculate_rssi_dbm(dist, include_fading=False, path_loss_exponent=pl_exp)
            distances[i] = dist
            util = server_utilization(s)
            cpu = min(util["cpu"] / 100.0, 1.0)
            mem = min(util["memory"] / 100.0, 1.0)
            load = 0.6 * cpu + 0.4 * mem
            cpu_utils.append(util["cpu"])
            mem_utils.append(util["memory"])
            loads.append(load * 100.0)

        best_idx = int(np.argmax(rssi_values))
        current_rssi = float(rssi_values[cur_idx])
        best_rssi = float(rssi_values[best_idx])

        for i in range(len(candidates)):
            rssi = float(rssi_values[i])
            sig = 1.0 if rssi >= -70 else 0.8 if rssi >= -80 else 0.5 if rssi >= -90 else 0.2 if rssi >= -95 else 0.05
            cpu_frac = cpu_utils[i] / 100.0
            mem_frac = mem_utils[i] / 100.0
            dist_norm = min(distances[i] / max(self._max_coverage_radius_m, 1.0), 1.0)
            load_frac = loads[i] / 100.0
            feats.extend([sig, cpu_frac, mem_frac, dist_norm, load_frac])

        cache = {
            "rssi_values": rssi_values,
            "cpu_utils": np.array(cpu_utils, dtype=float),
            "mem_utils": np.array(mem_utils, dtype=float),
            "distances": distances,
            "best_idx": best_idx,
            "current_rssi": current_rssi,
            "best_rssi": best_rssi,
            "improvement": best_rssi - current_rssi,
            "speed_norm": speed_norm,
        }
        return np.array(feats, dtype=np.float32), cache

    # ---------------------------------------------------- main decision --
    def select_server(self, device, servers, mobility_manager=None):
        """
        Decide (and execute) the wireless attachment (MEC or UAV-BS) for
        `device` this round. Returns the attached Server object. All
        decision-quality signals are written back onto `device` as plain
        attributes.
        """
        candidates = _candidate_servers(servers)
        if not candidates:
            return getattr(device, "attached_server", None)
        # Keep action space stable across the run; guard against config drift.
        if len(candidates) != self.num_candidates:
            self.num_candidates = len(candidates)

        pos = device.get_position() if hasattr(device, "get_position") else (device.x, device.y)
        dev_z = _entity_altitude_m(device)
        dev_xyz = (float(pos[0]), float(pos[1]), dev_z)
        dev_is_airborne = str(getattr(device, "mobility_kind", "")).lower() == "uav"
        speed_m_s = float(getattr(device, "movement_speed_m_s", getattr(device, "speed", 0.0)) or 0.0)

        cur_server = getattr(device, "attached_server", None)
        try:
            cur_idx = candidates.index(cur_server)
        except ValueError:
            # No current attachment yet (first round), or the previous
            # attachment is no longer a valid candidate: seed by RSSI
            # among the current (MEC + UAV-BS) candidate set directly,
            # rather than the 2D/ground-only select_best_server_by_rssi
            # helper, so a UAV-capable seed already accounts for altitude.
            seed_state, seed_cache = self._build_state(dev_xyz, 0, candidates, speed_m_s, dev_is_airborne)
            cur_idx = seed_cache["best_idx"]
            cur_server = candidates[cur_idx]
            device.attached_server = cur_server
        # Attachment as it stood BEFORE this round's decision (for
        # decision-quality logging); may be overwritten below if a
        # handover executes.
        device.prev_attached_bs = getattr(cur_server, "name", "")

        state, cache = self._build_state(dev_xyz, cur_idx, candidates, speed_m_s, dev_is_airborne)

        # Mobility-aware handover hysteresis: faster devices get a wider
        # margin (avoid ping-pong while crossing cells quickly), slower
        # ones (pedestrians) a narrower one -- little ping-pong risk, so
        # snap to the objectively better cell sooner instead of waiting
        # for a large gap that a slow device may never even produce.
        threshold_scale = 0.6 + 0.8 * cache["speed_norm"]

        with torch.no_grad():
            probs_t = self.actor(torch.tensor(state))
            probs_np = probs_t.detach().cpu().numpy()

        if probs_np.size >= 2:
            top2 = np.partition(probs_np, -2)[-2:]
            device.handover_q_margin = float(np.max(probs_np) - np.min(top2))
        else:
            device.handover_q_margin = float(probs_np[0]) if probs_np.size == 1 else 0.0

        # Environment draws are taken for every device every round, used or not,
        # so different decisions cannot shift the outages of later devices.
        handover_failure_draw = random.random()
        dwell_error_draw = random.gauss(0.0, 1.0)
        outage_draw = random.random()

        if self.train_mode:
            if self._agent_rng.random() < 0.7:
                action = cache["best_idx"]
                decision_type = "RSSI_GUIDED"
            elif self._agent_rng.random() < 0.3:
                action = int(torch.multinomial(probs_t, 1, generator=self._torch_rng).item())
                decision_type = "NN_EXPLORATION"
            else:
                action = int(torch.argmax(probs_t).item())
                decision_type = "NN_EXPLOITATION"
        else:
            nn_action = int(torch.argmax(probs_t).item())
            nn_rssi = float(cache["rssi_values"][nn_action])
            if (cache["improvement"] > 15 * threshold_scale or
                    (cache["current_rssi"] < -90 and cache["best_rssi"] > -80) or
                    (nn_rssi < -85 and cache["best_rssi"] > nn_rssi + 10 * threshold_scale)):
                action = cache["best_idx"]
                decision_type = "RSSI_OVERRIDE"
            else:
                action = nn_action
                decision_type = "NN_EVALUATION"

        should_handover = False
        if action != cur_idx:
            target_rssi = float(cache["rssi_values"][action])
            if decision_type.startswith("RSSI"):
                should_handover = (cache["improvement"] > 5 * threshold_scale) or (cache["current_rssi"] < -85)
            else:
                should_handover = (target_rssi > -90) and (target_rssi > cache["current_rssi"] + 2 * threshold_scale)

        dev_id = getattr(device, "id", id(device))
        prev_bs_name = self.prev_bs_for_log.get(dev_id)

        handover_executed = 0
        handover_failure_flag = 0
        handover_interruption_ms = 0.0
        if should_handover:
            handover_interruption_ms = float(getattr(cfg, "HANDOVER_INTERRUPTION_MS", 0.0) or 0.0)
            fail_prob = float(getattr(cfg, "HANDOVER_FAILURE_PROB", 0.0) or 0.0)
            handover_failure_flag = int(handover_failure_draw < fail_prob)
            if not handover_failure_flag:
                target_server = candidates[action]
                device.attached_server = target_server
                device.last_handover_ms = float(
                    getattr(device, "ho_latency", None)
                    or getattr(cfg, "MOBILITY_CONFIG", {}).get("handover_latency_ms", 5.0)
                )
                handover_executed = 1
                self.prev_prev_bs[dev_id] = prev_bs_name
                self.prev_bs_for_log[dev_id] = target_server.name
                cur_idx = action
            else:
                device.last_handover_ms = 0.0
        else:
            device.last_handover_ms = 0.0
            if prev_bs_name is None:
                self.prev_bs_for_log[dev_id] = getattr(cur_server, "name", "")

        selected_idx = int(action)
        selected_server = candidates[selected_idx]
        prev_rssi = float(cache["rssi_values"][cur_idx])
        selected_rssi = float(cache["rssi_values"][selected_idx])
        best_idx = int(cache["best_idx"])
        effective_idx = int(action) if handover_executed else int(cur_idx)
        chosen_server = candidates[effective_idx]
        chosen_rssi = float(cache["rssi_values"][effective_idx])
        oracle_idx = best_idx
        oracle_server = candidates[oracle_idx]
        oracle_rssi = cache["best_rssi"]

        # ---- RF metrics at the chosen link (real channel model) ----
        noise_dbm = calculate_noise_power_dbm()
        interference_dbm = calculate_interference_power_dbm(pos, chosen_server, candidates)
        snr_db = calculate_snr_db(chosen_rssi, noise_dbm=noise_dbm)
        sinr_db = calculate_sinr_db(chosen_rssi, interference_dbm, noise_dbm=noise_dbm)

        # ---- dwell-time state machine (predicted-with-error vs. true) ----
        # Relative-speed-aware: a moving serving node (UAV-BS) changes the
        # distance on its own, even for a stationary device -- so the rate
        # driving dwell time is device speed *and* the serving node's own
        # patrol speed, not device speed alone (which is all a fixed MEC
        # link would ever need).
        dt_ms = float(getattr(cfg, "MOBILITY_CONFIG", {}).get("time_step_ms", 1000.0) or 1000.0)
        mec_radius_m = max(1.0, float(cfg.SERVER_CONFIG.get("MEC", {}).get("distance", 1000.0) or 1000.0))
        dist_to_chosen = float(cache["distances"][cur_idx])
        bs_speed_m_s = _entity_speed_m_s(chosen_server)
        relative_speed_m_s = max(abs(speed_m_s) + bs_speed_m_s, 1e-3)
        true_dwell_ms = max(0.0, (mec_radius_m - dist_to_chosen) / relative_speed_m_s * 1000.0)
        error_std = float(getattr(cfg, "DWELL_TIME_ERROR_STD", 0.0) or 0.0)
        predicted_dwell_ms = max(0.0, true_dwell_ms * (1.0 + error_std * dwell_error_draw))

        prev_remaining = float(self.remaining_dwell_time_ms.get(dev_id, predicted_dwell_ms))
        if handover_executed or dev_id not in self.remaining_dwell_time_ms:
            remaining_dwell_ms = predicted_dwell_ms
        else:
            remaining_dwell_ms = max(0.0, prev_remaining - dt_ms)

        self.true_dwell_time_ms[dev_id] = true_dwell_ms
        self.predicted_dwell_time_ms[dev_id] = predicted_dwell_ms
        self.remaining_dwell_time_ms[dev_id] = remaining_dwell_ms
        bs_residence_time_ms = max(0.0, predicted_dwell_ms - remaining_dwell_ms)

        # ---- coverage outage: physical (below sensitivity) or transient ----
        outage_prob = float(getattr(cfg, "OUTAGE_PROBABILITY", 0.0) or 0.0)
        physical_outage = chosen_rssi < float(getattr(cfg, "SIGNAL", {}).get("rx_sensitivity_dbm", -100.0))
        transient_outage = outage_draw < outage_prob
        coverage_outage_flag = int(physical_outage or transient_outage)
        coverage_outage_duration_ms = dt_ms if coverage_outage_flag else 0.0

        # ---- ping-pong detection ----
        prev_prev = self.prev_prev_bs.get(dev_id)
        prev_bs_now = self.prev_bs_for_log.get(dev_id)
        pingpong_flag = int(
            prev_prev is not None and prev_prev == chosen_server.name
            and prev_bs_now is not None and prev_bs_now != prev_prev
            and handover_executed == 1
        )

        # ---- trigger reason (why did/didn't we hand over) ----
        dwell_threshold = float(getattr(cfg, "DWELL_EXPIRE_THRESHOLD_MS", 1.0) or 1.0)
        if coverage_outage_flag:
            trigger_reason = "coverage_outage"
        elif handover_failure_flag:
            trigger_reason = "resource_overload"
        elif chosen_rssi < -90:
            trigger_reason = "low_rssi"
        elif oracle_server.name != chosen_server.name and oracle_rssi > chosen_rssi + 2.0:
            trigger_reason = "better_bs_available"
        elif remaining_dwell_ms <= dwell_threshold:
            trigger_reason = "dwell_expired"
        else:
            trigger_reason = "no_handover"

        # ---- write everything back onto the device for the simulator ----
        device.chosen_rssi_dbm = chosen_rssi
        device.handover_prev_rssi_dbm = prev_rssi
        device.handover_target_bs = selected_server.name
        device.handover_target_rssi_dbm = selected_rssi
        device.handover_target_rssi_gain_db = selected_rssi - prev_rssi
        device.handover_best_available_bs = candidates[best_idx].name
        device.handover_best_available_rssi_dbm = float(cache["rssi_values"][best_idx])
        device.oracle_bs = oracle_server.name
        device.oracle_rssi_dbm = oracle_rssi
        device.rssi_regret_db = max(0.0, oracle_rssi - chosen_rssi)
        device.snr_db = snr_db
        device.sinr_db = sinr_db
        device.noise_dbm = noise_dbm
        device.interference_dbm = interference_dbm
        device.handover_executed = handover_executed
        device.handover_failure_flag = handover_failure_flag
        device.handover_interruption_ms = handover_interruption_ms if not handover_failure_flag else handover_interruption_ms
        device.handover_trigger_reason = trigger_reason
        device.pingpong_flag = pingpong_flag
        device.predicted_dwell_time_ms = predicted_dwell_ms
        device.remaining_dwell_time_ms = remaining_dwell_ms
        device.true_dwell_time_ms = true_dwell_ms
        device.bs_residence_time_ms = bs_residence_time_ms
        device.handover_stability_time_ms = remaining_dwell_ms
        device.coverage_outage_flag = coverage_outage_flag
        device.coverage_outage_duration_ms = coverage_outage_duration_ms
        device.chosen_cpu_util = float(cache["cpu_utils"][effective_idx])
        device.chosen_mem_util = float(cache["mem_utils"][effective_idx])
        device.oracle_cpu_util = float(cache["cpu_utils"][oracle_idx])
        device.oracle_mem_util = float(cache["mem_utils"][oracle_idx])
        device.handover_decision_type = decision_type

        if self.train_mode:
            self._last_state[dev_id] = state
            self._last_action[dev_id] = effective_idx
            self.action_dist_log.append({"round": self._current_step, "action": int(effective_idx), "decision_type": decision_type})

        self._current_step += 1
        return chosen_server

    # ------------------------------------------------------------ reward --
    def calculate_reward(self, device):
        """Reward for the handover decision just made for `device`."""
        bs_signal = float(getattr(device, "chosen_rssi_dbm", -100.0))
        bs_util = float(getattr(device, "chosen_cpu_util", 0.0))
        bs_mem = float(getattr(device, "chosen_mem_util", 0.0))
        handover_executed = int(getattr(device, "handover_executed", 0))
        speed_norm = min(abs(float(getattr(device, "movement_speed_m_s", 0.0) or 0.0)) / 25.0, 1.0)
        is_oracle = str(getattr(device, "oracle_bs", "")) == str(getattr(getattr(device, "attached_server", None), "name", ""))

        if bs_signal >= -75:
            sig_reward = 2.0
        elif bs_signal >= -85:
            sig_reward = 1.0
        elif bs_signal >= -90:
            sig_reward = 0.0
        elif bs_signal >= -95:
            sig_reward = -1.0
        else:
            sig_reward = -2.0

        load_penalty = 0.05 * (min(bs_util, 100.0) + min(bs_mem, 100.0)) / 200.0
        ho_pen = 0.1 if handover_executed else 0.0
        speed_pen = 0.05 * speed_norm if handover_executed else 0.0
        rssi_bonus = 0.5 if is_oracle else 0.0

        reward = sig_reward - load_penalty - ho_pen - speed_pen + rssi_bonus
        return float(np.clip(reward, -3.0, 3.0))

    def update(self, reward, device, round_id=-1):
        if not self.train_mode:
            return
        dev_id = getattr(device, "id", id(device))
        state = self._last_state.pop(dev_id, None)
        action = self._last_action.pop(dev_id, None)
        if state is None or action is None:
            return

        self._pending_updates.append((state, action, float(reward), dev_id, round_id))
        self.reward_log.append({"round": round_id, "device_id": dev_id, "reward": float(reward)})
        if len(self._pending_updates) < self.learn_every:
            return
        self._flush_pending_updates()

    def _flush_pending_updates(self):
        batch = self._pending_updates
        self._pending_updates = []
        if not batch:
            return

        states_t = torch.as_tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
        actions = [int(b[1]) for b in batch]
        rewards_t = torch.as_tensor([b[2] for b in batch], dtype=torch.float32)
        round_id = batch[-1][4]

        values = self.critic(states_t).squeeze(-1)
        advantages = rewards_t - values.detach()

        probs = self.actor(states_t)
        row_idx = torch.arange(len(batch))
        log_probs = torch.log(probs[row_idx, actions] + 1e-10)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1).mean()

        actor_loss = -(log_probs * advantages).mean() - 0.01 * entropy
        critic_loss = nn.MSELoss()(values, rewards_t)

        self.optim_actor.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.optim_actor.step()

        self.optim_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.optim_critic.step()

        self.loss_log.append({
            "round": round_id,
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "advantage": float(advantages.mean().item()),
        })

    # ------------------------------------------------------------ logging --
    def save_logs(self, output_dir=None):
        if self.train_mode:
            self._flush_pending_updates()
        out_dir = str(output_dir) if output_dir is not None else self.out_dir
        if not out_dir:
            return
        try:
            TrainingReporter(out_dir, delimiter=";").save_handover_training(
                reward_log=self.reward_log,
                loss_log=self.loss_log,
                action_dist_log=self.action_dist_log,
                include_plots=True,
            )
        except Exception as e:
            print(f"[HANDOVER][ERROR] Failed to save logs: {e}")
