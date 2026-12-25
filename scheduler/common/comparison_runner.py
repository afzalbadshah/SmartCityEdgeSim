"""Coordinate policy decisions, physical execution, learning, and reporting.

The runner selects an action, executes it through the injected runtime, and only
then records rewards and results from realized measurements.

How to extend: add policy algorithms through ``model_factory`` and keep physical
resource or network behavior in their domain modules.
"""

import csv
import math
import os
import tempfile
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

from scheduler.base_scheduler import BaseScheduler
from scheduler.common import common_config as default_config
from scheduler.common.common_action import ACTION_CLOUD, ACTION_LOCAL, ACTION_MEC, ACTION_MEC_COLLAB, ACTION_METRO, ACTION_UAV_BS, action_to_label, get_action_dim
from scheduler.common.common_mask import CommonActionMask
from scheduler.common.common_reward import CommonReward
from scheduler.common.common_state import CommonStateBuilder
from scheduler.common.common_transition import build_transition
from scheduler.common.common_servers import service_time_ms, server_utilization
from scheduler.common.model_factory import create_policy
from scheduler.common.policy_utils import set_global_seed
from scheduler.scheduler_helper.spillover import PrioritySpilloverHelper
from scheduler.scheduler_helper.training_visualization_helper import TrainingVisualizationHelper
from core.reporter import TrainingReporter


def trained_weights_dir(seed_index=0):
    """Return the weight folder of one repetition, e.g. trained_model/seed_1.

    Training and evaluation use different random seeds but the same repetition
    number, so evaluation seed k always loads the policy trained as seed k.
    """
    root = Path(__file__).resolve().parents[2]
    return root / "trained_model" / f"seed_{int(seed_index) + 1}"


class ComparisonRunner(BaseScheduler):
    """DriveNetSim-style multi-model scheduler adapted to SmartCityEdgeSim."""

    CSV_DELIMITER = ";"

    FIELDNAMES = [
        # A. Simulation meta / SmartCity aliases
        "round",
        "vehicle",
        "vehicle_id",
        "task_id",
        "device_id",
        "device_type",
        "service_class",
        "device_profile",
        "application_type",
        "mobility_profile",
        "movement_speed_m_s",
        "handover_sensitivity",
        "dwell_weight",
        "workload_mode",
        "workload_regime",
        "active_devices_this_round",
        "priority",
        "priority_class",
        "class_name",
        "deadline_ms",
        "sla_profile_id",
        "sla_generation",
        "radio_latency_target_ms",
        "application_deadline_ms",
        "sla_maturity",
        "sla_source_id",
        "deadline_delay_ms",
        "measurement_basis",
        "network_status",
        "network_failure_reason",
        "payload_bytes",
        "on_wire_bytes",
        "packet_count",
        "packet_hop_count",
        # Canonical Task-51 resource inputs (SI units) so processing time is
        # reproducible from the row: work in CPU cycles, allocated rate in
        # cycles/s, memory/storage working sets and input payload in bytes, plus
        # the versioned conversion-profile id and the local compute capacity.
        "compute_work_cycles",
        "allocated_compute_rate_cycles_per_s",
        "memory_working_set_bytes",
        "storage_footprint_bytes",
        "input_payload_bytes",
        "resource_conversion_profile_id",
        "local_compute_capacity_cycles_per_s",
        "data_size_kb",
        "total_workload_kb",
        # B. Connectivity and mobility
        "connected_bs",
        "connected_bs_idx",
        "chosen_bs_idx",
        "oracle_bs_idx",
        "wireless_chosen_bs",
        "processing_server",
        "processing_tier",
        "wireless_ap",
        "pos_x",
        "pos_y",
        "server_x",
        "server_y",
        "server_altitude_m",
        "vehicle_position_m",
        "distance_to_bs",
        "distance_to_bs_m",
        "signal_dbm",
        "RSSI_dBm",
        "chosen_rssi_dbm",
        "oracle_rssi_dbm",
        "rssi_regret_db",
        "handover_prev_rssi_dbm",
        "handover_target_bs",
        "handover_target_rssi_dbm",
        "handover_target_rssi_gain_db",
        "handover_best_available_bs",
        "handover_best_available_rssi_dbm",
        "SNR_dB",
        "SINR_dB",
        "Noise_dBm",
        "Interference_dBm",
        "vehicle_speed_mps",
        "speed_norm",
        "predicted_dwell_time_ms",
        "remaining_dwell_time_ms",
        "handover_flag",
        "handover_executed",
        "handover_delay_ms",
        "handover_interruption_ms",
        "handover_failure",
        "handover_success_flag",
        "handover_failure_flag",
        "handover_reason",
        "handover_trigger_reason",
        "pingpong_handover_flag",
        "bs_residence_time_ms",
        "handover_stability_time_ms",
        "coverage_outage_duration_ms",
        "coverage_outage_flag",
        "completion_before_exit",
        "mobility_induced_violation",
        "mobility_handover_count",
        "mobility_handover_delay_ms",
        "mobility_avg_pos",
        # C. Scheduler / decision
        "selected_action",
        "selected_tier",
        "rl_action",
        "oracle_action",
        "oracle_tier",
        "oracle_reward",
        "best_tier_by_rules",
        "match_oracle",
        "regret",
        "delay_regret_ms",
        "cost_regret",
        "energy_regret",
        "reward_regret",
        "allocated_tier",
        "execution_tier",
        "cost_tier",
        "offloading_tier",
        "allocated_server",
        "selected_server_id",
        "selected_server_type",
        "spillover_route",
        "offload_route",
        "mask",
        "physical_mask",
        "learning_mask",
        "rule_mask",
        "mask_before_priority",
        "mask_after_priority",
        "valid_count",
        "physical_valid_count",
        "learning_valid_count",
        "final_valid_count",
        "rule_mask_violation",
        "action_entropy",
        "action_final",
        "rl_tier_name",
        "rl_reward",
        "predicted_rl_reward",
        "raw_reward",
        "reward_deadline_penalty_norm",
        "reward_util_reward",
        "reward_alignment",
        "reward_avoid_tier_penalty",
        "reward_invalid_action_penalty",
        "reward_deadline_weight",
        "reward_cost_weight",
        "reward_energy_weight",
        "only_cloud_feasible",
        "collab_feasible",
        "chosen_layer",
        "policy_order",
        "policy_thresholds",
        # D. Collaboration / overflow
        "overflow_used",
        "overflow_route",
        "overflow_fragment_count",
        "overflow_allocated_kb",
        "overflow_leftover_kb",
        "overflow_fully_allocated",
        "overflow_fragment_tiers",
        "overflow_fragment_kb",
        "overflow_fragment_cpu_util",
        "overflow_fragment_mem_util",
        "collab_checked",
        "collab_found",
        "collab_used",
        "collab_dst_id",
        "collab_t_budget",
        "collab_t_comm",
        "collab_t_exec",
        "collab_t_total",
        "collab_reason",
        "collab_reject_diff_bs",
        "collab_reject_no_bs",
        # E. Delay / QoS / queue
        "delay_ms",
        "tier_delay_ms",
        "tier_delay_constant_ms",
        "objective_delay_ms",
        "trans_delay_ms",
        "tx_delay_wireless_ms",
        "tx_delay_wired_ms",
        "propagation_wireless_ms",
        "propagation_wired_ms",
        "propagation_total_ms",
        "prop_onboard_ms",
        "queue_length",
        "queue_length_total",
        "queue_length_urllc",
        "queue_length_mmtc",
        "queue_length_embb",
        "queued_workload_ms",
        "estimated_waiting_time_ms",
        "queue_delay_ms",
        "waiting_time_ms",
        "pre_access_wait_ms",
        "network_retry_backoff_ms",
        "network_outage_observation_ms",
        "network_terminal_wait_ms",
        "network_delay_ms",
        "service_time_ms",
        "starvation_flag",
        "proc_delay_ms",
        "processing_delay_ms",
        "handover_delay_component_ms",
        "e2e_delay_ms",
        "e2e_delay_incl_processing_ms",
        "e2e_delay_incl_tx_ms",
        "e2e_delay_no_processing_ms",
        "predicted_completion_time_no_proc_ms",
        "latency_ms",
        "complete_latency_ms",
        # F. Utilization / cost / energy / load
        "cpu_util_percent",
        "mem_util_percent",
        "sto_util_percent",
        "selected_tier_cpu_util_percent",
        "selected_tier_mem_util_percent",
        "selected_tier_congestion_percent",
        "chosen_cpu_util",
        "chosen_mem_util",
        "oracle_cpu_util",
        "oracle_mem_util",
        "Connected",
        "reward",
        "epsilon",
        "cost",
        "cost_accounting_perspective",
        "cost_complete",
        "cost_incomplete_reason",
        # Consumer/service price kept SEPARATE from the operator cost above; the
        # two accounting perspectives are never summed (see config/tariffs.py).
        "consumer_compute_price",
        "consumer_price_perspective",
        "consumer_price_complete",
        "consumer_price_incomplete_reason",
        "tx_cost",
        "proc_cost",
        "processing_cost",
        "communication_cost",
        "cooling_cost",
        "operation_energy_cost",
        "propulsion_cost",
        "device_wait_cost",
        "device_battery_cost",
        "energy",
        "tx_energy_proxy",
        "proc_energy_j",
        "total_energy_j",
        "vehicle_battery_energy_j",
        "device_tx_energy_j",
        "device_rx_energy_j",
        "device_local_compute_energy_j",
        "device_wait_energy_j",
        "device_propulsion_energy_j",
        "device_paid_energy_j",
        "infra_compute_energy_j",
        "backhaul_energy_j",
        "server_hover_energy_j",
        "device_battery_energy_j",
        "server_battery_energy_j",
        "communication_energy_j",
        "infrastructure_network_energy_j",
        "facility_overhead_energy_j",
        # IT-only compute energy (facility overhead excluded), so the disjoint
        # components sum to total exactly once. NOTE: infra_compute_energy_j is the
        # TOTAL (compute_it_energy_j + facility_overhead_energy_j), a legacy
        # aggregate alias — do not add it to the two disjoint parts.
        "compute_it_energy_j",
        "objective_energy_j",
        "battery_draw_j",
        "battery_capacity_j",
        "battery_remaining_j",
        "device_battery_before_j",
        "device_battery_after_j",
        "device_battery_ratio",
        "server_battery_before_j",
        "server_battery_after_j",
        "server_battery_ratio",
        "server_battery_projected_ratio",
        "local_cpu_capacity",
        "local_memory_capacity",
        "local_power_w",
        "local_compute_used",
        "handover_risk",
        "mobility_violation",
        "offered_load_percent",
        "network_congestion_percent",
        "task_arrival_rate",
        "arrival_rate_rps",
        "rho",
        "load_factor",
        "throughput_mbps",
        # G. Reward diagnostics / future utilization
        "future_util",
        "u_ve",
        "u_local",
        "u_mec",
        "u_collab",
        "u_met",
        "u_cloud",
        "u_uav",
        "reward_deadline_miss",
        "reward_mobility_violation",
        "reward_resource_overload",
        "reward_threshold_violation",
        "reward_skip_lower_tiers",
        "reward_policy_violation",
        "reward_lower_tier_safe_count",
        "reward_shift_justified",
        "reward_unnecessary_shift",
        "reward_collab_needed",
        "reward_energy_norm",
        "reward_cost_norm",
        "reward_congestion_norm",
        "reward_throughput_norm",
        "reward_capacity_norm",
        "reward_compute_capacity_norm",
        "reward_cloud_overuse",
        "reward_deadline_success",
        "reward_device_energy_penalty",
        "reward_server_battery_penalty",
        "reward_local_execution_bonus",
        "reward_local_execution_penalty",
        "reward_mec_reservation_penalty",
        "reward_embb_compute_fit",
        "reward_class_policy_bonus",
        "mmtc_mec_reserved_flag",
        "embb_edge_over_threshold_flag",
        "battery_aware_action_flag",
        "resource_balance_index",
        "utilization_stability_index",
        "decision_stability_index",
        "policy_consistency",
        "action_change_flag",
        "action_change_rate",
        "priority_fairness_index",
        "energy_efficiency",
        "cost_efficiency",
        "useful_bits_per_j",
        "unit_data_cost_usd_per_byte",
        "wire_efficiency",
        "resource_utilization_efficiency",
        "ve_future_cpu",
        "ve_future_mem",
        "local_future_cpu",
        "local_future_mem",
        "mec_future_cpu",
        "mec_future_mem",
        "collab_future_cpu",
        "collab_future_mem",
        "metro_future_cpu",
        "metro_future_mem",
        "cloud_future_cpu",
        "cloud_future_mem",
        "uav_future_cpu",
        "uav_future_mem",
        "ve_peak_future",
        "local_peak_future",
        "mec_peak_future",
        "collab_peak_future",
        "metro_peak_future",
        "cloud_peak_future",
        "uav_peak_future",
        # H. SmartCity-specific retained fields
        "local_compute_capable",
        "mec_available",
        "metro_available",
        "cloud_available",
        "uav_available",
        "bs_ok",
        "me_ok",
        "success",
        "dropped",
        "deadline_missed",
        "status",
        # --- Phase 0 instrumentation (appended; no existing column changes) ---
        # spillover_invoked: 1 iff the executed action differs from the policy's
        #   own pre-spillover selected_action (i.e. PrioritySpilloverHelper /
        #   feasibility fallback overrode the policy's raw choice this decision).
        # spillover_route_len: number of tiers in the attempted fallback route.
        "spillover_invoked",
        "spillover_route_len",
    ]

    HANDOVER_FIELDNAMES = [
        "round",
        "vehicle",
        "vehicle_id",
        "connected_bs_idx",
        "chosen_bs_idx",
        "oracle_bs_idx",
        "wireless_chosen_bs",
        "processing_server",
        "processing_tier",
        "RSSI_dBm",
        "chosen_rssi_dbm",
        "oracle_rssi_dbm",
        "rssi_regret_db",
        "handover_prev_rssi_dbm",
        "handover_target_bs",
        "handover_target_rssi_dbm",
        "handover_target_rssi_gain_db",
        "handover_best_available_bs",
        "handover_best_available_rssi_dbm",
        "distance_to_bs_m",
        "SNR_dB",
        "SINR_dB",
        "Noise_dBm",
        "Interference_dBm",
        "vehicle_speed_mps",
        "speed_norm",
        "vehicle_position_m",
        "predicted_dwell_time_ms",
        "remaining_dwell_time_ms",
        "handover_flag",
        "handover_executed",
        "handover_delay_ms",
        "handover_interruption_ms",
        "handover_failure",
        "handover_success_flag",
        "handover_failure_flag",
        "handover_reason",
        "handover_trigger_reason",
        "pingpong_handover_flag",
        "bs_residence_time_ms",
        "handover_stability_time_ms",
        "coverage_outage_duration_ms",
        "coverage_outage_flag",
        "completion_before_exit",
        "mobility_induced_violation",
        "reward",
        "priority",
        "class_name",
        "deadline_ms",
        "deadline_delay_ms",
        "predicted_completion_time_no_proc_ms",
        "trans_delay_ms",
        "propagation_wireless_ms",
        "propagation_wired_ms",
        "propagation_total_ms",
        "e2e_delay_ms",
        "e2e_delay_incl_tx_ms",
        "e2e_delay_no_processing_ms",
        "offloading_tier",
        "selected_server_type",
    ]

    DECISION_QUALITY_FIELDNAMES = [
        "decision_idx",
        "time_ms",
        "vehicle_id",
        "chosen_bs",
        "oracle_bs",
        "chosen_rssi_dbm",
        "oracle_rssi_dbm",
        "regret_sig_norm",
        "speed_norm",
        "distance_m",
        "handover_flag",
        "pingpong_flag",
        "prev_bs",
        "target_bs",
        "target_rssi_dbm",
        "target_rssi_gain_db",
        "best_available_bs",
        "best_available_rssi_dbm",
        "chosen_cpu_util",
        "chosen_mem_util",
        "oracle_cpu_util",
        "oracle_mem_util",
        "load_regret",
        "q_margin",
    ]

    def __init__(self, model_name, config=default_config, output_dir=None, seed=None, weights_dir=None):
        self.model_name = str(model_name or "random").strip().lower()
        self.weights_dir = Path(weights_dir) if weights_dir is not None else trained_weights_dir()
        self.config = config
        # Phase 4: honor an explicit per-run seed. Previously this always
        # re-seeded to config.RANDOM_SEED, silently overriding any seed the
        # caller had set for a multi-seed repetition. Passing seed=None keeps
        # the historical behavior (base seed 42 -> identical reproduction).
        self._seed = int(getattr(config, "RANDOM_SEED", 42) if seed is None else seed)
        set_global_seed(self._seed)
        self.state_dim = int(getattr(config, "STATE_DIM", 32))
        self.action_dim = int(getattr(config, "ACTION_DIM", get_action_dim()))
        self.state_builder = CommonStateBuilder(self.state_dim)
        self.mask_builder = CommonActionMask(self.action_dim, use_rule_mask=(self.model_name == "rule_based"))
        self.reward = CommonReward()
        self.policy = create_policy(self.model_name, self.state_dim, self.action_dim, config)
        self.train_mode = False
        # DQN and Double DQN value the next decision; see _learn_from_decision().
        self._uses_next_decision = self.model_name in ("dqn", "double_dqn")
        self._pending_transition = None
        self.comparison_mode = True
        self.servers = None
        self.round_id = 0
        self.reward_log = []
        self.epsilon_log = []
        self.action_dist_log = []
        self.loss_log = []
        self.active_devices_this_round = ""
        # Rolling per-class/per-device windows for the CSV's "learning
        # stability" diagnostics (action_entropy, action_change_rate,
        # priority_fairness_index) -- computed causally at decision time
        # from realized choices, not from internal Q-values/probabilities,
        # so the same logic applies uniformly across DQN/PPO/A2C/Q-learning.
        self._recent_actions_by_class = {1: deque(maxlen=50), 2: deque(maxlen=50), 3: deque(maxlen=50)}
        self._recent_change_by_class = {1: deque(maxlen=50), 2: deque(maxlen=50), 3: deque(maxlen=50)}
        self._recent_success_by_class = {1: deque(maxlen=50), 2: deque(maxlen=50), 3: deque(maxlen=50)}
        self._last_action_by_device = {}
        self.output_root = Path(output_dir or "output")
        self.phase = "exploration"
        self.output_dir = self.output_root / self.model_name
        self.mobility_dir = self.output_dir
        self.offloading_filename = f"{self.model_name}_{getattr(config, 'OFFLOADING_FILE_SUFFIX', 'offloading_results.csv')}"
        self._csv_path = None
        self._csv_ready = False
        self._csv_fh = None
        self._csv_writer = None
        self._main_fh = None
        self._main_writer = None
        self._handover_fh = None
        self._handover_writer = None
        self._decision_quality_fh = None
        self._decision_quality_writer = None
        self._decision_idx = 0
        self._csv_rows_since_flush = 0
        self._csv_flush_interval = max(1, int(getattr(config, "SMARTCITY_CSV_FLUSH_INTERVAL", 1000) or 1000))
        self.visualizer = TrainingVisualizationHelper(self.model_name, output_root=self.output_dir)
        self.policy.set_visualizer(self.visualizer)
        self.spillover = PrioritySpilloverHelper(
            enabled=bool(getattr(config, "PRIORITY_SPILLOVER_ENABLED", True)),
            mode=str(getattr(config, "PRIORITY_SPILLOVER_MODE", "selected_then_policy")),
        )
        # --- Phase 0 instrumentation (no behavior change): per-run decision /
        # spillover tallies, written to a supplementary diagnostics file at
        # finalize() alongside the policy's own get_diagnostics().
        self._diag_decisions = 0
        self._diag_spillover_invoked = 0
        self._execution_runtime = None

    def set_output_dirs(self, offloading_dir, mobility_dir=None):
        self._close_csv()
        self.output_dir = Path(offloading_dir)
        self.mobility_dir = Path(mobility_dir) if mobility_dir is not None else self.output_dir
        self.visualizer = TrainingVisualizationHelper(self.model_name, output_root=self.output_dir)
        self.policy.set_visualizer(self.visualizer)
        self._csv_ready = False

    def set_train_mode(self, is_training):
        self.train_mode = bool(is_training)
        self._pending_transition = None
        self.phase = "exploration" if self.train_mode else "evaluation"
        if self.output_dir is None:
            self.output_dir = self.output_root / self.model_name
        self.state_builder.set_train_mode(self.train_mode)
        self.policy.set_train_mode(self.train_mode)
        self._csv_ready = False

    def _ensure_csv(self):
        if self._csv_ready:
            return

        primary_output_dir = Path(self.output_dir)
        primary_mobility_dir = Path(self.mobility_dir)
        fallback_root = Path(tempfile.gettempdir()) / "SmartCityEdgeSim" / "evaluation_fallback" / self.model_name
        attempts = [
            (primary_output_dir, primary_mobility_dir, False),
            (fallback_root / "offloading", fallback_root / "mobility", True),
        ]
        last_exc = None

        for output_dir, mobility_dir, is_fallback in attempts:
            try:
                self._close_csv()
                output_dir.mkdir(parents=True, exist_ok=True)
                mobility_dir.mkdir(parents=True, exist_ok=True)
                self._csv_path = output_dir / self.offloading_filename
                self._main_fh = open(output_dir / "results.csv", "w", newline="", encoding="utf-8")
                self._main_writer = csv.DictWriter(self._main_fh, fieldnames=self.FIELDNAMES, delimiter=self.CSV_DELIMITER)
                self._main_writer.writeheader()
                self._csv_fh = open(self._csv_path, "w", newline="", encoding="utf-8")
                self._csv_writer = csv.DictWriter(self._csv_fh, fieldnames=self.FIELDNAMES, delimiter=self.CSV_DELIMITER)
                self._csv_writer.writeheader()
                # RSSI/oracle-regret/ping-pong/handover decision-quality data is
                # mobility content, not offloading content -- goes under mobility_dir
                # (see core/simulator.py's offloading/<model> vs mobility/<model>
                # split) alongside the handover scheduler's own CSVs/plots.
                self._handover_fh = open(mobility_dir / "handover_results.csv", "w", newline="", encoding="utf-8")
                self._handover_writer = csv.DictWriter(self._handover_fh, fieldnames=self.HANDOVER_FIELDNAMES, delimiter=self.CSV_DELIMITER)
                self._handover_writer.writeheader()
                self._decision_quality_fh = open(mobility_dir / "decision_quality.csv", "w", newline="", encoding="utf-8")
                self._decision_quality_writer = csv.DictWriter(
                    self._decision_quality_fh,
                    fieldnames=self.DECISION_QUALITY_FIELDNAMES,
                    delimiter=self.CSV_DELIMITER,
                )
                self._decision_quality_writer.writeheader()
                self.output_dir = output_dir
                self.mobility_dir = mobility_dir
                self._csv_rows_since_flush = 0
                self._csv_ready = True
                if is_fallback:
                    print(
                        f"[OUT] {self.model_name} output fallback -> {output_dir} "
                        f"(configured output failed: {last_exc})",
                        flush=True,
                    )
                return
            except OSError as exc:
                last_exc = exc
                self._close_csv()
                continue

        raise last_exc if last_exc is not None else OSError("Unable to open scheduler CSV outputs")

    def _append_row(self, row):
        self._ensure_csv()
        full_row = {key: row.get(key, "") for key in self.FIELDNAMES}
        self._main_writer.writerow(full_row)
        self._csv_writer.writerow(full_row)
        self._handover_writer.writerow({key: row.get(key, "") for key in self.HANDOVER_FIELDNAMES})
        self._decision_quality_writer.writerow(self._decision_quality_row(row))
        self._decision_idx += 1
        self._csv_rows_since_flush += 1
        if self._csv_rows_since_flush >= self._csv_flush_interval:
            self._main_fh.flush()
            self._csv_fh.flush()
            self._handover_fh.flush()
            self._decision_quality_fh.flush()
            self._csv_rows_since_flush = 0

    def _decision_quality_row(self, row):
        return {
            "decision_idx": self._decision_idx,
            "time_ms": row.get("round", ""),
            "vehicle_id": row.get("vehicle_id", row.get("vehicle", "")),
            "chosen_bs": row.get("connected_bs_idx", ""),
            "oracle_bs": row.get("oracle_bs_idx", ""),
            "chosen_rssi_dbm": row.get("chosen_rssi_dbm", ""),
            "oracle_rssi_dbm": row.get("oracle_rssi_dbm", ""),
            "regret_sig_norm": row.get("rssi_regret_db", ""),
            "speed_norm": row.get("speed_norm", ""),
            "distance_m": row.get("distance_to_bs_m", row.get("distance_to_bs", "")),
            "handover_flag": row.get("handover_flag", ""),
            "pingpong_flag": row.get("pingpong_handover_flag", ""),
            "prev_bs": row.get("handover_prev_bs", ""),
            "target_bs": row.get("handover_target_bs", ""),
            "target_rssi_dbm": row.get("handover_target_rssi_dbm", ""),
            "target_rssi_gain_db": row.get("handover_target_rssi_gain_db", ""),
            "best_available_bs": row.get("handover_best_available_bs", ""),
            "best_available_rssi_dbm": row.get("handover_best_available_rssi_dbm", ""),
            "chosen_cpu_util": row.get("handover_chosen_cpu_util", ""),
            "chosen_mem_util": row.get("handover_chosen_mem_util", ""),
            "oracle_cpu_util": row.get("handover_oracle_cpu_util", ""),
            "oracle_mem_util": row.get("handover_oracle_mem_util", ""),
            "load_regret": row.get("regret", ""),
            "q_margin": row.get("handover_q_margin", ""),
        }

    def _close_csv(self):
        if self._csv_fh is None:
            return
        try:
            if self._main_fh is not None:
                self._main_fh.flush()
                self._main_fh.close()
            self._csv_fh.flush()
            self._csv_fh.close()
            if self._handover_fh is not None:
                self._handover_fh.flush()
                self._handover_fh.close()
            if self._decision_quality_fh is not None:
                self._decision_quality_fh.flush()
                self._decision_quality_fh.close()
        finally:
            self._main_fh = None
            self._main_writer = None
            self._csv_fh = None
            self._csv_writer = None
            self._handover_fh = None
            self._handover_writer = None
            self._decision_quality_fh = None
            self._decision_quality_writer = None
            self._csv_ready = False
            self._csv_rows_since_flush = 0

    @staticmethod
    def _mask_to_csv(mask):
        return ",".join(str(int(x)) for x in (mask or []))

    def _sync_policy_round(self, round_id):
        if hasattr(self.policy, "on_training_round"):
            self.policy.on_training_round(round_id)

    @staticmethod
    def _apply_realized_execution(task, action, context, execution):
        if str(getattr(execution, "task_id", "")) != str(getattr(task, "id", "")):
            raise ValueError("realized execution task identity does not match decision")
        delay = execution.delay
        energy = execution.energy
        is_local = execution.network_status is None
        compute_energy_j = energy.compute_it_energy_j + energy.facility_overhead_energy_j
        device_battery_energy_j = (
            energy.device_tx_energy_j
            + energy.device_rx_energy_j
            + energy.device_wait_energy_j
            + (compute_energy_j if is_local else 0.0)
        )
        infrastructure_compute_energy_j = 0.0 if is_local else compute_energy_j
        server_battery_energy_j = sum(execution.server_battery_debits_j.values())
        communication_energy_j = (
            energy.device_tx_energy_j
            + energy.device_rx_energy_j
            + energy.infrastructure_network_energy_j
        )
        energy_breakdown = {
            "device_tx_energy_j": energy.device_tx_energy_j,
            "device_rx_energy_j": energy.device_rx_energy_j,
            "device_local_compute_energy_j": compute_energy_j if is_local else 0.0,
            "device_wait_energy_j": energy.device_wait_energy_j,
            "device_propulsion_energy_j": 0.0,
            "device_battery_energy_j": device_battery_energy_j,
            "device_paid_energy_j": device_battery_energy_j,
            "infra_compute_energy_j": infrastructure_compute_energy_j,
            "backhaul_energy_j": energy.infrastructure_network_energy_j,
            "infrastructure_network_energy_j": energy.infrastructure_network_energy_j,
            "facility_overhead_energy_j": energy.facility_overhead_energy_j,
            "server_hover_energy_j": 0.0,
            "server_battery_energy_j": server_battery_energy_j,
            "communication_energy_j": communication_energy_j,
            "total_energy_j": energy.total_energy_j,
        }
        operator_total = execution.operator_cost_total
        if operator_total is None:
            raise ValueError("realized operator cost must be complete")
        cost_by_tariff = {
            line.tariff_id: line.unrounded_cost
            for line in execution.operator_cost.snapshot.lines
        }
        transport_cost = (
            cost_by_tariff.get("radio_access_transport", 0.0)
            + cost_by_tariff.get("metro_backhaul_transport", 0.0)
        )
        cost_breakdown = {
            "tx_cost": transport_cost,
            "proc_cost": 0.0,
            "processing_cost": 0.0,
            "communication_cost": transport_cost,
            "cooling_cost": 0.0,
            "operation_energy_cost": cost_by_tariff.get("grid_electricity", 0.0),
            "propulsion_cost": 0.0,
            "device_wait_cost": 0.0,
            "device_battery_cost": 0.0,
            "total_cost": operator_total,
            "accounting_perspective": "operator_cost",
            "complete": True,
        }
        delay_components = {
            "tx_wireless_ms": delay.wireless_serialization_ms,
            "tx_wired_ms": delay.wired_serialization_ms,
            "prop_onboard_ms": 0.0,
            "prop_wireless_ms": delay.wireless_propagation_ms,
            "prop_wired_ms": delay.wired_propagation_ms,
            "tier_delay_constant_ms": 0.0,
            "service_time_ms": delay.processing_ms,
            "handover_delay_ms": delay.pre_access_wait_ms,
            "queue_delay_ms": delay.queue_ms,
            "server_queue_delay_ms": delay.server_queue_ms,
            "retry_backoff_ms": delay.retry_backoff_ms,
            "outage_observation_ms": delay.outage_observation_ms,
            "terminal_wait_ms": delay.terminal_wait_ms,
            "network_elapsed_ms": delay.network_elapsed_ms,
            "tier_delay_ms": delay.total_ms,
            "total_ms": delay.total_ms,
            "total_ms_incl_processing": delay.total_ms,
            "total_ms_incl_tx": delay.total_ms,
        }
        context.setdefault("total_delay", {})[action] = delay.total_ms
        context.setdefault("delay_components", {})[action] = delay_components
        context.setdefault("energy", {})[action] = energy.total_energy_j
        context.setdefault("energy_breakdown", {})[action] = energy_breakdown
        context.setdefault("cost", {})[action] = operator_total
        context.setdefault("cost_breakdown", {})[action] = cost_breakdown
        context["measurement_basis"] = "realized_execution"
        context["execution_failed"] = not execution.application_completed

        task.measurement_basis = "realized_execution"
        task.network_status = (
            "local_bypass" if execution.network_status is None else execution.network_status.value
        )
        task.network_failure_reason = execution.failure_reason or ""
        task.payload_bytes = execution.payload_bytes
        task.on_wire_bytes = execution.on_wire_bytes
        task.packet_count = execution.packet_count
        task.packet_hop_count = execution.packet_hop_count
        task.pre_access_wait_ms = delay.pre_access_wait_ms
        task.network_queue_delay_ms = delay.queue_ms
        task.network_serialization_delay_ms = delay.serialization_ms
        task.network_propagation_delay_ms = delay.propagation_ms
        task.network_retry_backoff_ms = delay.retry_backoff_ms
        task.network_outage_observation_ms = delay.outage_observation_ms
        task.network_terminal_wait_ms = delay.terminal_wait_ms
        task.network_delay_ms = delay.network_elapsed_ms
        task.processing_delay_ms = delay.processing_ms
        task.completion_delay_ms = delay.total_ms
        task.deadline_missed = bool(execution.deadline_missed)
        task.delay = delay.total_ms
        task.cost = operator_total
        task.communication_cost = transport_cost
        task.processing_cost = 0.0
        task.operation_energy_cost = cost_by_tariff.get("grid_electricity", 0.0)
        task.cost_accounting_perspective = "operator_cost"
        task.cost_complete = True
        task.cost_incomplete_reason = ""
        task.consumer_compute_price = float(execution.consumer_price_total or 0.0)
        task.consumer_price_complete = bool(execution.consumer_price.complete)
        task.consumer_price_incomplete_reason = (
            execution.consumer_price.incomplete_reason or ""
        )
        task._server_battery_debits_j = dict(execution.server_battery_debits_j)
        task._realized_execution = execution

    def _allocate(self, task, server, current_time, release_time=None):
        if server is None:
            return False
        if str(getattr(server, "name", "")).startswith("LocalDevice"):
            task.set_server(server.name)
            task.server_assigned = server.name
            return True
        ok = server.allocate(
            task.id,
            task.cpu_demand,
            task.storage_demand,
            task.memory_demand,
            current_time + service_time_ms(server, task)
            if release_time is None
            else release_time,
            data_size_kb=getattr(task, "data_size_kb", None),
            resource_demand=getattr(task, "resource_demand", None),
        )
        if ok:
            task.set_server(server.name)
            task.server_assigned = server.name
        return bool(ok)

    def _select_allocatable_action(self, selected_action, context, task):
        if self.train_mode:
            route = [int(selected_action)]
        else:
            route = self.spillover.build_route(context, selected_action)
        action_servers = context.get("action_servers", {}) or {}
        mask = context.get("mask", []) or []
        for action in route:
            if action == ACTION_LOCAL:
                if action < len(mask) and int(mask[action]) == 1:
                    return int(action), self._local_server(task), route
            if action < len(mask) and int(mask[action]) == 1 and action_servers.get(action) is not None:
                return int(action), action_servers.get(action), route
        for action, enabled in enumerate(mask):
            if action == ACTION_LOCAL and int(enabled) == 1:
                return int(action), self._local_server(task), route
            if int(enabled) == 1 and action_servers.get(action) is not None:
                return int(action), action_servers.get(action), route
        return None, None, route

    @staticmethod
    def _local_server(task):
        return SimpleNamespace(
            name=f"LocalDevice_{getattr(task, 'device_id', 'x')}",
            latency=0.0,
            cpu_capacity=max(1.0, float(getattr(task, "local_cpu_capacity", 1.0) or 1.0)),
            memory_capacity=max(1.0, float(getattr(task, "local_memory_capacity", 1.0) or 1.0)),
            storage_capacity=max(1.0, float(getattr(task, "storage_demand", 1.0) or 1.0)),
            available_cpu=max(0.0, float(getattr(task, "local_cpu_capacity", 1.0) or 1.0) - float(getattr(task, "cpu_demand", 0.0) or 0.0)),
            available_memory=max(0.0, float(getattr(task, "local_memory_capacity", 1.0) or 1.0) - float(getattr(task, "memory_demand", 0.0) or 0.0)),
            available_storage=0.0,
            compute_rate_cycles_per_s=max(
                1.0,
                float(getattr(task, "local_compute_rate_cycles_per_s", 1.0) or 1.0),
            ),
            memory_capacity_bytes=max(
                1,
                int(getattr(task, "local_memory_capacity_bytes", 1) or 1),
            ),
            storage_capacity_bytes=max(
                1,
                int(getattr(task, "storage_footprint_bytes", 1) or 1),
            ),
            available_compute_rate_cycles_per_s=max(
                0.0,
                float(getattr(task, "local_compute_rate_cycles_per_s", 1.0) or 1.0)
                - float(getattr(task, "compute_rate_demand_cycles_per_s", 0.0) or 0.0),
            ),
            available_memory_bytes=max(
                0,
                int(getattr(task, "local_memory_capacity_bytes", 1) or 1)
                - int(getattr(task, "memory_working_set_bytes", 0) or 0),
            ),
            available_storage_bytes=0,
            cost=0.0,
            tx_cost=0.0,
        )

    @staticmethod
    def _ordered_tasks(tasks):
        indexed = list(enumerate(tasks or []))
        return [task for _, task in sorted(indexed, key=lambda item: (int(getattr(item[1], "priority", 2) or 2), item[0]))]

    def _learn_from_decision(self, task, servers, state, mask, action, reward):
        """Hand one decision to the policy and return its training loss, if any.

        One central scheduler makes these decisions in sequence over shared
        servers and links, so an action changes the state met by the next
        decision. DQN and Double DQN therefore learn across decisions: the
        transition waits here until the next decision supplies its real next
        state and legal actions, and only the last decision of a run is terminal.

        Q-learning, PPO and A2C keep the one-step form: each decision is stored
        as terminal, so they learn from its immediate reward alone.
        """
        transition = build_transition(
            state=state,
            action=action,
            reward=reward,
            done=True,
            mask=mask,
            task=task,
            selected_tier=action_to_label(action),
        )
        if self._uses_next_decision:
            self._pending_transition = transition
            return None
        next_state, next_context = self.state_builder.build(task, servers, getattr(self, "mobility", None))
        transition["next_state"] = next_state
        transition["next_mask"] = self.mask_builder.build(next_context)
        return self.policy.learn(transition)

    def _complete_pending_transition(self, next_state=None, next_mask=None):
        """Learn from the waiting decision; no next state means the run has ended."""
        transition, self._pending_transition = self._pending_transition, None
        if transition is None:
            return None
        if next_state is not None:
            transition.update(next_state=next_state, next_mask=list(next_mask), done=False)
        return self.policy.learn(transition)

    def schedule(self, tasks, servers, current_time):
        self.servers = servers
        self.round_id += 1
        self._sync_policy_round(self.round_id)
        assignments = []
        action_counts = Counter()
        priority_action_counts = {1: Counter(), 2: Counter(), 3: Counter()}
        priority_reward_sums = {1: 0.0, 2: 0.0, 3: 0.0}
        priority_reward_counts = {1: 0, 2: 0, 3: 0}
        reward_sum = 0.0
        reward_count = 0
        last_loss = None

        for task in self._ordered_tasks(tasks):
            task.device_battery_before_j = float(getattr(task, "battery_remaining_j", 0.0) or 0.0)
            state, context = self.state_builder.build(task, servers, getattr(self, "mobility", None))
            mask = self.mask_builder.build(context)
            context["mask"] = list(mask)
            if sum(int(x) for x in mask) == 0:
                task.fail()
                if context.get("outage_blocked"):
                    task.deadline_missed = True
                    task.network_failure_reason = "coverage_outage_no_feasible_action"
                self._append_row(self._row(task, None, None, None, [], context, mask, 0.0, "failed"))
                continue
            completed_loss = self._complete_pending_transition(state, mask)
            selected_action = int(self.policy.select_action(state, mask))
            action, server, route = self._select_allocatable_action(selected_action, context, task)
            if action is None or server is None:
                task.fail()
                self._append_row(self._row(task, selected_action, None, None, route, context, mask, 0.0, "failed"))
                continue

            predicted_reward_info = self.reward.explain(action, task, context, mask=mask)
            context["predicted_reward"] = predicted_reward_info["reward"]
            execution = None
            allocation_succeeded = False
            if self._execution_runtime is not None:
                execution = self._execution_runtime(
                    task=task,
                    server=server,
                    current_time=current_time,
                    action=action,
                    context=context,
                )
                self._apply_realized_execution(task, action, context, execution)
                task.server_battery_before_j = float(
                    getattr(server, "battery_remaining_j", 0.0) or 0.0
                )
                if execution.application_completed:
                    allocation_succeeded = self._allocate(
                        task,
                        server,
                        current_time,
                        release_time=execution.finished_at_ms,
                    )
                    # A queued task has already waited for its worker. The
                    # reservation above only feeds the utilization signals.
                    allocation_succeeded = (
                        allocation_succeeded or execution.server_queue_visit is not None
                    )
                    if allocation_succeeded:
                        task.complete(
                            start_time=execution.started_at_ms,
                            end_time=execution.finished_at_ms,
                        )
                    else:
                        task.fail()
                        task.network_failure_reason = "compute_admission_failed_after_transfer"
                        context["execution_failed"] = True
                else:
                    task.fail()
            else:
                allocation_succeeded = self._allocate(task, server, current_time)
                if not allocation_succeeded:
                    task.fail()
                    self._append_row(self._row(task, selected_action, action, server, route, context, mask, 0.0, "failed"))
                    continue

            reward_info = self.reward.explain(action, task, context, mask=mask)
            reward = reward_info["reward"]
            energy_breakdown = (context.get("energy_breakdown", {}) or {}).get(action, {}) or {}
            task.device_tx_energy_j = float(energy_breakdown.get("device_tx_energy_j", 0.0) or 0.0)
            task.device_rx_energy_j = float(energy_breakdown.get("device_rx_energy_j", 0.0) or 0.0)
            task.device_local_compute_energy_j = float(energy_breakdown.get("device_local_compute_energy_j", 0.0) or 0.0)
            task.device_wait_energy_j = float(energy_breakdown.get("device_wait_energy_j", 0.0) or 0.0)
            task.device_propulsion_energy_j = float(energy_breakdown.get("device_propulsion_energy_j", 0.0) or 0.0)
            task.device_paid_energy_j = float(energy_breakdown.get("device_battery_energy_j", 0.0) or 0.0)
            task.infra_compute_energy_j = float(energy_breakdown.get("infra_compute_energy_j", 0.0) or 0.0)
            task.backhaul_energy_j = float(energy_breakdown.get("backhaul_energy_j", 0.0) or 0.0)
            task.server_hover_energy_j = float(energy_breakdown.get("server_hover_energy_j", 0.0) or 0.0)
            task.device_battery_energy_j = float(energy_breakdown.get("device_battery_energy_j", 0.0) or 0.0)
            task.server_battery_energy_j = float(energy_breakdown.get("server_battery_energy_j", 0.0) or 0.0)
            task.communication_energy_j = float(energy_breakdown.get("communication_energy_j", 0.0) or 0.0)
            task.total_energy_j = float(energy_breakdown.get("total_energy_j", reward_info.get("energy", 0.0)) or 0.0)
            task.energy = task.total_energy_j
            task.local_compute_used = bool(action == ACTION_LOCAL)
            if execution is None:
                task.server_battery_before_j = float(getattr(server, "battery_remaining_j", 0.0) or 0.0) if server is not None else 0.0
            # This is the task-specific battery debit. Continuous propulsion
            # is charged once per round by MobilityManager and only reported
            # in the task energy breakdown, so it must not be subtracted here.
            battery_draw = float(getattr(task, "device_paid_energy_j", 0.0) or 0.0)
            task.battery_draw_j = battery_draw
            task.battery_remaining_j = max(0.0, float(getattr(task, "battery_remaining_j", 0.0) or 0.0) - battery_draw)
            task.device_battery_after_j = task.battery_remaining_j
            if execution is not None:
                servers_by_name = {
                    str(getattr(item, "name", "")): item for item in (self.servers or [])
                }
                for server_id, energy_j in execution.server_battery_debits_j.items():
                    battery_server = servers_by_name.get(server_id)
                    if battery_server is not None and hasattr(battery_server, "consume_battery"):
                        battery_server.consume_battery(energy_j)
            elif server is not None and hasattr(server, "consume_battery"):
                # Compute + backhaul communication energy -- propulsion/
                # hover energy is debited separately, once per round
                # regardless of workload (see mobility/manager.py).
                server.consume_battery(task.infra_compute_energy_j + task.backhaul_energy_j)
            task.server_battery_after_j = float(getattr(server, "battery_remaining_j", task.server_battery_before_j) or 0.0) if server is not None else 0.0
            if getattr(task, "entity_id", None) is not None and getattr(self, "mobility", None) is not None:
                try:
                    self.mobility.entities[int(task.entity_id)].battery_remaining_j = task.battery_remaining_j
                except Exception:
                    pass
            loss = None
            if self.train_mode:
                loss = self._learn_from_decision(task, servers, state, mask, action, reward)
                if loss is None:
                    loss = completed_loss
                if loss is not None:
                    last_loss = loss
            eps = getattr(self.policy, "epsilon", None)
            if self.train_mode:
                self.visualizer.log_step(
                    round_id=self.round_id,
                    reward=reward,
                    action=action,
                    epsilon=eps,
                    loss=loss,
                    priority=getattr(task, "priority", 2),
                )
            self.reward_log.append({"round": self.round_id, "reward": reward, "action": action, "priority": getattr(task, "priority", 2)})
            if eps is not None:
                self.epsilon_log.append({"round": self.round_id, "epsilon": float(eps)})
            action_label = action_to_label(action)
            priority = int(getattr(task, "priority", 2) or 2)
            action_counts[action_label] += 1
            if priority in priority_action_counts:
                priority_action_counts[priority][action_label] += 1
                priority_reward_sums[priority] += reward
                priority_reward_counts[priority] += 1
            reward_sum += reward
            reward_count += 1
            row_status = (
                "completed"
                if execution is not None and task.status == "completed"
                else "failed"
                if execution is not None
                else "assigned"
            )
            self._append_row(self._row(task, selected_action, action, server, route, context, mask, reward, row_status, reward_info=reward_info))
            if execution is None or allocation_succeeded:
                assignments.append((task, server))

        action_labels = [action_to_label(i) for i in range(self.action_dim)]
        total = max(1, sum(action_counts.values()))
        self.action_dist_log.append({
            "round": self.round_id,
            "priority": "ALL",
            "priority_class": "ALL",
            **{label: action_counts.get(label, 0) / total for label in action_labels},
            "avg_reward": reward_sum / max(1, reward_count),
        })
        for priority, priority_label in ((1, "URLLC"), (2, "mMTC"), (3, "eMBB")):
            counts = priority_action_counts[priority]
            priority_total = sum(counts.values())
            if priority_total <= 0:
                continue
            self.action_dist_log.append({
                "round": self.round_id,
                "priority": priority,
                "priority_class": priority_label,
                **{label: counts.get(label, 0) / priority_total for label in action_labels},
                "avg_reward": priority_reward_sums[priority] / max(1, priority_reward_counts[priority]),
            })
        if last_loss is not None:
            self.loss_log.append({"round": self.round_id, "loss": last_loss})
        return assignments

    def _row(self, task, selected_action, action, server, route, context, mask, reward, status, reward_info=None):
        reward_info = reward_info or {}
        # Phase 0: did spillover / feasibility fallback override the policy's
        # own raw choice this decision? Counted at the runner level too.
        spillover_invoked = int(
            selected_action is not None and action is not None and int(selected_action) != int(action)
        )
        self._diag_decisions += 1
        self._diag_spillover_invoked += spillover_invoked
        allocated = action_to_label(action) if action is not None else ""
        delay = context.get("total_delay", {}).get(action, "") if action is not None else ""
        cost = context.get("cost", {}).get(action, "") if action is not None else ""
        cost_breakdown = (context.get("cost_breakdown", {}) or {}).get(action, {}) if action is not None else {}
        energy = context.get("energy", {}).get(action, "") if action is not None else ""
        energy_breakdown = (context.get("energy_breakdown", {}) or {}).get(action, {}) if action is not None else {}
        future_util = context.get("future_util", {}).get(action, "") if action is not None else ""
        deadline_ms = float(context.get("deadline_ms", getattr(task, "deadline_ms", 0.0)) or 0.0)
        realized_basis = context.get("measurement_basis") == "realized_execution"
        outage_failure = action is None and bool(context.get("outage_blocked"))
        queue_visit = getattr(
            getattr(task, "_realized_execution", None), "server_queue_visit", None
        )
        deadline_missed = (
            int(bool(getattr(task, "deadline_missed", False)))
            if realized_basis or outage_failure
            else int(bool(delay != "" and deadline_ms > 0.0 and float(delay) > deadline_ms))
        )
        util = server_utilization(server)
        selected_util = util if server is not None else {"cpu": 0.0, "memory": 0.0, "storage": 0.0, "congestion": 0.0}
        mobility = context.get("mobility", {}) or {}
        device_id = getattr(task, "device_id", getattr(task, "entity_id", ""))
        priority = int(getattr(task, "priority", 2) or 2)
        priority_class = {1: "URLLC", 2: "mMTC", 3: "eMBB"}.get(priority, str(priority))
        mask_csv = self._mask_to_csv(mask)
        physical_mask = context.get("physical_mask", context.get("capacity_mask", mask)) or []
        learning_mask = context.get("learning_mask", mask) or []
        rule_mask = context.get("rule_mask", mask) or []
        physical_mask_csv = self._mask_to_csv(physical_mask)
        learning_mask_csv = self._mask_to_csv(learning_mask)
        rule_mask_csv = self._mask_to_csv(rule_mask)
        threshold_text = "->".join(
            f"{action_to_label(action)}:{float(value):.1f}"
            for action, value in sorted((context.get("policy_thresholds", {}) or {}).items())
        )
        future = context.get("future_util", {}) or {}
        server_id = getattr(server, "name", "")
        # Real per-segment breakdown from CommonState._action_delay_components
        # (see scheduler/common/common_state.py) -- computed once alongside
        # total_delay so these never drift from the aggregate the way the
        # old min/max handover-delay split (and the old hardcoded-0 wired/
        # onboard fields) used to.
        delay_parts = (context.get("delay_components", {}) or {}).get(action, {}) or {} if action is not None else {}
        tx_wireless_ms = float(delay_parts.get("tx_wireless_ms", 0.0) or 0.0)
        tx_wired_ms = float(delay_parts.get("tx_wired_ms", 0.0) or 0.0)
        prop_onboard_ms = float(delay_parts.get("prop_onboard_ms", 0.0) or 0.0)
        prop_wireless_ms = float(delay_parts.get("prop_wireless_ms", 0.0) or 0.0)
        prop_wired_ms = float(delay_parts.get("prop_wired_ms", 0.0) or 0.0)
        service_time_component_ms = float(delay_parts.get("service_time_ms", 0.0) or 0.0)
        # Collective (wireless+wired combined) transmission/propagation totals,
        # alongside the already-separate individual segments above.
        transmission_total_ms = tx_wireless_ms + tx_wired_ms
        propagation_total_ms = prop_wireless_ms + prop_wired_ms
        # Objective delay excludes both transmission and processing. The
        # processing-inclusive and complete latency values remain available for
        # backwards comparison and physical-latency plots.
        tier_delay_ms = float(delay_parts.get("tier_delay_ms", delay or 0.0) or 0.0) if action is not None else ""
        tier_delay_constant_ms = float(delay_parts.get("tier_delay_constant_ms", 0.0) or 0.0) if action is not None else ""
        e2e_excl_tx_ms = float(delay_parts.get("total_ms_incl_processing", 0.0) or 0.0) if action is not None else ""
        e2e_incl_tx_ms = float(delay_parts.get("total_ms_incl_tx", 0.0) or 0.0) if action is not None else ""
        e2e_no_processing_ms = (
            max(0.0, e2e_incl_tx_ms - service_time_component_ms)
            if realized_basis and action is not None
            else tier_delay_ms
        )

        # ---- Mobility / handover decision-quality (from HandoverScheduler
        # via core/simulator.py; see mobility/handover_scheduler.py) ----
        handover_executed = int(getattr(task, "handover_executed", 0) or 0)
        handover_failure_flag = int(getattr(task, "handover_failure_flag", 0) or 0)
        handover_success_flag = int(handover_executed == 1 and handover_failure_flag == 0)
        remaining_dwell_ms = getattr(task, "remaining_dwell_time_ms", "")
        mobility_wireless_action = action in (ACTION_MEC, ACTION_MEC_COLLAB, ACTION_UAV_BS)
        mobility_violation = int(bool(
            remaining_dwell_ms != "" and remaining_dwell_ms is not None and delay != ""
            and float(delay or 0.0) > float(remaining_dwell_ms or 0.0) and mobility_wireless_action
        ))
        completion_before_exit = int(not mobility_violation) if mobility_wireless_action else 1

        # ---- Serving-BS spatial context: ground tiers are static, UAV_BS
        # patrols so its (x, y, altitude) genuinely varies per round -- lets
        # later analysis correlate coverage/handover quality with UAV
        # position instead of only the device's own position.
        server_x = getattr(server, "x", "") if server is not None else ""
        server_y = getattr(server, "y", "") if server is not None else ""
        if server is not None:
            server_z = getattr(server, "z", None)
            if server_z is None:
                server_z = getattr(getattr(server, "mobility", None), "z", None)
            server_altitude_m = float(server_z) if server_z is not None else 0.0
        else:
            server_altitude_m = ""

        # ---- Rolling learning-stability diagnostics: computed causally from
        # realized choices/outcomes (last 50 per class) so the same logic
        # applies uniformly whether the policy is value-based (DQN,
        # Q-learning) or exposes its own action probabilities (PPO, A2C).
        class_action_hist = self._recent_actions_by_class.setdefault(priority, deque(maxlen=50))
        if action is not None:
            class_action_hist.append(int(action))
        if class_action_hist:
            counts = Counter(class_action_hist)
            total_n = len(class_action_hist)
            action_entropy = -sum((c / total_n) * math.log(c / total_n) for c in counts.values())
        else:
            action_entropy = 0.0

        prev_action = self._last_action_by_device.get(device_id)
        action_change_flag = int(prev_action is not None and action is not None and int(action) != int(prev_action))
        if action is not None:
            self._last_action_by_device[device_id] = int(action)
        class_change_hist = self._recent_change_by_class.setdefault(priority, deque(maxlen=50))
        class_change_hist.append(action_change_flag)
        action_change_rate = sum(class_change_hist) / len(class_change_hist) if class_change_hist else 0.0

        # Jain's fairness index over each class's rolling deadline-success
        # rate -- are URLLC/mMTC/eMBB being served proportionately fairly,
        # not just individually well. Bounded [0,1] and comparable across
        # classes regardless of their differing reward scales.
        class_success_hist = self._recent_success_by_class.setdefault(priority, deque(maxlen=50))
        class_success_hist.append(0 if deadline_missed else 1)
        class_success_means = [
            sum(hist) / len(hist) for hist in self._recent_success_by_class.values() if hist
        ]
        sum_sq = sum(m * m for m in class_success_means)
        if len(class_success_means) >= 2 and sum_sq > 0:
            priority_fairness_index = (sum(class_success_means) ** 2) / (len(class_success_means) * sum_sq)
        else:
            priority_fairness_index = 1.0

        # ---- Efficiency ratios: goodput per unit energy/cost. ----
        data_kb = float(getattr(task, "data_size_kb", 0.0) or 0.0)
        total_energy_j_val = float(energy_breakdown.get("total_energy_j", energy) or 0.0) if energy != "" else 0.0
        useful_payload_bytes = (
            int(getattr(task, "payload_bytes", 0) or 0)
            if realized_basis and bool(getattr(task, "status", "") == "completed")
            else 0
        )
        energy_efficiency = (
            (useful_payload_bytes * 8.0 / total_energy_j_val)
            if realized_basis and total_energy_j_val > 0.0
            else (data_kb / total_energy_j_val)
            if not realized_basis and total_energy_j_val > 1e-9
            else ""
        )
        cost_val = float(cost or 0.0) if cost != "" else 0.0
        cost_efficiency = (
            (useful_payload_bytes / cost_val)
            if realized_basis and cost_val > 0.0 and useful_payload_bytes > 0
            else (data_kb / cost_val)
            if not realized_basis and cost_val > 1e-9
            else ""
        )
        unit_data_cost = (
            cost_val / useful_payload_bytes
            if realized_basis and useful_payload_bytes > 0
            else ""
        )
        on_wire_bytes = int(getattr(task, "on_wire_bytes", 0) or 0)
        wire_efficiency = (
            useful_payload_bytes / on_wire_bytes if realized_basis and on_wire_bytes > 0 else ""
        )

        row = {
            "round": self.round_id,
            "vehicle": device_id,
            "vehicle_id": device_id,
            "task_id": getattr(task, "id", ""),
            "device_id": device_id,
            "device_type": getattr(task, "device_type", "generic"),
            "service_class": getattr(task, "service_class", ""),
            "device_profile": getattr(task, "device_type", "generic"),
            "application_type": getattr(task, "application_type", getattr(task, "device_type", "generic")),
            "mobility_profile": getattr(task, "mobility_profile", "unknown"),
            "movement_speed_m_s": getattr(task, "movement_speed_m_s", ""),
            "handover_sensitivity": getattr(task, "handover_sensitivity", ""),
            "dwell_weight": getattr(task, "dwell_weight", ""),
            "workload_mode": "smartcity",
            "workload_regime": getattr(task, "device_type", "generic"),
            "active_devices_this_round": self.active_devices_this_round,
            "priority": priority,
            "priority_class": priority_class,
            "class_name": priority_class,
            "deadline_ms": deadline_ms,
            "sla_profile_id": getattr(task, "sla_profile_id", ""),
            "sla_generation": getattr(task, "sla_generation", ""),
            "radio_latency_target_ms": getattr(
                task, "radio_latency_target_ms", ""
            ),
            "application_deadline_ms": getattr(
                task, "application_deadline_ms", deadline_ms
            ),
            "sla_maturity": getattr(task, "sla_maturity", ""),
            "sla_source_id": getattr(task, "sla_source_id", ""),
            "deadline_delay_ms": delay,
            "measurement_basis": context.get("measurement_basis", "predicted_decision"),
            "network_status": getattr(task, "network_status", "") if realized_basis else "unobserved",
            "network_failure_reason": getattr(task, "network_failure_reason", "") if realized_basis or outage_failure else "",
            "payload_bytes": getattr(task, "payload_bytes", "") if realized_basis else "",
            "on_wire_bytes": getattr(task, "on_wire_bytes", "") if realized_basis else "",
            "packet_count": getattr(task, "packet_count", "") if realized_basis else "",
            "packet_hop_count": getattr(task, "packet_hop_count", "") if realized_basis else "",
            # Canonical Task-51 resource inputs (always available on the task, so
            # exported for both predicted and realized rows).
            "compute_work_cycles": getattr(task, "compute_work_cycles", ""),
            "allocated_compute_rate_cycles_per_s": getattr(task, "allocated_compute_rate_cycles_per_s", ""),
            "memory_working_set_bytes": getattr(task, "memory_working_set_bytes", ""),
            "storage_footprint_bytes": getattr(task, "storage_footprint_bytes", ""),
            "input_payload_bytes": getattr(task, "input_payload_bytes", ""),
            "resource_conversion_profile_id": getattr(task, "resource_conversion_profile_id", ""),
            "local_compute_capacity_cycles_per_s": getattr(task, "local_compute_capacity_cycles_per_s", ""),
            "data_size_kb": getattr(task, "data_size_kb", ""),
            "total_workload_kb": getattr(task, "data_size_kb", ""),
            "connected_bs": getattr(task, "wireless_ap", ""),
            "connected_bs_idx": getattr(task, "wireless_ap", ""),
            "chosen_bs_idx": server_id,
            "oracle_bs_idx": getattr(task, "oracle_bs", ""),
            "wireless_chosen_bs": getattr(task, "wireless_ap", ""),
            "processing_server": server_id,
            "processing_tier": allocated,
            "wireless_ap": getattr(task, "wireless_ap", ""),
            "pos_x": getattr(task, "pos_x", ""),
            "pos_y": getattr(task, "pos_y", ""),
            "server_x": server_x,
            "server_y": server_y,
            "server_altitude_m": server_altitude_m,
            "vehicle_position_m": getattr(task, "pos_x", ""),
            "distance_to_bs": getattr(task, "distance_to_bs", ""),
            "distance_to_bs_m": getattr(task, "distance_to_bs", ""),
            "signal_dbm": getattr(task, "signal_dbm", ""),
            "RSSI_dBm": getattr(task, "signal_dbm", ""),
            "chosen_rssi_dbm": getattr(task, "signal_dbm", ""),
            "oracle_rssi_dbm": getattr(task, "oracle_rssi_dbm", ""),
            "rssi_regret_db": getattr(task, "rssi_regret_db", ""),
            "handover_prev_rssi_dbm": getattr(task, "handover_prev_rssi_dbm", ""),
            "handover_target_bs": getattr(task, "handover_target_bs", ""),
            "handover_target_rssi_dbm": getattr(task, "handover_target_rssi_dbm", ""),
            "handover_target_rssi_gain_db": getattr(task, "handover_target_rssi_gain_db", ""),
            "handover_best_available_bs": getattr(task, "handover_best_available_bs", ""),
            "handover_best_available_rssi_dbm": getattr(task, "handover_best_available_rssi_dbm", ""),
            "SNR_dB": getattr(task, "snr_db", ""),
            "SINR_dB": getattr(task, "sinr_db", ""),
            "Noise_dBm": getattr(task, "noise_dbm", ""),
            "Interference_dBm": getattr(task, "interference_dbm", ""),
            "vehicle_speed_mps": getattr(task, "movement_speed_m_s", ""),
            "speed_norm": min(1.0, float(getattr(task, "movement_speed_m_s", 0.0) or 0.0) / 30.0),
            "predicted_dwell_time_ms": getattr(task, "predicted_dwell_time_ms", ""),
            "remaining_dwell_time_ms": getattr(task, "remaining_dwell_time_ms", ""),
            "handover_flag": int(float(getattr(task, "handover_delay_ms", 0.0) or 0.0) > 0.0),
            "handover_executed": handover_executed,
            "handover_delay_ms": getattr(task, "handover_delay_ms", ""),
            "handover_interruption_ms": getattr(task, "handover_interruption_ms", ""),
            "handover_failure": handover_failure_flag,
            "handover_success_flag": handover_success_flag,
            "handover_failure_flag": handover_failure_flag,
            "handover_reason": getattr(task, "handover_trigger_reason", ""),
            "handover_trigger_reason": getattr(task, "handover_trigger_reason", ""),
            "pingpong_handover_flag": getattr(task, "pingpong_flag", 0),
            "bs_residence_time_ms": getattr(task, "bs_residence_time_ms", ""),
            "handover_stability_time_ms": getattr(task, "remaining_dwell_time_ms", ""),
            "coverage_outage_duration_ms": getattr(task, "coverage_outage_duration_ms", ""),
            "coverage_outage_flag": getattr(task, "coverage_outage_flag", 0),
            "completion_before_exit": completion_before_exit,
            "mobility_induced_violation": mobility_violation,
            "handover_prev_bs": getattr(task, "prev_attached_bs", ""),
            "handover_q_margin": getattr(task, "handover_q_margin", ""),
            "handover_chosen_cpu_util": getattr(task, "handover_chosen_cpu_util", ""),
            "handover_chosen_mem_util": getattr(task, "handover_chosen_mem_util", ""),
            "handover_oracle_cpu_util": getattr(task, "handover_oracle_cpu_util", ""),
            "handover_oracle_mem_util": getattr(task, "handover_oracle_mem_util", ""),
            "mobility_handover_count": mobility.get("ho_count", ""),
            "mobility_handover_delay_ms": mobility.get("ho_delay", ""),
            "mobility_avg_pos": mobility.get("avg_pos", ""),
            "selected_action": int(selected_action) if selected_action is not None else "",
            "selected_tier": allocated,
            "rl_action": int(action) if action is not None else "",
            "action_final": int(action) if action is not None else "",
            "rl_tier_name": allocated,
            "oracle_action": "",
            "oracle_tier": "",
            "oracle_reward": "",
            "best_tier_by_rules": action_to_label((context.get("policy_order", []) or [""])[0]) if context.get("policy_order") else "",
            "match_oracle": "",
            "regret": "",
            "delay_regret_ms": "",
            "cost_regret": "",
            "energy_regret": "",
            "reward_regret": "",
            "allocated_tier": allocated,
            "execution_tier": allocated,
            "cost_tier": allocated,
            "offloading_tier": allocated,
            "allocated_server": getattr(server, "name", ""),
            "selected_server_id": server_id,
            "selected_server_type": allocated,
            "spillover_route": "->".join(action_to_label(a) for a in route),
            "offload_route": "->".join(action_to_label(a) for a in route),
            "mask": mask_csv,
            "physical_mask": physical_mask_csv,
            "learning_mask": learning_mask_csv,
            "rule_mask": rule_mask_csv,
            "mask_before_priority": physical_mask_csv,
            "mask_after_priority": rule_mask_csv,
            "valid_count": int(sum(mask or [])),
            "physical_valid_count": int(sum(physical_mask or [])),
            "learning_valid_count": int(sum(learning_mask or [])),
            "final_valid_count": int(sum(mask or [])),
            "rule_mask_violation": int(action is not None and action < len(rule_mask) and int(rule_mask[action]) == 0),
            "action_entropy": round(float(action_entropy), 6),
            "rl_reward": round(float(reward), 6),
            "predicted_rl_reward": round(float(context.get("predicted_reward", reward)), 6),
            "raw_reward": round(float(reward_info.get("raw_reward", reward)), 6),
            "reward_deadline_penalty_norm": reward_info.get("deadline_pen", ""),
            "reward_util_reward": reward_info.get("util_reward", ""),
            "reward_alignment": reward_info.get("alignment", ""),
            "reward_avoid_tier_penalty": reward_info.get("avoid_pen", ""),
            "reward_invalid_action_penalty": reward_info.get("invalid_pen", ""),
            "reward_deadline_weight": reward_info.get("deadline_weight", ""),
            "reward_cost_weight": reward_info.get("cost_weight", ""),
            "reward_energy_weight": reward_info.get("energy_weight", ""),
            "only_cloud_feasible": int(
                bool(mask) and int(sum(mask)) == 1 and len(mask) > ACTION_CLOUD and int(mask[ACTION_CLOUD]) == 1
            ),
            "collab_feasible": int(len(mask or []) > ACTION_MEC_COLLAB and int(mask[ACTION_MEC_COLLAB]) == 1),
            "chosen_layer": int(action) + 1 if action is not None else "",
            "policy_order": "->".join(action_to_label(a) for a in context.get("policy_order", []) or []),
            "policy_thresholds": threshold_text,
            "overflow_used": 0,
            "overflow_route": "",
            "overflow_fragment_count": 0,
            "overflow_allocated_kb": 0,
            "overflow_leftover_kb": 0,
            "overflow_fully_allocated": 0,
            "overflow_fragment_tiers": "",
            "overflow_fragment_kb": "",
            "overflow_fragment_cpu_util": "",
            "overflow_fragment_mem_util": "",
            "collab_checked": int(ACTION_MEC_COLLAB in route),
            "collab_found": int(mask[ACTION_MEC_COLLAB] == 1) if len(mask) > ACTION_MEC_COLLAB else 0,
            "collab_used": int(action == ACTION_MEC_COLLAB),
            "collab_dst_id": server_id if action == ACTION_MEC_COLLAB else "",
            "collab_t_budget": deadline_ms if action == ACTION_MEC_COLLAB else "",
            "collab_t_comm": delay if action == ACTION_MEC_COLLAB else "",
            "collab_t_exec": "",
            "collab_t_total": delay if action == ACTION_MEC_COLLAB else "",
            "collab_reason": "selected" if action == ACTION_MEC_COLLAB else "",
            "collab_reject_diff_bs": 0,
            "collab_reject_no_bs": 0,
            "delay_ms": tier_delay_ms,
            "tier_delay_ms": tier_delay_ms,
            "tier_delay_constant_ms": tier_delay_constant_ms,
            "objective_delay_ms": tier_delay_ms,
            "trans_delay_ms": transmission_total_ms,
            "tx_delay_wireless_ms": tx_wireless_ms,
            "tx_delay_wired_ms": tx_wired_ms,
            "propagation_wireless_ms": prop_wireless_ms,
            "propagation_wired_ms": prop_wired_ms,
            "propagation_total_ms": propagation_total_ms,
            "prop_onboard_ms": prop_onboard_ms,
            # Server-queue observations, taken when the upload reaches the server.
            "queue_length": "" if queue_visit is None else queue_visit.queue_length,
            "queue_length_total": "" if queue_visit is None else queue_visit.queue_length,
            "queue_length_urllc": "" if queue_visit is None else queue_visit.waiting_by_priority.get(1, 0),
            "queue_length_mmtc": "" if queue_visit is None else queue_visit.waiting_by_priority.get(2, 0),
            "queue_length_embb": "" if queue_visit is None else queue_visit.waiting_by_priority.get(3, 0),
            "queued_workload_ms": "" if queue_visit is None else queue_visit.queued_workload_ms,
            "estimated_waiting_time_ms": "" if queue_visit is None else queue_visit.estimated_wait_ms,
            # queue_delay_ms is always the wait for shared links. waiting_time_ms
            # is the wait for a server worker when server queues are on; with
            # them off it repeats the link wait, as in earlier results.
            "queue_delay_ms": delay_parts.get("queue_delay_ms", ""),
            "waiting_time_ms": delay_parts.get(
                "server_queue_delay_ms"
                if getattr(self.config, "SERVER_QUEUE_ENABLED", False)
                else "queue_delay_ms",
                "",
            ),
            "pre_access_wait_ms": delay_parts.get("handover_delay_ms", ""),
            "network_retry_backoff_ms": delay_parts.get("retry_backoff_ms", ""),
            "network_outage_observation_ms": delay_parts.get("outage_observation_ms", ""),
            "network_terminal_wait_ms": delay_parts.get("terminal_wait_ms", ""),
            "network_delay_ms": delay_parts.get("network_elapsed_ms", ""),
            # Reused from delay_parts (computed once in
            # CommonState._action_delay_components at decision time) instead
            # of re-calling service_time_ms()/processing_time_ms() here --
            # those read live, mutating server utilization, so a second call
            # at reporting time (after other tasks this round have already
            # been admitted) would silently diverge from the congestion
            # snapshot the scheduler's actual decision/reward was based on.
            "service_time_ms": round(float(delay_parts.get("service_time_ms", 0.0) or 0.0), 6),
            "starvation_flag": 0,
            "proc_delay_ms": round(float(delay_parts.get("service_time_ms", 0.0) or 0.0), 6),
            "processing_delay_ms": round(float(delay_parts.get("service_time_ms", 0.0) or 0.0), 6),
            "handover_delay_component_ms": round(float(delay_parts.get("handover_delay_ms", 0.0) or 0.0), 6),
            # e2e_delay_ms keeps the old processing-inclusive, tx-excluded
            # value. tier_delay_ms/objective_delay_ms is the new reward basis:
            # propagation + handover + tier constant only.
            "e2e_delay_ms": e2e_excl_tx_ms,
            "e2e_delay_incl_processing_ms": e2e_excl_tx_ms,
            "e2e_delay_incl_tx_ms": e2e_incl_tx_ms,
            "e2e_delay_no_processing_ms": e2e_no_processing_ms,
            "predicted_completion_time_no_proc_ms": e2e_no_processing_ms,
            "latency_ms": tier_delay_ms,
            "complete_latency_ms": e2e_incl_tx_ms,
            "cpu_util_percent": util["cpu"],
            "mem_util_percent": util["memory"],
            "sto_util_percent": util["storage"],
            "selected_tier_cpu_util_percent": selected_util["cpu"],
            "selected_tier_mem_util_percent": selected_util["memory"],
            "selected_tier_congestion_percent": util["congestion"],
            "chosen_cpu_util": util["cpu"],
            "chosen_mem_util": util["memory"],
            "oracle_cpu_util": "",
            "oracle_mem_util": "",
            "Connected": int(bool(getattr(task, "wireless_ap", ""))),
            "reward": round(float(reward), 6),
            "epsilon": getattr(self.policy, "epsilon", ""),
            "cost": cost,
            "cost_accounting_perspective": cost_breakdown.get("accounting_perspective", ""),
            "cost_complete": cost_breakdown.get("complete", ""),
            "cost_incomplete_reason": getattr(task, "cost_incomplete_reason", "") if realized_basis else "",
            # Consumer/service price — a SEPARATE accounting perspective from the
            # operator cost above; never summed with it (see config/tariffs.py).
            "consumer_compute_price": getattr(task, "consumer_compute_price", "") if realized_basis else "",
            "consumer_price_perspective": "consumer_price" if realized_basis else "",
            "consumer_price_complete": (
                int(bool(getattr(task, "consumer_price_complete", False))) if realized_basis else ""
            ),
            "consumer_price_incomplete_reason": (
                getattr(task, "consumer_price_incomplete_reason", "") if realized_basis else ""
            ),
            "tx_cost": cost_breakdown.get("tx_cost", cost_breakdown.get("communication_cost", "")),
            "proc_cost": cost_breakdown.get("proc_cost", cost_breakdown.get("processing_cost", "")),
            "processing_cost": cost_breakdown.get("proc_cost", cost_breakdown.get("processing_cost", "")),
            "communication_cost": cost_breakdown.get("tx_cost", cost_breakdown.get("communication_cost", "")),
            "cooling_cost": cost_breakdown.get("cooling_cost", ""),
            "operation_energy_cost": cost_breakdown.get("operation_energy_cost", ""),
            "propulsion_cost": cost_breakdown.get("propulsion_cost", ""),
            "device_wait_cost": cost_breakdown.get("device_wait_cost", ""),
            "device_battery_cost": cost_breakdown.get("device_battery_cost", ""),
            "energy": energy,
            "tx_energy_proxy": energy_breakdown.get("device_tx_energy_j", energy),
            "proc_energy_j": energy_breakdown.get("infra_compute_energy_j", ""),
            "total_energy_j": energy_breakdown.get("total_energy_j", energy),
            "vehicle_battery_energy_j": getattr(task, "battery_remaining_j", ""),
            "device_tx_energy_j": energy_breakdown.get("device_tx_energy_j", ""),
            "device_rx_energy_j": energy_breakdown.get("device_rx_energy_j", ""),
            "device_local_compute_energy_j": energy_breakdown.get("device_local_compute_energy_j", ""),
            "device_wait_energy_j": energy_breakdown.get("device_wait_energy_j", ""),
            "device_propulsion_energy_j": energy_breakdown.get("device_propulsion_energy_j", ""),
            "device_paid_energy_j": getattr(task, "device_paid_energy_j", energy_breakdown.get("device_battery_energy_j", "")),
            "infra_compute_energy_j": energy_breakdown.get("infra_compute_energy_j", ""),
            "backhaul_energy_j": energy_breakdown.get("backhaul_energy_j", ""),
            "server_hover_energy_j": energy_breakdown.get("server_hover_energy_j", ""),
            "device_battery_energy_j": energy_breakdown.get("device_battery_energy_j", ""),
            "server_battery_energy_j": energy_breakdown.get("server_battery_energy_j", ""),
            "communication_energy_j": energy_breakdown.get("communication_energy_j", ""),
            "infrastructure_network_energy_j": energy_breakdown.get("infrastructure_network_energy_j", ""),
            "facility_overhead_energy_j": energy_breakdown.get("facility_overhead_energy_j", ""),
            # IT-only compute energy = infra_compute (IT+overhead) - facility overhead,
            # so compute_it + facility_overhead are DISJOINT and sum without double
            # counting. infra_compute_energy_j remains the (aggregate) total.
            "compute_it_energy_j": (
                float(energy_breakdown.get("infra_compute_energy_j", 0.0) or 0.0)
                - float(energy_breakdown.get("facility_overhead_energy_j", 0.0) or 0.0)
            ) if energy_breakdown.get("infra_compute_energy_j", "") != "" else "",
            "objective_energy_j": energy_breakdown.get("total_energy_j", energy),
            "battery_draw_j": getattr(task, "battery_draw_j", ""),
            "battery_capacity_j": getattr(task, "battery_capacity_j", ""),
            "battery_remaining_j": getattr(task, "battery_remaining_j", ""),
            "device_battery_before_j": getattr(task, "device_battery_before_j", ""),
            "device_battery_after_j": getattr(task, "device_battery_after_j", getattr(task, "battery_remaining_j", "")),
            "device_battery_ratio": (
                max(0.0, min(1.0, float(getattr(task, "battery_remaining_j", 0.0) or 0.0) / float(getattr(task, "battery_capacity_j", 1.0) or 1.0)))
                if float(getattr(task, "battery_capacity_j", 0.0) or 0.0) > 0.0 else ""
            ),
            "server_battery_before_j": getattr(task, "server_battery_before_j", ""),
            "server_battery_after_j": getattr(task, "server_battery_after_j", ""),
            "server_battery_ratio": (context.get("server_battery_ratio", {}) or {}).get(action, "") if action is not None else "",
            "server_battery_projected_ratio": (context.get("projected_server_battery_ratio", {}) or {}).get(action, "") if action is not None else "",
            "local_cpu_capacity": getattr(task, "local_cpu_capacity", ""),
            "local_memory_capacity": getattr(task, "local_memory_capacity", ""),
            "local_power_w": getattr(task, "local_power_w", ""),
            "local_compute_used": int(action == ACTION_LOCAL),
            "handover_risk": getattr(task, "handover_risk", ""),
            "mobility_violation": mobility_violation,
            # These are LINK offered-load / network congestion. Compute-resource
            # pressure belongs in the selected-tier utilization/congestion fields
            # (selected_tier_congestion_percent), NOT here. Until a windowed network
            # measurement exists these are blank/incomplete, never a fabricated zero.
            "offered_load_percent": "",
            "network_congestion_percent": "",
            "task_arrival_rate": "",
            "arrival_rate_rps": "",
            "rho": "",
            "load_factor": "",
            "throughput_mbps": "",
            "future_util": future_util,
            "u_ve": "",
            "u_local": float(future.get(ACTION_LOCAL, 0.0)) / 100.0,
            "u_mec": float(future.get(ACTION_MEC, 100.0)) / 100.0,
            "u_collab": float(future.get(ACTION_MEC_COLLAB, 100.0)) / 100.0,
            "u_met": float(future.get(ACTION_METRO, 100.0)) / 100.0,
            "u_cloud": float(future.get(ACTION_CLOUD, 100.0)) / 100.0,
            "u_uav": float(future.get(ACTION_UAV_BS, 100.0)) / 100.0,
            "reward_deadline_miss": deadline_missed,
            "reward_mobility_violation": mobility_violation,
            "reward_resource_overload": int(float(future_util or 0.0) >= 100.0) if future_util != "" else 0,
            "reward_threshold_violation": 0,
            "reward_skip_lower_tiers": "",
            "reward_policy_violation": "",
            "reward_lower_tier_safe_count": "",
            "reward_shift_justified": "",
            "reward_unnecessary_shift": "",
            "reward_collab_needed": int(action == ACTION_MEC_COLLAB),
            "reward_energy_norm": float(energy or 0.0) / 20.0 if energy != "" else "",
            "reward_cost_norm": float(cost or 0.0) / 10.0 if cost != "" else "",
            "reward_congestion_norm": util["congestion"] / 100.0,
            "reward_throughput_norm": "",
            "reward_capacity_norm": max(0.0, (100.0 - float(future_util or 100.0)) / 100.0) if future_util != "" else "",
            "reward_compute_capacity_norm": "",
            "reward_cloud_overuse": int(action == ACTION_CLOUD and priority == 1),
            "reward_deadline_success": reward_info.get("deadline_success", ""),
            "reward_device_energy_penalty": reward_info.get("device_energy_pen", ""),
            "reward_server_battery_penalty": reward_info.get("server_battery_pen", ""),
            "reward_local_execution_bonus": reward_info.get("local_bonus", ""),
            "reward_local_execution_penalty": reward_info.get("local_pen", ""),
            "reward_mec_reservation_penalty": reward_info.get("mec_reservation_pen", ""),
            "reward_embb_compute_fit": reward_info.get("embb_compute_fit", ""),
            "reward_class_policy_bonus": reward_info.get("class_policy_bonus", ""),
            "mmtc_mec_reserved_flag": int(priority == 2 and action == ACTION_MEC and float(future_util or 0.0) >= float(getattr(self.config, "MMTC_MEC_RESERVATION_UTIL", 70.0))),
            "embb_edge_over_threshold_flag": int(priority == 3 and action in (ACTION_MEC, ACTION_UAV_BS) and float(future_util or 0.0) >= float(getattr(self.config, "EMBB_EDGE_UTIL_THRESHOLD", 50.0))),
            "battery_aware_action_flag": int(action == ACTION_LOCAL or action == ACTION_UAV_BS),
            "resource_balance_index": "",
            "utilization_stability_index": "",
            "decision_stability_index": "",
            "policy_consistency": "",
            "action_change_flag": action_change_flag,
            "action_change_rate": round(float(action_change_rate), 6),
            "priority_fairness_index": round(float(priority_fairness_index), 6),
            "energy_efficiency": round(float(energy_efficiency), 6) if energy_efficiency != "" else "",
            "cost_efficiency": round(float(cost_efficiency), 6) if cost_efficiency != "" else "",
            "useful_bits_per_j": round(float(energy_efficiency), 6) if realized_basis and energy_efficiency != "" else "",
            "unit_data_cost_usd_per_byte": unit_data_cost,
            "wire_efficiency": wire_efficiency,
            "resource_utilization_efficiency": "",
            "ve_future_cpu": "",
            "ve_future_mem": "",
            "local_future_cpu": future.get(ACTION_LOCAL, ""),
            "local_future_mem": future.get(ACTION_LOCAL, ""),
            "mec_future_cpu": future.get(ACTION_MEC, ""),
            "mec_future_mem": future.get(ACTION_MEC, ""),
            "collab_future_cpu": future.get(ACTION_MEC_COLLAB, ""),
            "collab_future_mem": future.get(ACTION_MEC_COLLAB, ""),
            "metro_future_cpu": future.get(ACTION_METRO, ""),
            "metro_future_mem": future.get(ACTION_METRO, ""),
            "cloud_future_cpu": future.get(ACTION_CLOUD, ""),
            "cloud_future_mem": future.get(ACTION_CLOUD, ""),
            "uav_future_cpu": future.get(ACTION_UAV_BS, ""),
            "uav_future_mem": future.get(ACTION_UAV_BS, ""),
            "ve_peak_future": "",
            "local_peak_future": future.get(ACTION_LOCAL, ""),
            "mec_peak_future": future.get(ACTION_MEC, ""),
            "collab_peak_future": future.get(ACTION_MEC_COLLAB, ""),
            "metro_peak_future": future.get(ACTION_METRO, ""),
            "cloud_peak_future": future.get(ACTION_CLOUD, ""),
            "uav_peak_future": future.get(ACTION_UAV_BS, ""),
            "local_compute_capable": getattr(task, "local_compute_capable", False),
            "mec_available": int(mask[ACTION_MEC] == 1) if len(mask) > ACTION_MEC else 0,
            "metro_available": int(mask[ACTION_METRO] == 1) if len(mask) > ACTION_METRO else 0,
            "cloud_available": int(mask[ACTION_CLOUD] == 1) if len(mask) > ACTION_CLOUD else 0,
            "uav_available": int(mask[ACTION_UAV_BS] == 1) if len(mask) > ACTION_UAV_BS else 0,
            "bs_ok": int(mask[ACTION_MEC] == 1) if len(mask) > ACTION_MEC else 0,
            "me_ok": int(mask[ACTION_METRO] == 1) if len(mask) > ACTION_METRO else 0,
            "success": int(status in ("assigned", "completed") and not deadline_missed),
            "dropped": int(status not in ("assigned", "completed")),
            "deadline_missed": deadline_missed,
            "status": status,
            "spillover_invoked": spillover_invoked,
            "spillover_route_len": len(route or []),
        }
        return row

    def save(self):
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.policy.save(self._weights_path())

    def _weights_path(self):
        return self.weights_dir / f"{self.model_name}_comparison_policy.pt"

    def load(self):
        path = self._weights_path()
        if path.exists():
            self.policy.load(path)
        elif self.model_name not in ("random", "rule_based"):
            raise FileNotFoundError(f"{path} does not exist; train this model and seed first")

    def save_logs(self, output_dir=None, include_plots=None):
        out_dir = Path(output_dir) if output_dir is not None else self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if include_plots is None:
            include_plots = bool(self.train_mode)

        TrainingReporter(out_dir).save_offloading_training(
            self.model_name,
            reward_log=self.reward_log,
            epsilon_log=self.epsilon_log,
            action_dist_log=self.action_dist_log,
            loss_log=self.loss_log,
            include_plots=include_plots,
            visualizer=self.visualizer,
        )
    def _write_diagnostics(self, output_dir):
        # Phase 0 supplementary log: per-run root-cause diagnostics that don't
        # belong in the per-decision results.csv (policy-internal counters plus
        # run-level spillover tallies). Best-effort; never breaks a run.
        import json
        try:
            out_dir = Path(output_dir) if output_dir is not None else self.output_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            policy_diag = {}
            getter = getattr(self.policy, "get_diagnostics", None)
            if callable(getter):
                policy_diag = getter() or {}
            payload = {
                "model": self.model_name,
                "phase": self.phase,
                "train_mode": bool(self.train_mode),
                "seed": int(self._seed),
                "decisions": self._diag_decisions,
                "spillover_invoked": self._diag_spillover_invoked,
                "spillover_invoked_rate": (
                    self._diag_spillover_invoked / self._diag_decisions
                    if self._diag_decisions else 0.0
                ),
                "policy_diagnostics": policy_diag,
            }
            with open(out_dir / f"diagnostics_{self.model_name}.json", "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        except Exception as exc:
            print(f"[DIAG] Failed to write diagnostics for {self.model_name}: {exc}", flush=True)

    def finalize(self):
        try:
            if self.train_mode:
                self._complete_pending_transition()
                self.save()
            self.save_logs(output_dir=self.output_dir, include_plots=self.train_mode)
            self._write_diagnostics(self.output_dir)
        finally:
            self._close_csv()


def create_comparison_scheduler(model_name, config=default_config, output_dir=None, train_mode=False, seed=None, logger=print, weights_dir=None):
    scheduler_type = str(model_name).strip().lower()
    if seed is not None:
        set_global_seed(seed)
    try:
        import config.config as cfg
        cfg.SCHEDULER_TYPE = scheduler_type
    except Exception:
        pass
    scheduler = ComparisonRunner(
        scheduler_type,
        config=config,
        output_dir=output_dir,
        seed=seed,
        weights_dir=weights_dir,
    )
    if not bool(train_mode) and hasattr(scheduler, "load"):
        try:
            scheduler.load()
        except Exception as exc:
            logger(f"[LOAD] No trained model loaded for {scheduler_type}: {exc}")
    scheduler.set_train_mode(bool(train_mode))
    return scheduler
