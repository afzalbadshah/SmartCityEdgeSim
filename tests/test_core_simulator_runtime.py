import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import config.config as cfg
from core.simulator import Simulator
from scheduler.common.common_action import ACTION_CLOUD, ACTION_MEC
from scheduler.common.common_state import action_feature_index
from scheduler.common.common_transition import build_transition
from scheduler.common.comparison_runner import create_comparison_scheduler
from scheduler.common.model_factory import create_policy


class LivePhysicalExecutionIntegrationTests(unittest.TestCase):
    @staticmethod
    def _one_task_workload():
        return {
            "start_devices": 1,
            "max_devices": 1,
            "increment": 1,
            "start_data_per_device_kb": 1.0,
            "max_data_per_device_kb": 1.0,
            "data_increment_kb": 0.0,
            "data_per_device_kb": 1.0,
            "cpu_per_kb": 4.0,
            "memory_per_kb": 0.2,
            "rounds": 1,
            "profile": "integration_smoke",
        }

    def test_cloud_decision_emits_realized_packet_measurements(self):
        workload = self._one_task_workload()

        with tempfile.TemporaryDirectory() as tmp:
            scheduler = create_comparison_scheduler(
                "random",
                output_dir=tmp,
                train_mode=False,
                seed=17,
                logger=lambda _message: None,
            )
            # Make the integration gate deterministic and exercise the longest
            # declared route: device -> serving access node -> Metro -> Cloud.
            scheduler.policy.select_action = (
                lambda _state, mask: ACTION_CLOUD
                if int(mask[ACTION_CLOUD]) == 1
                else next(index for index, enabled in enumerate(mask) if enabled)
            )
            simulator = Simulator(scheduler, output_dir=tmp, workload=workload)
            access = next(server for server in simulator.servers if server.name == "MEC_1")
            device = simulator.mobility.entities[0]
            device.mobility = None
            device.x, device.y = access.x, access.y
            device.position = [device.x, device.y]
            device.attached_server = access

            with patch.object(cfg, "OUTAGE_PROBABILITY", 0.0), patch.object(
                cfg, "HANDOVER_FAILURE_PROB", 0.0
            ):
                simulator.run(train_mode=False)

            self.assertEqual(simulator.current_time, 5000.0)
            self.assertEqual(len(simulator.realized_execution_by_task_id), 1)
            execution = next(iter(simulator.realized_execution_by_task_id.values()))
            self.assertGreater(execution.payload_bytes, 0)
            self.assertGreater(execution.packet_count, 0)
            self.assertGreater(execution.packet_hop_count, 0)
            self.assertGreater(execution.delay.network_elapsed_ms, 0.0)
            self.assertGreater(execution.energy.total_energy_j, 0.0)
            self.assertEqual(
                execution.operator_cost.accounting_perspective.value,
                "operator_cost",
            )
            self.assertTrue(execution.operator_cost.complete)

            results_path = Path(tmp) / "offloading" / "random" / "results.csv"
            with results_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle, delimiter=";"))

            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["measurement_basis"], "realized_execution")
            self.assertEqual(row["allocated_tier"], "CLOUD")
            self.assertEqual(int(row["payload_bytes"]), execution.payload_bytes)
            self.assertGreater(int(row["on_wire_bytes"]), execution.payload_bytes)
            self.assertGreater(int(row["packet_hop_count"]), 0)
            self.assertGreater(float(row["network_delay_ms"]), 0.0)
            self.assertGreater(float(row["total_energy_j"]), 0.0)
            self.assertEqual(row["cost_accounting_perspective"], "operator_cost")
            self.assertEqual(row["cost_complete"], "True")

    def test_all_scheduler_families_run_with_canonical_resource_wiring(self):
        model_names = (
            "random",
            "rule_based",
            "q_learning",
            "dqn",
            "double_dqn",
            "ppo",
            "a2c",
        )
        with tempfile.TemporaryDirectory() as tmp:
            for model_name in model_names:
                with self.subTest(model=model_name):
                    output_dir = str(Path(tmp) / model_name)
                    scheduler = create_comparison_scheduler(
                        model_name,
                        output_dir=output_dir,
                        train_mode=False,
                        seed=23,
                        logger=lambda _message: None,
                    )
                    scheduler.policy.select_action = (
                        lambda _state, mask: ACTION_CLOUD
                        if int(mask[ACTION_CLOUD]) == 1
                        else next(
                            index for index, enabled in enumerate(mask) if enabled
                        )
                    )
                    simulator = Simulator(
                        scheduler,
                        output_dir=output_dir,
                        workload=self._one_task_workload(),
                    )
                    access = next(
                        server for server in simulator.servers if server.name == "MEC_1"
                    )
                    device = simulator.mobility.entities[0]
                    device.mobility = None
                    device.x, device.y = access.x, access.y
                    device.position = [device.x, device.y]
                    device.attached_server = access
                    with patch.object(cfg, "OUTAGE_PROBABILITY", 0.0), patch.object(
                        cfg, "HANDOVER_FAILURE_PROB", 0.0
                    ):
                        simulator.run(train_mode=False)

                    self.assertEqual(len(simulator.realized_execution_by_task_id), 1)
                    execution = next(
                        iter(simulator.realized_execution_by_task_id.values())
                    )
                    self.assertTrue(execution.application_completed)
                    self.assertTrue(execution.consumer_price.complete)
                    self.assertGreater(execution.consumer_price_total, 0.0)
                    self.assertTrue(
                        all(
                            hasattr(server, "compute_rate_cycles_per_s")
                            for server in simulator.servers
                        )
                    )


def _workload(rounds, devices, **extra):
    """A small run whose device count is the same in every round."""
    return {
        **cfg.EVAL_WORKLOAD,
        "start_devices": devices,
        "max_devices": devices,
        "rounds": rounds,
        **extra,
    }


def _run(model, workload, *, seed=11, train=False, prepare=None):
    """Run one small simulation in a temporary folder.

    Returns (simulator, result rows, per-round snapshots of the environment).
    """
    rounds = []
    with tempfile.TemporaryDirectory() as tmp:
        scheduler = create_comparison_scheduler(
            model,
            output_dir=tmp,
            train_mode=train,
            seed=seed,
            logger=lambda _message: None,
            weights_dir=Path(tmp) / "weights",
        )
        simulator = Simulator(scheduler, output_dir=tmp, workload=workload)
        schedule = scheduler.schedule

        def record(tasks, servers, now):
            rounds.append([
                (t.device_type, t.pos_x, t.pos_y, t.data_size_kb, t.compute_work_cycles,
                 t.coverage_outage_flag, t.wireless_ap)
                for t in tasks
            ])
            return schedule(tasks, servers, now)

        scheduler.schedule = record
        if prepare is not None:
            prepare(simulator)
        simulator.run(train_mode=train)
        path = Path(tmp) / "offloading" / model / "results.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter=";"))
    return simulator, rows, rounds


class LearningUpdateTests(unittest.TestCase):
    @staticmethod
    def _policy(model, online, target=None):
        """A policy whose networks return fixed action values for any state."""
        policy = create_policy(model, cfg.STATE_DIM, cfg.ACTION_DIM, cfg)
        networks = [(policy.net, online)]
        if target is not None:
            networks.append((policy.target_net, target))
        for network, values in networks:
            for parameter in network.parameters():
                torch.nn.init.zeros_(parameter)
            network.fc3.bias.data = torch.tensor(values, dtype=torch.float32)
        return policy

    @staticmethod
    def _step(next_mask, done=False):
        state = np.zeros(cfg.STATE_DIM, dtype=np.float32)
        return build_transition(state, 0, 1.0, next_state=state, done=done, next_mask=next_mask)

    def test_dqn_and_double_dqn_targets_differ_when_the_networks_disagree(self):
        online = [0.0, 5.0, 3.0, 0.0, 0.0, 0.0]
        target = [0.0, 2.0, 4.0, 0.0, 0.0, 9.0]
        batch = [
            self._step([1, 1, 1, 0, 0, 0]),             # all useful actions legal
            self._step([1, 0, 1, 0, 0, 0]),             # best online action illegal
            self._step([1, 1, 1, 0, 0, 0], done=True),  # end of the run
            self._step([0, 0, 0, 0, 0, 0]),             # nothing legal follows
        ]
        rewards = torch.ones(4)
        gamma = cfg.DISCOUNT_FACTOR
        dqn = self._policy("dqn", online)._targets(batch, rewards)
        double = self._policy("double_dqn", online, target)._targets(batch, rewards)
        np.testing.assert_allclose(dqn, [1 + gamma * 5, 1 + gamma * 3, 1, 1], rtol=1e-6)
        np.testing.assert_allclose(double, [1 + gamma * 2, 1 + gamma * 4, 1, 1], rtol=1e-6)

    def test_only_dqn_family_learns_from_the_next_decision(self):
        for model in ("dqn", "double_dqn", "q_learning", "ppo", "a2c"):
            with self.subTest(model=model):
                seen = []

                def spy(simulator):
                    simulator.scheduler.policy.learn = seen.append

                _simulator, rows, _rounds = _run(model, _workload(3, 4), train=True, prepare=spy)
                self.assertEqual(len(seen), len(rows))
                if model not in ("dqn", "double_dqn"):
                    self.assertTrue(all(item["done"] for item in seen))
                    continue
                self.assertEqual([item["done"] for item in seen], [False] * (len(seen) - 1) + [True])
                for current, following in zip(seen, seen[1:]):
                    np.testing.assert_array_equal(current["next_state"], following["state"])
                    self.assertEqual(current["next_mask"], following["mask"])

    def test_q_learning_state_follows_server_load(self):
        policy = create_policy("q_learning", cfg.STATE_DIM, cfg.ACTION_DIM, cfg)
        self.assertEqual(policy.alpha, cfg.QLEARNING_LEARNING_RATE)
        states = []

        def capture(simulator):
            server = next(s for s in simulator.servers if s.name == "MEC_1")
            task = simulator.generator.generate_tasks(1, simulator.mobility.entities)[0]
            task.wireless_ap = "MEC_1"
            builder = simulator.scheduler.state_builder
            for used_ratio in (0.0, 0.6):
                server.available_compute_rate_cycles_per_s = (
                    server.compute_rate_cycles_per_s * (1.0 - used_ratio)
                )
                states.append(builder.build(task, simulator.servers)[0])

        _run("random", _workload(1, 1), prepare=capture)
        idle, loaded = states
        for name in ("future_util", "congestion"):
            index = action_feature_index(ACTION_MEC, name)
            self.assertGreater(loaded[index], idle[index] + 0.5)
        self.assertNotEqual(policy._key(idle), policy._key(loaded))


class OutageMaskTests(unittest.TestCase):
    def test_outage_leaves_only_local_execution(self):
        with patch.object(cfg, "OUTAGE_PROBABILITY", 1.0), patch.object(
            cfg, "OUTAGE_ACTION_MASK_ENABLED", True
        ):
            _simulator, rows, _rounds = _run("random", _workload(3, 25))
        local = [row for row in rows if row["local_compute_capable"] == "True"]
        blocked = [row for row in rows if row["local_compute_capable"] != "True"]
        self.assertTrue(local)
        self.assertTrue(blocked)
        for row in local:
            self.assertEqual((row["allocated_tier"], row["status"]), ("LOCAL_DEVICE", "completed"))
        for row in blocked:
            self.assertEqual(row["allocated_tier"], "")
            self.assertEqual((row["status"], row["dropped"], row["deadline_missed"]), ("failed", "1", "1"))
            self.assertEqual(row["network_failure_reason"], "coverage_outage_no_feasible_action")

    def test_training_survives_decisions_without_any_action(self):
        with patch.object(cfg, "OUTAGE_PROBABILITY", 0.5), patch.object(
            cfg, "OUTAGE_ACTION_MASK_ENABLED", True
        ):
            for model in ("dqn", "double_dqn", "q_learning", "ppo", "a2c"):
                with self.subTest(model=model):
                    _simulator, rows, _rounds = _run(model, _workload(4, 15), train=True)
                    self.assertEqual(len(rows), 60)

    def test_switch_off_still_offers_the_network(self):
        with patch.object(cfg, "OUTAGE_PROBABILITY", 1.0):
            _simulator, rows, _rounds = _run("random", _workload(2, 20))
        self.assertIn("access_unavailable_until_deadline", {r["network_failure_reason"] for r in rows})


class ServerQueueRunTests(unittest.TestCase):
    @staticmethod
    def _always_cloud(simulator):
        simulator.scheduler.policy.select_action = lambda _state, mask: (
            ACTION_CLOUD if mask[ACTION_CLOUD] else next(i for i, on in enumerate(mask) if on)
        )

    def _cloud_rows(self, slow_factor, rounds=3):
        def prepare(simulator):
            self._always_cloud(simulator)
            for server in simulator.servers:
                if server.tier == "Cloud":
                    server.compute_rate_cycles_per_s /= slow_factor
                    server.available_compute_rate_cycles_per_s = server.compute_rate_cycles_per_s

        with patch.object(cfg, "SERVER_QUEUE_ENABLED", True), patch.object(
            cfg, "OUTAGE_PROBABILITY", 0.0
        ):
            simulator, rows, _states = _run("random", _workload(rounds, 12), prepare=prepare)
        return simulator, [r for r in rows if r["queue_length"] != ""]

    def test_backlog_carries_into_the_next_round(self):
        # A cloud slowed until one task needs seconds cannot clear a 5 s round.
        _simulator, rows = self._cloud_rows(slow_factor=2_000_000.0)
        self.assertGreater(len(rows), 6)
        for row in rows:
            self.assertEqual(row["status"], "completed")   # busy servers wait, never fail
            parts = sum(float(row[name] or 0) for name in (
                "pre_access_wait_ms", "network_delay_ms", "tier_delay_constant_ms",
                "waiting_time_ms", "processing_delay_ms"))
            self.assertAlmostEqual(float(row["e2e_delay_incl_processing_ms"]) - parts, 100.0, places=3)
            late = float(row["e2e_delay_incl_processing_ms"]) > float(row["deadline_ms"])
            self.assertEqual(int(row["deadline_missed"]), int(late))
        first = {}
        for row in rows:
            first.setdefault(int(row["round"]), row)
        last_round = max(first)
        self.assertGreater(float(first[last_round]["estimated_waiting_time_ms"]), 0.0)
        self.assertGreater(float(first[last_round]["waiting_time_ms"]), 0.0)
        self.assertGreater(max(int(row["queue_length"]) for row in rows), 1)

    def test_link_wait_and_server_wait_are_reported_separately(self):
        _simulator, rows = self._cloud_rows(slow_factor=2_000_000.0)
        self.assertTrue(any(float(r["waiting_time_ms"]) != float(r["queue_delay_ms"]) for r in rows))

    def test_switch_off_leaves_the_queue_columns_empty(self):
        simulator, rows, _states = _run("random", _workload(2, 10))
        self.assertTrue(all(server.compute_queue is None for server in simulator.servers))
        self.assertEqual({row["queue_length"] for row in rows}, {""})


class ExperimentSupportTests(unittest.TestCase):
    def test_policies_meet_the_same_environment_at_the_same_seed(self):
        workload = _workload(12, 20)
        with patch.object(cfg, "OUTAGE_PROBABILITY", 0.2):
            for train in (True, False):
                _sim, _rows, reference = _run("random", workload, train=train)
                self.assertTrue(any(task[5] for tasks in reference for task in tasks))
                for model in ("q_learning", "dqn", "double_dqn", "ppo", "a2c"):
                    with self.subTest(model=model, train=train):
                        _sim, _rows, other = _run(model, workload, train=train)
                        self.assertEqual(reference, other)
                _sim, _rows, other_seed = _run("random", workload, seed=12, train=train)
                self.assertNotEqual(reference, other_seed)

    def _profile(self, **settings):
        saved = dict(cfg.WORKLOAD)
        try:
            with patch.multiple(cfg, ROUNDS=6, MAX_DEVICES=10, WORKLOAD_OVERRIDES={}, **settings):
                workload = dict(cfg.apply_workload_profile(train_mode=False))
        finally:
            cfg.WORKLOAD.clear()
            cfg.WORKLOAD.update(saved)
        _sim, _rows, rounds = _run("random", workload)
        return [len(tasks) for tasks in rounds], [{task[3] for task in tasks} for tasks in rounds]

    def test_device_count_and_payload_vary_independently(self):
        for devices in (4, 8):
            counts, payloads = self._profile(FIXED_DEVICE_COUNT=devices, FIXED_PAYLOAD_KB=50)
            self.assertEqual(counts, [devices] * 6)
            self.assertEqual(payloads, [{50.0}] * 6)
        counts, payloads = self._profile(FIXED_DEVICE_COUNT=4, FIXED_PAYLOAD_KB=120)
        self.assertEqual(counts, [4] * 6)
        self.assertEqual(payloads, [{120.0}] * 6)

    def test_default_ramp_is_unchanged(self):
        self.assertIsNone(cfg.FIXED_DEVICE_COUNT)
        self.assertIsNone(cfg.FIXED_PAYLOAD_KB)
        counts, payloads = self._profile()
        self.assertEqual((counts[0], counts[-1]), (1, 10))
        self.assertGreater(max(payloads[-1]), max(payloads[0]))

    def test_uav_count_of_zero_two_or_four(self):
        self.assertEqual(cfg.SERVER_CONFIG["UAV_BS"]["num_datacenters"], 4)
        for count in (0, 2, 4):
            with self.subTest(uavs=count), patch.dict(
                cfg.SERVER_CONFIG["UAV_BS"], num_datacenters=count
            ):
                simulator, rows, _states = _run("random", _workload(6, 20), train=True)
                names = [s.name for s in simulator.servers if s.tier == "UAV_BS"]
                self.assertEqual(names, [f"UAV_BS_{i + 1}" for i in range(count)])
                self.assertEqual(len(rows), 120)
                used = {row["processing_server"] for row in rows if row["allocated_tier"] == "UAV_BS"}
                self.assertLessEqual(used, set(names))
                self.assertEqual(bool(used), count > 0)


if __name__ == "__main__":
    unittest.main()
