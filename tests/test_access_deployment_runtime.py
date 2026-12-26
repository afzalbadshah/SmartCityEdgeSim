"""Live integration test for separate access and compute-site counts."""

import csv
import tempfile
import unittest
from pathlib import Path

from core.simulator import Simulator
from scheduler.common.common_action import ACTION_CLOUD
from scheduler.common.comparison_runner import create_comparison_scheduler


class AccessDeploymentRuntimeTests(unittest.TestCase):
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
            "profile": "separate_access_integration",
        }

    def test_access_only_bs_reaches_cloud_without_changing_mec_count(self):
        with tempfile.TemporaryDirectory(prefix="access_deployment_") as tmp:
            scheduler = create_comparison_scheduler(
                "random",
                output_dir=tmp,
                train_mode=False,
                seed=23,
                logger=lambda *_: None,
            )
            scheduler.policy.select_action = (
                lambda _state, mask: ACTION_CLOUD
                if int(mask[ACTION_CLOUD]) == 1
                else next(index for index, enabled in enumerate(mask) if enabled)
            )
            simulator = Simulator(
                scheduler,
                output_dir=tmp,
                workload=self._one_task_workload(),
                deployment_profile="fr1_density_sweep_16",
            )
            self.assertEqual(len(simulator.access_points), 16)
            self.assertEqual(
                sum(server.tier == "MEC" for server in simulator.servers),
                2,
            )

            # The existing handover checkpoint has the legacy six-point input
            # dimension.  This test exercises deployment wiring, so suppress its
            # optional load and place the device exactly at a new BS.
            simulator.mobility.handover_scheduler.load = lambda: None
            access_point = simulator.access_points[0]
            device = simulator.mobility.entities[0]
            device.mobility = None
            device.x, device.y = access_point.x, access_point.y
            device.position = [device.x, device.y]
            device.attached_server = access_point

            simulator.run(train_mode=False, progress_callback=None)
            self.assertEqual(len(simulator.realized_execution_by_task_id), 1)
            execution = next(iter(simulator.realized_execution_by_task_id.values()))
            self.assertTrue(execution.application_completed)
            self.assertEqual(execution.network_status.value, "delivered")
            self.assertGreater(execution.packet_count, 0)
            self.assertGreater(execution.packet_hop_count, 0)

            result_path = Path(tmp) / "offloading" / "random" / "results.csv"
            with result_path.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle, delimiter=";"))
            self.assertTrue(row["wireless_ap"].startswith("BS_"))
            self.assertEqual(row["processing_server"], "Cloud_1")
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["network_status"], "delivered")

    def test_deployed_ground_access_layer_is_used_as_wireless_candidate(self):
        workload = self._one_task_workload()
        workload["start_devices"] = 1
        workload["max_devices"] = 1
        with tempfile.TemporaryDirectory(prefix="access_candidate_") as tmp:
            scheduler = create_comparison_scheduler(
                "random",
                output_dir=tmp,
                train_mode=False,
                seed=31,
                logger=lambda *_: None,
            )
            simulator = Simulator(
                scheduler,
                output_dir=tmp,
                workload=workload,
                deployment_profile="fr1_density_sweep_16",
            )
            simulator.mobility.handover_scheduler.load = lambda: None

            # The handover layer may select a ground BS or UAV-BS, but must
            # never bypass the explicit ground access layer to MEC compute.
            candidates = simulator.mobility._attachable_servers()
            self.assertTrue(candidates)
            self.assertTrue(
                all(
                    bool(getattr(server, "is_access_only", False))
                    or str(getattr(server, "tier", "")).upper() == "UAV_BS"
                    for server in candidates
                )
            )
            simulator.run(train_mode=False)
            attached = simulator.mobility.entities[0].attached_server
            self.assertNotEqual(getattr(attached, "name", ""), "MEC_1")
            self.assertNotEqual(getattr(attached, "name", ""), "MEC_2")

    def test_legacy_simulator_can_activate_interactive_access_layer_before_run(self):
        # This test starts from the empty (legacy) layout and then activates the
        # interactive access layer, so force legacy_sparse rather than relying on
        # the owner-set default deployment_profile (config.py §1), which may be a
        # coverage profile.
        from config.config import SIMULATION
        previous_profile = SIMULATION["deployment_profile"]
        SIMULATION["deployment_profile"] = "legacy_sparse"
        try:
            with tempfile.TemporaryDirectory(prefix="access_activation_") as tmp:
                scheduler = create_comparison_scheduler(
                    "random",
                    output_dir=tmp,
                    train_mode=False,
                    seed=37,
                    logger=lambda *_: None,
                )
                simulator = Simulator(
                    scheduler,
                    output_dir=tmp,
                    workload=self._one_task_workload(),
                )
                self.assertEqual(simulator.access_points, [])
                simulator.mobility.handover_scheduler.load = lambda: None
                simulator.activate_deployment_profile("fr1_density_sweep_16")
                self.assertEqual(len(simulator.access_points), 16)
                self.assertEqual(sum(server.tier == "MEC" for server in simulator.servers), 2)
                simulator.run(train_mode=False)
        finally:
            SIMULATION["deployment_profile"] = previous_profile


if __name__ == "__main__":
    unittest.main()
