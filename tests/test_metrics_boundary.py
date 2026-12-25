"""Regression guards for the staged ``metrics`` package migration (Task 28)."""

import subprocess
import sys
import unittest
from pathlib import Path

import metrics
from config import metrics as legacy_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestMetricsPackageBoundary(unittest.TestCase):
    def test_package_publishes_only_verified_formulas(self):
        self.assertEqual(
            metrics.__all__,
            (
                "ApplicationObservation",
                "AccountingPerspective",
                "ComputeEnergyBreakdown",
                "IncrementalComputeEnergyBreakdown",
                "CostLine",
                "CostMeasurement",
                "CostSnapshot",
                "DelayDistribution",
                "KpiSnapshot",
                "PacketDelayBreakdown",
                "PacketRouteDelay",
                "TaskDelayBreakdown",
                "TaskEnergyBreakdown",
                "TaskMetrics",
                "PriceBasis",
                "RadioEnergyBreakdown",
                "RadioPacketEnergyModel",
                "SixGChannelModel",
                "TariffProfile",
                "TransportEnergyBreakdown",
                "TransportPacketEnergyModel",
                "UavEnergyBreakdown",
                "aggregate_kpis",
                "aggregate_cost_lines",
                "calculate_task_delay",
                "calculate_task_energy",
                "compose_task_metrics",
                "calculate_cost_line",
                "compute_energy",
                "energy_from_power_duration_j",
                "incremental_compute_energy",
                "linear_cost",
                "observe_route",
                "packet_delay_breakdown",
                "packet_radio_energy",
                "packet_route_delay",
                "percentile_type7",
                "propagation_delay_s",
                "radio_energy",
                "measure_cost",
                "round_cost_for_presentation",
                "route_completion_delay_s",
                "serialization_delay_s",
                "transmission_delay_s",
                "sum_costs",
                "sum_delay_components_s",
                "transport_energy",
                "uav_energy",
            ),
        )
        self.assertIs(metrics.SixGChannelModel, metrics.channel.SixGChannelModel)
        self.assertFalse(hasattr(metrics, "calculate_total_delay"))
        self.assertFalse(hasattr(metrics, "calculate_total_cost"))

    def test_import_does_not_eagerly_load_legacy_metrics(self):
        check = (
            "import sys; import metrics; "
            "raise SystemExit(1 if 'config.metrics' in sys.modules else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", check],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)

    def test_current_legacy_consumer_surface_remains_available(self):
        # Names imported today by core/simulator.py, scheduler/common_state.py,
        # mobility/mobile_entity.py, and mobility/handover_scheduler.py.  This
        # guard prevents a staged facade migration from silently breaking an
        # evaluator while each formula receives its own correctness tests.
        required_callables = {
            "air_ground_path_loss_exponent",
            "calculate_MEC_energy",
            "calculate_Metro_energy",
            "calculate_backbone_energy",
            "calculate_cloud_energy",
            "calculate_device_rx_energy",
            "calculate_device_tx_energy",
            "calculate_infra_compute_energy",
            "calculate_interference_power_dbm",
            "calculate_local_compute_energy",
            "calculate_processing_cost",
            "calculate_rssi_dbm",
            "calculate_sinr_db",
            "calculate_transmission_cost",
            "calculate_transmission_delay",
            "propagation_components_ms",
            "select_best_server_by_rssi",
            "transmission_components_ms",
        }
        missing = sorted(
            name
            for name in required_callables
            if not callable(getattr(legacy_metrics, name, None))
        )
        self.assertEqual(missing, [])

    def test_dimensionally_clear_legacy_primitives_are_unchanged(self):
        # These narrow identities are physically interpretable and do not freeze
        # the known wireless-delay, infrastructure-energy, or tariff defects.
        self.assertEqual(
            legacy_metrics.calculate_device_tx_energy(
                data_kb=999.0,
                tx_power_w=2.0,
                tx_delay_ms=250.0,
            ),
            0.5,
        )
        self.assertEqual(
            legacy_metrics.calculate_local_compute_energy(
                local_power_w=4.0,
                processing_ms=125.0,
            ),
            0.5,
        )
        self.assertEqual(
            legacy_metrics.calculate_cpu_utilization(
                available_cpu=25.0,
                total_cpu=100.0,
            ),
            75.0,
        )
        self.assertEqual(
            legacy_metrics.calculate_task_failure_rate(
                total_tasks=20,
                failed_tasks=5,
            ),
            25.0,
        )


if __name__ == "__main__":
    unittest.main()
