"""The task metric bundle must keep the exact canonical measurements."""

import unittest

from config.tariffs import TARIFF_PROFILES
from metrics import calculate_task_delay, calculate_task_energy, compose_task_metrics
from metrics.cost import AccountingPerspective, measure_cost
from network import ChannelResult


class TaskMetricBundleTests(unittest.TestCase):
    """Downstream readers receive the same objects, not rebuilt formulas."""

    def test_bundle_preserves_result_identity_and_channel_attempt(self):
        channel = ChannelResult(
            model_id="test-radio",
            sinr_db=10.0,
            achievable_rate_bps=1_000_000.0,
            outage=False,
            packet_error_probability=0.0,
            propagation_delay_s=0.001,
            rx_power_dbm=-70.0,
        )
        delay = calculate_task_delay(
            handover_delay_s=0.002,
            tier_constant_delay_s=0.005,
            processing_delay_s=0.010,
        )
        energy = calculate_task_energy(
            device_tx_energy_j=0.1, local_execution=False
        )
        operator_cost = measure_cost(
            {"grid_electricity": 0.0},
            TARIFF_PROFILES,
            accounting_perspective=AccountingPerspective.OPERATOR_COST,
        )
        consumer_price = measure_cost(
            {"edge_compute_service": 0.0},
            TARIFF_PROFILES,
            accounting_perspective=AccountingPerspective.CONSUMER_PRICE,
        )

        result = compose_task_metrics(
            channel_results=(channel,),
            delay=delay,
            energy=energy,
            operator_cost=operator_cost,
            consumer_price=consumer_price,
        )

        self.assertIs(result.channel_results[0], channel)
        self.assertIs(result.delay, delay)
        self.assertIs(result.energy, energy)
        self.assertIs(result.operator_cost, operator_cost)
        self.assertIs(result.consumer_price, consumer_price)


if __name__ == "__main__":
    unittest.main()
