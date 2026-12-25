"""Dimensional and delegation gates for metrics consolidation Task 63."""

import unittest
from unittest.mock import patch

from config import metrics as legacy_metrics
from metrics.cost import linear_cost, sum_costs
from metrics.delay import (
    propagation_delay_s,
    serialization_delay_s,
    sum_delay_components_s,
)
from metrics.energy import energy_from_power_duration_j
from network.contracts import (
    ChannelRequest,
    Direction,
    HeaderStack,
    LinkProfile,
)
from network.links import SharedLink
from network.wired import FixedRateChannelModel


class TestCanonicalScalarFormulas(unittest.TestCase):
    def test_serialization_uses_bytes_and_bits_per_second(self):
        self.assertAlmostEqual(
            serialization_delay_s(data_bytes=1_500, bit_rate_bps=12_000_000.0),
            0.001,
        )
        self.assertGreater(
            serialization_delay_s(data_bytes=3_000, bit_rate_bps=12_000_000.0),
            serialization_delay_s(data_bytes=1_500, bit_rate_bps=12_000_000.0),
        )

    def test_propagation_uses_metres_and_metres_per_second(self):
        self.assertAlmostEqual(
            propagation_delay_s(
                distance_m=300_000.0,
                propagation_speed_m_s=300_000_000.0,
            ),
            0.001,
        )

    def test_delay_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            serialization_delay_s(data_bytes=1.5, bit_rate_bps=1.0)
        with self.assertRaises(ValueError):
            serialization_delay_s(data_bytes=1, bit_rate_bps=0.0)
        with self.assertRaises(ValueError):
            propagation_delay_s(distance_m=-1.0, propagation_speed_m_s=1.0)
        with self.assertRaises(ValueError):
            sum_delay_components_s(0.1, -0.1)

    def test_power_duration_is_the_energy_authority(self):
        self.assertEqual(
            energy_from_power_duration_j(power_w=2.0, duration_s=0.25),
            0.5,
        )
        with self.assertRaises(ValueError):
            energy_from_power_duration_j(power_w=-1.0, duration_s=1.0)

    def test_linear_cost_is_full_precision_and_sum_is_validated(self):
        first = linear_cost(measured_quantity=250.0, price_per_unit=0.004)
        second = linear_cost(measured_quantity=2.0, price_per_unit=0.125)
        self.assertEqual(first, 1.0)
        self.assertEqual(sum_costs(first, second), 1.25)
        with self.assertRaises(ValueError):
            linear_cost(measured_quantity=1.0, price_per_unit=-0.01)


class TestLegacyFacadeDelegation(unittest.TestCase):
    def test_wireless_delay_converts_units_and_fixes_factor_of_1000(self):
        with patch.object(
            legacy_metrics,
            "estimate_wireless_link_capacity_mbps",
            return_value=10.0,
        ):
            # 1 decimal KB = 8,000 bits; at 10 Mbit/s this is 0.8 ms.
            self.assertAlmostEqual(
                legacy_metrics.calculate_wireless_transmission_delay(
                    data_kb=1.0,
                    distance_m=100.0,
                ),
                0.8,
            )

    def test_wireless_facade_delegates_with_canonical_units(self):
        with (
            patch.object(
                legacy_metrics,
                "estimate_wireless_link_capacity_mbps",
                return_value=20.0,
            ),
            patch.object(
                legacy_metrics,
                "_serialization_delay_s",
                return_value=0.125,
            ) as canonical_formula,
        ):
            result_ms = legacy_metrics.calculate_wireless_transmission_delay(
                data_kb=2.5,
                distance_m=50.0,
            )

        canonical_formula.assert_called_once_with(
            data_bytes=2_500,
            bit_rate_bps=20_000_000.0,
        )
        self.assertEqual(result_ms, 125.0)

    def test_legacy_power_and_cost_results_keep_their_public_units(self):
        self.assertEqual(
            legacy_metrics.calculate_device_tx_energy(
                data_kb=999.0,
                tx_power_w=2.0,
                tx_delay_ms=250.0,
            ),
            0.5,
        )
        self.assertEqual(
            legacy_metrics.calculate_transmission_cost(250.0, 0.004),
            1.0,
        )
        self.assertEqual(
            legacy_metrics.calculate_total_cost(250.0, 2.0, 0.004, 0.125),
            1.25,
        )


class TestPacketPathDelegation(unittest.TestCase):
    def setUp(self):
        self.profile = LinkProfile(
            profile_id="test-wired",
            technology="Ethernet over fibre",
            generation="reference",
            band="wired",
            nominal_bit_rate_bps=1_000_000.0,
            network_mtu_bytes=1_500,
            propagation_speed_m_s=200_000_000.0,
            shared_resource_id="test-resource",
            header_stack=HeaderStack(link_header_bytes=14, link_trailer_bytes=4),
            channel_model_id="fixed-rate-wired-v1",
        )

    def test_shared_link_calls_canonical_transmission_formula(self):
        link = SharedLink(self.profile)
        with patch("network.links.transmission_delay_s", return_value=0.25) as formula:
            reservation = link.reserve(
                requested_at_s=0.0,
                on_wire_bytes=1_000,
            )

        formula.assert_called_once_with(
            on_wire_bytes=1_000,
            achievable_rate_bps=1_000_000.0,
        )
        self.assertEqual(reservation.serialization_delay_s, 0.25)

    def test_wired_channel_calls_canonical_propagation_formula(self):
        model = FixedRateChannelModel(self.profile)
        request = ChannelRequest(
            link_profile_id=self.profile.profile_id,
            hop_id="hop-1",
            distance_m=10_000.0,
            requested_at_s=0.0,
            on_wire_bytes=1_000,
            direction=Direction.BACKHAUL,
            tx_power_w=0.0,
        )
        with patch("network.wired.propagation_delay_s", return_value=0.5) as formula:
            result = model.evaluate(request)

        formula.assert_called_once_with(
            distance_m=10_000.0,
            propagation_speed_m_s=200_000_000.0,
        )
        self.assertEqual(result.propagation_delay_s, 0.5)


if __name__ == "__main__":
    unittest.main()
