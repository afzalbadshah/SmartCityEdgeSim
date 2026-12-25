import unittest
from decimal import Decimal

from config.tariffs import TARIFF_PROFILES, get_tariff
from metrics import (
    AccountingPerspective,
    CostLine,
    CostSnapshot,
    PriceBasis,
    TariffProfile,
    calculate_cost_line,
    measure_cost,
    round_cost_for_presentation,
)


class CostFormulaTests(unittest.TestCase):
    def test_tariff_mapping_becomes_typed_immutable_profile(self):
        profile = TariffProfile.from_mapping(get_tariff("grid_electricity"))

        self.assertEqual(profile.price_basis, PriceBasis.JOULE)
        self.assertEqual(
            profile.accounting_perspective,
            AccountingPerspective.OPERATOR_COST,
        )
        with self.assertRaises(TypeError):
            profile.provenance["maturity"] = "validated"

    def test_small_cost_is_not_rounded_inside_formula(self):
        line = calculate_cost_line(
            get_tariff("radio_access_transport"),
            measured_quantity=59,
        )

        self.assertEqual(line.unrounded_cost, 59 * 1.0e-11)
        self.assertGreater(line.unrounded_cost, 0.0)

    def test_operator_cost_combines_only_operator_tariffs(self):
        measurement = measure_cost(
            {
                "grid_electricity": 1000.0,
                "radio_access_transport": 2000,
            },
            TARIFF_PROFILES,
            accounting_perspective="operator_cost",
        )

        self.assertTrue(measurement.complete)
        self.assertIsNotNone(measurement.snapshot)
        self.assertAlmostEqual(
            measurement.snapshot.total_unrounded_cost,
            (1000.0 * 3.6e-8) + (2000 * 1.0e-11),
        )

    def test_cross_perspective_total_is_rejected(self):
        with self.assertRaises(ValueError):
            measure_cost(
                {
                    "grid_electricity": 1000.0,
                    "cloud_compute_service": 1.0,
                },
                TARIFF_PROFILES,
                accounting_perspective="operator_cost",
            )

    def test_snapshot_constructor_rejects_mixed_perspectives(self):
        operator = calculate_cost_line(
            get_tariff("grid_electricity"), measured_quantity=1.0
        )
        consumer = calculate_cost_line(
            get_tariff("cloud_compute_service"), measured_quantity=1.0
        )

        with self.assertRaises(ValueError):
            CostSnapshot(
                accounting_perspective=AccountingPerspective.OPERATOR_COST,
                currency_code="USD",
                lines=(operator, consumer),
            )

    def test_missing_tariff_is_incomplete_not_zero(self):
        measurement = measure_cost(
            {"missing_transport_tariff": 1000},
            TARIFF_PROFILES,
            accounting_perspective="operator_cost",
        )

        self.assertFalse(measurement.complete)
        self.assertIsNone(measurement.snapshot)
        self.assertIn("missing_transport_tariff", measurement.incomplete_reason)

    def test_rounding_is_presentation_only_and_half_even(self):
        self.assertEqual(
            round_cost_for_presentation(0.005, rounding_rule="half_even_2dp_usd"),
            Decimal("0.00"),
        )
        self.assertEqual(
            round_cost_for_presentation(0.015, rounding_rule="half_even_2dp_usd"),
            Decimal("0.02"),
        )

    def test_cost_line_rejects_inconsistent_product(self):
        with self.assertRaises(ValueError):
            CostLine(
                tariff_id="bad",
                currency_code="USD",
                price_basis=PriceBasis.JOULE,
                applicability_scope="test",
                accounting_perspective=AccountingPerspective.OPERATOR_COST,
                measured_quantity=2.0,
                price_per_unit=3.0,
                unrounded_cost=5.0,
            )


if __name__ == "__main__":
    unittest.main()
