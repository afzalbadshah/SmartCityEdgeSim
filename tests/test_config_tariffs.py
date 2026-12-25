"""Tests for config/tariffs.py (Task 33 / R3 tariff DATA).

Verifies contract §14: explicit currency/basis/scope/effective-version/rounding,
provenance, full-precision prices, the (basis, scope) double-count guard, and deep
immutability.
"""

import unittest

from config import tariffs
from config._provenance import MATURITIES

PROV_FIELDS = {"source_id", "source_uri", "source_version", "valid_from",
               "valid_to", "validity_notes", "maturity"}


class TestTariffProfiles(unittest.TestCase):
    def test_required_fields_present(self):
        for name, t in tariffs.TARIFF_PROFILES.items():
            with self.subTest(tariff=name):
                self.assertEqual(set(t), tariffs.REQUIRED_KEYS)
                self.assertEqual(t["currency_code"], "USD")
                self.assertIn(t["price_basis"], tariffs.PRICE_BASES)
                self.assertGreaterEqual(t["price_per_unit"], 0.0)
                self.assertTrue(t["applicability_scope"])
                self.assertTrue(t["effective_version"])
                self.assertTrue(t["effective_date"])
                self.assertTrue(t["rounding_rule"])

    def test_no_overlapping_basis_scope(self):
        # §14 double-count guard: (price_basis, applicability_scope) unique.
        seen = set()
        for t in tariffs.TARIFF_PROFILES.values():
            key = (t["price_basis"], t["applicability_scope"])
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_full_precision_retained(self):
        # The stored price is NOT rounded (rounding is presentation-only).
        self.assertEqual(tariffs.get_tariff("grid_electricity")["price_per_unit"], 3.6e-8)
        self.assertEqual(tariffs.get_tariff("wan_egress_transport")["price_per_unit"], 9.0e-11)

    def test_provenance_and_maturity(self):
        for name, t in tariffs.TARIFF_PROFILES.items():
            prov = t["provenance"]
            self.assertEqual(set(prov), PROV_FIELDS)
            self.assertIn(prov["maturity"], MATURITIES)
            self.assertTrue(prov["source_id"])

    def test_no_default_falsely_validated(self):
        for t in tariffs.TARIFF_PROFILES.values():
            self.assertNotEqual(t["provenance"]["maturity"], "validated")

    def test_electricity_is_experimental(self):
        # EIA is a price dataset, not a technical standard (Codex review).
        self.assertEqual(tariffs.get_tariff("grid_electricity")["provenance"]["maturity"],
                         "experimental")

    def test_accounting_perspective_present_and_separable(self):
        for t in tariffs.TARIFF_PROFILES.values():
            self.assertIn(t["accounting_perspective"], tariffs.ACCOUNTING_PERSPECTIVES)
        op = tariffs.tariff_ids_by_perspective("operator_cost")
        cons = tariffs.tariff_ids_by_perspective("consumer_price")
        # Perspectives partition the catalog (no overlap) — so a total never sums across.
        self.assertEqual(set(op) & set(cons), set())
        self.assertEqual(set(op) | set(cons), set(tariffs.TARIFF_PROFILES))
        self.assertIn("grid_electricity", op)
        self.assertIn("wan_egress_transport", cons)

    def test_deep_immutable(self):
        t = tariffs.get_tariff("grid_electricity")
        with self.assertRaises(TypeError):
            t["price_per_unit"] = 0.0
        with self.assertRaises(TypeError):
            t["provenance"]["maturity"] = "validated"

    def test_get_tariff_unknown_raises(self):
        with self.assertRaises(KeyError):
            tariffs.get_tariff("free_lunch")


if __name__ == "__main__":
    unittest.main()
