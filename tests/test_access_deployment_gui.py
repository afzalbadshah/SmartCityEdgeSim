"""Regression checks for the access-only Live Map representation."""

import unittest

from config.config import SIMULATION
from entities.access_point import AccessPoint
from live.tiers import TIER_COLORS, tier_from_server_obj


class AccessDeploymentGuiTests(unittest.TestCase):
    def test_interactive_default_creates_a_visible_access_layer(self):
        # deployment_profile is an owner-set run knob (config.py §1) and may be a
        # coverage profile; only require that a real deployment profile is active.
        self.assertIn(SIMULATION["deployment_profile"],
                      ("legacy_sparse", "fr1_density_sweep_16", "fr1_city_coverage"))
        self.assertEqual(SIMULATION["interactive_deployment_profile"], "fr1_density_sweep_16")

    def test_access_point_has_a_distinct_display_category(self):
        access_point = AccessPoint(
            name="BS_1",
            index=0,
            x=100.0,
            y=200.0,
            z=25.0,
            profile_id="nr-fr1-access",
            compute_anchor_id="MEC_1",
        )
        self.assertEqual(tier_from_server_obj(access_point), "ACCESS_POINT")
        self.assertIn("ACCESS_POINT", TIER_COLORS)
        self.assertNotEqual(TIER_COLORS["ACCESS_POINT"], TIER_COLORS["MEC"])


if __name__ == "__main__":
    unittest.main()
