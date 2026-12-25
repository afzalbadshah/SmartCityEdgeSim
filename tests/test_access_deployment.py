"""Tests for independent access-density deployment composition."""

import unittest

from config.deployment import DeploymentProfile, get_deployment_profile
from config.topology import get_topology
from core.deployment_builder import build_deployed_topology
from network import PhysicalTopology


class DeploymentProfileTests(unittest.TestCase):
    def test_named_profiles_validate_and_keep_mec_independent(self):
        sparse = get_deployment_profile("legacy_sparse")
        dense = get_deployment_profile("fr1_city_coverage")

        self.assertEqual(sparse.ground_bs_count, 0)
        self.assertEqual(dense.ground_bs_count, 81)
        self.assertEqual(sparse.access_generation, "5G")
        self.assertEqual(
            get_deployment_profile("experimental_6g_sla_16").access_generation,
            "6G",
        )
        self.assertNotIn("num_datacenters", dense.__slots__)

    def test_invalid_profile_values_are_rejected(self):
        with self.assertRaises(ValueError):
            DeploymentProfile("bad", -1)
        with self.assertRaises(ValueError):
            DeploymentProfile("bad", 1, ground_bs_height_m=-1.0)
        with self.assertRaises(ValueError):
            DeploymentProfile("bad", 1, placement_strategy="random")
        with self.assertRaises(ValueError):
            DeploymentProfile("bad", 1, access_generation="7G")


class DeployedTopologyTests(unittest.TestCase):
    def test_legacy_profile_is_byte_for_byte_shape_compatible(self):
        deployment = get_deployment_profile("legacy_sparse")
        result = build_deployed_topology(
            "smartcity_default",
            get_topology("smartcity_default"),
            deployment,
        )
        topology = PhysicalTopology.from_mapping(result.profile_id, result.mapping)

        self.assertEqual(result.profile_id, "smartcity_default")
        self.assertEqual(result.access_points, ())
        self.assertEqual(len(topology.nodes), 9)

    def test_access_points_have_resources_and_routes_to_each_action_tier(self):
        deployment = get_deployment_profile("fr1_density_sweep_16")
        result = build_deployed_topology(
            "smartcity_default",
            get_topology("smartcity_default"),
            deployment,
        )
        topology = PhysicalTopology.from_mapping(result.profile_id, result.mapping)

        self.assertEqual(len(result.access_points), 16)
        self.assertEqual(
            sum(node.kind.value == "access_tower" for node in topology.nodes),
            16,
        )
        for access_point in result.access_points:
            node = topology.node(access_point.name)
            self.assertEqual(node.kind.value, "access_tower")
            self.assertEqual(node.profile_id, "nr-fr1-access")
            self.assertEqual(access_point.compute_anchor_id, "MEC_1" if access_point.y > 5000 else "MEC_2")
            for destination in ("MEC_1", "MEC_2", "Metro_1", "Cloud_1", "UAV_BS_1"):
                routes = [
                    route
                    for route in topology.routes
                    if route.source_node_id == access_point.name
                    and route.destination_node_id == destination
                ]
                self.assertEqual(len(routes), 1, (access_point.name, destination))


if __name__ == "__main__":
    unittest.main()
