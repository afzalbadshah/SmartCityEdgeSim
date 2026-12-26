"""Regression checks for the access-only Live Map representation."""

import os
import tempfile
import tkinter as tk
import unittest
from types import SimpleNamespace

from config.config import SIMULATION
from entities.access_point import AccessPoint
from live.renderers import (
    Assets,
    BuildingRenderer,
    DeviceRenderer,
    GroundRenderer,
    Layout,
    RoadRenderer,
    ServerRenderer,
    SkyBackground,
)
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


class MissingIconTests(unittest.TestCase):
    def test_map_draws_and_drags_plain_shapes_without_icons(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"no display available: {error}")
        self.addCleanup(root.destroy)
        root.withdraw()
        canvas = tk.Canvas(root, width=800, height=600)
        # A hidden window stays 1 px wide, so report the intended size.
        canvas.winfo_width = lambda: 800
        canvas.winfo_height = lambda: 600
        area = {"xmin": 0.0, "xmax": 10_000.0, "ymin": 0.0, "ymax": 10_000.0}
        with tempfile.TemporaryDirectory() as folder:
            os.mkdir(os.path.join(folder, "assets"))
            assets = Assets(folder)
        self.assertEqual(assets._source, {})

        layout = Layout(canvas, 0.0, 10_000.0, 0.0, 10_000.0)
        servers = [
            SimpleNamespace(name=f"{tier}_1", tier=tier, x=x, y=5_000.0)
            for tier, x in (("MEC", 2_000.0), ("UAV_BS", 4_000.0), ("Metro", 6_000.0), ("Cloud", 9_000.0))
        ]
        devices = [
            SimpleNamespace(id=index, mobility_kind=kind, device_type="", x=1_000.0 * (index + 1), y=3_000.0)
            for index, kind in enumerate(("vehicle", "uav", "pedestrian", "stationary"))
        ]
        layers = [
            SkyBackground(canvas),
            GroundRenderer(canvas, layout, area),
            BuildingRenderer(canvas, layout, area, assets),
            RoadRenderer(canvas, layout, area, assets),
        ]
        device_layer = DeviceRenderer(canvas, layout, lambda _device: "#123456", assets)
        server_layer = ServerRenderer(canvas, layout, assets)
        for _frame in range(3):
            for layer in layers:
                layer.draw()
            device_layer.draw(devices)
            server_layer.draw(servers)

        self.assertEqual({canvas.type(item) for item in server_layer.icon_items.values()}, {"rectangle"})
        self.assertEqual(len(device_layer.items), len(devices))
        self.assertFalse(any(entry["icon"] for entry in device_layer.items.values()))

        # Setup mode lets the user drag a server; the square follows the mouse.
        key = next(k for k in server_layer.icon_items if "MEC" in str(k))
        item = server_layer.icon_items[key]
        left, top, right, bottom = canvas.coords(item)
        start = SimpleNamespace(x=(left + right) / 2, y=(top + bottom) / 2)
        server_layer.enable_drag(True)
        canvas.addtag_withtag("current", item)
        server_layer._on_down(start)
        server_layer._on_move(SimpleNamespace(x=start.x + 30, y=start.y + 20))
        for new, old in zip(canvas.coords(item), (left + 30, top + 20, right + 30, bottom + 20)):
            self.assertAlmostEqual(new, old)


if __name__ == "__main__":
    unittest.main()
