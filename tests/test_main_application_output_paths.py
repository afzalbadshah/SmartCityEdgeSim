"""Regression tests for phase-specific application output roots."""

import os
import unittest

import applications.MainApplication as app
from scheduler.common import common_config


class TestMainApplicationOutputPaths(unittest.TestCase):
    def test_evaluation_uses_evaluation_root(self):
        original = app.cfg.RUN_TRAINING
        try:
            app.cfg.RUN_TRAINING = False
            app.RUNTIME.clear()
            app._refresh_runtime_flags()

            expected = os.path.join(app.ROOT_DIR, "output", "evaluation")
            self.assertEqual(app._phase_output_dir(), expected)
            self.assertEqual(common_config.OUTPUT_DIR, expected)
        finally:
            app.cfg.RUN_TRAINING = original
            app.RUNTIME.clear()
            app._refresh_runtime_flags()

    def test_training_uses_exploration_root(self):
        original = app.cfg.RUN_TRAINING
        try:
            app.cfg.RUN_TRAINING = True
            app.RUNTIME.clear()
            app._refresh_runtime_flags()

            expected = os.path.join(app.ROOT_DIR, "output", "exploration")
            self.assertEqual(app._phase_output_dir(), expected)
            self.assertEqual(common_config.OUTPUT_DIR, expected)
        finally:
            app.cfg.RUN_TRAINING = original
            app.RUNTIME.clear()
            app._refresh_runtime_flags()


if __name__ == "__main__":
    unittest.main()