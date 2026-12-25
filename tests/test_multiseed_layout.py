"""Tests for the multi-seed campaign layout in applications/MainApplication.py
(Task 57): seed-folder naming, job fan-out, and manifest provenance. These test
the pure orchestration helpers; only the weight-file test runs tiny simulations.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

import applications.MainApplication as app
import config.config as cfg
from config.evaluation import get_evaluation_plan, resolved_seeds


class TestSeedDir(unittest.TestCase):
    def test_seed_dir_is_one_based(self):
        self.assertTrue(app._seed_dir("/x/evaluation", 0).endswith(os.path.join("evaluation", "seed_1")))
        self.assertTrue(app._seed_dir("/x/evaluation", 2).endswith(os.path.join("evaluation", "seed_3")))


class TestBuildJobs(unittest.TestCase):
    def test_job_fanout_and_isolation(self):
        models = ["random", "dqn"]
        seeds = resolved_seeds("default", purpose="eval", count=3)
        phase = os.path.join("root", "evaluation")
        jobs = app._build_jobs(models, seeds, train=False, phase_dir=phase)

        self.assertEqual(len(jobs), len(seeds) * len(models))  # full grid
        # Each seed maps to its own folder; each job carries the right seed value.
        # Run settings (workload, models) are read from config.py §1 by the worker,
        # so a job only carries model/seed/output — no duplicated config fields.
        for job in jobs:
            self.assertEqual(job["output_dir"], app._seed_dir(phase, job["seed_index"]))
            self.assertEqual(job["seed"], seeds[job["seed_index"]])
            self.assertFalse(job["train"])
            self.assertNotIn("overrides", job)     # config not duplicated into jobs
            self.assertNotIn("run_models", job)
        # Distinct (seed, model) pairs, no collisions.
        pairs = {(j["seed_index"], j["model_name"]) for j in jobs}
        self.assertEqual(len(pairs), len(jobs))


class TestManifest(unittest.TestCase):
    def test_manifest_records_seeds_and_methodology(self):
        tmp = tempfile.mkdtemp(prefix="ms57_")
        plan = get_evaluation_plan("default")
        seeds = resolved_seeds(plan, purpose="eval")
        path = app._write_manifest(tmp, ["random", "dqn"], seeds, train=False, plan=plan)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(data["master_seed"], plan["master_seed"])
        self.assertEqual(data["repetitions"], len(seeds))
        self.assertEqual(data["seed_purpose"], "eval")
        self.assertEqual(set(data["seeds"].values()), set(seeds))
        self.assertEqual(data["aggregate_metric"], plan["aggregate_metric"])
        self.assertEqual(data["confidence_interval_method"], plan["confidence_interval_method"])
        self.assertIn("models", data)


class TestTrainedWeights(unittest.TestCase):
    def test_seeds_and_models_never_share_a_weight_file(self):
        from core.simulator import Simulator
        from scheduler.common.comparison_runner import create_comparison_scheduler, trained_weights_dir

        self.assertNotEqual(trained_weights_dir(0), trained_weights_dir(1))
        workload = {**cfg.EVAL_WORKLOAD, "start_devices": 6, "max_devices": 6, "rounds": 2}
        root = Path(tempfile.mkdtemp(prefix="weights_"))
        for seed_index in (0, 1):
            folder = root / trained_weights_dir(seed_index).name
            for model in ("dqn", "ppo"):
                scheduler = create_comparison_scheduler(
                    model, output_dir=root / "out", train_mode=True, seed=seed_index,
                    logger=lambda _message: None, weights_dir=folder)
                Simulator(scheduler, output_dir=root / "out", workload=workload).run(train_mode=True)
        expected = {
            f"seed_{seed}/{model}_{kind}"
            for seed in (1, 2) for model in ("dqn", "ppo")
            for kind in ("comparison_policy.pt", "handover_actor.pth", "handover_critic.pth")
        }
        written = {p.relative_to(root).as_posix() for p in root.glob("seed_*/*")}
        self.assertEqual(written, expected)

        # Evaluation repetition 2 loads exactly what training repetition 2 saved.
        messages = []
        evaluated = create_comparison_scheduler(
            "dqn", output_dir=root / "out", train_mode=False, seed=99,
            logger=messages.append, weights_dir=root / "seed_2")
        saved = torch.load(root / "seed_2" / "dqn_comparison_policy.pt", weights_only=True)["dqn"]
        for name, value in evaluated.policy.net.state_dict().items():
            self.assertTrue(torch.equal(value, saved[name]))
        self.assertEqual(messages, [])

    def test_missing_weights_are_reported(self):
        from scheduler.common.comparison_runner import create_comparison_scheduler

        messages = []
        create_comparison_scheduler(
            "dqn", output_dir=tempfile.mkdtemp(), train_mode=False, seed=1,
            logger=messages.append, weights_dir=Path(tempfile.mkdtemp()) / "seed_9")
        self.assertEqual(len(messages), 1)
        self.assertIn("seed_9", messages[0])


if __name__ == "__main__":
    unittest.main()
