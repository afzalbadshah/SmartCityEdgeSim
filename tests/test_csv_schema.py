"""Task 52 schema tests: canonical resource, consumer-price, disjoint-energy, and
perspective-safe CSV reporting, plus full-precision server_results.

`test_schema_and_formats` is a fast static check. `test_live_csv_values` runs one
tiny deterministic evaluation and checks the new columns are populated and
internally consistent against the realized execution.
"""

import csv
import os
import tempfile
import unittest

from scheduler.common.comparison_runner import ComparisonRunner
from core.reporter import TASK_FIELDS

NEW_DETAIL_COLUMNS = (
    "compute_work_cycles", "allocated_compute_rate_cycles_per_s",
    "memory_working_set_bytes", "storage_footprint_bytes", "input_payload_bytes",
    "resource_conversion_profile_id", "local_compute_capacity_cycles_per_s",
    "consumer_compute_price", "consumer_price_perspective",
    "consumer_price_complete", "consumer_price_incomplete_reason",
    "compute_it_energy_j",
    "sla_profile_id", "sla_generation", "radio_latency_target_ms",
    "application_deadline_ms", "sla_maturity", "sla_source_id",
)


class TestCsvSchemaStatic(unittest.TestCase):
    def test_schema_and_formats(self):
        # New detailed-CSV columns exist, and existing columns are preserved.
        for col in NEW_DETAIL_COLUMNS:
            self.assertIn(col, ComparisonRunner.FIELDNAMES, f"missing detail column {col}")
        for kept in ("cost", "cost_accounting_perspective", "on_wire_bytes",
                     "infra_compute_energy_j", "facility_overhead_energy_j"):
            self.assertIn(kept, ComparisonRunner.FIELDNAMES)
        # server_results monetary/energy fields keep full precision (Task 52).
        fmt = {key: f for key, _label, f in TASK_FIELDS}
        for key in ("tx_cost", "proc_cost", "energy"):
            self.assertEqual(fmt[key], "{:.10g}", f"{key} must retain full precision")


class TestLiveCsvValues(unittest.TestCase):
    def test_live_csv_values(self):
        import config.config as cfg
        from scheduler.common import common_config
        from scheduler.common.comparison_runner import create_comparison_scheduler
        from scheduler.common.policy_utils import set_global_seed
        from core.simulator import Simulator

        tmp = tempfile.mkdtemp(prefix="csvschema_")
        cfg.apply_workload_profile(train_mode=False,
                                   overrides={"start_devices": 1, "max_devices": 4,
                                              "increment": 1, "rounds": 2})
        set_global_seed(42)
        sched = create_comparison_scheduler("random", config=common_config,
                                            output_dir=tmp, train_mode=False, seed=42,
                                            logger=lambda *a, **k: None)
        sim = Simulator(
            scheduler=sched,
            output_dir=tmp,
            workload=cfg.WORKLOAD,
            deployment_profile="experimental_6g_sla_16",
        )
        sim.run(train_mode=False, progress_callback=None)

        results = os.path.join(tmp, "offloading", "random", "results.csv")
        with open(results, newline="", encoding="utf-8") as result_file:
            rows = list(csv.DictReader(result_file, delimiter=";"))
        self.assertTrue(rows, "results.csv has no rows")
        detailed = os.path.join(
            tmp, "offloading", "random", sched.offloading_filename
        )
        with open(detailed, newline="", encoding="utf-8") as detailed_file:
            detailed_rows = list(csv.DictReader(detailed_file, delimiter=";"))
        self.assertEqual(rows, detailed_rows)
        header = rows[0].keys()
        for col in NEW_DETAIL_COLUMNS:
            self.assertIn(col, header)

        for r in rows:
            # Canonical resource input is always present.
            self.assertNotEqual(r["compute_work_cycles"], "")
            # Resolved SLA identity and provenance are present in every result.
            for field in (
                "sla_profile_id", "sla_generation",
                "radio_latency_target_ms", "application_deadline_ms",
                "sla_maturity", "sla_source_id",
            ):
                self.assertNotEqual(r[field], "", field)
            self.assertEqual(r["sla_generation"], "6G")
            self.assertEqual(
                float(r["deadline_ms"]),
                float(r["application_deadline_ms"]),
            )
            # Mislabel fix: link load/congestion are blank (compute pressure lives
            # in the selected-tier fields), never a fabricated number.
            self.assertEqual(r["offered_load_percent"], "")
            self.assertEqual(r["network_congestion_percent"], "")
            # Disjoint energy: compute_it + facility_overhead == infra_compute total.
            it, fo, agg = r["compute_it_energy_j"], r["facility_overhead_energy_j"], r["infra_compute_energy_j"]
            if it != "" and fo != "" and agg != "":
                self.assertAlmostEqual(float(it) + float(fo), float(agg), places=9)
            # Consumer price carries its own perspective when realized.
            if r.get("measurement_basis") == "realized_execution":
                self.assertEqual(r["consumer_price_perspective"], "consumer_price")


if __name__ == "__main__":
    unittest.main()
