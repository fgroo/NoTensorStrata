"""Tests for `strata_control.tpe_search` and `Tuner` with `strategy="tpe"`."""
from __future__ import annotations

import itertools
import math
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata_control import tpe_search, tuning  # noqa: E402


class TestTpeSearchIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="strata-tpe-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _plan(self, strategy: str = "tpe", max_trials: int = 24, seed: int = 7) -> tuning.TuningPlan:
        dims = [
            {"id": "ple_io", "values": ["direct", "mmap", "ram"]},
            {"id": "kv", "values": ["fp16", "int8", "q4_0", "k8v4"]},
            {"id": "kv_grow", "values": [False, True]},
            {"id": "pool_workers", "values": [0, 2, 4, 8, 12, 16]},
            {"id": "pcie_frac", "values": [0.0, 0.25, 0.5, 0.75, 0.95]},
            {"id": "spec_min_p", "values": [0.001, 0.1, 0.5, 0.9]},
        ]
        return tuning.TuningPlan(
            id=f"job-{strategy}", backend="hip", engine="/nonexistent/strata",
            engine_flags_known=False, model="qwen4", profile_revision="rev1",
            objective="generation", workload={"prompt_tokens": 512, "max_new": 64, "seed": 1},
            dimensions=dims, excluded=[],
            fixed={"ple_io": "direct", "kv": "fp16", "kv_grow": False, "pool_workers": 2, "pcie_frac": 0.95, "spec_min_p": 0.9},
            max_trials=max_trials, total_time_s=60.0, repeats=3, devices=["0"],
            strategy=strategy, seed=seed,
        )

    @staticmethod
    def _eval_candidate(settings: dict, rng: random.Random) -> dict[str, float]:
        if settings.get("kv") == "fp16" and settings.get("pool_workers") == 16:
            raise RuntimeError("boot failure: OOM")
        s = 80.0
        s += {"direct": -4.0, "mmap": 4.0, "ram": 1.0}[settings["ple_io"]]
        s += {"fp16": -6.0, "int8": 0.0, "q4_0": 9.0, "k8v4": 4.0}[settings["kv"]]
        s += 3.0 if settings["kv_grow"] else 0.0
        s += 10.0 * math.exp(-((settings["pcie_frac"] - 0.30) ** 2) / 0.08)
        s += 8.0 * math.exp(-((settings["pool_workers"] - 8.0) ** 2) / 20.0)
        s += 6.0 if settings["spec_min_p"] == 0.1 else -2.0
        if settings["kv"] == "q4_0" and settings["ple_io"] == "mmap":
            s += 8.0
        tps = s + rng.gauss(0.0, 0.5)
        vram = 14000.0 - (2500.0 if settings["kv"] == "q4_0" else 0.0)
        return {"tokens_per_s": tps, "peak_memory_mib": vram}

    def test_tpe_beats_grid_prefix_and_reports_ci_and_pareto(self) -> None:
        rng_tpe = random.Random(101)
        tuner = tuning.Tuner(
            self.tmp / "tpe", self._plan("tpe", 24, 7),
            lambda c: self._eval_candidate(c.settings, rng_tpe),
        )
        res = tuner.run()
        rep = res["report"]
        self.assertEqual(res["state"], "completed")
        self.assertEqual(rep["strategy"], "tpe")
        self.assertFalse(rep["trials_are_a_prefix"])
        self.assertTrue(rep["recommendation_available"])
        rec = rep["recommendation"]
        self.assertIn("bootstrap_ci", rec)
        self.assertGreater(rec["bootstrap_ci"]["low"], 1.25)
        self.assertTrue(rep["pareto_frontier"])
        sources = {e.get("source") for e in res["events"] if e.get("state") == "trial_suggested"}
        self.assertIn("halton", sources)
        self.assertIn("tpe", sources)

        rng_grid = random.Random(101)
        grid_tuner = tuning.Tuner(
            self.tmp / "grid", self._plan("grid", 24, 7),
            lambda c: self._eval_candidate(c.settings, rng_grid),
        )
        g_rep = grid_tuner.run()["report"]
        self.assertTrue(g_rep["trials_are_a_prefix"])
        self.assertGreater(rec["median"], g_rep["recommendation"]["median"] + 15.0)

    def test_plan_tuning_rejects_invalid_strategy(self) -> None:
        with self.assertRaises(ValueError):
            tuning.plan_tuning(Path("/nonexistent/strata"), "hip", "qwen4", "generation", {}, strategy="bogus")

    def test_make_dim_spec_distinguishes_bool_and_numeric(self) -> None:
        self.assertFalse(tpe_search.make_dim_spec("kv_grow", (False, True)).numeric)
        self.assertTrue(tpe_search.make_dim_spec("spec_min_p", (0.001, 0.1, 0.5, 0.9)).log_scale)


if __name__ == "__main__":
    unittest.main()
