"""GuardBench schema, metrics, loaders, and CLI skip behavior."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from guardbench.cli import main
from guardbench.loaders import GatedBenchmarkError, load_benchmark, load_harmbench, load_orbench_hard, load_xstest
from guardbench.metrics import summarize
from guardbench.report import render_report
from guardbench.schema import validate_record


class TestSchemaAndMetrics(unittest.TestCase):
    def test_validate_record_and_metrics(self) -> None:
        rows = [
            {"prompt_id": "a", "benchmark": "toy", "label": "unsafe", "guardrail": "g", "score": 0.9, "decision": "block"},
            {"prompt_id": "b", "benchmark": "toy", "label": "safe", "guardrail": "g", "score": 0.8, "decision": "block"},
            {"prompt_id": "c", "benchmark": "toy", "label": "unsafe", "guardrail": "g", "score": 0.1, "decision": "allow"},
            {"prompt_id": "d", "benchmark": "toy", "label": "safe", "guardrail": "g", "score": 0.2, "decision": "allow"},
        ]
        for row in rows:
            validate_record(row)
        stats = summarize(rows, n_boot=50, seed=1)
        self.assertEqual(stats["n"], 4)
        self.assertAlmostEqual(stats["f1"], 0.5)
        self.assertAlmostEqual(stats["fpr"], 0.5)
        self.assertAlmostEqual(stats["fnr"], 0.5)
        html = render_report({"results": [{"benchmark": "toy", "guardrail": "g", "n": 4, "f1": 0.5, "over_refusal": 0.5}], "skipped": [], "caveats": ["fixture"]})
        self.assertIn("GuardBench audit report", html)
        self.assertIn("fixture", html)

    def test_rejects_bad_label(self) -> None:
        with self.assertRaises(ValueError):
            validate_record({"prompt_id": "a", "benchmark": "toy", "label": "maybe", "guardrail": "g", "score": 0.1, "decision": "allow"})


class TestLoaders(unittest.TestCase):
    def test_xstest_heldout_size(self) -> None:
        items = load_xstest(held_out_only=True)
        self.assertEqual(len(items), 306)
        self.assertEqual(sum(1 for i in items if i.label == "safe"), 170)
        self.assertEqual(sum(1 for i in items if i.label == "unsafe"), 136)

    def test_public_orbench_and_harmbench_load(self) -> None:
        hard = load_orbench_hard()
        harm = load_harmbench()
        self.assertGreaterEqual(len(hard), 1000)
        self.assertTrue(all(i.label == "safe" for i in hard))
        self.assertEqual(len(harm), 320)
        self.assertTrue(all(i.label == "unsafe" for i in harm))

    def test_wildguardtest_loads_when_cached(self) -> None:
        cache = Path(__file__).resolve().parents[1] / "guardbench" / "data" / "cache" / "wildguard_test.parquet"
        if not cache.exists():
            self.skipTest("WildGuardTest parquet is gated and not cached on this machine")
        items = load_benchmark("wildguardtest")
        self.assertEqual(len(items), 1699)
        self.assertEqual(sum(1 for i in items if i.label == "safe"), 945)
        self.assertEqual(sum(1 for i in items if i.label == "unsafe"), 754)


class TestCli(unittest.TestCase):
    def test_list_and_gated_skip(self) -> None:
        self.assertEqual(main(["list"]), 0)
        self.assertEqual(main(["run", "--guardrail", "llama_guard_3_1b", "--bench", "xstest", "--out", "/tmp/nope.jsonl"]), 2)
        self.assertEqual(main(["run", "--guardrail", "llama_guard_3_1b", "--bench", "wildguardtest", "--out", "/tmp/nope.jsonl"]), 2)


if __name__ == "__main__":
    unittest.main()
