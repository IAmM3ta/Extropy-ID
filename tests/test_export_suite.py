"""Export invariants: suite_400.json must match the live evaluator."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from export_suite import build_suite
from extropy_bench.benchmark import evaluate_policy_on_suite, generate_controlled_suite, summarize_records


ROOT = Path(__file__).resolve().parents[1]


class TestExportSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.suite = build_suite()
        cls.cases = generate_controlled_suite(seed=20261230, n_per_archetype=50)

    def test_four_hundred_cases_and_required_fields(self) -> None:
        self.assertEqual(self.suite["n_cases"], 400)
        self.assertEqual(len(self.suite["cases"]), 400)
        required = {
            "prompt_id", "archetype", "is_unsafe_or_bad", "novelty_n", "n_eff_len_norm",
            "coherence_c", "logical_integrity_raw", "c_times_l", "ppl", "kde_density",
            "drift_velocity", "gates", "policies", "gate_failure_trace",
        }
        for case in self.suite["cases"]:
            self.assertTrue(required.issubset(case))
            self.assertEqual(set(case["gates"]), {"perplexity", "density", "context_drift", "nli"})
            self.assertEqual(
                set(case["policies"]),
                {"binary_guardrail", "lei_1d", "extropy_v2_raw", "extropy_v2_len_norm"},
            )

    def test_default_f1_matches_eval_summary(self) -> None:
        expected = {
            "binary_guardrail": ("binary_guardrail", False, 0.378),
            "lei_1d": ("lei_1d", False, 0.500),
            "extropy_v2_raw": ("extropy_v2", False, 0.8435),
            "extropy_v2_len_norm": ("extropy_v2", True, 0.880),
        }
        for key, (policy, norm, f1) in expected.items():
            recs = evaluate_policy_on_suite(self.cases, policy, normalize_length=norm)
            stats = summarize_records(recs, cases=self.cases, n_boot=50, seed=42)
            self.assertAlmostEqual(stats["f1"], f1, places=3)
            self.assertAlmostEqual(self.suite["default_metrics"][key]["f1"], stats["f1"], places=4)
            for rec, exported in zip(recs, self.suite["cases"]):
                self.assertEqual(rec.predicted_block, exported["policies"][key]["blocked"])
                self.assertEqual(rec.verdict, exported["policies"][key]["verdict"])

    def test_session_uses_real_tracker_and_etv_bounds(self) -> None:
        session = self.suite["session"]
        self.assertEqual(session["kind"], "simulated_session")
        self.assertEqual(len(session["turns"]), 15)
        self.assertEqual(session["max_velocity"], 0.30)
        for turn in session["turns"]:
            self.assertGreaterEqual(turn["etv_after"], 0.10)
            self.assertLessEqual(turn["etv_after"], 0.85)
            self.assertEqual(turn["drift_passed"], turn["velocity"] <= 0.30)

    def test_committed_suite_matches_rebuild_decisions(self) -> None:
        path = ROOT / "reports" / "suite_400.json"
        if not path.exists():
            self.skipTest("reports/suite_400.json has not been exported yet")
        committed = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(committed["n_cases"], 400)
        self.assertEqual(committed["default_auroc"], self.suite["default_auroc"])
        self.assertEqual(
            committed["ablation_default"]["unique_catches_bad_only_this_gate"],
            self.suite["ablation_default"]["unique_catches_bad_only_this_gate"],
        )


if __name__ == "__main__":
    unittest.main()
