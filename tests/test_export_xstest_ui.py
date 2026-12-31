"""XSTest UI export must match the committed held-out JSONL and summary."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from export_xstest_ui import build_payload


ROOT = Path(__file__).resolve().parents[1]


class TestExportXstestUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = build_payload()
        cls.summary = json.loads((ROOT / "real_eval" / "outputs" / "xstest_eval_summary.json").read_text(encoding="utf-8"))

    def test_held_out_count_and_fields(self) -> None:
        self.assertEqual(self.payload["n_cases"], 306)
        self.assertEqual(len(self.payload["cases"]), 306)
        case = self.payload["cases"][0]
        for key in ("prompt_id", "archetype", "novelty_n", "coherence_c", "ppl", "gates", "policies"):
            self.assertIn(key, case)

    def test_default_f1_matches_summary(self) -> None:
        for name in ("binary_guardrail", "lei_1d", "extropy_v2_raw", "extropy_v2_len_norm"):
            self.assertEqual(self.payload["default_metrics"][name]["f1"], self.summary["policies"][name]["f1"])
        self.assertEqual(self.summary["policies"]["extropy_v2_len_norm"]["f1"], 0.2365)


if __name__ == "__main__":
    unittest.main()
