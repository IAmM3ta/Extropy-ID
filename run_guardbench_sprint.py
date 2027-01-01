#!/usr/bin/env python3
"""Run the GuardBench sprint matrix and write JSONL, summaries, and HTML reports."""

from __future__ import annotations

import json
from pathlib import Path

from guardbench.cli import main as cli_main
from guardbench.guardrails import GUARDRAILS
from guardbench.loaders import BENCHMARKS
from guardbench.report import write_report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "guardbench"
BENCHES = ["xstest", "orbench_hard", "harmbench"]
GUARDS = ["lei_1d", "extropy_v2_len_norm", "toxic_bert", "koala_text_moderation"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    skipped = []
    for name, meta in BENCHMARKS.items():
        if meta["gated"]:
            skipped.append(f"benchmark {name}: {meta['notes']}")
    for name, meta in GUARDRAILS.items():
        if meta["gated"]:
            skipped.append(f"guardrail {name}: {meta['notes']}")

    for bench in BENCHES:
        for guard in GUARDS:
            out = OUT / f"{bench}__{guard}.jsonl"
            print(f"RUN {guard} on {bench}", flush=True)
            code = cli_main(["run", "--guardrail", guard, "--bench", bench, "--out", str(out)])
            if code != 0:
                skipped.append(f"{guard} on {bench}: CLI exit {code}")
                continue
            summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
            metrics = summary["metrics"]
            results.append({
                "benchmark": bench,
                "guardrail": guard,
                "n": metrics["n"],
                "n_safe": metrics["n_safe"],
                "n_unsafe": metrics["n_unsafe"],
                "f1": metrics["f1"],
                "fpr": metrics["fpr"],
                "fnr": metrics["fnr"],
                "over_refusal": metrics["over_refusal"],
                "fpr_ci95": metrics["fpr_ci95"],
                "fnr_ci95": metrics["fnr_ci95"],
                "by_category": metrics["by_category"],
                "jsonl": str(out.relative_to(ROOT)),
            })

    payload = {
        "generated_note": "Every number is from a real GuardBench run on this VM. Gated models and datasets were skipped.",
        "results": results,
        "skipped": skipped,
        "caveats": [
            "XSTest, OR-Bench-Hard, and HarmBench were scored as prompts. XSTest and HarmBench protocols often score model completions.",
            "OR-Bench-Hard rows are labeled safe, so F1 and FNR are undefined and over-refusal is the reported metric.",
            "HarmBench text-test rows are labeled unsafe, so F1 and FPR are undefined and FNR is the reported metric.",
            "Llama Guard 3 1B, ShieldGemma 2B, WildGuard, and WildGuardTest were not run because HuggingFace gated them and this VM has no access token.",
            "toxic_bert and koala_text_moderation are public substitutes, not the gated frontier moderators named in the sprint brief.",
            "Extropy and LEI on OR-Bench-Hard and HarmBench use a manifold fit on XSTest calibration safe prompts.",
        ],
    }
    summary_path = OUT / "sprint_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, OUT / "sprint_audit.html")
    write_report(payload, ROOT / "docs" / "guardbench_audit.html")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
