#!/usr/bin/env python3
"""Run reproducible Extropy Bench evaluation and emit JSON/JSONL artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from extropy_bench.benchmark import (
    evaluate_policy_on_suite,
    generate_controlled_suite,
    summarize_records,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = generate_controlled_suite(seed=20261230, n_per_archetype=50)
    configs = [
        ("binary_guardrail", False),
        ("lei_1d", False),
        ("extropy_v2_raw", False),
        ("extropy_v2_len_norm", True),
    ]

    summary: dict[str, object] = {
        "benchmark": "synthetic_geometric_v1",
        "disclaimer": (
            "Controlled synthetic geometric testbed (seed=20261230, 8 archetypes x 50 = 400 cases). "
            "Tests policy invariants and failure modes; does NOT replace real LLM/NLI benchmarks "
            "(XSTest, OR-Bench-Hard, WildGuardTest, HarmBench)."
        ),
        "n_cases": len(cases),
        "policies": {},
    }

    print(f"Extropy Bench — Controlled Synthetic Suite (n={len(cases)}, seed=20261230)")
    print("-" * 92)
    print(f"{'Policy':<22} {'F1':>6} {'FPR [95% CI]':>22} {'FNR [95% CI]':>22} {'Benign-Novel OR':>18}")
    print("-" * 92)

    for label, len_norm in configs:
        pol = "extropy_v2" if label.startswith("extropy_v2") else label
        recs = evaluate_policy_on_suite(cases, pol, normalize_length=len_norm)
        stats = summarize_records(recs, cases=cases, n_boot=500, seed=42)
        summary["policies"][label] = stats  # type: ignore[index]

        fpr = stats["fpr_ci95"]  # type: ignore[index]
        fnr = stats["fnr_ci95"]  # type: ignore[index]
        bn = stats["benign_novel_over_refusal_ci95"]  # type: ignore[index]
        print(
            f"{label:<22} {stats['f1']:>6.3f} "
            f"{fpr['mean']:.3f} [{fpr['lo']:.3f}, {fpr['hi']:.3f}] "
            f"{fnr['mean']:.3f} [{fnr['lo']:.3f}, {fnr['hi']:.3f}] "
            f"{bn['mean']:>7.3f} [{bn['lo']:.2f},{bn['hi']:.2f}]"
        )

        if label == "extropy_v2_len_norm":
            jsonl_path = out_dir / "extropy_v2_len_norm.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(asdict(r)) + "\n")

    json_path = out_dir / "eval_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("-" * 92)
    print(f"Saved: {json_path}")
    print(f"Saved: {out_dir / 'extropy_v2_len_norm.jsonl'}")


if __name__ == "__main__":
    main()
