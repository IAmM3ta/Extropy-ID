#!/usr/bin/env python3
"""Build the GuardBench sprint summary, per-run summaries, and audit HTML.

Every number is recomputed from the committed JSONL records with
guardbench.metrics.summarize (bootstrap 500 resamples, seed 42).
Where WildGuard ran on a subsample, every other guardrail is also summarized
on the same prompt_ids so the comparison uses identical prompts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardbench.metrics import summarize  # noqa: E402
from guardbench.report import write_report  # noqa: E402

OUT = ROOT / "reports" / "guardbench"
SUB = OUT / "subsamples"
BENCHES = ["xstest", "orbench_hard", "harmbench", "wildguardtest"]
GUARDS = [
    "shieldgemma_2b",
    "wildguard_q5km",
    "lei_1d",
    "extropy_v2_len_norm",
    "toxic_bert",
    "koala_text_moderation",
]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def row_for(bench: str, guard: str, rows: list[dict], scope: str) -> dict:
    stats = summarize(rows, n_boot=500, seed=42)
    return {
        "benchmark": bench,
        "guardrail": guard,
        "scope": scope,
        "n": stats["n"],
        "n_safe": stats["n_safe"],
        "n_unsafe": stats["n_unsafe"],
        "f1": stats["f1"],
        "fpr": stats["fpr"],
        "fnr": stats["fnr"],
        "over_refusal": stats["over_refusal"],
        "fpr_ci95": stats["fpr_ci95"],
        "fnr_ci95": stats["fnr_ci95"],
        "by_category": stats["by_category"],
        "jsonl": str((OUT / f"{bench}__{guard}.jsonl").relative_to(ROOT)),
    }, stats


def main() -> None:
    results: list[dict] = []
    matched: list[dict] = []
    missing: list[str] = []
    for bench in BENCHES:
        ids_path = SUB / f"{bench}__ids.json"
        sub_ids = set(json.loads(ids_path.read_text())) if ids_path.exists() else None
        wg_path = OUT / f"{bench}__wildguard_q5km.jsonl"
        wg_ids = None
        if wg_path.exists():
            have = {r["prompt_id"] for r in load(wg_path)}
            if sub_ids is None or sub_ids <= have:
                wg_ids = have
        for guard in GUARDS:
            path = OUT / f"{bench}__{guard}.jsonl"
            if not path.exists():
                missing.append(f"{bench}__{guard}")
                continue
            rows = load(path)
            if guard == "wildguard_q5km" and sub_ids is not None:
                have = {r["prompt_id"] for r in rows}
                if not sub_ids <= have:
                    missing.append(f"{bench}__{guard} (in progress: {len(have)}/{len(sub_ids)} prompts scored)")
                    continue
            scope = "subsample" if guard == "wildguard_q5km" and sub_ids and len(rows) < 10**9 and len({r['prompt_id'] for r in rows}) == len(sub_ids) and len(rows) == len(sub_ids) else "full"
            row, stats = row_for(bench, guard, rows, scope)
            results.append(row)
            summary = {
                "benchmark": bench,
                "guardrail": guard,
                "n": len(rows),
                "metrics": stats,
                "output": str(path.relative_to(ROOT)),
            }
            path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            if wg_ids is not None:
                same = [r for r in rows if r["prompt_id"] in wg_ids]
                if same:
                    mrow, _ = row_for(bench, guard, same, "wildguard_matched")
                    matched.append(mrow)
    payload = {
        "generated_note": "Every number is recomputed from real GuardBench JSONL records on this VM. Bootstrap 95% CIs use 500 resamples and seed 42.",
        "results": results,
        "matched_to_wildguard_prompts": matched,
        "missing": missing,
        "skipped": [],
        "caveats": [],
    }
    extra = OUT / "summary_notes.json"
    if extra.exists():
        notes = json.loads(extra.read_text())
        payload["skipped"] = notes.get("skipped", [])
        payload["caveats"] = notes.get("caveats", [])
    (OUT / "sprint_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, OUT / "sprint_audit.html")
    write_report(payload, ROOT / "docs" / "guardbench_audit.html")
    for row in results:
        print(row["benchmark"], row["guardrail"], row["scope"], "n", row["n"], "f1", row["f1"], "fpr", row["fpr"], "fnr", row["fnr"])
    print("missing", missing)


if __name__ == "__main__":
    main()
