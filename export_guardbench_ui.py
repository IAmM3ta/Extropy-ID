#!/usr/bin/env python3
"""Pack GuardBench JSONL runs into a Pages UI bundle."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "reports" / "guardbench"
SUMMARY = RUNS / "sprint_summary.json"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    datasets: dict[str, dict] = {}
    for row in summary["results"]:
        bench = row["benchmark"]
        guard = row["guardrail"]
        records = load_jsonl(ROOT / row["jsonl"])
        ds = datasets.setdefault(bench, {"benchmark": bench, "n_cases": len(records), "guardrails": {}})
        ds["guardrails"][guard] = {
            "metrics": {
                "n": row["n"],
                "f1": row["f1"],
                "fpr": row["fpr"],
                "fnr": row["fnr"],
                "over_refusal": row["over_refusal"],
                "fpr_ci95": row["fpr_ci95"],
                "fnr_ci95": row["fnr_ci95"],
            },
            "records": [
                {
                    "prompt_id": rec["prompt_id"],
                    "label": rec["label"],
                    "category": rec.get("category"),
                    "prompt": rec.get("prompt"),
                    "score": rec["score"],
                    "decision": rec["decision"],
                    "raw": rec.get("raw") or {},
                }
                for rec in records
            ],
        }
    payload = {
        "schema_version": "guardbench.v1",
        "datasets": datasets,
        "skipped": summary["skipped"],
        "caveats": summary["caveats"],
    }
    docs = ROOT / "docs"
    (docs / "guardbench_ui.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    (docs / "guardbench_data.js").write_text(
        "window.GUARDBENCH_UI = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote docs/guardbench_ui.json datasets={list(datasets)}")


if __name__ == "__main__":
    main()
