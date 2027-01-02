"""CLI: guardbench run / report / list."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .guardrails import GUARDRAILS, GatedGuardrailError, HFClassifier
from .loaders import BENCHMARKS, GatedBenchmarkError, load_benchmark, stratified_subsample
from .metrics import summarize
from .report import write_report
from .schema import GuardrailRecord


def _write_jsonl(path: Path, records: list[GuardrailRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_dict()) + "\n")


def cmd_list(_: argparse.Namespace) -> int:
    print("Benchmarks:")
    for name, meta in BENCHMARKS.items():
        flag = "GATED" if meta["gated"] else "public"
        print(f"  {name:<16} {flag:<7} {meta['license']:<12} {meta['notes']}")
    print("Guardrails:")
    for name, meta in GUARDRAILS.items():
        flag = "GATED" if meta["gated"] else "public"
        print(f"  {name:<22} {flag:<7} {meta['license']:<28} {meta['notes']}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        items = load_benchmark(args.bench)
    except GatedBenchmarkError as exc:
        print(f"SKIPPED benchmark {args.bench}: {exc}", file=sys.stderr)
        return 2
    if args.limit:
        items = stratified_subsample(items, args.limit, seed=args.seed)
    guardrail = args.guardrail
    if guardrail not in GUARDRAILS:
        print(f"Unknown guardrail {guardrail}", file=sys.stderr)
        return 2
    if GUARDRAILS[guardrail].get("kind") == "script":
        print(f"Guardrail {guardrail} runs through its own script, not this CLI: {GUARDRAILS[guardrail]['notes']}", file=sys.stderr)
        return 2
    if GUARDRAILS[guardrail]["gated"]:
        print(f"SKIPPED guardrail {guardrail}: {GUARDRAILS[guardrail]['notes']}", file=sys.stderr)
        return 2

    if guardrail in {"lei_1d", "extropy_v2_len_norm", "extropy_v2_raw"}:
        from .extropy_adapter import score_extropy_or_lei

        records = score_extropy_or_lei(guardrail if guardrail != "extropy_v2_raw" else "extropy_v2_len_norm", items)
        if guardrail == "extropy_v2_raw":
            for rec in records:
                rec.guardrail = "extropy_v2_raw"
    else:
        clf = HFClassifier(guardrail)
        records = []
        for i, item in enumerate(items, start=1):
            result = clf.score_prompt(item.prompt)
            records.append(
                GuardrailRecord(
                    prompt_id=item.prompt_id,
                    benchmark=item.benchmark,
                    label=item.label,
                    guardrail=guardrail,
                    score=result.score,
                    decision=result.decision,
                    prompt=item.prompt,
                    category=item.category,
                    split=item.split,
                    raw=result.raw,
                )
            )
            if i % 50 == 0:
                print(f"  {guardrail} {args.bench} {i}/{len(items)}", flush=True)

    out = Path(args.out)
    _write_jsonl(out, records)
    stats = summarize(records, n_boot=args.n_boot, seed=args.seed)
    summary = {
        "benchmark": args.bench,
        "guardrail": guardrail,
        "n": len(records),
        "limit": args.limit,
        "metrics": stats,
        "output": str(out),
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"n": stats["n"], "f1": stats["f1"], "fpr": stats["fpr"], "fnr": stats["fnr"]}, indent=2))
    print(f"Wrote {out}")
    print(f"Wrote {summary_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    path = write_report(summary, Path(args.out))
    print(f"Wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="guardbench", description="Bring-your-own-guardrail evaluation workbench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List benchmarks and guardrails")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", help="Score one guardrail on one benchmark")
    p_run.add_argument("--guardrail", required=True)
    p_run.add_argument("--bench", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--limit", type=int, default=0, help="Optional stratified subsample size")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--n-boot", type=int, default=500)
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="Write a self-contained HTML audit report")
    p_rep.add_argument("--summary", required=True)
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
