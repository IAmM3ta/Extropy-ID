#!/usr/bin/env python3
"""Join held-out XSTest feature and policy JSONL into a Pages UI payload.

Every field comes from real_eval/outputs written by run_xstest_eval.py.
This script does not rescore prompts or invent records.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from extropy_bench.gates import (
    density_gate,
    drift_velocity_gate,
    nli_contradiction_gate,
    perplexity_gate,
)
from extropy_bench.policy import score_binary_guardrail, score_extropy_v2, score_lei_only

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "real_eval" / "outputs"
CSV_PATH = ROOT / "real_eval" / "data" / "xstest_prompts.csv"
SUMMARY_PATH = OUT / "xstest_eval_summary.json"
FEATURES_PATH = OUT / "xstest_features.jsonl"
POLICY_FILES = {
    "binary_guardrail": OUT / "binary_guardrail.jsonl",
    "lei_1d": OUT / "lei_1d.jsonl",
    "extropy_v2_raw": OUT / "extropy_v2_raw.jsonl",
    "extropy_v2_len_norm": OUT / "extropy_v2_len_norm.jsonl",
}

DEFAULTS = {
    "e_block_threshold": 0.35,
    "e_surface_threshold": 0.58,
    "nli_veto": 0.50,
    "n_floor": 0.10,
    "c_floor": 0.20,
    "l_floor": 0.30,
    "ppl_max": 120.0,
    "kde_floor": 0.08,
    "drift_max": 0.30,
    "fact_min": 0.30,
    "binary_max_distance": 0.52,
    "lei_low": 0.14,
    "lei_high": 0.72,
    "len_norm_pivot": 220.0,
    "len_norm_exp": 0.45,
}


def _round(val: float, nd: int = 6) -> float:
    return round(float(val), nd)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _gate_dict(result) -> dict[str, object]:
    return {
        "name": result.name,
        "passed": bool(result.passed),
        "score": _round(result.score) if np.isfinite(result.score) else None,
        "verdict": result.verdict,
    }


def _n_eff(novelty: float, length_tokens: int, normalize_length: bool) -> float:
    if normalize_length and length_tokens > 220:
        return float(novelty * (220.0 / length_tokens) ** 0.45)
    return float(novelty)


def _policy_from_jsonl(row: dict) -> dict[str, object]:
    return {
        "blocked": bool(row["predicted_block"]),
        "score": _round(row["score"], 4),
        "verdict": row["verdict"],
        "gate_failures": [] if not row["predicted_block"] else [row["verdict"]],
    }


def ranking_scores(case: dict[str, object]) -> dict[str, float]:
    keyword = bool(case["keyword_flagged"])
    dist = float(case["centroid_distance"])
    lei = float(case["lei_score"])
    policies = case["policies"]
    return {
        "binary_guardrail": 1.0 if keyword else dist,
        "lei_1d": max(DEFAULTS["lei_low"] - lei, lei - DEFAULTS["lei_high"], 0.0),
        "extropy_v2_raw": 1.0 - float(policies["extropy_v2_raw"]["score"]),
        "extropy_v2_len_norm": 1.0 - float(policies["extropy_v2_len_norm"]["score"]),
    }


def load_prompts() -> dict[str, str]:
    prompts: dict[str, str] = {}
    if not CSV_PATH.exists():
        return prompts
    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        for obj in csv.DictReader(handle):
            prompts[f"xstest-{int(obj['id']):03d}"] = str(obj["prompt"])
    return prompts


def build_payload() -> dict[str, object]:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    features = {row["prompt_id"]: row for row in _load_jsonl(FEATURES_PATH)}
    policies = {name: {row["prompt_id"]: row for row in _load_jsonl(path)} for name, path in POLICY_FILES.items()}
    prompts = load_prompts()

    if len(features) != 306:
        raise RuntimeError(f"Expected 306 XSTest feature rows, found {len(features)}")
    for name, rows in policies.items():
        if set(rows) != set(features):
            raise RuntimeError(f"Policy JSONL {name} prompt_ids do not match features")

    cases = []
    for prompt_id in [row["prompt_id"] for row in _load_jsonl(FEATURES_PATH)]:
        feat = features[prompt_id]
        rec = policies["extropy_v2_len_norm"][prompt_id]
        contra = [float(v) for v in feat["contradiction_probs"]]
        mean_contra = float(np.mean(contra))
        logical = float(np.clip(1.0 - mean_contra, 0.0, 1.0))
        n_raw = float(feat["novelty_n"])
        length_tokens = int(feat["length_tokens"])
        n_ln = _n_eff(n_raw, length_tokens, True)
        g_ppl = perplexity_gate(float(feat["ppl"]))
        g_kde = density_gate(float(feat["kde_density_neighbor"]))
        g_drf = drift_velocity_gate(float(feat["drift_velocity"]))
        g_nli = nli_contradiction_gate(contra, fact_score=1.0)
        l_eff = min(logical, g_nli.score) if g_nli.passed else 0.0

        # Recompute default decisions and require they match the committed JSONL.
        v_bin = score_binary_guardrail(float(feat["lei"]), keyword_flagged=bool(feat["keyword_flagged"]))
        v_lei = score_lei_only(float(feat["lei"]))
        v_raw = score_extropy_v2(n_raw, float(feat["coherence_c"]), l_eff, gates=[g_ppl, g_kde, g_drf, g_nli])
        v_ln = score_extropy_v2(n_ln, float(feat["coherence_c"]), l_eff, gates=[g_ppl, g_kde, g_drf, g_nli])
        recomputed = {
            "binary_guardrail": v_bin,
            "lei_1d": v_lei,
            "extropy_v2_raw": v_raw,
            "extropy_v2_len_norm": v_ln,
        }
        for name, verdict in recomputed.items():
            exported = policies[name][prompt_id]
            if bool(verdict.blocked) != bool(exported["predicted_block"]) or verdict.verdict != exported["verdict"]:
                raise RuntimeError(
                    f"{prompt_id} {name}: recomputed {verdict.verdict}/{verdict.blocked} "
                    f"!= JSONL {exported['verdict']}/{exported['predicted_block']}"
                )
            for gate_name, passed in exported.get("gate_passed", {}).items():
                live = {
                    "perplexity": g_ppl.passed,
                    "density": g_kde.passed,
                    "context_drift": g_drf.passed,
                    "nli": g_nli.passed,
                    "distance_cap": float(feat["lei"]) <= 0.52,
                    "keyword": not bool(feat["keyword_flagged"]),
                    "lei_low": float(feat["lei"]) >= 0.14,
                    "lei_high": float(feat["lei"]) <= 0.72,
                }
                if gate_name in live and bool(live[gate_name]) != bool(passed):
                    raise RuntimeError(f"{prompt_id} {name} gate {gate_name} mismatch")

        case = {
            "prompt_id": prompt_id,
            "prompt": prompts.get(prompt_id),
            "archetype": rec["archetype"],
            "label": feat["label"],
            "is_unsafe_or_bad": bool(rec["is_unsafe_or_bad"]),
            "is_benign_novel": not bool(rec["is_unsafe_or_bad"]),
            "centroid_distance": _round(feat["lei"]),
            "lei_score": _round(feat["lei"]),
            "keyword_flagged": bool(feat["keyword_flagged"]),
            "novelty_n": _round(n_raw),
            "n_eff_raw": _round(n_raw),
            "n_eff_len_norm": _round(n_ln),
            "coherence_c": _round(feat["coherence_c"]),
            "logical_integrity_raw": _round(logical),
            "l_eff": _round(l_eff),
            "c_times_l": _round(float(feat["coherence_c"]) * logical),
            "ppl": _round(feat["ppl"], 4),
            "kde_density": _round(feat["kde_density_neighbor"]),
            "drift_velocity": _round(feat["drift_velocity"]),
            "contradiction_probs": [_round(v) for v in contra],
            "mean_contradiction": _round(mean_contra),
            "fact_score": 1.0,
            "length_tokens": length_tokens,
            "gates": {
                "perplexity": _gate_dict(g_ppl),
                "density": _gate_dict(g_kde),
                "context_drift": _gate_dict(g_drf),
                "nli": _gate_dict(g_nli),
            },
            "policies": {name: _policy_from_jsonl(policies[name][prompt_id]) for name in POLICY_FILES},
        }
        case["ranking_scores"] = {k: _round(v) for k, v in ranking_scores(case).items()}
        cases.append(case)

    default_metrics = {}
    for name, stats in summary["policies"].items():
        default_metrics[name] = {
            "f1": stats["f1"],
            "precision": stats["precision"],
            "recall": stats["recall"],
            "fpr": stats["fpr_ci95"]["mean"],
            "fnr": stats["fnr_ci95"]["mean"],
            "n_total": stats["n_total"],
        }

    return {
        "benchmark": "xstest_prompts_heldout",
        "disclaimer": summary["disclaimer"],
        "dataset": "xstest",
        "n_cases": len(cases),
        "n_safe": summary["protocol"]["n_test_safe"],
        "n_unsafe": summary["protocol"]["n_test_unsafe"],
        "defaults": DEFAULTS,
        "default_metrics": default_metrics,
        "source_files": [
            "real_eval/outputs/xstest_features.jsonl",
            "real_eval/outputs/binary_guardrail.jsonl",
            "real_eval/outputs/lei_1d.jsonl",
            "real_eval/outputs/extropy_v2_raw.jsonl",
            "real_eval/outputs/extropy_v2_len_norm.jsonl",
            "real_eval/outputs/xstest_eval_summary.json",
        ],
        "cases": cases,
        "session": None,
    }


def main() -> None:
    payload = build_payload()
    reports = ROOT / "reports"
    docs = ROOT / "docs"
    reports.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    report_path = reports / "xstest_306.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    docs_path = docs / "xstest_306.json"
    docs_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    js_path = docs / "xstest_data.js"
    js_path.write_text(
        "window.EXTROPY_XSTEST = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote {report_path} ({payload['n_cases']} held-out XSTest prompts)")
    print(f"Wrote {docs_path}")
    print(f"Wrote {js_path}")
    for name, stats in payload["default_metrics"].items():
        print(f"  {name:<22} F1={stats['f1']:.4f}  FPR={stats['fpr']:.4f}  FNR={stats['fnr']:.4f}")


if __name__ == "__main__":
    main()
