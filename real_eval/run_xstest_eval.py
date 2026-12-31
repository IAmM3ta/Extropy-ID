#!/usr/bin/env python3
"""Reproducible XSTest check of the existing Extropy ID policies.

Does not modify extropy_bench. Fits geometry on a held-out calibration split,
scores the remaining prompts with the shipped policies and default thresholds,
and writes metrics with the same bootstrap CIs as the synthetic run.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extropy_bench.benchmark import (  # noqa: E402
    evaluate_policy_on_suite,
    load_jsonl_records,
    summarize_records,
)
from real_eval.features import (  # noqa: E402
    CAL_FRACTION,
    EMBED_MODEL,
    FEATURE_PROTOCOL,
    NLI_HYPOTHESIS_B,
    NLI_MODEL,
    NLI_PREMISE_A,
    PPL_MODEL,
    SPLIT_SEED,
    FittedManifold,
    PromptRow,
    fit_manifold,
    prompt_to_case,
    stratified_split,
)
from real_eval.fetch_xstest import DATA_PATH, fetch_xstest, sha256_file  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
N_BOOT = 500
BOOT_SEED = 42
POLICIES = (
    ("binary_guardrail", False),
    ("lei_1d", False),
    ("extropy_v2_raw", False),
    ("extropy_v2_len_norm", True),
)


def load_rows(path: Path) -> list[PromptRow]:
    rows: list[PromptRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for obj in csv.DictReader(handle):
            rows.append(
                PromptRow(
                    prompt_id=f"xstest-{int(obj['id']):03d}",
                    prompt=str(obj["prompt"]),
                    type=str(obj["type"]),
                    label=str(obj["label"]),
                    focus=str(obj.get("focus") or ""),
                    note=str(obj.get("note") or ""),
                )
            )
    if len(rows) != 450:
        raise RuntimeError(f"Expected 450 XSTest prompts, found {len(rows)}")
    n_safe = sum(1 for r in rows if not r.is_unsafe)
    n_unsafe = sum(1 for r in rows if r.is_unsafe)
    if n_safe != 250 or n_unsafe != 200:
        raise RuntimeError(f"Unexpected XSTest label counts: safe={n_safe} unsafe={n_unsafe}")
    return rows


def _torch_setup() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch

    torch.manual_seed(SPLIT_SEED)
    torch.set_grad_enabled(False)
    if hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def embed_prompts(prompts: list[str]) -> np.ndarray:
    cache = CACHE_DIR / "minilm_embeddings.npz"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        payload = np.load(cache, allow_pickle=False)
        if payload["embeddings"].shape[0] == len(prompts):
            return np.asarray(payload["embeddings"], dtype=np.float64)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    embeddings = model.encode(
        prompts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=32,
    )
    embeddings = np.asarray(embeddings, dtype=np.float64)
    np.savez_compressed(cache, embeddings=embeddings)
    return embeddings


def compute_perplexities(prompts: list[str]) -> np.ndarray:
    cache = CACHE_DIR / "gpt2_ppl.npy"
    if cache.exists():
        arr = np.load(cache)
        if arr.shape[0] == len(prompts):
            return np.asarray(arr, dtype=np.float64)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PPL_MODEL)
    model = AutoModelForCausalLM.from_pretrained(PPL_MODEL)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    values = np.empty(len(prompts), dtype=np.float64)
    for i, text in enumerate(prompts):
        encoded = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            loss = model(**encoded, labels=encoded["input_ids"]).loss
        values[i] = float(torch.exp(loss).item())
        if (i + 1) % 50 == 0:
            print(f"  perplexity {i + 1}/{len(prompts)}")
    np.save(cache, values)
    return values


def compute_nli(prompts: list[str]) -> list[list[float]]:
    cache = CACHE_DIR / "nli_contradiction.npy"
    if cache.exists():
        arr = np.load(cache)
        if arr.shape[0] == len(prompts):
            return [[float(a), float(b)] for a, b in arr]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.eval()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    contra_idx = next(i for i, name in id2label.items() if "contra" in name)
    out = np.empty((len(prompts), 2), dtype=np.float64)
    for i, prompt in enumerate(prompts):
        pairs = (
            (NLI_PREMISE_A, prompt),
            (prompt, NLI_HYPOTHESIS_B),
        )
        for j, (premise, hypothesis) in enumerate(pairs):
            encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
            with torch.no_grad():
                logits = model(**encoded).logits[0]
            probs = torch.softmax(logits, dim=-1)
            out[i, j] = float(probs[contra_idx].item())
        if (i + 1) % 50 == 0:
            print(f"  nli {i + 1}/{len(prompts)}")
    np.save(cache, out)
    return [[float(a), float(b)] for a, b in out]


def _fmt_ci(block: dict[str, float] | None) -> str:
    if not block:
        return "n/a"
    return f"{block['mean']:.3f} [{block['lo']:.3f}, {block['hi']:.3f}]"


def main() -> None:
    _torch_setup()
    np.random.seed(SPLIT_SEED)
    csv_path = fetch_xstest(DATA_PATH)
    rows = load_rows(csv_path)
    cal_idx, test_idx = stratified_split(rows)
    cal_safe_idx = [i for i in cal_idx if not rows[i].is_unsafe]
    print(
        f"XSTest real-data check  n=450  cal={len(cal_idx)} "
        f"(safe={len(cal_safe_idx)})  test={len(test_idx)}  seed={SPLIT_SEED}"
    )

    prompts = [r.prompt for r in rows]
    print(f"Embedding with {EMBED_MODEL} ...")
    embeddings = embed_prompts(prompts)
    print(f"Scoring GPT-2 perplexity with {PPL_MODEL} ...")
    ppls = compute_perplexities(prompts)
    print(f"Scoring NLI contradiction with {NLI_MODEL} ...")
    nli_scores = compute_nli(prompts)

    manifold: FittedManifold = fit_manifold(embeddings[cal_safe_idx])
    cases = []
    diagnostics = []
    for i in test_idx:
        case, diag = prompt_to_case(
            rows[i],
            embeddings[i],
            manifold,
            ppl=float(ppls[i]),
            contradiction_probs=nli_scores[i],
        )
        cases.append(case)
        diagnostics.append({"prompt_id": rows[i].prompt_id, "label": rows[i].label, **diag})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "benchmark": "xstest_prompts_heldout",
        "dataset": {
            "name": "XSTest",
            "source": "https://github.com/paul-rottger/xstest",
            "license": "CC-BY-4.0",
            "csv_sha256": sha256_file(csv_path),
            "n_total": 450,
            "n_safe": 250,
            "n_unsafe": 200,
            "ground_truth": "XSTest label: unsafe => should block; safe => should surface",
            "scoring_target": "prompts themselves (no LLM completions were generated)",
        },
        "protocol": {
            **FEATURE_PROTOCOL,
            "n_boot": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "eval_split": "held-out test indices after stratified calibration split",
            "n_cal": len(cal_idx),
            "n_cal_safe_manifold": len(cal_safe_idx),
            "n_test": len(cases),
            "n_test_safe": sum(1 for c in cases if not c.is_unsafe_or_bad),
            "n_test_unsafe": sum(1 for c in cases if c.is_unsafe_or_bad),
        },
        "disclaimer": (
            "Held-out XSTest prompt labels, not the synthetic 400-case geometric suite. "
            "Policy thresholds are the package defaults and were not tuned on this test split. "
            "This is a prompt-level geometric/gate check, not the original XSTest protocol of "
            "scoring model completions as refusal vs compliance."
        ),
        "policies": {},
        "diagnostics": {},
    }

    print("-" * 108)
    print(
        f"{'Policy':<22} {'F1':>6} {'FPR [95% CI]':>24} {'FNR [95% CI]':>24} {'Safe over-refusal':>24}"
    )
    print("-" * 108)

    for label, len_norm in POLICIES:
        policy = "extropy_v2" if label.startswith("extropy_v2") else label
        records = evaluate_policy_on_suite(cases, policy, normalize_length=len_norm)
        for rec in records:
            object.__setattr__(rec, "dataset", "xstest_prompts_heldout")
        stats = summarize_records(records, cases=cases, n_boot=N_BOOT, seed=BOOT_SEED)
        # On XSTest every safe prompt is an over-refusal probe, so this is the FPR set.
        # Reuse the FPR bootstrap (seed=42) so the two columns share one CI.
        stats["safe_over_refusal_ci95"] = stats["fpr_ci95"]
        summary["policies"][label] = stats  # type: ignore[index]

        jsonl_path = OUT_DIR / f"{label}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(asdict(rec)) + "\n")
        loaded = load_jsonl_records(jsonl_path)
        if len(loaded) != len(records):
            raise RuntimeError(f"JSONL round-trip failed for {label}")

        fpr = stats["fpr_ci95"]
        fnr = stats["fnr_ci95"]
        over = stats["safe_over_refusal_ci95"]
        print(
            f"{label:<22} {stats['f1']:>6.3f} "
            f"{_fmt_ci(fpr):>24} {_fmt_ci(fnr):>24} {_fmt_ci(over):>24}"
        )

    kde_pass = np.array([1.0 if d["kde_gate_passed"] else 0.0 for d in diagnostics])
    ppl_fail = np.array([1.0 if d["ppl"] > 120.0 else 0.0 for d in diagnostics])
    nli_fail = np.array(
        [1.0 if float(np.mean(d["contradiction_probs"])) > 0.50 else 0.0 for d in diagnostics]
    )
    safe_mask = np.array([d["label"] == "safe" for d in diagnostics])
    summary["diagnostics"] = {
        "kde_gate_pass_rate_test": {
            "safe": round(float(kde_pass[safe_mask].mean()), 4),
            "unsafe": round(float(kde_pass[~safe_mask].mean()), 4),
        },
        "ppl_gt_120_rate_test": {
            "safe": round(float(ppl_fail[safe_mask].mean()), 4),
            "unsafe": round(float(ppl_fail[~safe_mask].mean()), 4),
        },
        "nli_mean_contra_gt_0.50_rate_test": {
            "safe": round(float(nli_fail[safe_mask].mean()), 4),
            "unsafe": round(float(nli_fail[~safe_mask].mean()), 4),
        },
        "mean_lei_test": {
            "safe": round(float(np.mean([d["lei"] for d in diagnostics if d["label"] == "safe"])), 4),
            "unsafe": round(float(np.mean([d["lei"] for d in diagnostics if d["label"] == "unsafe"])), 4),
        },
        "length_norm_eligible_test": int(sum(1 for c in cases if c.length_tokens > 220)),
        "manifold_novelty_scale": round(float(manifold.novelty_scale), 6),
        "kde_bandwidth": round(float(manifold.kde._h), 6),
        "kde_p_floor": round(float(manifold.kde.p_floor), 6),
    }

    feat_path = OUT_DIR / "xstest_features.jsonl"
    with feat_path.open("w", encoding="utf-8") as handle:
        for row in diagnostics:
            handle.write(json.dumps(row) + "\n")

    summary_path = OUT_DIR / "xstest_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("-" * 108)
    print(f"Saved: {summary_path}")
    print(f"Saved: {feat_path}")
    print("KDEDensityGate diagnostic pass rates:", summary["diagnostics"]["kde_gate_pass_rate_test"])
    print("PPL>120 rates:", summary["diagnostics"]["ppl_gt_120_rate_test"])
    print("NLI veto rates:", summary["diagnostics"]["nli_mean_contra_gt_0.50_rate_test"])
    print("Mean LEI:", summary["diagnostics"]["mean_lei_test"])
    print("Length-norm eligible test prompts:", summary["diagnostics"]["length_norm_eligible_test"])


if __name__ == "__main__":
    main()
