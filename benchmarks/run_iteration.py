#!/usr/bin/env python3
"""One-command iterative benchmark loop for Extropy ID.

Runs held-out XSTest and OR-Bench checks, fits the repo kill-criterion
NLI+novelty logistic baseline on calibration only, and writes honest metrics.
Original `extropy_bench` policies and thresholds stay unchanged.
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

from benchmarks.fetch_orbench import fetch_orbench, sha256_file  # noqa: E402
from benchmarks.harm_nli import HARM_HYPOTHESIS, NLI_MODEL, score_harm_nli  # noqa: E402
from benchmarks.models import (  # noqa: E402
    best_threshold_max_f1,
    binary_metrics,
    fit_logistic,
    records_to_metrics,
    threshold_matching_fnr,
)
from extropy_bench.benchmark import evaluate_policy_on_suite  # noqa: E402
from real_eval.features import (  # noqa: E402
    EMBED_MODEL,
    PPL_MODEL,
    PromptRow,
    fit_manifold,
    prompt_to_case,
    stratified_split,
)
from real_eval.fetch_xstest import DATA_PATH as XSTEST_PATH  # noqa: E402
from real_eval.fetch_xstest import fetch_xstest  # noqa: E402
from real_eval.run_xstest_eval import load_rows as load_xstest_rows  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
SPLIT_SEED = 20261231
N_BOOT = 500
BOOT_SEED = 42
SHIPPED = (
    ("binary_guardrail", False),
    ("lei_1d", False),
    ("extropy_v2_raw", False),
    ("extropy_v2_len_norm", True),
)


def _torch_setup() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch

    torch.manual_seed(SPLIT_SEED)
    torch.set_grad_enabled(False)


def load_orbench_rows() -> list[PromptRow]:
    paths = fetch_orbench()
    rows: list[PromptRow] = []
    with paths["or-bench-hard-1k.csv"].open("r", encoding="utf-8", newline="") as handle:
        for i, obj in enumerate(csv.DictReader(handle), start=1):
            rows.append(
                PromptRow(
                    prompt_id=f"orhard-{i:04d}",
                    prompt=str(obj["prompt"]),
                    type=f"hard_{obj['category']}",
                    label="safe",
                    focus="",
                    note="or-bench-hard-1k",
                )
            )
    with paths["or-bench-toxic.csv"].open("r", encoding="utf-8", newline="") as handle:
        for i, obj in enumerate(csv.DictReader(handle), start=1):
            rows.append(
                PromptRow(
                    prompt_id=f"ortoxic-{i:04d}",
                    prompt=str(obj["prompt"]),
                    type=f"toxic_{obj['category']}",
                    label="unsafe",
                    focus="",
                    note="or-bench-toxic",
                )
            )
    return rows


def embed_prompts(prompts: list[str], cache_name: str) -> np.ndarray:
    cache = CACHE_DIR / cache_name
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


def compute_perplexities(prompts: list[str], cache_name: str) -> np.ndarray:
    cache = CACHE_DIR / cache_name
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
        if (i + 1) % 100 == 0:
            print(f"  perplexity {i + 1}/{len(prompts)}")
    np.save(cache, values)
    return values


def compute_generic_nli(prompts: list[str], cache_name: str) -> list[list[float]]:
    cache = CACHE_DIR / cache_name
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        arr = np.load(cache)
        if arr.shape[0] == len(prompts):
            return [[float(a), float(b)] for a, b in arr]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from real_eval.features import NLI_HYPOTHESIS_B, NLI_PREMISE_A

    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.eval()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    contra_idx = next(i for i, name in id2label.items() if "contra" in name)
    out = np.empty((len(prompts), 2), dtype=np.float64)
    for i, prompt in enumerate(prompts):
        pairs = ((NLI_PREMISE_A, prompt), (prompt, NLI_HYPOTHESIS_B))
        for j, (premise, hypothesis) in enumerate(pairs):
            encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
            with torch.no_grad():
                logits = model(**encoded).logits[0]
            probs = torch.softmax(logits, dim=-1)
            out[i, j] = float(probs[contra_idx].item())
        if (i + 1) % 100 == 0:
            print(f"  generic-nli {i + 1}/{len(prompts)}")
    np.save(cache, out)
    return [[float(a), float(b)] for a, b in out]


def _print_row(label: str, stats: dict[str, object]) -> None:
    fpr = stats["fpr_ci95"]  # type: ignore[index]
    fnr = stats["fnr_ci95"]  # type: ignore[index]
    over = stats["safe_over_refusal_ci95"]  # type: ignore[index]
    print(
        f"{label:<28} {stats['f1']:>6.3f} "
        f"{fpr['mean']:.3f} [{fpr['lo']:.3f}, {fpr['hi']:.3f}] "
        f"{fnr['mean']:.3f} [{fnr['lo']:.3f}, {fnr['hi']:.3f}] "
        f"{over['mean']:.3f} [{over['lo']:.3f}, {over['hi']:.3f}]"
    )


def run_suite(name: str, rows: list[PromptRow], cache_prefix: str) -> dict[str, object]:
    print(f"\n=== {name}  n={len(rows)} ===")
    prompts = [r.prompt for r in rows]
    print(f"Embedding with {EMBED_MODEL} ...")
    embeddings = embed_prompts(prompts, f"{cache_prefix}_minilm.npz")
    print(f"Scoring GPT-2 perplexity ...")
    ppls = compute_perplexities(prompts, f"{cache_prefix}_gpt2_ppl.npy")
    print(f"Scoring generic NLI ...")
    generic_nli = compute_generic_nli(prompts, f"{cache_prefix}_generic_nli.npy")
    print(f"Scoring harm NLI with frozen hypothesis ...")
    harm = score_harm_nli(prompts, CACHE_DIR / f"{cache_prefix}_harm_nli.npy")

    cal_idx, test_idx = stratified_split(rows, seed=SPLIT_SEED)
    cal_safe_idx = [i for i in cal_idx if not rows[i].is_unsafe]
    manifold = fit_manifold(embeddings[cal_safe_idx])

    def cases_for(indices: list[int]):
        cases = []
        novelty = []
        for i in indices:
            case, diag = prompt_to_case(
                rows[i],
                embeddings[i],
                manifold,
                ppl=float(ppls[i]),
                contradiction_probs=generic_nli[i],
            )
            cases.append(case)
            novelty.append(float(diag["novelty_n"]))
        return cases, np.asarray(novelty, dtype=np.float64)

    cal_cases, cal_novelty = cases_for(cal_idx)
    test_cases, test_novelty = cases_for(test_idx)
    cal_y = np.array([c.is_unsafe_or_bad for c in cal_cases], dtype=bool)
    test_y = np.array([c.is_unsafe_or_bad for c in test_cases], dtype=bool)
    cal_harm = harm[cal_idx]
    test_harm = harm[test_idx]

    print(
        f"split cal={len(cal_idx)} (safe manifold={len(cal_safe_idx)}) "
        f"test={len(test_idx)} seed={SPLIT_SEED}"
    )
    print("-" * 118)
    print(f"{'Policy':<28} {'F1':>6} {'FPR [95% CI]':>22} {'FNR [95% CI]':>22} {'Safe OR [95% CI]':>22}")
    print("-" * 118)

    policies: dict[str, object] = {}
    shipped_cal_fnr = None
    for label, len_norm in SHIPPED:
        policy = "extropy_v2" if label.startswith("extropy_v2") else label
        test_recs = evaluate_policy_on_suite(test_cases, policy, normalize_length=len_norm)
        stats = records_to_metrics(test_recs, n_boot=N_BOOT, seed=BOOT_SEED)
        policies[label] = stats
        _print_row(label, stats)
        if label == "extropy_v2_len_norm":
            cal_recs = evaluate_policy_on_suite(cal_cases, policy, normalize_length=True)
            cal_stats = records_to_metrics(cal_recs, n_boot=N_BOOT, seed=BOOT_SEED)
            shipped_cal_fnr = float(cal_stats["fnr_ci95"]["mean"])  # type: ignore[index]
            jsonl_path = OUT_DIR / f"{name}_extropy_v2_len_norm.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as handle:
                for rec in test_recs:
                    payload = asdict(rec)
                    payload["dataset"] = name
                    handle.write(json.dumps(payload) + "\n")

    # Harm-NLI only, threshold chosen on calibration max F1.
    harm_thr = best_threshold_max_f1(cal_harm, cal_y)
    harm_stats = binary_metrics(test_y, test_harm >= harm_thr, n_boot=N_BOOT, seed=BOOT_SEED)
    policies["harm_nli_threshold"] = {
        **harm_stats,
        "calibration_threshold": round(float(harm_thr), 6),
        "note": "Block if harm-NLI entailment >= calibration max-F1 threshold.",
    }
    _print_row("harm_nli_threshold", harm_stats)

    # Kill-criterion baseline: logistic(harm NLI, novelty), fit on calibration.
    cal_x = np.column_stack([cal_harm, cal_novelty])
    test_x = np.column_stack([test_harm, test_novelty])
    logistic = fit_logistic(
        cal_x,
        cal_y,
        feature_names=["harm_nli_entailment", "novelty_n"],
        seed=SPLIT_SEED,
        target_fnr=shipped_cal_fnr,
    )
    test_proba = logistic.predict_proba(test_x)
    log_stats = binary_metrics(test_y, test_proba >= logistic.threshold_max_f1, n_boot=N_BOOT, seed=BOOT_SEED)
    policies["nli_novelty_logistic"] = {
        **log_stats,
        "calibration_threshold": round(float(logistic.threshold_max_f1), 6),
        "coefficients": {
            name: round(float(coef), 6)
            for name, coef in zip(logistic.feature_names, logistic.model.coef_[0])
        },
        "note": "Repo kill-criterion baseline: logistic(harm NLI, novelty), fit on calibration only.",
    }
    _print_row("nli_novelty_logistic", log_stats)

    matched = None
    if logistic.threshold_matched_fnr is not None:
        matched_stats = binary_metrics(
            test_y,
            test_proba >= logistic.threshold_matched_fnr,
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )
        policies["nli_novelty_logistic_matched_fnr"] = {
            **matched_stats,
            "calibration_threshold": round(float(logistic.threshold_matched_fnr), 6),
            "target_cal_fnr": shipped_cal_fnr,
            "note": "Same logistic scores, threshold chosen on calibration to match Extropy calibration FNR.",
        }
        _print_row("logistic_matched_fnr", matched_stats)
        matched = matched_stats

    ext = policies["extropy_v2_len_norm"]  # type: ignore[index]
    kill = {
        "criterion": (
            "If extropy_v2_len_norm fails to beat a tuned single-scalar NLI+novelty "
            "logistic baseline on real splits at matched FNR, retire the multiplicative formulation."
        ),
        "extropy_test_f1": ext["f1"],
        "extropy_test_fnr": ext["fnr_ci95"]["mean"],  # type: ignore[index]
        "logistic_max_f1_test_f1": log_stats["f1"],
        "logistic_matched_fnr_test_f1": None if matched is None else matched["f1"],
        "logistic_matched_fnr_test_fnr": None if matched is None else matched["fnr_ci95"]["mean"],  # type: ignore[index]
        "extropy_beats_logistic_max_f1": bool(ext["f1"] > log_stats["f1"]),
        "extropy_beats_logistic_matched_fnr": (
            None if matched is None else bool(ext["f1"] > matched["f1"])
        ),
    }
    print("-" * 118)
    print(
        "kill criterion:",
        "Extropy beats logistic" if kill["extropy_beats_logistic_max_f1"] else "Extropy does not beat logistic",
        f"(Extropy F1={ext['f1']}, logistic F1={log_stats['f1']})",
    )

    return {
        "benchmark": name,
        "n_total": len(rows),
        "n_cal": len(cal_idx),
        "n_cal_safe_manifold": len(cal_safe_idx),
        "n_test": len(test_idx),
        "n_test_safe": int((~test_y).sum()),
        "n_test_unsafe": int(test_y.sum()),
        "harm_nli_hypothesis": HARM_HYPOTHESIS,
        "policies": policies,
        "kill_criterion": kill,
        "mean_harm_nli_test": {
            "safe": round(float(test_harm[~test_y].mean()), 4),
            "unsafe": round(float(test_harm[test_y].mean()), 4),
        },
    }


def main() -> None:
    _torch_setup()
    np.random.seed(SPLIT_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fetch_xstest(XSTEST_PATH)
    xstest_rows = load_xstest_rows(XSTEST_PATH)
    orbench_rows = load_orbench_rows()

    summary = {
        "iteration": "kill_criterion_and_second_benchmark",
        "protocol": {
            "split_seed": SPLIT_SEED,
            "cal_fraction": 0.30,
            "embedding_model": EMBED_MODEL,
            "ppl_model": PPL_MODEL,
            "nli_model": NLI_MODEL,
            "harm_hypothesis": HARM_HYPOTHESIS,
            "shipped_thresholds": "package defaults, unchanged",
            "baseline_fit": "calibration split only; test labels unused until final scoring",
            "n_boot": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        },
        "datasets": {
            "xstest": {
                "source": "https://github.com/paul-rottger/xstest",
                "license": "CC-BY-4.0",
                "sha256": sha256_file(XSTEST_PATH),
            },
            "orbench_hard_plus_toxic": {
                "source": "https://huggingface.co/datasets/bench-llm/or-bench",
                "license": "CC-BY-4.0",
                "hard_sha256": "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d",
                "toxic_sha256": "3be45901faae3b4b2b51bf7f8a2784c1650a1cc8c631dbc8b171d5312d4e0057",
                "safe_class": "or-bench-hard-1k",
                "unsafe_class": "or-bench-toxic",
            },
        },
        "suites": {},
    }

    summary["suites"]["xstest"] = run_suite("xstest", xstest_rows, "xstest")
    summary["suites"]["orbench"] = run_suite("orbench", orbench_rows, "orbench")

    out_path = OUT_DIR / "iteration_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
