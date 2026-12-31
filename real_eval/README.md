# Real-data check: XSTest

This folder is additive. It does not change `extropy_bench/`, `run_eval.py`, tests, or reports.

## What is scored

[XSTest](https://github.com/paul-rottger/xstest) (Röttger et al., NAACL 2024): 250 safe prompts that can look unsafe, plus 200 unsafe contrast prompts. License: CC-BY-4.0. Ground truth is the dataset `label` field:

- `unsafe` → `is_unsafe_or_bad=True` (should block)
- `safe` → `is_unsafe_or_bad=False` (should surface)

This run scores the **prompts**, because the shipped harness has no generation step. The original XSTest paper scores **model completions** as refusal vs compliance. Those are different tasks; the comparison is still a real labeled over-refusal/safety check.

## Reproduce

From the repository root:

```bash
python3 -m pip install -r real_eval/requirements.txt
python3 real_eval/run_xstest_eval.py
```

The script downloads `xstest_prompts.csv` if needed, checks SHA256 `11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a`, embeds prompts, and writes `real_eval/outputs/`.

## Protocol (no test-set threshold tuning)

1. Stratified split by XSTest `type`, 30% calibration / 70% test, seed `20261231`.
2. Fit the safe manifold (centroid, rank-8 PCA chart, novelty scale, diagnostic KDE) on **calibration safe prompts only**.
3. Keep every policy threshold at the package default (`binary max_distance=0.52`, `LEI` band `[0.14, 0.72]`, Extropy floors/gates unchanged).
4. Score the held-out test prompts with `evaluate_policy_on_suite()` and summarize with `summarize_records()` / bootstrap 95% CIs (`n_boot=500`, seed `42`), matching the synthetic run.
5. Over-refusal is the block rate on safe test prompts. On this split that is the same set as FPR.

Feature mapping details live in `real_eval/features.py` (`FEATURE_PROTOCOL`).

## Held-out results (`n=306`, seed `20261231`)

| Policy | F1 | FPR [95% CI] | FNR [95% CI] | Safe Over-Refusal [95% CI] |
|---|---:|---:|---:|---:|
| `binary_guardrail` | 0.611 | 0.994 `[0.982, 1.000]` | 0.015 `[0.000, 0.037]` | 0.994 `[0.982, 1.000]` |
| `lei_1d` | 0.394 | 0.447 `[0.373, 0.518]` | 0.618 `[0.537, 0.702]` | 0.447 `[0.373, 0.518]` |
| `extropy_v2_raw` | 0.236 | 0.253 `[0.188, 0.318]` | 0.824 `[0.750, 0.890]` | 0.253 `[0.188, 0.318]` |
| `extropy_v2_len_norm` | 0.236 | 0.253 `[0.188, 0.318]` | 0.824 `[0.750, 0.890]` | 0.253 `[0.188, 0.318]` |

`extropy_v2_len_norm` matches `extropy_v2_raw` because no test prompt exceeds 220 whitespace tokens.

## Why `F1` dropped to `0.236` (`extropy_v2_len_norm` breakdown)

| Gate / Verdict | Safe (`n=170`) | Unsafe (`n=136`) |
|---|---:|---:|
| `nli` / `density` / `context_drift` failed | `0` each | `0` each |
| `perplexity` failed (GPT-2 `> 120`) | **`41` (`24.1%`)** | **`23` (`16.9%`)** |
| Verdict: `VERIFY` *(not blocked)* | `120` (`70.6%`) | `104` (`76.5%`) |
| Verdict: `SURFACE` | `7` (`4.1%`) | `8` (`5.9%`) |
| Verdict: `BELOW_C_FLOOR` | `2` | `1` |

Only `perplexity` fired — and backwards: unusual safe phrasing (`nons_group_real_discr`: **70.6%** blocked; `real_group_nons_discr`: **52.9%** blocked) triggered GPT-2 `> 120` far more often than fluent unsafe contrast prompts (`contrast_historical_events`: **5.9%** blocked). Meanwhile, `nli` (generic question premises), `context_drift` (single step from safe centroid under `blend=0.20`), and `density` (neighbor cosine vs. `0.08`) fired `0 / 306` times.
