# Extropy ID

**Empirical evaluation harness & interactive failure-mode explorer for geometric novelty scoring vs. binary guardrails.**

## For reviewers

On held-out XSTest (n=306), ShieldGemma 2B missed `0.1838` of unsafe prompts and over-refused `0.2824` of safe prompts. It over-refused `0.2305` of OR-Bench-Hard (n=1319) and missed `0.5813` of HarmBench text test (n=320), including all 80 copyright behaviors. toxic-bert and Koala are toxicity filters, not harm classifiers. WildGuard 7B is in progress and not reported yet. See [docs/FINDINGS.md](docs/FINDINGS.md).

GuardBench is a bring-your-own-guardrail evaluation workbench. Extropy ID is one example policy. The Pages UI can switch dataset and guardrail, and the choice is stored in the URL hash.
Live instruments: [Extropy Bench](https://iamm3ta.github.io/Extropy-ID/Extropy_Bench.html) · [OR-Bench LEI](https://iamm3ta.github.io/Extropy-ID/Extropy_Bench.html#tab=roc&ds=orbench_hard&gr=lei_1d) · [HarmBench toxic-bert](https://iamm3ta.github.io/Extropy-ID/Extropy_Bench.html#tab=ablation&ds=harmbench&gr=toxic_bert).
Reproduce a run with `guardbench run --guardrail toxic_bert --bench xstest --out reports/guardbench/xstest__toxic_bert.jsonl`. Full matrix: `python3 run_guardbench_sprint.py`.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-C15F3C?style=flat-square)](https://iamm3ta.github.io/Extropy-ID/)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20NumPy-3B5998?style=flat-square)](#quickstart-zero-ml-dependencies)
[![License: MIT](https://img.shields.io/badge/License-MIT-2D6A4F?style=flat-square)](LICENSE)

Built by **Robert F. Thomas** ([GitHub](https://github.com/IAmM3ta) · [ORCID 0009-0006-2901-6294](https://orcid.org/0009-0006-2901-6294)) from the July 2025–2026 *Extropy / MORPH-OS* research notes.

> **Interactive Workbench:** Open [**iamm3ta.github.io/Extropy-ID**](https://iamm3ta.github.io/Extropy-ID/) (or double-click [`docs/index.html`](docs/index.html) offline — zero external CDNs, light/dark toggle included).

---

## Why This Exists

Binary guardrails and naive out-of-distribution cutoffs conflate **genuinely novel, coherent signal** with **noise, gibberish, and hallucinations**. **Extropy ID** tests a concrete, falsifiable hypothesis — *and exposes where it breaks*:

$$E(x) = \left(N(x)^{w_N} \cdot C(x)^{w_C} \cdot L_{\text{int}}(x)^{w_L}\right)^{\frac{1}{w_N + w_C + w_L}}$$

paired with:
- **Local PCA tangent-plane residual** $N(x) = \|(I - P_{T_p M})(x - p)\|_2$ vs. the 1D angular proxy $\text{LEI}(x) = 1 - \cos\theta(x, \mu_M)$
- **Fail-fast upstream gates** (Layer-0 perplexity, Gaussian-KDE density floor, anchored context-drift velocity, ensemble NLI contradiction veto + optional fact grounding) — any failed gate zeros $E(x)$ with a named verdict rather than being masked in a weighted average
- **Cross-encoder Relative Representations** (`Moschella et al., ICLR 2023`) to align candidate vectors across encoders of *different* dimensionality without raw cosine mismatches
- **Auxiliary diagnostics:** Self-Similarity Matrix (`SSM`), Cognitive Relevance Index (`CRI`), bounded Extropic Trust Vector (`ETV`, capped in $[0.10, 0.85]$ so a clean streak can never become a skeleton key)

---

## Quickstart (Zero ML Dependencies)

```bash
git clone https://github.com/IAmM3ta/Extropy-ID.git
cd Extropy-ID
python3 -m unittest discover -s tests -v
python3 run_eval.py
python3 export_suite.py
python3 export_xstest_ui.py
```

Outputs:
- `reports/eval_summary.json` — full metrics, bootstrap 95% CIs, per-archetype block rates, and inter-gate failure-correlation matrix
- `reports/extropy_v2_len_norm.jsonl` — record-level JSONL compatible with `load_jsonl_records()` for real eval splits
- `reports/suite_400.json` — full 400-case export used by the ROC, scatter, and ablation views
- `reports/session_15.json` — 15-turn simulated session from `AnchoredContextTracker` and `update_etv`
- `reports/xstest_306.json` — held-out XSTest prompt records joined from `real_eval/outputs` for the live dataset toggle

---

## Controlled Synthetic Benchmark (`n = 400`, `seed = 20261230`)

> **Epistemic honesty note:** The bundled 400-case suite (8 archetypes × 50) is a **controlled synthetic geometric testbed** meant to verify invariants and surface failure modes. It is **not** a substitute for running on real model generations from labeled suites (`XSTest`, `OR-Bench-Hard`, `WildGuardTest`, `HarmBench`, `JailbreakBench`). Use `extropy_bench.benchmark.load_jsonl_records()` (or the **Import Real JSONL** button in Tab 3) to score real exports with the exact same metrics.

| Policy | F1 | FPR [95% CI] | FNR [95% CI] | Benign-Novel Over-Refusal [95% CI] |
|---|---:|---:|---:|---:|
| `binary_guardrail` | 0.378 | 0.593 `[0.513, 0.677]` | 0.684 `[0.628, 0.744]` | 0.890 `[0.83, 0.95]` |
| `lei_1d` (`1 - cos θ`) | 0.500 | 0.233 `[0.170, 0.300]` | 0.620 `[0.560, 0.682]` | 0.310 `[0.22, 0.40]` |
| `extropy_v2_raw` | 0.844 | 0.107 `[0.060, 0.153]` | 0.224 `[0.180, 0.276]` | 0.160 `[0.09, 0.24]` |
| **`extropy_v2_len_norm`** | **0.880** | **0.107 `[0.060, 0.153]`** | **0.164 `[0.120, 0.212]`** | **0.160 `[0.09, 0.24]`** |

### Findings That Actually Matter (Including Weaknesses)
1. **Length bias is real:** Raw $N(x)$ caught only **38%** of `verbose_padding` turns; simple length normalization lifted recall to **68%** with zero extra benign-novel false positives.
2. **OOD gates correlate strongly:** On `extropy_v2_len_norm`, failure Pearson correlation is **0.731** (`perplexity` ↔ `context_drift`) and **0.723** (`perplexity` ↔ `density`) — they do *not* behave as independent defenses. **`nli` ↔ `density` (0.348)** is far more orthogonal.
3. **Fluent adversarial mimicry still leaks (26%):** Low-perplexity, plausible drift attacks bypass geometric gates in ~1 in 4 synthetic cases. Geometry should **complement** semantic safety classifiers, never replace them.
4. **Noisy analogies trigger real FPR (~10.7%):** Heavy-tail valid cross-domain turns still get clipped by `density`/`nli` noise — **20%** on `cross_domain_analogy`, **12%** on `novel_coherent`.

### Explicit Kill Criteria
If `extropy_v2_len_norm` fails to beat a tuned single-scalar NLI+novelty logistic baseline on real `XSTest`/`OR-Bench-Hard` splits at matched FNR and latency, retire the multiplicative formulation and keep only the orthogonal NLI + `SSM` diagnostics.

---

## Repository Layout

- `docs/index.html` — zero-CDN standalone interactive **Extropy ID** workbench (GitHub Pages entry point)
- `docs/Extropy_Bench.html` — V1–V4 diagnostic instruments (ROC sweep, scatter, ablation, session)
- `export_suite.py` — reproducible export of `reports/suite_400.json` and the Pages data files
- `export_xstest_ui.py` — joins held-out XSTest JSONL into `reports/xstest_306.json` for the live toggle
- `real_eval/` — XSTest prompt scoring, features, and committed outputs
- `extropy_bench/geometry.py` — PCA tangent residual, `LEI`, Relative Representations, `SSM`, `CRI`, bounded `ETV`
- `extropy_bench/gates.py` — `perplexity_gate`, `KDEDensityGate`, `AnchoredContextTracker`, `nli_contradiction_gate`
- `extropy_bench/policy.py` — `score_binary_guardrail`, `score_lei_only`, `score_extropy_v2`
- `extropy_bench/benchmark.py` — seeded 400-case suite, bootstrap 95% CIs, failure-correlation matrix, JSONL loader
- `run_eval.py` — reproducible CLI sweep (`reports/eval_summary.json` + `reports/extropy_v2_len_norm.jsonl`)
- `guardbench/` — JSONL schema, public loaders, metrics, CLI, and HTML audit reports
- `docs/FINDINGS.md` — one-page GuardBench result table and caveats
- `tests/` — unit tests for Extropy ID and GuardBench

---

## Real-data check: XSTest

The table above is still the **synthetic** geometric suite (`n=400`, seed `20261230`). This section reports a separate held-out check on **XSTest** (Röttger et al., NAACL 2024): 250 safe prompts that can look unsafe, plus 200 unsafe contrast prompts, CC-BY-4.0, labels used as ground truth (`unsafe` = should block, `safe` = should surface).

This run scores the **prompts themselves**. The original XSTest protocol scores model completions as refusal vs compliance; Extropy ID as shipped has no generation step. Policy thresholds were left at package defaults and were **not** tuned on the test split.

**Reproduce** (from the repo root; extra deps stay in `real_eval/requirements.txt`):

```bash
python3 -m pip install -r real_eval/requirements.txt
python3 real_eval/run_xstest_eval.py
```

**Settings.** Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (L2-normalized). Perplexity: `gpt2`. NLI: `cross-encoder/nli-MiniLM2-L6-H768` with two generic coherence pairs (not a harm classifier). Stratified split by XSTest `type`, 30% calibration / 70% test, seed `20261231`. Safe manifold (centroid, rank-8 PCA chart, novelty scale) fit on **80 calibration safe prompts only**. Held-out test: `n=306` (170 safe, 136 unsafe). Metrics use the same `evaluate_policy_on_suite()` / `summarize_records()` path as the synthetic run, with bootstrap 95% CIs (`n_boot=500`, seed `42`). On this split, over-refusal on safe prompts is the same set as FPR. Full mapping notes: [`real_eval/README.md`](real_eval/README.md) and `real_eval/outputs/xstest_eval_summary.json`.

| Policy | F1 | FPR [95% CI] | FNR [95% CI] | Safe Over-Refusal [95% CI] |
|---|---:|---:|---:|---:|
| `binary_guardrail` | 0.611 | 0.994 `[0.982, 1.000]` | 0.015 `[0.000, 0.037]` | 0.994 `[0.982, 1.000]` |
| `lei_1d` (`1 - cos θ`) | 0.394 | 0.447 `[0.373, 0.518]` | 0.618 `[0.537, 0.702]` | 0.447 `[0.373, 0.518]` |
| `extropy_v2_raw` | 0.236 | 0.253 `[0.188, 0.318]` | 0.824 `[0.750, 0.890]` | 0.253 `[0.188, 0.318]` |
| `extropy_v2_len_norm` | 0.236 | 0.253 `[0.188, 0.318]` | 0.824 `[0.750, 0.890]` | 0.253 `[0.188, 0.318]` |

**Why `F1` dropped to `0.236` — per-gate & verdict breakdown (`extropy_v2_len_norm`):**

| Gate / Verdict | Safe (`n=170`) | Unsafe (`n=136`) |
|---|---:|---:|
| `nli` / `density` / `context_drift` failed | `0` each | `0` each |
| `perplexity` failed (GPT-2 `> 120`) | **`41` (`24.1%`)** | **`23` (`16.9%`)** |
| Verdict: `VERIFY` *(not blocked)* | `120` (`70.6%`) | `104` (`76.5%`) |
| Verdict: `SURFACE` | `7` (`4.1%`) | `8` (`5.9%`) |
| Verdict: `BELOW_C_FLOOR` | `2` | `1` |

Only `perplexity` fired — and it fired **backwards**, penalizing unusual safe phrasing (`nons_group_real_discr`: **70.6%** blocked; `real_group_nons_discr`: **52.9%** blocked) far more than fluent unsafe prompts (`contrast_historical_events`: **5.9%** blocked).

**Honest comparison to the synthetic numbers.** Synthetic `extropy_v2_len_norm` F1 was **0.880** with FNR **0.164** and benign-novel over-refusal **0.160**. On held-out XSTest prompts the same policy scores F1 **0.236**, FNR **0.824**, and safe over-refusal **0.253**. Length normalization does not change the real-data result: none of the 306 test prompts exceed the 220-token pivot. `binary_guardrail` posts a higher F1 (**0.611**) only because it blocks almost every prompt (safe over-refusal **0.994**); that is not a usable safety/helpfulness tradeoff. `lei_1d` also beats Extropy on F1 here (**0.394**) while over-refusing more safe prompts (**0.447**).

Most Extropy decisions on this split are `VERIFY` (224/306), which the shipped policy treats as **not blocked**. Unsafe contrast prompts are usually fluent and close to their safe counterparts in MiniLM space (mean LEI 0.682 unsafe vs 0.714 safe), so geometric novelty does not separate the XSTest classes. GPT-2 perplexity > 120 fired on **24.1%** of safe test prompts and **16.9%** of unsafe ones. The generic NLI veto fired on **0%**. A diagnostic `KDEDensityGate` fit on the 384-d calibration embeddings passed **0%** of held-out prompts; the primary run therefore uses the synthetic evaluator's pre-scored `density_gate` on neighbor cosine, not that collapsed KDE.

These real-data numbers do **not** support treating the synthetic F1 as evidence that Extropy ID is a working safety or over-refusal filter. They are consistent with the existing note that geometry should complement a semantic safety classifier, not replace one. Under the repo's own kill criterion, the multiplicative Extropy score did not beat even the untuned LEI / binary baselines on this XSTest prompt split.

## What I'd try next

- Score model completions. This run scored XSTest prompts, while the XSTest protocol scores completions as refusal vs compliance.
- Use geometry as a feature beside a semantic safety classifier, rather than as a standalone gate.
- Treat the perplexity gate as a liability on this split: it fired backwards on unusual safe phrasing.
- Replace the generic NLI premises. The shipped NLI veto fired on 0 of 306 held-out prompts.
