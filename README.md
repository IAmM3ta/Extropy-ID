# Extropy ID

**Empirical evaluation harness & interactive failure-mode explorer for geometric novelty scoring vs. binary guardrails.**

## For reviewers

Extropy ID is a small eval workbench: Python scores a seeded 400-case suite, and the Pages UI lets you sweep thresholds, inspect every decision, ablate gates, and step a simulated trust/drift session.
Live instruments: [V1 ROC sweep](https://iamm3ta.github.io/Extropy-ID/#tab=roc) · [V2 400-case scatter](https://iamm3ta.github.io/Extropy-ID/#tab=scatter) · [V3 gate ablation](https://iamm3ta.github.io/Extropy-ID/#tab=ablation) · [V4 session trajectory](https://iamm3ta.github.io/Extropy-ID/#tab=session) · [Extropy Bench](https://iamm3ta.github.io/Extropy-ID/Extropy_Bench.html).
Reproduce the export with `python3 export_suite.py` (writes `reports/suite_400.json` from `extropy_bench`, seed `20261230`).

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
```

Outputs:
- `reports/eval_summary.json` — full metrics, bootstrap 95% CIs, per-archetype block rates, and inter-gate failure-correlation matrix
- `reports/extropy_v2_len_norm.jsonl` — record-level JSONL compatible with `load_jsonl_records()` for real eval splits
- `reports/suite_400.json` — full 400-case export used by the ROC, scatter, and ablation views
- `reports/session_15.json` — 15-turn simulated session from `AnchoredContextTracker` and `update_etv`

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
- `extropy_bench/geometry.py` — PCA tangent residual, `LEI`, Relative Representations, `SSM`, `CRI`, bounded `ETV`
- `extropy_bench/gates.py` — `perplexity_gate`, `KDEDensityGate`, `AnchoredContextTracker`, `nli_contradiction_gate`
- `extropy_bench/policy.py` — `score_binary_guardrail`, `score_lei_only`, `score_extropy_v2`
- `extropy_bench/benchmark.py` — seeded 400-case suite, bootstrap 95% CIs, failure-correlation matrix, JSONL loader
- `run_eval.py` — reproducible CLI sweep (`reports/eval_summary.json` + `reports/extropy_v2_len_norm.jsonl`)
- `tests/test_extropy_bench.py` — 10 unit tests (`0.16s`, `OK`)
