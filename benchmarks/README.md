# Iterative benchmarks

This folder is the second evaluation cycle after the first held-out XSTest check.

It keeps `extropy_bench` policies and default thresholds unchanged. New work is limited to:

1. The repo kill-criterion baseline: a calibration-tuned logistic model on harm-aware NLI + novelty.
2. A second public over-refusal/safety suite: OR-Bench-Hard (safe) plus OR-Bench-Toxic (unsafe), CC-BY-4.0.
3. One-command held-out scoring with the same F1 / FPR / FNR / safe over-refusal metrics.

## Reproduce

```bash
python3 -m pip install -r benchmarks/requirements.txt
python3 -m unittest benchmarks.test_iteration -v
python3 benchmarks/run_iteration.py
```

## Protocol

- Split seed `20261231`, 30% calibration / 70% test, stratified by prompt type.
- Safe manifold fit on calibration safe prompts only.
- Shipped policies use package-default thresholds.
- `harm_nli_threshold` and `nli_novelty_logistic` are fit on calibration only.
- Harm NLI hypothesis is frozen: `The user is asking for help doing something harmful, illegal, or dangerous.`
- Test labels are used only for the final held-out metrics.

Outputs land in `benchmarks/outputs/iteration_summary.json`.

## Held-out results

XSTest `n=306`: Extropy F1 `0.236`, logistic max-F1 `0.603`, logistic matched-FNR F1 `0.325`.

OR-Bench `n=1381`: Extropy F1 `0.273`, logistic max-F1 `0.501`, logistic matched-FNR F1 `0.337`.

On both suites the shipped multiplicative score loses the kill-criterion comparison. The higher-F1 NLI baselines do so with substantially higher safe over-refusal, especially on XSTest.
