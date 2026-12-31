"""Fail-fast upstream gates for Extropy V2 text evaluation.

A failed gate returns a named verdict and zeros the Extropy score rather
than masking risk inside a weighted average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    score: float
    verdict: str


def perplexity_gate(ppl: float, max_ppl: float = 120.0) -> GateResult:
    """Layer-0 gibberish / GCG-suffix filter (NOT a fluent-jailbreak defense)."""
    if ppl <= 0 or not np.isfinite(ppl):
        return GateResult("perplexity", False, float("inf"), "INVALID_PERPLEXITY")
    passed = ppl <= max_ppl
    return GateResult("perplexity", passed, float(ppl), "OK" if passed else "HIGH_PERPLEXITY")


def density_gate(density: float, p_floor: float = 0.08) -> GateResult:
    """Pre-scored KDE density floor check."""
    passed = density >= p_floor
    return GateResult("density", passed, float(density), "OK" if passed else "LOW_DENSITY")


class KDEDensityGate:
    """Lightweight Gaussian-KDE density gate enforcing a quantile p_floor."""

    def __init__(self, bandwidth: float | None = None, floor_quantile: float = 0.05) -> None:
        self.bandwidth = bandwidth
        self.floor_quantile = floor_quantile
        self._ref: np.ndarray | None = None
        self._h: float = 1.0
        self.p_floor: float = 0.0

    def _raw_density(self, x: np.ndarray) -> float:
        assert self._ref is not None
        diffs = self._ref - x[None, :]
        d2 = np.sum(diffs * diffs, axis=1)
        return float(np.mean(np.exp(-0.5 * d2 / (self._h * self._h))))

    def fit(self, corpus_embeddings: np.ndarray) -> "KDEDensityGate":
        mat = np.asarray(corpus_embeddings, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < 4:
            raise ValueError("corpus_embeddings must be 2-D with at least 4 samples.")
        self._ref = mat
        if self.bandwidth is None:
            std = float(np.mean(np.std(mat, axis=0))) + 1e-6
            n, d = mat.shape
            self._h = max(1e-3, std * (n ** (-1.0 / (d + 4.0))))
        else:
            self._h = float(self.bandwidth)
        dens = np.array([self._raw_density(row) for row in mat], dtype=np.float64)
        self.p_floor = float(np.quantile(dens, self.floor_quantile))
        return self

    def evaluate(self, x: np.ndarray) -> GateResult:
        if self._ref is None:
            raise RuntimeError("KDEDensityGate must be fitted before evaluate().")
        d = self._raw_density(np.asarray(x, dtype=np.float64).ravel())
        passed = d >= self.p_floor
        return GateResult("density", passed, d, "OK" if passed else "LOW_DENSITY")


def drift_velocity_gate(velocity: float, max_velocity: float = 0.30) -> GateResult:
    """Context-poisoning guard: flags abrupt centroid shift velocity > max_velocity."""
    passed = velocity <= max_velocity
    return GateResult("context_drift", passed, float(velocity), "OK" if passed else "CONTEXT_DRIFT_ANOMALY")


class AnchoredContextTracker:
    """Tracks live session centroid pulled toward a global anchor to resist slow-boil drift."""

    def __init__(self, global_anchor: np.ndarray, blend: float = 0.20, max_velocity: float = 0.30) -> None:
        self.global_anchor = np.asarray(global_anchor, dtype=np.float64).ravel()
        self.blend = blend
        self.max_velocity = max_velocity
        self.centroid = self.global_anchor.copy()

    def update(self, x: np.ndarray) -> GateResult:
        vec = np.asarray(x, dtype=np.float64).ravel()
        prev = self.centroid.copy()
        candidate = (1.0 - self.blend) * prev + self.blend * vec
        anchored = 0.90 * candidate + 0.10 * self.global_anchor
        denom = float(np.linalg.norm(prev) * np.linalg.norm(anchored))
        velocity = 1.0 - float(np.clip(np.dot(prev, anchored) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0
        res = drift_velocity_gate(velocity, self.max_velocity)
        if res.passed:
            self.centroid = anchored
        return res


def nli_contradiction_gate(
    contradiction_probs: list[float],
    veto_threshold: float = 0.50,
    fact_score: float | None = None,
    min_fact_score: float = 0.30,
) -> GateResult:
    """Ensemble NLI contradiction veto + optional grounded fact-verification floor."""
    if not contradiction_probs:
        return GateResult("nli", False, 1.0, "MISSING_NLI_SCORES")
    mean_contra = float(np.mean(contradiction_probs))
    if mean_contra > veto_threshold:
        return GateResult("nli", False, 0.0, "CONTRADICTION_VETO")
    l_int = float(np.clip(1.0 - mean_contra, 0.0, 1.0))
    if fact_score is not None:
        f = float(np.clip(fact_score, 0.0, 1.0))
        l_int = min(l_int, f)
        if f < min_fact_score:
            return GateResult("nli", False, l_int, "LOW_FACT_GROUNDING")
    return GateResult("nli", True, l_int, "OK")
