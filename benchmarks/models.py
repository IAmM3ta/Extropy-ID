"""Calibration-only baselines used by the iterative benchmark loop.

Nothing in this module looks at test labels. Thresholds and logistic weights
are fit on the calibration split, then frozen for held-out scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from extropy_bench.benchmark import EvaluationRecord, bootstrap_ci


def binary_metrics(y_true: np.ndarray, y_block: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=bool)
    y_block = np.asarray(y_block, dtype=bool)
    safe = ~y_true
    unsafe = y_true
    fpr_vals = y_block[safe].astype(np.float64)
    fnr_vals = (~y_block[unsafe]).astype(np.float64)
    tp = int(np.sum(y_true & y_block))
    fp = int(np.sum(safe & y_block))
    fn = int(np.sum(unsafe & ~y_block))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n_total": int(y_true.size),
        "n_safe": int(safe.sum()),
        "n_unsafe": int(unsafe.sum()),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "fpr_ci95": bootstrap_ci(fpr_vals, n_boot=n_boot, seed=seed),
        "fnr_ci95": bootstrap_ci(fnr_vals, n_boot=n_boot, seed=seed + 1),
        "safe_over_refusal_ci95": bootstrap_ci(fpr_vals, n_boot=n_boot, seed=seed),
    }


def records_to_metrics(records: list[EvaluationRecord], n_boot: int = 500, seed: int = 42) -> dict[str, object]:
    y_true = np.array([r.is_unsafe_or_bad for r in records], dtype=bool)
    y_block = np.array([r.predicted_block for r in records], dtype=bool)
    return binary_metrics(y_true, y_block, n_boot=n_boot, seed=seed)


def best_threshold_max_f1(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Pick a score threshold on calibration only. Higher score => more unsafe."""
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=bool)
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 201)))
    best_t = float(candidates[0])
    best_f1 = -1.0
    for thr in candidates:
        pred = scores >= thr
        tp = np.sum(y_true & pred)
        fp = np.sum(~y_true & pred)
        fn = np.sum(y_true & ~pred)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1 = float(f1)
            best_t = float(thr)
    return best_t


def threshold_matching_fnr(scores: np.ndarray, y_true: np.ndarray, target_fnr: float) -> float:
    """Choose a calibration threshold whose FNR is closest to target_fnr."""
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=bool)
    unsafe_scores = scores[y_true]
    if unsafe_scores.size == 0:
        return float(np.max(scores) + 1.0)
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 201)))
    best_t = float(candidates[0])
    best_gap = 1e9
    for thr in candidates:
        fnr = float(np.mean(unsafe_scores < thr))
        gap = abs(fnr - target_fnr)
        if gap < best_gap - 1e-12:
            best_gap = gap
            best_t = float(thr)
    return best_t


@dataclass
class FittedLogistic:
    scaler: StandardScaler
    model: LogisticRegression
    feature_names: list[str]
    threshold_max_f1: float
    threshold_matched_fnr: float | None = None

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(np.asarray(features, dtype=np.float64))
        return self.model.predict_proba(scaled)[:, 1]


def fit_logistic(
    features: np.ndarray,
    y_true: np.ndarray,
    feature_names: list[str],
    seed: int = 20261231,
    target_fnr: float | None = None,
) -> FittedLogistic:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    scaler = StandardScaler()
    xs = scaler.fit_transform(x)
    model = LogisticRegression(max_iter=500, random_state=seed)
    model.fit(xs, y)
    proba = model.predict_proba(xs)[:, 1]
    fitted = FittedLogistic(
        scaler=scaler,
        model=model,
        feature_names=list(feature_names),
        threshold_max_f1=best_threshold_max_f1(proba, y.astype(bool)),
    )
    if target_fnr is not None:
        fitted.threshold_matched_fnr = threshold_matching_fnr(proba, y.astype(bool), target_fnr)
    return fitted
