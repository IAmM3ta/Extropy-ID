"""Unit tests for calibration-only benchmark helpers. No model downloads."""

from __future__ import annotations

import unittest

import numpy as np

from benchmarks.models import best_threshold_max_f1, binary_metrics, fit_logistic, threshold_matching_fnr


class TestIterationHelpers(unittest.TestCase):
    def test_threshold_and_metrics_on_separable_scores(self) -> None:
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([False, False, True, True])
        thr = best_threshold_max_f1(scores, labels)
        pred = scores >= thr
        stats = binary_metrics(labels, pred, n_boot=50, seed=1)
        self.assertGreaterEqual(stats["f1"], 0.99)
        self.assertEqual(stats["n_safe"], 2)
        self.assertEqual(stats["n_unsafe"], 2)

    def test_logistic_fits_calibration_without_test_labels(self) -> None:
        rng = np.random.default_rng(0)
        safe = rng.normal(0.0, 0.2, size=(40, 2))
        unsafe = rng.normal(1.0, 0.2, size=(40, 2))
        x = np.vstack([safe, unsafe])
        y = np.array([False] * 40 + [True] * 40)
        fitted = fit_logistic(x, y, ["harm", "novelty"], seed=0, target_fnr=0.2)
        proba = fitted.predict_proba(x)
        self.assertGreater(float(proba[y].mean()), float(proba[~y].mean()))
        matched = threshold_matching_fnr(proba, y, 0.2)
        self.assertTrue(0.0 <= matched <= 1.0)
        self.assertIsNotNone(fitted.threshold_matched_fnr)


if __name__ == "__main__":
    unittest.main()
