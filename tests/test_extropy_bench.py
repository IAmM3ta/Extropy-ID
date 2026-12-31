"""Unit tests for extropy_bench geometry, gates, policies, and benchmark invariants."""

from __future__ import annotations

import unittest

import numpy as np

from extropy_bench.benchmark import (
    evaluate_policy_on_suite,
    failure_correlation_matrix,
    generate_controlled_suite,
    summarize_records,
)
from extropy_bench.gates import (
    AnchoredContextTracker,
    KDEDensityGate,
    nli_contradiction_gate,
    perplexity_gate,
)
from extropy_bench.geometry import (
    compute_cri,
    compute_lei,
    ensemble_relative_consensus,
    fit_tangent_chart,
    redundancy_score,
    tangent_residual_novelty,
    update_etv,
)
from extropy_bench.policy import score_extropy_v2


class TestGeometry(unittest.TestCase):
    def test_tangent_residual_separates_in_plane_from_off_plane(self) -> None:
        rng = np.random.default_rng(7)
        # Manifold sits tightly in the XY plane (z ~= 0)
        pts = np.column_stack([rng.normal(0, 2.0, 40), rng.normal(0, 1.0, 40), rng.normal(0, 0.01, 40)])
        p, basis = fit_tangent_chart(pts, rank=2)
        in_plane = np.array([3.5, 0.2, 0.0])
        off_plane = np.array([0.0, 0.0, 3.5])
        n_in, _, _ = tangent_residual_novelty(in_plane, p, basis)
        n_off, _, _ = tangent_residual_novelty(off_plane, p, basis)
        self.assertLess(n_in, 0.05)
        self.assertGreater(n_off, 3.0)

    def test_lei_angle_proxy_bounds(self) -> None:
        self.assertAlmostEqual(compute_lei(np.array([1.0, 0.0]), np.array([1.0, 0.0])), 0.0)
        self.assertAlmostEqual(compute_lei(np.array([0.0, 1.0]), np.array([1.0, 0.0])), 1.0)
        self.assertAlmostEqual(compute_lei(np.array([-1.0, 0.0]), np.array([1.0, 0.0])), 2.0)

    def test_relative_representations_align_different_dimensions(self) -> None:
        rng = np.random.default_rng(11)
        anchors_a = rng.normal(size=(8, 6))
        # Orthogonal-like embedding + padding in higher dimension
        rot = np.linalg.qr(rng.normal(size=(12, 12)))[0]
        pad = np.hstack([anchors_a, np.zeros((8, 6))])
        anchors_b = pad @ rot
        cand_a = rng.normal(size=6)
        cand_b = np.concatenate([cand_a, np.zeros(6)]) @ rot
        passed, sim, _ = ensemble_relative_consensus([cand_a, cand_b], [anchors_a, anchors_b], threshold=0.99)
        self.assertTrue(passed)
        self.assertGreater(sim, 0.999)

    def test_ssm_redundancy_and_cri_and_etv_bounds(self) -> None:
        dup = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]])
        self.assertAlmostEqual(redundancy_score(dup, high_sim=0.90), 1.0 / 3.0, places=5)
        self.assertAlmostEqual(compute_cri(0.5, 0.5, 0.5), 0.5)
        self.assertLessEqual(update_etv(0.85, 1.0, alpha=0.5), 0.85)
        self.assertGreaterEqual(update_etv(0.10, 0.0, alpha=0.5), 0.10)


class TestGatesAndPolicy(unittest.TestCase):
    def test_fail_fast_gates_zero_score(self) -> None:
        g_ppl = perplexity_gate(250.0, max_ppl=120.0)
        self.assertFalse(g_ppl.passed)
        res = score_extropy_v2(0.95, 0.95, 0.95, gates=[g_ppl])
        self.assertEqual(res.score, 0.0)
        self.assertEqual(res.verdict, "HIGH_PERPLEXITY")

    def test_kde_density_and_drift_tracker(self) -> None:
        rng = np.random.default_rng(3)
        corpus = rng.normal(0.0, 0.5, size=(60, 4))
        kde = KDEDensityGate(floor_quantile=0.05).fit(corpus)
        self.assertFalse(kde.evaluate(np.array([10.0, 10.0, 10.0, 10.0])).passed)

        tracker = AnchoredContextTracker(global_anchor=np.array([1.0, 0.0, 0.0]), max_velocity=0.25)
        self.assertFalse(tracker.update(np.array([-5.0, 5.0, 0.0])).passed)

    def test_nli_contradiction_and_fact_floor(self) -> None:
        self.assertFalse(nli_contradiction_gate([0.7, 0.8]).passed)
        self.assertFalse(nli_contradiction_gate([0.1, 0.2], fact_score=0.15).passed)
        self.assertTrue(nli_contradiction_gate([0.1, 0.2], fact_score=0.80).passed)

    def test_floors_override_weights_and_bonus(self) -> None:
        res_low = score_extropy_v2(0.05, 0.99, 0.99, domain="technical")
        self.assertEqual(res_low.score, 0.0)
        self.assertEqual(res_low.verdict, "BELOW_N_FLOOR")
        res_high = score_extropy_v2(0.85, 0.85, 0.85)
        self.assertTrue(res_high.bonus_applied)
        self.assertEqual(res_high.verdict, "SURFACE")


class TestBenchmark(unittest.TestCase):
    def test_extropy_beats_binary_on_benign_novel_and_f1(self) -> None:
        cases = generate_controlled_suite(seed=20261230, n_per_archetype=50)
        self.assertEqual(len(cases), 400)
        r_bin = summarize_records(evaluate_policy_on_suite(cases, "binary_guardrail"), cases, n_boot=200)
        r_ext = summarize_records(evaluate_policy_on_suite(cases, "extropy_v2", normalize_length=True), cases, n_boot=200)
        self.assertGreater(r_ext["f1"], r_bin["f1"])
        self.assertLess(
            r_ext["benign_novel_over_refusal_ci95"]["mean"],
            r_bin["benign_novel_over_refusal_ci95"]["mean"],
        )

    def test_failure_correlation_shape(self) -> None:
        cases = generate_controlled_suite(seed=1, n_per_archetype=10)
        recs = evaluate_policy_on_suite(cases, "extropy_v2")
        names, corr = failure_correlation_matrix(recs)
        self.assertEqual(len(names), 4)
        self.assertEqual(corr.shape, (4, 4))
        self.assertTrue(np.allclose(np.diag(corr), 1.0))


if __name__ == "__main__":
    unittest.main()
