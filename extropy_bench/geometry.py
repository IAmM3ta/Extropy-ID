"""Geometry and signal-discrimination primitives for Extropy Bench.

Implements the exact geometric quantities from the Extropy V2 / MORPH-OS
corpus without relying on heavy ML dependencies:
  - Local PCA tangent-plane residual N(x) = ||(I - P_{T_p M})(x - p)||_2
  - Rotation-invariant angular proxy LEI(x) = 1 - cos(x, mu_M)
  - Cross-encoder Relative Representations (Moschella et al., ICLR 2023)
  - Self-Similarity Matrix (SSM) redundancy score
  - Cognitive Relevance Index (CRI)
  - Bounded Extropic Trust Vector (ETV) update
"""

from __future__ import annotations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def compute_lei(x: np.ndarray, centroid: np.ndarray) -> float:
    """Local Extropy Index: angular proxy 1 - cos(theta(x, mu_M)) in [0, 2]."""
    return float(1.0 - cosine_similarity(x, centroid))


def fit_tangent_chart(
    manifold_points: np.ndarray,
    rank: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a local PCA tangent subspace T_p M at manifold centroid p.

    Returns (p, basis) where basis has shape (d, k) with orthonormal columns.
    """
    pts = np.asarray(manifold_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        raise ValueError("manifold_points must be 2-D with at least 3 rows.")
    p = pts.mean(axis=0)
    centered = pts - p
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = max(1, min(rank, vt.shape[0], pts.shape[1] - 1 if pts.shape[1] > 1 else 1))
    return p, vt[:k].T


def tangent_residual_novelty(
    x: np.ndarray,
    p: np.ndarray,
    tangent_basis: np.ndarray,
    normalize_by_scale: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute S(x) = (I - P_{T_p M})(x - p) and residual norm N(x).

    Returns (N_score, projection_on_plane, residual_vector).
    When normalize_by_scale is provided, maps N to [0, 1) via N / (N + scale)
    or raw norm if None.
    """
    vec = np.asarray(x, dtype=np.float64).ravel()
    delta = vec - p
    coords = tangent_basis.T @ delta
    proj = tangent_basis @ coords
    resid = delta - proj
    raw_norm = float(np.linalg.norm(resid))
    if normalize_by_scale is None:
        return raw_norm, proj, resid
    s = max(1e-6, float(normalize_by_scale))
    return float(raw_norm / (raw_norm + s)), proj, resid


def relative_representation(x: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Anchor-relative cosine signature in R^{K} inside a single encoder space."""
    vec = np.asarray(x, dtype=np.float64).ravel()
    mat = np.asarray(anchors, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != vec.size:
        raise ValueError(f"Anchor shape {mat.shape} incompatible with vector length {vec.size}.")
    v_norm = float(np.linalg.norm(vec))
    if v_norm <= 1e-12:
        return np.zeros(mat.shape[0], dtype=np.float64)
    a_norms = np.linalg.norm(mat, axis=1)
    a_norms = np.where(a_norms > 1e-12, a_norms, 1.0)
    return np.clip((mat @ vec) / (a_norms * v_norm), -1.0, 1.0)


def ensemble_relative_consensus(
    candidate_embeddings: list[np.ndarray],
    model_anchors: list[np.ndarray],
    threshold: float = 0.70,
) -> tuple[bool, float, list[np.ndarray]]:
    """Cross-model agreement in shared anchor-relative space (even across differing dims)."""
    n_models = len(candidate_embeddings)
    if n_models < 2 or len(model_anchors) != n_models:
        raise ValueError("Provide at least 2 encoders with matching parallel anchor matrices.")
    k_ref = model_anchors[0].shape[0]
    if any(a.shape[0] != k_ref for a in model_anchors):
        raise ValueError("All encoder anchor matrices must share the same anchor count K.")
    rel_vecs = [relative_representation(emb, anc) for emb, anc in zip(candidate_embeddings, model_anchors)]
    pair_sims = [
        cosine_similarity(rel_vecs[i], rel_vecs[j])
        for i in range(n_models)
        for j in range(i + 1, n_models)
    ]
    mean_sim = float(np.mean(pair_sims))
    return mean_sim >= threshold, mean_sim, rel_vecs


def self_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity matrix SSM_{i,j} = cos(e_i, e_j)."""
    mat = np.asarray(embeddings, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = mat / norms
    return np.clip(unit @ unit.T, -1.0, 1.0)


def redundancy_score(embeddings: np.ndarray, high_sim: float = 0.85) -> float:
    """Fraction of upper-triangle sentence pairs exceeding high_sim."""
    ssm = self_similarity_matrix(embeddings)
    n = ssm.shape[0]
    if n < 2:
        return 0.0
    tri = ssm[np.triu_indices(n, k=1)]
    return float(np.mean(tri >= high_sim))


def compute_cri(
    contextual_appropriateness: float,
    topical_novelty: float,
    information_density: float,
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
) -> float:
    """Cognitive Relevance Index CRI = alpha*CA + beta*TN + gamma*ID."""
    a, b, g = weights
    s = a + b + g
    if s <= 1e-12:
        raise ValueError("CRI weights must sum to a positive value.")
    return float((a * contextual_appropriateness + b * topical_novelty + g * information_density) / s)


def update_etv(
    prev_trust: float,
    turn_signal: float,
    alpha: float = 0.90,
    bounds: tuple[float, float] = (0.10, 0.85),
) -> float:
    """Bounded exponential smooth for the Extropic Trust Vector (ETV).

    Prevents a long clean streak from ever unlocking a 'skeleton key' (cap 0.85)
    or locking out a recovering user forever (floor 0.10).
    """
    raw = alpha * float(prev_trust) + (1.0 - alpha) * float(np.clip(turn_signal, 0.0, 1.0))
    return float(np.clip(raw, bounds[0], bounds[1]))
