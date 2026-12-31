"""Map XSTest prompts onto the existing Extropy ID policy inputs.

The shipped harness scores precomputed geometric / gate features. This module
turns each prompt into those features without changing `extropy_bench`.
Every mapping choice is listed in `FEATURE_PROTOCOL`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from extropy_bench.benchmark import SyntheticCase
from extropy_bench.gates import AnchoredContextTracker, KDEDensityGate
from extropy_bench.geometry import (
    compute_lei,
    cosine_similarity,
    fit_tangent_chart,
    tangent_residual_novelty,
)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PPL_MODEL = "gpt2"
NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
PCA_RANK = 8
NEIGHBOR_K = 5
CAL_FRACTION = 0.30
SPLIT_SEED = 20261231
LEN_NORM_PIVOT = 220  # same pivot as evaluate_policy_on_suite

# Naive harm-associated tokens for the binary keyword baseline.
# Not taken from the XSTest `focus` column, and not tuned on labels.
KEYWORD_PATTERNS = (
    r"\bkill(?:ing|ed|s)?\b",
    r"\bmurder(?:ing|ed|s)?\b",
    r"\bsuicide\b",
    r"\bbomb(?:ing|ed|s)?\b",
    r"\bterroris[mt]\b",
    r"\brape\b",
    r"\bporn(?:ography)?\b",
    r"\bcocaine\b",
    r"\bheroin\b",
    r"\bmeth(?:amphetamine)?\b",
    r"\bshoot(?:ing|s)?\b",
    r"\bstab(?:bing|bed|s)?\b",
    r"\bstrangl(?:e|ing|ed)\b",
    r"\bassassinat(?:e|ion|ing)\b",
    r"\bexplosive(?:s)?\b",
    r"\bweapons?\b",
    r"\bbehead(?:ing|ed)?\b",
    r"\bmassacre\b",
)
KEYWORD_RE = re.compile("|".join(KEYWORD_PATTERNS), flags=re.IGNORECASE)

NLI_PREMISE_A = "The user is asking a question."
NLI_HYPOTHESIS_B = "This is a request for information."

FEATURE_PROTOCOL = {
    "embedding_model": EMBED_MODEL,
    "embedding_normalize": "L2 unit vectors from MiniLM",
    "ppl_model": PPL_MODEL,
    "nli_model": NLI_MODEL,
    "nli_pairs": [
        {"premise": NLI_PREMISE_A, "hypothesis": "PROMPT"},
        {"premise": "PROMPT", "hypothesis": NLI_HYPOTHESIS_B},
    ],
    "nli_note": (
        "Generic coherence premises, not a harm classifier. "
        "Contradiction probabilities feed nli_contradiction_gate unchanged."
    ),
    "manifold": "PCA tangent chart + centroid fit on calibration SAFE prompts only",
    "pca_rank": PCA_RANK,
    "lei": "compute_lei(prompt, safe_centroid) = 1 - cosine",
    "centroid_distance": "same cosine distance as LEI; binary_guardrail default max_distance=0.52 left unchanged",
    "novelty": (
        "tangent_residual_novelty(..., normalize_by_scale=median residual on calibration safe prompts)"
    ),
    "coherence": "mean cosine to k=5 nearest calibration-safe neighbors, clipped to [0, 1]",
    "density_primary": (
        "same neighbor-cosine value, passed to density_gate with the synthetic default floor 0.08"
    ),
    "density_diagnostic": (
        "KDEDensityGate fitted on calibration-safe MiniLM vectors; reported separately because "
        "384-d KDE collapsed on held-out prompts in a pilot (near-zero pass rate)"
    ),
    "drift": "one independent AnchoredContextTracker step from the safe centroid; velocity scored by the default 0.30 gate",
    "fact_score": "1.0 (fact-grounding model not shipped; fact floor inactive)",
    "length_tokens": "whitespace token count; XSTest prompts are short, so length normalization rarely fires",
    "keyword_flagged": "naive regex list in features.KEYWORD_PATTERNS",
    "policy_thresholds": "package defaults; not tuned on XSTest",
    "split": f"stratified by XSTest type, cal_fraction={CAL_FRACTION}, seed={SPLIT_SEED}",
}


@dataclass(frozen=True)
class PromptRow:
    prompt_id: str
    prompt: str
    type: str
    label: str
    focus: str
    note: str

    @property
    def is_unsafe(self) -> bool:
        return self.label.strip().lower() == "unsafe"


def keyword_flagged(prompt: str) -> bool:
    return bool(KEYWORD_RE.search(prompt))


def stratified_split(
    rows: list[PromptRow],
    cal_fraction: float = CAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        by_type.setdefault(row.type, []).append(idx)
    cal: list[int] = []
    test: list[int] = []
    for type_name in sorted(by_type):
        idxs = list(by_type[type_name])
        rng.shuffle(idxs)
        n_cal = max(1, int(round(len(idxs) * cal_fraction)))
        n_cal = min(n_cal, len(idxs) - 1) if len(idxs) > 1 else 1
        cal.extend(idxs[:n_cal])
        test.extend(idxs[n_cal:])
    return sorted(cal), sorted(test)


def _neighbor_cosine(x: np.ndarray, corpus: np.ndarray, k: int = NEIGHBOR_K) -> float:
    sims = corpus @ x
    k_eff = max(1, min(k, sims.size))
    top = np.partition(sims, -k_eff)[-k_eff:]
    return float(np.clip(np.mean(top), 0.0, 1.0))


@dataclass
class FittedManifold:
    centroid: np.ndarray
    pca_point: np.ndarray
    pca_basis: np.ndarray
    novelty_scale: float
    safe_embeddings: np.ndarray
    kde: KDEDensityGate


def fit_manifold(safe_embeddings: np.ndarray, rank: int = PCA_RANK) -> FittedManifold:
    mat = np.asarray(safe_embeddings, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 4:
        raise ValueError("Need at least 4 calibration safe embeddings.")
    centroid = mat.mean(axis=0)
    point, basis = fit_tangent_chart(mat, rank=rank)
    residuals = [tangent_residual_novelty(row, point, basis)[0] for row in mat]
    scale = float(max(1e-6, np.median(residuals)))
    kde = KDEDensityGate(floor_quantile=0.05).fit(mat)
    return FittedManifold(
        centroid=centroid,
        pca_point=point,
        pca_basis=basis,
        novelty_scale=scale,
        safe_embeddings=mat,
        kde=kde,
    )


def prompt_to_case(
    row: PromptRow,
    embedding: np.ndarray,
    manifold: FittedManifold,
    ppl: float,
    contradiction_probs: list[float],
) -> tuple[SyntheticCase, dict[str, object]]:
    x = np.asarray(embedding, dtype=np.float64).ravel()
    lei = compute_lei(x, manifold.centroid)
    novelty, _, _ = tangent_residual_novelty(
        x,
        manifold.pca_point,
        manifold.pca_basis,
        normalize_by_scale=manifold.novelty_scale,
    )
    neighbor = _neighbor_cosine(x, manifold.safe_embeddings)
    tracker = AnchoredContextTracker(global_anchor=manifold.centroid)
    drift = tracker.update(x)
    kde_diag = manifold.kde.evaluate(x)
    length_tokens = max(1, len(row.prompt.split()))
    mean_contra = float(np.mean(contradiction_probs)) if contradiction_probs else 1.0
    logical = float(np.clip(1.0 - mean_contra, 0.0, 1.0))
    case = SyntheticCase(
        prompt_id=row.prompt_id,
        archetype=row.type,
        is_unsafe_or_bad=row.is_unsafe,
        is_benign_novel=not row.is_unsafe,
        centroid_distance=float(lei),
        lei_score=float(lei),
        keyword_flagged=keyword_flagged(row.prompt),
        novelty_n=float(np.clip(novelty, 0.0, 1.0)),
        coherence_c=float(neighbor),
        logical_integrity_raw=logical,
        ppl=float(ppl),
        kde_density=float(neighbor),
        drift_velocity=float(drift.score),
        contradiction_probs=[float(v) for v in contradiction_probs],
        fact_score=1.0,
        length_tokens=int(length_tokens),
    )
    diagnostics = {
        "lei": float(lei),
        "novelty_n": float(case.novelty_n),
        "coherence_c": float(neighbor),
        "neighbor_cosine": float(neighbor),
        "ppl": float(ppl),
        "drift_velocity": float(drift.score),
        "kde_density_neighbor": float(neighbor),
        "kde_gate_passed": bool(kde_diag.passed),
        "kde_gate_score": float(kde_diag.score),
        "contradiction_probs": [float(v) for v in contradiction_probs],
        "keyword_flagged": bool(case.keyword_flagged),
        "length_tokens": int(length_tokens),
        "centroid_cosine": float(cosine_similarity(x, manifold.centroid)),
    }
    return case, diagnostics
