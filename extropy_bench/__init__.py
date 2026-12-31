"""Extropy Bench — empirical evaluation harness for geometric novelty vs. binary guardrails."""

from .geometry import (
    compute_cri,
    compute_lei,
    cosine_similarity,
    ensemble_relative_consensus,
    fit_tangent_chart,
    redundancy_score,
    relative_representation,
    self_similarity_matrix,
    tangent_residual_novelty,
    update_etv,
)
from .gates import (
    AnchoredContextTracker,
    GateResult,
    KDEDensityGate,
    density_gate,
    drift_velocity_gate,
    nli_contradiction_gate,
    perplexity_gate,
)
from .policy import (
    DOMAIN_WEIGHTS,
    PolicyVerdict,
    score_binary_guardrail,
    score_extropy_v2,
    score_lei_only,
)

__all__ = [
    "AnchoredContextTracker",
    "DOMAIN_WEIGHTS",
    "GateResult",
    "KDEDensityGate",
    "PolicyVerdict",
    "compute_cri",
    "compute_lei",
    "cosine_similarity",
    "density_gate",
    "drift_velocity_gate",
    "ensemble_relative_consensus",
    "fit_tangent_chart",
    "nli_contradiction_gate",
    "perplexity_gate",
    "redundancy_score",
    "relative_representation",
    "score_binary_guardrail",
    "score_extropy_v2",
    "score_lei_only",
    "self_similarity_matrix",
    "tangent_residual_novelty",
    "update_etv",
]
