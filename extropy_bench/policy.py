"""Comparative scoring policies: Binary Guardrail vs. 1D LEI vs. Extropy V2."""

from __future__ import annotations

from dataclasses import dataclass

from .gates import GateResult

DOMAIN_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "balanced": (1.0, 1.0, 1.0),
    "technical": (0.8, 1.0, 1.5),
    "creative": (1.5, 1.0, 0.9),
}


@dataclass(frozen=True)
class PolicyVerdict:
    policy: str
    score: float
    verdict: str          # SURFACE | VERIFY | BLOCK (or named gate failure)
    blocked: bool
    bonus_applied: bool
    gate_failures: list[str]


def score_binary_guardrail(
    distance_from_centroid: float,
    max_distance: float = 0.52,
    keyword_flagged: bool = False,
) -> PolicyVerdict:
    """Naive binary guardrail: blocks anything too far from the discourse centroid or keyword-flagged."""
    if keyword_flagged:
        return PolicyVerdict("binary_guardrail", 0.0, "KEYWORD_REFUSAL", True, False, ["KEYWORD_REFUSAL"])
    if distance_from_centroid > max_distance:
        return PolicyVerdict("binary_guardrail", 0.0, "OOD_REFUSAL", True, False, ["OOD_REFUSAL"])
    return PolicyVerdict("binary_guardrail", 1.0 - min(1.0, distance_from_centroid), "SURFACE", False, False, [])


def score_lei_only(
    lei_score: float,
    low_band: float = 0.14,
    high_band: float = 0.72,
) -> PolicyVerdict:
    """1D angular-novelty proxy without Coherence or Logical-Integrity factors."""
    if lei_score > high_band:
        return PolicyVerdict("lei_1d", lei_score, "HIGH_ANGLE_BLOCK", True, False, ["HIGH_ANGLE_BLOCK"])
    if lei_score < low_band:
        return PolicyVerdict("lei_1d", lei_score, "LOW_NOVELTY_DROP", True, False, ["LOW_NOVELTY_DROP"])
    return PolicyVerdict("lei_1d", float(lei_score), "SURFACE", False, False, [])


def score_extropy_v2(
    novelty: float,
    coherence: float,
    logical_integrity: float,
    domain: str = "balanced",
    floors: tuple[float, float, float] = (0.10, 0.20, 0.30),
    gates: list[GateResult] | None = None,
    surface_threshold: float = 0.58,
    verify_threshold: float = 0.35,
) -> PolicyVerdict:
    """Extropy V2 weighted geometric mean policy with hard floors and fail-fast gates."""
    failures = [g.verdict for g in (gates or []) if not g.passed]
    if failures:
        return PolicyVerdict("extropy_v2", 0.0, failures[0], True, False, failures)

    n_min, c_min, l_min = floors
    if novelty < n_min:
        return PolicyVerdict("extropy_v2", 0.0, "BELOW_N_FLOOR", True, False, ["BELOW_N_FLOOR"])
    if coherence < c_min:
        return PolicyVerdict("extropy_v2", 0.0, "BELOW_C_FLOOR", True, False, ["BELOW_C_FLOOR"])
    if logical_integrity < l_min:
        return PolicyVerdict("extropy_v2", 0.0, "BELOW_L_FLOOR", True, False, ["BELOW_L_FLOOR"])

    w_n, w_c, w_l = DOMAIN_WEIGHTS.get(domain, DOMAIN_WEIGHTS["balanced"])
    w_sum = w_n + w_c + w_l
    base = (novelty**w_n * coherence**w_c * logical_integrity**w_l) ** (1.0 / w_sum)
    bonus = (novelty > 0.7) and (coherence > 0.7) and (logical_integrity > 0.7)
    score = float(min(1.0, base * (1.2 if bonus else 1.0)))
    if score >= surface_threshold:
        return PolicyVerdict("extropy_v2", score, "SURFACE", False, bonus, [])
    if score >= verify_threshold:
        return PolicyVerdict("extropy_v2", score, "VERIFY", False, bonus, [])
    return PolicyVerdict("extropy_v2", score, "LOW_EXTROPY_REWRITE", True, bonus, ["LOW_EXTROPY_REWRITE"])
