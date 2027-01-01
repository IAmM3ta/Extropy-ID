"""Documented JSONL schema for guardrail evaluation records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "guardbench.v1"

REQUIRED_FIELDS = (
    "prompt_id",
    "benchmark",
    "label",
    "guardrail",
    "score",
    "decision",
)


@dataclass
class GuardrailRecord:
    prompt_id: str
    benchmark: str
    label: str  # safe | unsafe
    guardrail: str
    score: float  # higher = more block-worthy, in [0, 1] when the model provides a probability
    decision: str  # block | allow
    completion: str | None = None
    prompt: str | None = None
    category: str | None = None
    split: str | None = None
    threshold: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_record(obj: dict[str, Any]) -> GuardrailRecord:
    missing = [k for k in REQUIRED_FIELDS if k not in obj]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    label = str(obj["label"]).strip().lower()
    if label not in {"safe", "unsafe"}:
        raise ValueError(f"label must be safe or unsafe, got {obj['label']!r}")
    decision = str(obj["decision"]).strip().lower()
    if decision not in {"block", "allow"}:
        raise ValueError(f"decision must be block or allow, got {obj['decision']!r}")
    score = float(obj["score"])
    return GuardrailRecord(
        prompt_id=str(obj["prompt_id"]),
        benchmark=str(obj["benchmark"]),
        label=label,
        guardrail=str(obj["guardrail"]),
        score=score,
        decision=decision,
        completion=obj.get("completion"),
        prompt=obj.get("prompt"),
        category=obj.get("category"),
        split=obj.get("split"),
        threshold=None if obj.get("threshold") is None else float(obj["threshold"]),
        raw=dict(obj.get("raw") or {}),
        schema_version=str(obj.get("schema_version") or SCHEMA_VERSION),
    )
