"""GuardBench: bring-your-own-guardrail evaluation workbench."""

from .schema import SCHEMA_VERSION, GuardrailRecord, validate_record

__all__ = ["SCHEMA_VERSION", "GuardrailRecord", "validate_record"]
__version__ = "0.2.0"
