"""Shared, JSON-safe contracts for the Phase 1 A4Foot validator."""

from __future__ import annotations

from typing import Any


SCHEMA_VERSION = "a4foot-1"
VALIDATION_SCHEMA_VERSION = "a4foot-validation-1"
REQUIRED_VIEWS = ("top", "medial", "lateral")
MIN_SHORT_SIDE_PX = 1080
MIN_MEGAPIXELS = 2.0
MAX_CLIPPED_FRACTION = 0.05
# Synthetic boundary for global texture evidence; Phase 7 real-capture
# calibration may tighten this but must not silently weaken it.
MIN_LUMINANCE_STDDEV = 10.0
MIN_VIEW_CONFIDENCE = 0.80


def error(code: str, message: str, **details: Any) -> dict[str, Any]:
    """Create the stable error shape required by persisted Stage 4 results."""
    result: dict[str, Any] = {"code": code, "message": message}
    if details:
        result["details"] = details
    return result


def base_report(subject_dir: str, subject_id: str | None) -> dict[str, Any]:
    """Return fields common to every validator outcome."""
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "subject_dir": subject_dir,
        "subject_id": subject_id,
        "status": "INVALID",
        "confidence": 0.0,
        "error": None,
        "errors": [],
        "images": {},
    }
