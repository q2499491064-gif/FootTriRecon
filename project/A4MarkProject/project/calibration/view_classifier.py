"""Conservative capture-view evidence validation.

This Phase 1 classifier deliberately does not infer a medial/lateral label from
filenames or pixels.  It only validates capture evidence supplied with the
subject metadata, leaving appearance-based classification replaceable later.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Protocol

from .contracts import MIN_VIEW_CONFIDENCE, REQUIRED_VIEWS, error


class ViewClassifier(Protocol):
    """Replaceable classifier contract used by :func:`validate_subject`."""

    def classify(
        self,
        expected_view: str,
        image_metadata: Mapping[str, Any],
        capture_metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return a JSON-safe capture-view result."""


class DeclaredCaptureEvidenceClassifier:
    """Validate hand-recorded capture evidence without pretending it is vision."""

    def classify(
        self,
        expected_view: str,
        image_metadata: Mapping[str, Any],
        capture_metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        declared_view = image_metadata.get("declared_view")
        if declared_view not in REQUIRED_VIEWS or declared_view != expected_view:
            return _failure(
                "VIEW_MISMATCH",
                "Declared capture view does not match the required image slot.",
                expected_view=expected_view,
                declared_view=declared_view,
            )

        evidence = capture_metadata.get("capture_evidence")
        if not isinstance(evidence, Mapping):
            return _failure(
                "VIEW_EVIDENCE_UNAVAILABLE",
                "Capture-view evidence is required; filenames are not evidence.",
                expected_view=expected_view,
            )

        label = evidence.get("label")
        confidence = evidence.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            return _failure(
                "VIEW_EVIDENCE_UNAVAILABLE",
                "Capture-view evidence confidence must be numeric.",
                expected_view=expected_view,
            )
        try:
            confidence = float(confidence)
        except OverflowError:
            return _failure(
                "VIEW_EVIDENCE_UNAVAILABLE",
                "Capture-view evidence confidence must be finite.",
                expected_view=expected_view,
            )
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return _failure(
                "VIEW_EVIDENCE_UNAVAILABLE",
                "Capture-view evidence confidence must be between zero and one.",
                expected_view=expected_view,
            )
        if label != expected_view:
            return _failure(
                "VIEW_MISMATCH",
                "Capture-view evidence label does not match the required image slot.",
                expected_view=expected_view,
                evidence_label=label,
            )

        probabilities = evidence.get("probabilities")
        if probabilities is not None:
            probability_error = _validate_probabilities(expected_view, probabilities)
            if probability_error is not None:
                return probability_error

        if confidence < MIN_VIEW_CONFIDENCE:
            return _failure(
                "VIEW_EVIDENCE_UNCERTAIN",
                "Capture-view evidence is below the required confidence threshold.",
                expected_view=expected_view,
                confidence=confidence,
                minimum_confidence=MIN_VIEW_CONFIDENCE,
            )
        return {
            "status": "VALID",
            "confidence": confidence,
            "error": None,
            "evidence_source": "declared_capture_evidence",
            "label": label,
        }


def _validate_probabilities(expected_view: str, probabilities: Any) -> dict[str, Any] | None:
    if not isinstance(probabilities, Mapping):
        return _failure(
            "VIEW_EVIDENCE_UNAVAILABLE",
            "Capture-view probabilities must be an object when supplied.",
            expected_view=expected_view,
        )
    values = {view: probabilities.get(view) for view in REQUIRED_VIEWS}
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values.values()):
        return _failure(
            "VIEW_EVIDENCE_UNAVAILABLE",
            "Capture-view probabilities must contain numeric top, medial, and lateral values.",
            expected_view=expected_view,
        )
    try:
        numeric = {view: float(value) for view, value in values.items()}
    except OverflowError:
        return _failure(
            "VIEW_EVIDENCE_UNAVAILABLE",
            "Capture-view probabilities must be finite.",
            expected_view=expected_view,
        )
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in numeric.values()):
        return _failure(
            "VIEW_EVIDENCE_UNAVAILABLE",
            "Capture-view probabilities must be between zero and one.",
            expected_view=expected_view,
        )
    highest_view = max(numeric, key=numeric.get)
    ordered = sorted(numeric.values(), reverse=True)
    if highest_view != expected_view or ordered[0] - ordered[1] < 0.15:
        return _failure(
            "VIEW_EVIDENCE_UNCERTAIN",
            "Capture-view probabilities are ambiguous or favor a different view.",
            expected_view=expected_view,
            probabilities=numeric,
        )
    return None


def _failure(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {
        "status": "INVALID",
        "confidence": 0.0,
        "error": error(code, message, **details),
        "evidence_source": "declared_capture_evidence",
        "label": None,
    }
