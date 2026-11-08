"""Validate the auditable Phase 1 A4Foot collection boundary."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, UnidentifiedImageError

from .contracts import (
    MAX_CLIPPED_FRACTION,
    MIN_LUMINANCE_STDDEV,
    MIN_MEGAPIXELS,
    MIN_SHORT_SIDE_PX,
    REQUIRED_VIEWS,
    SCHEMA_VERSION,
    base_report,
    error,
)
from .view_classifier import DeclaredCaptureEvidenceClassifier, ViewClassifier


def validate_subject(subject_dir: Path, classifier: ViewClassifier | None = None) -> dict[str, Any]:
    """Validate one subject directory without inventing collection evidence.

    A collected subject must provide the three fixed image names, conforming
    metadata, and a parseable scale contract.  The empty tracked template is a
    first-class ``NOT_COLLECTED`` result, never an invalid synthetic subject.
    """
    subject_dir = Path(subject_dir)
    metadata, metadata_error = _read_json(subject_dir / "metadata.json", "METADATA")
    subject_id = metadata.get("subject_id") if isinstance(metadata, Mapping) else None
    report = base_report(str(subject_dir.resolve()), subject_id if isinstance(subject_id, str) else None)

    if isinstance(metadata, Mapping) and metadata.get("collection_status") == "NOT_COLLECTED":
        return _not_collected_report(report)

    if metadata_error is not None:
        report["errors"].append(metadata_error)
        return _finish(report)
    assert isinstance(metadata, Mapping)
    if metadata.get("schema_version") != SCHEMA_VERSION:
        report["errors"].append(
            error(
                "INVALID_METADATA_SCHEMA",
                "metadata.json must declare the supported A4Foot schema version.",
                expected=SCHEMA_VERSION,
                actual=metadata.get("schema_version"),
            )
        )
    if not isinstance(metadata.get("subject_id"), str) or not metadata["subject_id"].strip():
        report["errors"].append(error("INVALID_METADATA", "metadata.json must contain a non-empty subject_id."))
    image_metadata = metadata.get("images")
    if not isinstance(image_metadata, Mapping):
        report["errors"].append(error("INVALID_METADATA", "metadata.json must contain an images object."))
        image_metadata = {}

    _, scale_error = _read_json(subject_dir / "scale.json", "SCALE")
    if scale_error is not None:
        report["errors"].append(scale_error)

    active_classifier = classifier or DeclaredCaptureEvidenceClassifier()
    confidences: list[float] = []
    for view in REQUIRED_VIEWS:
        entry = image_metadata.get(view)
        if not isinstance(entry, Mapping):
            image_report = _invalid_image(view, f"{view}.jpg", "MISSING_METADATA_ENTRY", "Missing metadata for required image view.")
            report["images"][view] = image_report
            report["errors"].append(image_report["error"])
            confidences.append(0.0)
            continue
        filename = entry.get("filename")
        if filename != f"{view}.jpg":
            image_report = _invalid_image(
                view,
                str(filename) if filename is not None else f"{view}.jpg",
                "INVALID_IMAGE_NAME",
                "Each required view must use its fixed A4Foot filename.",
            )
            report["images"][view] = image_report
            report["errors"].append(image_report["error"])
            confidences.append(0.0)
            continue
        image_path = subject_dir / "images" / filename
        image_report = _inspect_image(view, filename, image_path)
        view_result = _classify_view(active_classifier, view, entry)
        image_report["view"] = view_result
        if view_result.get("status") != "VALID":
            image_report["errors"].append(view_result["error"])
        if image_report["errors"]:
            image_report["status"] = "INVALID"
            image_report["error"] = image_report["errors"][0]
            report["errors"].extend(image_report["errors"])
        else:
            image_report["status"] = "VALID"
            image_report["error"] = None
        quality_confidence = image_report.get("quality_confidence", 0.0)
        view_confidence = float(view_result.get("confidence", 0.0))
        confidences.append(round(quality_confidence * view_confidence, 6))
        report["images"][view] = image_report

    report["confidence"] = round(sum(confidences) / len(REQUIRED_VIEWS), 6)
    return _finish(report)


def write_dataset_validation(subject_dir: Path, output_path: Path | None = None) -> dict[str, Any]:
    """Validate and persist the JSON report beside a subject by default."""
    subject_dir = Path(subject_dir)
    report = validate_subject(subject_dir)
    destination = Path(output_path) if output_path is not None else subject_dir / "dataset_validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _classify_view(
    classifier: ViewClassifier,
    expected_view: str,
    entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce the replaceable classifier contract at the validator boundary."""

    try:
        raw_result = classifier.classify(expected_view, entry, entry)
    except Exception as exc:
        return _classifier_boundary_failure(
            "VIEW_CLASSIFIER_EXCEPTION",
            "The injected view classifier raised an exception.",
            exception_type=type(exc).__name__,
            reason=str(exc),
        )

    malformed_reason = _classifier_result_violation(raw_result, expected_view)
    if malformed_reason is not None:
        return _classifier_boundary_failure(
            "INVALID_VIEW_CLASSIFIER_RESULT",
            "The injected view classifier returned an invalid result.",
            reason=malformed_reason,
        )

    # The round trip freezes the result to the exact strict-JSON value domain
    # before the untrusted mapping becomes part of a persisted report.
    return json.loads(json.dumps(dict(raw_result), allow_nan=False))


def _classifier_result_violation(result: Any, expected_view: str) -> str | None:
    if not isinstance(result, Mapping):
        return "result must be a mapping"
    required_fields = {"status", "confidence", "error", "evidence_source", "label"}
    missing = sorted(required_fields.difference(result))
    if missing:
        return f"result is missing required fields: {', '.join(missing)}"
    try:
        json.dumps(dict(result), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        return f"result is not strict-JSON-safe: {exc}"

    status = result.get("status")
    if status not in {"VALID", "INVALID"}:
        return "status must be VALID or INVALID"
    confidence = result.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, Real)
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
    ):
        return "confidence must be a finite number in [0, 1]"
    if not isinstance(result.get("evidence_source"), str) or not result["evidence_source"].strip():
        return "evidence_source must be a non-empty string"

    classifier_error = result.get("error")
    if status == "VALID":
        if classifier_error is not None:
            return "VALID results must have error=null"
        if result.get("label") != expected_view:
            return "VALID result label must match the expected view"
    else:
        if not isinstance(classifier_error, Mapping):
            return "INVALID results must contain a structured error"
        if (
            not isinstance(classifier_error.get("code"), str)
            or not classifier_error["code"].strip()
            or not isinstance(classifier_error.get("message"), str)
            or not classifier_error["message"].strip()
        ):
            return "INVALID result error must contain non-empty code and message strings"
    return None


def _classifier_boundary_failure(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {
        "status": "INVALID",
        "confidence": 0.0,
        "error": error(code, message, **details),
        "evidence_source": "validator_classifier_boundary",
        "label": None,
    }


def _read_json(path: Path, prefix: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not path.is_file():
        return None, error(f"MISSING_{prefix}_FILE", f"Required {path.name} is missing.", path=str(path))
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, error(f"INVALID_{prefix}_JSON", f"Required {path.name} is not valid JSON.", reason=str(exc))
    if not isinstance(data, dict):
        return None, error(f"INVALID_{prefix}_JSON", f"Required {path.name} must contain a JSON object.")
    return data, None


def _reject_non_finite_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}")


def _parse_finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite JSON number is not allowed: {value}")
    return parsed


def _inspect_image(view: str, filename: str, image_path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "filename": filename,
        "path": str(image_path.resolve()),
        "status": "INVALID",
        "error": None,
        "errors": [],
        "metrics": None,
        "quality_thresholds": _quality_thresholds(),
        "view": None,
        "quality_confidence": 0.0,
    }
    if not image_path.is_file():
        report["errors"].append(error("MISSING_IMAGE", "Required capture image is missing.", view=view, path=str(image_path)))
        return report
    try:
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        report["errors"].append(error("INVALID_IMAGE", "Capture image cannot be decoded as RGB.", view=view, reason=str(exc)))
        return report
    height, width = rgb.shape[:2]
    luminance = (0.2126 * rgb[..., 0]) + (0.7152 * rgb[..., 1]) + (0.0722 * rgb[..., 2])
    underexposed = float(np.mean(luminance <= 5.0))
    overexposed = float(np.mean(luminance >= 250.0))
    clipped = underexposed + overexposed
    megapixels = (width * height) / 1_000_000
    luminance_stddev = float(np.std(luminance))
    report["metrics"] = {
        "size_wh": [int(width), int(height)],
        "short_side_px": int(min(width, height)),
        "megapixels": round(megapixels, 6),
        "luminance_mean": round(float(np.mean(luminance)), 6),
        "luminance_stddev": round(luminance_stddev, 6),
        "underexposed_fraction": round(underexposed, 6),
        "overexposed_fraction": round(overexposed, 6),
        "clipped_fraction": round(clipped, 6),
    }
    resolution_confidence = min(1.0, min(width, height) / MIN_SHORT_SIDE_PX, megapixels / MIN_MEGAPIXELS)
    clipping_confidence = max(0.0, 1.0 - clipped / MAX_CLIPPED_FRACTION)
    contrast_confidence = min(1.0, luminance_stddev / MIN_LUMINANCE_STDDEV)
    exposure_confidence = min(clipping_confidence, contrast_confidence)
    report["quality_confidence"] = round(min(resolution_confidence, exposure_confidence), 6)
    if min(width, height) < MIN_SHORT_SIDE_PX or megapixels < MIN_MEGAPIXELS:
        report["errors"].append(
            error(
                "LOW_RESOLUTION",
                "Capture image does not meet the minimum A4Foot resolution.",
                minimum_short_side_px=MIN_SHORT_SIDE_PX,
                minimum_megapixels=MIN_MEGAPIXELS,
            )
        )
    if clipped > MAX_CLIPPED_FRACTION or luminance_stddev < MIN_LUMINANCE_STDDEV:
        report["errors"].append(
            error(
                "INVALID_EXPOSURE",
                "Capture image is clipped or lacks the luminance contrast required for reliable A4 evidence.",
                clipped_fraction=round(clipped, 6),
                maximum_clipped_fraction=MAX_CLIPPED_FRACTION,
                luminance_stddev=round(luminance_stddev, 6),
                minimum_luminance_stddev=MIN_LUMINANCE_STDDEV,
            )
        )
    return report


def _invalid_image(view: str, filename: str, code: str, message: str) -> dict[str, Any]:
    failure = error(code, message, view=view)
    return {
        "filename": filename,
        "path": None,
        "status": "INVALID",
        "error": failure,
        "errors": [failure],
        "metrics": None,
        "quality_thresholds": _quality_thresholds(),
        "view": None,
        "quality_confidence": 0.0,
    }


def _not_collected_report(report: dict[str, Any]) -> dict[str, Any]:
    template_error = error("NOT_COLLECTED", "This tracked subject is an empty collection template.")
    report.update({"status": "NOT_COLLECTED", "confidence": 0.0, "error": template_error, "errors": [template_error]})
    for view in REQUIRED_VIEWS:
        report["images"][view] = {
            "filename": f"{view}.jpg",
            "path": None,
            "status": "NOT_COLLECTED",
            "error": template_error,
            "errors": [template_error],
            "metrics": None,
            "quality_thresholds": _quality_thresholds(),
            "view": None,
            "quality_confidence": 0.0,
        }
    return report


def _quality_thresholds() -> dict[str, float | int]:
    return {
        "minimum_short_side_px": MIN_SHORT_SIDE_PX,
        "minimum_megapixels": MIN_MEGAPIXELS,
        "maximum_clipped_fraction": MAX_CLIPPED_FRACTION,
        "minimum_luminance_stddev": MIN_LUMINANCE_STDDEV,
    }


def _finish(report: dict[str, Any]) -> dict[str, Any]:
    if report["status"] == "NOT_COLLECTED":
        return report
    if report["errors"]:
        report["status"] = "INVALID"
        report["error"] = report["errors"][0]
    else:
        report["status"] = "VALID"
        report["error"] = None
    return report
