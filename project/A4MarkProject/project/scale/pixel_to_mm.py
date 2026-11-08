"""Recover an auditable pixel-to-millimetre scale from a rectified A4 plane.

The dimensions used here are the dimensions of the *persisted* rectified
image.  Pixel coordinates run from zero, so an image with ``width`` pixels
contains ``width - 1`` pixel intervals across the known 210 mm A4 width (and
similarly ``height - 1`` intervals across 297 mm).
"""

from __future__ import annotations

import json
import itertools
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import cv2
import numpy as np


A4_SIZE_MM = (210.0, 297.0)
MAX_ALLOWED_ANISOTROPY = 0.01
SCALE_SCHEMA_VERSION = "a4-scale-1"
DETECTION_SCHEMA_VERSION = "a4-detection-1"


def recover_scale(
    rectified_size_wh: tuple[int, int],
    detection: dict,
    max_anisotropy: float = 0.01,
) -> dict[str, Any]:
    """Recover millimetres per rectified pixel from a successful A4 detection.

    ``detection`` is intentionally consumed as a result object rather than as
    corners or a manually supplied scale.  A failed detection is returned as a
    scale failure with its original error and complete result retained under
    ``detection``.  The scalar ``pixel_to_mm`` is emitted only when the two
    independently recovered axis scales agree within ``max_anisotropy``.
    """

    safe_detection = _json_safe(detection)
    result = _base_result(rectified_size_wh, safe_detection, max_anisotropy)

    if not _valid_anisotropy_limit(max_anisotropy):
        result["error"] = _make_error(
            "INVALID_CONFIG",
            "max_anisotropy must be finite, non-negative, and no greater than the required 0.01 ceiling.",
            maximum_allowed_anisotropy=MAX_ALLOWED_ANISOTROPY,
        )
        return result
    result["effective_max_anisotropy"] = float(max_anisotropy)

    size = _coerce_size(rectified_size_wh)
    if size is None:
        result["error"] = _make_error(
            "INVALID_RECTIFIED_SIZE",
            "rectified_size_wh must contain two positive integer pixel dimensions.",
        )
        return result
    result["rectified_size_wh"] = [size[0], size[1]]
    paper_orientation = "landscape" if size[0] > size[1] else "portrait"
    a4_size_mm = (297.0, 210.0) if paper_orientation == "landscape" else A4_SIZE_MM
    result["paper_orientation"] = paper_orientation
    result["a4_size_mm"] = [a4_size_mm[0], a4_size_mm[1]]

    if not isinstance(detection, dict):
        result["error"] = _make_error(
            "INVALID_DETECTION", "detection must be the detector result object."
        )
        return result

    detection_status = detection.get("status")
    result["detection_status"] = _json_safe(detection_status)
    result["detection_error"] = _json_safe(detection.get("error"))
    if detection_status != "SUCCESS":
        detector_error = detection.get("error")
        if isinstance(detector_error, dict) and detector_error.get("code"):
            # Preserve the detector's stable code/message exactly at the scale
            # boundary while retaining the complete detector report above.
            result["error"] = _json_safe(detector_error)
        else:
            result["error"] = _make_error(
                "INVALID_DETECTION",
                "detection must report SUCCESS with a structured error on failure.",
            )
        return result

    geometry_error = _validate_detector_geometry(detection)
    if geometry_error is not None:
        result["error"] = _make_error("INVALID_DETECTION", geometry_error)
        return result

    confidence = _finite_number(detection.get("confidence"))
    if confidence is None or not 0.0 <= confidence <= 1.0:
        result["error"] = _make_error(
            "INVALID_DETECTION", "successful detection confidence must be in [0, 1]."
        )
        return result

    corner_error = _optional_nonnegative_number(detection.get("corner_error_px"))
    if detection.get("corner_error_px") is not None and corner_error is None:
        result["error"] = _make_error(
            "INVALID_DETECTION", "corner_error_px must be finite and non-negative."
        )
        return result

    width_intervals = size[0] - 1
    height_intervals = size[1] - 1
    scale_x = a4_size_mm[0] / width_intervals
    scale_y = a4_size_mm[1] / height_intervals
    anisotropy = abs(scale_x - scale_y) / ((scale_x + scale_y) / 2.0)

    result.update(
        {
            "scale_x_mm_per_pixel": scale_x,
            "scale_y_mm_per_pixel": scale_y,
            "anisotropy": anisotropy,
            "source_corner_uncertainty_px": corner_error,
            "source_corner_uncertainty_available": corner_error is not None,
            "source_corner_uncertainty_reason": (
                None if corner_error is not None else "SOURCE_CORNER_UNCERTAINTY_UNAVAILABLE"
            ),
            "confidence": confidence,
        }
    )
    metric_registration_uncertainty = (
        _metric_registration_uncertainty_mm(detection["corners"], corner_error, a4_size_mm)
        if corner_error is not None
        else None
    )
    registration_available = metric_registration_uncertainty is not None
    if corner_error is None:
        registration_reason = "SOURCE_CORNER_UNCERTAINTY_UNAVAILABLE"
    elif not registration_available:
        registration_reason = "METRIC_HOMOGRAPHY_UNAVAILABLE"
    else:
        registration_reason = None
    result.update(
        {
            "metric_registration_uncertainty_mm": metric_registration_uncertainty,
            "metric_registration_uncertainty_available": registration_available,
            "metric_registration_uncertainty_reason": registration_reason,
            "scale_error_available": False,
        }
    )

    if anisotropy > result["effective_max_anisotropy"]:
        result["error"] = _make_error(
            "ANISOTROPIC_SCALE",
            "Rectified x/y scales disagree beyond the configured anisotropy tolerance.",
            anisotropy=anisotropy,
            max_anisotropy=result["effective_max_anisotropy"],
        )
        return result

    result["status"] = "SUCCESS"
    result["error"] = None
    result["pixel_to_mm"] = (scale_x + scale_y) / 2.0
    return result


def write_scale(
    rectified_size_wh: tuple[int, int],
    detection: dict,
    output_path: Path,
    max_anisotropy: float = 0.01,
) -> dict[str, Any]:
    """Recover and persist one scale result as strict, deterministic JSON."""

    result = recover_scale(rectified_size_wh, detection, max_anisotropy)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def write_pixel_to_mm(
    rectified_size_wh: tuple[int, int],
    detection: dict,
    output_path: Path,
    max_anisotropy: float = 0.01,
) -> dict[str, Any]:
    """Backward-friendly writer name for the ``pixel_to_mm`` artifact."""

    return write_scale(rectified_size_wh, detection, output_path, max_anisotropy)


def _base_result(
    rectified_size_wh: Any,
    detection: Any,
    requested_max_anisotropy: Any,
) -> dict[str, Any]:
    return {
        "schema_version": SCALE_SCHEMA_VERSION,
        "status": "FAILURE",
        "confidence": 0.0,
        "error": None,
        "a4_dimension_unit": "mm",
        "scale_unit": "mm_per_pixel",
        "a4_size_mm": [A4_SIZE_MM[0], A4_SIZE_MM[1]],
        "paper_orientation": None,
        "rectified_size_wh": _json_safe(rectified_size_wh),
        "detection_status": None,
        "detection_error": None,
        "detection": detection,
        "scale_x_mm_per_pixel": None,
        "scale_y_mm_per_pixel": None,
        "pixel_to_mm": None,
        "anisotropy": None,
        "requested_max_anisotropy": _json_safe(requested_max_anisotropy),
        "effective_max_anisotropy": MAX_ALLOWED_ANISOTROPY,
        "source_corner_uncertainty_px": None,
        "source_corner_uncertainty_unit": "pixel",
        "source_corner_uncertainty_available": False,
        "source_corner_uncertainty_reason": "SOURCE_DETECTION_NOT_VALIDATED",
        "metric_registration_uncertainty_mm": None,
        "metric_registration_uncertainty_unit": "mm",
        "metric_registration_uncertainty_method": "perturbed_source_corner_homographies",
        "metric_registration_source_frame": "source_image_pixels",
        "metric_registration_target_frame": "a4_metric_plane_mm",
        "metric_registration_uncertainty_available": False,
        "metric_registration_uncertainty_reason": "SOURCE_DETECTION_NOT_VALIDATED",
        "scale_x_error_mm_per_pixel": None,
        "scale_y_error_mm_per_pixel": None,
        "pixel_to_mm_error_mm_per_pixel": None,
        "pixel_to_mm_error_reason": "DEPRECATED_SOURCE_RECTIFIED_FRAME_MIXING",
        "scale_error_available": False,
        "scale_error_reason": "DEPRECATED_SOURCE_RECTIFIED_FRAME_MIXING",
    }


def _make_error(code: str, message: str, **details: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"code": code, "message": message}
    if details:
        result["details"] = _json_safe(details)
    return result


def _coerce_size(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    if any(isinstance(item, bool) or not isinstance(item, Integral) for item in value):
        return None
    dimensions = (int(value[0]), int(value[1]))
    if min(dimensions) < 2:
        return None
    return dimensions


def _validate_detector_geometry(detection: dict[str, Any]) -> str | None:
    """Require the finite geometry that Task 3 emits on accepted detections."""

    if detection.get("schema_version") != DETECTION_SCHEMA_VERSION:
        return f"successful detection must use schema_version={DETECTION_SCHEMA_VERSION!r}."
    if detection.get("error") is not None:
        return "successful detection must have error=null."

    corners = detection.get("corners")
    if not isinstance(corners, (list, tuple)) or len(corners) != 4:
        return "successful detection must contain four ordered corners."
    points: list[tuple[float, float]] = []
    for point in corners:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return "successful detection corners must be finite 2D points."
        x = _finite_number(point[0])
        y = _finite_number(point[1])
        if x is None or y is None:
            return "successful detection corners must be finite 2D points."
        points.append((x, y))

    # A single consistent turn direction proves that the four points are an
    # ordered, non-degenerate convex quadrilateral rather than four values
    # that merely happen to be present in the detector report.
    turns = []
    for index in range(4):
        ax, ay = points[index]
        bx, by = points[(index + 1) % 4]
        cx, cy = points[(index + 2) % 4]
        turns.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    if any(turn == 0.0 for turn in turns) or not (
        all(turn > 0.0 for turn in turns) or all(turn < 0.0 for turn in turns)
    ):
        return "successful detection corners must be ordered and non-degenerate."

    area = _finite_number(detection.get("polygon_area_px2"))
    if area is None or area <= 0.0:
        return "successful detection must contain a positive polygon_area_px2."

    side_lengths = detection.get("side_lengths_px")
    if not isinstance(side_lengths, dict):
        return "successful detection must contain side_lengths_px geometry."
    required_sides = ("top", "right", "bottom", "left")
    if any(_finite_number(side_lengths.get(name)) is None or _finite_number(side_lengths.get(name)) <= 0.0 for name in required_sides):
        return "successful detection side_lengths_px must contain four positive finite sides."

    candidates = detection.get("candidates")
    if not isinstance(candidates, list):
        return "successful detection must contain candidate diagnostics."
    accepted_candidates = [candidate for candidate in candidates if isinstance(candidate, dict) and candidate.get("accepted") is True]
    if not accepted_candidates:
        return "successful detection must contain an accepted candidate diagnostic."
    if not any(_candidate_matches_detection(candidate, detection) for candidate in accepted_candidates):
        return "an accepted candidate must match the selected top-level detection geometry."
    return None


def _candidate_matches_detection(candidate: dict[str, Any], detection: dict[str, Any]) -> bool:
    candidate_corners = candidate.get("corners")
    selected_corners = detection.get("corners")
    if not isinstance(candidate_corners, (list, tuple)) or not isinstance(selected_corners, (list, tuple)):
        return False
    if len(candidate_corners) != 4 or len(selected_corners) != 4:
        return False
    for candidate_point, selected_point in zip(candidate_corners, selected_corners):
        if not isinstance(candidate_point, (list, tuple)) or not isinstance(selected_point, (list, tuple)):
            return False
        if len(candidate_point) != 2 or len(selected_point) != 2:
            return False
        for candidate_value, selected_value in zip(candidate_point, selected_point):
            candidate_number = _finite_number(candidate_value)
            selected_number = _finite_number(selected_value)
            if candidate_number is None or selected_number is None or not math.isclose(
                candidate_number, selected_number, rel_tol=1e-6, abs_tol=1e-6
            ):
                return False

    candidate_area = _finite_number(candidate.get("polygon_area_px2"))
    selected_area = _finite_number(detection.get("polygon_area_px2"))
    if candidate_area is None or selected_area is None or not math.isclose(
        candidate_area, selected_area, rel_tol=1e-6, abs_tol=1e-6
    ):
        return False

    candidate_sides = candidate.get("side_lengths_px")
    selected_sides = detection.get("side_lengths_px")
    if not isinstance(candidate_sides, dict) or not isinstance(selected_sides, dict):
        return False
    for name in ("top", "right", "bottom", "left"):
        candidate_number = _finite_number(candidate_sides.get(name))
        selected_number = _finite_number(selected_sides.get(name))
        if candidate_number is None or selected_number is None or not math.isclose(
            candidate_number, selected_number, rel_tol=1e-6, abs_tol=1e-6
        ):
            return False
    return True


def _valid_anisotropy_limit(value: Any) -> bool:
    number = _finite_number(value)
    return number is not None and 0.0 <= number <= MAX_ALLOWED_ANISOTROPY


def _metric_registration_uncertainty_mm(
    source_corners: Any,
    source_corner_uncertainty_px: float,
    a4_size_mm: tuple[float, float],
) -> float | None:
    """Bound metric registration error without entering rectified pixels.

    Each source-corner coordinate is perturbed over the vertices of its
    reported pixel-error box. For each re-solved source-to-metric homography,
    a fixed grid of physical A4 sample points is projected back to the source
    and remapped to millimetres. The maximum displacement is independent of
    the later rectification sampling density.
    """

    source = np.asarray(source_corners, dtype=np.float64).reshape(4, 2)
    if source_corner_uncertainty_px == 0.0:
        return 0.0
    metric = np.asarray(
        [
            [0.0, 0.0],
            [a4_size_mm[0], 0.0],
            [a4_size_mm[0], a4_size_mm[1]],
            [0.0, a4_size_mm[1]],
        ],
        dtype=np.float64,
    )
    nominal = cv2.getPerspectiveTransform(source.astype(np.float32), metric.astype(np.float32))
    try:
        inverse = np.linalg.inv(nominal)
    except np.linalg.LinAlgError:
        return None
    coordinates = np.linspace(0.0, 1.0, 5)
    metric_samples = np.asarray(
        [[a4_size_mm[0] * x, a4_size_mm[1] * y] for y in coordinates for x in coordinates],
        dtype=np.float64,
    )
    source_samples = cv2.perspectiveTransform(
        metric_samples.reshape(-1, 1, 2),
        inverse,
    )
    maximum = 0.0
    solved = 0
    delta = float(source_corner_uncertainty_px)
    for signs in itertools.product((-1.0, 1.0), repeat=8):
        perturbed = source + delta * np.asarray(signs, dtype=np.float64).reshape(4, 2)
        homography = cv2.getPerspectiveTransform(
            perturbed.astype(np.float32),
            metric.astype(np.float32),
        )
        if not np.isfinite(homography).all() or abs(float(np.linalg.det(homography))) < 1e-12:
            continue
        remapped = cv2.perspectiveTransform(source_samples, homography).reshape(-1, 2)
        if not np.isfinite(remapped).all():
            continue
        maximum = max(maximum, float(np.max(np.linalg.norm(remapped - metric_samples, axis=1))))
        solved += 1
    return maximum if solved else None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_nonnegative_number(value: Any) -> float | None:
    if value is None:
        return None
    number = _finite_number(value)
    return number if number is not None and number >= 0.0 else None


def _json_safe(value: Any) -> Any:
    """Convert scalar/container values to the strict JSON value domain."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return None
