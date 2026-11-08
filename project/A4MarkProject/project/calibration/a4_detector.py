"""Detect, diagnose, and rectify an A4 sheet without inventing scale.

The raw quadrilateral aspect ratio used here is deliberately only a broad
perspective-plausibility signal.  Metric scale is not emitted by detection;
it is derived later from the known 210 x 297 mm plane after rectification.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .contracts import error


A4_SIZE_MM = (210.0, 297.0)
A4_ASPECT = A4_SIZE_MM[1] / A4_SIZE_MM[0]
A4_DETECTION_SCHEMA_VERSION = "a4-detection-1"
MAX_RECTIFICATION_CONDITION = 50.0
_A4_ORIENTATIONS = {
    "portrait": (210.0, 297.0),
    "landscape": (297.0, 210.0),
}


@dataclass(frozen=True)
class A4DetectorConfig:
    """Auditable Phase 2 detector thresholds.

    ``max_aspect_log_error`` admits a wide apparent long/short range of about
    1.05--1.91, but is applied only while opposite sides indicate low
    perspective. ``max_opposite_side_ratio`` selects that mode; it is not a
    rejection ceiling. Strong perspective is instead checked by corner angles
    and a homography in normalized coordinates. None of these image-space
    diagnostics may be interpreted as a source-image millimetre scale.
    """

    canny_low: int = 50
    canny_high: int = 150
    blur_kernel: int = 5
    contour_epsilon_fraction: float = 0.02
    min_area_fraction: float = 0.02
    max_area_fraction: float = 0.95
    min_side_px: float = 40.0
    max_aspect_log_error: float = 0.30
    max_opposite_side_ratio: float = 1.20
    min_corner_angle_degrees: float = 15.0
    max_corner_angle_degrees: float = 165.0
    max_normalized_homography_condition: float = 50.0
    min_edge_support: float = 0.45
    min_paper_lightness: float = 0.45
    ambiguity_margin: float = 0.05
    ambiguity_max_iou: float = 0.20
    duplicate_iou: float = 0.80
    corner_refine_window: int = 5
    candidate_limit: int = 30


def detect_a4(image: np.ndarray | Path, config: A4DetectorConfig | None = None) -> dict[str, Any]:
    """Return an auditable A4 detection or an explicit failure report."""
    active = config if config is not None else A4DetectorConfig()
    config_violations = _validate_config(active)
    if config_violations:
        report = _base_report(None, active, None)
        report["error"] = error(
            "INVALID_CONFIG",
            "A4 detector configuration is invalid.",
            violations=config_violations,
        )
        return report
    active = _coerce_config(active)
    rgb, source_path, load_error = _load_rgb(image)
    if load_error is not None:
        report = _base_report(None, active, source_path)
        report["error"] = error("A4_NOT_FOUND", "The input image could not be inspected for an A4 sheet.", reason=load_error)
        return report

    height, width = rgb.shape[:2]
    report = _base_report([int(width), int(height)], active, source_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lab_lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    blurred = cv2.GaussianBlur(gray, (active.blur_kernel, active.blur_kernel), 0)
    edges = cv2.Canny(blurred, active.canny_low, active.canny_high)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    _, light_mask = cv2.threshold(lab_lightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contour_sets = (
        cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0],
        cv2.findContours(light_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0],
    )
    image_area = float(width * height)
    candidates: list[dict[str, Any]] = []
    for contours in contour_sets:
        for contour in contours:
            candidate = _build_candidate(contour, gray, lab_lightness, edges, image_area, active)
            if candidate is not None:
                candidates.append(candidate)

    candidates.sort(key=lambda item: (item["score"], item["polygon_area_px2"]), reverse=True)
    unique_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if any(_polygon_iou(candidate["corners"], kept["corners"]) >= active.duplicate_iou for kept in unique_candidates):
            continue
        unique_candidates.append(candidate)
        if len(unique_candidates) >= active.candidate_limit:
            break
    unique_candidates.sort(key=lambda item: (item["accepted"], item["score"]), reverse=True)
    report["candidates"] = unique_candidates

    accepted = [candidate for candidate in unique_candidates if candidate["accepted"]]
    if not accepted:
        if unique_candidates and any(candidate["rejection_code"] == "INVALID_RATIO" for candidate in unique_candidates):
            report["error"] = error(
                "INVALID_RATIO",
                "Quadrilateral candidates were found, but their apparent proportions are not plausible for A4.",
                note="Raw quadrilateral aspect is only a perspective plausibility signal.",
            )
        else:
            report["error"] = error("A4_NOT_FOUND", "No supported convex A4 quadrilateral was found.")
        return report

    best = accepted[0]
    if len(accepted) > 1:
        runner_up = accepted[1]
        confidence_gap = float(best["confidence"] - runner_up["confidence"])
        overlap = _polygon_iou(best["corners"], runner_up["corners"])
        if confidence_gap <= active.ambiguity_margin and overlap <= active.ambiguity_max_iou:
            report["error"] = error(
                "AMBIGUOUS_A4",
                "Multiple spatially distinct A4 candidates have similar confidence.",
                confidence_gap=round(confidence_gap, 6),
                polygon_iou=round(overlap, 6),
            )
            return report

    report.update(
        {
            "status": "SUCCESS",
            "confidence": best["confidence"],
            "error": None,
            "corners": best["corners"],
            "polygon_area_px2": best["polygon_area_px2"],
            "side_lengths_px": best["side_lengths_px"],
            "observed_ratios": best["observed_ratios"],
            "corner_error_px": best["corner_error_px"],
            "pixel_error_px": best["corner_error_px"],
        }
    )
    return report


def rectify_a4(
    image: np.ndarray | Path,
    corners: Any,
    pixels_per_mm: float | None = None,
    paper_orientation: str | None = None,
    max_normalized_homography_condition: float = MAX_RECTIFICATION_CONDITION,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Warp ordered A4 corners to an orientation-aware metric A4 plane.

    When ``pixels_per_mm`` is omitted, the output grid preserves the detected
    polygon area while normalizing the A4 aspect.  That choice controls only
    resampling density and is recorded as such; it is not a manual scale.
    """
    rgb, _, load_error = _load_rgb(image)
    if load_error is not None:
        return _empty_image(), _rectification_failure("INVALID_IMAGE", "The input image cannot be rectified.", reason=load_error)
    try:
        ordered = _order_corners(np.asarray(corners, dtype=np.float32).reshape(4, 2))
    except (TypeError, ValueError):
        return _empty_image(), _rectification_failure("INVALID_CORNERS", "Rectification requires four finite image corners.")
    if not np.isfinite(ordered).all() or abs(cv2.contourArea(ordered)) < 1.0:
        return _empty_image(), _rectification_failure("INVALID_CORNERS", "Rectification requires a finite, non-degenerate quadrilateral.")

    if (
        isinstance(max_normalized_homography_condition, bool)
        or not isinstance(max_normalized_homography_condition, (int, float, np.integer, np.floating))
        or not math.isfinite(float(max_normalized_homography_condition))
        or float(max_normalized_homography_condition) <= 1.0
    ):
        return _empty_image(), _rectification_failure(
            "INVALID_CONFIG",
            "max_normalized_homography_condition must be finite and greater than one.",
        )
    condition_limit = float(max_normalized_homography_condition)
    orientation, orientation_evidence, orientation_hypotheses = _resolve_rectification_orientation(
        ordered,
        paper_orientation,
    )
    if orientation is None:
        return _empty_image(), _rectification_failure(
            "INVALID_CONFIG",
            "paper_orientation must be portrait, landscape, or null for inference.",
        )
    a4_size_mm = _A4_ORIENTATIONS[orientation]

    sampling: str
    requested_density: float | None
    if pixels_per_mm is None:
        polygon_area = abs(float(cv2.contourArea(ordered)))
        density = math.sqrt(polygon_area / (a4_size_mm[0] * a4_size_mm[1]))
        sampling = "source_area_preserving"
        requested_density = None
    else:
        try:
            density = float(pixels_per_mm)
        except (TypeError, ValueError):
            return _empty_image(), _rectification_failure("INVALID_RECTIFICATION_SCALE", "pixels_per_mm must be finite and positive.")
        if not math.isfinite(density) or density <= 0.0:
            return _empty_image(), _rectification_failure("INVALID_RECTIFICATION_SCALE", "pixels_per_mm must be finite and positive.")
        sampling = "requested_pixels_per_mm"
        requested_density = density

    target_width = max(2, int(round(a4_size_mm[0] * density)))
    target_height = max(2, int(round(a4_size_mm[1] * density)))
    destination = np.asarray(
        [[0.0, 0.0], [target_width - 1.0, 0.0], [target_width - 1.0, target_height - 1.0], [0.0, target_height - 1.0]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(ordered.astype(np.float32), destination)
    if not np.isfinite(homography).all() or abs(float(np.linalg.det(homography))) < 1e-12:
        return _empty_image(), _rectification_failure("INVALID_PERSPECTIVE", "The A4 homography is singular or non-finite.")
    condition_number = float(np.linalg.cond(homography))
    normalized_condition = _normalized_rectification_condition(ordered, a4_size_mm)
    diagnostic_fields = {
        "a4_size_mm": [a4_size_mm[0], a4_size_mm[1]],
        "a4_dimension_unit": "mm",
        "paper_orientation": orientation,
        "orientation_evidence": orientation_evidence,
        "orientation_hypotheses": orientation_hypotheses,
        "homography_condition_number": round(condition_number, 6) if math.isfinite(condition_number) else None,
        "normalized_homography_condition_number": (
            round(normalized_condition, 6) if normalized_condition is not None else None
        ),
        "max_normalized_homography_condition": condition_limit,
    }
    if normalized_condition is None or normalized_condition > condition_limit:
        failure = _rectification_failure(
            "INVALID_PERSPECTIVE",
            "The coordinate-normalized A4 homography exceeds the configured conditioning limit.",
            normalized_homography_condition_number=normalized_condition,
            max_normalized_homography_condition=condition_limit,
        )
        failure.update(diagnostic_fields)
        return _empty_image(), failure

    rectified = cv2.warpPerspective(rgb, homography, (target_width, target_height))
    metadata = {
        "schema_version": A4_DETECTION_SCHEMA_VERSION,
        "status": "SUCCESS",
        "confidence": 1.0,
        "error": None,
        "size_wh": [target_width, target_height],
        **diagnostic_fields,
        "sampling": sampling,
        "requested_pixels_per_mm": requested_density,
        "homography": _round_points(homography, digits=10),
    }
    return rectified, metadata


def write_a4_detection(
    image: np.ndarray | Path,
    output_path: Path,
    config: A4DetectorConfig | None = None,
) -> dict[str, Any]:
    """Detect and persist one strict-JSON A4 report."""
    report = detect_a4(image, config)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def _base_report(image_size_wh: list[int] | None, config: Any, source_path: str | None) -> dict[str, Any]:
    return {
        "schema_version": A4_DETECTION_SCHEMA_VERSION,
        "status": "FAILURE",
        "confidence": 0.0,
        "error": None,
        "source_path": source_path,
        "image_size_wh": image_size_wh,
        "corners": None,
        "polygon_area_px2": None,
        "side_lengths_px": None,
        "observed_ratios": None,
        "corner_error_px": None,
        "pixel_error_px": None,
        "candidates": [],
        "config": _serialize_config(config),
    }


def _validate_config(config: Any) -> list[str]:
    if not isinstance(config, A4DetectorConfig):
        return ["config must be an A4DetectorConfig instance"]

    values = asdict(config)
    violations: list[str] = []
    integer_fields = {"canny_low", "canny_high", "blur_kernel", "corner_refine_window", "candidate_limit"}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            violations.append(f"{name} must be numeric")
        elif isinstance(value, (float, np.floating)) and not bool(np.isfinite(value)):
            violations.append(f"{name} must be finite")
        elif name not in integer_fields and abs(value) > sys.float_info.max:
            violations.append(f"{name} exceeds the finite float range")
    if violations:
        return violations

    for name in integer_fields:
        if not isinstance(values[name], (int, np.integer)) or isinstance(values[name], bool):
            violations.append(f"{name} must be an integer")

    if not 0 <= config.canny_low < config.canny_high <= 255:
        violations.append("canny thresholds must satisfy 0 <= canny_low < canny_high <= 255")
    if not 3 <= config.blur_kernel <= 31 or config.blur_kernel % 2 != 1:
        violations.append("blur_kernel must be an odd integer from 3 through 31")
    if not 0.0 < config.contour_epsilon_fraction <= 0.10:
        violations.append("contour_epsilon_fraction must be in (0, 0.10]")
    if not 0.0 < config.min_area_fraction < config.max_area_fraction <= 1.0:
        violations.append("area fractions must satisfy 0 < min_area_fraction < max_area_fraction <= 1")
    if config.min_side_px <= 0.0:
        violations.append("min_side_px must be positive")
    if config.max_aspect_log_error <= 0.0:
        violations.append("max_aspect_log_error must be positive")
    if not 1.0 < config.max_opposite_side_ratio <= 2.0:
        violations.append("max_opposite_side_ratio must be in (1, 2]")
    if not 0.0 < config.min_corner_angle_degrees < 90.0 < config.max_corner_angle_degrees < 180.0:
        violations.append("corner angles must satisfy 0 < minimum < 90 < maximum < 180 degrees")
    if not 1.0 < config.max_normalized_homography_condition <= 1_000_000.0:
        violations.append("max_normalized_homography_condition must be in (1, 1000000]")
    if not 0.0 <= config.min_edge_support <= 1.0:
        violations.append("min_edge_support must be in [0, 1]")
    if not 0.0 <= config.min_paper_lightness <= 1.0:
        violations.append("min_paper_lightness must be in [0, 1]")
    if not 0.0 <= config.ambiguity_margin <= 1.0:
        violations.append("ambiguity_margin must be in [0, 1]")
    if not 0.0 <= config.ambiguity_max_iou <= 1.0:
        violations.append("ambiguity_max_iou must be in [0, 1]")
    if not 0.0 < config.duplicate_iou <= 1.0:
        violations.append("duplicate_iou must be in (0, 1]")
    if config.ambiguity_max_iou >= config.duplicate_iou:
        violations.append("ambiguity_max_iou must be less than duplicate_iou")
    if not 1 <= config.corner_refine_window <= 50:
        violations.append("corner_refine_window must be an integer from 1 through 50")
    if not 1 <= config.candidate_limit <= 1000:
        violations.append("candidate_limit must be an integer from 1 through 1000")
    return violations


def _serialize_config(config: Any) -> dict[str, Any] | None:
    if not isinstance(config, A4DetectorConfig):
        return None
    return {name: _json_safe_config_scalar(value) for name, value in asdict(config).items()}


def _coerce_config(config: A4DetectorConfig) -> A4DetectorConfig:
    integer_fields = {"canny_low", "canny_high", "blur_kernel", "corner_refine_window", "candidate_limit"}
    normalized = {
        name: int(value) if name in integer_fields else float(value)
        for name, value in asdict(config).items()
    }
    return A4DetectorConfig(**normalized)


def _json_safe_config_scalar(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        normalized = int(value)
        return normalized if -(2**63) <= normalized <= (2**63 - 1) else None
    if isinstance(value, (float, np.floating)) and bool(np.isfinite(value)):
        normalized = float(value)
        return normalized if math.isfinite(normalized) else None
    return None


def _build_candidate(
    contour: np.ndarray,
    gray: np.ndarray,
    lightness: np.ndarray,
    edges: np.ndarray,
    image_area: float,
    config: A4DetectorConfig,
) -> dict[str, Any] | None:
    area = abs(float(cv2.contourArea(contour)))
    area_fraction = area / image_area
    if area_fraction < config.min_area_fraction or area_fraction > config.max_area_fraction:
        return None
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0.0:
        return None
    polygon = cv2.approxPolyDP(contour, config.contour_epsilon_fraction * perimeter, True)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        return None
    initial = _order_corners(polygon.reshape(4, 2).astype(np.float32))
    side_lengths = _side_lengths(initial)
    if min(side_lengths.values()) < config.min_side_px:
        return None

    refined = _refine_corners(gray, initial, config.corner_refine_window)
    if not cv2.isContourConvex(refined.reshape(-1, 1, 2).astype(np.float32)):
        refined = initial
    refined = _order_corners(refined)
    shifts = np.linalg.norm(refined - initial, axis=1)
    corner_error = max(0.5, float(np.sqrt(np.mean(shifts * shifts))))
    side_lengths = _side_lengths(refined)
    mean_horizontal = (side_lengths["top"] + side_lengths["bottom"]) / 2.0
    mean_vertical = (side_lengths["left"] + side_lengths["right"]) / 2.0
    long_to_short = max(mean_horizontal, mean_vertical) / min(mean_horizontal, mean_vertical)
    aspect_log_error = abs(math.log(long_to_short / A4_ASPECT))
    opposite_horizontal = max(side_lengths["top"], side_lengths["bottom"]) / min(side_lengths["top"], side_lengths["bottom"])
    opposite_vertical = max(side_lengths["left"], side_lengths["right"]) / min(side_lengths["left"], side_lengths["right"])
    max_opposite = max(opposite_horizontal, opposite_vertical)
    corner_angles = _corner_angles(refined)
    min_corner_angle = min(corner_angles)
    max_corner_angle = max(corner_angles)
    homography_condition = _normalized_rectification_condition(refined)
    geometry_valid = (
        config.min_corner_angle_degrees <= min_corner_angle
        and max_corner_angle <= config.max_corner_angle_degrees
        and homography_condition is not None
        and homography_condition <= config.max_normalized_homography_condition
    )
    strong_perspective = max_opposite > config.max_opposite_side_ratio
    if strong_perspective:
        plausibility_valid = geometry_valid
        condition_score = (
            max(0.0, 1.0 - math.log(homography_condition) / math.log(config.max_normalized_homography_condition))
            if homography_condition is not None
            else 0.0
        )
        angle_margin = min(
            min_corner_angle - config.min_corner_angle_degrees,
            config.max_corner_angle_degrees - max_corner_angle,
        )
        angle_score = float(np.clip(angle_margin / 30.0, 0.0, 1.0))
        perspective_score = (condition_score + angle_score) / 2.0
        perspective_mode = "strong"
    else:
        plausibility_valid = geometry_valid and aspect_log_error <= config.max_aspect_log_error
        perspective_score = max(0.0, 1.0 - aspect_log_error / config.max_aspect_log_error)
        perspective_mode = "low"

    polygon_mask = np.zeros_like(lightness, dtype=np.uint8)
    cv2.fillConvexPoly(polygon_mask, np.rint(refined).astype(np.int32), 255)
    paper_lightness = float(cv2.mean(lightness, mask=polygon_mask)[0] / 255.0)
    edge_support = _edge_support(refined, edges)
    hull_area = abs(float(cv2.contourArea(cv2.convexHull(contour))))
    convexity = min(1.0, area / hull_area) if hull_area > 0.0 else 0.0
    area_score = min(1.0, area_fraction / 0.35)
    score = (
        0.20 * area_score
        + 0.30 * edge_support
        + 0.20 * paper_lightness
        + 0.10 * convexity
        + 0.20 * perspective_score
    )
    appearance_valid = edge_support >= config.min_edge_support and paper_lightness >= config.min_paper_lightness
    accepted = bool(plausibility_valid and appearance_valid)
    rejection_code = None if accepted else ("INVALID_RATIO" if not plausibility_valid else "A4_NOT_FOUND")
    polygon_area = abs(float(cv2.contourArea(refined)))
    observed_ratios = {
        "long_to_short": round(long_to_short, 6),
        "target_long_to_short": round(A4_ASPECT, 6),
        "aspect_log_error": round(aspect_log_error, 6),
        "top_to_bottom": round(side_lengths["top"] / side_lengths["bottom"], 6),
        "left_to_right": round(side_lengths["left"] / side_lengths["right"], 6),
        "max_opposite_side_ratio": round(max_opposite, 6),
        "perspective_mode": perspective_mode,
        "corner_angles_degrees": [round(angle, 6) for angle in corner_angles],
        "min_corner_angle_degrees": round(min_corner_angle, 6),
        "max_corner_angle_degrees": round(max_corner_angle, 6),
        "normalized_homography_condition_number": (
            round(homography_condition, 6) if homography_condition is not None else None
        ),
    }
    return {
        "corners": _round_points(refined),
        "polygon_area_px2": round(polygon_area, 6),
        "area_fraction": round(polygon_area / image_area, 6),
        "side_lengths_px": {name: round(value, 6) for name, value in side_lengths.items()},
        "observed_ratios": observed_ratios,
        "edge_support": round(edge_support, 6),
        "paper_lightness": round(paper_lightness, 6),
        "convexity": round(convexity, 6),
        "perspective_score": round(perspective_score, 6),
        "corner_error_px": round(corner_error, 6),
        "score": round(float(np.clip(score, 0.0, 1.0)), 6),
        "confidence": round(float(np.clip(score, 0.0, 1.0)), 6),
        "accepted": accepted,
        "rejection_code": rejection_code,
    }


def _load_rgb(image: np.ndarray | Path) -> tuple[np.ndarray | None, str | None, str | None]:
    if isinstance(image, (str, Path)):
        path = Path(image)
        decoded = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if decoded is None:
            return None, str(path.resolve()), "Image path is missing or cannot be decoded."
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), str(path.resolve()), None
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None, None, "Input must be a non-empty NumPy image or filesystem path."
    if image.ndim == 2:
        rgb = cv2.cvtColor(_as_uint8(image), cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = _as_uint8(image)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(_as_uint8(image), cv2.COLOR_RGBA2RGB)
    else:
        return None, None, "Input array must have grayscale, RGB, or RGBA shape."
    return np.ascontiguousarray(rgb), None, None


def _as_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    finite = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(finite, 0, 255).astype(np.uint8)


def _order_corners(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(points).all():
        raise ValueError("Corners must be finite")
    centre = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(np.sum(ordered, axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    if ordered[1, 0] < ordered[-1, 0]:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)


def _refine_corners(gray: np.ndarray, corners: np.ndarray, window: int) -> np.ndarray:
    height, width = gray.shape[:2]
    margin = window + 1
    if any(x < margin or y < margin or x >= width - margin or y >= height - margin for x, y in corners):
        return corners.copy()
    refined = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, refined, (window, window), (-1, -1), criteria)
    return refined.reshape(4, 2)


def _side_lengths(corners: np.ndarray) -> dict[str, float]:
    return {
        "top": float(np.linalg.norm(corners[1] - corners[0])),
        "right": float(np.linalg.norm(corners[2] - corners[1])),
        "bottom": float(np.linalg.norm(corners[3] - corners[2])),
        "left": float(np.linalg.norm(corners[0] - corners[3])),
    }


def _corner_angles(corners: np.ndarray) -> list[float]:
    angles: list[float] = []
    for index in range(4):
        previous = corners[(index - 1) % 4] - corners[index]
        following = corners[(index + 1) % 4] - corners[index]
        denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
        if denominator <= 0.0:
            return [0.0, 0.0, 0.0, 0.0]
        cosine = float(np.clip(np.dot(previous, following) / denominator, -1.0, 1.0))
        angles.append(math.degrees(math.acos(cosine)))
    return angles


def _normalized_rectification_condition(
    corners: np.ndarray,
    a4_size_mm: tuple[float, float] = A4_SIZE_MM,
) -> float | None:
    normalized_source = _hartley_normalized_points(corners)
    destination = np.asarray(
        [[0.0, 0.0], [a4_size_mm[0], 0.0], [a4_size_mm[0], a4_size_mm[1]], [0.0, a4_size_mm[1]]],
        dtype=np.float64,
    )
    normalized_destination = _hartley_normalized_points(destination)
    if normalized_source is None or normalized_destination is None:
        return None
    homography = cv2.getPerspectiveTransform(
        normalized_source.astype(np.float32),
        normalized_destination.astype(np.float32),
    )
    if not np.isfinite(homography).all():
        return None
    try:
        condition = float(np.linalg.cond(homography))
    except np.linalg.LinAlgError:
        return None
    return condition if math.isfinite(condition) else None


def _hartley_normalized_points(points: np.ndarray) -> np.ndarray | None:
    points = np.asarray(points, dtype=np.float64).reshape(4, 2)
    centre = np.mean(points, axis=0)
    mean_distance = float(np.mean(np.linalg.norm(points - centre, axis=1)))
    if not math.isfinite(mean_distance) or mean_distance <= 0.0:
        return None
    return (points - centre) * (math.sqrt(2.0) / mean_distance)


def _resolve_rectification_orientation(
    corners: np.ndarray,
    requested: str | None,
) -> tuple[str | None, dict[str, Any] | None, list[dict[str, Any]]]:
    if requested is not None and requested not in _A4_ORIENTATIONS:
        return None, None, []
    sides = _side_lengths(corners)
    horizontal = (sides["top"] + sides["bottom"]) / 2.0
    vertical = (sides["left"] + sides["right"]) / 2.0
    if requested is None:
        selected = "landscape" if horizontal > vertical else "portrait"
        method = "ordered_corner_edge_lengths"
        assumption = (
            "The longer mean ordered image edge is assumed to be the physical 297 mm edge; "
            "a single projective plane without camera intrinsics cannot prove paper orientation."
        )
    else:
        selected = requested
        method = "explicit_argument"
        assumption = None
    evidence = {
        "method": method,
        "source_frame": "source_image_pixels",
        "mean_horizontal_edge_px": round(horizontal, 6),
        "mean_vertical_edge_px": round(vertical, 6),
        "assumption": assumption,
    }
    hypotheses = [
        {
            "paper_orientation": name,
            "a4_size_mm": [size[0], size[1]],
            "a4_dimension_unit": "mm",
            "selected": name == selected,
        }
        for name, size in _A4_ORIENTATIONS.items()
    ]
    return selected, evidence, hypotheses


def _edge_support(corners: np.ndarray, edges: np.ndarray) -> float:
    dilated = cv2.dilate(edges, np.ones((5, 5), dtype=np.uint8))
    supported = 0
    samples = 0
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        length = max(2, int(round(float(np.linalg.norm(end - start)))))
        line = np.linspace(start, end, length)
        xs = np.clip(np.rint(line[:, 0]).astype(int), 0, edges.shape[1] - 1)
        ys = np.clip(np.rint(line[:, 1]).astype(int), 0, edges.shape[0] - 1)
        supported += int(np.count_nonzero(dilated[ys, xs]))
        samples += length
    return supported / samples if samples else 0.0


def _polygon_iou(first: Any, second: Any) -> float:
    first_polygon = np.asarray(first, dtype=np.float32).reshape(4, 2)
    second_polygon = np.asarray(second, dtype=np.float32).reshape(4, 2)
    first_area = abs(float(cv2.contourArea(first_polygon)))
    second_area = abs(float(cv2.contourArea(second_polygon)))
    intersection, _ = cv2.intersectConvexConvex(first_polygon, second_polygon)
    union = first_area + second_area - float(intersection)
    return float(intersection) / union if union > 0.0 else 0.0


def _round_points(points: np.ndarray, digits: int = 6) -> list[list[float]]:
    return [[round(float(value), digits) for value in row] for row in np.asarray(points)]


def _rectification_failure(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {
        "schema_version": A4_DETECTION_SCHEMA_VERSION,
        "status": "FAILURE",
        "confidence": 0.0,
        "error": error(code, message, **details),
        "size_wh": None,
        "a4_size_mm": [A4_SIZE_MM[0], A4_SIZE_MM[1]],
        "a4_dimension_unit": "mm",
        "paper_orientation": None,
        "orientation_evidence": None,
        "orientation_hypotheses": [],
        "sampling": None,
        "requested_pixels_per_mm": None,
        "homography": None,
        "homography_condition_number": None,
        "normalized_homography_condition_number": None,
        "max_normalized_homography_condition": MAX_RECTIFICATION_CONDITION,
    }


def _empty_image() -> np.ndarray:
    return np.empty((0, 0, 3), dtype=np.uint8)
