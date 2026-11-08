"""Occlusion-aware blank-A4 geometry in untouched RGB pixel coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.optimize import minimize_scalar


PAPER_WIDTH_MM = 210.0
PAPER_HEIGHT_MM = 297.0
DETECTION_LONG_SIDE = 1400


class A4GeometryError(ValueError):
    """A fail-closed A4 geometry error with a stable public code."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass
class _LineCluster:
    segments: list[np.ndarray]
    contrasts: list[float]
    lengths: list[float]
    line: np.ndarray
    angle_deg: float
    support_px: float = 0.0
    mean_contrast: float = 0.0
    rank: float = 0.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a finite 3x3 projective pixel transform."""

    source = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 2 or matrix.shape != (3, 3):
        raise ValueError("Pixel transform requires [N,2] points and a 3x3 matrix")
    homogeneous = np.column_stack((source, np.ones(len(source)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-12):
        raise ValueError("Pixel transform maps a point to infinity")
    result = homogeneous[:, :2] / homogeneous[:, 2:]
    if not np.isfinite(result).all():
        raise ValueError("Pixel transform produced non-finite coordinates")
    return result


def focus_resize_pad_transform(
    source_size_wh: tuple[int, int], target_size_wh: tuple[int, int] = (480, 640)
) -> tuple[np.ndarray, dict[str, object]]:
    """Reproduce FOCUS resize_preserve_aspect and expose its pixel transform."""

    width, height = map(int, source_size_wh)
    target_width, target_height = map(int, target_size_wh)
    if min(width, height, target_width, target_height) <= 0:
        raise ValueError("Image sizes must be positive")
    if height > width:
        resized_height = target_height
        resized_width = int(width * target_height / height)
    else:
        resized_width = target_width
        resized_height = int(height * target_width / width)
    pad_x = (target_width - resized_width) // 2
    pad_y = (target_height - resized_height) // 2
    scale_x = resized_width / width
    scale_y = resized_height / height
    # cv2.resize treats integer coordinates as pixel centres.  Forward-mapping
    # a source feature therefore requires x' = s * (x + 0.5) - 0.5 before the
    # integer padding offset is applied.
    translate_x = float(pad_x) + (scale_x - 1.0) * 0.5
    translate_y = float(pad_y) + (scale_y - 1.0) * 0.5
    transform = np.array(
        [[scale_x, 0.0, translate_x], [0.0, scale_y, translate_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return transform, {
        "operation": "resize_preserve_aspect_then_zero_pad",
        "source_size_wh": [width, height],
        "target_size_wh": [target_width, target_height],
        "resized_size_wh": [resized_width, resized_height],
        "padding_ltrb": [
            pad_x,
            pad_y,
            target_width - resized_width - pad_x,
            target_height - resized_height - pad_y,
        ],
        "scale_xy": [scale_x, scale_y],
        "matrix": transform.tolist(),
    }


def _angle_difference(first: float, second: float) -> float:
    return abs((first - second + 90.0) % 180.0 - 90.0)


def _fit_infinite_line(segments: Iterable[np.ndarray]) -> tuple[np.ndarray, float]:
    points = np.asarray(list(segments), dtype=np.float32).reshape(-1, 2)
    vx, vy, x0, y0 = cv2.fitLine(
        points, cv2.DIST_HUBER, 0.0, 0.01, 0.01
    ).reshape(-1)
    direction = np.array([vx, vy], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    c = -float(normal @ np.array([x0, y0], dtype=np.float64))
    if c < 0.0:
        normal = -normal
        c = -c
        direction = -direction
    line = np.array([normal[0], normal[1], c], dtype=np.float64)
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 180.0)
    return line, angle


def _line_intersection(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    system = np.array([first[:2], second[:2]], dtype=np.float64)
    determinant = float(np.linalg.det(system))
    if abs(determinant) < 1e-5:
        return None
    return np.linalg.solve(system, -np.array([first[2], second[2]]))


def _order_cyclic(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64).reshape(4, 2)
    centre = values.mean(axis=0)
    angles = np.arctan2(values[:, 1] - centre[1], values[:, 0] - centre[0])
    return values[np.argsort(angles)]


def _paper_likelihood(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float64)
    luminance = lab[:, :, 0]
    saturation = hsv[:, :, 1]
    bright = 1.0 / (1.0 + np.exp(-(luminance - 135.0) / 14.0))
    neutral = 1.0 / (1.0 + np.exp((saturation - 72.0) / 12.0))
    return bright * neutral


def _sample_segment_sides(
    likelihood: np.ndarray, segment: np.ndarray, offset_px: float
) -> tuple[float, float]:
    first, second = np.asarray(segment, dtype=np.float64)
    direction = second - first
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return 0.0, 0.0
    direction /= length
    normal = np.array([-direction[1], direction[0]])
    samples = first + np.linspace(0.08, 0.92, 31)[:, None] * (second - first)
    values = []
    height, width = likelihood.shape
    for sign in (-1.0, 1.0):
        locations = np.rint(samples + sign * offset_px * normal).astype(int)
        x = np.clip(locations[:, 0], 0, width - 1)
        y = np.clip(locations[:, 1], 0, height - 1)
        values.append(float(np.mean(likelihood[y, x])))
    return values[0], values[1]


def _visible_union_length(cluster: _LineCluster) -> float:
    direction = np.array([-cluster.line[1], cluster.line[0]])
    intervals = []
    for segment in cluster.segments:
        projected = np.asarray(segment) @ direction
        intervals.append([float(projected.min()), float(projected.max())])
    intervals.sort()
    merged: list[list[float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1] + 12.0:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return float(sum(end - start for start, end in merged))


def _line_clusters(gray: np.ndarray, likelihood: np.ndarray) -> list[_LineCluster]:
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
    detected = detector.detect(gray)[0]
    if detected is None:
        return []
    fragments = []
    for raw in detected.reshape(-1, 4):
        segment = raw.reshape(2, 2).astype(np.float64)
        vector = segment[1] - segment[0]
        length = float(np.linalg.norm(vector))
        if length < 25.0:
            continue
        angle = float(np.degrees(np.arctan2(vector[1], vector[0])) % 180.0)
        sides = _sample_segment_sides(likelihood, segment, 7.0)
        contrast = abs(sides[0] - sides[1])
        if max(sides) < 0.45 or contrast < 0.04:
            continue
        fragments.append((length * contrast, length, angle, contrast, segment))
    fragments.sort(reverse=True, key=lambda value: value[0])

    clusters: list[_LineCluster] = []
    for _, length, angle, contrast, segment in fragments:
        midpoint = segment.mean(axis=0)
        selected = None
        selected_distance = float("inf")
        for index, cluster in enumerate(clusters):
            distance = abs(float(cluster.line[:2] @ midpoint + cluster.line[2]))
            if (
                _angle_difference(angle, cluster.angle_deg) < 3.5
                and distance < 8.0
                and distance < selected_distance
            ):
                selected = index
                selected_distance = distance
        if selected is None:
            line, fitted_angle = _fit_infinite_line([segment])
            clusters.append(
                _LineCluster([segment], [contrast], [length], line, fitted_angle)
            )
        else:
            cluster = clusters[selected]
            cluster.segments.append(segment)
            cluster.contrasts.append(contrast)
            cluster.lengths.append(length)
            cluster.line, cluster.angle_deg = _fit_infinite_line(cluster.segments)

    retained = []
    for cluster in clusters:
        cluster.support_px = _visible_union_length(cluster)
        cluster.mean_contrast = float(
            np.average(cluster.contrasts, weights=cluster.lengths)
        )
        cluster.rank = cluster.support_px * (0.4 + cluster.mean_contrast)
        if cluster.support_px > 45.0:
            retained.append(cluster)
    retained.sort(key=lambda value: value.rank, reverse=True)
    return retained[:28]


def _rectangle_metric_fit(
    corners: np.ndarray, image_size_wh: tuple[int, int]
) -> dict[str, object]:
    """Fit centered square-pixel intrinsics to one projected A4 rectangle."""

    width, height = image_size_wh
    destination = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    best = None
    for paper_width, paper_height in (
        (PAPER_WIDTH_MM, PAPER_HEIGHT_MM),
        (PAPER_HEIGHT_MM, PAPER_WIDTH_MM),
    ):
        source = np.array(
            [[0.0, 0.0], [paper_width, 0.0], [paper_width, paper_height], [0.0, paper_height]],
            dtype=np.float64,
        )
        homography = cv2.getPerspectiveTransform(
            source.astype(np.float32), destination.astype(np.float32)
        ).astype(np.float64)

        def residual(log_focal: float) -> float:
            focal = math.exp(float(log_focal))
            inverse_intrinsic = np.array(
                [
                    [1.0 / focal, 0.0, -width / (2.0 * focal)],
                    [0.0, 1.0 / focal, -height / (2.0 * focal)],
                    [0.0, 0.0, 1.0],
                ]
            )
            first = inverse_intrinsic @ homography[:, 0]
            second = inverse_intrinsic @ homography[:, 1]
            first_norm = float(np.linalg.norm(first))
            second_norm = float(np.linalg.norm(second))
            orthogonality = float(np.dot(first, second) / (first_norm * second_norm))
            equal_scale = math.log(first_norm / second_norm)
            return orthogonality * orthogonality + equal_scale * equal_scale

        longest = float(max(width, height))
        lower = math.log(0.35 * longest)
        upper = math.log(5.0 * longest)
        optimized = minimize_scalar(residual, bounds=(lower, upper), method="bounded")
        focal = math.exp(float(optimized.x))
        raw_residual = float(residual(optimized.x))
        prior_centre = math.log(1.2 * longest)

        def regularized(log_focal: float) -> float:
            prior = 0.02 * ((log_focal - prior_centre) / 0.7) ** 2
            return residual(log_focal) + prior

        regularized_fit = minimize_scalar(
            regularized, bounds=(lower, upper), method="bounded"
        )
        regularized_focal = math.exp(float(regularized_fit.x))
        boundary_fraction = min(
            (float(optimized.x) - lower) / (upper - lower),
            (upper - float(optimized.x)) / (upper - lower),
        )
        focal_is_degenerate = boundary_fraction < 0.02
        selected_focal = regularized_focal if focal_is_degenerate else focal
        probe = 0.15
        curvature = max(
            0.0,
            0.5 * (residual(optimized.x - probe) + residual(optimized.x + probe))
            - raw_residual,
        )
        record = {
            "geometry_residual": raw_residual,
            "focal_px": selected_focal,
            "unregularized_focal_px": focal,
            "focal_prior_px": math.exp(prior_centre),
            "focal_selection": (
                "regularized_camera_prior_due_planar_boundary"
                if focal_is_degenerate
                else "independent_a4_rectangle_constraints"
            ),
            "focal_observability": float(np.clip(curvature / 0.02, 0.0, 1.0)),
            "paper_axes_mm": [paper_width, paper_height],
        }
        if best is None or raw_residual < float(best["geometry_residual"]):
            best = record
    assert best is not None
    return best


def _edge_interior_contrast(likelihood: np.ndarray, corners: np.ndarray) -> np.ndarray:
    centre = corners.mean(axis=0)
    height, width = likelihood.shape
    values = []
    for first, second in zip(corners, np.roll(corners, -1, axis=0)):
        vector = second - first
        length = float(np.linalg.norm(vector))
        normal = np.array([-vector[1], vector[0]]) / max(length, 1e-9)
        midpoint = 0.5 * (first + second)
        if float(normal @ (centre - midpoint)) < 0.0:
            normal = -normal
        samples = first + np.linspace(0.08, 0.92, 60)[:, None] * vector
        sides = []
        for sign in (1.0, -1.0):
            locations = np.rint(samples + sign * 8.0 * normal).astype(int)
            x = np.clip(locations[:, 0], 0, width - 1)
            y = np.clip(locations[:, 1], 0, height - 1)
            sides.append(float(np.mean(likelihood[y, x])))
        values.append(sides[0] - sides[1])
    return np.asarray(values, dtype=np.float64)


def _assign_lines_to_edges(
    clusters: list[_LineCluster], indices: tuple[int, int, int, int], corners: np.ndarray
) -> list[_LineCluster]:
    selected = [clusters[index] for index in indices]
    assignments = []
    unused = set(range(4))
    for first, second in zip(corners, np.roll(corners, -1, axis=0)):
        best = min(
            unused,
            key=lambda index: abs(float(selected[index].line[:2] @ first + selected[index].line[2]))
            + abs(float(selected[index].line[:2] @ second + selected[index].line[2])),
        )
        assignments.append(selected[best])
        unused.remove(best)
    return assignments


def _candidate_quadrilaterals(
    clusters: list[_LineCluster], likelihood: np.ndarray
) -> list[dict[str, object]]:
    height, width = likelihood.shape
    diagonal = math.hypot(width, height)
    pairs = []
    for first_index, second_index in itertools.combinations(range(len(clusters)), 2):
        first = clusters[first_index]
        second = clusters[second_index]
        difference = _angle_difference(first.angle_deg, second.angle_deg)
        if difference > 38.0:
            continue
        dot = float(first.line[:2] @ second.line[:2])
        separation = (
            abs(float(first.line[2] - second.line[2]))
            if dot > 0.0
            else abs(float(first.line[2] + second.line[2]))
        )
        if separation < 0.07 * diagonal:
            continue
        signed_delta = (second.angle_deg - first.angle_deg + 90.0) % 180.0 - 90.0
        mean_angle = (first.angle_deg + 0.5 * signed_delta) % 180.0
        pairs.append((first_index, second_index, mean_angle))

    candidates = []
    for pair_index, (first, second, first_angle) in enumerate(pairs):
        for third, fourth, second_angle in pairs[pair_index + 1 :]:
            indices = (first, second, third, fourth)
            if len(set(indices)) != 4 or _angle_difference(first_angle, second_angle) < 35.0:
                continue
            first_line, second_line, third_line, fourth_line = (
                clusters[index].line for index in indices
            )
            intersections = (
                _line_intersection(first_line, third_line),
                _line_intersection(first_line, fourth_line),
                _line_intersection(second_line, fourth_line),
                _line_intersection(second_line, third_line),
            )
            if any(point is None for point in intersections):
                continue
            corners = _order_cyclic(np.asarray(intersections, dtype=np.float64))
            if (
                np.any(corners[:, 0] < -5.0)
                or np.any(corners[:, 0] > width + 5.0)
                or np.any(corners[:, 1] < -5.0)
                or np.any(corners[:, 1] > height + 5.0)
            ):
                continue
            area = abs(float(cv2.contourArea(corners.astype(np.float32))))
            area_ratio = area / (width * height)
            edge_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
            if not 0.06 < area_ratio < 0.75 or float(edge_lengths.min()) < 0.08 * diagonal:
                continue

            polygon = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(polygon, np.rint(corners).astype(np.int32), 1)
            radius = max(3, round(0.012 * max(width, height)))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
            )
            inside = cv2.erode(polygon, kernel) > 0
            outside = (cv2.dilate(polygon, kernel) > 0) & (polygon == 0)
            if int(np.sum(inside)) < 100 or int(np.sum(outside)) < 100:
                continue
            inside_white = float(np.mean(likelihood[inside]))
            outside_white = float(np.mean(likelihood[outside]))
            edge_contrast = _edge_interior_contrast(likelihood, corners)
            support_fraction = float(
                sum(clusters[index].support_px for index in indices)
                / max(float(edge_lengths.sum()), 1e-9)
            )
            metric_fit = _rectangle_metric_fit(corners, (width, height))
            geometry_residual = float(metric_fit["geometry_residual"])
            geometry_quality = math.exp(-geometry_residual / 0.01)
            appearance = (
                3.0 * (inside_white - outside_white)
                + 2.0 * float(np.mean(np.maximum(edge_contrast, 0.0)))
                + 1.2 * min(support_fraction, 1.0)
                - 0.5 * float(np.mean(edge_contrast < -0.05))
            )
            score = appearance + 2.0 * geometry_quality
            candidates.append(
                {
                    "score": score,
                    "corners": corners,
                    "cluster_indices": indices,
                    "area_ratio": area_ratio,
                    "inside_white": inside_white,
                    "outside_white": outside_white,
                    "edge_contrast": edge_contrast,
                    "support_fraction": support_fraction,
                    "metric_fit": metric_fit,
                }
            )
    candidates.sort(key=lambda value: float(value["score"]), reverse=True)
    return candidates


def _canonicalize_corners(candidate: dict[str, object]) -> tuple[np.ndarray, dict[str, object]]:
    corners = np.asarray(candidate["corners"], dtype=np.float64)
    fit = dict(candidate["metric_fit"])  # type: ignore[arg-type]
    if list(fit["paper_axes_mm"]) == [PAPER_HEIGHT_MM, PAPER_WIDTH_MM]:
        corners = np.roll(corners, -1, axis=0)
        fit["paper_axes_mm"] = [PAPER_WIDTH_MM, PAPER_HEIGHT_MM]
    return corners, fit


def _line_rms(cluster: _LineCluster) -> float:
    points = np.asarray(cluster.segments).reshape(-1, 2)
    distances = points @ cluster.line[:2] + cluster.line[2]
    return float(np.sqrt(np.mean(distances * distances)))


def _draw_infinite_line(
    image: np.ndarray, line: np.ndarray, colour: tuple[int, int, int], thickness: int
) -> None:
    height, width = image.shape[:2]
    a, b, c = map(float, line)
    points = []
    if abs(b) > 1e-9:
        for x in (0.0, float(width - 1)):
            y = -(a * x + c) / b
            if -height <= y <= 2 * height:
                points.append((int(round(x)), int(round(y))))
    if abs(a) > 1e-9:
        for y in (0.0, float(height - 1)):
            x = -(b * y + c) / a
            if -width <= x <= 2 * width:
                points.append((int(round(x)), int(round(y))))
    unique = list(dict.fromkeys(points))
    if len(unique) >= 2:
        cv2.line(image, unique[0], unique[1], colour, thickness, cv2.LINE_AA)


def detect_blank_a4(
    image_path: Path, output_dir: Path, *, view: str
) -> dict[str, object]:
    """Detect one blank A4 using colour support plus collinear visible edges."""

    source = Path(image_path).resolve()
    destination = Path(output_dir).resolve()
    if not source.is_file():
        raise A4GeometryError("A4_DETECTION_FAILED", f"missing RGB: {source}")
    before_hash = _sha256(source)
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise A4GeometryError("A4_DETECTION_FAILED", f"cannot decode RGB: {source}")
    original_height, original_width = bgr.shape[:2]
    scale = min(1.0, DETECTION_LONG_SIDE / max(original_width, original_height))
    detection_bgr = cv2.resize(
        bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    detection_rgb = cv2.cvtColor(detection_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(detection_bgr, cv2.COLOR_BGR2GRAY)
    likelihood = _paper_likelihood(detection_rgb)
    clusters = _line_clusters(gray, likelihood)
    candidates = _candidate_quadrilaterals(clusters, likelihood)
    if not candidates:
        raise A4GeometryError(
            "A4_DETECTION_FAILED", f"{view}: no structurally valid line quadrilateral"
        )
    candidate = candidates[0]
    corners_detection, metric_fit = _canonicalize_corners(candidate)
    for focal_key in ("focal_px", "unregularized_focal_px", "focal_prior_px"):
        metric_fit[focal_key] = float(metric_fit[focal_key]) / scale
    geometry_residual = float(metric_fit["geometry_residual"])
    if geometry_residual > 0.02:
        raise A4GeometryError(
            "A4_GEOMETRY_DEGENERATE",
            f"{view}: rectangle calibration residual={geometry_residual:.6f}",
        )
    selected_clusters = _assign_lines_to_edges(
        clusters,
        candidate["cluster_indices"],  # type: ignore[arg-type]
        corners_detection,
    )
    edge_lengths_detection = np.linalg.norm(
        np.roll(corners_detection, -1, axis=0) - corners_detection, axis=1
    )
    visible_fractions = [
        float(np.clip(cluster.support_px / max(length, 1e-9), 0.0, 1.0))
        for cluster, length in zip(selected_clusters, edge_lengths_detection)
    ]
    diagonal = math.hypot(*likelihood.shape[::-1])
    observed_corners = []
    for corner_index, corner in enumerate(corners_detection):
        adjacent = (
            selected_clusters[(corner_index - 1) % 4],
            selected_clusters[corner_index],
        )
        observed = True
        for cluster in adjacent:
            endpoints = np.asarray(cluster.segments).reshape(-1, 2)
            if float(np.min(np.linalg.norm(endpoints - corner, axis=1))) > 0.055 * diagonal:
                observed = False
        observed_corners.append(observed)

    corners = corners_detection / scale
    original_lines = []
    original_segments = []
    for cluster in selected_clusters:
        segments = np.asarray(cluster.segments, dtype=np.float64) / scale
        line, _ = _fit_infinite_line(segments)
        original_lines.append(line)
        original_segments.append(segments)

    world = np.array(
        [
            [0.0, 0.0],
            [PAPER_WIDTH_MM, 0.0],
            [PAPER_WIDTH_MM, PAPER_HEIGHT_MM],
            [0.0, PAPER_HEIGHT_MM],
        ],
        dtype=np.float64,
    )
    image_to_a4 = cv2.getPerspectiveTransform(
        corners.astype(np.float32), world.astype(np.float32)
    ).astype(np.float64)
    a4_to_image = np.linalg.inv(image_to_a4)
    homography_condition = float(
        np.linalg.cond(image_to_a4 / max(abs(image_to_a4[2, 2]), 1e-12))
    )
    line_rms = float(np.mean([_line_rms(cluster) for cluster in selected_clusters]) / scale)
    appearance_confidence = float(
        np.clip(
            (float(candidate["inside_white"]) - float(candidate["outside_white"])) / 0.35,
            0.0,
            1.0,
        )
    )
    line_confidence = float(np.clip(np.mean(visible_fractions) / 0.65, 0.0, 1.0))
    geometry_confidence = math.exp(-geometry_residual / 0.01)
    confidence = float(
        np.clip(
            0.45 * geometry_confidence
            + 0.30 * appearance_confidence
            + 0.25 * line_confidence,
            0.0,
            1.0,
        )
    )
    status = "AVAILABLE" if confidence >= 0.55 else "LOW_CONFIDENCE"

    destination.mkdir(parents=True, exist_ok=False)
    paper_mask_small = (likelihood >= 0.5).astype(np.uint8) * 255
    paper_mask = cv2.resize(
        paper_mask_small,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )
    edges_small = cv2.Canny(gray, 40, 130)
    edges = cv2.resize(
        edges_small, (original_width, original_height), interpolation=cv2.INTER_NEAREST
    )
    if not cv2.imwrite(str(destination / "a4_mask.png"), paper_mask):
        raise RuntimeError("Cannot write A4 mask")
    if not cv2.imwrite(str(destination / "a4_edges.png"), edges):
        raise RuntimeError("Cannot write A4 edges")

    lines_overlay = bgr.copy()
    for segments, line in zip(original_segments, original_lines):
        for segment in segments:
            cv2.line(
                lines_overlay,
                tuple(np.rint(segment[0]).astype(int)),
                tuple(np.rint(segment[1]).astype(int)),
                (0, 180, 255),
                max(2, round(max(original_width, original_height) / 1800)),
                cv2.LINE_AA,
            )
        _draw_infinite_line(
            lines_overlay,
            line,
            (255, 220, 0),
            max(2, round(max(original_width, original_height) / 2200)),
        )
    cv2.imwrite(str(destination / "a4_lines_overlay.png"), lines_overlay)

    corners_overlay = lines_overlay.copy()
    cv2.polylines(
        corners_overlay,
        [np.rint(corners).astype(np.int32)],
        True,
        (0, 220, 0),
        max(3, round(max(original_width, original_height) / 1400)),
        cv2.LINE_AA,
    )
    radius = max(7, round(max(original_width, original_height) / 350))
    for index, (corner, observed) in enumerate(zip(corners, observed_corners)):
        colour = (0, 220, 0) if observed else (0, 0, 255)
        centre = tuple(np.rint(corner).astype(int))
        cv2.circle(corners_overlay, centre, radius, colour, -1, cv2.LINE_AA)
        cv2.putText(
            corners_overlay,
            str(index),
            (centre[0] + radius, centre[1] - radius),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.5, max(original_width, original_height) / 5000),
            colour,
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(destination / "a4_corners_overlay.png"), corners_overlay)
    rectified = cv2.warpPerspective(
        bgr,
        image_to_a4,
        (int(PAPER_WIDTH_MM), int(PAPER_HEIGHT_MM)),
        flags=cv2.INTER_LINEAR,
    )
    cv2.imwrite(str(destination / "a4_rectified.png"), rectified)

    result: dict[str, object] = {
        "schema_version": "a4-geometry-1",
        "status": status,
        "view": view,
        "source_path": str(source),
        "source_sha256": before_hash,
        "source_modified": _sha256(source) != before_hash,
        "pixel_frame": "oriented_rgb_original_resolution",
        "image_size_wh": [original_width, original_height],
        "detection_scale": scale,
        "corners_px": corners.tolist(),
        "corner_observed": observed_corners,
        "corner_inferred": [not value for value in observed_corners],
        "lines": [
            {
                "equation_abc": line.tolist(),
                "observed_segments_px": segments.tolist(),
                "visible_fraction": visible,
                "inferred_fraction": 1.0 - visible,
            }
            for line, segments, visible in zip(
                original_lines, original_segments, visible_fractions
            )
        ],
        "visible_fraction_per_edge": visible_fractions,
        "inferred_fraction_per_edge": [1.0 - value for value in visible_fractions],
        "quad_area_ratio": float(candidate["area_ratio"]),
        "white_region_support": float(candidate["inside_white"]),
        "white_region_contrast": float(
            float(candidate["inside_white"]) - float(candidate["outside_white"])
        ),
        "line_fit_rms_px": line_rms,
        "homography_condition": homography_condition,
        "H_image_to_a4": image_to_a4.tolist(),
        "H_a4_to_image": a4_to_image.tolist(),
        "paper": {"width_mm": PAPER_WIDTH_MM, "height_mm": PAPER_HEIGHT_MM},
        "focal_prior": metric_fit,
        "confidence": confidence,
        "candidate_count": len(candidates),
        "detector": "paper_likelihood_lsd_collinear_fragments_metric_rectangle",
        "raw_rgb_geometry_modified": False,
        "rectified_usage": "diagnostic_only_not_a_3d_measurement",
    }
    _write_json(destination / "a4_geometry.json", result)
    if status != "AVAILABLE":
        raise A4GeometryError(
            "A4_DETECTION_FAILED", f"{view}: confidence={confidence:.3f}"
        )
    return result


def detect_a4_views(input_dir: Path, output_dir: Path) -> dict[str, object]:
    """Detect all three views and persist a fail-closed common-world manifest."""

    source_root = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"A4 geometry output already exists: {destination}")
    destination.mkdir(parents=True)
    views = {}
    failures = {}
    for view in ("top", "medial", "lateral"):
        source = source_root / f"{view}.png"
        if not source.is_file():
            source = source_root / f"{view}.jpg"
        try:
            views[view] = detect_blank_a4(source, destination / view, view=view)
        except A4GeometryError as error:
            failures[view] = {"code": error.code, "detail": error.detail}
    manifest = {
        "schema_version": "a4-first-geometry-manifest-1",
        "status": "PASS" if not failures else "FAIL",
        "world_frame": "A4",
        "world_unit": "mm",
        "paper": {
            "width_mm": PAPER_WIDTH_MM,
            "height_mm": PAPER_HEIGHT_MM,
            "corners_xyz_mm": [
                [0.0, 0.0, 0.0],
                [PAPER_WIDTH_MM, 0.0, 0.0],
                [PAPER_WIDTH_MM, PAPER_HEIGHT_MM, 0.0],
                [0.0, PAPER_HEIGHT_MM, 0.0],
            ],
        },
        "views": views,
        "failures": failures,
        "ground_truth_used": False,
    }
    _write_json(destination / "a4_shared_world.json", manifest)
    if failures:
        codes = ", ".join(f"{view}={value['code']}" for view, value in failures.items())
        raise A4GeometryError("A4_DETECTION_FAILED", codes)
    return manifest
