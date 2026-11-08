"""Image-only planar dimensions from A4-calibrated foot silhouettes.

FOCUS-O fits dense TOC correspondences but leaves three independent FIND
registration scales free.  Those scales are useful for initialization, yet
they can turn systematic TOC error into a short/wide mesh.  This module adds
an independent dimensional observation: back-project the high-confidence
FOCUS silhouettes onto the recovered A4 plane and measure them in millimetres.

The estimator deliberately uses only the photographs, masks and metric
cameras.  A manual foot length/width is never an input to the estimate.
"""

from __future__ import annotations

import cv2
import numpy as np


DEFAULT_OUTER_THRESHOLD = 192
DEFAULT_INNER_THRESHOLD = 254
PAPER_HALF_EXTENTS_MM = np.array([105.0, 148.5], dtype=np.float64)
WIDTH_BOUNDARY_TRIM_QUANTILE = 0.001
MAX_STABLE_LENGTH_CORE_EROSION_FRACTION = 0.0075
MIN_STABLE_LENGTH_CORE_EROSION_MM = 0.5


def _camera_arrays(camera):
    try:
        K = np.asarray(camera["K"], dtype=np.float64)
        R = np.asarray(camera["R"], dtype=np.float64)
        T = np.asarray(camera["T"], dtype=np.float64)
        size = tuple(int(value) for value in camera["size_wh"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Metric camera is incomplete") from error
    if (
        K.shape != (3, 3)
        or R.shape != (3, 3)
        or T.shape != (3,)
        or len(size) != 2
        or min(size) <= 0
        or not np.isfinite(K).all()
        or not np.isfinite(R).all()
        or not np.isfinite(T).all()
        or abs(np.linalg.det(K)) < 1e-12
        or not np.allclose(R @ R.T, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(R), 1.0, atol=1e-5)
    ):
        raise ValueError("Metric camera must contain finite pinhole geometry")
    center = -R.T @ T
    return K, R, center, size


def _largest_component(mask, threshold):
    image = np.asarray(mask)
    if image.ndim != 2 or image.dtype.kind not in "uibf" or not np.isfinite(image).all():
        raise ValueError("Silhouette mask must be a finite 2D image")
    binary = (image >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        raise ValueError(f"Silhouette has no component at threshold {threshold}")
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == label
    if int(component.sum()) < 100:
        raise ValueError("Silhouette component is too small for metric measurement")
    return component


def backproject_silhouette_to_a4_plane(
    mask,
    camera,
    *,
    threshold=DEFAULT_OUTER_THRESHOLD,
    clip_to_paper=True,
):
    """Intersect foreground camera rays with the recovered A4 plane ``z=0``."""
    if type(threshold) is not int or not 1 <= threshold <= 254:
        raise ValueError("Silhouette threshold must be an integer in [1, 254]")
    K, R, center, size = _camera_arrays(camera)
    component = _largest_component(mask, threshold)
    if component.shape != (size[1], size[0]):
        raise ValueError("Silhouette and metric camera dimensions differ")
    rows, columns = np.where(component)
    homogeneous = np.column_stack((columns, rows, np.ones(len(rows))))
    camera_rays = homogeneous @ np.linalg.inv(K).T
    world_rays = camera_rays @ R
    denominator = world_rays[:, 2]
    valid = np.abs(denominator) > 1e-9
    distance = np.zeros_like(denominator)
    distance[valid] = -center[2] / denominator[valid]
    valid &= distance > 0.0
    points = center + world_rays[valid] * distance[valid, None]
    points = points[:, :2]
    before_clip = len(points)
    if clip_to_paper:
        points = points[np.all(np.abs(points) <= PAPER_HALF_EXTENTS_MM + 1e-6, axis=1)]
    if len(points) < 100:
        raise ValueError("Too little silhouette support remains on the A4 plane")
    return points, {
        "threshold_uint8": threshold,
        "component_pixels": int(component.sum()),
        "plane_points_before_paper_clip": int(before_clip),
        "plane_points_after_paper_clip": int(len(points)),
        "paper_clip_fraction": float(len(points) / before_clip),
    }


def _minimum_area_dimensions(points):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Planar silhouette requires at least three points")
    rectangle = cv2.minAreaRect(points)
    box = cv2.boxPoints(rectangle).astype(np.float64)
    edges = np.roll(box, -1, axis=0) - box
    lengths = np.linalg.norm(edges, axis=1)
    long_index = int(np.argmax(lengths))
    long_axis = edges[long_index] / lengths[long_index]
    spans = np.sort(np.ptp(points.astype(np.float64) @ np.column_stack(
        (long_axis, np.array([-long_axis[1], long_axis[0]]))
    ), axis=0))[::-1]
    coordinates = points.astype(np.float64) @ np.column_stack(
        (long_axis, np.array([-long_axis[1], long_axis[0]]))
    )
    trimmed = np.sort(
        np.percentile(coordinates, 100.0 * (1.0 - WIDTH_BOUNDARY_TRIM_QUANTILE), axis=0)
        - np.percentile(coordinates, 100.0 * WIDTH_BOUNDARY_TRIM_QUANTILE, axis=0)
    )[::-1]
    return {
        "long_span_mm": float(spans[0]),
        "short_span_mm": float(spans[1]),
        "trimmed_long_span_mm": float(trimmed[0]),
        "trimmed_short_span_mm": float(trimmed[1]),
        "long_axis_xy": long_axis.tolist(),
        "minimum_area_rectangle_xy_mm": box.tolist(),
    }


def estimate_silhouette_dimensions(
    masks,
    cameras,
    *,
    outer_threshold=DEFAULT_OUTER_THRESHOLD,
    inner_threshold=DEFAULT_INNER_THRESHOLD,
):
    """Estimate foot length and width without consuming manual dimensions.

    Width comes from the top view.  Length comes from the medial/lateral view
    whose camera is most nearly aligned with the top-view transverse axis.
    Pixels outside the physical A4 rectangle are excluded, preventing the leg
    leaving the paper from being mistaken for heel-to-toe length.

    Length keeps the outer toe/heel endpoints unless the 99%-confidence core
    removes at least 0.5 mm while preserving at least 99.25% of the span; that
    combination identifies a meaningful but thin shadow fringe.  Width uses a
    symmetric 0.1% trimmed span of the outer top-view contour because a single
    boundary pixel should not determine a millimetre measurement.  Inner/outer
    intervals remain reported so this robustness is auditable rather than
    hidden.
    """
    required = {"top", "medial", "lateral"}
    if set(masks) != required or set(cameras) != required:
        raise ValueError("Top, medial and lateral masks/cameras are required")
    if not (1 <= outer_threshold < inner_threshold <= 254):
        raise ValueError("Require 1 <= outer threshold < inner threshold <= 254")

    observations = {}
    for name in ("top", "medial", "lateral"):
        observations[name] = {}
        for label, threshold in (("outer", outer_threshold), ("inner", inner_threshold)):
            points, support = backproject_silhouette_to_a4_plane(
                masks[name], cameras[name], threshold=threshold, clip_to_paper=True
            )
            observations[name][label] = {
                **_minimum_area_dimensions(points),
                "support": support,
            }

    top_axis = np.asarray(observations["top"]["outer"]["long_axis_xy"], dtype=float)
    top_axis /= np.linalg.norm(top_axis)
    transverse = np.array([-top_axis[1], top_axis[0]])
    side_scores = {}
    for name in ("medial", "lateral"):
        _, _, center, _ = _camera_arrays(cameras[name])
        planar = center[:2]
        score = 0.0 if np.linalg.norm(planar) < 1e-9 else abs(
            float(planar @ transverse / np.linalg.norm(planar))
        )
        side_scores[name] = score
    selected_side = max(side_scores, key=side_scores.get)

    outer_length = observations[selected_side]["outer"]["long_span_mm"]
    inner_length = observations[selected_side]["inner"]["long_span_mm"]
    outer_width = observations["top"]["outer"]["short_span_mm"]
    inner_width = observations["top"]["inner"]["short_span_mm"]
    robust_width = observations["top"]["outer"]["trimmed_short_span_mm"]
    length_core_erosion_fraction = max(
        0.0, (outer_length - inner_length) / max(outer_length, 1e-9)
    )
    if (
        outer_length-inner_length >= MIN_STABLE_LENGTH_CORE_EROSION_MM
        and length_core_erosion_fraction <= MAX_STABLE_LENGTH_CORE_EROSION_FRACTION
    ):
        point_length = inner_length
        length_point_source = "stable_99pct_confidence_core"
    else:
        point_length = outer_length
        length_point_source = "outer_endpoint_preserving_contour"
    point_width = robust_width
    length_candidates=(inner_length,outer_length,point_length)
    width_candidates=(inner_width,outer_width,point_width)
    length_interval=[float(min(length_candidates)),float(max(length_candidates))]
    width_interval=[float(min(width_candidates)),float(max(width_candidates))]
    length_uncertainty = 0.5 * (length_interval[1] - length_interval[0])
    width_uncertainty = 0.5 * (width_interval[1] - width_interval[0])

    reasons = []
    if side_scores[selected_side] < 0.8:
        reasons.append("NO_RELIABLE_SIDE_ON_VIEW")
    if not 150.0 <= outer_length <= 330.0:
        reasons.append("IMPLAUSIBLE_FOOT_LENGTH")
    if not 50.0 <= outer_width <= 150.0:
        reasons.append("IMPLAUSIBLE_FOOT_WIDTH")
    if (length_interval[1] - length_interval[0]) / outer_length > 0.04:
        reasons.append("LENGTH_MASK_UNCERTAIN")
    if (width_interval[1] - width_interval[0]) / outer_width > 0.04:
        reasons.append("WIDTH_MASK_UNCERTAIN")

    return {
        "schema_version": "a4-silhouette-dimensions-1",
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "method": "a4_plane_backprojected_high_confidence_silhouette",
        "unit": "mm",
        "foot_length_mm": point_length,
        "foot_width_mm": point_width,
        "foot_length_interval_mm": length_interval,
        "foot_width_interval_mm": width_interval,
        "foot_length_segmentation_half_range_mm": length_uncertainty,
        "foot_width_segmentation_half_range_mm": width_uncertainty,
        "selected_length_view": selected_side,
        "length_point_source": length_point_source,
        "length_core_erosion_fraction": length_core_erosion_fraction,
        "maximum_stable_length_core_erosion_fraction": MAX_STABLE_LENGTH_CORE_EROSION_FRACTION,
        "minimum_stable_length_core_erosion_mm": MIN_STABLE_LENGTH_CORE_EROSION_MM,
        "width_point_source": "outer_contour_symmetric_0.1pct_trimmed_span",
        "width_boundary_trim_quantile": WIDTH_BOUNDARY_TRIM_QUANTILE,
        "side_on_scores": side_scores,
        "top_view_long_axis_xy": top_axis.tolist(),
        "outer_threshold_uint8": outer_threshold,
        "inner_threshold_uint8": inner_threshold,
        "paper_rectangle_mm": [210.0, 297.0],
        "paper_clipping_applied": True,
        "manual_dimensions_consumed": False,
        "anatomical_landmarks_validated": False,
        "accuracy_claim": "NONE",
        "observations": observations,
    }
