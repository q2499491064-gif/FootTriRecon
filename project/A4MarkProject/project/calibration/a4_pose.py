"""Estimate world-to-camera pose using the known 210 x 297 mm A4 plane."""

from __future__ import annotations

import math
from numbers import Real

import cv2
import numpy as np

from .contracts import error


A4_WORLD_MM = np.array([[0., 0., 0.], [210., 0., 0.], [210., 297., 0.], [0., 297., 0.]])
A4_LANDSCAPE_WORLD_MM = np.array([[0., 0., 0.], [297., 0., 0.], [297., 210., 0.], [0., 210., 0.]])
_A4_POSE_HYPOTHESES = (
    ("portrait", (210.0, 297.0), A4_WORLD_MM),
    ("landscape", (297.0, 210.0), A4_LANDSCAPE_WORLD_MM),
)


def refine_a4_pose(corners, intrinsics, distortion=None, max_rms_px=3.0) -> dict:
    """Refine both IPPE solutions with LM and choose the best physical fit.

    Corners must already follow the detector's TL, TR, BR, BL ordering in the
    EXIF-transposed image. No sorting or camera guess is introduced here.
    ``distortion=None`` is an explicit unmeasured-distortion assumption, not a
    claim that the lens has measured zero distortion. Confidence summarizes
    fit quality and is not a calibrated probability or pose uncertainty.
    """
    result = {
        "schema_version": "a4-pose-1", "status": "FAILURE", "confidence": 0.0,
        "error": None, "a4_dimension_unit": "mm", "a4_size_mm": None,
        "paper_orientation": None, "world_corners_mm": None,
        "orientation_hypotheses": [], "provenance": "a4_constraint",
        "coordinate_convention": "X_camera = R @ X_a4_mm + T_mm",
        "image_frame": "exif_transposed", "solver": "IPPE+LM",
        "R": None, "T": None, "camera_center": None, "corner_depths_mm": None,
        "translation_unit": "mm", "camera_center_unit": "mm", "corner_depth_unit": "mm",
        "reprojection_rms_px": None, "reprojection_max_px": None,
        "reprojection_error_unit": "pixel",
        "reprojection_error_reason": "POSE_NOT_ESTIMATED", "max_rms_px": None,
        "distortion_assumption": "unmeasured_zero_for_projection" if distortion is None else None,
        "pose_uncertainty_mm": None, "pose_uncertainty_unit": "mm",
        "pose_uncertainty_reason": "NOT_ESTIMATED_FROM_FOUR_CORNERS",
    }
    if isinstance(max_rms_px, bool) or not isinstance(max_rms_px, Real) or not math.isfinite(float(max_rms_px)) or max_rms_px <= 0:
        result["error"] = error("INVALID_CONFIG", "max_rms_px must be finite and positive.")
        return result
    result["max_rms_px"] = float(max_rms_px)
    try:
        matrix = np.asarray(intrinsics, dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or not np.allclose(matrix[2], [0, 0, 1], rtol=0, atol=1e-12)
                or abs(matrix[0, 1]) > 1e-12 or abs(matrix[1, 0]) > 1e-12):
            raise ValueError("Expected finite 3 x 3 camera matrix, positive focal lengths and zero skew.")
    except (ValueError, TypeError, OverflowError) as exc:
        result["error"] = error("INVALID_INTRINSICS", str(exc))
        return result
    try:
        points = np.asarray(corners, dtype=np.float64)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Expected four finite 2D corners.")
        edges = np.roll(points, -1, axis=0) - points
        turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
        if not np.all(turns > 1e-8):
            raise ValueError("Corners must be a nondegenerate convex TL, TR, BR, BL quadrilateral.")
    except (ValueError, TypeError, OverflowError) as exc:
        result["error"] = error("INVALID_CORNERS", str(exc))
        return result
    try:
        coefficients = None if distortion is None else np.asarray(distortion, dtype=np.float64).reshape(-1)
        if coefficients is not None:
            if coefficients.size == 0:
                coefficients = None  # Explicit pinhole model supplied by COLMAP.
            elif coefficients.size not in (4, 5, 8, 12, 14) or not np.isfinite(coefficients).all():
                raise ValueError("Distortion must be finite OpenCV coefficients of supported length.")
    except (ValueError, TypeError, OverflowError) as exc:
        result["error"] = error("INVALID_DISTORTION", str(exc))
        return result
    candidates = []
    for orientation, size_mm, world_corners in _A4_POSE_HYPOTHESES:
        diagnostic, candidate = _solve_pose_hypothesis(
            orientation,
            size_mm,
            world_corners,
            points,
            matrix,
            coefficients,
            float(max_rms_px),
        )
        result["orientation_hypotheses"].append(diagnostic)
        if candidate is not None:
            candidates.append((candidate["rms"], orientation, size_mm, world_corners, candidate))
    if not candidates:
        result["error"] = error("INVALID_CAMERA_POSE", "No finite proper rotation with all A4 corners at positive depth was found.")
        return result
    _, orientation, size_mm, world_corners, selected = min(candidates, key=lambda candidate: candidate[0])
    for diagnostic in result["orientation_hypotheses"]:
        diagnostic["selected"] = diagnostic["paper_orientation"] == orientation
    rms = selected["rms"]
    maximum = selected["maximum"]
    rotation = selected["rotation"]
    translation = selected["translation"]
    center = selected["center"]
    depths = selected["depths"]
    result.update({
        "paper_orientation": orientation,
        "a4_size_mm": [size_mm[0], size_mm[1]],
        "world_corners_mm": world_corners.tolist(),
    })
    result.update({"reprojection_rms_px": rms, "reprojection_max_px": maximum, "reprojection_error_reason": None})
    if rms > max_rms_px:
        result["error"] = error("HIGH_REPROJECTION_ERROR", "A4 reprojection RMS exceeds the configured limit.", rms_px=rms, max_rms_px=float(max_rms_px))
        return result
    result.update({
        "status": "SUCCESS", "confidence": float(math.exp(-rms / max_rms_px)),
        "R": rotation.tolist(), "T": translation.tolist(), "camera_center": center.tolist(),
        "corner_depths_mm": depths.tolist(),
    })
    return result


def _solve_pose_hypothesis(
    orientation: str,
    size_mm: tuple[float, float],
    world_corners: np.ndarray,
    image_points: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray | None,
    max_rms_px: float,
) -> tuple[dict, dict | None]:
    diagnostic = {
        "status": "FAILURE",
        "confidence": 0.0,
        "error": None,
        "paper_orientation": orientation,
        "a4_size_mm": [size_mm[0], size_mm[1]],
        "a4_dimension_unit": "mm",
        "world_corners_mm": world_corners.tolist(),
        "candidate_count": 0,
        "physically_valid": False,
        "reprojection_rms_px": None,
        "reprojection_max_px": None,
        "reprojection_error_unit": "pixel",
        "selected": False,
    }
    candidates = []
    try:
        solutions = cv2.solvePnPGeneric(
            world_corners,
            image_points,
            intrinsics,
            distortion,
            flags=cv2.SOLVEPNP_IPPE,
        )
        for rotation_vector, translation_vector in zip(solutions[1], solutions[2]):
            if not np.isfinite(rotation_vector).all() or not np.isfinite(translation_vector).all():
                continue
            rotation_vector, translation_vector = cv2.solvePnPRefineLM(
                world_corners,
                image_points,
                intrinsics,
                distortion,
                rotation_vector.copy(),
                translation_vector.copy(),
            )
            rotation, _ = cv2.Rodrigues(rotation_vector)
            translation = translation_vector.reshape(3)
            depths = (world_corners @ rotation.T + translation)[:, 2]
            center = -rotation.T @ translation
            if (
                not np.isfinite(rotation).all()
                or not np.isfinite(translation).all()
                or not np.isfinite(center).all()
                or not np.isfinite(depths).all()
                or not np.all(depths > 0)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            ):
                continue
            projected, _ = cv2.projectPoints(
                world_corners,
                rotation_vector,
                translation_vector,
                intrinsics,
                distortion,
            )
            residual = np.linalg.norm(projected.reshape(4, 2) - image_points, axis=1)
            rms = float(np.sqrt(np.mean(residual**2)))
            if math.isfinite(rms):
                candidates.append(
                    {
                        "rms": rms,
                        "maximum": float(residual.max()),
                        "rotation": rotation,
                        "translation": translation,
                        "center": center,
                        "depths": depths,
                    }
                )
    except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
        diagnostic["error"] = error(
            "INVALID_CAMERA_POSE",
            "A4 pose hypothesis solver failed.",
            reason=str(exc),
        )
        return diagnostic, None
    diagnostic["candidate_count"] = len(candidates)
    if not candidates:
        diagnostic["error"] = error(
            "INVALID_CAMERA_POSE",
            "No finite proper rotation with all A4 corners at positive depth was found for this orientation.",
        )
        return diagnostic, None
    best = min(candidates, key=lambda candidate: candidate["rms"])
    diagnostic.update(
        {
            "physically_valid": True,
            "reprojection_rms_px": best["rms"],
            "reprojection_max_px": best["maximum"],
        }
    )
    if best["rms"] > max_rms_px:
        diagnostic["error"] = error(
            "HIGH_REPROJECTION_ERROR",
            "A4 pose hypothesis reprojection RMS exceeds the configured limit.",
            rms_px=best["rms"],
            max_rms_px=max_rms_px,
        )
    else:
        diagnostic.update(
            {
                "status": "SUCCESS",
                "confidence": float(math.exp(-best["rms"] / max_rms_px)),
                "error": None,
            }
        )
    return diagnostic, best
