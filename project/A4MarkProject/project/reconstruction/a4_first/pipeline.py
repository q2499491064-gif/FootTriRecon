"""A4-first independent cameras in one shared metric paper world."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from experiments.phase5_non_metric_reconstruction.non_metric_camera import (
    METRIC_MEASUREMENTS,
    NATIVE_UNIT,
    REQUIRED_VIEWS,
    SCALE_STATUS,
    decode_toc_correspondences,
    load_find_template_bounds,
    sha256,
)
from .geometry import focus_resize_pad_transform, transform_points


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _symmetric_epipolar_error(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
    first_pixels: np.ndarray,
    second_pixels: np.ndarray,
) -> float:
    first_rotation, first_translation, first_intrinsic = first
    second_rotation, second_translation, second_intrinsic = second
    relative_rotation = second_rotation @ first_rotation.T
    relative_translation = second_translation - relative_rotation @ first_translation
    x, y, z = relative_translation
    cross_product = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64
    )
    fundamental = (
        np.linalg.inv(second_intrinsic).T
        @ cross_product
        @ relative_rotation
        @ np.linalg.inv(first_intrinsic)
    )
    first_h = np.column_stack((first_pixels, np.ones(len(first_pixels))))
    second_h = np.column_stack((second_pixels, np.ones(len(second_pixels))))
    second_lines = first_h @ fundamental.T
    first_lines = second_h @ fundamental
    numerator = np.abs(np.sum(second_h * second_lines, axis=1))
    first_denominator = np.linalg.norm(first_lines[:, :2], axis=1)
    second_denominator = np.linalg.norm(second_lines[:, :2], axis=1)
    valid = (first_denominator > 1e-9) & (second_denominator > 1e-9)
    if not np.any(valid):
        return float("inf")
    errors = 0.5 * numerator[valid] * (
        1.0 / first_denominator[valid] + 1.0 / second_denominator[valid]
    )
    return float(np.median(errors))


def _pose_candidates(
    corners_px: np.ndarray,
    intrinsic: np.ndarray,
    a4_confidence: float,
) -> list[dict[str, object]]:
    """Enumerate the unmarked rectangle's discrete cyclic identities."""

    board = np.array(
        [
            [-105.0, -148.5, 0.0],
            [105.0, -148.5, 0.0],
            [105.0, 148.5, 0.0],
            [-105.0, 148.5, 0.0],
        ],
        dtype=np.float64,
    ) / 297.0
    candidates = []
    for reversed_order in (False, True):
        base = corners_px[::-1] if reversed_order else corners_px
        for shift in range(4):
            pixels = np.roll(base, shift, axis=0)
            ok, rotation_vector, translation_vector = cv2.solvePnP(
                board,
                pixels,
                intrinsic,
                None,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue
            rotation = cv2.Rodrigues(rotation_vector)[0]
            translation = translation_vector.reshape(3)
            projected = cv2.projectPoints(
                board, rotation_vector, translation_vector, intrinsic, None
            )[0].reshape(-1, 2)
            errors = np.linalg.norm(projected - pixels, axis=1)
            depths = (rotation @ board.T + translation[:, None])[2]
            camera_center = -rotation.T @ translation
            determinant = float(np.linalg.det(rotation))
            rms = float(np.sqrt(np.mean(errors * errors)))
            if (
                rms > 3.0
                or float(np.max(errors)) > 6.0
                or np.any(depths <= 0.0)
                or camera_center[2] <= 0.0
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
                or abs(determinant - 1.0) > 1e-5
            ):
                continue
            distance_mm = float(np.linalg.norm(camera_center) * 297.0)
            if not 80.0 <= distance_mm <= 4000.0:
                continue
            confidence = float(
                np.clip(a4_confidence * math.exp(-rms / 3.0), 0.0, 1.0)
            )
            candidates.append(
                {
                    "rotation": rotation,
                    "translation": translation,
                    "camera_center": camera_center,
                    "intrinsic": intrinsic,
                    "pixels": pixels,
                    "projected": projected,
                    "reprojection_rms_px": rms,
                    "max_reprojection_error_px": float(np.max(errors)),
                    "reversed": reversed_order,
                    "shift": shift,
                    "camera_confidence": confidence,
                    "distance_mm": distance_mm,
                }
            )
    return candidates


def _match_toc_pixels(
    decoded: Mapping[str, tuple[np.ndarray, np.ndarray, tuple[int, int], dict[str, object]]]
) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], float]:
    stacked = np.vstack([decoded[view][0] for view in REQUIRED_VIEWS])
    radius = 0.015 * float(np.linalg.norm(np.ptp(stacked, axis=0)))
    matches = {}
    for first_index, first in enumerate(REQUIRED_VIEWS):
        for second in REQUIRED_VIEWS[first_index + 1 :]:
            first_objects, first_pixels = decoded[first][:2]
            second_objects, second_pixels = decoded[second][:2]
            distances, indices = cKDTree(second_objects).query(first_objects)
            keep = distances <= radius
            if int(np.sum(keep)) < 100:
                raise ValueError(
                    f"MULTIVIEW_CAMERA_UNOBSERVABLE: fewer than 100 matched TOCs for {first}+{second}"
                )
            matches[(first, second)] = (
                first_pixels[keep],
                second_pixels[indices[keep]],
            )
    return matches, radius


def _select_common_corner_identity(
    candidates: Mapping[str, list[dict[str, object]]],
    matches: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    ranked = []
    for combination in itertools.product(*(candidates[view] for view in REQUIRED_VIEWS)):
        by_view = dict(zip(REQUIRED_VIEWS, combination))
        pair_errors = {}
        for pair, pixels in matches.items():
            first = by_view[pair[0]]
            second = by_view[pair[1]]
            pair_errors["+".join(pair)] = _symmetric_epipolar_error(
                (
                    first["rotation"],  # type: ignore[arg-type]
                    first["translation"],  # type: ignore[arg-type]
                    first["intrinsic"],  # type: ignore[arg-type]
                ),
                (
                    second["rotation"],  # type: ignore[arg-type]
                    second["translation"],  # type: ignore[arg-type]
                    second["intrinsic"],  # type: ignore[arg-type]
                ),
                *pixels,
            )
        total = float(sum(pair_errors.values()))
        ranked.append((total, pair_errors, by_view))
    ranked.sort(key=lambda value: value[0])
    if not ranked or not np.isfinite(ranked[0][0]):
        raise ValueError("CAMERA_UNOBSERVABLE: no finite A4 corner identity")
    total, pair_errors, selected = ranked[0]
    second_best = float(ranked[1][0]) if len(ranked) > 1 else None
    if total > 60.0:
        raise ValueError(
            f"MULTIVIEW_FIT_FAILED: total median epipolar error {total:.3f}px"
        )
    return selected, {
        "method": "minimum_total_median_symmetric_toc_epipolar_error",
        "total_pair_median_epipolar_error_px": total,
        "second_best_total_px": second_best,
        "pair_median_epipolar_error_px": pair_errors,
    }


def _camera_overlay(
    rgb_path: Path, observed: np.ndarray, projected: np.ndarray, destination: Path
) -> None:
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode FOCUS RGB for camera overlay: {rgb_path}")
    cv2.polylines(
        image, [np.rint(observed).astype(np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA
    )
    cv2.polylines(
        image, [np.rint(projected).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA
    )
    for point in observed:
        cv2.circle(image, tuple(np.rint(point).astype(int)), 4, (0, 220, 0), -1)
    for point in projected:
        cv2.drawMarker(
            image,
            tuple(np.rint(point).astype(int)),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            9,
            1,
            cv2.LINE_AA,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise RuntimeError("Cannot write camera reprojection overlay")


def build_a4_first_cameras(
    prediction_dir: Path,
    checkpoint_path: Path,
    geometry_manifest_path: Path,
) -> dict[str, object]:
    """Build three independent cameras in one A4-derived common world."""

    prediction_root = Path(prediction_dir).resolve()
    geometry_path = Path(geometry_manifest_path).resolve()
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    if geometry.get("status") != "PASS" or set(geometry.get("views", {})) != set(
        REQUIRED_VIEWS
    ):
        raise ValueError("A4_DETECTION_FAILED: complete three-view geometry required")
    template_min, template_max = load_find_template_bounds(checkpoint_path)
    decoded = {}
    focus_geometry = {}
    camera_candidates = {}
    for view in REQUIRED_VIEWS:
        view_dir = prediction_root / view
        toc_path = view_dir / "toc.png"
        mask_path = view_dir / "mask.png"
        rgb_path = view_dir / "rgb.png"
        object_points, image_points, correspondence = decode_toc_correspondences(
            toc_path, mask_path, template_min, template_max, max_points=4000
        )
        image_size = correspondence["image_size_wh"]
        assert isinstance(image_size, list)
        size_wh = (int(image_size[0]), int(image_size[1]))
        with Image.open(rgb_path) as image:
            if image.size != size_wh:
                raise ValueError("FOCUS RGB/TOC coordinate frames differ")
        record = geometry["views"][view]
        source_size = tuple(map(int, record["image_size_wh"]))
        transform, transform_record = focus_resize_pad_transform(source_size, size_wh)
        oriented_corners = np.asarray(record["corners_px"], dtype=np.float64)
        corners = transform_points(oriented_corners, transform)
        scale_x, scale_y = transform_record["scale_xy"]
        focal = float(record["focal_prior"]["focal_px"]) * math.sqrt(
            float(scale_x) * float(scale_y)
        )
        width, height = size_wh
        intrinsic = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        fov_x = math.degrees(2.0 * math.atan(width / (2.0 * focal)))
        fov_y = math.degrees(2.0 * math.atan(height / (2.0 * focal)))
        if not (10.0 <= min(fov_x, fov_y) and max(fov_x, fov_y) <= 140.0):
            raise ValueError(f"CAMERA_PRIOR_VIOLATION: {view} FOV is implausible")
        candidates = _pose_candidates(corners, intrinsic, float(record["confidence"]))
        if not candidates:
            raise ValueError(f"CAMERA_UNOBSERVABLE: no physical A4 pose for {view}")
        camera_candidates[view] = candidates
        decoded[view] = (object_points, image_points, size_wh, correspondence)
        focus_geometry[view] = {
            "corners_px": corners.tolist(),
            "focal_px": focal,
            "K": intrinsic.tolist(),
            "fov_xy_deg": [fov_x, fov_y],
            "oriented_to_processing": transform_record,
            "a4_confidence": float(record["confidence"]),
            "focal_observability": float(
                record["focal_prior"]["focal_observability"]
            ),
            "focal_selection": record["focal_prior"]["focal_selection"],
        }

    matches, match_radius = _match_toc_pixels(decoded)
    selected, identity = _select_common_corner_identity(camera_candidates, matches)
    diagnostic_root = geometry_path.parent.parent / "camera_diagnostics"
    views = {}
    images = []
    for image_id, view in enumerate(REQUIRED_VIEWS, 1):
        chosen = selected[view]
        intrinsic = np.asarray(chosen["intrinsic"])
        rotation = np.asarray(chosen["rotation"])
        translation = np.asarray(chosen["translation"])
        centre = np.asarray(chosen["camera_center"])
        size_wh = decoded[view][2]
        focal = float(intrinsic[0, 0])
        per_view = {
            "width": size_wh[0],
            "height": size_wh[1],
            "f": focal,
            "fx": focal,
            "fy": focal,
            "cx": float(intrinsic[0, 2]),
            "cy": float(intrinsic[1, 2]),
            "K": intrinsic.tolist(),
            "rotation": rotation.tolist(),
            "translation": translation.tolist(),
            "camera_center": centre.tolist(),
            "t_mm": (translation * 297.0).tolist(),
            "camera_center_mm": (centre * 297.0).tolist(),
            "a4_reprojection_rms_px": float(chosen["reprojection_rms_px"]),
            "a4_max_reprojection_error_px": float(
                chosen["max_reprojection_error_px"]
            ),
            "a4_confidence": focus_geometry[view]["a4_confidence"],
            "camera_confidence": chosen["camera_confidence"],
            "focal_observability": focus_geometry[view]["focal_observability"],
            "focal_selection": focus_geometry[view]["focal_selection"],
            "fov_xy_deg": focus_geometry[view]["fov_xy_deg"],
            "corner_identity": {
                "reversed": bool(chosen["reversed"]),
                "cyclic_shift": int(chosen["shift"]),
            },
            "pose_source": "blank_a4_independent_intrinsic_common_metric_plane",
            "intrinsic_constraint": "per_view_fx_equals_fy_centered_principal_point",
            "unit": NATIVE_UNIT,
        }
        views[view] = {
            "image_id": image_id,
            "pth": f"{view}.png",
            **per_view,
            "correspondence": decoded[view][3],
            "toc_sha256": sha256(prediction_root / view / "toc.png"),
            "mask_sha256": sha256(prediction_root / view / "mask.png"),
        }
        images.append(views[view])
        focus_axes = np.diag([-1.0, -1.0, 1.0])
        payload = {
            "width": size_wh[0],
            "height": size_wh[1],
            "f": focal,
            "cx": float(intrinsic[0, 2]),
            "cy": float(intrinsic[1, 2]),
            "k": 0.0,
            "R": (focus_axes @ rotation).tolist(),
            "T": (focus_axes @ translation).tolist(),
            "C": centre.tolist(),
            "camera_source": per_view["pose_source"],
            "camera_convention": "focus_pytorch3d_xy_flip_v1",
            "unit": NATIVE_UNIT,
            "SCALE_STATUS": "AVAILABLE_FROM_A4",
            "METRIC_MEASUREMENTS": "ENABLED_AFTER_FIND",
        }
        _write_json(prediction_root / view / "colmap.json", payload)
        view_diagnostics = {
            **per_view,
            "metric_world": "multiply translation and camera center by 297 for mm",
            "ground_truth_used": False,
        }
        _write_json(diagnostic_root / view / "camera_diagnostics.json", view_diagnostics)
        _camera_overlay(
            prediction_root / view / "rgb.png",
            np.asarray(chosen["pixels"]),
            np.asarray(chosen["projected"]),
            diagnostic_root / view / "camera_reprojection_overlay.png",
        )

    focal_values = {view: float(views[view]["f"]) for view in REQUIRED_VIEWS}
    result = {
        "schema_version": "a4-first-independent-camera-1",
        "status": "PASS",
        "provenance": "blank_a4_first_independent_camera_with_toc_corner_identity",
        "camera_model": "per_view_centered_square_pixel_pinhole",
        "intrinsics_shared_across_views": False,
        "focal_equality_loss": False,
        "world_frame": "a4_centered_long_edge_normalized",
        "focus_camera_convention": "focus_pytorch3d_xy_flip_v1",
        "camera_initialization": "A4_FIRST_INDEPENDENT_CAMERA",
        "a4_camera_anchor": {
            "status": "AVAILABLE",
            "board_long_side_native": 1.0,
            "absolute_metric_scale_consumed": True,
            "native_to_mm": 297.0,
            "identity_selection": identity,
            "matched_toc_radius_native": match_radius,
        },
        "metric_scale": {
            "status": "AVAILABLE",
            "source": "blank_A4_210x297_mm",
            "native_to_mm": 297.0,
            "ground_truth_used": False,
        },
        "focal_px_by_view": focal_values,
        "a4_geometry_manifest": str(geometry_path),
        "focus_geometry": focus_geometry,
        "unit": NATIVE_UNIT,
        "template_bounds": {"min": template_min.tolist(), "max": template_max.tolist()},
        "views": views,
        "images": images,
        "SCALE_STATUS": "AVAILABLE_FROM_A4",
        "METRIC_MEASUREMENTS": "ENABLED_AFTER_FIND",
    }
    _write_json(prediction_root / "colmap.json", result)
    return result
