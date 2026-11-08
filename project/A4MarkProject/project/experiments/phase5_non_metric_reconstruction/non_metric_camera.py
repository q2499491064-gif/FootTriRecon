"""Arbitrary-scale camera recovery from unchanged FOCUS TOC predictions."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


REQUIRED_VIEWS = ("top", "medial", "lateral")
# FOCUS works in a padded 480 x 640 frame.  Cropped/portrait phone captures can
# legitimately have focal lengths well above the frame width, especially when
# TOC is close to weak perspective.  This is a search domain, not an acceptance
# threshold: the existing inlier, reprojection and cheirality gates still apply.
FOCAL_CANDIDATES = tuple(range(100, 5001, 50))
SCALE_STATUS = "UNAVAILABLE"
METRIC_MEASUREMENTS = "DISABLED"
NATIVE_UNIT = "native_find_arbitrary"


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one evidence file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def orient_portrait_views(
    source_rgb_dir: Path, destination_rgb_dir: Path
) -> dict[str, object]:
    """Create portrait PNG derivatives without changing source JPEGs.

    The official FOCUS preprocessor emits a 480 x 640 portrait canvas.  A
    portrait source therefore uses 640 active pixels on its long side, whereas
    a landscape source uses only 480.  Rotating an already portrait capture was
    discarding 25% of its usable long-axis resolution and made mixed-orientation
    subjects internally inconsistent.
    """

    source_root = Path(source_rgb_dir).resolve()
    destination_root = Path(destination_rgb_dir).resolve()
    if not source_root.is_dir():
        raise ValueError(f"Source RGB directory does not exist: {source_root}")
    if destination_root.exists():
        raise ValueError(
            f"Derived orientation directory must not already exist: {destination_root}"
        )
    destination_root.mkdir(parents=True)

    views: dict[str, object] = {}
    for view in REQUIRED_VIEWS:
        source = source_root / f"{view}.jpg"
        if not source.is_file():
            raise ValueError(f"Missing frozen source view: {source.name}")
        try:
            with Image.open(source) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except (OSError, UnidentifiedImageError) as error:
            raise ValueError(f"Cannot decode frozen source view {source.name}: {error}") from error
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Frozen source view is not RGB: {source}")

        source_height, source_width = rgb.shape[:2]
        rotate = source_width > source_height
        oriented = np.ascontiguousarray(np.rot90(rgb, k=-1) if rotate else rgb)
        destination = destination_root / f"{view}.png"
        Image.fromarray(oriented, mode="RGB").save(destination, compress_level=1)
        transform = (
            [[0.0, -1.0, float(source_height - 1)],
             [1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0]]
            if rotate else np.eye(3).tolist()
        )
        views[view] = {
            "source_path": str(source),
            "derived_path": str(destination),
            "source_sha256": sha256(source),
            "derived_sha256": sha256(destination),
            "source_size_wh": [source_width, source_height],
            "derived_size_wh": [int(oriented.shape[1]), int(oriented.shape[0])],
            "operation": "rotate_90_clockwise" if rotate else "identity",
            "source_to_oriented": transform,
        }
    return {
        "schema_version": "phase5-non-metric-orientation-1",
        "operation": "normalize_portrait_lossless_png",
        "source_files_modified": False,
        "views": views,
    }


# Compatibility name retained for callers from the original Phase 5 API.  The
# operation is now conditional; the manifest records the exact per-view map.
rotate_clockwise_views = orient_portrait_views


def load_find_template_bounds(checkpoint_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load native template bounds from the configured frozen FIND checkpoint."""

    import torch

    checkpoint_file = Path(checkpoint_path).resolve()
    if not checkpoint_file.is_file():
        raise ValueError(f"FIND checkpoint does not exist: {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("FIND checkpoint must contain a mapping")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, Mapping) or "template_verts" not in state_dict:
        raise ValueError("FIND checkpoint is missing state_dict.template_verts")
    raw_vertices = state_dict["template_verts"]
    if hasattr(raw_vertices, "detach"):
        raw_vertices = raw_vertices.detach().cpu().numpy()
    vertices = np.asarray(raw_vertices, dtype=np.float64)
    if vertices.ndim < 2 or vertices.shape[-1] != 3:
        raise ValueError("FIND template vertices must have shape [..., N, 3]")
    vertices = vertices.reshape(-1, 3)
    if len(vertices) == 0 or not np.isfinite(vertices).all():
        raise ValueError("FIND template vertices must contain finite 3D points")
    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    if np.any(maximum <= minimum):
        raise ValueError("FIND template bounds must span all three coordinates")
    return minimum, maximum


def decode_toc_correspondences(
    toc_path: Path,
    mask_path: Path,
    template_min: np.ndarray,
    template_max: np.ndarray,
    *,
    max_points: int = 4000,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Decode audited RGB TOC values into native FIND object/image points."""

    if type(max_points) is not int or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    minimum = np.asarray(template_min, dtype=np.float64)
    maximum = np.asarray(template_max, dtype=np.float64)
    if (
        minimum.shape != (3,)
        or maximum.shape != (3,)
        or not np.isfinite(minimum).all()
        or not np.isfinite(maximum).all()
        or np.any(maximum <= minimum)
    ):
        raise ValueError("FIND template bounds must be finite increasing 3-vectors")
    try:
        with Image.open(toc_path) as toc_image:
            toc = np.asarray(toc_image.convert("RGB"), dtype=np.float64)
        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image.convert("L"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Cannot decode TOC prediction evidence: {error}") from error
    if toc.shape[:2] != mask.shape:
        raise ValueError("TOC and mask dimensions differ")

    foreground = mask > 0
    y_coordinates, x_coordinates = np.nonzero(foreground)
    foreground_count = int(len(x_coordinates))
    if foreground_count == 0:
        raise ValueError("TOC mask contains no foreground correspondences")
    sampled_count = min(foreground_count, max_points)
    selection = np.linspace(
        0, foreground_count - 1, sampled_count, dtype=np.int64
    )
    rgb = toc[y_coordinates[selection], x_coordinates[selection]] / 255.0
    object_points = rgb * (maximum - minimum) + minimum
    image_points = np.column_stack(
        (x_coordinates[selection], y_coordinates[selection])
    ).astype(np.float64)
    if not np.isfinite(object_points).all():
        raise ValueError("Decoded TOC correspondences are not finite")
    height, width = mask.shape
    evidence: dict[str, object] = {
        "toc_path": str(Path(toc_path).resolve()),
        "mask_path": str(Path(mask_path).resolve()),
        "image_size_wh": [width, height],
        "foreground_pixels": foreground_count,
        "foreground_fraction": float(foreground_count / (width * height)),
        "sampled_points": sampled_count,
        "sampling": "deterministic_row_major_stratified",
        "toc_channel_order": "RGB",
        "coordinate_unit": "native_find_arbitrary",
    }
    return object_points, image_points, evidence


def validate_camera_evidence(evidence: Mapping[str, object]) -> None:
    """Reject a PnP result unless every approved non-metric gate passes."""

    try:
        inlier_count = int(evidence["inlier_count"])
        inlier_fraction = float(evidence["inlier_fraction"])
        median_error = float(evidence["median_reprojection_error_px"])
        positive_depth = float(evidence["positive_depth_fraction"])
        rotation = np.asarray(evidence["rotation"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("TOC-PnP camera evidence is incomplete") from error
    scalars = (inlier_fraction, median_error, positive_depth)
    if inlier_count < 100:
        raise ValueError("TOC-PnP requires at least 100 inliers")
    if not all(math.isfinite(value) for value in scalars):
        raise ValueError("TOC-PnP camera statistics must be finite")
    if inlier_fraction < 0.50:
        raise ValueError("TOC-PnP inlier fraction is below 0.50")
    if median_error > 8.0:
        raise ValueError("TOC-PnP median reprojection error exceeds 8 pixels")
    if positive_depth < 0.95:
        raise ValueError("TOC-PnP positive depth fraction is below 0.95")
    if (
        rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-5)
    ):
        raise ValueError("TOC-PnP camera must have a finite proper rotation")


def solve_view_camera(
    object_points: np.ndarray,
    image_points: np.ndarray,
    image_size_wh: tuple[int, int],
) -> dict[str, object]:
    """Recover one centered square-pixel arbitrary-scale camera by focal search."""

    objects = np.asarray(object_points, dtype=np.float64)
    pixels = np.asarray(image_points, dtype=np.float64)
    if (
        objects.ndim != 2
        or objects.shape[1:] != (3,)
        or pixels.shape != (len(objects), 2)
        or len(objects) < 100
        or not np.isfinite(objects).all()
        or not np.isfinite(pixels).all()
    ):
        raise ValueError("TOC-PnP requires at least 100 finite 3D/2D correspondences")
    if (
        not isinstance(image_size_wh, tuple)
        or len(image_size_wh) != 2
        or any(type(value) is not int or value <= 0 for value in image_size_wh)
    ):
        raise ValueError("TOC-PnP image_size_wh must contain two positive integers")
    width, height = image_size_wh
    distortion = np.zeros((4, 1), dtype=np.float64)
    viable: list[
        tuple[
            float,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ] = []
    search_results: list[dict[str, object]] = []
    for focal in FOCAL_CANDIDATES:
        intrinsic = np.array(
            [
                [float(focal), 0.0, width / 2.0],
                [0.0, float(focal), height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cv2.setRNGSeed(20260914)
        ok, rotation_vector, translation_vector, raw_inliers = cv2.solvePnPRansac(
            objects,
            pixels,
            intrinsic,
            distortion,
            iterationsCount=500,
            reprojectionError=8.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or raw_inliers is None:
            search_results.append({"f": focal, "status": "PNP_FAILED"})
            continue
        indices = np.asarray(raw_inliers, dtype=np.int64).reshape(-1)
        projected, _ = cv2.projectPoints(
            objects[indices],
            rotation_vector,
            translation_vector,
            intrinsic,
            distortion,
        )
        errors = np.linalg.norm(
            projected.reshape(-1, 2) - pixels[indices], axis=1
        )
        inlier_count = int(len(indices))
        inlier_fraction = float(inlier_count / len(objects))
        median_error = float(np.median(errors))
        eligible = (
            inlier_count >= 100
            and inlier_fraction >= 0.50
            and median_error <= 8.0
        )
        search_results.append(
            {
                "f": focal,
                "status": "ELIGIBLE" if eligible else "REJECTED",
                "inlier_count": inlier_count,
                "inlier_fraction": inlier_fraction,
                "median_reprojection_error_px": median_error,
            }
        )
        if eligible:
            viable.append(
                (
                    median_error,
                    -inlier_count,
                    focal,
                    intrinsic,
                    rotation_vector,
                    translation_vector,
                    indices,
                )
            )
    if not viable:
        raise ValueError("TOC-PnP has no candidate meeting inlier gates")

    (
        _,
        _,
        focal,
        intrinsic,
        rotation_vector,
        translation_vector,
        indices,
    ) = min(viable, key=lambda candidate: candidate[:3])
    if focal in {FOCAL_CANDIDATES[0], FOCAL_CANDIDATES[-1]}:
        raise ValueError("TOC-PnP optimum lies on focal boundary")
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        objects[indices],
        pixels[indices],
        intrinsic,
        distortion,
        rotation_vector,
        translation_vector,
    )
    projected, _ = cv2.projectPoints(
        objects[indices],
        rotation_vector,
        translation_vector,
        intrinsic,
        distortion,
    )
    errors = np.linalg.norm(projected.reshape(-1, 2) - pixels[indices], axis=1)
    rotation, _ = cv2.Rodrigues(rotation_vector)
    translation = translation_vector.reshape(3)
    depths = (rotation @ objects[indices].T + translation[:, None])[2]
    evidence: dict[str, object] = {
        "status": "PASS",
        "f": float(focal),
        "cx": width / 2.0,
        "cy": height / 2.0,
        "width": width,
        "height": height,
        "inlier_count": int(len(indices)),
        "inlier_fraction": float(len(indices) / len(objects)),
        "median_reprojection_error_px": float(np.median(errors)),
        "p95_reprojection_error_px": float(np.percentile(errors, 95)),
        "positive_depth_fraction": float(np.mean(depths > 0.0)),
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        "camera_center": (-rotation.T @ translation).tolist(),
        "focal_search": search_results,
        "focal_selection": "lowest_eligible_median_then_highest_inlier_count",
        "unit": NATIVE_UNIT,
    }
    validate_camera_evidence(evidence)
    return evidence


def _active_long_side(rgb_path: Path, image_size_wh: tuple[int, int]) -> int:
    """Return the non-padding long side in a FOCUS 480 x 640 RGB frame."""
    path = Path(rgb_path)
    if not path.is_file():
        return max(image_size_wh)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.shape[:2] != (image_size_wh[1], image_size_wh[0]):
        raise ValueError("FOCUS RGB and TOC dimensions differ")
    occupied = np.any(rgb > 0, axis=2)
    rows, columns = np.nonzero(occupied)
    if not len(rows):
        return max(image_size_wh)
    return int(max(columns.max() - columns.min() + 1, rows.max() - rows.min() + 1))


def _focal_from_quadrilateral(
    corners: np.ndarray,
    image_size_wh: tuple[int, int],
) -> dict[str, object] | None:
    """Estimate centered square-pixel focal length from A4 orthogonality."""
    points = np.asarray(corners, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("A4 quadrilateral requires four finite pixel corners")
    width, height = image_size_wh
    source_shapes = ((210.0, 297.0), (297.0, 210.0))
    estimates = []
    for paper_width, paper_height in source_shapes:
        source = np.array(
            [[0.0, 0.0], [paper_width, 0.0],
             [paper_width, paper_height], [0.0, paper_height]],
            dtype=np.float64,
        )
        homography = cv2.findHomography(source, points, method=0)[0]
        if homography is None or not np.isfinite(homography).all():
            continue
        first, second = homography[:, 0], homography[:, 1]
        ax = first[0] - width / 2.0 * first[2]
        ay = first[1] - height / 2.0 * first[2]
        bx = second[0] - width / 2.0 * second[2]
        by = second[1] - height / 2.0 * second[2]
        candidates = []
        product = first[2] * second[2]
        if abs(product) > 1e-12:
            focal_squared = -(ax * bx + ay * by) / product
            if focal_squared > 0:
                candidates.append(float(np.sqrt(focal_squared)))
        denominator = first[2] ** 2 - second[2] ** 2
        if abs(denominator) > 1e-12:
            focal_squared = -(
                ax * ax + ay * ay - bx * bx - by * by
            ) / denominator
            if focal_squared > 0:
                candidates.append(float(np.sqrt(focal_squared)))
        candidates = [
            value
            for value in candidates
            if FOCAL_CANDIDATES[0] <= value <= FOCAL_CANDIDATES[-1]
        ]
        if len(candidates) != 2:
            continue
        disagreement = abs(candidates[0] - candidates[1]) / np.mean(candidates)
        if disagreement <= 0.35:
            estimates.append(
                {
                    "paper_axes_mm": [paper_width, paper_height],
                    "constraint_focals_px": candidates,
                    "relative_disagreement": float(disagreement),
                    "focal_px": float(np.mean(candidates)),
                }
            )
    if not estimates:
        return None
    return min(estimates, key=lambda item: item["relative_disagreement"])


def estimate_a4_focal_prior(
    rgb_path: Path,
    mask_path: Path,
    image_size_wh: tuple[int, int],
    active_long_side: int,
) -> dict[str, object]:
    """Find a low-texture neutral paper component and its focal constraint."""
    if not Path(rgb_path).is_file() or not Path(mask_path).is_file():
        return {"status": "UNAVAILABLE", "reason": "A4_PRIOR_INPUT_MISSING"}
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as image:
        foot = np.asarray(image.convert("L"), dtype=np.uint8) > 0
    if rgb.shape[:2] != foot.shape or rgb.shape[:2] != (
        image_size_wh[1], image_size_wh[0]
    ):
        raise ValueError("A4 focal prior inputs must share the FOCUS pixel frame")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (7, 7))
    deviation = np.sqrt(
        np.maximum(0.0, cv2.boxFilter(gray * gray, -1, (7, 7)) - mean * mean)
    )
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    neutral = np.linalg.norm(lab[:, :, 1:] - np.array([130.0, 125.0]), axis=2) < 18.0
    # The FOCUS foreground mask describes the fitted foot, not necessarily the
    # complete shank that remains visible in the padded RGB frame.  Warm skin
    # just outside that mask used to satisfy the broad Lab-neutral test and
    # could connect the paper component all the way to the image boundary.  A
    # direct RGB-chroma and Lab-b guard keeps shaded white paper while
    # rejecting that unmodelled skin.  This is an appearance-only detector
    # guard; it neither changes a camera/metric acceptance threshold nor uses
    # a subject measurement.
    rgb_chroma = rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32)
    paper_colour = (rgb_chroma < 30.0) & (lab[:, :, 2] <= 136.0)
    blocked = cv2.dilate(foot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    paper_like = (
        (lab[:, :, 0] > 95.0)
        & neutral
        & paper_colour
        & (deviation < 12.0)
        & ~blocked
    )
    paper_like = cv2.morphologyEx(
        paper_like.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    paper_like = cv2.morphologyEx(
        paper_like, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(paper_like)
    near_foot = cv2.dilate(foot.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    components = []
    for label in range(1, count):
        area = int(statistics[label, cv2.CC_STAT_AREA])
        if area < 500:
            continue
        overlap = int(np.sum((labels == label) & near_foot))
        components.append((overlap + area * 0.01, area, label))
    if not components:
        return {"status": "UNAVAILABLE", "reason": "NO_PAPER_COMPONENT"}
    _, area, label = max(components)
    component = (labels == label).astype(np.uint8)
    contours, _ = cv2.findContours(
        component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    corners = None
    for fraction in np.linspace(0.005, 0.1, 96):
        approximation = cv2.approxPolyDP(hull, fraction * perimeter, True)
        if len(approximation) == 4:
            corners = approximation[:, 0, :].astype(np.float64)
            break
        if len(approximation) < 4:
            break
    if corners is None:
        return {
            "status": "UNAVAILABLE",
            "reason": "PAPER_COMPONENT_IS_NOT_QUADRILATERAL",
            "component_area_px": area,
        }
    image_area = image_size_wh[0] * image_size_wh[1]
    quadrilateral_area = abs(float(cv2.contourArea(corners.astype(np.float32))))
    if not 0.04 <= quadrilateral_area / image_area <= 0.75:
        return {
            "status": "UNAVAILABLE",
            "reason": "PAPER_QUADRILATERAL_AREA_IMPLAUSIBLE",
            "component_area_px": area,
            "corners_px": corners.tolist(),
        }
    focal = _focal_from_quadrilateral(corners, image_size_wh)
    if focal is None:
        return {
            "status": "UNAVAILABLE",
            "reason": "A4_HOMOGRAPHY_FOCAL_INCONSISTENT",
            "component_area_px": area,
            "corners_px": corners.tolist(),
        }
    focal.update(
        status="AVAILABLE",
        component_area_px=area,
        corners_px=corners.tolist(),
        active_long_side_px=active_long_side,
        normalized_f_640=float(focal["focal_px"] * 640.0 / active_long_side),
    )
    return focal


def consensus_a4_focal_prior(priors: Mapping[str, Mapping[str, object]]) -> dict[str, object] | None:
    """Jointly combine compatible A4 orthogonality constraints.

    A quadrilateral supplies two independent zero-skew/square-pixel focal
    constraints.  Averaging those two values per image and then comparing only
    the per-view means throws away useful shared-A4 evidence and is especially
    unstable for weak-perspective views.  Keep the original per-view quality
    gate, but estimate one subject focal from all surviving constraints in log
    space.  The cross-view gate is still fail-closed: a pair whose mean focals
    differ by more than 25% in log space is rejected.
    """
    available=[]
    for view in REQUIRED_VIEWS:
        value=priors.get(view,{})
        if (value.get("status")=="AVAILABLE"
                and float(value.get("relative_disagreement",1.))<=.2):
            normalized=float(value["normalized_f_640"])
            active=float(value.get("active_long_side_px",640.0))
            raw=value.get("constraint_focals_px")
            constraints=(
                [float(item)*640.0/active for item in raw]
                if isinstance(raw,list) and len(raw)==2
                else [normalized]
            )
            if all(math.isfinite(item) and item>0.0 for item in constraints):
                available.append((view,normalized,constraints))
    if len(available)<2:
        return None
    view_focals=np.asarray([value for _,value,_ in available],dtype=float)
    log_view_focals=np.log(view_focals)
    maximum_pair_log_difference=float(np.ptp(log_view_focals))
    if maximum_pair_log_difference>.25:
        return None
    constraints=np.asarray(
        [item for _,_,values in available for item in values],dtype=float
    )
    log_constraints=np.log(constraints)
    log_median=float(np.median(log_constraints))
    log_residuals=log_constraints-log_median
    log_rms=float(np.sqrt(np.mean(log_residuals**2)))
    max_log_deviation=float(np.max(np.abs(log_residuals)))
    if log_rms>.15 or max_log_deviation>.25:
        return None
    median=(
        float(np.exp(log_median))
        if any(len(values)>1 for _,_,values in available)
        else float(np.median(view_focals))
    )
    relative_range=float((view_focals.max()-view_focals.min())/median)
    return {
        "status":"AVAILABLE",
        "normalized_f_640":median,
        "method":"joint_a4_orthogonality_log_median",
        "supporting_views":[view for view,_,_ in available],
        "per_view_normalized_f_640":{view:value for view,value,_ in available},
        "normalized_constraint_focals_640":constraints.tolist(),
        "relative_range":relative_range,
        "maximum_pair_log_difference":maximum_pair_log_difference,
        "constraint_log_rms":log_rms,
        "maximum_constraint_log_deviation":max_log_deviation,
    }


def _quad_edge_associations(
    segments: np.ndarray,
    corners: np.ndarray,
    threshold_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Associate finite visible fragments to the nearest compatible quad edge."""
    lines=np.asarray(segments,dtype=np.float64).reshape(-1,2,2)
    quad=np.asarray(corners,dtype=np.float64).reshape(4,2)
    edge_vectors=np.roll(quad,-1,axis=0)-quad
    edge_lengths=np.linalg.norm(edge_vectors,axis=1)
    edge_directions=edge_vectors/np.maximum(edge_lengths[:,None],1e-9)
    normals=np.stack([-edge_directions[:,1],edge_directions[:,0]],axis=1)
    line_directions=lines[:,1]-lines[:,0]
    line_directions/=np.maximum(np.linalg.norm(line_directions,axis=1)[:,None],1e-9)
    offsets=lines[:,None,:,:]-quad[None,:,None,:]
    along=np.sum(offsets*edge_directions[None,:,None,:],axis=-1)
    perpendicular=np.sum(offsets*normals[None,:,None,:],axis=-1)
    overrun=np.minimum(along,0.0)+np.maximum(
        along-edge_lengths[None,:,None],0.0
    )
    scores=np.sqrt(np.mean(perpendicular**2+overrun**2,axis=2))
    alignment=np.abs(line_directions@edge_directions.T)
    scores[alignment<math.cos(math.radians(12.0))]=1e9
    assignments=np.argmin(scores,axis=1)
    best=scores[np.arange(len(lines)),assignments]
    return best<threshold_px,assignments,best


def _repair_a4_quadrilateral_from_visible_edges(
    rgb_path: Path,
    mask_path: Path,
    prior: Mapping[str, object],
    normalized_focal_640: float,
    image_size_wh: tuple[int,int],
    active_long_side: int,
) -> dict[str, object] | None:
    """Recover one occluded paper corner from visible edges and shared focal.

    This is deliberately used only after two other A4 views have supplied a
    compatible shared focal and the original four-corner common-plane anchor
    has failed.  Three reliable corners initialize a calibrated P3P pose; the
    pose is then refined against finite, mask-filtered paper-edge fragments.
    No missing line is invented and no metric foot dimension is consumed.
    """
    original=np.asarray(prior.get("corners_px",[]),dtype=np.float64)
    if original.shape!=(4,2) or not np.isfinite(original).all():
        return None
    try:
        from reconstruction.partial_a4.detection import detect_partial_lines
        with Image.open(rgb_path) as image:
            rgb=np.asarray(image.convert("RGB"),dtype=np.uint8)
        with Image.open(mask_path) as image:
            mask=np.asarray(image.convert("L"),dtype=np.uint8)
        segments,_=detect_partial_lines(
            rgb,mask,min_length=10.0,max_segments=200,dilation=4
        )
    except (OSError,ValueError):
        return None
    if len(segments)<6:
        return None

    # Do not let the two FOCUS padding boundaries masquerade as long A4
    # edges.  Real content exists on both sides of a paper edge; padding is
    # exactly black on one side for almost its complete length.
    content=np.any(rgb>8,axis=2)
    height,width=content.shape
    kept=[]
    for line in segments:
        direction=line[1]-line[0]
        length=float(np.linalg.norm(direction))
        if length<1e-6:
            continue
        normal=np.array([-direction[1],direction[0]],dtype=np.float64)/length
        centres=line[0]+np.linspace(.1,.9,11)[:,None]*direction
        side_content=[]
        for sign in (-1.0,1.0):
            xy=np.rint(centres+sign*3.0*normal).astype(int)
            x=np.clip(xy[:,0],0,width-1)
            y=np.clip(xy[:,1],0,height-1)
            side_content.append(float(np.mean(content[y,x])))
        if min(side_content)>=.35:
            kept.append(line)
    segments=np.asarray(kept,dtype=np.float64).reshape(-1,2,2)
    if len(segments)<6:
        return None

    focal=float(normalized_focal_640)*float(active_long_side)/640.0
    intrinsic=np.array(
        [[focal,0.0,image_size_wh[0]/2.0],
         [0.0,focal,image_size_wh[1]/2.0],
         [0.0,0.0,1.0]],dtype=np.float64,
    )
    candidates=[]
    for paper_width,paper_height in ((210.0,297.0),(297.0,210.0)):
        board=np.array(
            [[0.0,0.0,0.0],[paper_width,0.0,0.0],
             [paper_width,paper_height,0.0],[0.0,paper_height,0.0]],
            dtype=np.float64,
        )/297.0
        initializers=[]
        for omitted in range(4):
            indices=np.asarray([index for index in range(4) if index!=omitted])
            try:
                _,rotations,translations,_=cv2.solvePnPGeneric(
                    board[indices],original[indices],intrinsic,None,
                    flags=cv2.SOLVEPNP_SQPNP,
                )
            except cv2.error:
                continue
            for rotation,translation in zip(rotations,translations):
                initializers.append((omitted,rotation.reshape(3),translation.reshape(3)))
        for omitted,rotation,translation in initializers:
            parameters=np.r_[rotation,translation]
            valid=True
            for threshold in (20.0,12.0,8.0,5.0):
                projected=cv2.projectPoints(
                    board,parameters[:3],parameters[3:],intrinsic,None
                )[0].reshape(-1,2)
                support,assignments,_=_quad_edge_associations(
                    segments,projected,threshold
                )
                selected=segments[support]
                edge_indices=assignments[support]
                if len(selected)<6 or len(np.unique(edge_indices))<3:
                    valid=False
                    break

                def residual(values):
                    quad=cv2.projectPoints(
                        board,values[:3],values[3:],intrinsic,None
                    )[0].reshape(-1,2)
                    vectors=np.roll(quad,-1,axis=0)-quad
                    lengths=np.maximum(np.linalg.norm(vectors,axis=1),1e-9)
                    directions=vectors/lengths[:,None]
                    normals=np.stack([-directions[:,1],directions[:,0]],axis=1)
                    offsets=selected-quad[edge_indices,None,:]
                    along=np.sum(
                        offsets*directions[edge_indices,None,:],axis=-1
                    )
                    perpendicular=np.sum(
                        offsets*normals[edge_indices,None,:],axis=-1
                    )
                    overrun=np.minimum(along,0.0)+np.maximum(
                        along-lengths[edge_indices,None],0.0
                    )
                    return np.c_[perpendicular,.25*overrun].ravel()

                optimized=least_squares(
                    residual,parameters,loss="soft_l1",f_scale=3.0,
                    x_scale="jac",max_nfev=100,
                )
                if not optimized.success or not np.isfinite(optimized.x).all():
                    valid=False
                    break
                parameters=optimized.x
            if not valid:
                continue
            projected=cv2.projectPoints(
                board,parameters[:3],parameters[3:],intrinsic,None
            )[0].reshape(-1,2)
            rotation_matrix=cv2.Rodrigues(parameters[:3])[0]
            depths=(rotation_matrix@board.T+parameters[3:,None])[2]
            area=abs(float(cv2.contourArea(projected.astype(np.float32))))
            if (
                np.any(depths<=0.0)
                or not .04<=area/(width*height)<=.75
                or np.any(projected[:,0]<-1.0)
                or np.any(projected[:,0]>width)
                or np.any(projected[:,1]<-1.0)
                or np.any(projected[:,1]>height)
            ):
                continue
            support,assignments,best=_quad_edge_associations(
                segments,projected,4.0
            )
            supported_edges=set(assignments[support].tolist())
            has_opposites=({0,2}<=supported_edges or {1,3}<=supported_edges)
            if int(np.sum(support))<8 or len(supported_edges)<3 or not has_opposites:
                continue
            lengths=np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
            support_length=float(np.sum(lengths[support]))
            rms=float(np.sqrt(np.mean(best[support]**2)))
            candidates.append(
                (
                    -len(supported_edges),-support_length,rms,
                    omitted,projected,paper_width,paper_height,
                    int(np.sum(support)),sorted(supported_edges),
                )
            )
    if not candidates:
        return None
    chosen=min(candidates,key=lambda item:item[:4])
    return {
        "corners_px":chosen[4].tolist(),
        "corner_source":"visible_partial_edges_shared_focal_p3p",
        "corner_repair":{
            "status":"AVAILABLE",
            "method":"three_corner_p3p_then_visible_edge_pose_refinement",
            "omitted_initial_corner":int(chosen[3]),
            "paper_axes_mm":[chosen[5],chosen[6]],
            "visible_segment_support":int(chosen[7]),
            "supported_edges":chosen[8],
            "line_rms_px":float(chosen[2]),
            "shared_normalized_f_640":float(normalized_focal_640),
            "absolute_metric_foot_dimensions_consumed":False,
        },
    }


def _median_symmetric_epipolar_error(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
    first_pixels: np.ndarray,
    second_pixels: np.ndarray,
) -> float:
    """Score two calibrated cameras on independently predicted TOC matches."""
    first_rotation, first_translation, first_intrinsic = first
    second_rotation, second_translation, second_intrinsic = second
    relative_rotation = second_rotation @ first_rotation.T
    relative_translation = (
        second_translation - relative_rotation @ first_translation
    )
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
    symmetric = 0.5 * numerator[valid] * (
        1.0 / first_denominator[valid] + 1.0 / second_denominator[valid]
    )
    return float(np.median(symmetric))


def anchor_cameras_to_a4_plane(
    inputs: Mapping[
        str,
        tuple[np.ndarray, np.ndarray, tuple[int, int], int],
    ],
    solved: Mapping[str, object],
    focal_priors: Mapping[str, Mapping[str, object]],
) -> dict[str, object] | None:
    """Recover a common arbitrary A4-plane frame for all camera poses.

    Independent TOC-PnP rotations reproduce each view well but need not form a
    physically consistent multi-view rig.  When all three automatically found
    paper quadrilaterals exist, their *aspect ratio* supplies a common plane.
    Absolute millimetres remain withheld here: the board long edge is one
    native unit and the later partial-A4 acceptance gates still own metric
    scale.  Cyclic corner identity is selected by TOC epipolar consistency.
    """
    if set(inputs) != set(REQUIRED_VIEWS):
        raise ValueError("A4 camera anchoring requires top, medial and lateral")
    board = np.array(
        [
            [-105.0, -148.5, 0.0],
            [105.0, -148.5, 0.0],
            [105.0, 148.5, 0.0],
            [-105.0, 148.5, 0.0],
        ],
        dtype=np.float64,
    ) / 297.0
    per_view_candidates: dict[str, list[dict[str, object]]] = {}
    for view in REQUIRED_VIEWS:
        prior = focal_priors.get(view, {})
        corners = np.asarray(prior.get("corners_px", []), dtype=np.float64)
        objects, _, size_wh, active_long_side = inputs[view]
        if (
            corners.shape != (4, 2)
            or not np.isfinite(corners).all()
            or np.any(corners < -1.0)
            or np.any(corners[:, 0] > size_wh[0])
            or np.any(corners[:, 1] > size_wh[1])
        ):
            return None
        focal = float(solved["shared_normalized_f_640"]) * active_long_side / 640.0
        intrinsic = np.array(
            [
                [focal, 0.0, size_wh[0] / 2.0],
                [0.0, focal, size_wh[1] / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        candidates = []
        # Contour extraction fixes cyclic order but not the physical starting
        # corner or winding.  Test the eight dihedral correspondences.
        for reversed_order in (False, True):
            base = corners[::-1] if reversed_order else corners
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
                projected, _ = cv2.projectPoints(
                    board, rotation_vector, translation_vector, intrinsic, None
                )
                rms = float(
                    np.sqrt(np.mean((projected.reshape(-1, 2) - pixels) ** 2))
                )
                depths = (rotation @ board.T + translation[:, None])[2]
                camera_center = -rotation.T @ translation
                if rms > 3.0 or np.any(depths <= 0.0) or camera_center[2] <= 0.0:
                    continue
                candidates.append(
                    {
                        "rotation": rotation,
                        "translation": translation,
                        "intrinsic": intrinsic,
                        "camera_center": camera_center,
                        "reversed": reversed_order,
                        "shift": shift,
                        "a4_reprojection_rms_px": rms,
                    }
                )
        if not candidates:
            return None
        per_view_candidates[view] = candidates

    # Match TOCs in object-coordinate space.  They are used only to choose the
    # discrete 180-degree paper identity, never as metric observations.
    stacked = np.vstack([inputs[view][0] for view in REQUIRED_VIEWS])
    match_radius = 0.015 * float(np.linalg.norm(np.ptp(stacked, axis=0)))
    matched_pixels: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for first_index, first in enumerate(REQUIRED_VIEWS):
        for second in REQUIRED_VIEWS[first_index + 1 :]:
            first_objects, first_pixels = inputs[first][:2]
            second_objects, second_pixels = inputs[second][:2]
            distances, indices = cKDTree(second_objects).query(first_objects)
            keep = distances <= match_radius
            if int(np.sum(keep)) < 100:
                return None
            matched_pixels[(first, second)] = (
                first_pixels[keep],
                second_pixels[indices[keep]],
            )

    import itertools

    ranked = []
    candidate_lists = [per_view_candidates[view] for view in REQUIRED_VIEWS]
    for combination in itertools.product(*candidate_lists):
        by_name = dict(zip(REQUIRED_VIEWS, combination))
        pair_errors = {}
        for pair, pixels in matched_pixels.items():
            first = by_name[pair[0]]
            second = by_name[pair[1]]
            pair_errors["+".join(pair)] = _median_symmetric_epipolar_error(
                (
                    first["rotation"],
                    first["translation"],
                    first["intrinsic"],
                ),
                (
                    second["rotation"],
                    second["translation"],
                    second["intrinsic"],
                ),
                *pixels,
            )
        ranked.append((float(sum(pair_errors.values())), pair_errors, by_name))
    ranked.sort(key=lambda item: item[0])
    if not ranked or not np.isfinite(ranked[0][0]):
        return None
    total_error, pair_errors, selected = ranked[0]

    anchored_views = {}
    original_views = solved["views"]
    for view in REQUIRED_VIEWS:
        initial = dict(original_views[view])
        chosen = selected[view]
        initial["toc_pnp_initializer"] = {
            "rotation": initial["rotation"],
            "translation": initial["translation"],
            "camera_center": initial["camera_center"],
            "median_reprojection_error_px": initial[
                "median_reprojection_error_px"
            ],
            "inlier_count": initial["inlier_count"],
            "inlier_fraction": initial["inlier_fraction"],
        }
        initial.update(
            rotation=chosen["rotation"].tolist(),
            translation=chosen["translation"].tolist(),
            camera_center=chosen["camera_center"].tolist(),
            pose_source="automatic_a4_quadrilateral_common_plane",
            a4_reprojection_rms_px=chosen["a4_reprojection_rms_px"],
            a4_corner_permutation={
                "reversed": chosen["reversed"],
                "cyclic_shift": chosen["shift"],
            },
        )
        anchored_views[view] = initial
    return {
        **solved,
        "views": anchored_views,
        "camera_initialization": "A4_ASPECT_COMMON_PLANE_WITH_TOC_EPIPOLAR_IDENTITY",
        "world_frame": "a4_aspect_normalized_common_plane",
        "a4_camera_anchor": {
            "status": "AVAILABLE",
            "board_long_side_native": 1.0,
            "absolute_metric_scale_consumed": False,
            "corner_source": {
                view: focal_priors.get(view,{}).get(
                    "corner_source","automatic_neutral_paper_component"
                )
                for view in REQUIRED_VIEWS
            },
            "selection": "minimum_total_median_symmetric_toc_epipolar_error",
            "total_pair_median_epipolar_error_px": total_error,
            "pair_median_epipolar_error_px": pair_errors,
            "matched_toc_radius_native": match_radius,
        },
    }


def _fixed_focal_candidate(
    object_points: np.ndarray,
    image_points: np.ndarray,
    image_size_wh: tuple[int, int],
    focal: float,
) -> tuple[dict[str, object], tuple[object, ...] | None]:
    """Evaluate one focal value with the unchanged PnP evidence gates."""
    width, height = image_size_wh
    intrinsic = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)
    cv2.setRNGSeed(20260914)
    ok, rotation_vector, translation_vector, raw_inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        intrinsic,
        distortion,
        iterationsCount=500,
        reprojectionError=8.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or raw_inliers is None:
        return {"f": float(focal), "status": "PNP_FAILED"}, None
    indices = np.asarray(raw_inliers, dtype=np.int64).reshape(-1)
    projected, _ = cv2.projectPoints(
        object_points[indices],
        rotation_vector,
        translation_vector,
        intrinsic,
        distortion,
    )
    errors = np.linalg.norm(projected.reshape(-1, 2) - image_points[indices], axis=1)
    inlier_count = int(len(indices))
    inlier_fraction = float(inlier_count / len(object_points))
    median_error = float(np.median(errors))
    eligible = (
        inlier_count >= 100
        and inlier_fraction >= 0.50
        and median_error <= 8.0
    )
    search = {
        "f": float(focal),
        "status": "ELIGIBLE" if eligible else "REJECTED",
        "inlier_count": inlier_count,
        "inlier_fraction": inlier_fraction,
        "median_reprojection_error_px": median_error,
    }
    candidate = None
    if eligible:
        candidate = (
            median_error,
            -inlier_count,
            float(focal),
            intrinsic,
            rotation_vector,
            translation_vector,
            indices,
        )
    return search, candidate


def _finalize_camera_candidate(
    object_points: np.ndarray,
    image_points: np.ndarray,
    image_size_wh: tuple[int, int],
    candidate: tuple[object, ...],
    focal_search: list[dict[str, object]],
    focal_selection: str,
) -> dict[str, object]:
    _, _, focal, intrinsic, rotation_vector, translation_vector, indices = candidate
    focal = float(focal)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    rotation_vector = np.asarray(rotation_vector, dtype=np.float64)
    translation_vector = np.asarray(translation_vector, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    distortion = np.zeros((4, 1), dtype=np.float64)
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        object_points[indices],
        image_points[indices],
        intrinsic,
        distortion,
        rotation_vector,
        translation_vector,
    )
    projected, _ = cv2.projectPoints(
        object_points[indices],
        rotation_vector,
        translation_vector,
        intrinsic,
        distortion,
    )
    errors = np.linalg.norm(
        projected.reshape(-1, 2) - image_points[indices], axis=1
    )
    rotation, _ = cv2.Rodrigues(rotation_vector)
    translation = translation_vector.reshape(3)
    depths = (rotation @ object_points[indices].T + translation[:, None])[2]
    width, height = image_size_wh
    evidence: dict[str, object] = {
        "status": "PASS",
        "f": focal,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "width": width,
        "height": height,
        "inlier_count": int(len(indices)),
        "inlier_fraction": float(len(indices) / len(object_points)),
        "median_reprojection_error_px": float(np.median(errors)),
        "p95_reprojection_error_px": float(np.percentile(errors, 95)),
        "positive_depth_fraction": float(np.mean(depths > 0.0)),
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        "camera_center": (-rotation.T @ translation).tolist(),
        "focal_search": focal_search,
        "focal_selection": focal_selection,
        "unit": NATIVE_UNIT,
    }
    validate_camera_evidence(evidence)
    return evidence


def solve_shared_focal_cameras(
    inputs: Mapping[
        str,
        tuple[np.ndarray, np.ndarray, tuple[int, int], int],
    ],
    normalized_focal_prior: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Solve per-view poses with one source-normalized focal length.

    All three photographs in a subject use the same capture chain.  FOCUS may
    resize a landscape image to a 480-pixel active long side and a portrait
    image to 640 pixels, so each focal is scaled by its actual non-padding long
    side before PnP.  This removes the large independent focal drift caused by
    weak-perspective TOC while preserving independent poses and all gates.
    """
    if set(inputs) != set(REQUIRED_VIEWS):
        raise ValueError("Shared focal recovery requires top, medial and lateral")
    normalized_search: list[dict[str, object]] = []
    per_view_search = {view: [] for view in REQUIRED_VIEWS}
    viable = []
    for normalized_focal in FOCAL_CANDIDATES:
        candidates = {}
        medians = []
        inliers = 0
        for view in REQUIRED_VIEWS:
            objects, pixels, size_wh, active_long_side = inputs[view]
            if not 1 <= active_long_side <= max(size_wh):
                raise ValueError("Active FOCUS image extent is invalid")
            focal = float(normalized_focal * active_long_side / 640.0)
            search, candidate = _fixed_focal_candidate(
                objects, pixels, size_wh, focal
            )
            search["normalized_f_640"] = normalized_focal
            search["active_long_side_px"] = active_long_side
            per_view_search[view].append(search)
            if candidate is None:
                break
            candidates[view] = candidate
            medians.append(float(candidate[0]))
            inliers += -int(candidate[1])
        eligible = len(candidates) == len(REQUIRED_VIEWS)
        normalized_search.append(
            {
                "normalized_f_640": normalized_focal,
                "status": "ELIGIBLE" if eligible else "REJECTED",
                "summed_median_reprojection_error_px": (
                    float(sum(medians)) if eligible else None
                ),
                "total_inlier_count": inliers if eligible else None,
            }
        )
        if eligible:
            viable.append((float(sum(medians)), -inliers, normalized_focal, candidates))
    if not viable:
        raise ValueError("Shared-focal TOC-PnP has no candidate meeting inlier gates")
    _, _, normalized_focal, candidates = min(viable, key=lambda item: item[:3])

    if normalized_focal_prior is not None:
        prior=float(normalized_focal_prior["normalized_f_640"])
        # Probe a fine, symmetric neighbourhood.  Select the closest physical
        # focal that still satisfies every unchanged TOC evidence gate.
        trials=prior*np.exp(np.linspace(-.2,.2,81))
        prior_viable=[]
        for trial in trials:
            trial_candidates={};medians=[];inliers=0
            for view in REQUIRED_VIEWS:
                objects,pixels,size_wh,active_long_side=inputs[view]
                focal=float(trial*active_long_side/640.)
                search,candidate=_fixed_focal_candidate(objects,pixels,size_wh,focal)
                search["normalized_f_640"]=float(trial)
                search["active_long_side_px"]=active_long_side
                per_view_search[view].append(search)
                if candidate is None: break
                trial_candidates[view]=candidate
                medians.append(float(candidate[0]));inliers+=-int(candidate[1])
            eligible=len(trial_candidates)==len(REQUIRED_VIEWS)
            normalized_search.append({
                "normalized_f_640":float(trial),
                "status":"ELIGIBLE" if eligible else "REJECTED",
                "summed_median_reprojection_error_px":float(sum(medians)) if eligible else None,
                "total_inlier_count":inliers if eligible else None,
                "a4_prior_probe":True,
            })
            if eligible:
                prior_viable.append((abs(math.log(float(trial)/prior)),float(sum(medians)),
                                     -inliers,float(trial),trial_candidates))
        if not prior_viable:
            raise ValueError("A4-consensus focal has no nearby TOC-PnP solution meeting gates")
        _,_,_,normalized_focal,candidates=min(prior_viable,key=lambda item:item[:3])
        continuous=None
    else:
        continuous=True

    # The coarse RANSAC sweep is only an initializer.  Ranking candidates by
    # each candidate's own inlier median is discontinuous and quantizes focal
    # length to 50 px.  Refine one shared log-focal and all poses against the
    # same complete correspondence sets with a robust loss.
    initial=[math.log(float(normalized_focal))]
    for view in REQUIRED_VIEWS:
        candidate=candidates[view]
        initial.extend(np.asarray(candidate[4],dtype=float).reshape(3))
        initial.extend(np.asarray(candidate[5],dtype=float).reshape(3))
    initial=np.asarray(initial,dtype=float)

    def all_point_residual(parameters):
        normalized=math.exp(float(parameters[0]))
        residuals=[]
        cursor=1
        for view in REQUIRED_VIEWS:
            objects,pixels,size_wh,active_long_side=inputs[view]
            focal=normalized*active_long_side/640.
            intrinsic=np.array([[focal,0.,size_wh[0]/2.],
                                [0.,focal,size_wh[1]/2.],[0.,0.,1.]],dtype=float)
            projected,_=cv2.projectPoints(objects,parameters[cursor:cursor+3],
                                          parameters[cursor+3:cursor+6],intrinsic,None)
            residuals.extend((projected.reshape(-1,2)-pixels).ravel())
            cursor+=6
        return np.asarray(residuals)

    if continuous is not None:
        lower=np.full_like(initial,-np.inf);upper=np.full_like(initial,np.inf)
        lower[0]=math.log(float(FOCAL_CANDIDATES[0]))
        upper[0]=math.log(float(FOCAL_CANDIDATES[-1]))
        continuous=least_squares(all_point_residual,initial,bounds=(lower,upper),
                                 loss='soft_l1',f_scale=4.,x_scale='jac',max_nfev=100)
        normalized_focal=math.exp(float(continuous.x[0]))
        if (normalized_focal <= FOCAL_CANDIDATES[0]*1.001
                or normalized_focal >= FOCAL_CANDIDATES[-1]/1.001):
            raise ValueError("Shared-focal TOC-PnP optimum lies on focal boundary")
        candidates={}
        cursor=1
        for view in REQUIRED_VIEWS:
            objects,pixels,size_wh,active_long_side=inputs[view]
            focal=float(normalized_focal*active_long_side/640.)
            intrinsic=np.array([[focal,0.,size_wh[0]/2.],
                                [0.,focal,size_wh[1]/2.],[0.,0.,1.]],dtype=float)
            rotation_vector=continuous.x[cursor:cursor+3].reshape(3,1)
            translation_vector=continuous.x[cursor+3:cursor+6].reshape(3,1)
            projected,_=cv2.projectPoints(objects,rotation_vector,translation_vector,
                                          intrinsic,None)
            errors=np.linalg.norm(projected.reshape(-1,2)-pixels,axis=1)
            indices=np.flatnonzero(errors<=8.)
            if (len(indices)<100 or len(indices)/len(objects)<.5
                    or float(np.median(errors[indices]))>8.):
                raise ValueError("Continuous shared-focal refinement failed inlier gates")
            candidates[view]=(float(np.median(errors[indices])),-int(len(indices)),focal,
                              intrinsic,rotation_vector,translation_vector,indices)
            cursor+=6
    views = {}
    for view in REQUIRED_VIEWS:
        objects, pixels, size_wh, active_long_side = inputs[view]
        evidence = _finalize_camera_candidate(
            objects,
            pixels,
            size_wh,
            candidates[view],
            per_view_search[view],
            ("a4_consensus_nearest_toc_eligible_focal" if normalized_focal_prior is not None
             else "coarse_ransac_then_robust_all_point_shared_log_focal_bundle"),
        )
        evidence["shared_normalized_f_640"] = float(normalized_focal)
        evidence["active_long_side_px"] = active_long_side
        views[view] = evidence
    return {
        "views": views,
        "shared_normalized_f_640": float(normalized_focal),
        "normalized_focal_search": normalized_search,
        "continuous_focal_refinement": {
            "converged": None if continuous is None else bool(continuous.success),
            "nfev": None if continuous is None else int(continuous.nfev),
            "initial_normalized_f_640": float(math.exp(initial[0])),
            "final_normalized_f_640": float(normalized_focal),
            "loss": ("a4_consensus_nearest_toc_eligible_focal" if continuous is None
                     else "soft_l1_all_correspondences"),
        },
        "a4_focal_consensus": normalized_focal_prior,
        "camera_initialization": ("A4_CONSENSUS_FOCAL_TOC_PNP_POSE"
                                  if normalized_focal_prior is not None
                                  else "ROBUST_SHARED_TOC_FOCAL_BUNDLE_AND_POSE"),
    }


def build_toc_pnp_cameras(
    prediction_dir: Path, checkpoint_path: Path
) -> dict[str, object]:
    """Solve and attach per-view cameras to an official FOCUS prediction tree."""

    prediction_root = Path(prediction_dir).resolve()
    if not prediction_root.is_dir():
        raise ValueError(f"FOCUS prediction directory does not exist: {prediction_root}")
    template_min, template_max = load_find_template_bounds(checkpoint_path)
    decoded = {}
    for view in REQUIRED_VIEWS:
        view_dir = prediction_root / view
        toc_path = view_dir / "toc.png"
        mask_path = view_dir / "mask.png"
        if not toc_path.is_file() or not mask_path.is_file():
            raise ValueError(f"FOCUS prediction is incomplete for {view}")
        object_points, image_points, correspondence = decode_toc_correspondences(
            toc_path,
            mask_path,
            template_min,
            template_max,
            max_points=4000,
        )
        image_size = correspondence["image_size_wh"]
        assert isinstance(image_size, list)
        size_wh = (int(image_size[0]), int(image_size[1]))
        decoded[view] = (
            object_points,
            image_points,
            size_wh,
            _active_long_side(view_dir / "rgb.png", size_wh),
            correspondence,
        )
    camera_inputs = {view: values[:4] for view, values in decoded.items()}
    focal_priors = {
        view: estimate_a4_focal_prior(
            prediction_root / view / "rgb.png",
            prediction_root / view / "mask.png",
            decoded[view][2],
            decoded[view][3],
        )
        for view in REQUIRED_VIEWS
    }
    focal_consensus=consensus_a4_focal_prior(focal_priors)
    shared = solve_shared_focal_cameras(camera_inputs, focal_consensus)
    if focal_consensus is not None:
        anchored = anchor_cameras_to_a4_plane(camera_inputs, shared, focal_priors)
        if anchored is None:
            repaired_priors={view:dict(value) for view,value in focal_priors.items()}
            repair_attempts={}
            for view in REQUIRED_VIEWS:
                value=repaired_priors[view]
                if value.get("status")=="AVAILABLE":
                    continue
                repair=_repair_a4_quadrilateral_from_visible_edges(
                    prediction_root/view/"rgb.png",
                    prediction_root/view/"mask.png",
                    value,
                    float(shared["shared_normalized_f_640"]),
                    decoded[view][2],
                    decoded[view][3],
                )
                repair_attempts[view]=(
                    {"status":"UNAVAILABLE"} if repair is None
                    else repair["corner_repair"]
                )
                if repair is not None:
                    value.update(repair)
            anchored=anchor_cameras_to_a4_plane(
                camera_inputs,shared,repaired_priors
            )
            if anchored is not None:
                anchored["a4_camera_anchor"]["corner_repair_attempts"]=repair_attempts
                focal_priors=repaired_priors
        if anchored is not None:
            shared = anchored
    views: dict[str, object] = {}
    images: list[dict[str, object]] = []
    for index, view in enumerate(REQUIRED_VIEWS, 1):
        view_dir = prediction_root / view
        toc_path = view_dir / "toc.png"
        mask_path = view_dir / "mask.png"
        solved = shared["views"][view]
        correspondence = decoded[view][4]
        payload = {
            "width": solved["width"],
            "height": solved["height"],
            "f": solved["f"],
            "cx": solved["cx"],
            "cy": solved["cy"],
            "k": 0.0,
            # FOCUS loader transposes R, then PyTorch3D flips x/y for screen
            # projection. Convert CV camera axes here, without changing world.
            "R": (np.diag([-1., -1., 1.]) @ np.asarray(solved["rotation"])).tolist(),
            "T": (np.diag([-1., -1., 1.]) @ np.asarray(solved["translation"])).tolist(),
            "C": solved["camera_center"],
            "camera_source": solved.get(
                "pose_source", "focus_toc_native_find_pnp"
            ),
            "camera_convention": "focus_pytorch3d_xy_flip_v1",
            "unit": NATIVE_UNIT,
            "SCALE_STATUS": SCALE_STATUS,
            "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
        }
        (view_dir / "colmap.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        record = {
            "image_id": index,
            "pth": f"{view}.png",
            **solved,
            "correspondence": correspondence,
            "toc_sha256": sha256(toc_path),
            "mask_sha256": sha256(mask_path),
        }
        views[view] = record
        images.append(record)
    result = {
        "schema_version": "phase5-non-metric-camera-1",
        "status": "PASS",
        "provenance": (
            "automatic_a4_aspect_plane_with_toc_identity"
            if "a4_camera_anchor" in shared
            else "focus_toc_native_find_pnp"
        ),
        "world_frame": shared.get("world_frame", "native_find_template"),
        "focus_camera_convention": "focus_pytorch3d_xy_flip_v1",
        "shared_normalized_f_640": shared["shared_normalized_f_640"],
        "normalized_focal_search": shared["normalized_focal_search"],
        "continuous_focal_refinement": shared["continuous_focal_refinement"],
        "camera_initialization": shared["camera_initialization"],
        "a4_focal_priors": focal_priors,
        "a4_focal_consensus": shared["a4_focal_consensus"],
        "a4_camera_anchor": shared.get(
            "a4_camera_anchor",
            {
                "status": "UNAVAILABLE",
                "absolute_metric_scale_consumed": False,
            },
        ),
        "unit": NATIVE_UNIT,
        "template_bounds": {
            "min": template_min.tolist(),
            "max": template_max.tolist(),
        },
        "views": views,
        "images": images,
        "SCALE_STATUS": SCALE_STATUS,
        "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
    }
    (prediction_root / "colmap.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result
