"""Combine validated capture, EXIF/COLMAP intrinsics and the metric A4 plane."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from typing import Mapping

import numpy as np

from .a4_detector import detect_a4
from .a4_pose import refine_a4_pose
from .a4foot_validator import validate_subject
from .colmap_adapter import ColmapAdapter
from .contracts import REQUIRED_VIEWS, error
from .exif_reader import read_exif_camera


def recover_metric_cameras(
    subject_dir: Path,
    output_path: Path,
    *,
    detections: Mapping[str, dict] | None = None,
    sensor_width_mm: float | None = None,
    colmap_adapter: ColmapAdapter | None = None,
    workspace: Path | None = None,
    max_rms_px: float = 3.0,
) -> dict:
    """Persist all three views, failing the aggregate if any required view fails.

    Optional detections are complete Task 3 reports in the EXIF-transposed
    image frame. If omitted, the detector runs on each source image. The real
    Phase 1 validator always runs; a report cannot bypass capture validation.
    Observable EXIF cameras are retained per view. If any view needs COLMAP,
    all three images participate in a single reconstruction and its optimized
    intrinsics are used for the incomplete views. COLMAP poses are retained
    only as arbitrary-unit provenance; A4 PnP independently determines mm pose.
    """
    subject_dir, output_path = Path(subject_dir).resolve(), Path(output_path)
    result = {
        "schema_version": "camera-metric-1", "status": "FAILURE", "confidence": 0.0,
        "error": None, "errors": [], "a4_dimension_unit": "mm",
        "a4_standard_size_mm": [210.0, 297.0],
        "subject_dir": str(subject_dir), "provenance": "camera_a4_pipeline",
        "image_frame": "exif_transposed", "max_rms_px": _safe(max_rms_px),
        "validation": None, "colmap": None, "views": {},
    }
    if isinstance(max_rms_px, bool) or not isinstance(max_rms_px, Real) or not math.isfinite(float(max_rms_px)) or max_rms_px <= 0:
        result["error"] = error("INVALID_CONFIG", "max_rms_px must be finite and positive.")
        return _write(output_path, result)
    validation = validate_subject(subject_dir)
    result["validation"] = validation
    if validation["status"] != "VALID":
        result["error"] = validation["error"]
        result["errors"] = validation["errors"]
        return _write(output_path, result)
    paths = {view: subject_dir / "images" / f"{view}.jpg" for view in REQUIRED_VIEWS}
    exif_reports = {view: read_exif_camera(path, sensor_width_mm) for view, path in paths.items()}
    needs_colmap = any(report["status"] != "SUCCESS" for report in exif_reports.values())
    if needs_colmap:
        adapter = colmap_adapter if colmap_adapter is not None else ColmapAdapter()
        result["colmap"] = adapter.reconstruct(list(paths.values()), Path(workspace) if workspace is not None else output_path.parent / "colmap")
    for view, path in paths.items():
        exif = exif_reports[view]
        detection = detect_a4(path) if detections is None else detections.get(view)
        camera = {
            "status": "FAILURE", "confidence": 0.0, "error": None,
            "source_path": str(path), "image_frame": "exif_transposed",
            "provenance": None, "exif": exif, "detection": detection,
            "intrinsics": None, "intrinsics_unit": "px", "distortion": None,
            "distortion_reason": None, "pose": None,
        }
        result["views"][view] = camera
        detection_error = _validate_detection(detection, path, exif.get("image_size_wh"))
        if detection_error is not None:
            camera["error"] = detection_error
            continue
        if exif["status"] == "SUCCESS":
            source = exif
            camera["provenance"] = "exif"
            camera["distortion_reason"] = exif["distortion_reason"]
        else:
            camera["provenance"] = "colmap"
            colmap = result["colmap"]
            if colmap.get("status") != "SUCCESS":
                camera["error"] = colmap.get("error") or error("COLMAP_INVALID_MODEL", "COLMAP returned a failure without error details.")
                continue
            source = colmap.get("images", {}).get(path.name)
            if not _valid_colmap_camera(source, exif.get("image_size_wh")):
                camera["error"] = error("COLMAP_INVALID_MODEL", "Required camera must have successful status, bounded confidence, explicit distortion and matching source dimensions.")
                continue
        pose = refine_a4_pose(detection["corners"], source.get("intrinsics"), source.get("distortion"), max_rms_px)
        camera["pose"] = pose
        camera["intrinsics"] = source.get("intrinsics")
        camera["distortion"] = source.get("distortion")
        if pose["status"] != "SUCCESS":
            camera["error"] = pose["error"]
            continue
        camera["status"] = "SUCCESS"
        camera["confidence"] = min(float(detection["confidence"]), float(source["confidence"]), pose["confidence"])
    failures = [{"view": view, **camera["error"]} for view, camera in result["views"].items() if camera["status"] != "SUCCESS"]
    if failures:
        result["errors"] = failures
        result["error"] = {key: value for key, value in failures[0].items() if key != "view"}
    else:
        result["status"] = "SUCCESS"
        result["confidence"] = min(validation["confidence"], *(camera["confidence"] for camera in result["views"].values()))
    return _write(output_path, result)


def _valid_colmap_camera(source, size_wh) -> bool:
    if not isinstance(source, dict):
        return False
    confidence = source.get("confidence")
    return (
        source.get("status") == "SUCCESS" and source.get("error") is None
        and source.get("image_size_wh") == size_wh
        and source.get("provenance") == "colmap"
        and isinstance(confidence, Real) and not isinstance(confidence, bool)
        and math.isfinite(confidence) and 0 <= confidence <= 1
        and isinstance(source.get("distortion"), (list, tuple))
    )


def _validate_detection(detection, source_path: Path, size_wh) -> dict | None:
    if not isinstance(detection, dict):
        return error("INVALID_DETECTION", "Each view requires a complete Task 3 detection result.")
    if detection.get("status") != "SUCCESS":
        original = detection.get("error")
        return original if isinstance(original, dict) and original.get("code") else error("INVALID_DETECTION", "Detection did not succeed.")
    try:
        if detection.get("schema_version") != "a4-detection-1" or detection.get("error") is not None:
            raise ValueError("Successful detections must use the Task 3 schema and error=null.")
        confidence = detection.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, Real) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Detection confidence must be finite and in [0, 1].")
        if detection.get("image_size_wh") != size_wh:
            raise ValueError("Detection dimensions differ from the orientation-normalized camera image.")
        source = detection.get("source_path")
        if source is not None and Path(source).resolve() != source_path.resolve():
            raise ValueError("Detection belongs to a different source image.")
        points = np.asarray(detection.get("corners"), dtype=np.float64)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Detection corners must be finite 4 x 2 points.")
        area = float(detection["polygon_area_px2"])
        sides = detection["side_lengths_px"]
        if not math.isfinite(area) or area <= 0 or any(not math.isfinite(float(sides[name])) or float(sides[name]) <= 0 for name in ("top", "right", "bottom", "left")):
            raise ValueError("Detection must contain positive finite area and side lengths.")
        matched = False
        for candidate in detection["candidates"]:
            if (isinstance(candidate, dict) and candidate.get("accepted") is True
                    and np.asarray(candidate.get("corners")).shape == (4, 2)
                    and np.allclose(candidate["corners"], points, rtol=1e-6, atol=1e-6)
                    and math.isclose(float(candidate["polygon_area_px2"]), area, rel_tol=1e-6, abs_tol=1e-6)
                    and all(math.isclose(float(candidate["side_lengths_px"][name]), float(sides[name]), rel_tol=1e-6, abs_tol=1e-6) for name in ("top", "right", "bottom", "left"))):
                matched = True
        if not matched:
            raise ValueError("An accepted Task 3 candidate must match the selected geometry.")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return error("INVALID_DETECTION", str(exc))
    return None


def _safe(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Real):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return None


def _write(output_path: Path, result: dict) -> dict:
    result = _safe(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result
