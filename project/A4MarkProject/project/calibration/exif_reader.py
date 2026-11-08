"""Resolve observable focal length in the orientation-normalized image frame."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path

from PIL import Image

from .contracts import error


def read_exif_camera(image_path: Path, sensor_width_mm: float | None = None) -> dict:
    """Read EXIF; never infer sensor size from a raw focal length or camera name.

    35 mm equivalence uses diagonal field of view relative to a 36 x 24 mm
    frame. An explicit sensor width describes the stored, unrotated image's
    horizontal sensor extent. Both paths assume square pixels, uncropped input
    and a centered principal point; they do not measure lens distortion.
    Intrinsics are expressed after EXIF orientation normalization, matching
    the Task 3 detector's OpenCV image decoding.
    """
    result = {
        "schema_version": "exif-camera-1", "status": "FAILURE", "confidence": 0.0,
        "error": None, "provenance": "exif", "source_path": str(Path(image_path).resolve()),
        "raw_size_wh": None, "image_size_wh": None, "image_frame": "exif_transposed",
        "orientation": None, "focal_length_mm": None, "focal_length_35mm": None,
        "sensor_width_mm": None, "focal_source": None, "intrinsics": None,
        "intrinsics_unit": "px", "distortion": None,
        "distortion_reason": "EXIF_DISTORTION_UNAVAILABLE", "assumptions": [],
    }
    try:
        with Image.open(image_path) as image:
            width, height = image.size
            result["raw_size_wh"] = [width, height]
            result["image_size_wh"] = [width, height]
            exif = image.getexif()
            tags = dict(exif)
            if 34665 in exif:
                tags.update(exif.get_ifd(34665))
    except (OSError, ValueError, TypeError, SyntaxError, OverflowError) as exc:
        result["error"] = error("INVALID_EXIF", "Image or EXIF data cannot be read.", reason=str(exc))
        return result
    try:
        if sensor_width_mm is not None:
            result["sensor_width_mm"] = _positive(sensor_width_mm)
        if not tags:
            result["error"] = error("EXIF_NOT_FOUND", "The source image has no EXIF camera metadata.")
            return result
        orientation = tags.get(274)
        if orientation is not None:
            if isinstance(orientation, bool) or not isinstance(orientation, int) or orientation not in range(1, 9):
                raise ValueError("EXIF orientation must be an integer from 1 through 8.")
            result["orientation"] = orientation
        if orientation in (5, 6, 7, 8):
            result["image_size_wh"] = [height, width]
        if 37386 in tags:
            result["focal_length_mm"] = _positive(tags[37386])
        if 41989 in tags:
            result["focal_length_35mm"] = _positive(tags[41989])
        if result["sensor_width_mm"] is not None and result["focal_length_mm"] is not None:
            focal_px = result["focal_length_mm"] * width / result["sensor_width_mm"]
            result["focal_source"] = "sensor_width"
        elif result["focal_length_35mm"] is not None:
            focal_px = result["focal_length_35mm"] * math.hypot(width, height) / math.hypot(36, 24)
            result["focal_source"] = "35mm_equivalent_diagonal"
        else:
            result["error"] = error(
                "EXIF_INTRINSICS_INCOMPLETE",
                "Pixel focal length requires 35 mm equivalent focal length or raw focal length and explicit sensor width; use COLMAP.",
            )
            return result
        focal_px = _positive(focal_px)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        result["error"] = error("INVALID_EXIF", "Camera metadata contains malformed values.", reason=str(exc))
        return result
    normalized_width, normalized_height = result["image_size_wh"]
    result.update({
        "status": "SUCCESS", "confidence": 0.7,
        "intrinsics": [[focal_px, 0.0, normalized_width / 2.0], [0.0, focal_px, normalized_height / 2.0], [0.0, 0.0, 1.0]],
        "assumptions": ["square_pixels", "centered_principal_point", "uncropped_sensor_extent", "distortion_unmeasured"],
    })
    return result


def _positive(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Focal length and sensor width must be numeric.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Focal length and sensor width must be finite and positive.")
    return number
