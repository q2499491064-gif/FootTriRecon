"""Audited conversion from raw FOCUS TOC pixels to FIND template space."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def toc_uint8_to_find_coordinates(
    toc: np.ndarray,
    template_min: np.ndarray,
    template_max: np.ndarray,
) -> np.ndarray:
    """Apply the exact affine conversion used by official FOCUS-O."""

    raw = np.asarray(toc)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError("TOC must have shape [H, W, 3]")
    if not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all():
        raise ValueError("TOC values must be finite numeric values")
    if raw.dtype != np.uint8:
        raise TypeError("TOC must use the audited uint8 storage contract")
    minimum = np.asarray(template_min, dtype=np.float32)
    maximum = np.asarray(template_max, dtype=np.float32)
    if minimum.shape != (3,) or maximum.shape != (3,):
        raise ValueError("FIND template bounds must each have shape [3]")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise ValueError("FIND template bounds must be finite")
    if np.any(maximum <= minimum):
        raise ValueError("FIND template maximum must exceed minimum on every axis")
    normalized = raw.astype(np.float32) / 255.0
    return normalized * (maximum - minimum) + minimum


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_toc_paths(
    paths: Iterable[str | Path],
    template_min: np.ndarray,
    template_max: np.ndarray,
) -> dict[str, object]:
    """Validate raw TOCs and summarize their unchanged mapping to FIND space."""

    views: list[dict[str, object]] = []
    find_minima: list[np.ndarray] = []
    find_maxima: list[np.ndarray] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise ValueError(f"Serialized raw TOC does not exist: {path}")
        with Image.open(path) as image:
            toc = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        converted = toc_uint8_to_find_coordinates(toc, template_min, template_max)
        mask_path = path.with_name("mask.png")
        if mask_path.is_file():
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("L"), dtype=np.uint8)
            if mask.shape != toc.shape[:2]:
                raise ValueError(f"FOCUS mask and TOC dimensions do not match: {path}")
            foreground = mask > 0
            foreground_source = "official mask.png > 0"
        else:
            foreground = np.any(toc != 0, axis=2)
            foreground_source = "fallback any raw TOC channel != 0"
        if not foreground.any():
            raise ValueError(f"Serialized raw TOC has no foreground: {path}")
        foreground_toc = toc[foreground]
        foreground_find = converted[foreground]
        view_record = {
            "path": str(path),
            "sha256": _sha256(path),
            "shape_hwc": list(toc.shape),
            "dtype": str(toc.dtype),
            "raw_foreground_min": foreground_toc.min(axis=0).tolist(),
            "raw_foreground_max": foreground_toc.max(axis=0).tolist(),
            "find_foreground_min": foreground_find.min(axis=0).tolist(),
            "find_foreground_max": foreground_find.max(axis=0).tolist(),
            "orientation_transform": "none",
            "foreground_source": foreground_source,
        }
        views.append(view_record)
        find_minima.append(foreground_find.min(axis=0))
        find_maxima.append(foreground_find.max(axis=0))
    if not views:
        raise ValueError("Serialized FOCUS artifact contains no TOC paths")
    return {
        "view_count": len(views),
        "views": views,
        "find_coordinate_min": np.min(np.stack(find_minima), axis=0).tolist(),
        "find_coordinate_max": np.max(np.stack(find_maxima), axis=0).tolist(),
        "raw_toc_modified": False,
    }
