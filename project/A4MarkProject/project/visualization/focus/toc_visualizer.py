"""Render the audited FOCUS TOC representation without changing raw data.

FOCUS stores normalized template-object coordinates as an RGB uint8 image:
R/G/B correspond to X/Y/Z and pixels remain aligned with the input RGB image.
The standalone ``toc_heatmap.png`` is deliberately an exact lossless copy of
those decoded pixels.  The larger correspondence sheet adds derived channel
views, but performs no flip, transpose, crop, or channel swap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def _validate_rgb_array(array: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(array)
    if not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError(f"{name} must use HWC layout with exactly three channels")
    if value.dtype != np.uint8:
        raise TypeError(f"{name} must use the audited uint8 storage contract")
    return value


def build_correspondence(rgb: np.ndarray, toc: np.ndarray) -> np.ndarray:
    """Build a deterministic 3-by-2 pixel-aligned comparison sheet.

    The panels, from left to right, are RGB, raw TOC, foreground mask, then
    X/red, Y/green, and Z/blue.  Every panel uses the same pixel grid.
    """

    rgb_uint8 = _validate_rgb_array(rgb, "RGB")
    toc_uint8 = _validate_rgb_array(toc, "TOC")
    if rgb_uint8.shape[:2] != toc_uint8.shape[:2]:
        raise ValueError("RGB and TOC must have the same height and width")

    height, width = rgb_uint8.shape[:2]
    canvas = np.zeros((height * 2, width * 3, 3), dtype=np.uint8)
    canvas[:height, :width] = rgb_uint8
    canvas[:height, width : width * 2] = toc_uint8

    foreground = np.any(toc_uint8 != 0, axis=2)
    canvas[:height, width * 2 :] = np.repeat(
        (foreground.astype(np.uint8) * 255)[..., None], 3, axis=2
    )
    canvas[height:, :width, 0] = toc_uint8[..., 0]
    canvas[height:, width : width * 2, 1] = toc_uint8[..., 1]
    canvas[height:, width * 2 :, 2] = toc_uint8[..., 2]
    return canvas


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rgb(path: Path, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{name} image does not exist: {path}")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def visualize_toc(
    rgb_path: str | Path,
    toc_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Create raw RGB, raw TOC heatmap, correspondence, and audit manifest."""

    source_rgb = Path(rgb_path).resolve()
    source_toc = Path(toc_path).resolve()
    destination = Path(output_dir).resolve()
    rgb = _load_rgb(source_rgb, "RGB")
    toc = _load_rgb(source_toc, "TOC")
    correspondence = build_correspondence(rgb, toc)

    destination.mkdir(parents=True, exist_ok=True)
    outputs = {
        "original_rgb": destination / "original_rgb.png",
        "toc_heatmap": destination / "toc_heatmap.png",
        "correspondence": destination / "correspondence.png",
        "manifest": destination / "manifest.json",
    }
    Image.fromarray(rgb).save(outputs["original_rgb"])
    Image.fromarray(toc).save(outputs["toc_heatmap"])
    Image.fromarray(correspondence).save(outputs["correspondence"])

    height, width = rgb.shape[:2]
    manifest = {
        "status": "PASS",
        "source": {
            "rgb": str(source_rgb),
            "rgb_sha256": _sha256(source_rgb),
            "toc": str(source_toc),
            "toc_sha256": _sha256(source_toc),
        },
        "toc_contract": {
            "channel_order": "RGB stores normalized XYZ",
            "dtype": "uint8",
            "layout": "HWC",
            "orientation_transform": "none",
            "value_transform_for_toc_heatmap": "none",
        },
        "output_size_wh": {
            "original_rgb": [width, height],
            "toc_heatmap": [width, height],
            "correspondence": [width * 3, height * 2],
        },
        "correspondence_panels": [
            "RGB",
            "raw normalized XYZ TOC",
            "TOC foreground mask",
            "X/red",
            "Y/green",
            "Z/blue",
        ],
        "orientation_assessment": {
            "automated_correction": False,
            "status": "requires_visual_review",
            "note": "Any suspected orientation issue must be recorded, not corrected in Phase 5.",
        },
    }
    outputs["manifest"].write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return outputs


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--toc", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    outputs = visualize_toc(args.rgb, args.toc, args.output_dir)
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
