"""Attach supplied Foot3D calibration to unmodified official FOCUS predictions."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any


PREDICTION_FILES = (
    "rgb.png",
    "mask.png",
    "toc.png",
    "normal.png",
    "norm_unc.png",
    "toc_unc.png",
    "extra_preds.json",
)
CAMERA_FIELDS = ("width", "height", "f", "cx", "cy")
POSE_FIELDS = ("R", "T", "C")


def _require_finite(value: Any, field: str) -> None:
    if isinstance(value, list):
        for item in value:
            _require_finite(item, field)
        return
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Camera field {field!r} contains a non-finite value")


def _load_calibration(sample_dir: Path) -> dict[str, Any]:
    calibration_path = sample_dir / "colmap.json"
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Missing Foot3D calibration: {calibration_path}")

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    camera = calibration.get("camera")
    images = calibration.get("images")
    if not isinstance(camera, dict) or not isinstance(images, list):
        raise ValueError("Foot3D colmap.json must contain camera and images")
    for field in CAMERA_FIELDS:
        if field not in camera:
            raise ValueError(f"Missing camera field: {field}")
        _require_finite(camera[field], field)
    if int(camera["width"]) <= 0 or int(camera["height"]) <= 0:
        raise ValueError("Camera width and height must be positive")

    seen_keys: set[str] = set()
    for image in images:
        if not isinstance(image, dict) or "pth" not in image:
            raise ValueError("Each calibrated image must contain pth")
        key = Path(str(image["pth"])).stem
        if key in seen_keys:
            raise ValueError(f"Duplicate calibrated image key: {key}")
        seen_keys.add(key)
        for field in POSE_FIELDS:
            if field not in image:
                raise ValueError(f"Missing {field} for calibrated image {key}")
            _require_finite(image[field], field)
        if len(image["R"]) != 3 or any(len(row) != 3 for row in image["R"]):
            raise ValueError(f"Camera rotation must be 3x3 for {key}")
        if len(image["T"]) != 3 or len(image["C"]) != 3:
            raise ValueError(f"Camera T and C must have length 3 for {key}")

    if len(images) < 3:
        raise ValueError("At least three calibrated views are required")
    return calibration


def prepare_calibrated_sample(
    sample_dir: Path,
    prediction_dir: Path,
    camera_output_dir: Path,
) -> dict[str, object]:
    """Export Foot3D cameras in the per-view layout consumed by official FOCUS."""
    sample_dir = sample_dir.resolve()
    prediction_dir = prediction_dir.resolve()
    camera_output_dir = camera_output_dir.resolve()
    calibration = _load_calibration(sample_dir)
    camera = calibration["camera"]

    rgb_dir = sample_dir / "rgb"
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"Missing Foot3D RGB directory: {rgb_dir}")
    rgb_keys = {
        path.stem for path in rgb_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    image_by_key = {Path(str(image["pth"])).stem: image for image in calibration["images"]}
    prediction_keys = {path.name for path in prediction_dir.iterdir() if path.is_dir()}

    expected_keys = set(image_by_key)
    if rgb_keys != expected_keys or prediction_keys != expected_keys:
        missing_rgb = sorted(expected_keys - rgb_keys)
        extra_rgb = sorted(rgb_keys - expected_keys)
        missing_predictions = sorted(expected_keys - prediction_keys)
        extra_predictions = sorted(prediction_keys - expected_keys)
        raise ValueError(
            "Calibrated view mismatch: "
            f"missing_rgb={missing_rgb}, extra_rgb={extra_rgb}, "
            f"missing_predictions={missing_predictions}, extra_predictions={extra_predictions}"
        )

    for key in sorted(expected_keys):
        view_dir = prediction_dir / key
        missing = [name for name in PREDICTION_FILES if not (view_dir / name).is_file()]
        if missing:
            raise ValueError(f"Missing official FOCUS predictions for {key}: {missing}")
        image = image_by_key[key]
        view_camera = {
            **camera,
            "R": image["R"],
            "T": image["T"],
            "C": image["C"],
        }
        (view_dir / "colmap.json").write_text(
            json.dumps(view_camera, indent=2) + "\n", encoding="utf-8"
        )

    camera_output_dir.mkdir(parents=True, exist_ok=True)
    source_calibration = sample_dir / "colmap.json"
    shutil.copy2(source_calibration, prediction_dir / "colmap.json")
    shutil.copy2(source_calibration, camera_output_dir / "colmap.json")

    summary: dict[str, object] = {
        "sample_id": sample_dir.name,
        "view_count": len(expected_keys),
        "image_width": int(camera["width"]),
        "image_height": int(camera["height"]),
        "camera_source": str(source_calibration.resolve()),
        "coordinate_conversion_applied": False,
    }
    status = {
        "status": "provided_by_foot3d_multiview",
        "synthetic_or_fabricated_camera": False,
        **summary,
    }
    (camera_output_dir / "status.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", required=True, type=Path)
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--camera-output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = prepare_calibrated_sample(
        sample_dir=args.sample_dir,
        prediction_dir=args.prediction_dir,
        camera_output_dir=args.camera_output_dir,
    )
    print(json.dumps(summary, indent=2))
    print("CALIBRATED_SAMPLE_STATUS=SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
