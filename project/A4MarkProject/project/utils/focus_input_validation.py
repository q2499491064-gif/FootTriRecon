"""Validate the persisted RGB-to-FOCUS boundary without invoking FIND."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


TARGET_SIZE_WH = (480, 640)
OUTPUT_IMAGE_NAMES = (
    "rgb.png",
    "mask.png",
    "toc.png",
    "normal.png",
    "norm_unc.png",
    "toc_unc.png",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _load_rgb(path: Path) -> tuple[np.ndarray, str]:
    _require(path.is_file(), f"Missing image: {path}")
    with Image.open(path) as image:
        decoded_mode = image.mode
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return array, "RGB" if decoded_mode in {"RGB", "RGBA"} else decoded_mode


def _letterbox_geometry(size_wh: tuple[int, int]) -> tuple[list[int], list[int]]:
    width, height = size_wh
    target_width, target_height = TARGET_SIZE_WH
    _require(width > 0 and height > 0, "Input image dimensions must be positive")
    if height > width:
        resized_height = target_height
        resized_width = int(width * target_height / height)
    else:
        resized_height = int(height * target_width / width)
        resized_width = target_width
    pad_top = (target_height - resized_height) // 2
    pad_left = (target_width - resized_width) // 2
    pad_right = target_width - resized_width - pad_left
    pad_bottom = target_height - resized_height - pad_top
    return [resized_width, resized_height], [pad_left, pad_top, pad_right, pad_bottom]


def _load_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Missing JSON file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), f"Expected a JSON object: {path}")
    return data


def _validate_camera(
    aggregate_camera: dict[str, Any], image_camera: dict[str, Any], per_view_path: Path
) -> dict[str, object]:
    per_view = _load_json(per_view_path)
    for field in ("width", "height", "f", "cx", "cy"):
        _require(per_view.get(field) == aggregate_camera.get(field), f"Camera {field} mismatch")
    for field in ("R", "T", "C"):
        _require(field in image_camera and field in per_view, f"Missing camera field: {field}")
        _require(
            np.allclose(np.asarray(per_view[field]), np.asarray(image_camera[field])),
            f"Camera {field} mismatch",
        )

    stored_rotation = np.asarray(per_view["R"], dtype=np.float64)
    _require(stored_rotation.shape == (3, 3), "Camera R must be 3x3")
    _require(bool(np.isfinite(stored_rotation).all()), "Camera R must be finite")
    _require(
        bool(np.allclose(stored_rotation.T @ stored_rotation, np.eye(3), atol=1e-5)),
        "Camera R must be orthonormal",
    )
    determinant = float(np.linalg.det(stored_rotation))
    _require(math.isclose(determinant, 1.0, abs_tol=1e-5), "Camera R determinant must be +1")
    for field in ("T", "C"):
        values = np.asarray(per_view[field], dtype=np.float64)
        _require(values.shape == (3,), f"Camera {field} must have length 3")
        _require(bool(np.isfinite(values).all()), f"Camera {field} must be finite")

    return {
        "intrinsics": {
            field: per_view[field] for field in ("width", "height", "f", "cx", "cy", "k")
        },
        "stored_R": stored_rotation.tolist(),
        "official_loader_R": stored_rotation.T.tolist(),
        "T": [float(value) for value in per_view["T"]],
        "C": [float(value) for value in per_view["C"]],
        "rotation_determinant": determinant,
    }


def inspect_focus_interface(sample_dir: Path, prediction_dir: Path) -> dict[str, object]:
    """Inspect a calibrated sample and its official serialized prediction outputs."""
    sample_dir = sample_dir.resolve()
    prediction_dir = prediction_dir.resolve()
    rgb_dir = sample_dir / "rgb"
    _require(rgb_dir.is_dir(), f"Missing RGB directory: {rgb_dir}")
    _require(prediction_dir.is_dir(), f"Missing prediction directory: {prediction_dir}")

    calibration = _load_json(sample_dir / "colmap.json")
    aggregate_camera = calibration.get("camera")
    calibrated_images = calibration.get("images")
    _require(isinstance(aggregate_camera, dict), "Calibration must contain camera")
    _require(isinstance(calibrated_images, list), "Calibration must contain images")
    keypoints = _load_json(sample_dir / "keypoints.json")
    annotations = keypoints.get("annotations")
    _require(isinstance(annotations, dict), "Keypoints must contain annotations")

    rgb_by_key = {
        path.stem: path
        for path in rgb_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }
    camera_by_key = {Path(str(item["pth"])).stem: item for item in calibrated_images}
    prediction_keys = {path.name for path in prediction_dir.iterdir() if path.is_dir()}
    expected_keys = set(camera_by_key)
    _require(
        set(rgb_by_key) == expected_keys == prediction_keys,
        "RGB, camera, and prediction view keys do not match",
    )

    views: dict[str, object] = {}
    for key in sorted(expected_keys):
        source_path = rgb_by_key[key]
        source_rgb, decoded_mode = _load_rgb(source_path)
        height, width, channels = source_rgb.shape
        _require(channels == 3, f"Decoded input must have 3 RGB channels: {source_path}")
        resized_size, padding = _letterbox_geometry((width, height))

        view_dir = prediction_dir / key
        outputs: dict[str, np.ndarray] = {}
        output_descriptions: dict[str, object] = {}
        for name in OUTPUT_IMAGE_NAMES:
            array, mode = _load_rgb(view_dir / name)
            _require(
                array.shape == (TARGET_SIZE_WH[1], TARGET_SIZE_WH[0], 3),
                f"Unexpected official output shape for {key}/{name}: {array.shape}",
            )
            _require(bool(np.isfinite(array).all()), f"Non-finite official output: {key}/{name}")
            outputs[name] = array
            output_descriptions[name] = {
                "size_wh": list(TARGET_SIZE_WH),
                "mode": mode,
                "dtype": str(array.dtype),
                "value_range_uint8": [int(array.min()), int(array.max())],
            }

        no_spatial_transform = resized_size == [width, height] and padding == [0, 0, 0, 0]
        serialized_rgb_exact_match = bool(np.array_equal(source_rgb, outputs["rgb.png"]))
        if no_spatial_transform:
            _require(
                serialized_rgb_exact_match,
                f"Serialized RGB does not preserve source RGB for {key}",
            )

        mask = outputs["mask.png"]
        channels_identical = bool(
            np.array_equal(mask[..., 0], mask[..., 1])
            and np.array_equal(mask[..., 0], mask[..., 2])
        )
        _require(channels_identical, f"Mask channels are inconsistent for {key}")
        certainly_above_half = mask[..., 0] > 127
        quantized_threshold_support = mask[..., 0] >= 127
        loader_foreground = mask[..., 0] > 0
        toc_foreground = outputs["toc.png"].max(axis=2) > 0
        toc_respects_threshold = bool(
            np.logical_and(toc_foreground, ~quantized_threshold_support).sum() == 0
            and np.logical_and(certainly_above_half, ~toc_foreground).sum() == 0
        )
        _require(
            toc_respects_threshold,
            f"TOC foreground does not match predictor mask for {key}",
        )
        _require(
            0 < int(toc_foreground.sum()) < toc_foreground.size,
            f"Predictor mask is empty or full-frame for {key}",
        )
        quantization_boundary = np.logical_and(mask[..., 0] == 127, toc_foreground)
        foreground_toc_values = outputs["toc.png"][toc_foreground]

        image_camera = camera_by_key[key]
        camera_report = _validate_camera(
            aggregate_camera, image_camera, view_dir / "colmap.json"
        )
        annotation = annotations.get(str(image_camera["pth"]))
        _require(isinstance(annotation, dict), f"Missing keypoint annotation for {key}")
        points = np.asarray(annotation.get("kps"), dtype=np.float64)
        _require(points.ndim == 2 and points.shape[1] == 2, f"Invalid keypoints for {key}")
        all_in_bounds = bool(
            np.isfinite(points).all()
            and (points[:, 0] >= 0).all()
            and (points[:, 0] < width).all()
            and (points[:, 1] >= 0).all()
            and (points[:, 1] < height).all()
        )
        _require(all_in_bounds, f"Keypoint lies outside image bounds for {key}")

        extra = _load_json(view_dir / "extra_preds.json")
        footedness = extra.get("footedness")
        _require(footedness in {"L", "R"}, f"Invalid FOCUS footedness for {key}")
        _require(extra.get("TOC_UNC_VMAX") == 0.05, "Unexpected TOC uncertainty scale")
        _require(extra.get("NORM_UNC_VMAX") == 45.0, "Unexpected normal uncertainty scale")

        views[key] = {
            "input": {
                "path": str(source_path.resolve()),
                "size_wh": [width, height],
                "decoded_mode": decoded_mode,
                "dtype": str(source_rgb.dtype),
                "first_pixel_rgb": [int(value) for value in source_rgb[0, 0]],
                "resized_size_wh": resized_size,
                "padding_ltrb": padding,
                "tensor_shape_chw": [3, TARGET_SIZE_WH[1], TARGET_SIZE_WH[0]],
                "serialized_rgb_exact_match": serialized_rgb_exact_match,
            },
            "outputs": output_descriptions,
            "mask": {
                "storage_dtype": str(mask.dtype),
                "channels_identical": channels_identical,
                "predictor_foreground_pixels": int(toc_foreground.sum()),
                "loader_foreground_pixels": int(loader_foreground.sum()),
                "toc_foreground_pixels": int(toc_foreground.sum()),
                "quantization_boundary_pixels": int(quantization_boundary.sum()),
                "toc_respects_quantized_threshold": toc_respects_threshold,
            },
            "toc": {
                "channel_semantics": "RGB stores normalized XYZ",
                "storage_dtype": "uint8",
                "loaded_dtype": "float32",
                "loaded_value_scale": "uint8 / 255",
                "foreground_value_range_uint8": [
                    int(foreground_toc_values.min()),
                    int(foreground_toc_values.max()),
                ],
            },
            "camera": camera_report,
            "keypoints": {
                "coordinate_order": "xy",
                "origin": "top-left",
                "count": int(len(points)),
                "all_in_image_bounds": all_in_bounds,
            },
            "label": {
                "predicted_footedness": footedness,
                "source": "FOCUS extra_preds.json",
                "ground_truth_available": False,
            },
        }

    return {
        "status": "pass",
        "sample_id": sample_dir.name,
        "view_count": len(views),
        "input_contract": {
            "channel_order": "RGB",
            "source_layout": "HWC",
            "tensor_layout": "CHW",
            "tensor_dtype": "float32",
            "target_size_wh": list(TARGET_SIZE_WH),
            "resize_preserves_aspect": True,
            "crop_applied": False,
            "divide_by_255": True,
            "model_imagenet_mean": [0.485, 0.456, 0.406],
            "model_imagenet_std": [0.229, 0.224, 0.225],
        },
        "coordinate_contract": {
            "image_order": "xy",
            "image_origin": "top-left",
            "image_positive_axes": {"x": "right", "y": "down"},
            "toc_channels": "RGB maps to normalized FIND-template XYZ",
            "toc_channel_swap_or_flip": False,
            "stored_camera_frame": "FOCUS COLMAP-to-PyTorch3D export",
            "official_loader_camera_transform": "transpose R; keep T and C",
        },
        "views": views,
    }


def write_focus_interface_report(
    sample_dir: Path, prediction_dir: Path, output_path: Path
) -> dict[str, object]:
    report = inspect_focus_interface(sample_dir, prediction_dir)
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", required=True, type=Path)
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = write_focus_interface_report(args.sample_dir, args.prediction_dir, args.output)
    print(f"SAMPLE_ID={report['sample_id']}")
    print(f"VIEW_COUNT={report['view_count']}")
    print(f"OUTPUT={args.output.resolve()}")
    print("FOCUS_INTERFACE_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
