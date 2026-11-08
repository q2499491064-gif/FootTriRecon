"""Verify Phase 3 artifacts and detect incomplete or silent FOCUS runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from focus_o_validation import validate_focus_o_output


EXPECTED_FILES = (
    "rgb.png",
    "mask.png",
    "toc.png",
    "normal.png",
    "norm_unc.png",
    "toc_unc.png",
    "extra_preds.json",
)
EXPECTED_CHECKPOINT_SHA256 = (
    "46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--reference-toc", type=Path)
    parser.add_argument("--focus-o-dir", type=Path)
    parser.add_argument("--focus-o-log", type=Path)
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    manifest_path = output_root / "run_manifest.json"
    log_path = output_root / "log.txt"
    require(manifest_path.is_file(), f"Missing manifest: {manifest_path}")
    require(log_path.is_file(), f"Missing log: {log_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    require(manifest["status"] == "success", "Run manifest is not successful")
    require(manifest["scope"] == "official_toc_predictor", "Unexpected run scope")
    require(
        manifest["checkpoint"]["sha256"] == EXPECTED_CHECKPOINT_SHA256,
        "Unexpected checkpoint hash",
    )
    require("RUN_STATUS=SUCCESS" in log_text, "Success marker absent from log")
    require(
        "Traceback (most recent call last)" not in log_text, "Traceback found in log"
    )

    sample_results: dict[str, object] = {}
    for key in manifest["keys"]:
        sample_dir = output_root / "prediction" / key
        for name in EXPECTED_FILES:
            path = sample_dir / name
            require(path.is_file(), f"Missing output: {path}")
            require(path.stat().st_size > 0, f"Empty output: {path}")

        image_shapes: dict[str, list[int]] = {}
        for name in EXPECTED_FILES[:-1]:
            image = cv2.imread(str(sample_dir / name), cv2.IMREAD_UNCHANGED)
            require(image is not None, f"Unreadable image: {sample_dir / name}")
            require(
                image.shape[:2] == (640, 480),
                f"Unexpected shape for {name}: {image.shape}",
            )
            require(bool(np.isfinite(image).all()), f"Non-finite values in {name}")
            image_shapes[name] = list(image.shape)

        toc = cv2.imread(str(sample_dir / "toc.png"), cv2.IMREAD_COLOR)
        toc_mask = toc.max(axis=2) > 0
        foreground_pixels = int(toc_mask.sum())
        require(
            0 < foreground_pixels < toc_mask.size,
            "TOC foreground is empty or full-frame",
        )

        extra = json.loads(
            (sample_dir / "extra_preds.json").read_text(encoding="utf-8")
        )
        require(extra["footedness"] in ("L", "R"), "Invalid footedness prediction")

        sample_results[key] = {
            "image_shapes": image_shapes,
            "toc_foreground_pixels": foreground_pixels,
            "footedness": extra["footedness"],
        }

    reference_result: dict[str, object] | None = None
    if args.reference_toc is not None:
        reference = cv2.imread(str(args.reference_toc.resolve()), cv2.IMREAD_UNCHANGED)
        require(reference is not None, "Official reference TOC is unreadable")
        require(
            reference.ndim == 3 and reference.shape[2] == 4,
            "Reference TOC must be RGBA",
        )
        predicted = cv2.imread(
            str(output_root / "prediction" / manifest["keys"][0] / "toc.png"),
            cv2.IMREAD_COLOR,
        )
        predicted_mask = predicted.max(axis=2) > 0
        reference_mask = reference[:, :, 3] > 0
        intersection = predicted_mask & reference_mask
        union = predicted_mask | reference_mask
        mask_iou = float(intersection.sum() / union.sum())
        color_difference = np.abs(
            predicted.astype(np.int16) - reference[:, :, :3].astype(np.int16)
        )
        intersection_mae = float(color_difference[intersection].mean())
        require(mask_iou >= 0.95, f"Official-reference mask IoU too low: {mask_iou}")
        require(
            intersection_mae <= 10.0,
            f"Official-reference TOC color MAE too high: {intersection_mae}",
        )
        reference_result = {
            "mask_iou": mask_iou,
            "intersection_color_mae_uint8": intersection_mae,
        }

    focus_o_result: dict[str, object] | None = None
    if args.focus_o_dir is not None:
        require(args.focus_o_log is not None, "--focus-o-log is required with --focus-o-dir")
        focus_o_result = validate_focus_o_output(
            focus_o_dir=args.focus_o_dir,
            camera_dir=output_root / "camera",
            console_log=args.focus_o_log,
            expected_view_count=len(manifest["keys"]),
        )
        camera_generated = True
        full_focus_o_executed = True
    else:
        camera = manifest["camera"]
        require(
            camera["synthetic_or_fabricated_camera"] is False,
            "Fabricated camera detected",
        )
        camera_generated = (
            camera["status"] != "not_generated_in_predictor_only_reproduction"
        )
        full_focus_o_executed = manifest["scope"] == "focus_o_multiview_reconstruction"

    acceptance = {
        "phase": 3,
        "status": "pass" if camera_generated and full_focus_o_executed else "partial",
        "checks": {
            "program_exited_normally": True,
            "checkpoint_hash_verified": True,
            "official_prediction_files_exist": True,
            "silent_failure_detected": False,
            "official_reference_comparison_passed": reference_result is not None,
            "camera_generated": camera_generated,
            "full_focus_o_executed": full_focus_o_executed,
        },
        "samples": sample_results,
        "official_reference": reference_result,
        "focus_o": focus_o_result,
        "gate_to_phase_4": camera_generated and full_focus_o_executed,
        "blocking_reason": (
            None
            if camera_generated and full_focus_o_executed
            else (
                "A calibrated multi-view camera and completed FOCUS-O output are both required."
            )
        ),
    }
    acceptance_path = output_root / "acceptance.json"
    acceptance_path.write_text(
        json.dumps(acceptance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(acceptance, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
