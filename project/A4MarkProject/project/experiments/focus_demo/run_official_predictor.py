"""Run the unmodified official FOCUS TOC predictor with auditable inputs."""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[2] / 'pretrained/torch')


import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path


EXPECTED_CHECKPOINT_SHA256 = (
    "46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb"
)
EXPECTED_FILES = (
    "rgb.png",
    "mask.png",
    "toc.png",
    "normal.png",
    "norm_unc.png",
    "toc_unc.png",
    "extra_preds.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--focus-root", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--batch-size", default=1, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    focus_root = args.focus_root.resolve()
    input_dir = args.input_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    output_root = args.output_root.resolve()

    if not (focus_root / "FOCUS" / "toc_prediction" / "predict.py").is_file():
        raise FileNotFoundError(f"Invalid FOCUS source tree: {focus_root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    checkpoint_sha256 = sha256(checkpoint)
    if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "Checkpoint SHA256 mismatch: "
            f"expected {EXPECTED_CHECKPOINT_SHA256}, got {checkpoint_sha256}"
        )

    sys.path.insert(0, str(focus_root))
    import cv2
    import torch

    from FOCUS.data.io import load_images_from_dir
    from FOCUS.toc_prediction.predict import predict_toc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this baseline run")

    images, keys = load_images_from_dir(input_dir)
    if not images:
        raise RuntimeError(f"No supported input images found in {input_dir}")

    prediction_root = output_root / "prediction"
    toc_root = output_root / "toc"
    camera_root = output_root / "camera"
    prediction_root.mkdir(parents=True, exist_ok=True)
    toc_root.mkdir(parents=True, exist_ok=True)
    camera_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    print(f"FOCUS_ROOT={focus_root}", flush=True)
    print(f"CHECKPOINT={checkpoint}", flush=True)
    print(f"CHECKPOINT_SHA256={checkpoint_sha256}", flush=True)
    print(f"TORCH={torch.__version__}", flush=True)
    print(f"CUDA_RUNTIME={torch.version.cuda}", flush=True)
    print(f"CUDA_DEVICE={torch.cuda.get_device_name(0)}", flush=True)
    print(f"INPUT_KEYS={keys}", flush=True)
    print(f"INPUT_SHAPES={[list(image.shape) for image in images]}", flush=True)

    predict_toc(
        images,
        checkpoint,
        prediction_root,
        keys,
        device=torch.device("cuda:0"),
        batch_size=args.batch_size,
    )
    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started

    output_records: dict[str, dict[str, object]] = {}
    for key in keys:
        sample_dir = prediction_root / key
        missing = [name for name in EXPECTED_FILES if not (sample_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing official outputs for {key}: {missing}")
        for name in EXPECTED_FILES:
            output_path = sample_dir / name
            if output_path.stat().st_size == 0:
                raise RuntimeError(f"Empty official output: {output_path}")

        toc_path = sample_dir / "toc.png"
        exported_toc = toc_root / f"{key}_toc.png"
        shutil.copy2(toc_path, exported_toc)
        toc_image = cv2.imread(str(toc_path), cv2.IMREAD_UNCHANGED)
        if toc_image is None:
            raise RuntimeError(f"Unreadable TOC output: {toc_path}")

        with (sample_dir / "extra_preds.json").open("r", encoding="utf-8") as stream:
            extra_predictions = json.load(stream)

        output_records[key] = {
            "official_files": {
                name: {
                    "bytes": (sample_dir / name).stat().st_size,
                    "sha256": sha256(sample_dir / name),
                }
                for name in EXPECTED_FILES
            },
            "toc_shape_hwc": list(toc_image.shape),
            "footedness": extra_predictions["footedness"],
        }

    camera_status = {
        "status": "not_generated_in_predictor_only_reproduction",
        "reason": (
            "The official public sample is one RGB image. FOCUS camera recovery is a "
            "subsequent COLMAP multi-view stage and cannot be validly inferred here."
        ),
        "synthetic_or_fabricated_camera": False,
    }
    with (camera_root / "status.json").open("w", encoding="utf-8") as stream:
        json.dump(camera_status, stream, indent=2)
        stream.write("\n")

    manifest = {
        "status": "success",
        "scope": "official_toc_predictor",
        "focus_source": str(focus_root),
        "checkpoint": {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": checkpoint_sha256,
        },
        "device": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "name": torch.cuda.get_device_name(0),
        },
        "input_dir": str(input_dir),
        "keys": keys,
        "elapsed_seconds": elapsed_seconds,
        "outputs": output_records,
        "camera": camera_status,
    }
    with (output_root / "run_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")

    print(f"ELAPSED_SECONDS={elapsed_seconds:.6f}", flush=True)
    print(f"OUTPUT_MANIFEST={output_root / 'run_manifest.json'}", flush=True)
    print("RUN_STATUS=SUCCESS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
