"""Isolated FOCUS-O runtime that serializes optimized FIND parameters.

This adapter executes official code unchanged.  It temporarily replaces only
the imported FIND constructor with a capturing factory so the official optimizer
returns its live model through project-owned state; the original constructor is
restored immediately after the call.
"""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[2] / 'pretrained/torch')


import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np


def _as_numpy(parameter: Any) -> np.ndarray:
    value = parameter.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def serialize_runtime_artifact(
    *,
    model: Any,
    prediction_dir: Path,
    official_output_dir: Path,
    runtime_dir: Path,
    template_min: np.ndarray,
    template_max: np.ndarray,
    runtime_metadata: dict[str, Any],
) -> Path:
    """Write the versioned, dependency-neutral artifact consumed by the main env."""

    runtime_dir.mkdir(parents=True, exist_ok=True)
    shape = _as_numpy(model.shapevec).reshape(-1)
    pose = _as_numpy(model.posevec).reshape(-1)
    registration = np.concatenate(
        [
            _as_numpy(model.trans).reshape(-1),
            _as_numpy(model.rot).reshape(-1),
            _as_numpy(model.scale).reshape(-1),
        ]
    ).astype(np.float32, copy=False)
    if shape.shape != (100,) or pose.shape != (100,) or registration.shape != (9,):
        raise RuntimeError("Official FOCUS-O returned unsupported FIND parameter shapes")

    shape_path = runtime_dir / "shape.npy"
    pose_path = runtime_dir / "pose.npy"
    registration_path = runtime_dir / "registration.npy"
    np.save(shape_path, shape)
    np.save(pose_path, pose)
    np.save(registration_path, registration)

    camera_source = prediction_dir / "colmap.json"
    if not camera_source.is_file():
        raise RuntimeError(f"FOCUS prediction has no root camera file: {camera_source}")
    camera_path = runtime_dir / "camera.json"
    shutil.copy2(camera_source, camera_path)
    metadata_path = runtime_dir / "runtime_metadata.json"
    metadata_path.write_text(
        json.dumps(runtime_metadata, indent=2) + "\n", encoding="utf-8"
    )

    toc_paths: list[str] = []
    footedness: list[str] = []
    for view_dir in sorted(path for path in prediction_dir.iterdir() if path.is_dir()):
        toc_path = view_dir / "toc.png"
        extra_path = view_dir / "extra_preds.json"
        if not toc_path.is_file() or not extra_path.is_file():
            continue
        toc_paths.append(str(toc_path.resolve()))
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        side = extra.get("footedness")
        if side not in {"L", "R"}:
            raise RuntimeError(f"Invalid FOCUS footedness in {extra_path}: {side}")
        footedness.append(side)
    if not toc_paths:
        raise RuntimeError("FOCUS-O runtime produced no serialized TOC paths")

    official_mesh = official_output_dir / "mesh.obj"
    if not official_mesh.is_file() or official_mesh.stat().st_size == 0:
        raise RuntimeError(f"Official FOCUS-O mesh is missing or empty: {official_mesh}")
    manifest = {
        "schema_version": 1,
        "status": "success",
        "prediction_dir": str(prediction_dir.resolve()),
        "toc_paths": toc_paths,
        "official_mesh_path": str(official_mesh.resolve()),
        "shape_parameters_path": str(shape_path.resolve()),
        "pose_parameters_path": str(pose_path.resolve()),
        "registration_parameters_path": str(registration_path.resolve()),
        "camera_path": str(camera_path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "footedness": footedness,
        "find_template_bounds": {
            "min": np.asarray(template_min, dtype=np.float32).tolist(),
            "max": np.asarray(template_max, dtype=np.float32).tolist(),
        },
        "upstream_source_modified": False,
        "parameter_capture": "temporary imported-constructor hook; official optimizer unchanged",
    }
    manifest_path = runtime_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _attach_foot3d_calibration(sample_dir: Path, prediction_dir: Path) -> None:
    calibration_path = sample_dir / "colmap.json"
    if not calibration_path.is_file():
        raise RuntimeError(f"Calibrated multiview input is missing: {calibration_path}")
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    camera = calibration.get("camera")
    images = calibration.get("images")
    if not isinstance(camera, dict) or not isinstance(images, list):
        raise RuntimeError("Foot3D colmap.json must contain camera and images")
    prediction_keys = {path.name for path in prediction_dir.iterdir() if path.is_dir()}
    image_by_key = {Path(str(item["pth"])).stem: item for item in images}
    if prediction_keys != set(image_by_key):
        raise RuntimeError("FOCUS prediction keys do not match Foot3D calibration keys")
    for key, image in image_by_key.items():
        payload = {
            **camera,
            "R": image["R"],
            "T": image["T"],
            "C": image["C"],
        }
        (prediction_dir / key / "colmap.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    shutil.copy2(calibration_path, prediction_dir / "colmap.json")


def _make_predictions(
    sample_dir: Path,
    prediction_dir: Path,
    checkpoint: Path,
    batch_size: int,
) -> None:
    import torch

    from FOCUS.data.io import load_images_from_dir
    from FOCUS.toc_prediction.predict import predict_toc

    rgb_dir = sample_dir / "rgb" if (sample_dir / "rgb").is_dir() else sample_dir
    if not checkpoint.is_file():
        raise RuntimeError(f"FOCUS TOC checkpoint does not exist: {checkpoint}")
    images, keys = load_images_from_dir(rgb_dir)
    if len(images) < 3:
        raise RuntimeError("FOCUS-O requires at least three calibrated RGB views")
    prediction_dir.mkdir(parents=True)
    predict_toc(
        images,
        checkpoint,
        prediction_dir,
        keys,
        device=torch.device("cuda:0"),
        batch_size=batch_size,
    )
    _attach_foot3d_calibration(sample_dir, prediction_dir)


def run_isolated_focus(args: argparse.Namespace) -> Path:
    focus_root = args.focus_root.resolve()
    input_path = args.input.resolve()
    runtime_dir = args.output_dir.resolve()
    prediction_dir = runtime_dir / "prediction"
    official_output_dir = runtime_dir / "focus_o"
    num_samples_per_view = getattr(args, "num_samples_per_view", 100)
    optimization_seed = getattr(args, "optimization_seed", None)
    if num_samples_per_view <= 0:
        raise ValueError("num_samples_per_view must be positive")
    if optimization_seed is not None and optimization_seed < 0:
        raise ValueError("optimization_seed must be non-negative")
    if not (focus_root / "FOCUS" / "optim" / "optim.py").is_file():
        raise RuntimeError(f"Invalid complete FOCUS runtime tree: {focus_root}")
    if runtime_dir.exists() and any(runtime_dir.iterdir()):
        raise RuntimeError(f"FOCUS runtime output must be empty: {runtime_dir}")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(focus_root)
    sys.path.insert(0, str(focus_root))

    started_at = time.time()
    if args.prediction_dir is not None:
        source_prediction = args.prediction_dir.resolve()
        if not source_prediction.is_dir():
            raise RuntimeError(f"FOCUS prediction directory does not exist: {source_prediction}")
        shutil.copytree(source_prediction, prediction_dir)
        prediction_mode = "reused_validated_phase3_predictions"
    else:
        if not input_path.is_dir():
            raise RuntimeError("Raw FOCUS-O execution requires a calibrated multiview directory")
        if args.toc_checkpoint is None:
            raise RuntimeError("Raw FOCUS-O execution requires --toc-checkpoint")
        _make_predictions(input_path, prediction_dir, args.toc_checkpoint.resolve(), args.batch_size)
        prediction_mode = "official_predictor_from_rgb"

    import torch

    from FOCUS.data.dataset import load_views
    from FOCUS.optim import optim as optim_module
    from FOCUS.optim.hyperparameters import OptimHyperparameters

    if optimization_seed is not None:
        np.random.seed(optimization_seed)
        torch.manual_seed(optimization_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(optimization_seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    views = load_views(prediction_dir)
    if len(views) < 3:
        raise RuntimeError(f"FOCUS-O requires at least three usable views; got {len(views)}")
    original_constructor = optim_module.found_model.FIND
    captured: dict[str, Any] = {}

    def capturing_constructor(*constructor_args: Any, **constructor_kwargs: Any) -> Any:
        model = original_constructor(*constructor_args, **constructor_kwargs)
        captured["model"] = model
        return model

    optim_module.found_model.FIND = capturing_constructor
    try:
        optim_module.optim(
            views,
            official_output_dir,
            hyperparameters=OptimHyperparameters(
                num_samples_per_view=num_samples_per_view
            ),
        )
    finally:
        optim_module.found_model.FIND = original_constructor
    model = captured.get("model")
    if model is None:
        raise RuntimeError("FOCUS-O did not construct its FIND model")
    template = model.model.template_verts[0].detach()
    template_min = torch.min(template, dim=0)[0].cpu().numpy()
    template_max = torch.max(template, dim=0)[0].cpu().numpy()
    runtime_metadata = {
        "status": "success",
        "started_at_unix": started_at,
        "ended_at_unix": time.time(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "focus_root": str(focus_root),
        "input_path": str(input_path),
        "prediction_mode": prediction_mode,
        "view_count": len(views),
        "official_optimizer": {
            "implementation": "FOCUS.optim.optim.optim",
            "hyperparameters": (
                "official OptimHyperparameters loss/iteration defaults with "
                "recorded sampling override"
            ),
            "loss_modified": False,
            "network_modified": False,
            "checkpoint_modified": False,
            "optimization_seed": optimization_seed,
            "num_samples_per_view": num_samples_per_view,
        },
    }
    return serialize_runtime_artifact(
        model=model,
        prediction_dir=prediction_dir,
        official_output_dir=official_output_dir,
        runtime_dir=runtime_dir,
        template_min=template_min,
        template_max=template_max,
        runtime_metadata=runtime_metadata,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focus-root", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--toc-checkpoint", type=Path)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--optimization-seed", type=int)
    parser.add_argument("--num-samples-per-view", default=100, type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    manifest = run_isolated_focus(_parse_args(argv))
    print(f"ARTIFACT_MANIFEST={manifest}", flush=True)
    print("FOCUS_FIND_RUNTIME_STATUS=SUCCESS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
