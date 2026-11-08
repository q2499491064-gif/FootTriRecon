"""Controlled FOCUS camera-scale response experiment for Phase 5 Task 5.2.

The intervention multiplies every persisted camera ``T`` and ``C`` by one
positive factor.  Rotation, intrinsics and non-camera prediction files are
kept fixed.  The optimizer is invoked unchanged through the existing project
runtime adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Sequence

import numpy as np


RELATIVE_EXTENT_TOLERANCE = 0.01


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file())
    }


def _scale_vector(value: Any, *, field: str, path: Path, factor: float) -> list[float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{path}: {field} must be a finite three-vector")
    return (array * factor).tolist()


def _scale_camera_file(path: Path, factor: float) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("images") if isinstance(payload, dict) else None
    if isinstance(records, list):
        if not records:
            raise ValueError(f"{path}: root camera file has no image records")
    elif isinstance(payload, dict) and "R" in payload:
        records = [payload]
    else:
        raise ValueError(f"{path}: unsupported FOCUS camera payload")
    for record in records:
        if not isinstance(record, dict) or "T" not in record or "C" not in record:
            raise ValueError(f"{path}: every camera record must contain T and C")
        record["T"] = _scale_vector(record["T"], field="T", path=path, factor=factor)
        record["C"] = _scale_vector(record["C"], field="C", path=path, factor=factor)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare_prediction_pair(source: Path, destination: Path, *, factor: float) -> dict[str, Any]:
    """Copy cached predictions and apply the one declared camera intervention."""

    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.is_dir():
        raise ValueError(f"Prediction source does not exist: {source}")
    if not math.isfinite(factor) or factor <= 0.0 or factor == 1.0:
        raise ValueError("Scale factor must be finite, positive, and different from one")
    if destination.exists():
        raise ValueError(f"Experiment input destination already exists: {destination}")
    baseline = destination / "baseline_prediction"
    scaled = destination / "scaled_prediction"
    shutil.copytree(source, baseline)
    shutil.copytree(source, scaled)
    camera_paths = sorted(path for path in scaled.rglob("colmap.json") if path.is_file())
    if not camera_paths:
        raise ValueError("Cached predictions contain no FOCUS camera files")
    for camera_path in camera_paths:
        _scale_camera_file(camera_path, factor)

    baseline_hashes = _tree_hashes(baseline)
    scaled_hashes = _tree_hashes(scaled)
    if baseline_hashes.keys() != scaled_hashes.keys():
        raise RuntimeError("Prediction copy changed the input file set")
    changed = sorted(path for path in baseline_hashes if baseline_hashes[path] != scaled_hashes[path])
    expected_changed = sorted(path.relative_to(scaled).as_posix() for path in camera_paths)
    if changed != expected_changed:
        raise RuntimeError("Camera intervention changed files outside colmap.json")
    return {
        "factor": factor,
        "baseline_prediction_dir": str(baseline),
        "scaled_prediction_dir": str(scaled),
        "source_file_count": len(baseline_hashes),
        "unchanged_file_count": len(baseline_hashes) - len(changed),
        "changed_relative_paths": changed,
        "source_tree_hashes": baseline_hashes,
        "scaled_tree_hashes": scaled_hashes,
    }


def _vertices_from_obj(path: Path) -> np.ndarray:
    vertices: list[list[float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                values = line.split()
                if len(values) < 4:
                    raise ValueError(f"Malformed OBJ vertex in {path}")
                vertices.append([float(values[1]), float(values[2]), float(values[3])])
    result = np.asarray(vertices, dtype=np.float64)
    if result.ndim != 2 or result.shape[1:] != (3,) or not np.isfinite(result).all():
        raise ValueError(f"OBJ has no finite three-dimensional vertices: {path}")
    return result


def evaluate_scale_response(
    baseline_vertices: np.ndarray,
    scaled_vertices: np.ndarray,
    *,
    factor: float,
) -> dict[str, Any]:
    """Evaluate per-axis AABB response against the fixed one-percent gate."""

    baseline_vertices = np.asarray(baseline_vertices, dtype=np.float64)
    scaled_vertices = np.asarray(scaled_vertices, dtype=np.float64)
    for name, vertices in (("baseline", baseline_vertices), ("scaled", scaled_vertices)):
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not np.isfinite(vertices).all():
            raise ValueError(f"{name} vertices must be a finite Nx3 array")
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("Expected factor must be finite and positive")
    baseline_extent = np.ptp(baseline_vertices, axis=0)
    scaled_extent = np.ptp(scaled_vertices, axis=0)
    if np.any(baseline_extent <= 0.0):
        raise ValueError("Baseline mesh extent must be positive on every axis")
    response = scaled_extent / baseline_extent
    relative_error = np.abs(response / factor - 1.0)
    maximum_error = float(np.max(relative_error))
    return {
        "baseline_extent": baseline_extent.tolist(),
        "scaled_extent": scaled_extent.tolist(),
        "extent_scale_response": response.tolist(),
        "expected_scale_response": factor,
        "relative_response_error": relative_error.tolist(),
        "max_relative_response_error": maximum_error,
        "predeclared_relative_extent_tolerance": RELATIVE_EXTENT_TOLERANCE,
        "passes_predeclared_tolerance": maximum_error <= RELATIVE_EXTENT_TOLERANCE,
    }


def evaluate_runtime_pair(baseline_runtime: Path, scaled_runtime: Path, *, factor: float) -> dict[str, Any]:
    baseline_runtime = Path(baseline_runtime).resolve()
    scaled_runtime = Path(scaled_runtime).resolve()
    baseline_mesh = baseline_runtime / "focus_o" / "mesh.obj"
    scaled_mesh = scaled_runtime / "focus_o" / "mesh.obj"
    result = evaluate_scale_response(
        _vertices_from_obj(baseline_mesh), _vertices_from_obj(scaled_mesh), factor=factor
    )
    baseline_registration = np.load(baseline_runtime / "registration.npy", allow_pickle=False)
    scaled_registration = np.load(scaled_runtime / "registration.npy", allow_pickle=False)
    if baseline_registration.shape != (9,) or scaled_registration.shape != (9,):
        raise ValueError("Serialized FOCUS registration must contain nine parameters")
    result.update(
        {
            "baseline_registration": baseline_registration.astype(float).tolist(),
            "scaled_registration": scaled_registration.astype(float).tolist(),
            "registration_translation_response": (
                scaled_registration[:3] / baseline_registration[:3]
            ).astype(float).tolist(),
            "registration_axis_scale_response": (
                scaled_registration[6:9] / baseline_registration[6:9]
            ).astype(float).tolist(),
            "baseline_output_hashes": _tree_hashes(baseline_runtime),
            "scaled_output_hashes": _tree_hashes(scaled_runtime),
        }
    )
    return result


def _run_focus(args: argparse.Namespace) -> Path:
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from reconstruction.focus_find.focus_runtime import run_isolated_focus

    return run_isolated_focus(
        argparse.Namespace(
            focus_root=args.focus_root,
            input=args.input,
            output_dir=args.output_dir,
            prediction_dir=args.prediction_dir,
            toc_checkpoint=None,
            batch_size=1,
        )
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--source", required=True, type=Path)
    prepare.add_argument("--destination", required=True, type=Path)
    prepare.add_argument("--factor", default=2.0, type=float)
    prepare.add_argument("--metadata", required=True, type=Path)
    run = subparsers.add_parser("run")
    run.add_argument("--focus-root", required=True, type=Path)
    run.add_argument("--input", required=True, type=Path)
    run.add_argument("--prediction-dir", required=True, type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--seed", default=20260910, type=int)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--baseline-runtime", required=True, type=Path)
    evaluate.add_argument("--scaled-runtime", required=True, type=Path)
    evaluate.add_argument("--factor", default=2.0, type=float)
    evaluate.add_argument("--metadata", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "prepare":
        result = prepare_prediction_pair(args.source, args.destination, factor=args.factor)
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"PREPARATION_METADATA={args.metadata.resolve()}")
    elif args.command == "run":
        print(f"FOCUS_SEED={args.seed}", flush=True)
        print(f"ARTIFACT_MANIFEST={_run_focus(args)}", flush=True)
    else:
        result = evaluate_runtime_pair(args.baseline_runtime, args.scaled_runtime, factor=args.factor)
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
