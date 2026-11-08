"""Evaluate the frozen Phase 7 reconstruction against Foot3D sample 0037."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from typing import Mapping, Sequence
import warnings

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(resolved)


def _record(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    return {
        "path": _display_path(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _resolve_project_path(value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    candidate = Path(value)
    resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    root = PROJECT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"{field} must remain inside the project root")
    return resolved


def _require_child(path: Path, parent: Path, *, field: str) -> None:
    parent = parent.resolve()
    if path.resolve() == parent or parent not in path.resolve().parents:
        raise ValueError(f"{field} must be a child of {parent}")


def load_and_validate_config(path: Path) -> dict[str, object]:
    """Load the immutable Phase 8 contract and reject post-hoc alignment/scale changes."""
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Phase 8 config must contain a mapping")
    if values.get("schema_version") != 1 or values.get("phase") != 8:
        raise ValueError("Phase 8 config schema/phase is invalid")
    if values.get("sample_id") != "0037":
        raise ValueError("Phase 8 baseline is frozen to Foot3D sample 0037")
    if values.get("alignment") != "none_shared_dataset_coordinates":
        raise ValueError("Phase 8 alignment must be none_shared_dataset_coordinates")
    if (
        values.get("coordinate_unit") != "meter"
        or values.get("report_unit") != "millimeter"
        or float(values.get("report_scale", 0.0)) != 1000.0
    ):
        raise ValueError("Phase 8 unit conversion must be meter to millimeter with scale 1000")

    sampling = values.get("sampling")
    if not isinstance(sampling, Mapping):
        raise ValueError("Phase 8 sampling config must be a mapping")
    if sampling.get("method") != "triangle_area_weighted_uniform_barycentric":
        raise ValueError(
            "sampling.method must be triangle_area_weighted_uniform_barycentric"
        )
    count = sampling.get("surface_points_per_mesh")
    seed = sampling.get("seed")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("surface_points_per_mesh must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("sampling seed must be a non-negative integer")

    geometry = values.get("geometry")
    expected_geometry = {
        "chamfer": "symmetric_mean_euclidean_l1",
        "point_distance": "prediction_to_ground_truth_mean_euclidean",
        "nearest_neighbour_backend": "open3d_kdtree_cpu",
    }
    if not isinstance(geometry, Mapping) or dict(geometry) != expected_geometry:
        raise ValueError("Phase 8 geometry contract is not the frozen baseline definition")

    dimensions = values.get("dimensions")
    if not isinstance(dimensions, Mapping) or dimensions.get("method") != "axis_aligned_full_extent":
        raise ValueError("Phase 8 dimensions must use axis_aligned_full_extent")
    length_axis = dimensions.get("length_axis")
    width_axis = dimensions.get("width_axis")
    if length_axis != "x" or width_axis != "y":
        raise ValueError("Phase 8 length_axis must be x and width_axis must be y")

    prediction = _resolve_project_path(values.get("reconstruction_mesh"), field="reconstruction_mesh")
    truth = _resolve_project_path(values.get("ground_truth_mesh"), field="ground_truth_mesh")
    phase7_results = _resolve_project_path(values.get("phase7_results"), field="phase7_results")
    output = _resolve_project_path(values.get("output_dir"), field="output_dir")
    _require_child(prediction, PROJECT_ROOT / "outputs", field="reconstruction_mesh")
    _require_child(truth, PROJECT_ROOT / "datasets", field="ground_truth_mesh")
    _require_child(
        phase7_results,
        PROJECT_ROOT / "experiments" / "focus_find_demo",
        field="phase7_results",
    )
    _require_child(output, PROJECT_ROOT / "outputs", field="output_dir")
    for field, source in (
        ("reconstruction_sha256", prediction),
        ("ground_truth_sha256", truth),
        ("phase7_results_sha256", phase7_results),
    ):
        expected = values.get(field)
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"{field} must contain a SHA-256 digest")
        if not source.is_file() or source.stat().st_size == 0:
            raise ValueError(f"Phase 8 input is missing or empty: {source}")
        actual = sha256_file(source)
        if actual != expected:
            raise ValueError(f"{field} mismatch for {source}: {actual}")
    return values


def build_evaluation_contract(config: Mapping[str, object]) -> dict[str, object]:
    sampling = config["sampling"]
    geometry = config["geometry"]
    dimensions = config["dimensions"]
    assert isinstance(sampling, Mapping)
    assert isinstance(geometry, Mapping)
    assert isinstance(dimensions, Mapping)
    seed = int(sampling["seed"])
    return {
        "alignment": config["alignment"],
        "coordinate_unit": config["coordinate_unit"],
        "report_unit": config["report_unit"],
        "report_scale": float(config["report_scale"]),
        "surface_sampling": {
            "method": sampling["method"],
            "points_per_mesh": int(sampling["surface_points_per_mesh"]),
            "prediction_seed": seed,
            "ground_truth_seed": seed + 1,
        },
        "geometry": {
            "chamfer": geometry["chamfer"],
            "point_distance": geometry["point_distance"],
            "nearest_neighbour_backend": geometry["nearest_neighbour_backend"],
            "p95_quantile": {"q": 0.95, "method": "linear"},
        },
        "dimensions": {
            "method": dimensions["method"],
            "length_axis": dimensions["length_axis"],
            "width_axis": dimensions["width_axis"],
        },
        "posthoc_transform": "none: no ICP, translation, rotation, reflection, or scale fit",
        "unit_basis": "FOCUS/eval/eval.py multiplies Foot3D mesh distance by 1e3 and labels it mm",
    }


def prepare_empty_output_dir(value: object) -> Path:
    output = _resolve_project_path(value, field="output_dir")
    _require_child(output, PROJECT_ROOT / "outputs", field="output_dir")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Phase 8 output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def load_triangular_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read only the vertex and triangular-face records required for evaluation."""
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.strip().split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError(f"Invalid OBJ vertex at {path}:{line_number}")
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise ValueError(f"Phase 8 requires triangular faces at {path}:{line_number}")
                indices = [int(value.split("/", 1)[0]) for value in fields[1:4]]
                if any(index <= 0 for index in indices):
                    raise ValueError("Phase 8 OBJ parser requires positive face indices")
                faces.append([index - 1 for index in indices])
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    if vertex_array.ndim != 2 or vertex_array.shape[1:] != (3,) or len(vertex_array) == 0:
        raise ValueError(f"OBJ contains no valid vertices: {path}")
    if face_array.ndim != 2 or face_array.shape[1:] != (3,) or len(face_array) == 0:
        raise ValueError(f"OBJ contains no triangular faces: {path}")
    if not np.isfinite(vertex_array).all():
        raise ValueError(f"OBJ contains non-finite vertices: {path}")
    if face_array.min() < 0 or face_array.max() >= len(vertex_array):
        raise ValueError(f"OBJ contains invalid face indices: {path}")
    return vertex_array, face_array


def sample_mesh_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    count: int,
    seed: int,
) -> np.ndarray:
    """Draw deterministic area-weighted, uniform barycentric surface samples."""
    triangles = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5
    valid = np.isfinite(areas) & (areas > 0.0)
    if not np.any(valid):
        raise ValueError("Mesh has no finite, non-degenerate triangle area")
    valid_triangles = triangles[valid]
    probabilities = areas[valid] / areas[valid].sum()
    rng = np.random.default_rng(seed)
    selected = valid_triangles[rng.choice(len(valid_triangles), size=count, p=probabilities)]
    barycentric = rng.random((count, 2))
    reflected = barycentric.sum(axis=1) > 1.0
    barycentric[reflected] = 1.0 - barycentric[reflected]
    return (
        selected[:, 0]
        + barycentric[:, :1] * (selected[:, 1] - selected[:, 0])
        + barycentric[:, 1:] * (selected[:, 2] - selected[:, 0])
    )


def nearest_neighbor_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return exact Euclidean nearest-neighbour distances using Open3D's KD-tree."""
    import open3d as o3d

    source_array = np.asarray(source, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    for name, values in (("source", source_array), ("target", target_array)):
        if values.ndim != 2 or values.shape[1:] != (3,) or len(values) == 0:
            raise ValueError(f"{name} points must have shape (N, 3) with N > 0")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} points contain non-finite values")
    source_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source_array))
    target_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_array))
    distances = np.asarray(source_cloud.compute_point_cloud_distance(target_cloud))
    if distances.shape != (len(source_array),) or not np.isfinite(distances).all():
        raise RuntimeError("Open3D returned invalid nearest-neighbour distances")
    return distances


def compute_geometry_metrics(
    prediction_points: np.ndarray, ground_truth_points: np.ndarray
) -> dict[str, float]:
    prediction_to_truth = nearest_neighbor_distances(prediction_points, ground_truth_points)
    truth_to_prediction = nearest_neighbor_distances(ground_truth_points, prediction_points)
    prediction_mean = float(prediction_to_truth.mean())
    truth_mean = float(truth_to_prediction.mean())
    return {
        "prediction_to_ground_truth_mean": prediction_mean,
        "prediction_to_ground_truth_p95": float(
            np.quantile(prediction_to_truth, 0.95, method="linear")
        ),
        "prediction_to_ground_truth_max": float(prediction_to_truth.max()),
        "ground_truth_to_prediction_mean": truth_mean,
        "ground_truth_to_prediction_p95": float(
            np.quantile(truth_to_prediction, 0.95, method="linear")
        ),
        "ground_truth_to_prediction_max": float(truth_to_prediction.max()),
        "chamfer_l1_symmetric_mean": 0.5 * (prediction_mean + truth_mean),
        "point_distance_prediction_to_ground_truth_mean": prediction_mean,
    }


def compute_dimension_metrics(
    prediction_vertices: np.ndarray,
    ground_truth_vertices: np.ndarray,
    *,
    length_axis: str,
    width_axis: str,
) -> dict[str, dict[str, float | str]]:
    def metric(axis: str) -> dict[str, float | str]:
        index = AXIS_INDEX[axis]
        prediction = float(np.ptp(prediction_vertices[:, index]))
        truth = float(np.ptp(ground_truth_vertices[:, index]))
        if not np.isfinite(prediction) or not np.isfinite(truth) or truth <= 0.0:
            raise ValueError(f"Dimension axis {axis} must have finite prediction and positive truth extent")
        signed = prediction - truth
        return {
            "axis": axis,
            "prediction": prediction,
            "ground_truth": truth,
            "signed_error": signed,
            "absolute_error": abs(signed),
            "absolute_percent_error": abs(signed) / truth * 100.0,
        }

    return {"foot_length": metric(length_axis), "foot_width": metric(width_axis)}


def _scaled(values: Mapping[str, float], scale: float) -> dict[str, float]:
    return {key: float(value) * scale for key, value in values.items()}


def _scaled_dimensions(
    values: Mapping[str, Mapping[str, float | str]], scale: float
) -> dict[str, dict[str, float | str]]:
    result: dict[str, dict[str, float | str]] = {}
    for name, metric in values.items():
        result[name] = {
            key: value if key in {"axis", "absolute_percent_error"} else float(value) * scale
            for key, value in metric.items()
        }
    return result


def _mesh_summary(vertices: np.ndarray, faces: np.ndarray) -> dict[str, object]:
    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "bounds_min_m": vertices.min(axis=0).tolist(),
        "bounds_max_m": vertices.max(axis=0).tolist(),
        "extent_m": np.ptp(vertices, axis=0).tolist(),
        "finite": bool(np.isfinite(vertices).all()),
    }


def _environment() -> dict[str, object]:
    import open3d
    import torch

    try:
        driver = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        driver = None
    relevant_variables = {
        name: os.environ.get(name)
        for name in (
            "CONDA_DEFAULT_ENV",
            "CONDA_PREFIX",
            "CUDA_HOME",
            "CUDA_PATH",
            "CUDA_VISIBLE_DEVICES",
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONNOUSERSITE",
        )
    }
    return {
        "conda_environment": Path(sys.prefix).name,
        "conda_prefix": sys.prefix,
        "working_directory": str(Path.cwd().resolve()),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "open3d": open3d.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nvidia_driver": driver,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nearest_neighbour_backend": "Open3D compute_point_cloud_distance (KD-tree, CPU)",
        "relevant_environment_variables": relevant_variables,
    }


def write_process_log(
    path: Path,
    *,
    status: str,
    started_at: str,
    ended_at: str,
    duration_seconds: float,
    command: str,
    stdout: str,
    stderr: str,
    warnings_text: str,
    checkpoint_evidence: Mapping[str, str],
    exit_code: int | str | None = None,
) -> Path:
    serialized = render_process_log(
        status=status,
        started_at=started_at,
        ended_at=ended_at,
        duration_seconds=duration_seconds,
        command=command,
        stdout=stdout,
        stderr=stderr,
        warnings_text=warnings_text,
        checkpoint_evidence=checkpoint_evidence,
        exit_code=exit_code,
    )
    write_utf8_exact(path, serialized)
    return path


def render_process_log(
    *,
    status: str,
    started_at: str,
    ended_at: str,
    duration_seconds: float,
    command: str,
    stdout: str,
    stderr: str,
    warnings_text: str,
    checkpoint_evidence: Mapping[str, str],
    exit_code: int | str | None = None,
) -> str:
    if status not in {"PASS", "FAIL"}:
        raise ValueError("Process log status must be PASS or FAIL")
    if exit_code is None:
        exit_code = 0 if status == "PASS" else 1
    marker = "SUCCESS" if status == "PASS" else "FAIL"
    lines = [
        f"status={status}",
        f"exit_code={exit_code}",
        f"started_at={started_at}",
        f"ended_at={ended_at}",
        f"duration_seconds={duration_seconds:.6f}",
        f"working_directory={Path.cwd().resolve()}",
        f"command={command}",
        f"toc_checkpoint_sha256={checkpoint_evidence.get('toc', 'unavailable')}",
        f"find_checkpoint_sha256={checkpoint_evidence.get('find', 'unavailable')}",
        "[stdout]",
        stdout.rstrip(),
        "[stderr]",
        stderr.rstrip(),
        "[warnings]",
        warnings_text.rstrip() or "none",
        f"PHASE8_BASELINE_STATUS={marker}",
        "",
    ]
    return "\n".join(lines)


def write_utf8_exact(path: Path, content: str) -> None:
    """Write the exact UTF-8 bytes used by precomputed artifact records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))


def prepare_attempt_log(path: Path) -> Path:
    resolved = path.resolve()
    attempts_root = (PROJECT_ROOT / "outputs" / "focus_baseline" / "attempt_logs").resolve()
    if resolved.parent != attempts_root:
        raise ValueError(f"Phase 8 attempt log must be a direct child of {attempts_root}")
    if resolved.exists():
        raise ValueError(f"Phase 8 attempt log already exists and will not be overwritten: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def capture_subprocess(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run the worker as a real child process and retain its exact text streams."""
    return subprocess.run(
        list(command),
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def run_baseline(
    config_path: Path,
    results_path: Path,
    attempt_log_path: Path,
    *,
    worker_mode: bool = False,
) -> dict[str, object]:
    config_path = config_path.resolve()
    results_path = results_path.resolve()
    attempt_log_path = prepare_attempt_log(attempt_log_path)
    start_wall = datetime.now().astimezone()
    started = time.perf_counter()
    command = subprocess.list2cmdline([sys.executable, *sys.argv])
    output_dir: Path | None = None
    log_path: Path | None = None
    checkpoint_evidence = {"toc": "unavailable", "find": "unavailable"}
    caught_warnings: list[warnings.WarningMessage] = []
    try:
        config = load_and_validate_config(config_path)
        if results_path.exists():
            raise ValueError(
                f"Phase 8 results file already exists and will not be overwritten: {results_path}"
            )
        _require_child(
            results_path, PROJECT_ROOT / "experiments" / "focus_baseline", field="results"
        )
        output_dir = prepare_empty_output_dir(config["output_dir"])
        expected_attempt_log = (
            PROJECT_ROOT
            / "outputs"
            / "focus_baseline"
            / "attempt_logs"
            / f"{output_dir.name}.log"
        ).resolve()
        if attempt_log_path != expected_attempt_log:
            raise ValueError(
                f"Phase 8 attempt log must use the output run name: {expected_attempt_log}"
            )
        log_path = output_dir / "log.txt"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prediction_path = _resolve_project_path(
                config["reconstruction_mesh"], field="reconstruction_mesh"
            )
            truth_path = _resolve_project_path(
                config["ground_truth_mesh"], field="ground_truth_mesh"
            )
            prediction_vertices, prediction_faces = load_triangular_obj(prediction_path)
            truth_vertices, truth_faces = load_triangular_obj(truth_path)
            sampling = config["sampling"]
            assert isinstance(sampling, Mapping)
            count = int(sampling["surface_points_per_mesh"])
            seed = int(sampling["seed"])
            prediction_points = sample_mesh_surface(
                prediction_vertices, prediction_faces, count=count, seed=seed
            )
            truth_points = sample_mesh_surface(
                truth_vertices, truth_faces, count=count, seed=seed + 1
            )
            geometry_m = compute_geometry_metrics(prediction_points, truth_points)
            dimensions = config["dimensions"]
            assert isinstance(dimensions, Mapping)
            dimensions_m = compute_dimension_metrics(
                prediction_vertices,
                truth_vertices,
                length_axis=str(dimensions["length_axis"]),
                width_axis=str(dimensions["width_axis"]),
            )
            scale = float(config["report_scale"])
            phase7_path = _resolve_project_path(
                config["phase7_results"], field="phase7_results"
            )
            phase7 = json.loads(phase7_path.read_text(encoding="utf-8"))
            if phase7.get("status") != "PASS":
                raise RuntimeError("Phase 7 tracked result is not PASS")
            checkpoint_evidence = {
                "toc": phase7["checkpoints"]["toc"]["sha256"],
                "find": phase7["checkpoints"]["find"]["sha256"],
            }
            environment = _environment()
            caught_warnings = list(caught)
        ended = time.perf_counter()
        end_wall = datetime.now().astimezone()
        metrics = {
            "schema_version": 1,
            "phase": 8,
            "status": "PASS",
            "sample_id": config["sample_id"],
            "evaluation_contract": build_evaluation_contract(config),
            "run": {
                "started_at": start_wall.isoformat(),
                "ended_at": end_wall.isoformat(),
                "duration_seconds": ended - started,
                "command": command,
                "attempt_log": _display_path(attempt_log_path),
            },
            "inputs": {
                "reconstruction": {**_record(prediction_path), **_mesh_summary(prediction_vertices, prediction_faces)},
                "ground_truth": {**_record(truth_path), **_mesh_summary(truth_vertices, truth_faces)},
                "phase7_results": _record(phase7_path),
            },
            "models": {
                "focus_commit": phase7["models"]["focus_commit"],
                "find_tree": phase7["models"]["find_tree"],
                "toc_checkpoint_sha256": phase7["checkpoints"]["toc"]["sha256"],
                "find_checkpoint_sha256": phase7["checkpoints"]["find"]["sha256"],
            },
            "environment": environment,
            "geometry": {
                "meters": geometry_m,
                "millimeters": _scaled(geometry_m, scale),
            },
            "dimensions": {
                "meters": dimensions_m,
                "millimeters": _scaled_dimensions(dimensions_m, scale),
            },
            "limitations": [
                "Single Foot3D Multiview sample; this is not a dataset-level accuracy estimate.",
                "The ground-truth scan extends farther up the ankle than the parametric FIND reconstruction, and that mismatch is included in surface distance.",
                "The meter scale comes from calibrated Foot3D coordinates; no RGB-only or A4 scale estimation is introduced.",
                "Axis-aligned length/width are baseline extents, not anatomical landmark measurements.",
            ],
        }
        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stdout_text = json.dumps(
            {
                "status": "PASS",
                "sample_id": config["sample_id"],
                "chamfer_l1_mm": metrics["geometry"]["millimeters"][
                    "chamfer_l1_symmetric_mean"
                ],
                "point_distance_mm": metrics["geometry"]["millimeters"][
                    "point_distance_prediction_to_ground_truth_mean"
                ],
                "foot_length_absolute_error_mm": metrics["dimensions"]["millimeters"][
                    "foot_length"
                ]["absolute_error"],
                "foot_width_absolute_error_mm": metrics["dimensions"]["millimeters"][
                    "foot_width"
                ]["absolute_error"],
            },
            indent=2,
            allow_nan=False,
        )
        warning_text = "\n".join(
            f"{item.category.__name__}: {item.message}" for item in caught_warnings
        ) or "none"
        assert log_path is not None
        write_process_log(
            log_path,
            status="PASS",
            started_at=start_wall.isoformat(),
            ended_at=end_wall.isoformat(),
            duration_seconds=ended - started,
            command=command,
            stdout=stdout_text + "\nPHASE8_BASELINE_STATUS=SUCCESS\n",
            stderr="",
            warnings_text=warning_text,
            checkpoint_evidence=checkpoint_evidence,
        )
        evidence_dir = PROJECT_ROOT / "experiments" / "focus_baseline"
        results = {
            **metrics,
            "config": _record(config_path),
            "experiment_evidence": {
                "command": _record(evidence_dir / "command.txt"),
                "environment": _record(evidence_dir / "environment.txt"),
            },
            "outputs": {
                "output_dir": _display_path(output_dir),
                "metrics": _record(metrics_path),
                "log": _record(log_path),
                "attempt_log": {"path": _display_path(attempt_log_path)},
            },
        }
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        attempt_end = datetime.now().astimezone()
        attempt_ended = time.perf_counter()
        if not worker_mode:
            write_process_log(
                attempt_log_path,
                status="PASS",
                started_at=start_wall.isoformat(),
                ended_at=attempt_end.isoformat(),
                duration_seconds=attempt_ended - started,
                command=command,
                stdout=stdout_text + "\nPHASE8_BASELINE_STATUS=SUCCESS\n",
                stderr="",
                warnings_text=warning_text,
                checkpoint_evidence=checkpoint_evidence,
            )
        sys.stdout.write(stdout_text + "\nPHASE8_BASELINE_STATUS=SUCCESS\n")
        return results
    except Exception:
        ended_at = datetime.now().astimezone()
        failure = traceback.format_exc()
        warning_text = "\n".join(
            f"{item.category.__name__}: {item.message}" for item in caught_warnings
        ) or "none"
        if not worker_mode:
            write_process_log(
                attempt_log_path,
                status="FAIL",
                started_at=start_wall.isoformat(),
                ended_at=ended_at.isoformat(),
                duration_seconds=time.perf_counter() - started,
                command=command,
                stdout="",
                stderr=failure,
                warnings_text=warning_text,
                checkpoint_evidence=checkpoint_evidence,
            )
        if log_path is not None and not log_path.exists():
            write_process_log(
                log_path,
                status="FAIL",
                started_at=start_wall.isoformat(),
                ended_at=ended_at.isoformat(),
                duration_seconds=time.perf_counter() - started,
                command=command,
                stdout="",
                stderr=failure,
                warnings_text=warning_text,
                checkpoint_evidence=checkpoint_evidence,
            )
        raise


def _checkpoint_evidence_from_config(config_path: Path) -> dict[str, str]:
    evidence = {"toc": "unavailable", "find": "unavailable"}
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        phase7_path = _resolve_project_path(config["phase7_results"], field="phase7_results")
        phase7 = json.loads(phase7_path.read_text(encoding="utf-8"))
        evidence = {
            "toc": str(phase7["checkpoints"]["toc"]["sha256"]),
            "find": str(phase7["checkpoints"]["find"]["sha256"]),
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, yaml.YAMLError):
        pass
    return evidence


def _record_bytes(path: Path, content: str) -> dict[str, object]:
    encoded = content.encode("utf-8")
    return {
        "path": _display_path(path),
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _finalize_launcher_evidence(
    *,
    config_path: Path,
    results_path: Path,
    attempt_record: Mapping[str, object],
    launcher_command: str,
    worker_command: str,
    return_code: int,
    launcher_started_at: str,
    worker_completed_at: str,
    worker_duration_seconds: float,
) -> None:
    config = load_and_validate_config(config_path)
    output_dir = _resolve_project_path(config["output_dir"], field="output_dir")
    metrics_path = output_dir / "metrics.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    previous_run = metrics.get("run")
    if not isinstance(previous_run, Mapping):
        raise RuntimeError("Worker metrics are missing run evidence")
    final_run = {
        "launcher_started_at": launcher_started_at,
        "worker_completed_at": worker_completed_at,
        "worker_duration_seconds": worker_duration_seconds,
        "command": launcher_command,
        "worker_command": worker_command,
        "return_code": return_code,
        "attempt_log": attempt_record["path"],
        "evaluation_started_at": previous_run["started_at"],
        "evaluation_ended_at": previous_run["ended_at"],
        "evaluation_duration_seconds": previous_run["duration_seconds"],
    }
    metrics["run"] = final_run
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for key in (
        "schema_version",
        "phase",
        "status",
        "sample_id",
        "evaluation_contract",
        "run",
        "inputs",
        "models",
        "environment",
        "geometry",
        "dimensions",
        "limitations",
    ):
        results[key] = metrics[key]
    outputs = results.get("outputs")
    if not isinstance(outputs, dict):
        raise RuntimeError("Worker results are missing output records")
    outputs["metrics"] = _record(metrics_path)
    outputs["attempt_log"] = dict(attempt_record)
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def launch_baseline(config_path: Path, results_path: Path, attempt_log_path: Path) -> int:
    """Launch the evaluator as a child process and bind its real process evidence."""
    config_path = config_path.resolve()
    results_path = results_path.resolve()
    attempt_log_path = prepare_attempt_log(attempt_log_path)
    started_at = datetime.now().astimezone()
    started = time.perf_counter()
    launcher_command = subprocess.list2cmdline([sys.executable, *sys.argv])
    script = Path(__file__).resolve()
    worker_argv = [
        sys.executable,
        str(script),
        "--worker",
        "--config",
        str(config_path),
        "--results",
        str(results_path),
        "--attempt-log",
        str(attempt_log_path),
    ]
    worker_command = subprocess.list2cmdline(worker_argv)
    checkpoints = _checkpoint_evidence_from_config(config_path)
    try:
        completed = capture_subprocess(worker_argv)
    except OSError:
        ended_at = datetime.now().astimezone()
        failure = traceback.format_exc()
        write_process_log(
            attempt_log_path,
            status="FAIL",
            exit_code="not_started",
            started_at=started_at.isoformat(),
            ended_at=ended_at.isoformat(),
            duration_seconds=time.perf_counter() - started,
            command=launcher_command,
            stdout="",
            stderr=failure,
            warnings_text="none",
            checkpoint_evidence=checkpoints,
        )
        sys.stderr.write(failure)
        return 1

    worker_completed_at = datetime.now().astimezone()
    worker_duration = time.perf_counter() - started
    status = "PASS" if completed.returncode == 0 else "FAIL"
    log_text = render_process_log(
        status=status,
        exit_code=completed.returncode,
        started_at=started_at.isoformat(),
        ended_at=worker_completed_at.isoformat(),
        duration_seconds=worker_duration,
        command=launcher_command,
        stdout=completed.stdout,
        stderr=completed.stderr,
        warnings_text="none (outer launcher); worker warnings are preserved in the child run log",
        checkpoint_evidence=checkpoints,
    )
    if completed.returncode == 0:
        attempt_record = _record_bytes(attempt_log_path, log_text)
        try:
            _finalize_launcher_evidence(
                config_path=config_path,
                results_path=results_path,
                attempt_record=attempt_record,
                launcher_command=launcher_command,
                worker_command=worker_command,
                return_code=completed.returncode,
                launcher_started_at=started_at.isoformat(),
                worker_completed_at=worker_completed_at.isoformat(),
                worker_duration_seconds=worker_duration,
            )
        except Exception:
            log_text = render_process_log(
                status="FAIL",
                exit_code=1,
                started_at=started_at.isoformat(),
                ended_at=datetime.now().astimezone().isoformat(),
                duration_seconds=time.perf_counter() - started,
                command=launcher_command,
                stdout=completed.stdout,
                stderr=completed.stderr + traceback.format_exc(),
                warnings_text="none (outer launcher)",
                checkpoint_evidence=checkpoints,
            )
            write_utf8_exact(attempt_log_path, log_text)
            sys.stdout.write(completed.stdout)
            sys.stderr.write(completed.stderr + traceback.format_exc())
            return 1
    write_utf8_exact(attempt_log_path, log_text)
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return completed.returncode


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--attempt-log", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        run_baseline(args.config, args.results, args.attempt_log, worker_mode=True)
        return 0
    return launch_baseline(args.config, args.results, args.attempt_log)


if __name__ == "__main__":
    raise SystemExit(main())
