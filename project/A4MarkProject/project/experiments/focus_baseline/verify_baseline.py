"""Independently recompute and verify the persisted Phase 8 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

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


def resolve_project_path(value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{field} path is absent")
    path = Path(value)
    resolved = path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    root = PROJECT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"{field} must remain inside the project root")
    return resolved


def _require_child(path: Path, parent: Path, *, field: str, direct: bool = False) -> None:
    resolved = path.resolve()
    parent = parent.resolve()
    valid = resolved.parent == parent if direct else parent in resolved.parents
    if not valid:
        relation = "direct child" if direct else "child"
        raise RuntimeError(f"{field} must be a {relation} of {parent}")


def resolve_record_path(value: object) -> Path:
    return resolve_project_path(value, field="artifact record")


def assert_file_record(record: Mapping[str, object]) -> Path:
    path = resolve_project_path(record.get("path"), field="artifact record")
    if not path.is_file() or path.stat().st_size != record.get("bytes"):
        raise RuntimeError(f"File size mismatch for {path}")
    actual = sha256_file(path)
    if actual != record.get("sha256"):
        raise RuntimeError(f"SHA256 mismatch for {path}: {actual}")
    return path


def validate_path_contract(
    config: Mapping[str, object],
    inputs: Mapping[str, object],
    outputs: Mapping[str, object],
) -> dict[str, Path]:
    """Bind every result path to its frozen config field and allowed project scope."""
    configured_output = resolve_project_path(config.get("output_dir"), field="config.output_dir")
    _require_child(
        configured_output,
        PROJECT_ROOT / "outputs" / "focus_baseline",
        field="config.output_dir",
    )
    recorded_output = resolve_project_path(outputs.get("output_dir"), field="outputs.output_dir")
    if recorded_output != configured_output:
        raise RuntimeError("outputs.output_dir differs from config.output_dir")

    resolved: dict[str, Path] = {"output_dir": configured_output}
    for name in ("metrics", "log"):
        record = outputs.get(name)
        if not isinstance(record, Mapping):
            raise RuntimeError(f"outputs.{name} record is absent")
        path = resolve_project_path(record.get("path"), field=f"outputs.{name}")
        _require_child(path, configured_output, field=f"{name} output_dir", direct=True)
        resolved[name] = path
    attempt_record = outputs.get("attempt_log")
    if not isinstance(attempt_record, Mapping):
        raise RuntimeError("outputs.attempt_log record is absent")
    attempt_log = resolve_project_path(
        attempt_record.get("path"), field="outputs.attempt_log"
    )
    _require_child(
        attempt_log,
        PROJECT_ROOT / "outputs" / "focus_baseline" / "attempt_logs",
        field="attempt_log",
        direct=True,
    )
    expected_attempt_log = (
        PROJECT_ROOT
        / "outputs"
        / "focus_baseline"
        / "attempt_logs"
        / f"{configured_output.name}.log"
    ).resolve()
    if attempt_log != expected_attempt_log:
        raise RuntimeError(f"outputs.attempt_log is not the canonical attempt log: {expected_attempt_log}")
    resolved["attempt_log"] = attempt_log

    scope = {
        "reconstruction": PROJECT_ROOT / "outputs",
        "ground_truth": PROJECT_ROOT / "datasets",
        "phase7_results": PROJECT_ROOT / "experiments" / "focus_find_demo",
    }
    config_fields = {
        "reconstruction": "reconstruction_mesh",
        "ground_truth": "ground_truth_mesh",
        "phase7_results": "phase7_results",
    }
    for name, config_field in config_fields.items():
        record = inputs.get(name)
        if not isinstance(record, Mapping):
            raise RuntimeError(f"inputs.{name} record is absent")
        configured = resolve_project_path(config.get(config_field), field=f"config.{config_field}")
        recorded = resolve_project_path(record.get("path"), field=f"inputs.{name}")
        _require_child(configured, scope[name], field=f"config.{config_field}")
        if recorded != configured:
            raise RuntimeError(f"inputs.{name} path differs from config.{config_field}")
        resolved[name] = recorded
    return resolved


def expected_evaluation_contract(config: Mapping[str, object]) -> dict[str, object]:
    if config.get("schema_version") != 1 or config.get("phase") != 8:
        raise RuntimeError("Phase 8 config schema_version/phase differs from the frozen contract")
    if config.get("alignment") != "none_shared_dataset_coordinates":
        raise RuntimeError("Phase 8 alignment differs from the frozen contract")
    if config.get("coordinate_unit") != "meter":
        raise RuntimeError("Phase 8 coordinate_unit must be meter")
    if config.get("report_unit") != "millimeter" or config.get("report_scale") != 1000.0:
        raise RuntimeError("Phase 8 report_unit/report_scale must be millimeter/1000")
    sampling = config.get("sampling")
    geometry = config.get("geometry")
    dimensions = config.get("dimensions")
    if not isinstance(sampling, Mapping) or not isinstance(geometry, Mapping) or not isinstance(
        dimensions, Mapping
    ):
        raise RuntimeError("Phase 8 config contract mappings are absent")
    if sampling.get("method") != "triangle_area_weighted_uniform_barycentric":
        raise RuntimeError("Phase 8 sampling.method differs from the frozen contract")
    count = sampling.get("surface_points_per_mesh")
    seed_value = sampling.get("seed")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise RuntimeError("Phase 8 surface sample count must be a positive integer")
    if not isinstance(seed_value, int) or isinstance(seed_value, bool) or seed_value < 0:
        raise RuntimeError("Phase 8 sampling seed must be a non-negative integer")
    expected_geometry = {
        "chamfer": "symmetric_mean_euclidean_l1",
        "point_distance": "prediction_to_ground_truth_mean_euclidean",
        "nearest_neighbour_backend": "open3d_kdtree_cpu",
    }
    if dict(geometry) != expected_geometry:
        raise RuntimeError("Phase 8 geometry config differs from the frozen contract")
    if dimensions.get("method") != "axis_aligned_full_extent":
        raise RuntimeError("Phase 8 dimension method differs from the frozen contract")
    if dimensions.get("length_axis") != "x" or dimensions.get("width_axis") != "y":
        raise RuntimeError("Phase 8 dimension axes differ from the frozen x/y contract")
    seed = int(seed_value)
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
            **expected_geometry,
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


def validate_semantic_contract(
    config: Mapping[str, object],
    results: Mapping[str, object],
    phase7: Mapping[str, object],
) -> dict[str, object]:
    contract = expected_evaluation_contract(config)
    if results.get("evaluation_contract") != contract:
        raise RuntimeError("Phase 8 evaluation_contract differs from the frozen config")
    if phase7.get("status") != "PASS":
        raise RuntimeError("Frozen Phase 7 result is not PASS")
    phase7_models = phase7.get("models")
    phase7_checkpoints = phase7.get("checkpoints")
    if not isinstance(phase7_models, Mapping) or not isinstance(phase7_checkpoints, Mapping):
        raise RuntimeError("Frozen Phase 7 model/checkpoint evidence is absent")
    for forbidden_true in (
        "focus_network_modified",
        "find_network_modified",
        "checkpoint_modified",
        "loss_modified",
        "training_performed",
    ):
        if phase7_models.get(forbidden_true) is not False:
            raise RuntimeError(f"Frozen Phase 7 violates scope: {forbidden_true}")
    expected_models = {
        "focus_commit": phase7_models["focus_commit"],
        "find_tree": phase7_models["find_tree"],
        "toc_checkpoint_sha256": phase7_checkpoints["toc"]["sha256"],
        "find_checkpoint_sha256": phase7_checkpoints["find"]["sha256"],
    }
    if results.get("models") != expected_models:
        raise RuntimeError("Phase 8 model/checkpoint evidence differs from frozen Phase 7")
    return expected_models


def independently_load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise RuntimeError(f"Non-triangular face in {path}")
                faces.append([int(value.split("/", 1)[0]) - 1 for value in fields[1:4]])
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    if vertex_array.ndim != 2 or vertex_array.shape[1:] != (3,) or len(vertex_array) == 0:
        raise RuntimeError(f"No vertices in {path}")
    if face_array.ndim != 2 or face_array.shape[1:] != (3,) or len(face_array) == 0:
        raise RuntimeError(f"No triangular faces in {path}")
    if not np.isfinite(vertex_array).all():
        raise RuntimeError(f"Non-finite vertices in {path}")
    if face_array.min() < 0 or face_array.max() >= len(vertex_array):
        raise RuntimeError(f"Invalid face indices in {path}")
    return vertex_array, face_array


def independently_sample_surface(
    vertices: np.ndarray, faces: np.ndarray, *, count: int, seed: int
) -> np.ndarray:
    triangles = vertices[faces]
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    ) / 2.0
    valid_indices = np.flatnonzero(np.isfinite(areas) & (areas > 0.0))
    if len(valid_indices) == 0:
        raise RuntimeError("Mesh has no valid surface area")
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        valid_indices,
        size=count,
        p=areas[valid_indices] / areas[valid_indices].sum(),
    )
    selected = triangles[selected_indices]
    weights = rng.random((count, 2))
    outside = weights[:, 0] + weights[:, 1] > 1.0
    weights[outside, :] = 1.0 - weights[outside, :]
    return selected[:, 0] + weights[:, 0, None] * (
        selected[:, 1] - selected[:, 0]
    ) + weights[:, 1, None] * (selected[:, 2] - selected[:, 0])


def independently_nearest_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    import open3d as o3d

    source_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source))
    target_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    distances = np.asarray(source_cloud.compute_point_cloud_distance(target_cloud))
    if distances.shape != (len(source),) or not np.isfinite(distances).all():
        raise RuntimeError("Independent nearest-neighbour computation failed")
    return distances


def independent_geometry_metrics(
    prediction_points: np.ndarray, ground_truth_points: np.ndarray
) -> dict[str, float]:
    prediction_to_truth = independently_nearest_distances(prediction_points, ground_truth_points)
    truth_to_prediction = independently_nearest_distances(ground_truth_points, prediction_points)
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
        "chamfer_l1_symmetric_mean": (prediction_mean + truth_mean) / 2.0,
        "point_distance_prediction_to_ground_truth_mean": prediction_mean,
    }


def _assert_close_mapping(
    actual: Mapping[str, object], expected: Mapping[str, object], *, label: str
) -> None:
    if set(actual) != set(expected):
        raise RuntimeError(f"{label} metric keys differ")
    for key, value in actual.items():
        if not np.isclose(float(value), float(expected[key]), rtol=1e-10, atol=1e-12):
            raise RuntimeError(
                f"{label}.{key} mismatch: recomputed={value}, persisted={expected[key]}"
            )


def _independent_dimensions(
    prediction: np.ndarray,
    truth: np.ndarray,
    *,
    length_axis: str,
    width_axis: str,
) -> dict[str, dict[str, float | str]]:
    result: dict[str, dict[str, float | str]] = {}
    for label, axis in (("foot_length", length_axis), ("foot_width", width_axis)):
        index = AXIS_INDEX[axis]
        predicted_value = float(prediction[:, index].max() - prediction[:, index].min())
        truth_value = float(truth[:, index].max() - truth[:, index].min())
        if not np.isfinite(predicted_value) or not np.isfinite(truth_value) or truth_value <= 0.0:
            raise RuntimeError(f"Invalid dimension extent on axis {axis}")
        signed = predicted_value - truth_value
        result[label] = {
            "axis": axis,
            "prediction": predicted_value,
            "ground_truth": truth_value,
            "signed_error": signed,
            "absolute_error": abs(signed),
            "absolute_percent_error": abs(signed) / truth_value * 100.0,
        }
    return result


def _assert_dimensions(
    actual: Mapping[str, Mapping[str, object]],
    expected: Mapping[str, Mapping[str, object]],
    *,
    label: str,
) -> None:
    if set(actual) != {"foot_length", "foot_width"} or set(expected) != set(actual):
        raise RuntimeError(f"{label} dimension keys differ")
    for metric_name in actual:
        if actual[metric_name]["axis"] != expected[metric_name]["axis"]:
            raise RuntimeError(f"{label}.{metric_name}.axis mismatch")
        _assert_close_mapping(
            {key: value for key, value in actual[metric_name].items() if key != "axis"},
            {key: value for key, value in expected[metric_name].items() if key != "axis"},
            label=f"{label}.{metric_name}",
        )


def verify(config_path: Path, results_path: Path) -> dict[str, object]:
    config_path = config_path.resolve()
    results_path = results_path.resolve()
    experiment_dir = (PROJECT_ROOT / "experiments" / "focus_baseline").resolve()
    _require_child(config_path, experiment_dir, field="config", direct=True)
    _require_child(results_path, experiment_dir, field="results", direct=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(results, dict):
        raise RuntimeError("Phase 8 YAML/JSON root must be a mapping")
    if config.get("phase") != 8 or results.get("phase") != 8 or results.get("status") != "PASS":
        raise RuntimeError("Phase 8 status/schema is invalid")
    if results.get("sample_id") != config.get("sample_id") or results.get("sample_id") != "0037":
        raise RuntimeError("Phase 8 sample identity differs")
    if config.get("alignment") != "none_shared_dataset_coordinates":
        raise RuntimeError("Phase 8 unexpectedly contains post-hoc alignment")
    if config.get("report_scale") != 1000.0:
        raise RuntimeError("Phase 8 report scale differs from meter-to-millimeter conversion")

    config_record = results.get("config")
    if not isinstance(config_record, Mapping) or assert_file_record(config_record) != config_path:
        raise RuntimeError("Phase 8 config record differs from the requested config")
    outputs = results.get("outputs")
    inputs = results.get("inputs")
    if not isinstance(outputs, Mapping) or not isinstance(inputs, Mapping):
        raise RuntimeError("Phase 8 artifact records are absent")
    paths = validate_path_contract(config, inputs, outputs)
    run = results.get("run")
    if not isinstance(run, Mapping) or resolve_project_path(
        run.get("attempt_log"), field="run.attempt_log"
    ) != paths["attempt_log"]:
        raise RuntimeError("run.attempt_log differs from outputs.attempt_log")
    metrics_path = assert_file_record(outputs["metrics"])
    log_path = assert_file_record(outputs["log"])
    attempt_log_path = assert_file_record(outputs["attempt_log"])
    if attempt_log_path != paths["attempt_log"]:
        raise RuntimeError("Phase 8 outer attempt log record path differs")
    prediction_path = assert_file_record(inputs["reconstruction"])
    truth_path = assert_file_record(inputs["ground_truth"])
    phase7_path = assert_file_record(inputs["phase7_results"])
    for path, expected_config_hash in (
        (prediction_path, config.get("reconstruction_sha256")),
        (truth_path, config.get("ground_truth_sha256")),
        (phase7_path, config.get("phase7_results_sha256")),
    ):
        if sha256_file(path) != expected_config_hash:
            raise RuntimeError(f"Config input hash differs for {path}")

    phase7 = json.loads(phase7_path.read_text(encoding="utf-8"))
    validate_semantic_contract(config, results, phase7)

    experiment_evidence = results.get("experiment_evidence")
    if not isinstance(experiment_evidence, Mapping):
        raise RuntimeError("Phase 8 command/environment evidence is absent")
    command_path = assert_file_record(experiment_evidence["command"])
    environment_path = assert_file_record(experiment_evidence["environment"])
    if command_path != experiment_dir / "command.txt" or environment_path != experiment_dir / "environment.txt":
        raise RuntimeError("Phase 8 command/environment evidence paths are unexpected")

    persisted_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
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
        if persisted_metrics.get(key) != results.get(key):
            raise RuntimeError(f"Tracked results differ from metrics.json at {key}")

    prediction_vertices, prediction_faces = independently_load_obj(prediction_path)
    truth_vertices, truth_faces = independently_load_obj(truth_path)
    sampling = config["sampling"]
    count = int(sampling["surface_points_per_mesh"])
    seed = int(sampling["seed"])
    prediction_points = independently_sample_surface(
        prediction_vertices, prediction_faces, count=count, seed=seed
    )
    truth_points = independently_sample_surface(
        truth_vertices, truth_faces, count=count, seed=seed + 1
    )
    recomputed_geometry_m = independent_geometry_metrics(prediction_points, truth_points)
    _assert_close_mapping(
        recomputed_geometry_m, results["geometry"]["meters"], label="geometry.meters"
    )
    recomputed_geometry_mm = {key: value * 1000.0 for key, value in recomputed_geometry_m.items()}
    _assert_close_mapping(
        recomputed_geometry_mm, results["geometry"]["millimeters"], label="geometry.millimeters"
    )

    dimensions = config["dimensions"]
    recomputed_dimensions_m = _independent_dimensions(
        prediction_vertices,
        truth_vertices,
        length_axis=str(dimensions["length_axis"]),
        width_axis=str(dimensions["width_axis"]),
    )
    _assert_dimensions(
        recomputed_dimensions_m, results["dimensions"]["meters"], label="dimensions.meters"
    )
    recomputed_dimensions_mm = {
        name: {
            key: value if key in {"axis", "absolute_percent_error"} else float(value) * 1000.0
            for key, value in metric.items()
        }
        for name, metric in recomputed_dimensions_m.items()
    }
    _assert_dimensions(
        recomputed_dimensions_mm,
        results["dimensions"]["millimeters"],
        label="dimensions.millimeters",
    )

    environment = results.get("environment")
    if not isinstance(environment, Mapping):
        raise RuntimeError("Phase 8 runtime environment evidence is absent")
    required_environment = {
        "conda_environment",
        "conda_prefix",
        "working_directory",
        "platform",
        "python_executable",
        "python",
        "numpy",
        "open3d",
        "torch",
        "torch_cuda",
        "cudnn",
        "nvidia_driver",
        "cuda_available",
        "gpu",
        "nearest_neighbour_backend",
        "relevant_environment_variables",
    }
    if not required_environment.issubset(environment):
        raise RuntimeError("Phase 8 runtime environment is incomplete")
    if environment["conda_environment"] != "a4scale-foot" or environment["cudnn"] is None:
        raise RuntimeError("Phase 8 runtime environment identity is invalid")
    if not isinstance(environment["relevant_environment_variables"], Mapping):
        raise RuntimeError("Phase 8 relevant environment variables are absent")
    command_lines = command_path.read_text(encoding="utf-8").splitlines()
    if not command_lines or command_lines[0].strip() != run.get("command"):
        raise RuntimeError("Phase 8 command.txt does not match the recorded launcher command")
    environment_text = environment_path.read_text(encoding="utf-8")
    environment_markers = (
        f"conda_environment={environment['conda_environment']}",
        f"python_executable={environment['python_executable']}",
        f"python={environment['python']}",
        f"torch={environment['torch']}",
        f"torch_cuda={environment['torch_cuda']}",
        f"cudnn={environment['cudnn']}",
        f"nvidia_driver={environment['nvidia_driver']}",
        f"numpy={environment['numpy']}",
        f"open3d={environment['open3d']}",
    )
    if any(marker not in environment_text for marker in environment_markers):
        raise RuntimeError("Phase 8 environment.txt is stale or incomplete")
    if run.get("return_code") != 0 or not isinstance(run.get("worker_command"), str):
        raise RuntimeError("Phase 8 launcher return-code/worker-command evidence is invalid")

    for label, path in (("run", log_path), ("attempt", attempt_log_path)):
        log = path.read_text(encoding="utf-8")
        required_markers = (
            "status=PASS",
            "exit_code=0",
            "duration_seconds=",
            "[stdout]",
            "[stderr]",
            "[warnings]",
            f"toc_checkpoint_sha256={results['models']['toc_checkpoint_sha256']}",
            f"find_checkpoint_sha256={results['models']['find_checkpoint_sha256']}",
            "PHASE8_BASELINE_STATUS=SUCCESS",
        )
        if any(marker not in log for marker in required_markers):
            raise RuntimeError(f"Phase 8 {label} log lacks recovery evidence")
        if any(marker in log for marker in ("Traceback", "Exception", "RuntimeWarning")):
            raise RuntimeError(f"Phase 8 {label} log contains a silent-failure marker")
    acceptance = {
        "phase": 8,
        "status": "PASS",
        "sample_id": "0037",
        "yaml_json_parse": "PASS",
        "artifact_hash_validation": "PASS",
        "independent_metric_recomputation": "PASS",
        "alignment": "none_shared_dataset_coordinates",
        "surface_points_per_mesh": count,
        "results": {
            "path": str(results_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "bytes": results_path.stat().st_size,
            "sha256": sha256_file(results_path),
        },
        "artifact_records": {
            "config": {
                "path": str(config_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "bytes": config_path.stat().st_size,
                "sha256": sha256_file(config_path),
            },
            "command": dict(experiment_evidence["command"]),
            "environment": dict(experiment_evidence["environment"]),
            "metrics": dict(outputs["metrics"]),
            "log": dict(outputs["log"]),
            "attempt_log": dict(outputs["attempt_log"]),
        },
        "geometry_mm": recomputed_geometry_mm,
        "dimensions_mm": recomputed_dimensions_mm,
    }
    output_dir = paths["output_dir"]
    acceptance_path = output_dir / "acceptance.json"
    serialized = json.dumps(acceptance, indent=2, allow_nan=False) + "\n"
    if acceptance_path.exists() and acceptance_path.read_text(encoding="utf-8") != serialized:
        raise RuntimeError("Existing Phase 8 acceptance evidence differs from recomputation")
    acceptance_path.write_text(serialized, encoding="utf-8")
    print(json.dumps(acceptance, indent=2, allow_nan=False))
    print("PHASE8_ARTIFACT_ACCEPTANCE=PASS")
    return acceptance


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    verify(args.config, args.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
