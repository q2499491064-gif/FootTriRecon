"""Validate real three-view foot shape reconstruction without metric scale."""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


from dataclasses import dataclass
import argparse
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.phase5_non_metric_reconstruction.non_metric_camera import (
    orient_portrait_views,
)

NON_METRIC_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "phase5_non_metric_reconstruction"
A4_FIRST_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "a4_first_validation"
REQUIRED_VIEWS = ("top", "medial", "lateral")
SCALE_STATUS = "UNAVAILABLE"
METRIC_MEASUREMENTS = "DISABLED"
NATIVE_UNIT = "native_find_arbitrary"
SCHEMA_VERSION = "phase5-non-metric-reconstruction-config-2"
# The official FOCUS preprocessor downsamples into a padded 480 x 640 frame.
# Requiring a 1080 px short side/2 MP here rejected sources which are still
# downsampled (never enlarged) by that runtime.  Keep the stricter shared
# capture contract untouched; Phase 5 only needs enough source pixels to avoid
# upsampling into FOCUS.
FOCUS_SOURCE_MIN_SHORT_SIDE_PX = 960
FOCUS_SOURCE_MIN_MEGAPIXELS = 1.5
# Make the official 100-pixel-per-view sample explicit and reproducible.  A
# real-data ablation at 500/1000 points increased A4 LOVO, penetration, and
# dimension error because it amplified systematic TOC bias; density is not a
# substitute for an independent silhouette/shape constraint.
FOCUS_OPTIMIZATION_SEED = 20260918
FOCUS_NUM_SAMPLES_PER_VIEW = 100
PREDICTION_FILES = (
    "rgb.png",
    "mask.png",
    "toc.png",
    "normal.png",
    "norm_unc.png",
    "toc_unc.png",
    "extra_preds.json",
)
STAGE_NAMES = (
    "S0",
    "S1",
    "S2",
    "S3",
    "A4_METRIC_RECOVERY",
    "ORIENTATION",
    "FOCUS",
    "TOC",
    "CAMERA",
    "FOCUS_O",
    "FIND",
    "MESH_VALIDATION",
    "EXPORT",
)


@dataclass(frozen=True)
class RuntimeDependencies:
    """Slow/external boundaries used by the validation runner."""

    predictor: Callable[[Path, Path, dict[str, object]], Path]
    camera_solver: Callable[[Path, Path], dict[str, object]]
    focus_pipeline_factory: Callable[[dict[str, object]], object]
    glb_converter: Callable[[Path, Path], Path]
    renderer: Callable[[Path, int, int], dict[str, Path]]


def _write_json(path: Path, value: Mapping[str, Any]) -> Path:
    destination = Path(path)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False, newline="\n"
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    temporary.replace(destination)
    return destination


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(config: Mapping[str, object] | str | Path) -> dict[str, object]:
    if isinstance(config, Mapping):
        values = dict(config)
    else:
        source = Path(config).resolve()
        if not source.is_file():
            raise ValueError(f"Non-metric configuration does not exist: {source}")
        values = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Non-metric configuration must contain a mapping")
    required = {
        "schema_version",
        "focus_python",
        "focus_root",
        "focus_runtime_script",
        "focus_predictor_script",
        "focus_toc_checkpoint",
        "timeout_seconds",
        "toc_batch_size",
        "max_abs_coordinate",
        "find",
    }
    if set(values) != required:
        missing = sorted(required.difference(values))
        unknown = sorted(set(values).difference(required))
        raise ValueError(
            f"Non-metric configuration fields differ from the contract; "
            f"missing={missing}, unknown={unknown}"
        )
    if values["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported non-metric configuration schema: {values['schema_version']}")
    for name in ("timeout_seconds", "max_abs_coordinate"):
        value = values[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or float(value) <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number")
    if type(values["toc_batch_size"]) is not int or values["toc_batch_size"] <= 0:
        raise ValueError("toc_batch_size must be a positive integer")
    find = values["find"]
    if not isinstance(find, Mapping):
        raise ValueError("find must contain a mapping")
    return values


def _require_runtime_assets(config: Mapping[str, object]) -> None:
    paths = {
        "FOCUS Python": Path(str(config["focus_python"])),
        "FOCUS root": Path(str(config["focus_root"])),
        "FOCUS runtime": Path(str(config["focus_runtime_script"])),
        "FOCUS predictor": Path(str(config["focus_predictor_script"])),
        "FOCUS TOC checkpoint": Path(str(config["focus_toc_checkpoint"])),
    }
    find = config["find"]
    assert isinstance(find, Mapping)
    paths["FIND root"] = Path(str(find.get("find_root")))
    paths["FIND checkpoint"] = Path(str(find.get("checkpoint_path")))
    invalid = []
    for name, path in paths.items():
        resolved = path if path.is_absolute() else PROJECT_ROOT / path
        if name.endswith("root"):
            exists = resolved.is_dir()
        else:
            exists = resolved.is_file()
        if not exists:
            invalid.append(f"{name}={resolved.resolve()}")
    if invalid:
        raise ValueError("Missing non-metric runtime asset(s): " + ", ".join(invalid))


def _source_paths(input_dir: Path) -> list[Path]:
    source = Path(input_dir).resolve()
    if not source.is_dir():
        raise ValueError(f"Three-view input directory does not exist: {source}")
    required = [source / f"{view}.jpg" for view in REQUIRED_VIEWS]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise ValueError("Missing required real phone view(s): " + ", ".join(missing))
    return required


def _freeze_input(source_paths: Sequence[Path], output_dir: Path) -> tuple[Path, dict[str, Any]]:
    sample_dir = output_dir / "input"
    rgb_dir = sample_dir / "rgb"
    rgb_dir.mkdir(parents=True)
    records: dict[str, Any] = {}
    for source in source_paths:
        destination = rgb_dir / source.name
        shutil.copy2(source, destination)
        source_hash = _sha256(source)
        frozen_hash = _sha256(destination)
        if source_hash != frozen_hash:
            raise RuntimeError(f"Frozen input differs from source: {source.name}")
        records[source.stem] = {
            "source_path": str(source),
            "frozen_path": str(destination.resolve()),
            "bytes": destination.stat().st_size,
            "sha256": frozen_hash,
        }
    manifest = {
        "schema_version": "phase5-non-metric-input-1",
        "input_type": "REAL_PHONE_THREE_VIEW",
        "view_count": len(records),
        "views": records,
        "copy_policy": "byte exact; no resize, crop, rotation, or recompression",
        "SCALE_STATUS": SCALE_STATUS,
        "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
    }
    _write_json(output_dir / "input_manifest.json", manifest)
    return sample_dir, manifest


def _inspect_frozen_input(sample_dir: Path) -> dict[str, Any]:
    from calibration.contracts import (
        MAX_CLIPPED_FRACTION,
        MIN_LUMINANCE_STDDEV,
    )

    views: dict[str, Any] = {}
    for view in REQUIRED_VIEWS:
        path = sample_dir / "rgb" / f"{view}.jpg"
        try:
            with Image.open(path) as source:
                orientation = source.getexif().get(274, 1)
                if orientation != 1:
                    raise ValueError(
                        f"{path.name} uses EXIF orientation {orientation}; "
                        "non-metric camera/image identity requires upright pixels"
                    )
                normalized = ImageOps.exif_transpose(source).convert("RGB")
                rgb = np.asarray(normalized, dtype=np.uint8)
        except (OSError, UnidentifiedImageError) as error:
            raise ValueError(f"Cannot decode required RGB image {path.name}: {error}") from error
        height, width = rgb.shape[:2]
        luminance = (
            0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        )
        clipped = float(np.mean(luminance <= 5.0) + np.mean(luminance >= 250.0))
        deviation = float(np.std(luminance))
        megapixels = width * height / 1_000_000
        if (
            min(width, height) < FOCUS_SOURCE_MIN_SHORT_SIDE_PX
            or megapixels < FOCUS_SOURCE_MIN_MEGAPIXELS
        ):
            raise ValueError(
                f"{path.name} fails image resolution validation: "
                f"short_side={min(width, height)}, megapixels={megapixels:.6f}"
            )
        if clipped > MAX_CLIPPED_FRACTION or deviation < MIN_LUMINANCE_STDDEV:
            raise ValueError(
                f"{path.name} fails exposure validation: "
                f"clipped_fraction={clipped:.6f}, luminance_stddev={deviation:.6f}"
            )
        views[view] = {
            "path": str(path.resolve()),
            "declared_view": view,
            "view_label_source": "fixed input filename supplied by capture owner",
            "size_wh": [width, height],
            "mode": "RGB",
            "exif_orientation": orientation,
            "megapixels": round(megapixels, 6),
            "clipped_fraction": round(clipped, 6),
            "luminance_stddev": round(deviation, 6),
        }
    report = {
        "status": "PASS",
        "view_count": 3,
        "views": views,
        "a4_detection_used": False,
        "metric_scale_used": False,
        "SCALE_STATUS": SCALE_STATUS,
        "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
    }
    _write_json(sample_dir.parent / "input_validation.json", report)
    return report


def _prediction_payload_hashes(prediction_dir: Path) -> dict[str, dict[str, object]]:
    """Hash only official predictor payloads, deliberately excluding cameras."""

    root = Path(prediction_dir).resolve()
    records: dict[str, dict[str, object]] = {}
    for view in REQUIRED_VIEWS:
        for filename in PREDICTION_FILES:
            path = root / view / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing or empty FOCUS prediction payload: {path}")
            relative = path.relative_to(root).as_posix()
            records[relative] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    return records


def _audit_predictions(prediction_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Validate the unchanged official prediction tree before camera attachment."""

    root = Path(prediction_dir).resolve()
    view_directories = {path.name for path in root.iterdir() if path.is_dir()}
    if view_directories != set(REQUIRED_VIEWS):
        raise ValueError(
            "FOCUS prediction views differ from top, medial, lateral: "
            f"{sorted(view_directories)}"
        )
    views: dict[str, Any] = {}
    for view in REQUIRED_VIEWS:
        view_dir = root / view
        with Image.open(view_dir / "toc.png") as toc_image:
            toc_size = list(toc_image.size)
        with Image.open(view_dir / "mask.png") as mask_image:
            mask = np.asarray(mask_image.convert("L"), dtype=np.uint8)
        if toc_size != [mask.shape[1], mask.shape[0]]:
            raise ValueError(f"FOCUS TOC/mask size mismatch for {view}")
        foreground_fraction = float(np.mean(mask > 0))
        if foreground_fraction <= 0.0:
            raise ValueError(f"FOCUS mask contains no foreground for {view}")
        extra = json.loads(
            (view_dir / "extra_preds.json").read_text(encoding="utf-8")
        )
        if extra.get("footedness") not in {"L", "R"}:
            raise ValueError(f"FOCUS footedness is invalid for {view}")
        views[view] = {
            "image_size_wh": toc_size,
            "foreground_fraction": foreground_fraction,
            "footedness": extra["footedness"],
        }
    manifest = {
        "schema_version": "phase5-non-metric-prediction-1",
        "status": "PASS",
        "prediction_dir": str(root),
        "views": views,
        "payloads": _prediction_payload_hashes(root),
        "upstream_source_modified": False,
        "SCALE_STATUS": SCALE_STATUS,
        "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
    }
    _write_json(output_dir / "prediction_manifest.json", manifest)
    return manifest


def _find_parameters(
    result: Mapping[str, Any],
    output_dir: Path,
    footedness: list[str] | tuple[str, ...],
    *,
    allow_right_foot_reflection: bool = False,
) -> dict[str, Any]:
    shape = np.asarray(result.get("shape_parameters"), dtype=np.float32)
    pose_path = output_dir / "focus_runtime" / "pose.npy"
    registration_path = output_dir / "focus_runtime" / "registration.npy"
    if not pose_path.is_file() or not registration_path.is_file():
        raise ValueError("FOCUS did not serialize complete FIND parameters")
    pose = np.asarray(np.load(pose_path, allow_pickle=False), dtype=np.float32)
    registration = np.asarray(
        np.load(registration_path, allow_pickle=False), dtype=np.float32
    )
    expected = (("shape", shape, (100,)), ("pose", pose, (100,)), ("registration", registration, (9,)))
    for name, vector, expected_shape in expected:
        if vector.shape != expected_shape or not np.isfinite(vector).all():
            raise ValueError(
                f"FIND {name} parameters must be finite with shape [{expected_shape[0]}]"
            )
    sides = set(footedness)
    scales = registration[6:]
    chirality = "PRESERVED"
    if np.any(scales <= 0):
        # Upstream FOCUS-O explicitly leaves footedness handling as a TODO and
        # its Procrustes initializer permits reflection.  In the common A4
        # plane, a consistently predicted right foot therefore appears as an
        # all-axis negative FIND scale.  Treat that single, explicit chirality
        # case as provenance rather than silently rejecting a valid right-foot
        # mesh. Mixed signs, zeros, or inconsistent/left labels still fail.
        if (
            allow_right_foot_reflection
            and sides == {"R"}
            and np.all(scales < 0)
        ):
            chirality = "RIGHT_FOOT_REFLECTION_FROM_LEFT_FIND_TEMPLATE"
        else:
            raise ValueError("FIND registration scale parameters have invalid signs")
    parameters = {
        "valid": True,
        "vector_length": 209,
        "dimensions": {"shape": 100, "pose": 100, "registration": 9},
        "shape": shape.tolist(),
        "pose": pose.tolist(),
        "registration": registration.tolist(),
        "footedness": sorted(sides),
        "chirality_handling": chirality,
        "SCALE_STATUS": SCALE_STATUS,
        "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
    }
    _write_json(output_dir / "find_parameters.json", parameters)
    return parameters


def _mesh_statistics(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_abs_coordinate: float,
) -> dict[str, Any]:
    from reconstruction.focus_find.validator import validate_mesh

    validated = validate_mesh(vertices, faces, max_abs_coordinate)
    return {
        "vertex_count": validated["vertex_count"],
        "face_count": validated["face_count"],
        "finite_vertices": validated["finite_vertices"],
        "valid_face_indices": validated["valid_face_indices"],
        "watertight": validated["watertight"],
        "connected_components": validated["connected_components"],
        "single_component": validated["connected_components"] == 1,
        "unit": NATIVE_UNIT,
        "SCALE_STATUS": SCALE_STATUS,
        "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
    }


def _build_focus_config(
    config: Mapping[str, object], output_dir: Path, prediction_dir: Path, *,
    optimization_seed: int = FOCUS_OPTIMIZATION_SEED,
    num_samples_per_view: int = FOCUS_NUM_SAMPLES_PER_VIEW,
) -> dict[str, object]:
    find = dict(config["find"])  # type: ignore[arg-type]
    find["output_dir"] = str((output_dir / "find").resolve())
    return {
        "output_dir": str(output_dir.resolve()),
        "focus_python": config["focus_python"],
        "focus_root": config["focus_root"],
        "focus_runtime_script": config["focus_runtime_script"],
        "focus_prediction_dir": str(Path(prediction_dir).resolve()),
        "focus_toc_checkpoint": config["focus_toc_checkpoint"],
        "timeout_seconds": config["timeout_seconds"],
        "toc_batch_size": config["toc_batch_size"],
        "optimization_seed": optimization_seed,
        "num_samples_per_view": num_samples_per_view,
        "expected_side": None,
        "max_abs_coordinate": config["max_abs_coordinate"],
        "find": find,
    }


def _project_path(value: object) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _run_focus_predictor(
    oriented_rgb: Path, workspace: Path, config: dict[str, object]
) -> Path:
    """Execute only the unchanged official FOCUS predictor in its CUDA env."""

    output_root = Path(workspace).resolve()
    if output_root.exists():
        raise ValueError(f"FOCUS predictor workspace must not already exist: {output_root}")
    output_root.mkdir(parents=True)
    command = [
        str(_project_path(config["focus_python"])),
        "-I",
        str(_project_path(config["focus_predictor_script"])),
        "--focus-root",
        str(_project_path(config["focus_root"])),
        "--input-dir",
        str(Path(oriented_rgb).resolve()),
        "--checkpoint",
        str(_project_path(config["focus_toc_checkpoint"])),
        "--output-root",
        str(output_root),
        "--batch-size",
        str(config["toc_batch_size"]),
    ]
    (output_root / "command.txt").write_text(
        subprocess.list2cmdline(command) + "\n", encoding="utf-8"
    )
    environment = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        environment.pop(variable, None)
    environment["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=float(config["timeout_seconds"]),
        check=False,
    )
    (output_root / "subprocess.log").write_text(
        f"exit_code={completed.returncode}\n--- STDOUT ---\n{completed.stdout}"
        f"\n--- STDERR ---\n{completed.stderr}",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"FOCUS predictor exited {completed.returncode}; "
            f"see {output_root / 'subprocess.log'}"
        )
    prediction = output_root / "prediction"
    if not prediction.is_dir():
        raise RuntimeError("FOCUS predictor did not create its prediction directory")
    return prediction


def _default_dependencies(
    config: Mapping[str, object],
    *,
    camera_mode: str = "legacy_shared_focal",
    a4_geometry_manifest: Path | None = None,
) -> RuntimeDependencies:
    from experiments.phase5_non_metric_reconstruction.non_metric_camera import build_toc_pnp_cameras
    from reconstruction.focus_find import FocusFindPipeline
    from scripts.visualize_mesh import visualize_mesh
    from visualization.converters.obj_to_glb import convert_to_glb

    if camera_mode == "a4_first_independent_camera":
        if a4_geometry_manifest is None:
            raise ValueError("A4-first camera mode requires an A4 geometry manifest")
        from reconstruction.a4_first.pipeline import build_a4_first_cameras

        camera_solver = lambda prediction, checkpoint: build_a4_first_cameras(
            prediction, checkpoint, a4_geometry_manifest
        )
    elif camera_mode == "legacy_shared_focal":
        camera_solver = lambda prediction, checkpoint: build_toc_pnp_cameras(
            prediction, checkpoint
        )
    else:
        raise ValueError(f"Unsupported camera mode: {camera_mode}")

    return RuntimeDependencies(
        predictor=_run_focus_predictor,
        camera_solver=camera_solver,
        focus_pipeline_factory=lambda focus_config: FocusFindPipeline(focus_config),
        glb_converter=lambda source, destination: convert_to_glb(source, destination),
        renderer=lambda mesh, width, height: visualize_mesh(mesh, width, height),
    )


def _resolve_non_metric_output(
    output_dir: Path, root_dir: Path | None = None
) -> Path:
    root = Path(NON_METRIC_OUTPUT_ROOT if root_dir is None else root_dir).resolve()
    output = Path(output_dir).resolve()
    if output == root or root not in output.parents:
        raise ValueError(
            "Output must be a new child of the dedicated non-metric output root: "
            f"{root}"
        )
    return output


def _prepare_output(
    output_dir: Path, root_dir: Path | None = None
) -> Path:
    output = _resolve_non_metric_output(output_dir, root_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Non-metric output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _write_image_geometry_manifest(
    output: Path,
    orientation: Mapping[str, object],
    camera: Mapping[str, object],
) -> dict[str, object]:
    """Join source/orientation/FOCUS transforms in one audited contract."""

    oriented_views = orientation["views"]
    focus_geometry = camera.get("focus_geometry")
    if not isinstance(oriented_views, Mapping) or not isinstance(focus_geometry, Mapping):
        raise ValueError("A4-first camera result lacks image geometry evidence")
    views = {}
    for view in REQUIRED_VIEWS:
        oriented = oriented_views[view]
        processing = focus_geometry[view]
        source_to_oriented = np.asarray(oriented["source_to_oriented"], dtype=float)
        oriented_to_processing = np.asarray(
            processing["oriented_to_processing"]["matrix"], dtype=float
        )
        original_to_processing = oriented_to_processing @ source_to_oriented
        views[view] = {
            "original_width": int(oriented["source_size_wh"][0]),
            "original_height": int(oriented["source_size_wh"][1]),
            "oriented_size_wh": oriented["derived_size_wh"],
            "processing_size_wh": processing["oriented_to_processing"][
                "target_size_wh"
            ],
            "orientation_operation": oriented["operation"],
            "T_original_to_oriented": source_to_oriented.tolist(),
            "T_oriented_to_processing": oriented_to_processing.tolist(),
            "T_original_to_processing": original_to_processing.tolist(),
            "a4_corners_processing_px": processing["corners_px"],
            "coordinate_contract": (
                "A4 is detected in oriented source pixels and transformed to the "
                "same padded FOCUS frame used by TOC, masks, and cameras"
            ),
        }
    manifest = {
        "schema_version": "image-geometry-manifest-1",
        "views": views,
        "ground_truth_used": False,
    }
    _write_json(output / "image_geometry_manifest.json", manifest)
    return manifest


def _project_metric_fit_diagnostics(
    output: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    camera: Mapping[str, object],
) -> dict[str, object]:
    """Rasterize the shared FIND mesh into every independently calibrated view."""

    destination = output / "multi_view_fit"
    destination.mkdir(parents=True, exist_ok=True)
    diagnostics = {}
    for view in REQUIRED_VIEWS:
        record = camera["views"][view]
        intrinsic = np.asarray(record["K"], dtype=np.float64)
        rotation = np.asarray(record["rotation"], dtype=np.float64)
        translation = np.asarray(record["translation"], dtype=np.float64)
        camera_points = vertices @ rotation.T + translation
        positive = camera_points[:, 2] > 1e-6
        projected = np.full((len(vertices), 2), np.nan, dtype=np.float64)
        normalized = camera_points[positive, :2] / camera_points[positive, 2:]
        projected[positive] = normalized @ intrinsic[:2, :2].T + intrinsic[:2, 2]
        height, width = int(record["height"]), int(record["width"])
        predicted = np.zeros((height, width), dtype=np.uint8)
        valid_faces = faces[np.all(positive[faces], axis=1)]
        triangles = np.rint(projected[valid_faces]).astype(np.int32)
        # fillPoly applies an even-odd rule across its contour list, so closed
        # mesh front/back triangles can cancel one another.  Fill each convex
        # face independently to form the required silhouette union.
        for triangle in triangles:
            cv2.fillConvexPoly(predicted, triangle, 255)
        mask_path = output / "focus_runtime" / "prediction" / view / "mask.png"
        rgb_path = output / "focus_runtime" / "prediction" / view / "rgb.png"
        observed = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 0
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb is None or observed.shape != predicted.shape:
            raise ValueError(f"Cannot build multi-view diagnostic for {view}")
        predicted_bool = predicted > 0
        union = int(np.sum(observed | predicted_bool))
        intersection = int(np.sum(observed & predicted_bool))
        iou = float(intersection / union) if union else 0.0
        observed_contours, _ = cv2.findContours(
            observed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        predicted_contours, _ = cv2.findContours(
            predicted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, observed_contours, -1, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.drawContours(rgb, predicted_contours, -1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(destination / f"{view}_render_overlay.png"), rgb)
        difference = np.zeros((height, width, 3), dtype=np.uint8)
        difference[observed & ~predicted_bool] = (0, 255, 0)
        difference[predicted_bool & ~observed] = (0, 0, 255)
        difference[observed & predicted_bool] = (255, 255, 255)
        cv2.imwrite(str(destination / f"{view}_difference.png"), difference)
        diagnostics[view] = {
            "silhouette_iou": iou,
            "observed_foreground_fraction": float(np.mean(observed)),
            "predicted_foreground_fraction": float(np.mean(predicted_bool)),
            "silhouette_confidence": float(
                np.clip(np.mean(observed) / 0.12, 0.15, 1.0)
            ),
            "a4_confidence": float(record["a4_confidence"]),
            "toc_confidence": float(
                np.clip(record["correspondence"]["foreground_fraction"] / 0.12, 0.15, 1.0)
            ),
        }
    result = {
        "schema_version": "a4-first-multiview-fit-1",
        "views": diagnostics,
        "weighting": (
            "A4 confidence controls camera confidence; TOC/silhouette confidence "
            "is reported per view and weak masks do not invalidate A4 cameras"
        ),
    }
    _write_json(destination / "diagnostics.json", result)
    return result


def _evaluate_a4_acceptance(
    *,
    statistics: Mapping[str, object],
    parameters: Mapping[str, object],
    camera: Mapping[str, object],
    metric_outputs: Mapping[str, object],
) -> dict[str, object]:
    """Apply explicit fail-closed QC to an A4-first metric reconstruction."""

    failure_codes: list[str] = []
    metric_scale = camera.get("metric_scale", {})
    metric_scale_ok = bool(
        isinstance(metric_scale, Mapping)
        and metric_scale.get("status") == "AVAILABLE"
        and metric_scale.get("ground_truth_used") is False
    )
    independent_intrinsics = camera.get("intrinsics_shared_across_views") is False
    if not metric_scale_ok:
        failure_codes.append("METRIC_MEASUREMENT_FAILED")
    if not independent_intrinsics:
        failure_codes.append("CAMERA_SHARED_INTRINSICS_FORBIDDEN")

    camera_views = camera.get("views", {})
    camera_qc: dict[str, object] = {}
    camera_ok = isinstance(camera_views, Mapping)
    for view in REQUIRED_VIEWS:
        record = camera_views.get(view, {}) if isinstance(camera_views, Mapping) else {}
        values = {
            "a4_confidence": float(record.get("a4_confidence", float("nan"))),
            "camera_confidence": float(record.get("camera_confidence", float("nan"))),
            "reprojection_rms_px": float(
                record.get("a4_reprojection_rms_px", float("nan"))
            ),
            "max_reprojection_error_px": float(
                record.get("a4_max_reprojection_error_px", float("nan"))
            ),
        }
        passed = bool(
            all(math.isfinite(value) for value in values.values())
            and values["a4_confidence"] >= 0.55
            and values["camera_confidence"] >= 0.50
            and values["reprojection_rms_px"] <= 2.0
            and values["max_reprojection_error_px"] <= 3.0
        )
        camera_qc[view] = {**values, "passed": passed}
        camera_ok = camera_ok and passed
    if not camera_ok:
        failure_codes.append("CAMERA_PRIOR_VIOLATION")

    fit = metric_outputs.get("multi_view_fit", {})
    fit_views = fit.get("views", {}) if isinstance(fit, Mapping) else {}
    fit_qc: dict[str, object] = {}
    weighted_iou_numerator = 0.0
    weighted_iou_denominator = 0.0
    strong_view_count = 0
    per_view_fit_ok = isinstance(fit_views, Mapping)
    for view in REQUIRED_VIEWS:
        record = fit_views.get(view, {}) if isinstance(fit_views, Mapping) else {}
        iou = float(record.get("silhouette_iou", float("nan")))
        confidence = float(record.get("silhouette_confidence", float("nan")))
        finite = math.isfinite(iou) and math.isfinite(confidence)
        # A weak FOCUS mask must not veto an otherwise well-anchored A4 camera,
        # but it still needs a coarse agreement with the shared mesh.  Reliable
        # silhouettes carry the stricter per-view gate.
        minimum_iou = 0.55 if confidence >= 0.50 else 0.25
        passed = bool(finite and 0.0 <= confidence <= 1.0 and iou >= minimum_iou)
        fit_qc[view] = {
            "silhouette_iou": iou,
            "silhouette_confidence": confidence,
            "minimum_iou": minimum_iou,
            "passed": passed,
        }
        per_view_fit_ok = per_view_fit_ok and passed
        if finite and confidence > 0.0:
            weighted_iou_numerator += iou * confidence
            weighted_iou_denominator += confidence
        if finite and iou >= 0.60:
            strong_view_count += 1
    weighted_iou = (
        weighted_iou_numerator / weighted_iou_denominator
        if weighted_iou_denominator > 0.0
        else float("nan")
    )
    multiview_ok = bool(
        per_view_fit_ok
        and math.isfinite(weighted_iou)
        and weighted_iou >= 0.60
        and strong_view_count >= 2
    )
    if not multiview_ok:
        failure_codes.append("MULTIVIEW_FIT_FAILED")

    measurements = [
        float(metric_outputs.get("foot_length_mm", float("nan"))),
        float(metric_outputs.get("foot_width_mm", float("nan"))),
    ]
    measurements_ok = all(math.isfinite(value) and value > 0.0 for value in measurements)
    if not measurements_ok:
        failure_codes.append("METRIC_MEASUREMENT_FAILED")
    mesh_ok = bool(
        statistics.get("single_component") is True
        and statistics.get("watertight") is True
        and parameters.get("valid") is True
    )
    if not mesh_ok:
        failure_codes.append("FIND_FAILED")

    failure_codes = list(dict.fromkeys(failure_codes))
    return {
        "passed": not failure_codes,
        "failure_codes": failure_codes,
        "thresholds": {
            "a4_confidence_min": 0.55,
            "camera_confidence_min": 0.50,
            "a4_reprojection_rms_px_max": 2.0,
            "a4_max_reprojection_error_px_max": 3.0,
            "reliable_silhouette_iou_min": 0.55,
            "weak_silhouette_iou_min": 0.25,
            "confidence_weighted_iou_min": 0.60,
            "views_with_iou_at_least_0_60_min": 2,
        },
        "metric_scale_ok": metric_scale_ok,
        "independent_intrinsics": independent_intrinsics,
        "camera_qc": camera_qc,
        "multi_view_fit_qc": {
            "views": fit_qc,
            "confidence_weighted_iou": weighted_iou,
            "views_with_iou_at_least_0_60": strong_view_count,
            "passed": multiview_ok,
        },
        "mesh_ok": mesh_ok,
        "measurements_finite_positive": measurements_ok,
        "ground_truth_used": False,
    }


def _publish_a4_metric_artifacts(
    output: Path,
    result: Mapping[str, object],
    camera: Mapping[str, object],
    runtime: RuntimeDependencies,
) -> dict[str, object]:
    """Publish FIND once in OBJ-mm and GLB-m with A4-only scale provenance."""

    from reconstruction.find.postprocess import _export_obj
    from reconstruction.partial_a4.measurements import measure_planar_outline

    scale_record = camera.get("metric_scale")
    if not isinstance(scale_record, Mapping) or scale_record.get("status") != "AVAILABLE":
        raise ValueError("METRIC_MEASUREMENT_FAILED: A4 native-to-mm scale is unavailable")
    if scale_record.get("ground_truth_used") is not False:
        raise ValueError("Ground Truth must not enter A4 metric publication")
    native_to_mm = float(scale_record["native_to_mm"])
    vertices = np.asarray(result["vertices"], dtype=np.float64)
    faces = np.asarray(result["faces"], dtype=np.int64)
    metric_vertices = vertices * native_to_mm
    obj_path = output / "metric_find.obj"
    glb_path = output / "metric_find.glb"
    _export_obj(obj_path, metric_vertices, faces)
    metre_path = output / ".metric_find_metres.obj"
    _export_obj(metre_path, metric_vertices * 0.001, faces)
    try:
        runtime.glb_converter(metre_path, glb_path)
    finally:
        if metre_path.is_file():
            metre_path.unlink()
    if not obj_path.is_file() or not glb_path.is_file():
        raise RuntimeError("Metric OBJ/GLB export is incomplete")
    measurements = measure_planar_outline(metric_vertices)
    measurements.update(
        measurement_method=measurements.pop("method"),
        metric_source="A4 210x297 mm",
        ground_truth_used=False,
    )
    _write_json(output / "measurements.json", measurements)

    metric_views = {}
    for view in REQUIRED_VIEWS:
        record = camera["views"][view]
        metric_views[view] = {
            "K": record["K"],
            "R": record["rotation"],
            "t_mm": (np.asarray(record["translation"], dtype=float) * native_to_mm).tolist(),
            "camera_center_mm": (
                np.asarray(record["camera_center"], dtype=float) * native_to_mm
            ).tolist(),
            "f_px": record["f"],
            "principal_point": [record["cx"], record["cy"]],
            "fov_xy_deg": record["fov_xy_deg"],
            "reprojection_rms_px": record["a4_reprojection_rms_px"],
            "max_reprojection_error_px": record["a4_max_reprojection_error_px"],
            "a4_confidence": record["a4_confidence"],
            "camera_confidence": record["camera_confidence"],
            "focal_observability": record["focal_observability"],
            "focal_selection": record["focal_selection"],
        }
    camera_metric = {
        "schema_version": "a4-first-camera-metric-1",
        "world_unit": "mm",
        "world_frame": "A4_centered",
        "paper": {"width_mm": 210.0, "height_mm": 297.0},
        "intrinsics_shared_across_views": False,
        "views": metric_views,
        "ground_truth_used": False,
    }
    _write_json(output / "camera_metric.json", camera_metric)
    _write_json(
        output / "a4_shared_world.json",
        {
            "world_frame": "A4_centered",
            "world_unit": "mm",
            "paper": {
                "width_mm": 210.0,
                "height_mm": 297.0,
                "corners_xyz_mm": [
                    [-105.0, -148.5, 0.0],
                    [105.0, -148.5, 0.0],
                    [105.0, 148.5, 0.0],
                    [-105.0, 148.5, 0.0],
                ],
            },
            "native_to_mm": native_to_mm,
            "ground_truth_used": False,
        },
    )
    fit = _project_metric_fit_diagnostics(output, vertices, faces, camera)
    return {
        "obj": str(obj_path.resolve()),
        "glb": str(glb_path.resolve()),
        "measurements": str((output / "measurements.json").resolve()),
        "camera_metric": str((output / "camera_metric.json").resolve()),
        "foot_length_mm": measurements["foot_length_mm"],
        "foot_width_mm": measurements["foot_width_mm"],
        "multi_view_fit": fit,
    }


def run_validation(
    *,
    input_dir: Path,
    output_dir: Path,
    config: Mapping[str, object] | str | Path,
    dependencies: RuntimeDependencies | None = None,
    focus_optimization_seed: int = FOCUS_OPTIMIZATION_SEED,
    focus_num_samples_per_view: int = FOCUS_NUM_SAMPLES_PER_VIEW,
    camera_mode: str = "legacy_shared_focal",
) -> dict[str, Any]:
    """Execute one fail-closed real-phone reconstruction."""

    if camera_mode not in {"legacy_shared_focal", "a4_first_independent_camera"}:
        raise ValueError(f"Unsupported camera mode: {camera_mode}")
    output_root = (
        A4_FIRST_OUTPUT_ROOT
        if camera_mode == "a4_first_independent_camera"
        else NON_METRIC_OUTPUT_ROOT
    )
    output = _prepare_output(output_dir, output_root)
    if type(focus_optimization_seed) is not int or focus_optimization_seed < 0:
        raise ValueError("focus_optimization_seed must be a non-negative integer")
    if type(focus_num_samples_per_view) is not int or focus_num_samples_per_view <= 0:
        raise ValueError("focus_num_samples_per_view must be a positive integer")
    current_stage = "S0"
    stages = {name: "NOT_RUN" for name in STAGE_NAMES}
    try:
        normalized_config = _load_config(config)
        _require_runtime_assets(normalized_config)
        stages["S0"] = "PASS"

        current_stage = "S1"
        source_paths = _source_paths(input_dir)
        stages["S1"] = "PASS"

        current_stage = "S2"
        sample_dir, input_manifest = _freeze_input(source_paths, output)
        stages["S2"] = "PASS"

        current_stage = "S3"
        input_validation = _inspect_frozen_input(sample_dir)
        stages["S3"] = "PASS"
        stages["A4_METRIC_RECOVERY"] = "SKIPPED"

        current_stage = "ORIENTATION"
        oriented_rgb = output / "oriented_input" / "rgb"
        orientation = orient_portrait_views(sample_dir / "rgb", oriented_rgb)
        _write_json(output / "orientation_manifest.json", orientation)
        stages["ORIENTATION"] = "PASS"

        a4_geometry_manifest = None
        if camera_mode == "a4_first_independent_camera":
            current_stage = "A4_METRIC_RECOVERY"
            from reconstruction.a4_first.geometry import detect_a4_views

            detect_a4_views(oriented_rgb, output / "a4_geometry")
            a4_geometry_manifest = output / "a4_geometry" / "a4_shared_world.json"
            stages["A4_METRIC_RECOVERY"] = "PASS"
        else:
            stages["A4_METRIC_RECOVERY"] = "SKIPPED"
        runtime = dependencies or _default_dependencies(
            normalized_config,
            camera_mode=camera_mode,
            a4_geometry_manifest=a4_geometry_manifest,
        )

        current_stage = "FOCUS"
        prediction_dir = runtime.predictor(
            oriented_rgb, output / "predictor", normalized_config
        )
        stages["FOCUS"] = "PASS"

        current_stage = "TOC"
        prediction_manifest = _audit_predictions(prediction_dir, output)
        stages["TOC"] = "PASS"

        current_stage = "CAMERA"
        find_config = normalized_config["find"]
        assert isinstance(find_config, Mapping)
        checkpoint_path = _project_path(find_config["checkpoint_path"])
        camera = runtime.camera_solver(prediction_dir, checkpoint_path)
        if camera.get("status") != "PASS" or camera.get("unit") != NATIVE_UNIT:
            raise ValueError("TOC-PnP camera adapter did not return a valid native result")
        if _prediction_payload_hashes(prediction_dir) != prediction_manifest["payloads"]:
            raise RuntimeError("FOCUS prediction payload changed during camera attachment")
        _write_json(output / "camera_non_metric.json", camera)
        if camera.get("a4_camera_anchor", {}).get("status") == "AVAILABLE":
            input_validation["a4_detection_used"] = True
            input_validation["a4_usage"] = (
                "primary_camera_metric_world_anchor"
                if camera_mode == "a4_first_independent_camera"
                else "camera_aspect_and_common_plane_only"
            )
            _write_json(output / "input_validation.json", input_validation)
        image_geometry = (
            _write_image_geometry_manifest(output, orientation, camera)
            if camera_mode == "a4_first_independent_camera"
            else None
        )
        stages["CAMERA"] = "PASS"

        current_stage = "FOCUS_O"
        focus_config = _build_focus_config(
            normalized_config, output, prediction_dir,
            optimization_seed=focus_optimization_seed,
            num_samples_per_view=focus_num_samples_per_view,
        )
        pipeline = runtime.focus_pipeline_factory(focus_config)
        result = pipeline.reconstruct(output / "oriented_input")  # type: ignore[attr-defined]
        stages["FOCUS_O"] = "PASS"

        current_stage = "FIND"
        parameters = _find_parameters(
            result,
            output,
            [
                str(record["footedness"])
                for record in prediction_manifest["views"].values()
            ],
            allow_right_foot_reflection=(
                camera.get("a4_camera_anchor", {}).get("status") == "AVAILABLE"
            ),
        )
        stages["FIND"] = "PASS"

        current_stage = "MESH_VALIDATION"
        statistics = _mesh_statistics(
            np.asarray(result["vertices"]),
            np.asarray(result["faces"]),
            float(normalized_config["max_abs_coordinate"]),
        )
        _write_json(output / "mesh_statistics.json", statistics)
        stages["MESH_VALIDATION"] = "PASS"

        current_stage = "EXPORT"
        source_mesh = Path(result["mesh_path"]).resolve()
        published_obj = output / "reconstruction.obj"
        if not source_mesh.is_file() or source_mesh.stat().st_size == 0:
            raise ValueError("FOCUS/FIND did not generate a non-empty OBJ mesh")
        shutil.copy2(source_mesh, published_obj)
        if _sha256(source_mesh) != _sha256(published_obj):
            raise RuntimeError("Published OBJ differs from the FIND result")
        glb_path = runtime.glb_converter(published_obj, output / "reconstruction.glb")
        if not glb_path.is_file() or glb_path.stat().st_size == 0:
            raise RuntimeError("GLB export is missing or empty")
        rendered = runtime.renderer(published_obj, 900, 650)
        if set(rendered) != {"front", "side", "top", "perspective"} or any(
            not path.is_file() or path.stat().st_size == 0 for path in rendered.values()
        ):
            raise RuntimeError("Anatomy review render set is incomplete")
        metric_outputs = None
        if camera_mode == "a4_first_independent_camera":
            metric_outputs = _publish_a4_metric_artifacts(
                output, result, camera, runtime
            )
        stages["EXPORT"] = "PASS"

        acceptance = {
            "mesh_generated": True,
            "single_component": statistics["single_component"],
            "watertight": statistics["watertight"],
            "foot_anatomical_structure_visible": None,
            "find_parameter_vector_valid": parameters["valid"],
        }
        final_status = "PENDING_HUMAN_REVIEW"
        if metric_outputs is not None:
            quantitative_acceptance = _evaluate_a4_acceptance(
                statistics=statistics,
                parameters=parameters,
                camera=camera,
                metric_outputs=metric_outputs,
            )
            acceptance["a4_first_quantitative_qc"] = quantitative_acceptance
            acceptance["foot_anatomical_structure_visible"] = bool(
                quantitative_acceptance["passed"]
            )
            final_status = "PASS" if quantitative_acceptance["passed"] else "FAIL"
        summary = {
            "schema_version": (
                "a4-first-metric-reconstruction-result-1"
                if camera_mode == "a4_first_independent_camera"
                else "phase5-non-metric-reconstruction-result-1"
            ),
            "status": final_status,
            "input_type": "REAL_PHONE_THREE_VIEW",
            "camera_mode": camera_mode,
            "unit": "mm" if metric_outputs is not None else NATIVE_UNIT,
            "SCALE_STATUS": "AVAILABLE_FROM_A4" if metric_outputs is not None else SCALE_STATUS,
            "METRIC_MEASUREMENTS": "ENABLED" if metric_outputs is not None else METRIC_MEASUREMENTS,
            "a4_metric_recovery": "PASS" if metric_outputs is not None else "SKIPPED",
            "ground_truth_used": False,
            "stages": stages,
            "input": input_manifest,
            "input_validation": input_validation,
            "orientation": orientation,
            "image_geometry": image_geometry,
            "prediction_manifest": str(
                (output / "prediction_manifest.json").resolve()
            ),
            "camera": {
                "path": str((output / "camera_non_metric.json").resolve()),
                "unit": NATIVE_UNIT,
                "world_frame": camera.get("world_frame", "native_find_template"),
                "initialization": camera.get("camera_initialization"),
                "intrinsics_shared_across_views": camera.get(
                    "intrinsics_shared_across_views"
                ),
            },
            "outputs": {
                "obj": str(published_obj.resolve()),
                "glb": str(glb_path.resolve()),
                "mesh_statistics": str((output / "mesh_statistics.json").resolve()),
                "find_parameters": str((output / "find_parameters.json").resolve()),
                "anatomy_review_views": {
                    name: str(path.resolve()) for name, path in rendered.items()
                },
            },
            "acceptance": acceptance,
        }
        if metric_outputs is not None:
            summary["outputs"]["metric"] = metric_outputs
            if final_status == "FAIL":
                summary["failure_stage"] = "FINAL_ACCEPTANCE"
                summary["failure_codes"] = acceptance[
                    "a4_first_quantitative_qc"
                ]["failure_codes"]
        _write_json(output / "result.json", summary)
        return summary
    except Exception as error:
        stages[current_stage] = "FAIL"
        failure = {
            "schema_version": "phase5-non-metric-reconstruction-result-1",
            "status": "FAIL",
            "failure_stage": current_stage,
            "failure_type": type(error).__name__,
            "failure_message": str(error),
            "camera_mode": camera_mode,
            "unit": NATIVE_UNIT,
            "SCALE_STATUS": SCALE_STATUS,
            "METRIC_MEASUREMENTS": METRIC_MEASUREMENTS,
            "a4_metric_recovery": stages["A4_METRIC_RECOVERY"],
            "ground_truth_used": False,
            "stages": stages,
        }
        _write_json(output / "result.json", failure)
        raise


def apply_anatomy_review(
    output_dir: Path,
    *,
    visible: bool,
    reviewer: str,
    notes: str = "",
) -> dict[str, Any]:
    """Apply an explicit human anatomy decision to a completed automated run."""

    output = _resolve_non_metric_output(output_dir)
    result_path = output / "result.json"
    if not result_path.is_file():
        raise ValueError(f"Non-metric result does not exist: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "PENDING_HUMAN_REVIEW":
        raise ValueError("Anatomy review requires a completed pending run")
    if type(visible) is not bool:
        raise TypeError("visible must be a boolean")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer must be a non-empty string")
    review = {
        "visible": visible,
        "reviewer": reviewer.strip(),
        "notes": str(notes),
        "evidence": result["outputs"]["anatomy_review_views"],
    }
    _write_json(output / "anatomy_review.json", review)
    result["acceptance"]["foot_anatomical_structure_visible"] = visible
    result["status"] = (
        "PASS" if all(result["acceptance"].values()) else "FAIL"
    )
    result["anatomy_review"] = str((output / "anatomy_review.json").resolve())
    _write_json(result_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run one non-metric reconstruction")
    run.add_argument("--input-dir", required=True, type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--focus-optimization-seed", type=int,
                     default=FOCUS_OPTIMIZATION_SEED)
    run.add_argument("--focus-num-samples-per-view", type=int,
                     default=FOCUS_NUM_SAMPLES_PER_VIEW)
    run.add_argument(
        "--camera-mode",
        choices=("a4_first_independent_camera", "legacy_shared_focal"),
        default="a4_first_independent_camera",
        help="A4-first is the default; shared focal is retained only for diagnostics",
    )
    review = subparsers.add_parser("review", help="Record the human anatomy gate")
    review.add_argument("--output-dir", required=True, type=Path)
    review.add_argument("--visible", required=True, choices=("yes", "no"))
    review.add_argument("--reviewer", required=True)
    review.add_argument("--notes", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        result = run_validation(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            config=args.config,
            focus_optimization_seed=args.focus_optimization_seed,
            focus_num_samples_per_view=args.focus_num_samples_per_view,
            camera_mode=args.camera_mode,
        )
    else:
        result = apply_anatomy_review(
            args.output_dir,
            visible=args.visible == "yes",
            reviewer=args.reviewer,
            notes=args.notes,
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"SCALE_STATUS = {result.get('SCALE_STATUS', SCALE_STATUS)}")
    print(
        f"METRIC_MEASUREMENTS = "
        f"{result.get('METRIC_MEASUREMENTS', METRIC_MEASUREMENTS)}"
    )
    return 0 if result["status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
