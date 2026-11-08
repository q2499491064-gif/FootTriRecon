"""High-level isolated FOCUS-O to project FINDWrapper reconstruction pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from reconstruction.find import FINDWrapper

from .config import FocusFindConfig, load_config
from .fitting import decode_with_find, load_serialized_focus_artifact
from .toc_processor import audit_toc_paths
from .validator import load_obj, validate_mesh


class FocusRunner(Protocol):
    def __call__(
        self, image_path: Path, runtime_dir: Path, config: FocusFindConfig
    ) -> Path: ...


class FocusFindPipeline:
    """Run FOCUS in isolation, consume its artifact, and decode FIND parameters."""

    def __init__(
        self,
        config: Mapping[str, Any] | str | Path | FocusFindConfig,
        *,
        focus_runner: FocusRunner | None = None,
        find_wrapper: FINDWrapper | None = None,
    ) -> None:
        self.config = load_config(config)
        self._focus_runner = focus_runner or _run_focus_subprocess
        self._find_wrapper = find_wrapper or FINDWrapper()

    def reconstruct(self, image_path: str | Path) -> dict[str, Any]:
        source = _validate_image_input(image_path)
        runtime_dir = self.config.output_dir / "focus_runtime"
        try:
            manifest_path = self._focus_runner(source, runtime_dir, self.config)
            artifact = load_serialized_focus_artifact(manifest_path)
        except Exception as error:
            raise RuntimeError(f"FOCUS execution failed: {error}") from error

        if self.config.expected_side is not None:
            unexpected = sorted(set(artifact.footedness) - {self.config.expected_side})
            if unexpected:
                raise ValueError(
                    f"FOCUS footedness does not match expected {self.config.expected_side}: {unexpected}"
                )
        toc_report = audit_toc_paths(
            artifact.toc_paths, artifact.template_min, artifact.template_max
        )
        try:
            find_result = decode_with_find(
                artifact,
                self._find_wrapper,
                self.config.find,
                output_name="reconstruction.obj",
            )
        except Exception as error:
            raise RuntimeError(f"FIND decoding failed: {error}") from error

        vertices = np.asarray(find_result["vertices"], dtype=np.float32)
        faces = np.asarray(find_result["faces"], dtype=np.int64)
        mesh_validation = validate_mesh(
            vertices, faces, self.config.max_abs_coordinate
        )
        official_vertices, official_faces = load_obj(artifact.official_mesh_path)
        official_validation = validate_mesh(
            official_vertices, official_faces, self.config.max_abs_coordinate
        )
        reference_comparison: dict[str, object] = {
            "same_vertex_shape": official_vertices.shape == vertices.shape,
            "same_face_shape": official_faces.shape == faces.shape,
            "faces_exact": bool(
                official_faces.shape == faces.shape and np.array_equal(official_faces, faces)
            ),
            "max_vertex_abs_error": None,
        }
        if official_vertices.shape == vertices.shape:
            reference_comparison["max_vertex_abs_error"] = float(
                np.max(np.abs(official_vertices - vertices))
            )

        metadata = {
            "status": "PASS",
            "input_path": str(source),
            "focus_artifact_manifest": str(artifact.manifest_path),
            "runtime_environment_boundary": "serialized files from a4scale-focus subprocess",
            "toc": toc_report,
            "footedness": {
                "predicted": list(artifact.footedness),
                "expected": self.config.expected_side,
                "mirror_applied": False,
            },
            "coordinate_transforms": {
                "storage_to_normalized": "float32(raw_uint8) / 255.0",
                "normalized_to_find": "toc * (template_max - template_min) + template_min",
                "axis_permutation": "none",
                "axis_sign_flip": "none",
                "image_flip_or_transpose": "none",
                "left_right_mirror": "none",
                "units": "native FIND model units; absolute RGB scale is unavailable",
            },
            "find_invocation": "FINDWrapper.decode_parameters; no refitting",
            "mesh_validation": mesh_validation,
            "official_mesh_validation": official_validation,
            "official_mesh_comparison": reference_comparison,
            "focus_runtime_metadata": artifact.runtime_metadata,
        }
        mesh_path = Path(find_result["output_mesh_path"]).resolve()
        np.save(self.config.output_dir / "shape.npy", artifact.shape_parameters)
        (self.config.output_dir / "camera.json").write_text(
            json.dumps(artifact.camera, indent=2) + "\n", encoding="utf-8"
        )
        (self.config.output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "mesh_path": mesh_path,
            "vertices": vertices,
            "faces": faces,
            "shape_parameters": artifact.shape_parameters.copy(),
            "camera": artifact.camera,
            "metadata": metadata,
        }


def _validate_image_input(image_path: str | Path) -> Path:
    source = Path(image_path).resolve()
    if not source.exists():
        raise ValueError(f"FOCUS RGB input does not exist: {source}")
    supported = {".jpg", ".jpeg", ".png"}
    if source.is_file():
        if source.suffix.lower() not in supported:
            raise ValueError(f"FOCUS input is not a supported RGB image: {source}")
        return source
    candidates = source / "rgb" if (source / "rgb").is_dir() else source
    if not any(path.is_file() and path.suffix.lower() in supported for path in candidates.iterdir()):
        raise ValueError(f"FOCUS input directory contains no supported RGB image: {source}")
    return source


def _run_focus_subprocess(
    image_path: Path,
    runtime_dir: Path,
    config: FocusFindConfig,
) -> Path:
    runtime_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(config.focus_python),
        "-I",
        str(config.focus_runtime_script),
        "--focus-root",
        str(config.focus_root),
        "--input",
        str(image_path),
        "--output-dir",
        str(runtime_dir),
        "--batch-size",
        str(config.toc_batch_size),
    ]
    if config.focus_prediction_dir is not None:
        command.extend(["--prediction-dir", str(config.focus_prediction_dir)])
    if config.focus_toc_checkpoint is not None:
        command.extend(["--toc-checkpoint", str(config.focus_toc_checkpoint)])
    if config.optimization_seed is not None:
        command.extend(["--optimization-seed", str(config.optimization_seed)])
    if config.num_samples_per_view is not None:
        command.extend(["--num-samples-per-view", str(config.num_samples_per_view)])
    (config.output_dir / "focus_command.txt").write_text(
        subprocess.list2cmdline(command) + "\n", encoding="utf-8"
    )
    environment = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        environment.pop(variable, None)
    environment["PYTHONNOUSERSITE"] = "1"
    log_path = config.output_dir / "focus_subprocess.log"
    try:
        completed = subprocess.run(
            command,
            cwd=config.focus_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=config.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        _write_focus_process_log(
            log_path,
            status="FAIL",
            stdout=error.stdout,
            stderr=error.stderr,
            reason=f"timeout after {config.timeout_seconds} seconds",
        )
        raise RuntimeError(
            f"isolated FOCUS process timed out after {config.timeout_seconds} seconds; "
            f"see {log_path}"
        ) from error
    except OSError as error:
        _write_focus_process_log(
            log_path,
            status="FAIL",
            reason=f"process launch error: {error}",
        )
        raise RuntimeError(
            f"isolated FOCUS process could not start: {error}; see {log_path}"
        ) from error
    _write_focus_process_log(
        log_path,
        status="PASS" if completed.returncode == 0 else "FAIL",
        stdout=completed.stdout,
        stderr=completed.stderr,
        reason=f"exit_code={completed.returncode}",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"isolated FOCUS process exited {completed.returncode}; "
            f"see {config.output_dir / 'focus_subprocess.log'}"
        )
    manifest = runtime_dir / "artifact_manifest.json"
    if not manifest.is_file():
        _write_focus_process_log(
            log_path,
            status="FAIL",
            stdout=completed.stdout,
            stderr=completed.stderr,
            reason="artifact_manifest.json was not serialized",
        )
        raise RuntimeError("isolated FOCUS process did not serialize artifact_manifest.json")
    return manifest


def _write_focus_process_log(
    path: Path,
    *,
    status: str,
    stdout: str | bytes | None = None,
    stderr: str | bytes | None = None,
    reason: str,
) -> None:
    def as_text(value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    path.write_text(
        f"status={status}\nreason={reason}\n--- STDOUT ---\n"
        + as_text(stdout)
        + "\n--- STDERR ---\n"
        + as_text(stderr),
        encoding="utf-8",
    )
