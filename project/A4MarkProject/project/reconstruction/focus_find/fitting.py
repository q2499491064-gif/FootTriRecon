"""Load the serialized FOCUS-O parameters and invoke the project FIND wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from reconstruction.find import FINDConfig, FINDWrapper


@dataclass(frozen=True)
class SerializedFocusArtifact:
    manifest_path: Path
    toc_paths: tuple[Path, ...]
    official_mesh_path: Path
    shape_parameters: np.ndarray
    pose_parameters: np.ndarray
    registration_parameters: np.ndarray
    camera: dict[str, Any]
    runtime_metadata: dict[str, Any]
    footedness: tuple[str, ...]
    template_min: np.ndarray
    template_max: np.ndarray
    manifest: dict[str, Any]


def _resolve_file(value: Any, manifest_dir: Path, field: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = manifest_dir / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Serialized FOCUS artifact {field} does not exist: {path}")
    return path


def _load_vector(path: Path, expected_size: int, name: str) -> np.ndarray:
    value = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if value.shape != (expected_size,) or not np.isfinite(value).all():
        raise ValueError(
            f"Serialized FOCUS {name} must be finite with shape [{expected_size}]"
        )
    return value


def load_serialized_focus_artifact(path: str | Path) -> SerializedFocusArtifact:
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise ValueError(f"Serialized FOCUS artifact manifest does not exist: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("status") != "success":
        raise ValueError("Serialized FOCUS artifact has unsupported schema or failed status")
    manifest_dir = manifest_path.parent
    toc_values = manifest.get("toc_paths")
    if not isinstance(toc_values, list) or not toc_values:
        raise ValueError("Serialized FOCUS artifact contains no TOC paths")
    toc_paths = tuple(_resolve_file(item, manifest_dir, "TOC") for item in toc_values)
    shape_path = _resolve_file(manifest.get("shape_parameters_path"), manifest_dir, "shape")
    pose_path = _resolve_file(manifest.get("pose_parameters_path"), manifest_dir, "pose")
    registration_path = _resolve_file(
        manifest.get("registration_parameters_path"), manifest_dir, "registration"
    )
    camera_path = _resolve_file(manifest.get("camera_path"), manifest_dir, "camera")
    metadata_path = _resolve_file(manifest.get("metadata_path"), manifest_dir, "metadata")
    official_mesh_path = _resolve_file(
        manifest.get("official_mesh_path"), manifest_dir, "official mesh"
    )
    bounds = manifest.get("find_template_bounds")
    if not isinstance(bounds, dict):
        raise ValueError("Serialized FOCUS artifact is missing FIND template bounds")
    template_min = np.asarray(bounds.get("min"), dtype=np.float32)
    template_max = np.asarray(bounds.get("max"), dtype=np.float32)
    if template_min.shape != (3,) or template_max.shape != (3,):
        raise ValueError("Serialized FIND template bounds must each have shape [3]")
    footedness = manifest.get("footedness")
    if (
        not isinstance(footedness, list)
        or len(footedness) != len(toc_paths)
        or any(side not in {"L", "R"} for side in footedness)
    ):
        raise ValueError(
            "Serialized FOCUS artifact requires one footedness label per TOC"
        )
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    runtime_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return SerializedFocusArtifact(
        manifest_path=manifest_path,
        toc_paths=toc_paths,
        official_mesh_path=official_mesh_path,
        shape_parameters=_load_vector(shape_path, 100, "shape parameters"),
        pose_parameters=_load_vector(pose_path, 100, "pose parameters"),
        registration_parameters=_load_vector(registration_path, 9, "registration parameters"),
        camera=camera,
        runtime_metadata=runtime_metadata,
        footedness=tuple(footedness),
        template_min=template_min,
        template_max=template_max,
        manifest=manifest,
    )


def decode_with_find(
    artifact: SerializedFocusArtifact,
    wrapper: FINDWrapper,
    config: FINDConfig,
    output_name: str = "reconstruction.obj",
) -> dict[str, object]:
    wrapper.initialize(config)
    return wrapper.decode_parameters(
        artifact.shape_parameters,
        artifact.pose_parameters,
        artifact.registration_parameters,
        output_name,
    )
