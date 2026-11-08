"""Dependency-free validation for official FOCUS-O reconstruction artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _parse_obj(mesh_path: Path) -> tuple[list[list[float]], list[list[int]]]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with mesh_path.open("r", encoding="utf-8", errors="strict") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.startswith("v "):
                fields = line.split()
                _require(len(fields) >= 4, f"Malformed vertex at line {line_number}")
                vertex = [float(value) for value in fields[1:4]]
                _require(all(math.isfinite(value) for value in vertex), "Mesh vertices must be finite")
                vertices.append(vertex)
            elif line.startswith("f "):
                fields = line.split()[1:]
                _require(len(fields) == 3, "FOCUS-O mesh faces must be triangular")
                face = [int(field.split("/", 1)[0]) for field in fields]
                _require(all(index > 0 for index in face), "OBJ face indices must be positive")
                faces.append(face)
    _require(bool(vertices), "FOCUS-O mesh has no vertices")
    _require(bool(faces), "FOCUS-O mesh has no faces")
    _require(
        all(index <= len(vertices) for face in faces for index in face),
        "OBJ face index is out of range",
    )
    return vertices, faces


def validate_focus_o_output(
    focus_o_dir: Path,
    camera_dir: Path,
    console_log: Path,
    expected_view_count: int,
) -> dict[str, object]:
    """Reject empty, malformed, incomplete, or silently failed official output."""
    focus_o_dir = focus_o_dir.resolve()
    camera_dir = camera_dir.resolve()
    console_log = console_log.resolve()
    mesh_path = focus_o_dir / "mesh.obj"
    metadata_path = focus_o_dir / "metadata.json"
    hyperparameters_path = focus_o_dir / "hyperparameters.json"
    loss_path = focus_o_dir / "loss.png"

    for path in (mesh_path, metadata_path, hyperparameters_path, loss_path, console_log):
        _require(path.is_file(), f"Missing FOCUS-O artifact: {path}")
        _require(path.stat().st_size > 0, f"Empty FOCUS-O artifact: {path}")

    console_text = console_log.read_text(encoding="utf-8", errors="replace")
    for marker in (
        "Traceback (most recent call last)",
        "CUDA out of memory",
        "RuntimeError:",
        "FOCUS_O_EXIT_CODE=1",
    ):
        _require(marker not in console_text, f"FOCUS-O log contains failure marker: {marker}")

    vertices, faces = _parse_obj(mesh_path)
    bounds_min = [min(vertex[axis] for vertex in vertices) for axis in range(3)]
    bounds_max = [max(vertex[axis] for vertex in vertices) for axis in range(3)]

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    runtime_seconds = metadata.get("runtime (s)")
    _require(
        isinstance(runtime_seconds, (int, float))
        and math.isfinite(runtime_seconds)
        and runtime_seconds > 0,
        "FOCUS-O runtime must be finite and positive",
    )
    hyperparameters = json.loads(hyperparameters_path.read_text(encoding="utf-8"))
    _require(
        hyperparameters.get("is_world_space") is True,
        "Official FOCUS-O run must record is_world_space=true",
    )
    _require(
        isinstance(hyperparameters.get("num_samples_per_view"), int)
        and hyperparameters["num_samples_per_view"] > 0,
        "Invalid num_samples_per_view",
    )
    _require(
        loss_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"),
        "FOCUS-O loss plot is not a PNG",
    )

    camera_status_path = camera_dir / "status.json"
    _require(camera_status_path.is_file(), f"Missing camera status: {camera_status_path}")
    camera_status = json.loads(camera_status_path.read_text(encoding="utf-8"))
    _require(
        camera_status.get("synthetic_or_fabricated_camera") is False,
        "Fabricated camera detected",
    )
    _require(
        camera_status.get("view_count") == expected_view_count,
        "Camera view count does not match expected views",
    )
    calibrated_view_count = sum(
        1
        for path in focus_o_dir.iterdir()
        if path.is_dir() and (path / "colmap.json").is_file()
    )
    _require(
        calibrated_view_count == expected_view_count,
        "FOCUS-O calibrated view count does not match expected views",
    )

    return {
        "mesh_path": str(mesh_path),
        "mesh_bytes": mesh_path.stat().st_size,
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "runtime_seconds": float(runtime_seconds),
        "view_count": calibrated_view_count,
        "camera_status": camera_status.get("status"),
        "synthetic_or_fabricated_camera": camera_status.get(
            "synthetic_or_fabricated_camera"
        ),
    }
