"""Strict, dependency-light OBJ validation and centering for FIND fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ProcessedMesh:
    """Validated centered mesh and the OBJ path consumed by a FIND runner."""

    path: Path
    vertices: np.ndarray
    faces: np.ndarray


def preprocess_obj(mesh_path: str | Path, output_dir: str | Path) -> ProcessedMesh:
    """Validate a triangular OBJ, center its vertices, and write a processed OBJ."""
    source = Path(mesh_path)
    if not source.is_file():
        raise ValueError(f"Input mesh does not exist: {source}")
    if source.suffix.lower() != ".obj":
        raise ValueError(f"Input mesh must be an OBJ file: {source}")

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError(f"Input OBJ must be UTF-8 text: {source}") from error

    for line_number, raw_line in enumerate(lines, start=1):
        fields = raw_line.strip().split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0] == "v":
            if len(fields) != 4:
                raise ValueError(f"OBJ vertex at line {line_number} must contain three coordinates")
            try:
                vertices.append([float(value) for value in fields[1:]])
            except ValueError as error:
                raise ValueError(f"OBJ vertex at line {line_number} has invalid coordinates") from error
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError(f"OBJ faces must be triangular; line {line_number} has {len(fields) - 1} vertices")
            try:
                indices = [int(value.split("/", 1)[0]) for value in fields[1:]]
            except ValueError as error:
                raise ValueError(f"OBJ face at line {line_number} has invalid indices") from error
            if any(index == 0 for index in indices):
                raise ValueError(f"OBJ face at line {line_number} uses forbidden index zero")
            faces.append(indices)

    if not vertices:
        raise ValueError(f"Input OBJ contains no vertices: {source}")
    if not faces:
        raise ValueError(f"Input OBJ contains no triangular faces: {source}")

    vertex_array = np.asarray(vertices, dtype=np.float32)
    if not np.isfinite(vertex_array).all():
        raise ValueError(f"Input OBJ contains non-finite vertex coordinates: {source}")
    face_array = np.asarray(faces, dtype=np.int64)
    resolved_faces = np.where(face_array < 0, face_array + len(vertex_array), face_array - 1)
    if resolved_faces.min() < 0 or resolved_faces.max() >= len(vertex_array):
        raise ValueError(f"Input OBJ face index is out of range: {source}")

    centered_vertices = vertex_array - vertex_array.mean(axis=0, keepdims=True)
    processed_path = Path(output_dir) / "inputs" / f"{source.stem}_centered.obj"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    _write_obj(processed_path, centered_vertices, resolved_faces)
    return ProcessedMesh(path=processed_path, vertices=centered_vertices, faces=resolved_faces)


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as obj_file:
        for x, y, z in vertices:
            obj_file.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for first, second, third in faces:
            obj_file.write(f"f {first + 1} {second + 1} {third + 1}\n")
