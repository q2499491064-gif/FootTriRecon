"""Dependency-light topology and numeric checks for FOCUS-FIND meshes."""

from __future__ import annotations

from collections import Counter
import math
from numbers import Real
from pathlib import Path

import numpy as np


def load_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"Mesh does not exist: {source}")
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            if len(fields) < 4:
                raise ValueError(f"Invalid OBJ vertex at line {line_number}")
            vertices.append([float(value) for value in fields[1:4]])
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError(f"Invalid non-triangular OBJ face at line {line_number}")
            faces.append([int(value.split("/", 1)[0]) - 1 for value in fields[1:]])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def validate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_abs_coordinate: float,
) -> dict[str, object]:
    """Require a finite, indexed, watertight, connected triangular mesh."""

    if (
        isinstance(max_abs_coordinate, bool)
        or not isinstance(max_abs_coordinate, Real)
        or not math.isfinite(float(max_abs_coordinate))
        or max_abs_coordinate <= 0
    ):
        raise ValueError("Mesh max_abs_coordinate must be a finite positive number")
    vertex_array = np.asarray(vertices, dtype=np.float32)
    face_source = np.asarray(faces)
    if vertex_array.ndim != 2 or vertex_array.shape[1:] != (3,) or len(vertex_array) == 0:
        raise ValueError("Mesh vertices must have shape [V, 3] with V > 0")
    if not np.isfinite(vertex_array).all():
        raise ValueError("Mesh vertices must be finite")
    if face_source.ndim != 2 or face_source.shape[1:] != (3,) or len(face_source) == 0:
        raise ValueError("Mesh faces must have shape [F, 3] with F > 0")
    if not np.issubdtype(face_source.dtype, np.integer):
        raise ValueError("Mesh face indices must be integers")
    face_array = face_source.astype(np.int64, copy=False)
    if face_array.min() < 0 or face_array.max() >= len(vertex_array):
        raise ValueError("Mesh face indices are out of range")
    if np.any(np.diff(np.sort(face_array, axis=1), axis=1) == 0):
        raise ValueError("Mesh contains a degenerate face")
    if float(np.abs(vertex_array).max()) > max_abs_coordinate:
        raise ValueError(
            f"Mesh coordinate range exceeds configured limit {max_abs_coordinate}"
        )

    edge_counts: Counter[tuple[int, int]] = Counter()
    parents = np.arange(len(vertex_array), dtype=np.int64)

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = int(parents[index])
        return index

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for first, second, third in face_array:
        triangle = (int(first), int(second), int(third))
        for a, b in (
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ):
            edge_counts[tuple(sorted((a, b)))] += 1
            union(a, b)
    watertight = bool(edge_counts) and all(count == 2 for count in edge_counts.values())
    if not watertight:
        boundary_count = sum(count != 2 for count in edge_counts.values())
        raise ValueError(f"Mesh is not watertight; non-manifold/boundary edges={boundary_count}")
    components = len({find(index) for index in range(len(vertex_array))})
    if components != 1:
        raise ValueError(f"Mesh is disconnected; connected components={components}")

    return {
        "vertex_count": int(len(vertex_array)),
        "face_count": int(len(face_array)),
        "finite_vertices": True,
        "valid_face_indices": True,
        "watertight": True,
        "connected_components": components,
        "bounds_min": vertex_array.min(axis=0).tolist(),
        "bounds_max": vertex_array.max(axis=0).tolist(),
        "max_abs_coordinate": float(np.abs(vertex_array).max()),
    }
