"""Validation and export of FIND fitting results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


def validate_and_export_result(result: Mapping[str, Any], output_path: Path) -> dict[str, Any]:
    """Validate runner output, export its mesh, and expose the stable public result."""
    if not isinstance(result, Mapping):
        raise ValueError("FIND runner result must be a mapping")
    required = {"vertices", "faces", "shape_parameters"}
    missing = required.difference(result)
    if missing:
        raise ValueError(f"FIND runner result is missing: {', '.join(sorted(missing))}")

    vertices = np.asarray(result["vertices"], dtype=np.float32)
    faces = np.asarray(result["faces"])
    shape_parameters = np.asarray(result["shape_parameters"], dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices):
        raise ValueError("FIND runner vertices must have shape [V, 3] with V > 0")
    if not np.isfinite(vertices).all():
        raise ValueError("FIND runner vertices must be finite")
    if faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces):
        raise ValueError("FIND runner faces must have shape [F, 3] with F > 0")
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("FIND runner faces must use integer indices")
    faces = faces.astype(np.int64, copy=False)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("FIND runner face indices are out of range")
    if shape_parameters.shape != (100,):
        raise ValueError("FIND runner shape_parameters must have shape [100]")
    if not np.isfinite(shape_parameters).all():
        raise ValueError("FIND runner shape_parameters must be finite")

    _export_obj(output_path, vertices, faces)
    return {
        "vertices": vertices,
        "faces": faces,
        "shape_parameters": shape_parameters,
        "output_mesh_path": output_path,
    }


def _export_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as obj_file:
        for x, y, z in vertices:
            obj_file.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for first, second, third in faces:
            obj_file.write(f"f {first + 1} {second + 1} {third + 1}\n")
