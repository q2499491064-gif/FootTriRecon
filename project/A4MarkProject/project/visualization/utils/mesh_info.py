"""Extract serializable geometry statistics from Open3D meshes."""

from __future__ import annotations

from pathlib import Path

import open3d as o3d


def get_mesh_info(
    mesh: o3d.geometry.TriangleMesh,
    path: str | Path,
) -> dict[str, object]:
    """Return filename, format, topology, and axis-aligned extents."""
    mesh_path = Path(path)
    extent = mesh.get_axis_aligned_bounding_box().get_extent()
    return {
        "file_name": mesh_path.name,
        "format": mesh_path.suffix.removeprefix(".").upper(),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.triangles)),
        "bounding_box": {
            "x": float(extent[0]),
            "y": float(extent[1]),
            "z": float(extent[2]),
        },
    }


__all__ = ["get_mesh_info"]
