"""Render validation views for a FIND OBJ mesh with Open3D."""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


import argparse
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import open3d as o3d

from visualization.converters.mesh_loader import (
    DEFAULT_MESH_COLOR,
    load_mesh as load_universal_mesh,
)


VIEWPOINTS = {
    "front": ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    "side": ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
    "top": ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    "perspective": ([-1.0, -1.0, -0.7], [0.0, 0.0, 1.0]),
}

SUPPORTED_LAYOUTS = {
    "find_demo": ("input_mesh.obj", "output_mesh.obj"),
    "find_foot3d": ("input.obj", "fitted.obj"),
}


def discover_mesh_paths(target: Path) -> list[Path]:
    """Resolve a single mesh or an input/output pair in a FIND result directory."""
    target = target.resolve()
    if target.is_file():
        return [target]
    layout = SUPPORTED_LAYOUTS.get(target.name.lower())
    if target.is_dir() and layout is not None:
        mesh_paths = [target / filename for filename in layout]
        missing = [path.name for path in mesh_paths if not path.is_file()]
        if missing:
            raise ValueError(f"FIND output directory is missing: {', '.join(missing)}")
        return mesh_paths
    raise ValueError(f"Expected an OBJ mesh or supported FIND output directory: {target}")


def load_mesh(mesh_path: Path) -> o3d.geometry.TriangleMesh:
    """Load a supported mesh through the shared universal loader."""
    mesh = load_universal_mesh(mesh_path)
    if not mesh.has_vertex_colors():
        # Avoid Open3D 0.18's Windows access violation in
        # TriangleMesh.paint_uniform_color.  A direct vertex-color buffer is
        # equivalent, but cannot take down the end-to-end validation process.
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            np.tile(
                np.asarray(DEFAULT_MESH_COLOR, dtype=np.float64),
                (len(mesh.vertices), 1),
            )
        )
    return mesh


def count_obj_topology(mesh_path: Path) -> tuple[int, int]:
    """Count OBJ vertex and face records without Open3D index deduplication."""
    vertex_count = 0
    face_count = 0
    with mesh_path.open("r", encoding="utf-8") as obj_file:
        for line in obj_file:
            fields = line.split(maxsplit=1)
            if not fields:
                continue
            if fields[0] == "v":
                vertex_count += 1
            elif fields[0] == "f":
                face_count += 1
    return vertex_count, face_count


def render_views(
    mesh: o3d.geometry.TriangleMesh,
    mesh_path: Path,
    width: int,
    height: int,
) -> dict[str, Path]:
    """Render deterministic validation views without Open3D's GUI setters.

    Open3D 0.18's Windows wheels can access-violate when their legacy
    visualizer receives NumPy 2 arrays (for example ``set_lookat``).  A native
    crash cannot be caught and used to fail closed, so diagnostics use this
    small orthographic CPU rasterizer instead.  Mesh loading and export still
    use Open3D; only the non-metric preview PNGs take this safe path.
    """
    output_dir = mesh_path.parent / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int32)
    if vertices.size == 0 or triangles.size == 0:
        raise ValueError(f"Mesh has no renderable triangles: {mesh_path}")
    colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
    if colors.shape != vertices.shape:
        colors = np.tile(
            np.asarray(DEFAULT_MESH_COLOR, dtype=np.float64),
            (len(vertices), 1),
        )

    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    relative = vertices - center
    paths: dict[str, Path] = {}
    for view_name, (front_values, up_values) in VIEWPOINTS.items():
        front = np.asarray(front_values, dtype=np.float64)
        front /= np.linalg.norm(front)
        up = np.asarray(up_values, dtype=np.float64)
        up -= front * float(np.dot(up, front))
        up /= np.linalg.norm(up)
        right = np.cross(front, up)
        right /= np.linalg.norm(right)

        projected = np.column_stack(
            (relative @ right, relative @ up, relative @ front)
        )
        span = np.ptp(projected[:, :2], axis=0)
        if not np.all(np.isfinite(span)) or float(np.max(span)) <= 0.0:
            raise ValueError(f"Mesh projection is degenerate for {view_name}: {mesh_path}")
        scale = 0.78 * min(
            width / max(float(span[0]), 1e-12),
            height / max(float(span[1]), 1e-12),
        )
        pixels = np.empty((len(vertices), 2), dtype=np.float64)
        pixels[:, 0] = width * 0.5 + projected[:, 0] * scale
        pixels[:, 1] = height * 0.5 - projected[:, 1] * scale

        face_vertices = vertices[triangles]
        normals = np.cross(
            face_vertices[:, 1] - face_vertices[:, 0],
            face_vertices[:, 2] - face_vertices[:, 0],
        )
        normal_lengths = np.linalg.norm(normals, axis=1)
        valid = normal_lengths > 1e-12
        normals[valid] /= normal_lengths[valid, None]
        brightness = 0.48 + 0.52 * np.abs(normals @ front)
        face_colors = np.clip(colors[triangles].mean(axis=1) * brightness[:, None], 0.0, 1.0)
        depths = projected[triangles, 2].mean(axis=1)
        draw_order = np.argsort(depths)[::-1]

        image = np.full((height, width, 3), 255, dtype=np.uint8)
        for face_index in draw_order:
            polygon = np.rint(pixels[triangles[face_index]]).astype(np.int32)
            rgb = np.rint(face_colors[face_index] * 255.0).astype(np.uint8)
            cv2.fillConvexPoly(
                image,
                polygon,
                color=(int(rgb[2]), int(rgb[1]), int(rgb[0])),
                lineType=cv2.LINE_AA,
            )

        image_path = output_dir / f"{mesh_path.stem}_{view_name}.png"
        temporary_path = output_dir / f".{mesh_path.stem}_{view_name}.tmp.png"
        try:
            if temporary_path.exists():
                temporary_path.unlink()
            if not cv2.imwrite(str(temporary_path), image):
                raise RuntimeError(f"Could not encode rendered image: {image_path}")
            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise RuntimeError(f"Renderer failed to write image: {image_path}")
            temporary_path.replace(image_path)
        except OSError as error:
            raise RuntimeError(f"Could not write rendered image: {image_path}") from error
        finally:
            if temporary_path.is_file():
                temporary_path.unlink()
        paths[view_name] = image_path
    return paths


def visualize_mesh(mesh_path: Path, width: int, height: int) -> dict[str, Path]:
    """Load one mesh, print its geometry counts, and render four views."""
    mesh_path = mesh_path.resolve()
    mesh = load_mesh(mesh_path)
    if mesh_path.suffix.lower() == ".obj":
        vertex_count, face_count = count_obj_topology(mesh_path)
    else:
        vertex_count = len(mesh.vertices)
        face_count = len(mesh.triangles)
    output_paths = render_views(mesh, mesh_path, width, height)
    print(f"{mesh_path}: {vertex_count} vertices, {face_count} faces")
    for view_name, image_path in output_paths.items():
        print(f"  {view_name}: {image_path}")
    return output_paths


def positive_integer(value: str) -> int:
    """Parse a strictly positive command-line integer."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render front, side, top, and perspective views of triangle meshes."
    )
    parser.add_argument("target", type=Path, help="mesh file or FIND output directory")
    parser.add_argument(
        "--width", type=positive_integer, default=1024, help="PNG width (default: 1024)"
    )
    parser.add_argument(
        "--height", type=positive_integer, default=768, help="PNG height (default: 768)"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for mesh_path in discover_mesh_paths(args.target):
        visualize_mesh(mesh_path, args.width, args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
