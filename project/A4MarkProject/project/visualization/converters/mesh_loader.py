"""Load supported triangle-mesh formats into one Open3D representation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import open3d as o3d

from visualization.utils.validator import SUPPORTED_MESH_SUFFIXES, validate_mesh_path


DEFAULT_MESH_COLOR = (0.36, 0.62, 0.82)


def _obj_index(raw_index: str, item_count: int, line_number: int) -> int:
    index = int(raw_index)
    if index == 0:
        raise ValueError(f"OBJ index cannot be zero at line {line_number}")
    resolved = index - 1 if index > 0 else item_count + index
    if not 0 <= resolved < item_count:
        raise ValueError(f"OBJ index is out of range at line {line_number}")
    return resolved


def _load_basic_mtl_color(
    obj_path: Path,
    library_names: list[str],
    material_name: str,
) -> tuple[float, float, float]:
    """Read the diffuse color for one OBJ material without hiding unsupported data."""
    material_found = False
    diffuse_color: tuple[float, float, float] | None = None
    alpha = 1.0
    has_diffuse_texture = False

    for library_name in library_names:
        library_path = (obj_path.parent / library_name).resolve()
        current_material: str | None = None
        with library_path.open("r", encoding="utf-8-sig") as material_file:
            for line_number, source_line in enumerate(material_file, start=1):
                fields = source_line.partition("#")[0].strip().split()
                if not fields:
                    continue
                if fields[0] == "newmtl":
                    if len(fields) < 2:
                        raise ValueError(
                            f"MTL material name is missing in {library_path} at line {line_number}"
                        )
                    current_material = " ".join(fields[1:])
                    if current_material == material_name:
                        material_found = True
                elif current_material == material_name and fields[0] == "Kd":
                    if len(fields) < 4:
                        raise ValueError(
                            f"MTL diffuse color is incomplete in {library_path} at line {line_number}"
                        )
                    diffuse_color = tuple(float(value) for value in fields[1:4])
                    if (
                        not all(math.isfinite(value) for value in diffuse_color)
                        or not all(0.0 <= value <= 1.0 for value in diffuse_color)
                    ):
                        raise ValueError(
                            f"MTL diffuse color must be finite and within 0..1 in {library_path}"
                        )
                elif current_material == material_name and fields[0] in {"d", "Tr"}:
                    if len(fields) < 2:
                        raise ValueError(
                            f"MTL transparency is incomplete in {library_path} at line {line_number}"
                        )
                    parsed_alpha = float(fields[1])
                    alpha = parsed_alpha if fields[0] == "d" else 1.0 - parsed_alpha
                elif current_material == material_name and fields[0] == "map_Kd":
                    has_diffuse_texture = True

    if not material_found:
        raise ValueError(f"OBJ material was not found in its MTL libraries: {material_name}")
    if diffuse_color is None:
        raise ValueError(f"OBJ material has no supported Kd diffuse color: {material_name}")
    if not math.isfinite(alpha) or not math.isclose(alpha, 1.0):
        raise ValueError("Transparent OBJ materials are not supported")
    if has_diffuse_texture:
        raise ValueError("Textured OBJ materials are not supported")
    return diffuse_color


def get_obj_basic_material_color(path: str | Path) -> tuple[float, float, float] | None:
    """Return one supported OBJ/MTL diffuse color, if the OBJ assigns one."""
    obj_path = Path(path).expanduser().resolve()
    library_names: list[str] = []
    used_materials: set[str] = set()
    try:
        with obj_path.open("r", encoding="utf-8-sig") as obj_file:
            for line_number, source_line in enumerate(obj_file, start=1):
                fields = source_line.partition("#")[0].strip().split()
                if not fields:
                    continue
                if fields[0] == "mtllib":
                    if len(fields) < 2:
                        raise ValueError(
                            f"OBJ material library is missing at line {line_number}"
                        )
                    library_names.extend(fields[1:])
                elif fields[0] == "usemtl":
                    if len(fields) < 2:
                        raise ValueError(f"OBJ material name is missing at line {line_number}")
                    used_materials.add(" ".join(fields[1:]))
        if not used_materials:
            return None
        if len(used_materials) > 1:
            raise ValueError("OBJ files using multiple materials are not supported")
        if not library_names:
            raise ValueError("OBJ uses a material but declares no MTL library")
        return _load_basic_mtl_color(
            obj_path,
            library_names,
            next(iter(used_materials)),
        )
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Could not parse OBJ mesh {obj_path}: {error}") from error


def _load_obj_mesh(mesh_path: Path) -> o3d.geometry.TriangleMesh:
    """Parse OBJ geometry without merging duplicate vertex records."""
    vertices: list[tuple[float, float, float]] = []
    vertex_colors: list[tuple[float, float, float] | None] = []
    normals: list[tuple[float, float, float]] = []
    texture_coordinates: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    triangle_uvs: list[tuple[float, float]] = []
    all_corners_have_uvs = True
    normal_by_vertex: dict[int, int] = {}
    normals_are_vertex_aligned = True
    has_split_corner_normals = False
    material_libraries: list[str] = []
    used_materials: set[str] = set()

    try:
        with mesh_path.open("r", encoding="utf-8-sig") as obj_file:
            for line_number, source_line in enumerate(obj_file, start=1):
                line = source_line.partition("#")[0].strip()
                if not line:
                    continue
                fields = line.split()
                record = fields[0]
                if record == "v":
                    if len(fields) < 4:
                        raise ValueError(f"OBJ vertex is incomplete at line {line_number}")
                    position = tuple(float(value) for value in fields[1:4])
                    if not all(math.isfinite(value) for value in position):
                        raise ValueError(f"OBJ vertex is not finite at line {line_number}")
                    vertices.append(position)
                    color_fields = fields[5:8] if len(fields) >= 8 else fields[4:7]
                    if len(color_fields) == 3:
                        color = tuple(float(value) for value in color_fields)
                        if (
                            not all(math.isfinite(value) for value in color)
                            or not all(0.0 <= value <= 255.0 for value in color)
                        ):
                            raise ValueError(
                                f"OBJ vertex color must be finite and within 0..255 at line {line_number}"
                            )
                        if max(color) > 1.0:
                            color = tuple(value / 255.0 for value in color)
                        vertex_colors.append(color)
                    else:
                        vertex_colors.append(None)
                elif record == "vn":
                    if len(fields) < 4:
                        raise ValueError(f"OBJ normal is incomplete at line {line_number}")
                    normal = tuple(float(value) for value in fields[1:4])
                    if not all(math.isfinite(value) for value in normal):
                        raise ValueError(f"OBJ normal is not finite at line {line_number}")
                    normals.append(normal)
                elif record == "vt":
                    if len(fields) < 3:
                        raise ValueError(f"OBJ texture coordinate is incomplete at line {line_number}")
                    texture_coordinate = (float(fields[1]), float(fields[2]))
                    if not all(math.isfinite(value) for value in texture_coordinate):
                        raise ValueError(
                            f"OBJ texture coordinate is not finite at line {line_number}"
                        )
                    texture_coordinates.append(texture_coordinate)
                elif record == "mtllib":
                    if len(fields) < 2:
                        raise ValueError(f"OBJ material library is missing at line {line_number}")
                    material_libraries.extend(fields[1:])
                elif record == "usemtl":
                    if len(fields) < 2:
                        raise ValueError(f"OBJ material name is missing at line {line_number}")
                    used_materials.add(" ".join(fields[1:]))
                elif record == "f":
                    if len(fields) < 4:
                        raise ValueError(f"OBJ face has fewer than three vertices at line {line_number}")
                    corners: list[tuple[int, int | None, int | None]] = []
                    for token in fields[1:]:
                        parts = token.split("/")
                        vertex_index = _obj_index(parts[0], len(vertices), line_number)
                        uv_index = (
                            _obj_index(parts[1], len(texture_coordinates), line_number)
                            if len(parts) > 1 and parts[1]
                            else None
                        )
                        normal_index = (
                            _obj_index(parts[2], len(normals), line_number)
                            if len(parts) > 2 and parts[2]
                            else None
                        )
                        corners.append((vertex_index, uv_index, normal_index))
                    for offset in range(1, len(corners) - 1):
                        triangle = (corners[0], corners[offset], corners[offset + 1])
                        triangles.append(tuple(corner[0] for corner in triangle))
                        if all(corner[1] is not None for corner in triangle):
                            triangle_uvs.extend(
                                texture_coordinates[corner[1]] for corner in triangle
                            )
                        else:
                            all_corners_have_uvs = False
                        for vertex_index, _uv_index, normal_index in triangle:
                            if normal_index is None:
                                normals_are_vertex_aligned = False
                                continue
                            previous = normal_by_vertex.setdefault(vertex_index, normal_index)
                            if previous != normal_index:
                                normals_are_vertex_aligned = False
                                if normals[previous] != normals[normal_index]:
                                    has_split_corner_normals = True
        if has_split_corner_normals:
            raise ValueError(
                "OBJ split/corner normals cannot be represented without changing vertex topology"
            )
        if len(used_materials) > 1:
            raise ValueError("OBJ files using multiple materials are not supported")
        material_color = None
        if used_materials:
            if not material_libraries:
                raise ValueError("OBJ uses a material but declares no MTL library")
            material_color = _load_basic_mtl_color(
                mesh_path,
                material_libraries,
                next(iter(used_materials)),
            )
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Could not parse OBJ mesh {mesh_path}: {error}") from error

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(
            np.asarray(vertices, dtype=np.float64).reshape((-1, 3))
        ),
        o3d.utility.Vector3iVector(
            np.asarray(triangles, dtype=np.int32).reshape((-1, 3))
        ),
    )
    has_any_vertex_color = any(color is not None for color in vertex_colors)
    if has_any_vertex_color and not all(color is not None for color in vertex_colors):
        raise ValueError(f"Could not parse OBJ mesh {mesh_path}: mixed vertex color records")
    if vertices and all(color is not None for color in vertex_colors):
        colors = np.asarray(vertex_colors, dtype=np.float64)
        if material_color is not None:
            colors *= np.asarray(material_color, dtype=np.float64)
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            colors
        )
    elif vertices and material_color is not None:
        # Open3D 0.18 on Windows can access-violate inside
        # TriangleMesh.paint_uniform_color even for a valid non-empty mesh.
        # Assigning the equivalent vertex-color buffer is deterministic and
        # avoids terminating the whole reconstruction process.
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            np.tile(np.asarray(material_color, dtype=np.float64), (len(vertices), 1))
        )
    if (
        normals_are_vertex_aligned
        and len(normal_by_vertex) == len(vertices)
        and len(normals) > 0
    ):
        mesh.vertex_normals = o3d.utility.Vector3dVector(
            np.asarray([normals[normal_by_vertex[index]] for index in range(len(vertices))])
        )
    if triangles and all_corners_have_uvs and len(triangle_uvs) == len(triangles) * 3:
        mesh.triangle_uvs = o3d.utility.Vector2dVector(
            np.asarray(triangle_uvs, dtype=np.float64)
        )
    return mesh


def load_mesh(path: str | Path) -> o3d.geometry.TriangleMesh:
    """Load and validate a non-empty triangular mesh with vertex normals."""
    mesh_path = validate_mesh_path(path)
    if mesh_path.suffix.lower() == ".obj":
        mesh = _load_obj_mesh(mesh_path)
    else:
        try:
            mesh = o3d.io.read_triangle_mesh(
                str(mesh_path),
                enable_post_processing=False,
            )
        except Exception as error:
            raise ValueError(f"Could not read mesh: {mesh_path}") from error

    if len(mesh.vertices) == 0:
        raise ValueError(f"Mesh has no vertices: {mesh_path}")
    if len(mesh.triangles) == 0:
        raise ValueError(f"Mesh has no faces: {mesh_path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


__all__ = [
    "DEFAULT_MESH_COLOR",
    "SUPPORTED_MESH_SUFFIXES",
    "get_obj_basic_material_color",
    "load_mesh",
]
