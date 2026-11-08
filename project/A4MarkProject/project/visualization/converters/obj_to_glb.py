"""Convert supported triangle meshes to validated GLB files."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import struct
from uuid import uuid4

import numpy as np
import open3d as o3d

from visualization.converters.mesh_loader import (
    DEFAULT_MESH_COLOR,
    get_obj_basic_material_color,
    load_mesh,
)
from visualization.utils.validator import validate_mesh_path


def _validate_round_trip(
    source_mesh: o3d.geometry.TriangleMesh,
    glb_path: Path,
) -> None:
    """Require the generated GLB to retain supported geometry attributes."""
    converted_mesh = load_mesh(glb_path)
    source_vertices = np.asarray(source_mesh.vertices)
    converted_vertices = np.asarray(converted_mesh.vertices)
    source_triangles = np.asarray(source_mesh.triangles)
    converted_triangles = np.asarray(converted_mesh.triangles)

    if source_vertices.shape != converted_vertices.shape:
        raise RuntimeError("GLB round-trip did not preserve vertex count")
    if source_triangles.shape != converted_triangles.shape:
        raise RuntimeError("GLB round-trip did not preserve triangle count")

    def sorted_rows(values: np.ndarray) -> np.ndarray:
        keys = tuple(values[:, index] for index in reversed(range(values.shape[1])))
        return values[np.lexsort(keys)]

    source_vertex_records = source_vertices
    converted_vertex_records = converted_vertices

    attribute_pairs = (
        (
            "vertex normals",
            source_mesh.has_vertex_normals(),
            converted_mesh.has_vertex_normals(),
            np.asarray(source_mesh.vertex_normals),
            np.asarray(converted_mesh.vertex_normals),
        ),
        (
            "vertex colors",
            source_mesh.has_vertex_colors(),
            converted_mesh.has_vertex_colors(),
            np.asarray(source_mesh.vertex_colors),
            np.asarray(converted_mesh.vertex_colors),
        ),
    )
    for name, source_has_attribute, converted_has_attribute, source, converted in attribute_pairs:
        if source_has_attribute != converted_has_attribute:
            raise RuntimeError(f"GLB round-trip did not preserve {name}")
        if source_has_attribute:
            if source.shape != converted.shape:
                raise RuntimeError(f"GLB round-trip did not preserve {name}")
            source_vertex_records = np.column_stack((source_vertex_records, source))
            converted_vertex_records = np.column_stack((converted_vertex_records, converted))

    # Open3D is allowed to reorder GLB vertices.  Global lexicographic sorting
    # is brittle because float32 GLB rounding can move one vertex across a sort
    # bucket and shift every following row.  Match geometry spatially first;
    # only coincident source vertices need an attribute-based tie-break.
    from scipy.spatial import cKDTree

    tree = cKDTree(converted_vertices)
    distances, matched_indices = tree.query(source_vertices, k=1)
    position_scale = max(
        1.0,
        float(np.max(np.abs(source_vertices))),
        float(np.max(np.abs(converted_vertices))),
    )
    # GLB positions are float32.  Match with the same absolute-plus-relative
    # contract used by the final round-trip comparison, instead of rejecting
    # harmless quantization above a fixed one-microunit threshold.
    position_tolerance = 1e-6 + 1e-5 * position_scale
    if np.max(distances) > position_tolerance:
        raise RuntimeError(
            "GLB round-trip moved vertex positions; "
            f"maximum nearest distance={float(np.max(distances))}"
        )
    matched_records = converted_vertex_records[matched_indices].copy()
    if len(np.unique(matched_indices)) != len(matched_indices):
        unique_positions, inverse, counts = np.unique(
            source_vertices, axis=0, return_inverse=True, return_counts=True
        )
        for group in np.flatnonzero(counts > 1):
            source_group = np.flatnonzero(inverse == group)
            candidates = np.asarray(
                tree.query_ball_point(unique_positions[group], r=position_tolerance),
                dtype=int,
            )
            if len(candidates) != len(source_group):
                raise RuntimeError(
                    "GLB round-trip changed coincident vertex multiplicity"
                )

            def attribute_order(records: np.ndarray) -> np.ndarray:
                attributes = np.rint(records[:, 3:] / 1e-5).astype(np.int64)
                keys = tuple(
                    attributes[:, index]
                    for index in reversed(range(attributes.shape[1]))
                )
                return np.lexsort(keys)

            source_order = attribute_order(source_vertex_records[source_group])
            candidate_order = attribute_order(converted_vertex_records[candidates])
            matched_indices[source_group[source_order]] = candidates[candidate_order]
            matched_records[source_group[source_order]] = converted_vertex_records[
                candidates[candidate_order]
            ]

    if not np.allclose(
        source_vertex_records,
        matched_records,
        rtol=1e-5,
        atol=1e-6,
    ):
        maximum = np.max(np.abs(source_vertex_records - matched_records), axis=0)
        raise RuntimeError(
            "GLB round-trip did not preserve vertex geometry or attributes; "
            f"maximum matched column errors={maximum.tolist()}"
        )

    # Compare connectivity after applying the proven source->GLB vertex map.
    # Sorting within a face intentionally ignores winding, matching the prior
    # geometric-signature contract while avoiding float sort instability.
    mapped_source_triangles = np.sort(matched_indices[source_triangles], axis=1)
    canonical_converted_triangles = np.sort(converted_triangles, axis=1)
    mapped_source_triangles = sorted_rows(mapped_source_triangles)
    canonical_converted_triangles = sorted_rows(canonical_converted_triangles)
    if not np.array_equal(mapped_source_triangles, canonical_converted_triangles):
        raise RuntimeError("GLB round-trip did not preserve triangle geometry")


def _embed_data_uri_buffer(
    glb_path: Path,
    base_color: tuple[float, float, float] | None = None,
) -> None:
    """Rewrite Open3D's data-URI GLB as a canonical GLB with a BIN chunk."""
    payload = glb_path.read_bytes()
    if len(payload) < 20 or payload[:4] != b"glTF":
        raise RuntimeError("Generated file does not have a valid GLB header")

    json_length, json_kind = struct.unpack_from("<I4s", payload, 12)
    if json_kind != b"JSON":
        raise RuntimeError("Generated GLB does not start with a JSON chunk")
    document = json.loads(payload[20 : 20 + json_length])
    buffers = document.get("buffers", [])
    if len(buffers) != 1:
        raise RuntimeError("Generated GLB must contain exactly one buffer")

    uri = buffers[0].get("uri")
    if uri is None:
        return
    prefix = "data:application/octet-stream;base64,"
    if not isinstance(uri, str) or not uri.startswith(prefix):
        raise RuntimeError("Generated GLB uses an unsupported buffer URI")

    binary = base64.b64decode(uri[len(prefix) :], validate=True)
    buffers[0].pop("uri")
    buffers[0]["byteLength"] = len(binary)

    if base_color is not None:
        materials = document.setdefault("materials", [])
        material_index = len(materials)
        materials.append(
            {
                "name": "OBJ basic material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*base_color, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.72,
                },
            }
        )
        for mesh_document in document.get("meshes", []):
            for primitive in mesh_document.get("primitives", []):
                primitive["material"] = material_index

    json_bytes = json.dumps(
        document,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    binary += b"\x00" * ((-len(binary)) % 4)
    total_length = 12 + 8 + len(json_bytes) + 8 + len(binary)
    canonical = b"".join(
        (
            struct.pack("<4sII", b"glTF", 2, total_length),
            struct.pack("<I4s", len(json_bytes), b"JSON"),
            json_bytes,
            struct.pack("<I4s", len(binary), b"BIN\x00"),
            binary,
        )
    )
    glb_path.write_bytes(canonical)


def convert_to_glb(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Convert OBJ, PLY, or STL to GLB and return the resolved output path."""
    source = validate_mesh_path(input_path)
    if source.suffix.lower() == ".glb":
        return source

    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else source.with_suffix(".glb")
    )
    if destination.suffix.lower() != ".glb":
        raise ValueError(f"GLB output must use the .glb extension: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / (
        f".{destination.stem}.{uuid4().hex}.tmp.glb"
    )
    mesh = o3d.geometry.TriangleMesh(load_mesh(source))
    base_color = (
        get_obj_basic_material_color(source)
        if source.suffix.lower() == ".obj"
        else None
    )
    if base_color is not None and mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors).copy()
        factors = np.asarray(base_color)
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            np.divide(
                colors,
                factors,
                out=np.ones_like(colors),
                where=factors != 0,
            )
        )
    if not mesh.has_vertex_colors():
        # Open3D 0.18 on Windows can access-violate inside
        # TriangleMesh.paint_uniform_color for otherwise valid small meshes.
        # Assigning the same concrete colour buffer is equivalent and keeps a
        # native crash from bypassing our fail-closed Python error handling.
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            np.tile(np.asarray(DEFAULT_MESH_COLOR, dtype=float), (len(mesh.vertices), 1))
        )

    try:
        written = o3d.io.write_triangle_mesh(
            str(temporary),
            mesh,
            write_vertex_normals=True,
            write_vertex_colors=True,
            write_triangle_uvs=True,
        )
        if not written or not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("Open3D did not produce a GLB file")
        _embed_data_uri_buffer(temporary, base_color)
        _validate_round_trip(mesh, temporary)
        temporary.replace(destination)
    except Exception as error:
        raise RuntimeError(
            f"Could not convert mesh from {source} to {destination}: {error}"
        ) from error
    finally:
        if temporary.is_file():
            temporary.unlink()

    return destination


__all__ = ["convert_to_glb"]
