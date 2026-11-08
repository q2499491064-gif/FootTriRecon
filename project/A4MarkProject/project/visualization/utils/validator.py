"""Validate model files and discover canonical outputs in result directories."""

from __future__ import annotations

from pathlib import Path


SUPPORTED_MESH_SUFFIXES = frozenset({".obj", ".ply", ".glb", ".stl"})
DIRECTORY_LAYOUTS = {
    "find_demo": "output_mesh.obj",
    "find_foot3d": "fitted.obj",
}
MODEL_STEMS = (
    "annotated_model",
    "scaled_model",
    "reconstruction",
    "fitted",
    "output_mesh",
)
FORMAT_PRIORITY = (".glb", ".obj", ".ply", ".stl")


def validate_mesh_path(path: str | Path) -> Path:
    """Return a resolved supported mesh path or raise a contextual error."""
    mesh_path = Path(path).expanduser().resolve()
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file does not exist: {mesh_path}")
    if not mesh_path.is_file():
        raise ValueError(f"Expected a mesh file: {mesh_path}")
    if mesh_path.suffix.lower() not in SUPPORTED_MESH_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_MESH_SUFFIXES))
        raise ValueError(
            f"Unsupported mesh format '{mesh_path.suffix}': {mesh_path}. "
            f"Supported formats: {supported}"
        )
    return mesh_path


def discover_model_path(target: str | Path) -> Path:
    """Resolve a model file or the preferred output inside a result directory."""
    target_path = Path(target).expanduser().resolve()
    if not target_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {target_path}")
    if target_path.is_file():
        return validate_mesh_path(target_path)
    if not target_path.is_dir():
        raise ValueError(f"Expected a mesh file or directory: {target_path}")

    layout_name = DIRECTORY_LAYOUTS.get(target_path.name.lower())
    if layout_name is not None:
        layout_candidate = target_path / layout_name
        if layout_candidate.is_file():
            return layout_candidate.resolve()

    for stem in MODEL_STEMS:
        for suffix in FORMAT_PRIORITY:
            candidate = target_path / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate.resolve()

    raise ValueError(f"No supported 3D model found in directory: {target_path}")


__all__ = [
    "DIRECTORY_LAYOUTS",
    "FORMAT_PRIORITY",
    "MODEL_STEMS",
    "SUPPORTED_MESH_SUFFIXES",
    "discover_model_path",
    "validate_mesh_path",
]
