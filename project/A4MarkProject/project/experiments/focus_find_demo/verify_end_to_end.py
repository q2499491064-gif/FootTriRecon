"""Independently verify the persisted Phase 7 RGB-to-3D artifacts."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.converters.mesh_loader import load_mesh


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_hash(record: dict[str, object]) -> None:
    path = PROJECT_ROOT / str(record["path"])
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        raise RuntimeError(f"File size mismatch for {path}")
    actual = _sha256(path)
    if actual != record["sha256"]:
        raise RuntimeError(f"SHA256 mismatch for {path}: {actual}")


def independently_validate_obj(path: Path, max_abs_coordinate: float) -> dict[str, object]:
    """Parse and validate OBJ topology without importing production validators."""
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.strip().split()
            if not fields or fields[0] == "#":
                continue
            if fields[0] == "v":
                if len(fields) < 4:
                    raise RuntimeError("Independent OBJ validation found an invalid vertex")
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise RuntimeError("Independent OBJ validation requires triangular faces")
                indices = [int(value.split("/", 1)[0]) - 1 for value in fields[1:4]]
                faces.append(indices)
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    if vertex_array.ndim != 2 or vertex_array.shape[1:] != (3,) or len(vertex_array) == 0:
        raise RuntimeError("Independent OBJ validation found no vertices")
    if face_array.ndim != 2 or face_array.shape[1:] != (3,) or len(face_array) == 0:
        raise RuntimeError("Independent OBJ validation found no faces")
    if not np.isfinite(vertex_array).all():
        raise RuntimeError("Independent OBJ validation found non-finite vertices")
    if face_array.min() < 0 or face_array.max() >= len(vertex_array):
        raise RuntimeError("Independent OBJ validation found invalid face indices")
    if float(np.abs(vertex_array).max()) > max_abs_coordinate:
        raise RuntimeError("Independent OBJ validation found implausible coordinates")
    sorted_faces = np.sort(face_array, axis=1)
    if np.any(sorted_faces[:, 0] == sorted_faces[:, 1]) or np.any(
        sorted_faces[:, 1] == sorted_faces[:, 2]
    ):
        raise RuntimeError("Independent OBJ validation found degenerate faces")

    edges = Counter()
    for a, b, c in face_array.tolist():
        edges.update((tuple(sorted((a, b))), tuple(sorted((b, c))), tuple(sorted((c, a)))))
    watertight = bool(edges) and all(count == 2 for count in edges.values())
    if not watertight:
        raise RuntimeError("Independent OBJ validation found a non-watertight mesh")

    parent = list(range(len(vertex_array)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    used: set[int] = set()
    for a, b, c in face_array.tolist():
        used.update((a, b, c))
        union(a, b)
        union(b, c)
    connected_components = len({find(index) for index in used})
    if connected_components != 1 or len(used) != len(vertex_array):
        raise RuntimeError("Independent OBJ validation found disconnected geometry")
    minimum = vertex_array.min(axis=0)
    maximum = vertex_array.max(axis=0)
    return {
        "vertex_count": len(vertex_array),
        "face_count": len(face_array),
        "finite_vertices": True,
        "valid_face_indices": True,
        "watertight": True,
        "connected_components": connected_components,
        "bounds_min": minimum.tolist(),
        "bounds_max": maximum.tolist(),
        "max_abs_coordinate": float(np.abs(vertex_array).max()),
    }


def main() -> int:
    output = PROJECT_ROOT / "outputs" / "focus_find_demo"
    experiment = PROJECT_ROOT / "experiments" / "focus_find_demo"
    expected = json.loads((experiment / "results.json").read_text(encoding="utf-8"))
    result = json.loads((output / "phase7_result.json").read_text(encoding="utf-8"))
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    viewer = json.loads((output / "viewer_validation.json").read_text(encoding="utf-8"))
    if {expected["status"], result["status"], metadata["status"], viewer["status"]} != {"PASS"}:
        raise RuntimeError("A Phase 7 persisted status is not PASS")

    required = [
        output / "input",
        output / "reconstruction.obj",
        output / "shape.npy",
        output / "camera.json",
        output / "metadata.json",
        output / "visualization.png",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Phase 7 required outputs are missing: {', '.join(missing)}")

    for record in expected["hash_records"]:
        _assert_hash(record)
    _assert_hash(expected["checkpoints"]["toc"])
    _assert_hash(expected["checkpoints"]["find"])

    frozen_manifest = json.loads((output / "input" / "manifest.json").read_text(encoding="utf-8"))
    source = Path(frozen_manifest["source_sample"])
    if frozen_manifest["view_count"] != 24:
        raise RuntimeError("Phase 7 frozen input does not contain exactly 24 RGB views")
    for image in frozen_manifest["rgb"]:
        source_path = source / "rgb" / image["name"]
        frozen_path = output / "input" / "rgb" / image["name"]
        if _sha256(source_path) != image["sha256"] or source_path.read_bytes() != frozen_path.read_bytes():
            raise RuntimeError(f"Frozen RGB input differs from source: {image['name']}")
    for key, source_name in (("camera", "colmap.json"), ("keypoints", "keypoints.json")):
        record = frozen_manifest[key]
        frozen_path = PROJECT_ROOT / record["path"]
        source_path = source / source_name
        if (
            frozen_path.stat().st_size != record["bytes"]
            or _sha256(frozen_path) != record["sha256"]
            or source_path.read_bytes() != frozen_path.read_bytes()
        ):
            raise RuntimeError(f"Frozen {source_name} differs from its manifest or source")

    if result["prediction_mode"] != "official_predictor_from_rgb":
        raise RuntimeError("Phase 7 reused predictions instead of running RGB inference")
    runtime = metadata.get("focus_runtime_metadata", {})
    if runtime.get("prediction_mode") != "official_predictor_from_rgb" or runtime.get("view_count") != 24:
        raise RuntimeError("FOCUS runtime metadata does not prove fresh 24-view RGB inference")
    prediction = output / "focus_runtime" / "prediction"
    predicted_views = sorted(path for path in prediction.iterdir() if path.is_dir())
    if len(predicted_views) != 24:
        raise RuntimeError("FOCUS did not persist 24 fresh prediction directories")
    prediction_manifest = json.loads(
        (output / "prediction_manifest.json").read_text(encoding="utf-8")
    )
    required_prediction_files = {
        "rgb.png",
        "mask.png",
        "toc.png",
        "toc_unc.png",
        "normal.png",
        "norm_unc.png",
        "extra_preds.json",
        "colmap.json",
    }
    if prediction_manifest["view_count"] != 24 or set(
        prediction_manifest["required_files"]
    ) != required_prediction_files:
        raise RuntimeError("FOCUS prediction manifest has the wrong boundary contract")
    manifest_views = {view["name"]: view for view in prediction_manifest["views"]}
    if set(manifest_views) != {path.name for path in predicted_views}:
        raise RuntimeError("FOCUS prediction manifest view names do not match the output")
    toc_metadata = {
        Path(view["path"]).parent.name: view["sha256"] for view in metadata["toc"]["views"]
    }
    for view in predicted_views:
        file_records = manifest_views[view.name]["files"]
        if set(file_records) != required_prediction_files:
            raise RuntimeError(f"FOCUS prediction manifest is incomplete: {view.name}")
        for name, record in file_records.items():
            path = view / name
            if (
                not path.is_file()
                or path.stat().st_size == 0
                or path.stat().st_size != record["bytes"]
                or _sha256(path) != record["sha256"]
            ):
                raise RuntimeError(f"FOCUS prediction content mismatch: {view.name}/{name}")
        if toc_metadata.get(view.name) != file_records["toc.png"]["sha256"]:
            raise RuntimeError(f"TOC audit hash differs from prediction manifest: {view.name}")

    predicted_sides = metadata["footedness"]["predicted"]
    if len(predicted_sides) != 24 or set(predicted_sides) != {"L"}:
        raise RuntimeError("Phase 7 predicted side is inconsistent or mirrored")
    transforms = metadata["coordinate_transforms"]
    if any(
        transforms[key] != "none"
        for key in ("axis_sign_flip", "image_flip_or_transpose", "left_right_mirror")
    ):
        raise RuntimeError("Phase 7 contains an unapproved orientation transform")

    mesh_report = independently_validate_obj(
        output / "reconstruction.obj", max_abs_coordinate=10.0
    )
    if mesh_report["vertex_count"] != 44395 or mesh_report["face_count"] != 88786:
        raise RuntimeError("Phase 7 FIND topology is unexpected")
    if not mesh_report["watertight"] or mesh_report["connected_components"] != 1:
        raise RuntimeError("Phase 7 mesh is broken or disconnected")
    shape = np.load(output / "shape.npy", allow_pickle=False)
    if shape.shape != (100,) or shape.dtype != np.float32 or not np.isfinite(shape).all():
        raise RuntimeError("Phase 7 shape.npy is invalid")

    universal_obj = load_mesh(output / "reconstruction.obj")
    universal_glb = load_mesh(output / "reconstruction.glb")
    if len(universal_obj.vertices) == 0 or len(universal_obj.triangles) == 0:
        raise RuntimeError("Universal 3D Viewer loader returned an empty OBJ")
    if len(universal_glb.vertices) == 0 or len(universal_glb.triangles) == 0:
        raise RuntimeError("Universal 3D Viewer loader returned an empty GLB")
    viewer_ui = json.loads((output / "viewer_ui_validation.json").read_text(encoding="utf-8"))
    if (
        viewer_ui.get("status") != "PASS"
        or viewer_ui.get("index_http_status") != 200
        or viewer_ui.get("model_http_status") != 200
        or viewer_ui.get("config_http_status") != 200
        or viewer_ui.get("model_sha256") != _sha256(output / "reconstruction.glb")
    ):
        raise RuntimeError("Universal 3D Viewer HTTP/UI session evidence is invalid")
    with Image.open(output / "visualization.png") as image:
        pixels = np.asarray(image.convert("RGB"))
    if pixels.shape[0] < 600 or pixels.shape[1] < 800 or float(pixels.std()) < 1.0:
        raise RuntimeError("Phase 7 visualization is blank or unexpectedly small")

    outer_log = (output / "log.txt").read_text(encoding="utf-8")
    focus_log = (output / "focus_subprocess.log").read_text(encoding="utf-8")
    if "status=PASS" not in outer_log or "PHASE7_RGB_TO_3D_STATUS=SUCCESS" not in outer_log:
        raise RuntimeError("Phase 7 outer log lacks success markers")
    if "status=PASS" not in focus_log or "FOCUS_FIND_RUNTIME_STATUS=SUCCESS" not in focus_log:
        raise RuntimeError("Phase 7 FOCUS log lacks success markers")
    if any(marker in outer_log + focus_log for marker in ("Traceback", "Exception", "RuntimeWarning")):
        raise RuntimeError("Phase 7 logs contain a silent-failure marker")
    manual_review = expected["universal_viewer"]["manual_visual_review"]
    if manual_review["status"] != "PASS" or not manual_review["complete_foot_and_ankle"]:
        raise RuntimeError("Phase 7 manual Viewer review is absent or failed")

    acceptance = {
        "phase": 7,
        "status": "PASS",
        "fresh_rgb_prediction": True,
        "view_count": 24,
        "required_outputs": [str(path.relative_to(PROJECT_ROOT)).replace("\\", "/") for path in required],
        "mesh_validation": mesh_report,
        "shape": {"shape": [100], "dtype": "float32", "finite": True},
        "orientation": {
            "predicted_side": "L",
            "mirror_applied": False,
            "axis_sign_flip": "none",
            "manual_view": "PASS",
            "unexpected_flip": False,
            "visible_break_or_hole": False,
        },
        "universal_viewer": {
            "obj_loaded": True,
            "glb_loaded": True,
            "visualization_nonblank": True,
        },
        "log_scan": "PASS",
        "hash_count": len(expected["hash_records"]) + 2,
    }
    path = output / "acceptance.json"
    path.write_text(json.dumps(acceptance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(acceptance, indent=2))
    print("PHASE7_ARTIFACT_ACCEPTANCE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
