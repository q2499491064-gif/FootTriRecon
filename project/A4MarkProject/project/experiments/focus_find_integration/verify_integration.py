"""Verify the persisted Phase 6 artifacts independently of the pipeline call."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reconstruction.focus_find.validator import load_obj, validate_mesh


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    experiment = PROJECT_ROOT / "experiments" / "focus_find_integration"
    expected = json.loads((experiment / "results.json").read_text(encoding="utf-8"))
    output = PROJECT_ROOT / "outputs" / "focus_find_integration" / "0037_phase6"
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    result = json.loads((output / "phase6_result.json").read_text(encoding="utf-8"))
    if expected["status"] != "PASS" or metadata["status"] != "PASS" or result["status"] != "PASS":
        raise RuntimeError("A Phase 6 status is not PASS")

    hash_records = [
        expected["official_runtime"]["artifact_manifest"],
        expected["official_runtime"]["mesh"],
        expected["parameters"]["shape"],
        expected["parameters"]["pose"],
        expected["parameters"]["registration"],
        expected["output"]["mesh"],
        expected["output"]["shape"],
        expected["output"]["camera"],
        expected["output"]["metadata"],
        expected["output"]["result"],
    ]
    for record in hash_records:
        path = PROJECT_ROOT / record["path"]
        actual = _sha256(path)
        if actual.lower() != record["sha256"].lower():
            raise RuntimeError(f"SHA256 mismatch for {path}: {actual}")

    vertices, faces = load_obj(output / "find" / "reconstruction.obj")
    mesh_report = validate_mesh(vertices, faces, max_abs_coordinate=10.0)
    if mesh_report["vertex_count"] != 44395 or mesh_report["face_count"] != 88786:
        raise RuntimeError("Unexpected FIND mesh topology")
    if metadata["official_mesh_comparison"]["faces_exact"] is not True:
        raise RuntimeError("FINDWrapper faces differ from official FOCUS-O")
    if metadata["official_mesh_comparison"]["max_vertex_abs_error"] > 1e-6:
        raise RuntimeError("FINDWrapper vertices differ from official FOCUS-O")

    source = PROJECT_ROOT / "outputs" / "focus_demo" / "multiview_0037" / "prediction"
    copied = output / "focus_runtime" / "prediction"
    view_names = sorted(path.name for path in source.iterdir() if path.is_dir())
    if len(view_names) != 24:
        raise RuntimeError(f"Expected 24 Phase 3 views, found {len(view_names)}")
    for name in view_names:
        if (source / name / "toc.png").read_bytes() != (copied / name / "toc.png").read_bytes():
            raise RuntimeError(f"Raw TOC changed across the environment boundary: {name}")
    if {view["foreground_source"] for view in metadata["toc"]["views"]} != {
        "official mask.png > 0"
    }:
        raise RuntimeError("TOC audit did not use the official mask semantics")

    for name, shape in (("shape.npy", (100,)), ("pose.npy", (100,)), ("registration.npy", (9,))):
        values = np.load(output / "focus_runtime" / name, allow_pickle=False)
        if values.shape != shape or not np.isfinite(values).all():
            raise RuntimeError(f"Invalid serialized FIND parameter file: {name}")
    outer_log = (output / "log.txt").read_text(encoding="utf-8-sig")
    focus_log = (output / "focus_subprocess.log").read_text(encoding="utf-8")
    if "status=PASS" not in outer_log or "PHASE6_INTEGRATION_STATUS=SUCCESS" not in outer_log:
        raise RuntimeError("Phase 6 outer log lacks success markers")
    if "FOCUS_FIND_RUNTIME_STATUS=SUCCESS" not in focus_log:
        raise RuntimeError("FOCUS subprocess log lacks its success marker")
    if any(marker in outer_log + focus_log for marker in ("Traceback", "Exception", "RuntimeWarning")):
        raise RuntimeError("Phase 6 logs contain a silent-failure marker")

    acceptance = {
        "status": "PASS",
        "view_count": len(view_names),
        "raw_toc_byte_exact": True,
        "serialized_parameter_shapes": {"shape": [100], "pose": [100], "registration": [9]},
        "mesh_validation": mesh_report,
        "official_mesh_comparison": metadata["official_mesh_comparison"],
        "log_scan": "PASS",
        "hash_count": len(hash_records),
    }
    acceptance_path = output / "acceptance.json"
    acceptance_path.write_text(json.dumps(acceptance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(acceptance, indent=2))
    print("PHASE6_ARTIFACT_ACCEPTANCE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
