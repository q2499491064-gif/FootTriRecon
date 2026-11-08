"""Apply an explicit known-subject length/width calibration to an accepted mesh."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


from pathlib import Path
import argparse
import json
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--foot-length-mm", required=True, type=float)
    parser.add_argument("--foot-width-mm", required=True, type=float)
    args = parser.parse_args(argv)
    source = args.metric_run.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Output directory already exists; choose a new run")

    from experiments.phase5_non_metric_reconstruction.non_metric_camera import sha256
    from reconstruction.find.postprocess import _export_obj
    from reconstruction.focus_find.validator import load_obj, validate_mesh
    from reconstruction.partial_a4.subject_calibration import (
        calibrate_planar_dimensions,
    )
    from scale.metric_transform import write_strict_json
    from visualization.converters.obj_to_glb import convert_to_glb

    result_path = source / "result.json"
    mesh_path = source / "metric_find.obj"
    if not result_path.is_file() or not mesh_path.is_file():
        raise ValueError("Accepted partial-A4 result and metric_find.obj are required")
    source_result = json.loads(result_path.read_text(encoding="utf-8"))
    if source_result.get("SCALE_STATUS") != "AVAILABLE" or source_result.get("reasons"):
        raise ValueError("Subject calibration requires an accepted metric source run")
    vertices, faces = load_obj(mesh_path)
    validate_mesh(vertices, faces, max_abs_coordinate=10000.0)
    calibrated, report = calibrate_planar_dimensions(
        vertices,
        target_length_mm=args.foot_length_mm,
        target_width_mm=args.foot_width_mm,
    )
    report["source"] = {
        "metric_run": str(source),
        "metric_mesh_sha256": sha256(mesh_path),
        "metric_result_sha256": sha256(result_path),
        "target_source": "user_self_measurement",
        "a4_scale_reoptimized": False,
        "camera_reprojection_remains_valid": False,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".subject-calibration-", dir=output.parent) as temporary:
        folder = Path(temporary) / "run"
        folder.mkdir()
        obj_path = folder / "subject_calibrated.obj"
        glb_path = folder / "subject_calibrated.glb"
        _export_obj(obj_path, calibrated, faces)
        metre_obj = Path(temporary) / "subject_calibrated_metres.obj"
        _export_obj(metre_obj, calibrated * 0.001, faces)
        convert_to_glb(metre_obj, glb_path)
        shutil.copy2(source / "measurements.json", folder / "image_only_measurements.json")
        write_strict_json(folder / "calibration.json", report)
        report["artifacts"] = {
            "obj": {"path": obj_path.name, "unit": "mm", "sha256": sha256(obj_path)},
            "glb": {"path": glb_path.name, "unit": "m", "sha256": sha256(glb_path)},
        }
        write_strict_json(folder / "result.json", report)
        folder.rename(output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
