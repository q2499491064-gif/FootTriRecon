"""Refine an accepted metric FIND mesh using only A4-calibrated silhouettes."""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _positive(value, name):
    value = float(value)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{name} must be positive")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--outer-threshold", type=int, default=192)
    parser.add_argument("--inner-threshold", type=int, default=254)
    parser.add_argument("--reference-foot-length-mm", type=float)
    parser.add_argument("--reference-foot-width-mm", type=float)
    parser.add_argument("--acceptance-absolute-mm", type=float, default=2.0)
    parser.add_argument("--acceptance-relative", type=float, default=0.02)
    args = parser.parse_args(argv)
    source = args.metric_run.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Output directory already exists; choose a new run")
    if (args.reference_foot_length_mm is None) != (args.reference_foot_width_mm is None):
        parser.error("Reference length and width must be supplied together")
    for value, name in (
        (args.acceptance_absolute_mm, "acceptance-absolute-mm"),
        (args.acceptance_relative, "acceptance-relative"),
    ):
        _positive(value, name)

    from experiments.phase5_non_metric_reconstruction.non_metric_camera import sha256
    from reconstruction.find.postprocess import _export_obj
    from reconstruction.focus_find.validator import load_obj, validate_mesh
    from reconstruction.partial_a4.measurements import measure_planar_outline
    from reconstruction.partial_a4.silhouette_dimensions import estimate_silhouette_dimensions
    from reconstruction.partial_a4.subject_calibration import calibrate_planar_dimensions
    from scale.metric_transform import write_strict_json
    from visualization.converters.obj_to_glb import convert_to_glb

    result_path = source / "result.json"
    mesh_path = source / "metric_find.obj"
    camera_path = source / "camera_metric.json"
    if not all(path.is_file() for path in (result_path, mesh_path, camera_path)):
        raise ValueError("Accepted metric mesh, result and cameras are required")
    source_result = json.loads(result_path.read_text(encoding="utf-8"))
    if source_result.get("SCALE_STATUS") != "AVAILABLE" or source_result.get("reasons"):
        raise ValueError("Silhouette refinement requires an accepted metric source run")
    non_metric_run = Path(source_result["source"]["source_run"]).resolve()
    cameras = json.loads(camera_path.read_text(encoding="utf-8"))["views"]
    masks = {}
    mask_paths = {}
    for name in ("top", "medial", "lateral"):
        path = non_metric_run / "focus_runtime" / "prediction" / name / "mask.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Cannot read FOCUS silhouette: {path}")
        masks[name] = mask
        mask_paths[name] = path
    estimate = estimate_silhouette_dimensions(
        masks,
        cameras,
        outer_threshold=args.outer_threshold,
        inner_threshold=args.inner_threshold,
    )
    if estimate["status"] != "PASS":
        raise ValueError("Silhouette dimensions failed quality gates: " + ", ".join(estimate["reasons"]))

    vertices, faces = load_obj(mesh_path)
    validate_mesh(vertices, faces, max_abs_coordinate=10000.0)
    refined, calibration = calibrate_planar_dimensions(
        vertices,
        target_length_mm=estimate["foot_length_mm"],
        target_width_mm=estimate["foot_width_mm"],
    )
    final_measurements = measure_planar_outline(refined)
    report = {
        "schema_version": "a4-silhouette-refinement-1",
        "status": "PASS",
        "method": "image_only_silhouette_dimension_constrained_find_mesh",
        "silhouette_measurement": estimate,
        "source_mesh_measurement": measure_planar_outline(vertices),
        "refined_mesh_measurement": final_measurements,
        "calibration_steps": calibration["iterations"],
        "manual_dimensions_consumed": False,
        "independent_image_measurement": True,
        "camera_reprojection_revalidated": False,
        "shape_scope": "global plantar length/width; local anatomy remains FIND-predicted",
        "accuracy_claim": "single_subject_engineering_acceptance_only",
        "source": {
            "metric_run": str(source),
            "non_metric_run": str(non_metric_run),
            "metric_mesh_sha256": sha256(mesh_path),
            "metric_result_sha256": sha256(result_path),
            "metric_camera_sha256": sha256(camera_path),
            "mask_sha256": {name: sha256(path) for name, path in mask_paths.items()},
            "a4_scale_reoptimized": False,
        },
    }

    if args.reference_foot_length_mm is not None:
        reference = {
            "foot_length_mm": _positive(args.reference_foot_length_mm, "reference-foot-length-mm"),
            "foot_width_mm": _positive(args.reference_foot_width_mm, "reference-foot-width-mm"),
        }
        comparison = {}
        accepted = True
        for key in ("foot_length_mm", "foot_width_mm"):
            predicted = final_measurements[key]
            signed = predicted - reference[key]
            relative = abs(signed) / reference[key]
            passed = abs(signed) <= args.acceptance_absolute_mm and relative <= args.acceptance_relative
            accepted &= passed
            comparison[key] = {
                "prediction": predicted,
                "reference": reference[key],
                "signed_error_mm": signed,
                "absolute_error_mm": abs(signed),
                "absolute_relative_error": relative,
                "pass": passed,
            }
        report["held_out_reference_evaluation"] = {
            "status": "PASS" if accepted else "FAIL",
            "reference_used_for_calibration": False,
            "maximum_absolute_error_mm": args.acceptance_absolute_mm,
            "maximum_absolute_relative_error": args.acceptance_relative,
            "dimensions": comparison,
        }
        report["status"] = "PASS" if accepted else "FAIL"

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".silhouette-refinement-", dir=output.parent) as temporary:
        folder = Path(temporary) / "run"
        folder.mkdir()
        obj_path = folder / "silhouette_refined.obj"
        glb_path = folder / "silhouette_refined.glb"
        _export_obj(obj_path, refined, faces)
        metre_obj = Path(temporary) / "silhouette_refined_metres.obj"
        _export_obj(metre_obj, refined * 0.001, faces)
        convert_to_glb(metre_obj, glb_path)
        shutil.copy2(source / "measurements.json", folder / "source_mesh_measurements.json")
        write_strict_json(folder / "silhouette_measurements.json", estimate)
        write_strict_json(folder / "measurements.json", final_measurements)
        report["artifacts"] = {
            "obj": {"path": obj_path.name, "unit": "mm", "sha256": sha256(obj_path)},
            "glb": {"path": glb_path.name, "unit": "m", "sha256": sha256(glb_path)},
        }
        write_strict_json(folder / "result.json", report)
        folder.rename(output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
