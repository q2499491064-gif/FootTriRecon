"""Explicit same-subject planar dimension calibration for metric FIND meshes."""

import numpy as np

from .measurements import measure_planar_outline


def calibrate_planar_dimensions(
    vertices_mm,
    *,
    target_length_mm,
    target_width_mm,
    maximum_iterations=6,
):
    """Match known length/width without changing height or claiming validation.

    This is an optional subject-specific calibration, not an independent image
    measurement.  The operation is kept out of A4 scale recovery so the paper,
    camera, LOVO and acceptance diagnostics remain auditable and unchanged.
    """
    vertices = np.asarray(vertices_mm, dtype=np.float64)
    targets = np.asarray([target_length_mm, target_width_mm], dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 3
        or not np.isfinite(vertices).all()
        or targets.shape != (2,)
        or not np.isfinite(targets).all()
        or np.any(targets <= 0.0)
        or type(maximum_iterations) is not int
        or maximum_iterations <= 0
    ):
        raise ValueError("Finite mesh and positive target length/width are required")

    calibrated = vertices.copy()
    original_z = calibrated[:, 2].copy()
    steps = []
    for _ in range(maximum_iterations):
        measured = measure_planar_outline(calibrated)
        current = np.asarray(
            [measured["foot_length_mm"], measured["foot_width_mm"]],
            dtype=np.float64,
        )
        factors = targets / current
        if np.max(np.abs(factors - 1.0)) < 1e-10:
            break
        longitudinal = np.asarray(measured["longitudinal_axis_xy"], dtype=np.float64)
        longitudinal /= np.linalg.norm(longitudinal)
        transverse = np.array([-longitudinal[1], longitudinal[0]])
        basis = np.column_stack((longitudinal, transverse))
        centre = 0.5 * (
            calibrated[:, :2].min(axis=0) + calibrated[:, :2].max(axis=0)
        )
        local = (calibrated[:, :2] - centre) @ basis
        calibrated[:, :2] = (local * factors) @ basis.T + centre
        calibrated[:, 2] = original_z
        steps.append(
            {
                "input_length_mm": float(current[0]),
                "input_width_mm": float(current[1]),
                "length_factor": float(factors[0]),
                "width_factor": float(factors[1]),
                "longitudinal_axis_xy": longitudinal.tolist(),
            }
        )

    final = measure_planar_outline(calibrated)
    residual = np.asarray(
        [final["foot_length_mm"], final["foot_width_mm"]]
    ) - targets
    if np.max(np.abs(residual)) > 1e-5 or not np.array_equal(
        calibrated[:, 2], original_z
    ):
        raise RuntimeError("Subject dimension calibration did not converge exactly")
    report = {
        "schema_version": "subject-planar-dimension-calibration-1",
        "method": "iterative_minimum_area_rectangle_axis_scaling",
        "target_foot_length_mm": float(targets[0]),
        "target_foot_width_mm": float(targets[1]),
        "iterations": steps,
        "result": final,
        "height_coordinates_changed": False,
        "independent_image_measurement": False,
        "accuracy_claim": "matches_user_provided_planar_dimensions_by_construction",
    }
    return calibrated, report
