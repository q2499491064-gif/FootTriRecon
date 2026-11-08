"""Read-only visibility diagnostics for the existing A4 initializer."""

import numpy as np
from scipy.optimize import least_squares

from .geometry import ViewEvidence, merge_overlapping_segments
from .optimizer import (
    FitConfig,
    _associations,
    _initial_hypotheses,
    _line_residual,
    _rectangle,
    _support,
)


DEFAULT_VIEW_GROUPS = (
    ("top",),
    ("medial",),
    ("lateral",),
    ("top", "medial"),
    ("top", "lateral"),
    ("medial", "lateral"),
    ("top", "medial", "lateral"),
)


def _diagnostic_support(views, associations):
    """Use the production support gate, with its single-view analogue.

    Production requires two supported views, so it cannot distinguish useful
    from useless evidence in a one-view probe.  For that probe only, retain
    the same global edge rule: at least three segments on three physical edges,
    including an opposite pair.  Two- and three-view probes call the unchanged
    production ``_support`` function directly.
    """
    supported, per_view = _support(views, associations)
    if len(views) == 1:
        values = next(iter(per_view.values()))
        edges = set(values["edges"])
        supported = (
            values["segments"] >= 3
            and len(edges) >= 3
            and ({0, 2} <= edges or {1, 3} <= edges)
        )
    return supported, per_view


def _refine_hypothesis(views, plane, config, parameters):
    """Run the initializer's existing staged association/refinement steps."""
    cameras = [view.camera for view in views]
    parameters = parameters.copy()
    rejected_at = None
    for threshold in (10.0, 6.0, config.line_threshold_px):
        corners, _, _ = _rectangle(parameters, plane, True)
        assignments = _associations(views, corners, cameras, threshold)
        if sum(len(item[0]) for item in assignments) < 3:
            rejected_at = threshold
            break
        initial = parameters.copy()
        extent = np.exp(parameters[0]) * 297.0
        lower = initial - np.array([0.5, 0.3, extent * 0.5, extent * 0.5])
        upper = initial + np.array([0.5, 0.3, extent * 0.5, extent * 0.5])
        fit = least_squares(
            lambda value: _line_residual(
                views,
                cameras,
                _rectangle(value, plane, True)[0],
                assignments,
            ),
            parameters,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=2.0,
            x_scale="jac",
            max_nfev=config.max_nfev,
        )
        parameters = fit.x
    corners, _, _ = _rectangle(parameters, plane, True)
    assignments = _associations(
        views, corners, cameras, config.line_threshold_px
    )
    supported, per_view = _diagnostic_support(views, assignments)
    return {
        "supported": bool(supported),
        "support": per_view,
        "associated_segment_count": int(
            sum(len(item[0]) for item in assignments)
        ),
        "native_per_mm": float(np.exp(parameters[0])),
        "refinement_rejected_at_px": rejected_at,
    }


def diagnose_geometry(views, plane, config=None, view_groups=None):
    """Diagnose current initializer support for explicit view subsets."""
    config = config or FitConfig()
    view_groups = tuple(view_groups or DEFAULT_VIEW_GROUPS)
    by_name = {view.name: view for view in views}
    if len(by_name) != len(views):
        raise ValueError("Geometry diagnostics require distinct view names")

    results = []
    for group in view_groups:
        group = tuple(group)
        if not group or len(group) > 3 or len(set(group)) != len(group):
            raise ValueError("Each diagnostic group requires one to three views")
        missing = [name for name in group if name not in by_name]
        if missing:
            raise ValueError(f"Unknown diagnostic views: {missing}")
        selected = []
        for name in group:
            view = by_name[name]
            selected.append(
                ViewEvidence(
                    view.name,
                    view.camera,
                    merge_overlapping_segments(view.segments),
                    view.object_points,
                    view.image_points,
                )
            )

        hypotheses = _initial_hypotheses(selected, plane, config)
        candidates = [
            _refine_hypothesis(selected, plane, config, parameters)
            for _, parameters in hypotheses
        ]
        supported = [item for item in candidates if item["supported"]]
        best_pool = supported or candidates
        best = max(
            best_pool,
            key=lambda item: item["associated_segment_count"],
            default=None,
        )
        if not hypotheses:
            reason = "INSUFFICIENT_A4_GEOMETRY:NO_INITIAL_RECTANGLE_HYPOTHESIS"
        elif not supported and len(group) == 1:
            reason = "INSUFFICIENT_A4_GEOMETRY:NO_SINGLE_VIEW_RECTANGLE_SUPPORT"
        elif not supported:
            reason = "INSUFFICIENT_A4_GEOMETRY:NO_CROSS_VIEW_RECTANGLE_SUPPORT"
        else:
            reason = None
        results.append(
            {
                "label": "+".join(group),
                "views_used": list(group),
                "line_counts": {view.name: len(view.segments) for view in selected},
                "status": "PASS" if supported else "FAIL",
                "has_candidate_rectangle": bool(supported),
                "candidate_count": len(supported),
                "initial_hypothesis_count": len(hypotheses),
                "failure_reason": reason,
                "best_attempt": best,
            }
        )
    return {
        "schema_version": "partial-a4-geometry-diagnostic-1",
        "thresholds": vars(config).copy(),
        "groups": results,
    }
