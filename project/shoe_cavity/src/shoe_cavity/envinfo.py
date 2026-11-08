"""Environment record and cross-run reproducibility tolerance of the numerical results.

The chance-constrained designs come out of interior-point solves (cvxpy → Clarabel, with fall-backs). In one environment a rerun
is bit for bit the same (seven of the eight M3 configurations); across runs the stored ``main`` record differs from a fresh run
of the same code in the iteration path of one tier (the ±2σ tier ``c3`` takes 3 instead of 8 iterations, the difference then
travels on through the warm start into the Gaussian and scenario tiers). What moves is the 75 FFD variables along flat directions
(up to 0.9 mm); what the conclusions rest on (allowances, selected size, violation rates) moves by ≤ 0.01 mm / ≤ 0.11 pp.
Every result JSON therefore carries ``environment_record()`` (versions of the numerical stack, solver names and parameters,
thread settings), the versions in use are pinned in ``requirements-lock.txt``, and a reproduction is judged against
``REPRODUCIBILITY_TOLERANCE`` — the outputs decide, the design variables are a reference only — not against equality
(``compare_job_records``, ``scripts/check_m3_reproduction.py``; measurement and the choice of the values: M3 report, section 0.3).
"""
from __future__ import annotations

import os
import platform
import sys
from importlib import metadata

# A rerun reproduces a stored job when, design by design, the selected size and its status are equal, every allowance (design
# and Monte-Carlo mean) agrees within 0.01 mm, the largest surface displacement within 0.15 mm and every Monte-Carlo violation
# rate within 0.15 percentage point. These three outputs, with the selected size, are what the conclusions rest on and they
# decide (decision thread, 2026-10-16). The FFD design variables are a reference only: ``design_variable_mm_reference`` is
# reported (``design_variable_within_reference``) but does not decide, because the variables drift along flat directions of
# the program without changing any output.
# Measured between the stored M3 ``main`` record and a fresh run of the same code (largest over the four feet): allowance
# 0.008 mm, surface displacement 0.101 mm, violation rate 0.11 pp, design variable 0.88 mm (scenario tier; M3 report 0.3).
# The tolerance has to hold the drift already seen: 0.10 mm for the surface displacement would sit 0.001 mm under it and fail a
# first reproduction, so the limit is 0.15 mm (decision thread, 2026-10-16; still negligible against the millimetre-wide bands).
REPRODUCIBILITY_TOLERANCE = {"allowance_mm": 0.01, "surface_max_mm": 0.15, "violation_rate_pp": 0.15, "design_variable_mm_reference": 1.0}
_OUTPUT_KEYS = ("allowance_mm", "surface_max_mm", "violation_rate_pp")

_PACKAGES = ("numpy", "scipy", "cvxpy", "clarabel", "scs", "osqp", "matplotlib", "scikit-image", "trimesh")
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def solver_attempts() -> list | None:
    """The solver attempts of the staged quadratic programs, in order (name and parameters); None without cvxpy."""
    try:
        from .chance import _SOLVER_ATTEMPTS
    except ImportError:  # pragma: no cover - cvxpy is an optional dependency
        return None
    return [dict(kw) for kw in _SOLVER_ATTEMPTS]


def environment_record() -> dict:
    """Versions and settings the numbers of a result file depend on (JSON-ready)."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: v for p in _PACKAGES if (v := _version(p)) is not None},
        "solver_attempts": solver_attempts(),
        "threads": {k: os.environ[k] for k in _THREAD_VARS if k in os.environ},
        "argv": [os.path.basename(sys.argv[0])] + sys.argv[1:],
        "reproducibility_tolerance": dict(REPRODUCIBILITY_TOLERANCE),
    }


def with_environment(record: dict) -> dict:
    """``record`` with the environment record added (a copy; an existing ``environment`` key is replaced)."""
    return {**record, "environment": environment_record()}


def _rates(node, path=""):
    """All probabilities under a Monte-Carlo record (``designs[m]["mc"]``), as {path: value}."""
    out = {}
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("n", "kind", "mean_allowance", "std_allowance"):  # sample size, tag, lengths in mm
                continue
            out.update(_rates(v, f"{path}/{k}"))
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out[path] = float(node)
    return out


def _allowances(rec: dict) -> dict:
    """Every allowance of a design record in mm, as {path: value}: designed, graded, and the Monte-Carlo means."""
    out = {}
    for group in ("allowance", "graded_allowance"):
        for q, v in (rec.get(group) or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{group}/{q}"] = float(v)
    for kind, mc in (rec.get("mc") or {}).items():
        for q, v in (mc.get("per_quantity") or {}).items():
            if isinstance(v.get("mean_allowance"), (int, float)):
                out[f"mc/{kind}/{q}"] = float(v["mean_allowance"])
        if isinstance(mc.get("toe", {}).get("mean_allowance"), (int, float)):
            out[f"mc/{kind}/toe"] = float(mc["toe"]["mean_allowance"])
    return out


def compare_job_records(new: dict, old: dict, tol: dict | None = None) -> dict:
    """Compare two M3 job records (``docs/M3_results.json["runs"][config][foot]``) design by design.

    Returns, against ``tol`` (default ``REPRODUCIBILITY_TOLERANCE``): the largest difference of any allowance (mm), the largest
    surface displacement (mm) and any Monte-Carlo violation rate (percentage points), the designs whose selected size or size
    status differ, and the designs missing on either side; ``within_tolerance`` is true when the three outputs are inside, the
    sizes agree and no design is missing. The largest difference of any design variable (mm) is reported next to them and
    checked against the reference value (``design_variable_within_reference``), but does not decide. Where each difference
    occurs is returned too. Iteration counts, runtimes and solver status are not compared (they differ between solver
    versions); ``by_design`` has the four differences per design.
    """
    tol = tol or REPRODUCIBILITY_TOLERANCE
    worst = {k: (0.0, None) for k in ("design_variable_mm", "allowance_mm", "surface_max_mm", "violation_rate_pp")}
    by_design: dict = {}
    size_mismatch: list = []
    only_new = sorted(set(new["designs"]) - set(old["designs"]))
    only_old = sorted(set(old["designs"]) - set(new["designs"]))

    def note(key, value, where):
        if value > worst[key][0]:
            worst[key] = (value, where)

    for m in sorted(set(new["designs"]) & set(old["designs"])):
        a, b = new["designs"][m], old["designs"][m]
        row = dict.fromkeys(worst, 0.0)
        if len(a["d"]) == len(b["d"]):
            row["design_variable_mm"] = max((abs(x - y) for x, y in zip(a["d"], b["d"], strict=True)), default=0.0)
            note("design_variable_mm", row["design_variable_mm"], m)
        ya, yb = _allowances(a), _allowances(b)
        for k in ya.keys() & yb.keys():
            dv = abs(ya[k] - yb[k])
            row["allowance_mm"] = max(row["allowance_mm"], dv)
            note("allowance_mm", dv, f"{m}/{k}")
        sa, sb = (a.get("deformation") or {}).get("surface_max_mm"), (b.get("deformation") or {}).get("surface_max_mm")
        if sa is not None and sb is not None:
            row["surface_max_mm"] = abs(sa - sb)
            note("surface_max_mm", row["surface_max_mm"], m)
        ra, rb = _rates(a["mc"]), _rates(b["mc"])
        for k in ra.keys() & rb.keys():
            dr = 100.0 * abs(ra[k] - rb[k])
            row["violation_rate_pp"] = max(row["violation_rate_pp"], dr)
            note("violation_rate_pp", dr, f"{m}{k}")
        if any(a.get("size", {}).get(f) != b.get("size", {}).get(f) for f in ("n_size", "status")):
            size_mismatch.append(m)
        by_design[m] = row
    inside = all(worst[k][0] <= tol[k] for k in _OUTPUT_KEYS if k in tol)
    reference = tol.get("design_variable_mm_reference")
    return {
        "max_design_variable_diff_mm": worst["design_variable_mm"][0],
        "where_design_variable": worst["design_variable_mm"][1],
        "max_allowance_diff_mm": worst["allowance_mm"][0],
        "where_allowance": worst["allowance_mm"][1],
        "max_surface_max_diff_mm": worst["surface_max_mm"][0],
        "where_surface_max": worst["surface_max_mm"][1],
        "max_violation_rate_diff_pp": worst["violation_rate_pp"][0],
        "where_violation_rate": worst["violation_rate_pp"][1],
        "size_mismatch": size_mismatch,
        "by_design": by_design,
        "designs_only_in_new": only_new,
        "designs_only_in_old": only_old,
        "within_tolerance": bool(inside and not size_mismatch and not only_new and not only_old),
        "design_variable_within_reference": None if reference is None else bool(worst["design_variable_mm"][0] <= reference),
        "tolerance": dict(tol),
    }
