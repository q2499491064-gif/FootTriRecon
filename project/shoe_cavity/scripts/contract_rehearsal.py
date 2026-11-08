#!/usr/bin/env python3
"""Contract rehearsal: part-1 output → file contract → cavity optimisation → printable shoe body (nothing here is acceptance data).

Plays the hand-over between the two parts with what exists today, to find the gaps in the contract (fields, units, frames, ground
convention, interfaces) before the real hand-over. Report: project/reports/shoe_cavity_契约联调演练.md.

* part-1 side: the part-1 code in the repository (``project/A4MarkProject/project/measurement``, spec v2.4) measures the Foot3D
  Multiview meshes. The meshes (``--fits``: ``<case>/mesh.obj``, metres, dataset world frame) are 3-view reconstructions of the project
  chain, the scans (``--gt``) are the reference. The measurement dict is written as the part-1 function returns it; ``adapt`` adds only what
  the loader rejects, and every addition is a gap of the part-1 output. This script is the only place outside the part-1 code that imports
  part-1 code (the package ``src/shoe_cavity`` stays independent).
* uncertainty: ``foot_uncertainty.json`` is written from the contract text (``contract.py`` docstring), not through ``UncertaintyModel``:
  assumed σ (no part-1 uncertainty exists yet) with the common ground term; ``--empirical`` adds a variant whose bias / σ are those of the
  *other* cases (fit − scan, leave one out).
* girth estimates (file contract foot-input-v1.1): ``probe_girth_estimates`` hand-writes the ``girth_estimates`` block and the v1.1 uncertainty file from
  the contract text and the numbers of the part-1 report (``reports/围度估计_契约字段_girth_estimates.md``) and loads them (a first-contract file for contrast).
* part-2 side: ``load_foot_input`` → ``CavityCase`` (Gaussian tier, M3 main configuration) → optionally the printable shoe body.
  Since the P4 quality rules (``quality.py``) the loader blocks flagged inputs and adds σ terms; the rehearsal loads with ``on_block="return"``
  (a blocked case is still run and tabulated) and records ``quality`` per case. The tables of the report were made before the rules existed.

Ground convention: the Foot3D scene floor is not the floor of the foot (the scans float ~4 mm, the 3-view fits sink 3–17 mm), so the
rehearsal runs both conventions of the part-1 spec: ``scene`` (the mesh as given, heights against z = 0) and ``contact`` (the mesh lowered by
its own plantar contact height before it is measured).

Writes docs/contract_rehearsal/summary.json (aggregates only) and, in ``--out`` (default /mnt/project-files/shoe_cavity/契约联调演练; the
numbers are Foot3D-derived and stay out of the repository): per_case.json / per_case.csv, the written foot_input directories under work/, the
optimised lasts (``<case>_<convention>[_emp]/last_lattice.npz``) and, for ``--print`` cases, STL / 3MF / plan.json of the printable body.

Usage: python scripts/contract_rehearsal.py --fits <dir> --gt <dir> --out <dir> [--cases 0036,0047] [--chain 0036,0047 [--print 0036] [--empirical]]
       python scripts/contract_rehearsal.py --fits x --gt y --out <dir> --summarise-only
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from shoe_cavity.contract import (  # noqa: E402
    ASSUMED_RHO,
    ASSUMED_SIGMA,
    GROUND_SIGMA_PLACEHOLDER,
    KEY_QUANTITIES,
    UNCERTAIN_OPTIONAL,
    ContractError,
    load_foot_input,
)
from shoe_cavity.foot_measure import DEFAULT_PARAMS  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402
from shoe_cavity.last_metrics import REQUIRED_PLANES, FootTargets  # noqa: E402
from shoe_cavity.meshio import read_obj, write_obj  # noqa: E402

PART1_ROOT = REPO / "project" / "A4MarkProject" / "project"
CASES = [f"{i:04d}" for i in range(35, 49)]
QUANTITIES = KEY_QUANTITIES + UNCERTAIN_OPTIONAL  # the 11 uncertain quantities the contract carries
OUT_DOCS = ROOT / "docs" / "contract_rehearsal"
DEFAULT_OUT = Path("/mnt/project-files/shoe_cavity/契约联调演练")
# hand-written from the contract text and part-1 spec 6.4 (heights ×1, girths ×2, GB instep girth 1.9, HW 0.15; FL/FW/BW 0)
GROUND_COEFF = {"BG": 2.0, "IG": 2.0, "IG_GB": 1.9, "IH": 1.0, "TH": 1.0, "BH": 1.0, "HPH": 1.0, "HW": 0.15}
SIGMA_GROUND = GROUND_SIGMA_PLACEHOLDER  # mm, σ_plane placeholder (paper-surface height uncertainty, 0.4)


# ---------------------------------------------------------------------------------------------------------
# part-1 side
# ---------------------------------------------------------------------------------------------------------


def part1():
    """The part-1 measurement module of the repository (imported by path; it shares no code with ``shoe_cavity``)."""
    if str(PART1_ROOT) not in sys.path:
        sys.path.insert(0, str(PART1_ROOT))
    mod = importlib.import_module("measurement.foot_measure")
    return mod


def measure_part1(V_mm: np.ndarray, F: np.ndarray, footedness: str = "left") -> dict:
    return part1().measure_foot(V_mm, F, footedness)


def lowered_to_contact(V_mm: np.ndarray, F: np.ndarray, footedness: str = "left") -> tuple[np.ndarray, float]:
    """The mesh lowered by its plantar contact height z_c (part-1 ``qc.floor_offset``): the sole at z = 0."""
    z_c = float(measure_part1(V_mm, F, footedness)["qc"]["floor_offset"])
    return V_mm - np.array([0.0, 0.0, z_c]), z_c


def json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(type(o))


def count_nonfinite(o) -> int:
    """Number of NaN / ±inf values in a nested dict / list (they would be written as the non-standard tokens NaN / Infinity)."""
    if isinstance(o, dict):
        return sum(count_nonfinite(v) for v in o.values())
    if isinstance(o, (list, tuple, np.ndarray)):
        return sum(count_nonfinite(v) for v in o)
    return int(isinstance(o, (float, np.floating)) and not np.isfinite(o))


def sanitise(o):
    """NaN / inf → None, numpy → python (what a strict JSON writer needs)."""
    if isinstance(o, dict):
        return {str(k): sanitise(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [sanitise(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def adapt(raw: dict, footedness: str) -> tuple[dict, list[str]]:
    """The part-1 dict made loadable. Returns (measure, additions); every addition is a gap of the part-1 output."""
    m = sanitise(raw)
    added = []
    if "footedness" not in m:
        m["footedness"] = footedness  # an input of ``measure_foot``, not echoed in its output
        added.append("footedness")
    for k, v in (("units", "mm"), ("frame", "world")):  # required fields of the contract (rules P4: a missing one blocks), written explicitly
        if k not in m:
            m[k] = v
            added.append(f"{k} (default accepted)")
    return m, added


def handwritten_uncertainty(sigma: dict | None = None, rho: float = ASSUMED_RHO, sigma_ground: float = SIGMA_GROUND, names=QUANTITIES) -> dict:
    """``foot_uncertainty.json`` written from the contract text alone (not through ``UncertaintyModel.to_dict``): assumed σ, constant
    correlation, zero bias, and the common ground-height term as a separate field."""
    sig = {**ASSUMED_SIGMA, **(sigma or {})}
    k = len(names)
    corr = np.full((k, k), rho)
    np.fill_diagonal(corr, 1.0)
    return {
        "version": "uncertainty-v1",
        "source": "assumed-rehearsal",
        "quantities": list(names),
        "bias": {n: 0.0 for n in names},
        "std": {n: float(sig[n]) for n in names},
        "corr": corr.tolist(),
        "samples": None,
        "sigma_ground": {"value": sigma_ground, "coefficients": GROUND_COEFF, "source": "placeholder: sigma_plane (paper-surface height), pending the per-group part-1 Monte Carlo"},
        "notes": "contract rehearsal: assumed values only",
    }


# the girth estimates of the file contract v1.1, hand-written from the part-1 report 围度估计_契约字段_girth_estimates.md: the std of the regression centre
# (UQ leave-one-person-out with B4 inputs, hold-out term in σ) without the ground and the intrinsics terms, and the correlations of the errors
GIRTH_STD = {"BG": 6.170, "IG_GB": 7.931}
GIRTH_CORR = {"BG,IG_GB": 0.46, "BG,FL": -0.13, "BG,FW": 0.45, "IG_GB,FL": -0.01, "IG_GB,FW": 0.32}


def handwritten_girth_estimates(measure: dict, offsets: dict | None = None) -> dict:
    """The ``girth_estimates`` block written from the contract text: Ĝ = the mesh value + ``offsets[q]`` (default 0: the file plumbing is exercised, the numbers are
    not an estimate), the part-1 std, bias 0, includes_intrinsics false, the correlations; no planes (B4's planes are not available here)."""
    b = {"model": "rehearsal", "includes_intrinsics": False}
    for q, sd in GIRTH_STD.items():
        if measure.get(q) is not None:
            b[q] = {"value": float(measure[q]) + float((offsets or {}).get(q, 0.0)), "std": sd, "bias": 0.0, "source": "b4_regression"}
    b["corr"] = dict(GIRTH_CORR)
    return b


def handwritten_uncertainty_v11(block: dict, names=QUANTITIES) -> dict:
    """``handwritten_uncertainty`` for file contract v1.1: version ``uncertainty-v1.1``, the rows and correlations of the block, ``std_source_kind`` (BG / IG_GB
    ``regression``, the assumed rest ``assumed``). The matrix is made positive semi-definite as the part-1 exporter does (``measurement.girth_estimate.apply_corr``)."""
    part1()
    from measurement import girth_estimate as ge  # noqa: PLC0415

    d = handwritten_uncertainty(names=names)
    d["version"] = "uncertainty-v1.1"
    for q in GIRTH_STD:
        if q in block and q in names:
            d["std"][q] = block[q]["std"]
    corr, _ = ge.apply_corr(np.array(d["corr"]), list(names), block)
    d["corr"] = corr.tolist()
    d["std_source_kind"] = {n: ("regression" if n in block and n in GIRTH_STD else "assumed") for n in names}
    d["std_source"] = {n: ("regression: rehearsal" if d["std_source_kind"][n] == "regression" else "assumed development sigma of the contract") for n in names}
    return d


def probe_girth_estimates(V_mm: np.ndarray, F: np.ndarray, m: dict, work: Path) -> dict:
    """File contract v1.1 on one case: a block whose Ĝ differs from the mesh numbers (BG −5, IG_GB +8 mm) is loaded (development and print path), a first-contract file
    (no block) for contrast, and the comparison route ``girth_source="mesh"``. Records what the loader did, not whether the numbers are right."""
    from shoe_cavity.contract import ContractBlocked  # noqa: PLC0415

    block = handwritten_girth_estimates(m, {"BG": -5.0, "IG_GB": 8.0})
    mv = {**m, "contract_version": "foot-input-v1.1", "girth_estimates": block}
    root = work / "probe_girth_estimates"
    write_foot_input(root, V_mm, F, mv, handwritten_uncertainty_v11(block))
    fi = load_foot_input(root, on_block="return")
    out = {
        "used": fi.girth["used"],
        "mesh_minus_estimate_mm": {q: v["mesh_minus_estimate"] for q, v in fi.girth["quantities"].items()},
        "measure_is_estimate": {q: bool(abs(fi.measure[q] - block[q]["value"]) < 1e-9) for q in fi.girth["used"]},
        "std_after_load_mm": {q: float(np.sqrt(fi.uncertainty.cov[fi.uncertainty.index(q), fi.uncertainty.index(q)])) for q in fi.girth["used"]},
        "warnings": list(fi.warnings),
        "quality_blocked": bool(fi.blocked),
    }
    try:
        load_foot_input(root, mode="print")
        out["print_path"] = "loads"
    except ContractBlocked as e:
        out["print_path"] = "blocked: " + "; ".join(r.item for r in e.reasons)
    old = work / "probe_first_contract"
    write_foot_input(old, V_mm, F, m, handwritten_uncertainty())
    fo = load_foot_input(old, on_block="return")
    out["first_contract"] = {"warn_items": fo.disposition.summary()["warn_items"], "measure_is_mesh": all(abs(fo.measure[q] - m[q]) < 1e-9 for q in GIRTH_STD if m.get(q) is not None)}
    try:
        load_foot_input(old, mode="print")
        out["first_contract"]["print_path"] = "loads"
    except ContractBlocked as e:
        out["first_contract"]["print_path"] = "blocked: " + "; ".join(r.item for r in e.reasons)
    fm = load_foot_input(root, girth_source="mesh", on_block="return")
    out["mesh_route"] = {"measure_is_mesh": all(abs(fm.measure[q] - m[q]) < 1e-9 for q in GIRTH_STD if m.get(q) is not None), "used": fm.girth["used"]}
    return out


def empirical_uncertainty(files: list[dict], case: str, conv: str = "scene", rho: float = ASSUMED_RHO) -> dict:
    """What a calibrated part-1 uncertainty file would look like for this reconstruction chain: bias and standard deviation of
    (fit − scan) per quantity over the *other* cases (leave one out), constant correlation, no extra ground term (the errors contain it)."""
    others = [r for r in files if r["case"] != case]
    bias, std = {}, {}
    for q in QUANTITIES:
        e = [r[conv]["fit"][q] - r[conv]["gt"][q] for r in others if r[conv]["fit"][q] is not None and r[conv]["gt"][q] is not None]
        bias[q], std[q] = float(np.mean(e)), float(np.std(e, ddof=1))
    d = handwritten_uncertainty(std, rho, 0.0)
    d["bias"] = bias
    d["source"] = f"empirical-leave-one-out ({len(others)} cases), rho constant"
    d["notes"] = "contract rehearsal: bias and sd of the 3-view fits against the scans (other cases only)"
    return d


def write_foot_input(root: Path, V_mm: np.ndarray, F: np.ndarray, measure: dict, unc: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_obj(root / "foot_mm.obj", V_mm, F)
    (root / "foot_measure.json").write_text(json.dumps(measure, indent=1, allow_nan=False), encoding="utf-8")
    (root / "foot_uncertainty.json").write_text(json.dumps(unc, indent=1, allow_nan=False), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------------------------------------


def plane_frame_error(fi) -> dict:
    """Planes as the loader hands them on (canonical) and as the file wrote them (``planes_input``, the input frame) against the
    planes part 2 measures on the canonical mesh (same definitions, given axis): maximal origin distance (mm), normal angle (deg)."""
    ref = fi.features.planes

    def cmp(planes):
        d, a = 0.0, 0.0
        for k, pl in planes.items():
            if k not in ref:
                continue
            o0, o1 = np.asarray(ref[k]["origin"], float), np.asarray(pl["origin"], float)
            n0, n1 = np.asarray(ref[k]["normal"], float), np.asarray(pl["normal"], float)
            n0, n1 = n0 / np.linalg.norm(n0), n1 / np.linalg.norm(n1)
            # a plane's position is its offset along the normal plus the in-plane location of the origin the part uses:
            # compare the origins projected on the reference normal (plane offset) and the normal direction
            d = max(d, abs(float((o1 - o0) @ n0)))
            a = max(a, float(np.degrees(np.arccos(np.clip(abs(n0 @ n1), -1.0, 1.0)))))
        return d, a

    d_c, a_c = cmp(fi.measure["planes"])
    d_w, a_w = cmp(fi.measure.get("planes_input", {}))
    return {"canonical_offset_mm": d_c, "canonical_angle_deg": a_c, "as_written_offset_mm": d_w, "as_written_angle_deg": a_w}


def station_plane_gap(m: dict, fi) -> dict:
    """The station planes the loader substitutes (nominal: x = 0.725 / 0.635 FL) against the stations part 1 reports as landmarks (mm)."""
    lm = m.get("landmarks") or {}
    out = {}
    for key, u in (("M1_station", DEFAULT_PARAMS.u_m1), ("M5_station", DEFAULT_PARAMS.u_m5)):
        if key in lm:
            x = float(fi.frame.apply(np.asarray(lm[key], float)[None, :])[0, 0])
            out[key] = abs(x - u * float(fi.measure["FL"]))
    return out


def probe_right_foot(V_mm: np.ndarray, F: np.ndarray, fi_left, work: Path) -> dict:
    """The mirrored mesh as a right foot through part 1 and the loader must end in the same canonical foot (mesh, values, planes)."""
    Vm, Fm = V_mm * np.array([1.0, -1.0, 1.0]), F[:, ::-1].copy()
    m, _ = adapt(measure_part1(Vm, Fm, "right"), "right")
    root = work / "probe_right_foot"
    write_foot_input(root, Vm, Fm, m, handwritten_uncertainty())
    fi = load_foot_input(root, on_block="return")  # (a geometric probe: the quality rules are not what is checked here)
    dv = max(abs(fi.measure[k] - fi_left.measure[k]) for k in QUANTITIES if fi.measure.get(k) is not None and fi_left.measure.get(k) is not None)
    dp = max(abs(float((np.asarray(fi.measure["planes"][k]["origin"]) - np.asarray(fi_left.measure["planes"][k]["origin"])) @ np.asarray(fi_left.measure["planes"][k]["normal"])))
             for k in fi_left.measure["planes"] if k in fi.measure["planes"])
    return {"mirrored": bool(fi.frame.mirrored), "footedness": fi.footedness, "max_vertex_diff_mm": float(np.abs(fi.V - fi_left.V).max()), "max_value_diff_mm": float(dv),
            "max_plane_offset_diff_mm": dp}


def probe_files(case: str, V_mm: np.ndarray, F: np.ndarray, work: Path) -> dict:
    """One case through the gaps in order: units, as-is part-1 output, adapted output."""
    out = {}
    raw = measure_part1(V_mm, F, "left")
    out["n_nonfinite_values_in_part1_dict"] = count_nonfinite(raw)
    out["part1_version"] = raw["version"]
    out["part1_keys_missing_for_contract"] = [k for k in ("footedness", "units", "frame") if k not in raw]
    out["planes_provided"] = sorted(k for k in raw["planes"] if not k.isdigit())
    out["required_planes_missing"] = [k for k in REQUIRED_PLANES if k not in raw["planes"]]
    out["axis_keys"] = sorted(raw["axis"])
    out["girth_estimates"] = probe_girth_estimates(V_mm, F, adapt(raw, "left")[0], work)
    # 1. metres written to foot_mm.obj
    d = work / "probe_metres"
    write_foot_input(d, V_mm / 1000.0, F, sanitise({**raw, "footedness": "left"}), handwritten_uncertainty())
    try:
        load_foot_input(d)
        out["metres_error"] = None
    except ContractError as e:
        out["metres_error"] = str(e)
    # 2. the dict as returned (numpy → list only)
    d = work / "probe_as_is"
    d.mkdir(parents=True, exist_ok=True)
    write_obj(d / "foot_mm.obj", V_mm, F)
    (d / "foot_measure.json").write_text(json.dumps(raw, default=json_default), encoding="utf-8")
    try:
        load_foot_input(d)
        out["as_is_error"] = None
    except ContractError as e:
        out["as_is_error"] = str(e)
    return out


# ---------------------------------------------------------------------------------------------------------
# one case: files + loader
# ---------------------------------------------------------------------------------------------------------


def values(raw: dict) -> dict:
    return {k: (float(raw[k]) if raw.get(k) is not None and np.isfinite(raw[k]) else None) for k in QUANTITIES}


def stage_files(case: str, fits: Path, gt: Path, out: Path) -> dict:
    t0 = time.time()
    Vf, Ff = read_obj(fits / case / "mesh.obj")
    Vg, Fg = read_obj(gt / case / "mesh.obj")
    Vf, Vg = Vf * 1000.0, Vg * 1000.0  # metres → mm
    rec: dict = {"case": case, "mesh": {"n_vertices": int(len(Vf)), "extent_mm": np.ptp(Vf, axis=0).tolist(), "z_min_mm": float(Vf[:, 2].min())}}
    work = out / "work" / case
    rec["probes"] = probe_files(case, Vf, Ff, work)
    for conv in ("scene", "contact"):
        Vc, zc = (Vf, 0.0) if conv == "scene" else lowered_to_contact(Vf, Ff)
        Gc, zg = (Vg, 0.0) if conv == "scene" else lowered_to_contact(Vg, Fg)
        raw, raw_gt = measure_part1(Vc, Ff), measure_part1(Gc, Fg)
        m, added = adapt(raw, "left")
        root = work / f"foot_input_{conv}"
        write_foot_input(root, Vc, Ff, m, handwritten_uncertainty())
        fi = load_foot_input(root, on_block="return")  # (the rehearsal tabulates a blocked case instead of stopping at it)
        r = {
            "quality": fi.disposition.summary(),
            "shift_mm": -zc,
            "fit": values(raw),
            "gt": values(raw_gt),
            "additions": added,
            "flags": list(raw["qc"]["flags"]),
            "floor_offset": float(raw["qc"]["floor_offset"]),
            "gt_floor_offset": float(raw_gt["qc"]["floor_offset"]),
            "gt_flags": list(raw_gt["qc"]["flags"]),
            "max_penetration": float(raw["qc"]["max_penetration"]),
            "warnings": list(fi.warnings),
            "consistency_max_abs_mm": max(abs(v) for v in fi.consistency.values()),
            "watertight": bool(fi.watertight),
            "planes": plane_frame_error(fi),
            "station_plane_gap_mm": station_plane_gap(m, fi),
            "planes_source": FootTargets.from_measure(fi.measure).foot_planes().source,
        }
        rec[conv] = r
        if conv == "scene":
            rec["probes"]["right_foot"] = probe_right_foot(Vf, Ff, fi, work)
    rec["runtime_s"] = time.time() - t0
    return rec


def realised_errors(recs: list[dict], conv: str = "contact") -> dict:
    """Fit − scan per quantity over the cases (both measured by the same part-1 code, both in the same ground convention)."""
    out = {}
    for q in QUANTITIES:
        e = np.array([r[conv]["fit"][q] - r[conv]["gt"][q] for r in recs if r[conv]["fit"][q] is not None and r[conv]["gt"][q] is not None])
        if len(e) == 0:
            continue
        out[q] = {
            "n": int(len(e)),
            "bias": float(e.mean()),
            "sd": float(e.std(ddof=1)) if len(e) > 1 else None,
            "rms": float(np.sqrt(np.mean(e**2))),
            "median_abs": float(np.median(np.abs(e))),
            "max_abs": float(np.abs(e).max()),
            "assumed_sigma": float(ASSUMED_SIGMA[q]),
        }
    return out


# ---------------------------------------------------------------------------------------------------------
# part-2 side: cavity optimisation and printable body
# ---------------------------------------------------------------------------------------------------------


def truth_allowances(res, gt_values: dict, fit_FL: float, cfg) -> dict:
    """The designed last against the scan's own values (what a wearer with that foot would get): last − scan value per banded row,
    with the band limits. Uses the last quantities of the design (measured in the planes of the reconstructed foot); the toe allowance
    moves one to one with the length error."""
    from shoe_cavity.linearize import QuantityTable

    gt = FootTargets(**{k: gt_values.get(k) for k in ("FL", "FW", "BG", "IG", "HW", "IH", "TH", "BH", "HPH", "BW", "IG_GB")})
    tab = QuantityTable.build(gt, cfg)
    g = res.design.g
    out = {}
    toe = cfg.bands.band("toe")
    a_toe = float(res.size.allowance + fit_FL - gt.FL)
    out["toe_allowance"] = {"allowance": a_toe, "lo": float(toe.lo), "hi": float(toe.hi), "inside": bool(toe.lo <= a_toe <= toe.hi)}
    for k, n in enumerate(tab.names):
        if n not in g or n == "toe_allowance":
            continue
        a = float(g[n] - tab.foot[k])
        out[n] = {"allowance": a, "lo": float(tab.lo[k]), "hi": None if not np.isfinite(tab.hi[k]) else float(tab.hi[k]),
                  "inside": bool(a >= tab.lo[k] and a <= tab.hi[k])}
    return out


def inside_rows(res, cfg) -> dict:
    """Which banded rows of the design lie inside their allowance band against the reconstructed foot (what the optimiser aimed at)."""
    tab, g = res.prepared.table, res.design.g
    out = {"toe_allowance": bool(cfg.bands.toe.lo <= res.size.allowance <= cfg.bands.toe.hi)}
    for k, n in enumerate(tab.names):
        if n in g and n != "toe_allowance":
            a = float(g[n] - tab.foot[k])
            out[n] = bool(tab.lo[k] - 1e-6 <= a <= tab.hi[k] + 1e-6)
    return out


def build_printable(lat, out: Path, h: float) -> dict:
    """Printable shoe body of an optimised last: build, mesh checks, print plan, STL / 3MF / plan.json (as demo_milestone7)."""
    from shoe_cavity.printable import JointSpec, PrinterSpec, ShoeStyle, SlicerProfile, checks
    from shoe_cavity.printable.build import build_shoe
    from shoe_cavity.printable.export import plan_to_json, write_3mf, write_json, write_stl
    from shoe_cavity.printable.plan import make_print_plan, placed_vertices

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    style, printer = ShoeStyle(), PrinterSpec()
    model = build_shoe(lat, style, h=h)
    plan = make_print_plan(model, printer, JointSpec(), SlicerProfile())
    for i, items in enumerate(plan.plates):
        objs = []
        for k, x, y in items:
            p = plan.pieces[k]
            objs.append((p.name, placed_vertices(p, printer, (x, y)), p.F))
            write_stl(out / f"{p.name}_print_pose.stl", placed_vertices(p, printer), p.F, p.name)
        write_3mf(out / f"plate_{i + 1}.3mf", objs, f"shoe plate {i + 1}")
    rep = {}
    samples = lat.surface_grid(900, 1100).reshape(-1, 3)
    for b in ("upper", "sole"):
        V, F = model.mesh(b)
        write_stl(out / f"{b}_assembled.stl", V, F, b)
        m = checks.mesh_report(V, F)
        rep[b] = {k: m[k] for k in ("closed", "manifold", "oriented", "shells", "volume")}
        if b == "upper":
            w = checks.wall_thickness(V, F, model.fields["upper"], model.grid, 1.2)
            rep[b]["wall_median_mm"], rep[b]["wall_n_below_1.2"] = float(w["median"]), int(w["n_below"])
            rep[b]["cavity_deviation_p99_mm"] = float(checks.cavity_deviation(V, model.sd_last, model.grid, samples)["p99"])
    summary = plan_to_json(plan, {"style": style.to_dict(), "shoe": model.info, "warnings": model.warnings})
    write_json(out / "plan.json", summary)
    return {
        "runtime_s": time.time() - t0, "warnings": list(model.warnings), "checks": rep, "n_plates": len(plan.plates), "n_pieces": len(plan.pieces),
        "cuts_mm": summary["cuts_mm"], "length_last": model.info["length_last"], "grid_shape": model.info["grid_shape"], "h": h,
    }


def stage_chain(case: str, conv: str, out: Path, truth: dict, print_h: float | None, variant: str = "assumed") -> dict:
    """foot_input directory → ``load_foot_input`` → Gaussian-tier cavity design → (optionally) printable body.
    ``variant``: ``assumed`` (the assumed σ) or ``empirical`` (bias / σ from the other cases, directory ``foot_input_<conv>_emp``)."""
    from shoe_cavity.base_last import load_base_last
    from shoe_cavity.cavity import CavityCase
    from shoe_cavity.chance import ChanceConfig, Posterior
    from shoe_cavity.config import ShoeConfig

    t0 = time.time()
    sfx = "_emp" if variant == "empirical" else ""
    root = out / "work" / case / f"foot_input_{conv}{sfx}"
    fi = load_foot_input(root, on_block="return")  # the chain runs on a blocked input too (rehearsal); ``quality`` in the record says so
    cfg = ShoeConfig()
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    post = Posterior.from_uncertainty(fi.uncertainty, fi.measured())
    cc = CavityCase(fi.targets(), post, load_base_last("gb"), cfg, ch)
    try:
        res = cc.run("gauss")  # design + Monte-Carlo evaluation under the uncertainty of the file
    except Exception as e:  # an interface finding: what the chain does when the posterior is too wide
        return {"case": case, "convention": conv, "variant": variant, "failed": f"{type(e).__name__}: {e}", "runtime_s": time.time() - t0}
    d, sz = res.design, res.size
    rec = {
        "case": case, "convention": conv, "variant": variant, "loader_warnings": list(fi.warnings), "quality": fi.disposition.summary(), "quantities": list(fi.uncertainty.names),
        "size": {"n_size": float(sz.n_size), "L_last": float(sz.L_last), "toe_allowance": float(sz.allowance), "status": sz.status},
        "allowance_vs_reconstruction": {k: float(v) for k, v in res.allowances().items()},
        "inside_vs_reconstruction": inside_rows(res, cfg),
        "allowance_vs_scan": truth_allowances(res, truth, float(fi.measure["FL"]), cfg),
        "mc_gauss": {k: res.mc["gauss"][k] for k in ("any_tight_with_toe", "any_loose_with_toe")},
        "deformation": {k: float(d.deformation[k]) for k in ("surface_rms_mm", "surface_max_mm")} | {"n_at_bound": int(d.deformation["n_at_bound"])},
        "converged": bool(d.converged), "solver_status": d.solver_status, "diagnostics": {k: float(v) for k, v in res.diagnostics.items() if k.endswith("_allowance")},
        "design_s": time.time() - t0,
    }
    lat = res.prepared.ffd.apply(d.d)
    odir = out / f"{case}_{conv}{sfx}"
    odir.mkdir(parents=True, exist_ok=True)
    lat.save(odir / "last_lattice.npz")
    if print_h:
        rec["printable"] = build_printable(lat, odir / "printable", print_h)
    rec["runtime_s"] = time.time() - t0
    return rec


# ---------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------


def _rng(x) -> list:
    x = [v for v in x if v is not None]
    return [float(np.min(x)), float(np.median(x)), float(np.max(x))] if x else []


def quality_counts(qs: list[dict]) -> dict:
    """What the P4 rules made of a set of cases (development path): blocked cases, and how often each reason, warning, σ term and
    nulled quantity occurred. Reasons are counted by item (the flag or rule name)."""
    from collections import Counter

    return {
        "n": len(qs),
        "blocked": int(sum(q["blocked"] for q in qs)),
        "block_items": dict(Counter(t for q in qs for t in q["block_items"])),
        "warn_items": dict(Counter(t for q in qs for t in q["warn_items"])),
        "ignored_items": dict(Counter(f for q in qs for f in q["ignore"])),
        "sigma_terms": dict(Counter(t for q in qs for t in q["sigma_terms"])),
        "nulled": dict(Counter(t for q in qs for t in q["nulled"])),
        "ground_sigma_min_mm": _rng([q["ground_sigma_min"] for q in qs]),
        "floor_offset_mm": _rng([q["floor_offset"] for q in qs if q["floor_offset"] is not None]),
    }


def summarise(files: list[dict], chain: list[dict]) -> dict:
    """Aggregates over the cases (no per-case numbers): what the contract check and the chain showed."""
    from collections import Counter

    n = len(files)
    pr = [r["probes"] for r in files]
    out: dict = {"n_cases": n, "part1_version": sorted({q["part1_version"] for q in pr})}
    out["contract"] = {
        "keys_missing_in_part1_output": sorted({k for q in pr for k in q["part1_keys_missing_for_contract"]}),
        "required_planes_missing": sorted({k for q in pr for k in q["required_planes_missing"]}),
        "planes_provided": sorted({k for q in pr for k in q["planes_provided"]}),
        "axis_keys": sorted({k for q in pr for k in q["axis_keys"]}),
        "cases_with_nonfinite_json_values": int(sum(q["n_nonfinite_values_in_part1_dict"] > 0 for q in pr)),
        "nonfinite_values_per_case_max": int(max(q["n_nonfinite_values_in_part1_dict"] for q in pr)),
        "as_is_error": sorted({q["as_is_error"] for q in pr}),
        "metres_error": sorted({q["metres_error"] for q in pr}),
        "adapter_additions": sorted({a for r in files for a in r["scene"]["additions"]}),
        "undefined_optional_quantity_cases": {k: int(sum(r["scene"]["fit"][k] is None for r in files)) for k in UNCERTAIN_OPTIONAL if any(r["scene"]["fit"][k] is None for r in files)},
        "planes_source": dict(Counter(r["scene"]["planes_source"] for r in files)),
        "planes_as_written_offset_mm": _rng([r["scene"]["planes"]["as_written_offset_mm"] for r in files]),
        "planes_as_written_angle_deg": _rng([r["scene"]["planes"]["as_written_angle_deg"] for r in files]),
        "station_plane_gap_mm_max": float(max([v for r in files for c in ("scene", "contact") for v in r[c]["station_plane_gap_mm"].values()] or [0.0])),
        "planes_canonical_offset_mm_max": float(max(r[c]["planes"]["canonical_offset_mm"] for r in files for c in ("scene", "contact"))),
        "planes_canonical_angle_deg_max": float(max(r[c]["planes"]["canonical_angle_deg"] for r in files for c in ("scene", "contact"))),
        "consistency_max_abs_mm": float(max(r[c]["consistency_max_abs_mm"] for r in files for c in ("scene", "contact"))),
        "watertight_cases": int(sum(r["scene"]["watertight"] for r in files)),
        "right_foot_probe": {
            "all_mirrored_and_right": bool(all(q["right_foot"]["mirrored"] and q["right_foot"]["footedness"] == "right" for q in pr)),
            "max_vertex_diff_mm": float(max(q["right_foot"]["max_vertex_diff_mm"] for q in pr)),
            "max_value_diff_mm": float(max(q["right_foot"]["max_value_diff_mm"] for q in pr)),
            "max_plane_offset_diff_mm": float(max(q["right_foot"]["max_plane_offset_diff_mm"] for q in pr)),
        },
        "qc_flags_fit_scene": dict(Counter(f for r in files for f in r["scene"]["flags"])),
        "qc_flags_fit_contact": dict(Counter(f for r in files for f in r["contact"]["flags"])),
        "qc_flags_scan_scene": dict(Counter(f for r in files for f in r["scene"]["gt_flags"])),
        "loader_warning_cases_scene": int(sum(any(w.startswith("floor offset") for w in r["scene"]["warnings"]) for r in files)),
    }
    out["quality"] = {c: quality_counts([r[c]["quality"] for r in files]) for c in ("scene", "contact")}
    out["ground"] = {
        "fit_sole_below_floor_mm_min_median_max": _rng([-r["scene"]["floor_offset"] for r in files]),
        "scan_sole_above_floor_mm_min_median_max": _rng([r["scene"]["gt_floor_offset"] for r in files]),
        "assumed_sigma_ground_mm": SIGMA_GROUND,
    }
    out["realised_error_of_the_fits"] = {c: realised_errors(files, c) for c in ("scene", "contact")}
    if chain:
        from shoe_cavity.config import ShoeConfig

        report_only = set(ShoeConfig().bands.report_only)  # rows that are reported, not constrained (heel protrusion, …)
        ch = {}
        for conv, variant in (("scene", "assumed"), ("contact", "assumed"), ("scene", "empirical")):
            allr = [r for r in chain if r["convention"] == conv and r.get("variant", "assumed") == variant]
            if not allr:
                continue
            rs = [r for r in allr if "failed" not in r]
            rows = sorted({k for r in rs for k in r["allowance_vs_scan"] if k not in report_only})
            tight, loose = Counter(), Counter()
            n_rows = Counter()
            for r in rs:
                for k, v in r["allowance_vs_scan"].items():
                    if k in report_only:
                        continue
                    n_rows[k] += 1
                    tight[k] += int(v["allowance"] >= v["lo"] - 1e-6)
                    loose[k] += int(v["hi"] is None or v["allowance"] <= v["hi"] + 1e-6)
            ch[f"{conv}/{variant}"] = {
                "n": len(allr),
                "failed": [r["failed"] for r in allr if "failed" in r],
                "converged": int(sum(r["converged"] for r in rs)),
                "blocked_by_quality_rules": int(sum(r["quality"]["blocked"] for r in allr if "quality" in r)),  # (still run: the rehearsal tabulates them)
                "size_status": dict(Counter(r["size"]["status"] for r in rs)),
                "constrained_rows": rows,
                "tight_violation_predicted_under_file_uncertainty": _rng([r["mc_gauss"]["any_tight_with_toe"] for r in rs]),
                "loose_violation_predicted_under_file_uncertainty": _rng([r["mc_gauss"]["any_loose_with_toe"] for r in rs]),
                "designs_with_every_tight_side_met_vs_scan": int(sum(all(v["allowance"] >= v["lo"] - 1e-6 for k, v in r["allowance_vs_scan"].items() if k not in report_only) for r in rs)),
                "designs_with_every_row_inside_band_vs_scan": int(sum(all(v["inside"] for k, v in r["allowance_vs_scan"].items() if k not in report_only) for r in rs)),
                "tight_side_met_vs_scan": {k: [int(tight[k]), int(n_rows[k])] for k in rows},
                "loose_side_met_vs_scan": {k: [int(loose[k]), int(n_rows[k])] for k in rows},
                "last_modification_rms_mm": _rng([r["deformation"]["surface_rms_mm"] for r in rs]),
                "variables_at_bound": _rng([r["deformation"]["n_at_bound"] for r in rs]),
                "design_s": _rng([r["design_s"] for r in rs]),
            }
        out["chain"] = ch
        pb = [r["printable"] for r in chain if r.get("printable")]
        if pb:
            out["printable"] = {
                "n_built": len(pb),
                "bodies_closed_manifold_oriented": bool(all(b["checks"][k][f] for b in pb for k in ("upper", "sole") for f in ("closed", "manifold", "oriented"))),
                "single_shell": bool(all(b["checks"][k]["shells"] == 1 for b in pb for k in ("upper", "sole"))),
                "upper_wall_median_mm": _rng([b["checks"]["upper"]["wall_median_mm"] for b in pb]),
                "upper_wall_cells_below_1.2": [b["checks"]["upper"]["wall_n_below_1.2"] for b in pb],
                "cavity_deviation_p99_mm": _rng([b["checks"]["upper"]["cavity_deviation_p99_mm"] for b in pb]),
                "plates": [b["n_plates"] for b in pb], "pieces": [b["n_pieces"] for b in pb], "cuts": [b["cuts_mm"] for b in pb],
                "warnings": [b["warnings"] for b in pb], "runtime_s": _rng([b["runtime_s"] for b in pb]),
            }
    return out


def write_tables(files: list[dict], chain: list[dict], out: Path) -> None:
    """Per-case JSON and CSV (Foot3D-derived numbers: they stay in the shared folder, not in the repository)."""
    by = {(r["case"], r["convention"]): r for r in chain if r.get("variant", "assumed") == "assumed" and "failed" not in r}
    rows = []
    for r in files:
        for conv in ("scene", "contact"):
            f, c = r[conv], by.get((r["case"], conv))
            row = {
                "case": r["case"], "convention": conv, "FL_fit": f["fit"]["FL"], "FL_scan": f["gt"]["FL"], "FW_fit": f["fit"]["FW"], "FW_scan": f["gt"]["FW"],
                "fit_sole_below_floor_mm": -f["floor_offset"], "scan_sole_above_floor_mm": f["gt_floor_offset"], "fit_flags": " ".join(f["flags"]),
                "HPH_defined": f["fit"]["HPH"] is not None, "planes_as_written_offset_mm": f["planes"]["as_written_offset_mm"],
            }
            if c:
                row |= {
                    "n_size": c["size"]["n_size"], "L_last": c["size"]["L_last"], "toe_allowance_vs_fit": c["size"]["toe_allowance"], "converged": c["converged"],
                    "tight_violation_assumed": c["mc_gauss"]["any_tight_with_toe"], "last_rms_mm": c["deformation"]["surface_rms_mm"],
                    "rows_outside_vs_fit": " ".join(k for k, v in c["inside_vs_reconstruction"].items() if not v),
                    "rows_outside_vs_scan": " ".join(k for k, v in c["allowance_vs_scan"].items() if not v["inside"]),
                }
            rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "per_case.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    (out / "per_case.json").write_text(json.dumps(with_environment({"files": files, "chain": chain}), indent=1, default=json_default))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True, help="directory <case>/mesh.obj of the reconstructed meshes (metres, dataset world frame)")
    ap.add_argument("--gt", required=True, help="Foot3D Multiview directory <case>/mesh.obj (metres)")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chain", default="", help="cases that go on through the cavity optimisation (both ground conventions)")
    ap.add_argument("--print", dest="print_cases", default="", help="chain cases whose printable body is built (convention --print-conv)")
    ap.add_argument("--print-conv", default="scene")
    ap.add_argument("--print-h", type=float, default=0.5, help="node spacing of the shoe grid (mm)")
    ap.add_argument("--skip-files", action="store_true", help="reuse per_case_files.json and the written foot_input directories")
    ap.add_argument("--empirical", action="store_true", help="also run the chain on the scene convention with leave-one-out bias / σ of the other cases")
    ap.add_argument("--only-empirical", action="store_true", help="run only that variant (merged into the existing per_case_chain.json)")
    ap.add_argument("--summarise-only", action="store_true", help="only (re)write summary.json and the tables from per_case_files.json / per_case_chain.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = args.cases.split(",")
    t0 = time.time()
    if args.summarise_only:
        args.skip_files = True
        args.chain = ""
    if args.skip_files:
        recs = json.loads((out / "per_case_files.json").read_text())
    else:
        with ProcessPoolExecutor(args.workers) as ex:
            recs = list(ex.map(stage_files, cases, [Path(args.fits)] * len(cases), [Path(args.gt)] * len(cases), [out] * len(cases)))
        print(f"files + loader done ({time.time() - t0:.0f} s)")
        (out / "per_case_files.json").write_text(json.dumps(recs, indent=1, default=json_default))
    chain = [c for c in args.chain.split(",") if c]
    if chain:
        by_case = {r["case"]: r for r in recs}
        jobs = [] if args.only_empirical else [(c, conv, "assumed") for c in chain for conv in ("scene", "contact")]
        if args.empirical or args.only_empirical:
            for c in chain:
                root = out / "work" / c / "foot_input_scene_emp"
                src = out / "work" / c / "foot_input_scene"
                root.mkdir(parents=True, exist_ok=True)
                for f in ("foot_mm.obj", "foot_measure.json"):
                    (root / f).write_bytes((src / f).read_bytes())
                (root / "foot_uncertainty.json").write_text(json.dumps(empirical_uncertainty(recs, c), indent=1, allow_nan=False))
                jobs.append((c, "scene", "empirical"))
        prints = set(args.print_cases.split(","))
        with ProcessPoolExecutor(min(args.workers, len(jobs))) as ex:
            futs = [
                ex.submit(stage_chain, c, conv, out, by_case[c][conv]["gt"], args.print_h if (c in prints and conv == args.print_conv and v == "assumed") else None, v)
                for c, conv, v in jobs
            ]
            chain_recs = [f.result() for f in futs]
        cp = out / "per_case_chain.json"
        old_recs = json.loads(cp.read_text()) if cp.exists() else []
        new_keys = {(r["case"], r["convention"], r["variant"]) for r in chain_recs}
        chain_recs = [r for r in old_recs if (r["case"], r["convention"], r.get("variant", "assumed")) not in new_keys] + chain_recs
        cp.write_text(json.dumps(chain_recs, indent=1, default=json_default))
        print(f"chain done ({time.time() - t0:.0f} s)")
    cp = out / "per_case_chain.json"
    chain_all = json.loads(cp.read_text()) if cp.exists() else []
    OUT_DOCS.mkdir(parents=True, exist_ok=True)
    summary = summarise(recs, chain_all)
    (OUT_DOCS / "summary.json").write_text(json.dumps(with_environment(summary), indent=1, default=json_default))
    write_tables(recs, chain_all, out)
    print("summary.json and tables written")
    for conv in ("scene", "contact"):
        print(f"--- realised error of the 3-view fits (fit - scan), {conv} convention")
        for q, e in realised_errors(recs, conv).items():
            print(q, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items()})


if __name__ == "__main__":
    main()
