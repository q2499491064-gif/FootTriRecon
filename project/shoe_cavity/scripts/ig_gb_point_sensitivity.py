#!/usr/bin/env python3
"""Sensitivity of the GB instep girth (IG_GB) to its two defining stations (learning thread, 2026-10-16, request e).

IG_GB is the girth of the oblique plane through the waist line (floor line at u_waist·FL) and the highest point of the
vertical section at u_tarsal·FL. The base line is the GB/T 3294-2018 waist station (0.41 FL); the apex (0.553 FL, the
anterior tarsal station) comes from industry source S1, not from a standard. Here the apex u ∈ {0.50, 0.553, 0.60} and the
base line u ∈ {0.38, 0.41, 0.45} are varied (9 combinations). For every foot and combination the foot is re-measured with the
changed stations, the Open Run template is graded to it (``grading.grade``: size, ball width and ball girth), and the
foot's IG_GB, the graded last's IG_GB measured in the foot's own plane, and their difference (the instep-girth
allowance of the graded last) are recorded, with the foot's and the last's IG_GB − BG (the GB proportion, +3 men / +3.5
women).

Feet: the four synthetic development feet and, if the Foot3D root exists, the accepted Foot3D scans (scene floor as given and
against the foot's own sole, see ``demo_milestone3_foot3d.py``). Aggregates go to ``docs/M3_ig_gb_point_sensitivity.json``;
per-scan numbers go to the shared project folder.

``--base gb`` (default) grades the GB-aligned base last (docs/openrun42_gb_lattice_S21_M32.npz, which was pre-shaped for the
default stations u = 0.41 / 0.553, so this shows how far the pre-shape carries to other stations); ``--base openrun``
reproduces the unmodified template (PR A, ``docs/M3_ig_gb_point_sensitivity.json``; the GB variant has the suffix ``_gb``).

Usage: python scripts/ig_gb_point_sensitivity.py [--base gb|openrun] [--root <Foot3D/Multiview>] [--percase <dir>]       (CPU, a few minutes)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.config import ShoeConfig  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402
from shoe_cavity.foot_features import features_from_measurement  # noqa: E402
from shoe_cavity.foot_measure import DEFAULT_PARAMS, measure_foot  # noqa: E402
from shoe_cavity.grading import grade  # noqa: E402
from shoe_cavity.last_metrics import FootTargets  # noqa: E402
from shoe_cavity.base_last import BASE_LASTS, DEFAULT_BASE_LAST, load_base_last  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402

APEX = (0.50, 0.553, 0.60)
BASE = (0.38, 0.41, 0.45)


def one_foot(args):
    """``(name, ground, base_name)`` → the 3 × 3 table of one foot."""
    name, ground, base_name = args
    cfg = ShoeConfig()
    base = load_base_last(base_name)
    if name in D.FEET:
        from shoe_cavity.foot_dev import synthetic_foot

        V, F = synthetic_foot(D.FEET[name])
        axis = "given"
    else:
        V, F = read_obj(D.FOOT3D_ROOT / name[4:] / "mesh.obj")
        V, axis = V * 1000.0, "fit"
        if ground == "contact":
            z_c = float(measure_foot(V, F, "left").qc["floor_offset"])
            V = V - np.array([0.0, 0.0, z_c])
    out = {}
    for ua in APEX:
        for ub in BASE:
            ms = measure_foot(V, F, "left", params=replace(DEFAULT_PARAMS, u_tarsal=ua, u_waist=ub), axis=axis)
            foot = FootTargets.from_features(features_from_measurement(ms))
            g = grade(foot, base, cfg)
            ig_last = float(g.quantities["instep_girth"])
            out[f"{ua:.3f}_{ub:.2f}"] = {
                "apex_u": ua, "base_u": ub, "foot_IG_GB": float(foot.IG_GB), "foot_BG": float(foot.BG),
                "last_IG_GB": ig_last, "last_BG": float(g.quantities["ball_girth"]),
                "allowance": ig_last - float(foot.IG_GB),
                "foot_IG_GB_minus_BG": float(foot.IG_GB - foot.BG),
                "last_IG_GB_minus_BG": ig_last - float(g.quantities["ball_girth"]),
                "flags": [x for x in ms.flags if "ig_gb" in x or "section_empty" in x],
            }
    return (name, ground), out


def stat(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)), "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(D.FOOT3D_ROOT))
    ap.add_argument("--percase", default="/mnt/project-files/shoe_cavity")
    ap.add_argument("--base", default=DEFAULT_BASE_LAST, choices=sorted(BASE_LASTS), help="base last that is graded (gb: GB-aligned, openrun: the unmodified template)")
    a = ap.parse_args()
    D.FOOT3D_ROOT = Path(a.root)
    os.environ["FOOT3D_ROOT"] = a.root
    jobs = [(n, "scene", a.base) for n in D.FEET]
    cases = []
    if D.FOOT3D_ROOT.exists():
        import demo_milestone3_foot3d as F3

        cases, _ = F3.screen(D.FOOT3D_ROOT)
        jobs += [(f"f3d_{c}", g, a.base) for c in cases for g in ("scene", "contact")]
    res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for key, out in ex.map(one_foot, jobs):
            res[key] = out
    sfx = "" if a.base == "openrun" else f"_{a.base}"
    keys = [f"{ua:.3f}_{ub:.2f}" for ua in APEX for ub in BASE]
    summary = {
        "base_last": a.base, "apex_u": list(APEX), "base_u": list(BASE), "reference": f"{DEFAULT_PARAMS.u_tarsal:.3f}_{DEFAULT_PARAMS.u_waist:.2f}",
        "note": "allowance = IG_GB of the graded Open Run (in the foot's plane) − foot IG_GB; aggregates over feet, per-scan numbers in the shared folder",
        "synthetic": {n: {k: res[(n, "scene")][k] for k in keys} for n in D.FEET},
        "foot3d": {},
    }
    for ground in ("scene", "contact"):
        sel = [res[(f"f3d_{c}", ground)] for c in cases]
        if not sel:
            continue
        summary["foot3d"][ground] = {
            "n_scans": len(sel),
            **{k: {q: stat([r[k][q] for r in sel]) for q in ("foot_IG_GB_minus_BG", "last_IG_GB_minus_BG", "allowance")} for k in keys},
        }
    (ROOT / "docs" / f"M3_ig_gb_point_sensitivity{sfx}.json").write_text(json.dumps(with_environment(summary), indent=1, ensure_ascii=False), encoding="utf-8")
    pc = Path(a.percase)
    try:
        pc.mkdir(parents=True, exist_ok=True)
        (pc / f"M3_ig_gb_point_sensitivity{sfx}_percase.json").write_text(
            json.dumps(with_environment({f"{n}|{g}": v for (n, g), v in res.items()}), indent=1, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as e:  # pragma: no cover
        print("per-scan file not written:", e)
    print("done ->", ROOT / "docs" / f"M3_ig_gb_point_sensitivity{sfx}.json")


if __name__ == "__main__":
    main()
