#!/usr/bin/env python3
"""Virtual wear test of the designed lasts on the true foot, redone with mesh tools that share no code with the design.

``wrap_eval.py`` judges a design by the room ``c`` that ``wrap.Projector`` reads off a grid of the skin. This script rebuilds the same placement and judges it again with
other geometry code, and adds what a 3D modelling tool gives and the room does not: volumes.

* room: signed distance of the covered foot samples to the closed triangle mesh of the last (``trimesh.proximity.signed_distance``, positive inside), compared with
  the ``Projector`` room: area shares pressed (c < −2 mm) and loose (c > 8 mm), RMS penetration, and the largest difference of c;
* volumes (mesh booleans, ``manifold3d`` through ``trimesh``): in the covered region R of the foot (above the plantar 12 mm, below the shank cut, outside the opening
  above the topline and behind the throat, exactly the samples of ``wrap.sample_foot`` / ``covered_mask``) the interference volume  vol((foot ∩ R) − last)  and the
  void volume  vol((last ∩ R) − foot) , cm³. The open sole of the Foot3D scan is closed with a flat cap (it lies outside R).

Usage: python scripts/virtual_wear_3d.py RUN_DIR [--noise 1.5] [--seed 1] [--feet all] [--methods graded,scalar,wrap] [--out FILE.json] [--workers 4]
RUN_DIR is the ``--out/--tag`` folder of a ``wrap_eval.py`` run (``lattices_*.npz`` and ``result_*.json``). Per-foot numbers go to the shared folder, not the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot, wrap_metrics  # noqa: E402
from shoe_cavity.wrap_design import best_placement, covered_mask  # noqa: E402

ALL_FEET = ("0035", "0036", "0037", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045", "0046", "0048")
PLANTAR_Z, Z_MAX = 12.0, 110.0  # wrap.sample_foot defaults
MARGIN = 2.0  # wrap_design.covered_mask default


def closed_foot(V: np.ndarray, F: np.ndarray) -> trimesh.Trimesh:
    """The Foot3D scan with its open boundary (the sole) closed by flat caps that share the boundary vertices (one cap per boundary cycle; a pinched boundary gives two)."""
    import mapbox_earcut as earcut

    F = np.asarray(F)
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = {(int(a), int(b)) for a, b in he}
    bnd = [(int(a), int(b)) for a, b in he if (int(b), int(a)) not in key]
    if not bnd:
        return trimesh.Trimesh(V, F, process=False)
    out_of: dict = {}
    for a, b in bnd:
        out_of.setdefault(a, []).append(b)
    caps = []
    while any(out_of.values()):
        start = next(a for a, v in out_of.items() if v)
        loop, cur = [start], start
        while True:
            nxt = out_of[cur].pop()
            if nxt == start:
                break
            loop.append(nxt)
            cur = nxt
        if len(loop) < 3:
            continue
        ring = V[loop][:, :2].astype(np.float64)
        tri = earcut.triangulate_float64(ring, np.array([len(ring)], np.uint32)).reshape(-1, 3)
        cap = np.asarray(loop)[tri]
        nz = np.cross(V[cap[:, 1]] - V[cap[:, 0]], V[cap[:, 2]] - V[cap[:, 0]])[:, 2]
        caps.append(np.where((nz > 0)[:, None], cap[:, ::-1], cap))  # the sole cap faces down
    out = trimesh.Trimesh(V, np.vstack([F, *caps]), process=False)
    out.fix_normals()
    if out.volume < 0:
        out.invert()
    return out


def _prism_xz(poly_xz: list[tuple[float, float]], y0: float = -150.0, y1: float = 150.0) -> trimesh.Trimesh:
    """Extrude a polygon given in (x, z) along y from y0 to y1."""
    m = trimesh.creation.extrude_polygon(Polygon(poly_xz), y1 - y0)  # polygon in (x, z) read as (x, y'), extruded along z'
    V = m.vertices
    out = trimesh.Trimesh(np.c_[V[:, 0], y0 + V[:, 2], V[:, 1]], m.faces[:, ::-1], process=True)  # (x, y', z') -> (x, y, z) swaps two axes: reverse the winding
    out.fix_normals()
    return out


def _prism_xy(poly_xy: list[tuple[float, float]], z0: float, z1: float) -> trimesh.Trimesh:
    p = Polygon(poly_xy)
    m = trimesh.creation.extrude_polygon(p, z1 - z0)
    m.apply_translation([0, 0, z0])
    return m


def region(pl, FL: float, lat_cover_yc: float, up: UpperParams, L: float) -> trimesh.Trimesh:
    """The covered region R in the last frame (see module docstring)."""
    hc = pl.heel_clearance
    xa, xb = 2.0 - hc, FL - 1.0 - hc
    xs = np.linspace(xa, xb, 80)
    zb = np.interp(xs, pl.zb_x, pl.zb)
    lo = [(x, z + PLANTAR_Z) for x, z in zip(xs, zb)]
    hi = [(x, z + Z_MAX) for x, z in zip(xs[::-1], zb[::-1])]
    A = _prism_xz(lo + hi)
    # the opening: behind the throat curve and above the topline (heights in the foot frame, hence + zb)
    xg = np.linspace(xa - 20.0, xb + 20.0, 120)
    # covered_mask(Xr, S) reads the topline at the last-frame x' and compares it with the foot-frame height S.X[:, 2]; the last-frame height is that plus zb(x')
    zc = np.interp(xg, up.topline_x, up.topline_z) - MARGIN
    zbg = np.interp(xg, pl.zb_x, pl.zb)
    above = [(x, z + zb_) for x, z, zb_ in zip(xg, zc, zbg)] + [(xg[-1], 400.0), (xg[0], 400.0)]
    B = _prism_xz(above)
    xT = up.throat_x * L
    ys = np.linspace(-150.0, 150.0, 121)
    xf = xT - up.throat_curve * L * np.clip(np.abs(ys - lat_cover_yc) / 30.0, 0, 1.6) ** 2 + MARGIN
    plan = [(float(x), float(y)) for x, y in zip(xf, ys)] + [(-120.0, 150.0), (-120.0, -150.0)]
    C = _prism_xy(plan, -100.0, 400.0)
    opening = trimesh.boolean.intersection([B, C], engine="manifold")
    return trimesh.boolean.difference([A, opening], engine="manifold")


def cover_centre(base: LastLattice) -> float:
    """Median lateral centre of the base last's sections (``covered_mask`` measures the throat curve from it)."""
    from shoe_cavity.last_metrics import LatticeGeometry

    geom = LatticeGeometry(base)
    xg = np.linspace(0, base.length, 400)
    C = geom.curves(np.clip(xg, 0.5, base.length - 0.5))
    return float(np.median(0.5 * (C[:, :, 1].min(1) + C[:, :, 1].max(1))))


def wear_check(lat, V, F, FL, S, cover, base, up, dx_range, yc_med=None, foot=None, volumes=True):
    """Seat the foot (vertices ``V``, faces ``F``, samples ``S``) in the cavity ``lat`` at its best placement and read the fit with the independent tools: signed distance of the
    covered samples to the closed last mesh (``trimesh``), against the ``Projector`` room, and the interference / void volumes in the covered region R.
    Returns (record, placement, extras); ``extras`` holds the mesh objects and the two rooms for exports."""
    yc_med = cover_centre(base) if yc_med is None else yc_med
    foot = closed_foot(V, F) if foot is None else foot
    pr = Projector(lat)
    pl = best_placement(S, V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=tuple(dx_range))
    X = pl.apply(S.X)
    cov = cover(X, S)
    c_ref = pr.query(X)[0]
    last = trimesh.Trimesh(*lat.to_mesh(200, 300), process=False)
    last.fix_normals()
    c_ind = trimesh.proximity.signed_distance(last, X)
    ref = wrap_metrics(c_ref[cov], S.subset(cov))["all"]
    ind = wrap_metrics(c_ind[cov], S.subset(cov))["all"]
    rec = {"n_cov": int(cov.sum()), "ref": {k: ref[k] for k in ("pressed", "loose", "beyond", "pressure_mm")}, "indep": {k: ind[k] for k in ("pressed", "loose", "beyond", "pressure_mm")},
           "c_absdiff_med": float(np.median(np.abs(c_ref[cov] - c_ind[cov]))), "c_absdiff_p95": float(np.quantile(np.abs(c_ref[cov] - c_ind[cov]), 0.95)),
           "c_rank_corr": float(np.corrcoef(np.argsort(np.argsort(c_ref[cov])), np.argsort(np.argsort(c_ind[cov])))[0, 1])}
    extras = {"last": last, "c_ref": c_ref, "c_ind": c_ind, "cov": cov, "X": X}
    if volumes:
        try:
            Vp = pl.apply(V)
            fp = trimesh.Trimesh(Vp, foot.faces, process=False)
            fp.fix_normals()
            R = region(pl, FL, yc_med, up, base.length)
            f_in = trimesh.boolean.intersection([fp, R], engine="manifold")
            l_in = trimesh.boolean.intersection([last, R], engine="manifold")
            press = trimesh.boolean.difference([f_in, last], engine="manifold")
            void = trimesh.boolean.difference([l_in, fp], engine="manifold")
            rec["volumes_cm3"] = {"foot_in_R": abs(float(f_in.volume)) / 1e3, "last_in_R": abs(float(l_in.volume)) / 1e3, "interference": abs(float(press.volume)) / 1e3, "void": abs(float(void.volume)) / 1e3}
            extras["foot_placed"] = fp
        except Exception:  # noqa: BLE001
            import traceback

            rec["volumes_error"] = traceback.format_exc()[-600:]
    return rec, pl, extras


def one(args):
    name, run_dir, noise, seed, methods = args
    run_dir = Path(run_dir)
    res = json.loads(next(run_dir.glob(f"result_s{noise:g}_seed{seed}.json")).read_text())["feet"][name]
    z = np.load(run_dir / f"lattices_{name}_s{noise:g}_seed{seed}.npz")
    truth = D.load_foot("f3d_" + name, "contact")
    FL = float(truth.targets().FL)
    S = sample_foot(truth.V, truth.F, FL)
    base = LastLattice(P=z["graded"], tau=z["tau"], length=float(z["length"])) if "graded" in z else None
    up = UpperParams()
    cover = covered_mask(base, up)
    yc_med = cover_centre(base)
    foot = closed_foot(truth.V, truth.F)
    out = {"foot": name, "foot_watertight": bool(foot.is_watertight), "methods": {}}
    for m in methods:
        if m not in z:
            continue
        lat = LastLattice(P=z[m], tau=z["tau"], length=float(z["length"]))
        rec, _, _ = wear_check(lat, truth.V, truth.F, FL, S, cover, base, up, res["frame"]["dx_range"], yc_med, foot)
        out["methods"][m] = rec
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--feet", default="all")
    ap.add_argument("--methods", default="graded,scalar,wrap")
    ap.add_argument("--out", default="virtual_wear_3d.json")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    feet = list(ALL_FEET) if a.feet == "all" else a.feet.split(",")
    methods = tuple(a.methods.split(","))
    jobs = [(f, a.run_dir, a.noise, a.seed, methods) for f in feet]
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, out in ex.map(one, jobs):
            res[name] = out
            print(name, {m: (round(v["ref"]["pressed"], 3), round(v["indep"]["pressed"], 3), {k: round(x, 1) for k, x in v.get("volumes_cm3", {}).items()}) for m, v in out["methods"].items()}, flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "feet": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
