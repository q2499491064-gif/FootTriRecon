#!/usr/bin/env python3
"""Plane-strain finite-element check of the wall compliance model on real cross sections (scikit-fem).

The wrap design lets the wall sit inside the foot by κ (``WrapSpec.kappa``): a thin shell of thickness h and modulus E stretched by an interference δ presses with
p = E h δ / R², plus a soft-tissue allowance. That is a ring formula; the section of a real last is not a ring, the wall is clamped to the sole and open above the topline.
This script puts the true foot section (rigid) against the cavity section of a design and solves the wall as a 2D elastic solid (quadratic triangles, E, ν, h),
with the soft tissue as a one-sided normal spring k_t = p_max / κ_tissue between the foot and the wall (active set).

* ``--mode stiffness``: uniform interference δ0 on the free arc  →  the effective stiffness p̄/δ0 of the section against the model's p_max/κ  (does the κ formula hold?)
* ``--mode contact``: the true foot against the cavity section  →  contact pressure along the wall; shares of the arc above p_max, peak, load.

Usage: python scripts/section_fe.py RUN_DIR [--noise 1.5] [--seed 1] [--feet all] [--methods graded,scalar,wrap] [--sections 0.12,0.40,0.72,0.85] [--out FILE.json]
Assumptions (not measured): E = 1 MPa × the shoe's stiffening profile, h = 2 mm, ν = 0.35, p_max = 4 kPa, κ_tissue = 0.5 mm. Per-foot numbers go to the shared folder.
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
from shapely.geometry import LineString, Point, Polygon  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, _profile, best_placement, covered_mask  # noqa: E402
from virtual_wear_3d import closed_foot  # noqa: E402

ALL_FEET = ("0035", "0036", "0037", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045", "0046", "0048")
PLANTAR_Z = 12.0  # the wall below this height above the sole is the sole: clamped
MARGIN = 2.0


def section_polygon(mesh: trimesh.Trimesh, x: float) -> Polygon | None:
    """Largest closed loop of the plane section x = const, as a CCW polygon in (y, z)."""
    sec = mesh.section(plane_origin=[x, 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
    if sec is None:
        return None
    best, area = None, 0.0
    for pl in sec.discrete:
        P = np.asarray(pl)[:, 1:]
        if len(P) < 8 or np.linalg.norm(P[0] - P[-1]) > 1e-6:
            continue
        poly = Polygon(P)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.area > area:
            best, area = poly, poly.area
    return None if best is None else orient(best, 1.0)


def resample(poly: Polygon, ds: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Points at arclength spacing ~ds along the exterior (CCW), and the outward unit normals."""
    ring = poly.exterior
    n = max(int(round(ring.length / ds)), 16)
    s = np.linspace(0.0, ring.length, n, endpoint=False)
    P = np.array([ring.interpolate(v).coords[0] for v in s])
    t = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return P, np.c_[t[:, 1], -t[:, 0]]  # CCW: outward = (t_z, −t_y)


def depth_into(poly: Polygon, pts: np.ndarray) -> np.ndarray:
    """Interference of the points with the (rigid) foot section: distance to its boundary where the point lies inside the foot, else minus that distance."""
    from shapely import contains_xy, distance, points

    pp = points(pts)
    d = distance(pp, poly.exterior)
    return np.where(contains_xy(poly, pts[:, 0], pts[:, 1]), d, -d)


def wall_mesh(P: np.ndarray, N: np.ndarray, keep: np.ndarray, h: float, n_layers: int = 2):
    """Structured triangle mesh of the wall over the contiguous arc ``keep`` of the points P (inner surface; the wall grows along N). Returns
    (points (2, n), triangles (3, m), inner node index per column k)."""
    idx = np.flatnonzero(keep)
    closed = keep.all()
    if not closed:
        # roll so that the kept run is contiguous
        start = int(np.flatnonzero(keep & ~np.roll(keep, 1))[0])
        order = np.roll(np.arange(len(P)), -start)
        run = []
        for i in order:
            if keep[i]:
                run.append(i)
            elif run:
                break
        idx = np.array(run)
    m = len(idx)
    nodes = np.concatenate([P[idx] + (j / n_layers) * h * N[idx] for j in range(n_layers + 1)], axis=0)  # layer-major
    tris = []
    ncol = m if closed else m - 1
    for j in range(n_layers):
        for k in range(ncol):
            k1 = (k + 1) % m
            a, b = j * m + k, j * m + k1
            c, d = (j + 1) * m + k, (j + 1) * m + k1
            tris.append((a, b, d))
            tris.append((a, d, c))
    return nodes.T, np.array(tris).T, idx, closed


def solve_section(P, N, keep, delta_fn, E, h=2.0, nu=0.35, k_t=8.0, z_clamp=None, uniform=None):
    """One section. ``delta_fn(points) -> interference (mm)`` of the foot section at points on the undeformed inner surface; ``uniform`` replaces it by a constant.
    E in MPa, k_t in kPa/mm (soft-tissue normal spring). Returns pressure (kPa) at the facet quadrature points with their weights and positions."""
    from skfem import Basis, BilinearForm, ElementTriP2, ElementVector, FacetBasis, LinearForm, MeshTri, solve, condense
    from skfem.helpers import ddot, sym_grad, trace

    X, T, idx, closed = wall_mesh(P, N, keep, h)
    mesh = MeshTri(X, T)
    el = ElementVector(ElementTriP2())
    basis = Basis(mesh, el)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))

    @BilinearForm
    def stiff(u, v, w):
        return 2 * mu * ddot(sym_grad(u), sym_grad(v)) + lam * trace(sym_grad(u)) * trace(sym_grad(v))

    K = stiff.assemble(basis)
    m = len(idx)
    inner = set(range(m))
    fac = mesh.facets
    sel = np.flatnonzero(np.isin(fac[0], list(inner)) & np.isin(fac[1], list(inner)))
    fb = FacetBasis(mesh, el, facets=sel)
    xq = fb.global_coordinates().value  # (2, nf, nqp)
    nq = -fb.normals  # the wall element's outward normal points into the cavity: the foot pushes along minus that
    pts = xq.reshape(2, -1).T
    dq = (np.full(len(pts), float(uniform)) if uniform is not None else delta_fn(pts)).reshape(xq.shape[1:])
    kt = k_t * 1e-3  # kPa/mm → MPa/mm

    D = basis.get_dofs(lambda x: x[1] < z_clamp) if z_clamp is not None else None
    act = (dq > 0).astype(float)
    u = np.zeros(K.shape[0])
    for it in range(40):
        @BilinearForm
        def spring(u_, v_, w):
            return kt * w["act"] * (u_[0] * w["nx"] + u_[1] * w["ny"]) * (v_[0] * w["nx"] + v_[1] * w["ny"])

        @LinearForm
        def load(v_, w):
            return kt * w["act"] * w["d"] * (v_[0] * w["nx"] + v_[1] * w["ny"])

        kw = dict(act=act, nx=nq[0], ny=nq[1], d=np.maximum(dq, 0.0))
        A = K + spring.assemble(fb, **kw)
        f = load.assemble(fb, **kw)
        if D is not None:
            u = solve(*condense(A, f, D=D.all(), x=np.zeros_like(f)))
        else:
            u = solve(A, f)
        un = fb.interpolate(u).value  # (2, nf, nqp)
        un = un[0] * nq[0] + un[1] * nq[1]
        new = ((dq - un) > 0).astype(float) if uniform is None else np.ones_like(act)
        if np.array_equal(new, act):
            break
        act = new
    p = kt * act * (dq - un) * 1e3  # kPa
    # facets in the clamped zone are not part of the shoe wall: weight 0
    w = fb.dx.copy()
    if z_clamp is not None:
        w = np.where(xq[1] < z_clamp, 0.0, w)
    return {"p": p, "w": w, "x": xq, "delta": dq, "iters": it + 1}


def stats(res, p_max=4.0):
    p, w = res["p"].ravel(), res["w"].ravel()
    if w.sum() <= 0:
        return {}
    c = res["delta"].ravel() > 0
    free = w > 0  # the clamped sole zone carries weight 0
    o = np.argsort(p[free])
    cw = np.cumsum(w[free][o]) / w.sum()
    q = lambda f: float(p[free][o][min(np.searchsorted(cw, f), free.sum() - 1)])  # noqa: E731  area-weighted quantile
    return {"arc_mm": float(w.sum()), "contact_share": float(w[c].sum() / w.sum()), "over_pmax": float(w[p > p_max].sum() / w.sum()), "peak_kpa": float(p[free].max()),
            "mean_kpa_in_contact": float((p[c] * w[c]).sum() / max(w[c].sum(), 1e-12)), "load_n_per_mm": float((p * w).sum() * 1e-3), "mean_kpa": float((p * w).sum() / w.sum()),
            "p95_kpa": q(0.95), "iters": res["iters"]}


def fe_station(u, pl, last, fp, FL, up, base_len, spec, mode, fields=None):
    """The wall at the foot station x = u·FL (last frame x = u·FL − heel clearance): one record, see ``one``. ``last`` and ``fp`` are the closed meshes of the cavity and of the
    foot seated in it (``pl``). With a dict ``fields`` the pressure field of the contact solve is kept in it: fields[u] = (positions (2, n) in the section plane (y, z), pressure kPa, weights)."""
    x = u * FL - pl.heel_clearance
    pc, pf = section_polygon(last, x), section_polygon(fp, x)
    if pc is None or pf is None:
        return {"error": "no section"}
    P, N = resample(pc)
    zb = float(np.interp(x, pl.zb_x, pl.zb))
    zc = float(np.interp(x, up.topline_x, up.topline_z)) - MARGIN + zb  # topline in the last frame: the wall ends here
    keep = P[:, 1] <= zc
    # the throat opening above the topline: a section behind the throat is cut there; in front of it the upper closes over the dorsum
    xT = up.throat_x * base_len
    if x > xT + MARGIN:
        keep = np.ones(len(P), bool)
    E = spec.E_mpa * float(_profile(np.array([u]), spec.stiff_u)[0])
    R = pc.exterior.length / (2 * np.pi)
    kappa = float(np.clip(spec.p_max_kpa * 1e-3 * R**2 / (E * spec.h_mm) + spec.kappa_tissue, spec.kappa_min, spec.kappa_max))
    k_t = spec.p_max_kpa / spec.kappa_tissue
    cell = {"R_mm": float(R), "E_mpa": E, "kappa_model_mm": kappa, "k_model_kpa_per_mm": spec.p_max_kpa / kappa, "n_arc": int(keep.sum())}
    try:
        if mode in ("stiffness", "both"):
            st = solve_section(P, N, keep, None, E, spec.h_mm, 0.35, k_t, zb + PLANTAR_Z, uniform=2.0)
            s = stats(st)
            cell["k_fe_kpa_per_mm"] = s["mean_kpa"] / 2.0
        if mode in ("contact", "both"):
            st = solve_section(P, N, keep, lambda q: depth_into(pf, q), E, spec.h_mm, 0.35, k_t, zb + PLANTAR_Z)
            cell["contact"] = stats(st)
            # the geometric reading of the same section: share of the arc with interference beyond κ (the design's own event) and beyond 2 mm
            d = st["delta"].ravel()
            w = st["w"].ravel()
            cell["geom"] = {"beyond_kappa": float(w[d > kappa].sum() / w.sum()), "beyond_2mm": float(w[d > 2.0].sum() / w.sum()), "beyond_0": float(w[d > 0].sum() / w.sum())}
            if fields is not None:
                fields[u] = (st["x"].reshape(2, -1), st["p"].ravel(), st["w"].ravel())
    except Exception:  # noqa: BLE001
        import traceback

        cell["error"] = traceback.format_exc()[-500:]
    return cell


def one(args):
    name, run_dir, noise, seed, methods, secs, mode = args
    run_dir = Path(run_dir)
    res = json.loads(next(run_dir.glob(f"result_s{noise:g}_seed{seed}.json")).read_text())["feet"][name]
    z = np.load(run_dir / f"lattices_{name}_s{noise:g}_seed{seed}.npz")
    truth = D.load_foot("f3d_" + name, "contact")
    FL = float(truth.targets().FL)
    S = sample_foot(truth.V, truth.F, FL)
    base = LastLattice(P=z["graded"], tau=z["tau"], length=float(z["length"]))
    up = UpperParams()
    cover = covered_mask(base, up)
    spec = WrapSpec()
    foot = closed_foot(truth.V, truth.F)  # the sole of the scan is open: a flat cap closes the section loop (the wall below 12 mm is clamped anyway)
    out = {"foot": name, "methods": {}}
    for m in methods:
        lat = LastLattice(P=z[m], tau=z["tau"], length=float(z["length"]))
        pr = Projector(lat)
        pl = best_placement(S, truth.V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=tuple(res["frame"]["dx_range"]))
        fp = trimesh.Trimesh(pl.apply(truth.V), foot.faces, process=False)
        last = trimesh.Trimesh(*lat.to_mesh(200, 300), process=False)
        last.fix_normals()
        out["methods"][m] = {f"{u:g}": fe_station(u, pl, last, fp, FL, up, base.length, spec, mode) for u in secs}
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--feet", default="all")
    ap.add_argument("--methods", default="graded,scalar,wrap")
    ap.add_argument("--sections", default="0.12,0.40,0.72,0.85")
    ap.add_argument("--mode", default="both", choices=("stiffness", "contact", "both"))
    ap.add_argument("--out", default="section_fe.json")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    feet = list(ALL_FEET) if a.feet == "all" else a.feet.split(",")
    secs = [float(v) for v in a.sections.split(",")]
    methods = tuple(a.methods.split(","))
    jobs = [(f, a.run_dir, a.noise, a.seed, methods, secs, a.mode) for f in feet]
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, out in ex.map(one, jobs):
            res[name] = out
            print(name, {m: {s: (round(c.get("contact", {}).get("over_pmax", float("nan")), 3), round(c.get("k_fe_kpa_per_mm", float("nan")) / c.get("k_model_kpa_per_mm", 1), 2)) for s, c in v.items()} for m, v in out["methods"].items()}, flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "feet": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
