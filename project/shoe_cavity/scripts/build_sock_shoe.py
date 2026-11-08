#!/usr/bin/env python3
"""One-piece sock-lattice shoe (style of the photopolymer sample shoe) around a designed cavity.

    python scripts/build_sock_shoe.py FOOT.obj LAST.npz OUTDIR [--h 0.5] [--no-footbed] [--scale 1] [--set key=value ...]

``FOOT.obj``  left foot (mm), only used for the footbed (plantar support) and its seating; ``LAST.npz``  the cavity written by
``wrap_design_foot.py`` (or any lattice npz with P, tau, length). The cavity is not changed here: a new body style never re-runs
the cavity design. ``--set`` takes ``SockParams`` fields (e.g. ``--set web_upper=1.3 --set cell_sole=...`` for scalars only).

Writes ``OUTDIR/shoe_sock.stl`` (print file, mm, z up, sole on z = 0), ``OUTDIR/shoe_sock.npz`` (V, F, float32 / int32),
``OUTDIR/footbed.npz`` and ``OUTDIR/report.json`` (mesh checks, volume, mass, bounding box against printer build volumes).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.contract import dev_foot_input  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.meshio import mesh_volume, read_obj  # noqa: E402
from shoe_cavity.plantar import FootbedSpec, PlantarPrior, Winkler, build_footprint, design_footbed  # noqa: E402
from shoe_cavity.printable import checks  # noqa: E402
from shoe_cavity.printable import lattice_shoe as LS  # noqa: E402
from shoe_cavity.printable import sock_lattice as SL  # noqa: E402
from shoe_cavity.printable.export import write_stl  # noqa: E402
from shoe_cavity.printable.footbed_geom import raise_cavity_floor  # noqa: E402
from shoe_cavity.printable.voxel import components, march  # noqa: E402
from shoe_cavity.wrap import sample_foot  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask  # noqa: E402

# build volumes (mm, x × y × z) published for the maker's photopolymer printers (pollypolymer.com, equipment pages, 2026-10-27)
BUILD_VOLUMES = {"TAPS 300": (288.0, 162.0, 400.0), "TAPS 400": (384.0, 216.0, 400.0)}
DENSITY_G_CM3 = 1.1  # assumed density of a cured elastomer resin (not published for ELASTO); only for the mass estimate


def cast(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def fits(ext, vol):
    """Does a box of extents ``ext`` fit the build volume in some axis-aligned orientation?"""
    import itertools

    return any(all(e <= v for e, v in zip(p, vol)) for p in itertools.permutations(ext))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("last")
    ap.add_argument("outdir")
    ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no-footbed", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    kv = {k: cast(v) for k, v in (s.split("=", 1) for s in a.set)}
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    V, F = read_obj(a.mesh)
    fi = dev_foot_input(V * a.scale, F, "left")
    z = np.load(a.last, allow_pickle=False)
    lat = LastLattice(P=z["P"], tau=z["tau"], length=float(z["length"]), spacing=str(z["spacing"]) if "spacing" in z else "uniform")
    sp = SL.SockParams(**{k: v for k, v in kv.items() if k in SL.SockParams.__dataclass_fields__})
    rep: dict = {"foot_FL": float(fi.targets().FL), "last_length": lat.length, "params": sp.__dict__}

    fr = LS.make_frame(lat, h=a.h, pad_xy=18.0, z_below=40.0, z_above=4.0)
    log(f"frame {fr.grid.shape}")
    fp = fb = foot_last = None
    if not a.no_footbed:
        S = sample_foot(fi.V, fi.F, float(fi.targets().FL))
        cover = covered_mask(lat, LS.UpperParams())
        dxr = tuple(float(v) for v in z["dx_range"]) if "dx_range" in z else (WrapSpec.dx_min, WrapSpec.dx_max)
        pl = best_placement(S, fi.V, lat, mask_fn=lambda X, S_: cover(X, S_), dx_range=dxr)
        prior = PlantarPrior(**{k: v for k, v in kv.items() if k in PlantarPrior.__dataclass_fields__})
        fp = build_footprint(lat, fi.V, fi.F, pl, prior)
        fb = design_footbed(fp, Winkler(), FootbedSpec(**{k: v for k, v in kv.items() if k in FootbedSpec.__dataclass_fields__}))
        np.savez_compressed(out / "footbed.npz", x=fp.x, y=fp.y, mask=fp.mask, floor=fp.floor, b=fb.b, E=fb.E, z_grid=fb.coef_b, E_grid=fb.coef_E)
        fr = raise_cavity_floor(fr, fp, fb)
        foot_last = (pl.apply(fi.V), fi.F)  # the foot in the last frame (for the cut-away figure; stays wherever this runs)
        rep["footbed"] = {"b_max_mm": float(fb.b.max()), "b_mean_mm": float(fb.b.mean()), "E_mpa": [float(fb.E.min()), float(fb.E.max())],
                          "placement": [float(-pl.heel_clearance), float(pl.dy), float(np.degrees(pl.yaw))]}
        log(f"footbed: b max {fb.b.max():.1f} mm, E {fb.E.min():.2f}-{fb.E.max():.2f} MPa")

    sole, info = LS.sole_envelope(fr, SL.SOCK_SOLE)
    E = LS.upper_envelope(fr, SL.SOCK_UPPER, sole, k_fillet=16.0)
    c = LS.Ctx(fr, E, info, SL.SOCK_UPPER, SL.SOCK_SOLE)
    seeds = SL.sock_seeds(c, sp)
    log(f"seeds: upper {len(seeds.upper)}, sole {len(seeds.sole)}, sole skin {len(seeds.sole_skin)}, liner {len(seeds.liner)}")
    strut_r = None
    if fb is not None:
        sole_vol = float(((c.E < 0) & (c.sole_z < 0) & (fr.sdL > 0)).sum()) * fr.grid.h ** 3
        strut_r = SL.strut_radius_from_modulus(fr, fp, fb, seeds.sole, sole_vol)
        rng = strut_r[np.isfinite(strut_r)]
        rep["strut_r_footbed_mm"] = [float(rng.min()), float(rng.max())]
        log(f"strut radius under the footbed {rng.min():.2f}-{rng.max():.2f} mm")
    body = SL.style_sock(c, sp, seeds=seeds, strut_r=strut_r)
    solid = LS.finish(fr, body)
    del body
    log("composed")
    # keep every node value away from the iso-level: a node exactly on it puts marching-cubes vertices of different cells on one
    # point, the weld of ``clean_mesh`` then pinches the surface (non-manifold edges)
    eps = np.float32(0.02 * fr.grid.h)
    near = np.abs(solid) < eps
    solid[near] = np.where(solid[near] < 0, -eps, eps)
    Vm, Fm = march(solid, fr.grid, 0.0, 30.0)
    # a print is one piece: shells that are not connected to the shoe (fragments where the walls meet the raised footbed) are dropped and reported
    lab = components(Fm)
    vols = {int(l): abs(mesh_volume(Vm, Fm[lab == l])) for l in np.unique(lab)}
    main_l = max(vols, key=vols.get)
    rep["dropped_shells_mm3"] = sorted((v for l, v in vols.items() if l != main_l), reverse=True)
    if rep["dropped_shells_mm3"]:
        Fm = Fm[lab == main_l]
        used, inv = np.unique(Fm, return_inverse=True)
        Vm, Fm = Vm[used], inv.reshape(-1, 3)
        log(f"dropped {len(rep['dropped_shells_mm3'])} loose shell(s), {sum(rep['dropped_shells_mm3']):.0f} mm3")
    z0 = Vm[:, 2].min()
    Vm[:, 2] -= z0  # sole on z = 0
    vol = abs(mesh_volume(Vm, Fm)) / 1000.0
    mr = checks.mesh_report(Vm, Fm)
    ext = (np.asarray(mr["bbox_max"]) - np.asarray(mr["bbox_min"])).tolist()
    rep.update({"h_mm": a.h, "faces": int(len(Fm)), "volume_cm3": float(vol), "mass_g_at_1.1": float(vol * DENSITY_G_CM3), "extent_mm": ext,
                "fits": {k: fits(ext, v) for k, v in BUILD_VOLUMES.items()}, "seeds": {k: len(getattr(seeds, k)) for k in ("upper", "sole", "sole_skin", "liner")},
                "mesh": {k: v for k, v in mr.items() if k != "shell_info"}, "shell_volumes_mm3": sorted((abs(s["volume"]) for s in mr["shell_info"]), reverse=True)[:5]})
    log(f"mesh {len(Fm)} faces, {mr['shells']} shell(s), closed {mr['closed']}, manifold {mr['manifold']}, volume {vol:.0f} cm3, extent {np.round(ext, 1)}")
    np.savez_compressed(out / "shoe_sock.npz", V=Vm.astype(np.float32), F=Fm.astype(np.int32))
    write_stl(out / "shoe_sock.stl", Vm, Fm, name="shoe_sock")
    if foot_last is not None:
        np.savez_compressed(out / "foot_in_shoe.npz", V=(foot_last[0] - [0.0, 0.0, z0]).astype(np.float32), F=np.asarray(foot_last[1], np.int32))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    log("written")


if __name__ == "__main__":
    main()
