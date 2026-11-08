#!/usr/bin/env python3
"""One-piece lattice shoe around the wrap cavity and the robust footbed of one reconstructed foot.

    python scripts/build_wrap_shoe.py FOOT.obj LAST.npz OUTDIR [--style A|B|C] [--h 0.8] [--no-footbed] [--scale 1] [--set key=value ...]

``FOOT.obj``  left foot (mm); ``LAST.npz``  the cavity written by ``wrap_design_foot.py``. Writes ``OUTDIR/shoe_<style>.npz`` (V, F),
``OUTDIR/footbed.npz`` and ``OUTDIR/report.json`` (mesh checks, volume, footbed numbers). h = 0.8 mm is the preview resolution;
the sheet thicknesses of the sole come from the footbed's modulus (``footbed_geom.sole_sheet_thickness``), which is the only place
where a number of the lattice depends on the foot.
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
from shoe_cavity.printable.export import write_stl  # noqa: E402
from shoe_cavity.printable.footbed_geom import raise_cavity_floor, sole_sheet_thickness  # noqa: E402
from shoe_cavity.printable.voxel import march  # noqa: E402
from shoe_cavity.wrap import sample_foot  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask  # noqa: E402


def cast(v):
    try:
        return int(v)
    except ValueError:
        return float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("last")
    ap.add_argument("outdir")
    ap.add_argument("--style", default="A", choices=("A", "B", "C"))
    ap.add_argument("--h", type=float, default=0.8)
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
    lat = LastLattice(P=z["P"], tau=z["tau"], length=float(z["length"]), spacing=str(z.get("spacing", "uniform")))
    rep: dict = {"foot_FL": float(fi.targets().FL), "last_length": lat.length}

    fr = LS.make_frame(lat, h=a.h)
    log(f"frame {fr.grid.shape}")
    sole_t = None
    if not a.no_footbed:
        S = sample_foot(fi.V, fi.F, float(fi.targets().FL))
        cover = covered_mask(lat, LS.UpperParams())
        dxr = tuple(float(v) for v in z["dx_range"]) if "dx_range" in z else (WrapSpec.dx_min, WrapSpec.dx_max)  # the seating range the cavity was designed for
        pl = best_placement(S, fi.V, lat, mask_fn=lambda X, S_: cover(X, S_), dx_range=dxr)
        prior = PlantarPrior(**{k: v for k, v in kv.items() if k in PlantarPrior.__dataclass_fields__})
        fp = build_footprint(lat, fi.V, fi.F, pl, prior)
        spec = FootbedSpec(**{k: v for k, v in kv.items() if k in FootbedSpec.__dataclass_fields__})
        fb = design_footbed(fp, Winkler(), spec, verbose=True)
        np.savez_compressed(out / "footbed.npz", x=fp.x, y=fp.y, mask=fp.mask, floor=fp.floor, p_fit=fp.p_fit, mu=fp.mu, sigma=fp.sigma, cells=fp.cells, b=fb.b, E=fb.E, z_grid=fb.coef_b, E_grid=fb.coef_E)
        fr = raise_cavity_floor(fr, fp, fb)
        sole_t = sole_sheet_thickness(fr, fp, fb)
        rep["footbed"] = {"z_grid": fb.coef_b.tolist(), "E_grid_mpa": fb.coef_E.tolist(), "b_max_mm": float(fb.b.max()), "b_mean_mm": float(fb.b.mean()),
                          "sheet_mm": [float(np.nanmin(sole_t)), float(np.nanmax(sole_t))], "placement": [float(-pl.heel_clearance), float(pl.dy), float(np.degrees(pl.yaw))], "info": fb.info}
        log(f"footbed: b max {fb.b.max():.1f} mm, E {fb.E.min():.2f}-{fb.E.max():.2f} MPa, sheet {np.nanmin(sole_t):.2f}-{np.nanmax(sole_t):.2f} mm")

    sp = LS.SoleParams(stack_fore=12.0, toe_spring=11.0, heel_bevel=6.0, flare=(4.0, 3.0, 5.0, 3.5), wall_h=(16.0, 11.0, 9.0, 8.0), r_bottom=8.0, r_top=4.0)
    sole, info = LS.sole_envelope(fr, sp)
    up = LS.UpperParams(t={"A": 4.2, "B": 2.0, "C": 3.6}[a.style])
    E = LS.upper_envelope(fr, up, sole, k_fillet=12.0)
    c = LS.Ctx(fr, E, info, up, sp, sole_t=sole_t)
    sd = {"A": LS.style_gyro, "B": LS.style_skin, "C": LS.style_web}[a.style](c)
    solid = LS.finish(fr, sd)
    log("composed")
    Vm, Fm = march(solid, fr.grid, 0.0, 30.0)
    vol = abs(mesh_volume(Vm, Fm)) / 1000.0
    rep.update({"style": a.style, "h_mm": a.h, "faces": int(len(Fm)), "volume_cm3": float(vol), "mesh": checks.mesh_report(Vm, Fm)})
    log(f"mesh {len(Fm)} faces, volume {vol:.0f} cm3")
    np.savez_compressed(out / f"shoe_{a.style}.npz", V=Vm.astype(np.float32), F=Fm.astype(np.int32))
    write_stl(out / f"shoe_{a.style}.stl", Vm, Fm, name=f"shoe_{a.style}")
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    log("written")


if __name__ == "__main__":
    main()
