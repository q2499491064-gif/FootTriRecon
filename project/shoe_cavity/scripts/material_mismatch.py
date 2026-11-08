#!/usr/bin/env python3
"""What if the wall is not the wall the design assumed?  Cavities designed for a modulus E_d, worn with a wall of modulus E_t.

``wrap_eval.py --set E_mpa=E_d`` designs the wrap with the wall's give κ(E_d) (``WrapSpec.kappa``: κ = p_max R²/(E h) + κ_tissue). The printed wall has some other modulus E_t
(a datasheet value, a coupon measurement, a lattice that came out stiffer than the sheet said). For each design this script seats the true foot at its best placement and reads

* event share  e(E_d, E_t) = area share of the covered samples with room c_true < −κ(E_t)  (the foot presses harder than p_max on the wall that was printed),
* pressed share (c < −2 mm) and loose share (c > 8 mm), which do not depend on E,

so that the question "can a single print be made without a coupon first?" has a number: the cost of designing for a wall that is not the one printed.

Usage: python scripts/material_mismatch.py BASE_RUN_DIR NAME=RUN_DIR[:E_d] [...] [--e-true 0.5,1,2,4] [--noise 1.5] [--seed 1] [--out FILE.json]
BASE_RUN_DIR: a ``wrap_eval.py`` run that holds the graded lattices (the upper's opening is read off it); each RUN_DIR holds the ``wrap`` lattices of one E_d.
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

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask, section_girth  # noqa: E402

ALL_FEET = ("0035", "0036", "0037", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045", "0046", "0048")


def one(args):
    name, base_dir, designs, e_true, noise, seed = args
    zb = np.load(Path(base_dir) / f"lattices_{name}_s{noise:g}_seed{seed}.npz")
    graded = LastLattice(P=zb["graded"], tau=zb["tau"], length=float(zb["length"]))
    truth = D.load_foot("f3d_" + name, "contact")
    S = sample_foot(truth.V, truth.F, float(truth.targets().FL))
    cover = covered_mask(graded, UpperParams())
    spec0 = WrapSpec()
    out = {}
    for label, (run_dir, E_d) in designs.items():
        run = Path(run_dir)
        res = json.loads(next(run.glob(f"result_s{noise:g}_seed{seed}.json")).read_text())["feet"][name]
        z = np.load(run / f"lattices_{name}_s{noise:g}_seed{seed}.npz")
        lat = LastLattice(P=z["wrap"], tau=z["tau"], length=float(z["length"]))
        pr = Projector(lat)
        pl = best_placement(S, truth.V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=tuple(res["frame"]["dx_range"]))
        X = pl.apply(S.X)
        c = pr.query(X)[0]
        m = cover(X, S)
        w = S.area[m] / S.area[m].sum()
        gx = graded.P[:, 0, 0]
        girth = section_girth(lat, gx)
        rec = {"E_d": E_d, "pressed": float((w * (c[m] < -2.0)).sum()), "loose": float((w * (c[m] > 8.0)).sum()), "event": {}}
        for Et in e_true:
            kap = WrapSpec(E_mpa=Et).kappa(S.subset(m), gx, girth)
            rec["event"][f"{Et:g}"] = float((w * (c[m] < -kap)).sum())
        out[label] = rec
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir")
    ap.add_argument("designs", nargs="+")
    ap.add_argument("--e-true", default="0.5,1,2,4")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--feet", default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="material_mismatch.json")
    a = ap.parse_args()
    designs = {}
    for d in a.designs:
        label, rest = d.split("=", 1)
        path, E = rest.rsplit(":", 1)
        designs[label] = (path, float(E))
    e_true = [float(v) for v in a.e_true.split(",")]
    feet = list(ALL_FEET) if a.feet == "all" else a.feet.split(",")
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, out in ex.map(one, [(f, a.base_dir, designs, e_true, a.noise, a.seed) for f in feet]):
            res[name] = out
            print(name, {k: {e: round(v, 3) for e, v in r["event"].items()} for k, r in out.items()}, flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "feet": res}, indent=1, default=float))
    print("\nmean over feet: rows = design E_d, columns = printed wall E_t (event share), then pressed / loose")
    print("design  " + "  ".join(f"E_t={e:g}" for e in e_true) + "   pressed  loose")
    for label in designs:
        ev = [np.mean([res[f][label]["event"][f"{e:g}"] for f in res]) for e in e_true]
        pr = np.mean([res[f][label]["pressed"] for f in res])
        lo = np.mean([res[f][label]["loose"] for f in res])
        print(f"{label:7s} " + "  ".join(f"{v:7.3f}" for v in ev) + f"   {pr:.3f}   {lo:.3f}")


if __name__ == "__main__":
    main()
