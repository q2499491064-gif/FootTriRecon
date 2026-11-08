#!/usr/bin/env python3
"""The designs of a ``wrap_eval.py`` run scored again at two seats: the GB position (pternion one heel clearance behind the bottom end
point, within ``--dx-tol``) and the free best seat (any dx in ``--free-range``). Shows how far the base last's shallow heel arc pulls
the best seat away from the GB position, and what the GB position costs in pressed area.

Usage: python scripts/wrap_free_seat.py EVAL_DIR OUT.json [--feet 0045,0038] [--dx-tol 1.5] [--free-range -8 12]
``EVAL_DIR`` holds ``result_*.json`` and ``lattices_<foot>_*.npz`` of one run (the final run of ``wrap_eval.py``). Per-foot numbers go to
OUT.json (the shared folder, not the repository); the table is ``summarize_wrap_eval.py free OUT.json``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot  # noqa: E402
from shoe_cavity.wrap_design import best_placement, covered_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("out")
    ap.add_argument("--feet", default="")
    ap.add_argument("--dx-tol", type=float, default=1.5)
    ap.add_argument("--free-range", type=float, nargs=2, default=(-8.0, 12.0))
    a = ap.parse_args()
    run = json.load(open(glob.glob(f"{a.eval_dir}/result_*.json")[0]))
    feet = [f for f in (a.feet.split(",") if a.feet else sorted(run["feet"])) if "error" not in run["feet"][f]]
    base = D.load_base_last("gb")
    out = {}
    for f in feet:
        fr = run["feet"][f]["frame"]
        gb = (-fr["frame_offset"] - a.dx_tol, -fr["frame_offset"] + a.dx_tol)
        truth = D.load_foot("f3d_" + f, "contact")
        FL = float(truth.targets().FL)
        z = np.load(glob.glob(f"{a.eval_dir}/lattices_{f}_*.npz")[0])
        S = sample_foot(truth.V, truth.F, FL)
        row = {}
        for m in ("graded", "scalar", "wrap"):
            if m not in z:
                continue
            lat = base.copy(z[m])
            lat.tau = z["tau"]
            lat.length = float(z["length"])
            cover = covered_mask(lat, UpperParams())
            pr = Projector(lat)
            for name, rng in (("gb", gb), ("free", tuple(a.free_range))):
                pl = best_placement(S, truth.V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=rng)
                c = pr.query(pl.apply(S.X))[0]
                mk = cover(pl.apply(S.X), S)
                row[f"{m}_{name}"] = {
                    "dx": -pl.heel_clearance,
                    "behind_endpoint": fr["heel_point_x"] + pl.heel_clearance,
                    "pressed": float(np.average(c[mk] < -2, weights=S.area[mk])),
                    "toe_room": float(lat.length - FL + pl.heel_clearance),
                }
        out[f] = row
        print(f, {k: (round(v["dx"], 1), round(v["pressed"], 3)) for k, v in row.items() if k.startswith("wrap")}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
