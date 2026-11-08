#!/usr/bin/env python3
"""Footbed for a foot whose sole was not seen: design on the plantar prior field and compare it with the usual choices.

    python scripts/plantar_eval.py FOOT.obj LAST.npz OUT.json [--scale 1] [--set key=value ...]

``FOOT.obj`` is a reconstructed left foot (mm, any frame), ``LAST.npz`` the cavity written by ``wrap_design_foot.py`` (lattice P,
tau, length). The footbed is designed on samples of the prior field (``plantar.PlantarPrior``) and judged on *fresh* samples and
on four stress cases that the design never saw. Pressure is the Winkler model of ``plantar.Winkler``: a model quantity, not a
measurement; the prior numbers are assumptions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.contract import dev_foot_input  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402
from shoe_cavity.plantar import Footbed, FootbedSpec, PlantarPrior, Winkler, baseline_footbed, build_footprint, centre_of_pressure, design_footbed, evaluate, tune_uniform_modulus  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import sample_foot  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask  # noqa: E402


def cast(v):
    try:
        return int(v)
    except ValueError:
        return float(v)


def stress_fields(fp):
    """Plantar fields the design never saw (rows of an (S, n) array): the reconstructed foot as it is (non-weight-bearing), a flat foot,
    a high arch, a medial arch collapsed only on one side."""
    mu, p = fp.flat(fp.mu), fp.flat(fp.p_fit)
    X, Y = fp.xy()
    arch = np.clip(fp.flat(fp.anchor_dist) / 25.0, 0, 1)
    medial = ((Y.max() - Y) / max(np.ptp(Y), 1e-9)) ** 1.5  # left foot: lateral is +y, so the medial side has the smallest y
    return {
        "fit (non-weight-bearing)": p[None, :],
        "flat foot (arch 0.3x)": np.maximum(mu * (1 - 0.7 * arch), 0.0)[None, :],
        "high arch (+5 mm)": (mu + 5.0 * arch * medial)[None, :],
        "medial collapse (-4 mm)": np.maximum(mu - 4.0 * arch * medial, 0.0)[None, :],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("last")
    ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    kv = {k: cast(v) for k, v in (s.split("=", 1) for s in a.set)}
    pk = {k: v for k, v in kv.items() if k in PlantarPrior.__dataclass_fields__}
    sk = {k: v for k, v in kv.items() if k in FootbedSpec.__dataclass_fields__}
    wk = {k: v for k, v in kv.items() if k in Winkler.__dataclass_fields__}
    V, F = read_obj(a.mesh)
    fi = dev_foot_input(V * a.scale, F, "left")
    z = np.load(a.last, allow_pickle=False)
    lat = LastLattice(P=z["P"], tau=z["tau"], length=float(z["length"]), spacing=str(z.get("spacing", "uniform")))
    S = sample_foot(fi.V, fi.F, float(fi.targets().FL))
    cover = covered_mask(lat, UpperParams())
    dxr = tuple(float(v) for v in z["dx_range"]) if "dx_range" in z else (WrapSpec.dx_min, WrapSpec.dx_max)  # the seating range the cavity was designed for
    pl = best_placement(S, fi.V, lat, mask_fn=lambda X, S_: cover(X, S_), dx_range=dxr)
    prior, spec, win = PlantarPrior(**pk), FootbedSpec(**sk), Winkler(**wk)
    fp = build_footprint(lat, fi.V, fi.F, pl, prior)
    cop = centre_of_pressure(fp)
    print("footprint cells", len(fp.cells), "area cm2 %.0f" % (len(fp.cells) * fp.h**2 / 100), "CoP", [round(c, 1) for c in cop], flush=True)
    designs = {k: baseline_footbed(fp, k, spec) for k in ("flat", "conformal", "lower_bound")}
    designs.update({k + "+E": tune_uniform_modulus(fp, win, spec, designs[k]) for k in ("flat", "conformal", "lower_bound")})
    designs["robust"] = design_footbed(fp, win, spec, verbose=True)
    print("z grid", np.round(designs["robust"].coef_b, 2).tolist(), "E grid", np.round(designs["robust"].coef_E, 2).tolist(), "tuned uniform E", {k: round(v.info["E"], 2) for k, v in designs.items() if "E" in v.info and k.endswith("+E")}, flush=True)
    held = fp.samples(200, seed=999)
    rows = {}
    for name, fb in designs.items():
        st = evaluate(fp, win, fb, held, cop)
        r = {"peak_mean": float(st["peak"].mean()), "peak_p90": float(np.percentile(st["peak"], 90)), "contact": float(st["contact"].mean()), "sink": float(st["sink"].mean()), "high_share": float(st["high"].mean()), "b_mean": float(fb.b.mean()), "b_max": float(fb.b.max()), "E_range": [float(fb.E.min()), float(fb.E.max())]}
        for sname, field_ in stress_fields(fp).items():
            s2 = evaluate(fp, win, fb, field_, cop)
            r[f"stress[{sname}]"] = {"peak": float(s2["peak"][0]), "contact": float(s2["contact"][0]), "sink": float(s2["sink"][0]), "high": float(s2["high"][0])}
        rows[name] = r
    for name, r in rows.items():
        print(f"{name:12s} peak {r['peak_mean']:6.1f} kPa (p90 {r['peak_p90']:6.1f})  contact {r['contact']:.2f}  sink {r['sink']:.1f} mm  >150kPa {r['high_share']:.3f}  b mean/max {r['b_mean']:.1f}/{r['b_max']:.1f}  E {r['E_range'][0]:.2f}-{r['E_range'][1]:.2f}")
        for k, v in r.items():
            if k.startswith("stress"):
                print(f"{'':12s}   {k:36s} peak {v['peak']:6.1f}  contact {v['contact']:.2f}  sink {v['sink']:.1f}  >150kPa {v['high']:.3f}")
    Path(a.out).write_text(json.dumps({"prior": vars(prior), "spec": vars(spec), "winkler": vars(win), "cop": cop, "rows": rows, "z_grid": designs["robust"].coef_b.tolist(), "E_grid": designs["robust"].coef_E.tolist(), "info": designs["robust"].info}, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(Path(a.out).with_suffix(".npz"), x=fp.x, y=fp.y, mask=fp.mask, floor=fp.floor, p_fit=fp.p_fit, mu=fp.mu, sigma=fp.sigma, cells=fp.cells, **{f"b_{k}": v.b for k, v in designs.items()}, **{f"E_{k}": v.E for k, v in designs.items()})


if __name__ == "__main__":
    main()
