#!/usr/bin/env python3
"""Is the pressing risk the wrap design predicts the pressing risk it gets?  (calibration of the surface chance constraint)

The design asks, at every covered sample of the foot, for room c ≥ −κ + z·σ on the *observed* foot, so that with a normal error of σ the
true foot presses beyond the wall's give κ with probability ≤ ε.  This script runs the design as ``wrap_eval.py`` does (same observed
foot, same seed) and, for the finished cavity, compares

* predicted risk   p_i = Φ(−(κ_i + c_obs,i) / σ_i)       (what the pipeline can say before printing, from the observed foot and the σ it assumed)
* realised event   e_i = 1[c_true,i < −κ_i]               (the true scan against the same cavity at its own best seat)
* standardised miss z_i = (c_true,i − c_obs,i) / σ_i      (is the assumed σ the size of the error that happens?)

over the samples covered by the upper (and by both seats), area weighted, for the wrap cavity and for the graded base last.  Per-foot numbers go
to ``--out`` (the shared project folder), not into the repository; the printed summary is the 13-foot mean.

Usage: python scripts/wrap_risk_check.py [--feet all] [--noise 1.5] [--seed 1] [--out DIR] [--tag NAME] [--workers 4] [--set sigma_scale=2.0 ...]
The error here is the simulated one of ``foot_noise.perturb_foot``: with real reconstructions the same numbers come from (mesh, scan) pairs
(``--noise`` then plays no part), which is what replaces the development σ of ``WrapSpec`` by measured ones.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import demo_milestone3 as D  # noqa: E402
import wrap_eval as W  # noqa: E402
from shoe_cavity.cavity import CavityCase  # noqa: E402
from shoe_cavity.chance import ChanceConfig, Posterior  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot, seat_range  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask, design_wrap, section_girth  # noqa: E402

BINS = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0 + 1e-9)


def room(lat, S, V, cover, spec, proj_cache=None):
    """(c, n, mask) of the foot's samples against the cavity at the foot's own best seat."""
    pr = Projector(lat)
    pl = best_placement(S, V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=(spec.dx_min, spec.dx_max))
    X = pl.apply(S.X)
    c, n = pr.query(X)[:2]
    return c, n, cover(X, S)


def summarise(p, e, z, w, side, sides):
    w = w / w.sum()
    out = {"pred": float((w * p).sum()), "real": float((w * e).sum()), "p_max": float(p.max()), "p_q99": float(np.quantile(p, 0.99)),
           "z_mean": float((w * z).sum()), "z_rms": float(np.sqrt((w * z**2).sum())), "z_below_2.33": float((w * (z < -norm.ppf(0.99))).sum()), "n": len(p), "bins": []}
    for lo, hi in pairwise(BINS):
        mk = (p >= lo) & (p < hi)
        if mk.any():
            ww = w[mk] / w[mk].sum()
            out["bins"].append({"lo": lo, "hi": min(hi, 1.0), "share": float(w[mk].sum()), "pred": float((ww * p[mk]).sum()), "real": float((ww * e[mk]).sum())})
    out["by_side"] = {}
    for k, name in enumerate(sides):
        mk = side == k
        if mk.sum() >= 5:
            ww = w[mk] / w[mk].sum()
            out["by_side"][name] = {"share": float(w[mk].sum()), "pred": float((ww * p[mk]).sum()), "real": float((ww * e[mk]).sum()),
                                    "z_mean": float((ww * z[mk]).sum()), "z_rms": float(np.sqrt((ww * z[mk] ** 2).sum()))}
    return out


def job(args):
    name, noise, seed, spec_kw, design_kw, hc, hpx, tol = args
    t0 = time.time()
    try:
        rng = np.random.default_rng(seed * 1000 + int(name))  # the stream wrap_eval.run_job uses: same observed foot
        cfg = D.make_config({"ground": "contact"})
        if hc is not None:
            cfg.bands.heel_clearance = hc
        if hpx is not None:
            cfg.bands.heel_point_x = hpx
        base_lat = D.load_base_last("gb")
        lo, hi = seat_range(cfg.bands, tol)
        spec = WrapSpec(**{"dx_min": lo, "dx_max": hi, **spec_kw})
        truth, obs = W.observed_foot("f3d_" + name, rng, noise)
        post = Posterior.from_uncertainty(obs.uncertainty, obs.measured())
        case = CavityCase(obs.targets(), post, base_lat, cfg, ChanceConfig(n_design_dim=cfg.ffd.n_var))
        size = case.size_for("gauss")
        prep = case.prepared(size.n_size)
        up = UpperParams()
        graded = prep.grade.lattice
        cover = covered_mask(graded, up)
        FL_true = float(truth.targets().FL)
        S_true = sample_foot(truth.V, truth.F, FL_true)
        S_obs = S_true.resample(obs.V, obs.F)
        wd = design_wrap(graded, prep.ffd, S_obs, obs.V, spec, cover, upper=up, **design_kw)
        sig = spec.sigma(S_obs)
        out = {"foot": name, "noise": noise, "n_size": float(size.n_size), "spec": spec_kw, "methods": {}}
        for label, lat in (("wrap", wd.lattice), ("graded", graded)):
            kap = spec.kappa(S_obs, graded.P[:, 0, 0], section_girth(lat, graded.P[:, 0, 0]))
            c_o, n_o, m_o = room(lat, S_obs, obs.V, cover, spec)
            c_t, _, m_t = room(lat, S_true, truth.V, cover, spec)
            m = m_o & m_t & (np.abs(n_o[:, 0]) < 0.7)  # the faces the design can move (x is locked at the tip and the back)
            p = norm.cdf(-(kap[m] + c_o[m]) / sig[m])
            e = (c_t[m] < -kap[m]).astype(float)
            z = (c_t[m] - c_o[m]) / sig[m]
            out["methods"][label] = summarise(p, e, z, S_true.area[m], S_true.side[m], list(W.SIDES))
        out["runtime_s"] = time.time() - t0
        return name, out
    except Exception:  # noqa: BLE001
        import traceback

        return name, {"error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feet", default="all")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="wrap_risk_out")
    ap.add_argument("--tag", default="risk")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heel-clearance", type=float, default=None)
    ap.add_argument("--heel-point-x", type=float, default=None)
    ap.add_argument("--dx-tol", type=float, default=1.5)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kv = dict(s.split("=", 1) for s in a.set)
    spec_kw = {k: W.cast(v) for k, v in kv.items() if k in W.SPEC_KEYS}
    design_kw = {k: W.cast(v) for k, v in kv.items() if k in W.DESIGN_KEYS}
    unknown = set(kv) - W.SPEC_KEYS - W.DESIGN_KEYS
    if unknown:
        raise SystemExit(f"unknown --set keys: {sorted(unknown)}")
    feet = list(W.ALL_FEET) if a.feet == "all" else [f for f in a.feet.split(",") if f]
    jobs = [(f, a.noise, a.seed, spec_kw, design_kw, a.heel_clearance, a.heel_point_x, a.dx_tol) for f in feet]
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, r in ex.map(job, jobs):
            res[name] = r
            if "error" in r:
                print(name, "FAILED\n", r["error"], flush=True)
                continue
            print(name, f"({r['runtime_s']:.0f}s)", " | ".join(f"{k}: pred {v['pred']:.3f} real {v['real']:.3f} z {v['z_mean']:+.2f}±{v['z_rms']:.2f}" for k, v in r["methods"].items()), flush=True)
    (out_dir / f"{a.tag}.json").write_text(json.dumps({"args": vars(a), "feet": res}, indent=1, default=float), encoding="utf-8")
    ok = [r for r in res.values() if "error" not in r]
    for label in ("wrap", "graded"):
        for key in ("pred", "real", "z_mean", "z_rms", "z_below_2.33", "p_max"):
            v = np.array([r["methods"][label][key] for r in ok])
            print(f"  {label:7s} {key:13s} mean {v.mean():+.3f}  median {np.median(v):+.3f}  max {v.max():+.3f}")


if __name__ == "__main__":
    main()
