#!/usr/bin/env python3
"""Closed-loop simulation on development feet (Foot3D Multiview 13, UQ 100, Ningbo 50): groups A / B / C / D around the scalar design, judged by the literature-based fit-risk proxy.

    python scripts/closed_loop_sim.py --out DIR [--feet 0035,0036,...] [--set foot3d,uq,ningbo] [--draws 3] [--mults 0,0.5,1,2,3] [--cal-draws 8] [--spec zone_error.json]
                                      [--workers 4] [--seed 1] [--hw-design] [--design two-sided|alternative] [--check-linearity] [--n-pred 4000] [--girth-model estimate|mesh] [--girth-rho 0.53] [--width-tight 1.25] [--world generator|measured] [--compromise on|off]

For every foot (taken as the TRUE foot) and every random draw of the reconstruction error (``zone_error``: zone-wise bias + fluctuation, one field scaled to every amplitude in
``--mults``, 0 = no error) the groups of ``closed_loop`` are made and judged against the true foot (``fit_risk``); each cavity also gets the pre-print risk report computed from
the reconstruction. ``--spec`` is the zone error file (``ZoneErrorSpec`` JSON); without it the development placeholder (1.5 mm fluctuation in every zone, no bias) is used.
Records go to ``DIR/records.jsonl`` (one line per foot, draw, amplitude; an interrupted run resumes), the error propagation to ``DIR/propagation.json``, the settings to
``DIR/config.json``. ``closed_loop_summary.py DIR`` makes the tables, the calibration check and the application tolerances τ.

Feet are named 0035 ... 0048 (Foot3D Multiview), uq<pid> (UQ, fBW; uq001 ... uq103, 100 feet) and nb01 ... nb50 (Ningbo); ``--set`` adds whole sets (``foot3d`` = the 13 default Foot3D feet), ``--feet`` single feet
(default without either: the 13 Foot3D feet). ``shoe_cavity.foot_sets`` reads the UQ and Ningbo scans (``UQ_FOOT_ROOT``, ``NINGBO_DIR``); every record carries ``set``.
Foot3D Multiview scans are development input (private data repository, internal use only); per-foot numbers stay in ``--out``, not in the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity import closed_loop as CL  # noqa: E402
from shoe_cavity import foot_sets as FS  # noqa: E402
from shoe_cavity.base_last import load_base_last  # noqa: E402
from shoe_cavity.chance import ChanceConfig  # noqa: E402
from shoe_cavity.fit_risk import FitCriterion  # noqa: E402
from shoe_cavity.zone_error import ZoneErrorSpec, zone_weights  # noqa: E402

ALL_FEET = ("0035", "0036", "0037", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045", "0046", "0048")
_C: dict = {}


def load_dev_foot(name):
    """True foot of a name of the simulation: Foot3D case (digits), ``uqNNN`` or ``nbNN`` (``foot_sets``), lowered to its own plantar contact height."""
    return D.load_foot("f3d_" + name, "contact") if FS.set_of(name) == "foot3d" else FS.load_foot(name, "contact")


def _setup(cfg_kw, spec_d, prop, mults, n_pred, girth_sd, girth_rho, width_tight, world=False, compromise=True):
    _C["cfg"] = CL.scalar_config(**cfg_kw)
    _C["ch"] = ChanceConfig(n_design_dim=_C["cfg"].ffd.n_var, compromise=compromise)
    _C["crit"] = criterion(width_tight)
    _C["spec"] = ZoneErrorSpec.from_dict(spec_d)
    _C["prop"], _C["mults"], _C["n_pred"], _C["girth_sd"], _C["girth_rho"], _C["world"] = prop, tuple(mults), n_pred, girth_sd, girth_rho, world
    _C["base"] = load_base_last("gb")
    _C["truth"], _C["fg"], _C["W"] = {}, {}, {}


def _foot(name):
    if name not in _C["truth"]:
        t = load_dev_foot(name)
        _C["truth"][name] = t
        _C["W"][name] = zone_weights(t.V, t.F, float(t.targets().FL))
        _C["fg"][name] = CL.foot_groups(t, _C["base"], _C["cfg"], _C["crit"], _C["ch"])
    return _C["truth"][name], _C["fg"][name], _C["W"][name]


def _init_cal(spec_d, seed, n_draws):
    _C["spec"], _C["seed"], _C["n_draws"] = ZoneErrorSpec.from_dict(spec_d), seed, n_draws


def _cal_job(a):
    ti, name, mult = a
    t = load_dev_foot(name)
    return CL.propagation_errors(t, ti, _C["spec"], _C["n_draws"], _C["seed"], mult)


def _bias_job(a):
    ti, name, mult = a
    t = load_dev_foot(name)
    return CL.propagation_errors(t, ti, CL.bias_only_spec(_C["spec"]), 1, _C["seed"], mult)


def _job(a):
    name, k, seed = a
    t0 = time.time()
    try:
        t, fg, W = _foot(name)
        recs = CL.simulate_draw(t, fg, _C["base"], _C["cfg"], _C["crit"], _C["spec"], _C["prop"], _C["mults"], [seed, 100 + FS.foot_seed(name), k], _C["ch"], _C["n_pred"], weights=W, girth_sd=_C["girth_sd"], girth_rho=_C["girth_rho"], world=_C["world"])
        for r in recs:
            r.update(foot=name, draw=k, set=FS.set_of(name))
        return name, k, recs, time.time() - t0, None
    except Exception:  # noqa: BLE001
        import traceback

        return name, k, [], time.time() - t0, traceback.format_exc()


def criterion(width_tight=None) -> FitCriterion:
    """The criterion; ``width_tight`` (mm) replaces the pressing threshold of the widths (default 1.25: half a width type; sensitivity runs 0.6 and 2.5)."""
    crit = FitCriterion()
    if width_tight is not None:
        crit.tight = {**crit.tight, **{q: float(width_tight) for q in ("ball_width", "heel_width", "mth_width")}}
        crit.sources = {**crit.sources, "tight widths": f"sensitivity run: {width_tight:g} mm"}
    return crit


def load_spec(path, sd):
    if not path:
        return ZoneErrorSpec.placeholder(sd)
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return ZoneErrorSpec.from_region_sigma(d) if "sigma_r" in d else ZoneErrorSpec.from_dict(d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--feet", default=None, help="single feet: Foot3D cases 0035 ..., uq001 ..., nb01 ... (default without --set: the 13 Foot3D feet)")
    ap.add_argument("--set", default=None, help="whole sets, comma list of foot3d (the 13 default Foot3D feet), uq (100), ningbo (50); added before --feet")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--mults", default="0,0.5,1,2,3")
    ap.add_argument("--cal-draws", type=int, default=8, help="reconstructions per foot for the error propagation (amplitude 1)")
    ap.add_argument("--spec", default=None, help="zone error file: region_sigma_r.json of the colour-map thread, or a ZoneErrorSpec JSON; default: development placeholder")
    ap.add_argument("--placeholder-sd", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hw-design", action="store_true", help="design the heel width on its tight side (default: reported only, the v2 preset)")
    ap.add_argument("--design", default="two-sided", choices=("two-sided", "alternative"), help="scalar design of B, C, D: two-sided = every band keeps both limits (decision thread 2026-10-26, the primary run); alternative = BG, IG_GB tight side only, loose limit raised by the slack (sensitivity run)")
    ap.add_argument("--bias", default="systematic", choices=("systematic", "total"), help="bias that C subtracts: systematic = what the zone biases alone produce (default); total = also the shift that the random fluctuation gives the extent measures (FL, FW)")
    ap.add_argument("--sd-scale", type=float, default=1.0, help="factor on the propagated sd / covariance (amplitude calibration against the real errors of the development feet; the bias is not scaled)")
    ap.add_argument("--check-linearity", action="store_true")
    ap.add_argument("--n-pred", type=int, default=4000)
    ap.add_argument("--girth-rho", type=float, default=CL.GIRTH_RHO, help="correlation of the BG and IG_GB estimates (default 0.53, deployed recipe; sensitivity runs 0 and 0.8)")
    ap.add_argument("--width-tight", type=float, default=None, help="pressing threshold of the widths in mm (default 1.25; sensitivity runs 0.6 and 2.5)")
    ap.add_argument("--girth-model", default="estimate", choices=("estimate", "mesh"), help="BG and IG_GB: calibrated part-1 estimates with σ 2.07 / 3.66 mm (decision thread 2026-10-26; the pipeline's channel) or read off the simulated mesh")
    ap.add_argument("--compromise", default="on", choices=("on", "off"), help="a row whose band cannot hold both chance constraints is designed to the least P(pressed) + P(loose) (default, the plan of the decision thread; "
                    "chance.py ChanceConfig.compromise); off = the earlier tight-first relaxation (sensitivity run)")
    ap.add_argument("--size-quantum", type=float, default=None, help="length quantum of the size decision of B, C and D (mm; default: the preset's half size of 5; 0 = continuous length of a custom print). The standard-size "
                    "controls A always use half sizes")
    ap.add_argument("--world", default="generator", choices=("generator", "measured"), help="error world of the simulated reconstructions: generator = the zone-error generator as it is (bias and fluctuation propagated); "
                    "measured = its design quantities moved to the measured bias, the person offsets and the fluctuation × k of the table (decision thread 2026-10-26; OUT/propagation.json must be a "
                    "measured table: scripts/closed_loop_measured_table.py, and --girth-model estimate)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feet = FS.resolve_feet(a.set, a.feet, ALL_FEET)
    mults = [float(m) for m in a.mults.split(",")]
    spec = load_spec(a.spec, a.placeholder_sd)
    cfg_kw = {"hw_design": a.hw_design, "alternative": a.design == "alternative", **({"size_quantum": a.size_quantum} if a.size_quantum is not None else {})}
    crit = criterion(a.width_tight)
    (out / "config.json").write_text(json.dumps({"args": vars(a), "criterion": crit.to_dict(), "zone_error": spec.to_dict(), "groups": CL.GROUP_NOTES, "cfg": cfg_kw}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    t_all = time.time()
    pp = out / "propagation.json"
    if pp.exists():
        prop = json.loads(pp.read_text())
        print(f"propagation: reuse {pp}", flush=True)
    else:
        cal = sorted({1.0, *[m for m in mults if m > 0]})
        print(f"propagation: {len(feet)} feet × {a.cal_draws} draws × amplitudes {cal}", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_cal, initargs=(spec.to_dict(), a.seed, a.cal_draws)) as ex:
            by_mult = {}
            for m in cal:
                E = np.vstack(list(ex.map(_cal_job, [(ti, f, m) for ti, f in enumerate(feet)])))
                by_mult[f"{m:g}"] = CL.propagation_from_errors(E, CL.PROP_NAMES, spec, m, a.seed, len(feet), a.cal_draws)
                if a.bias == "systematic":  # the bias C subtracts: what the zone biases alone produce (decision thread 2026-10-26); the propagated one stays as bias_total
                    sysb = np.nanmean(np.vstack(list(ex.map(_bias_job, [(ti, f, m) for ti, f in enumerate(feet)]))), axis=0)
                    by_mult[f"{m:g}"].update(bias_total=by_mult[f"{m:g}"]["bias"], bias=[float(x) for x in sysb])
                print(f"  amplitude {m:g}: bias", {n: round(b, 2) for n, b in zip(CL.PROP_NAMES, by_mult[f'{m:g}']['bias'])}, flush=True)
                print(f"               sd  ", {n: round(s, 2) for n, s in zip(CL.PROP_NAMES, by_mult[f'{m:g}']['sd'])}, flush=True)
        prop = {**by_mult["1"], "by_mult": {k: v for k, v in by_mult.items()}}
        if a.sd_scale != 1.0:
            prop = CL.scale_fluctuation(prop, a.sd_scale)
        pp.write_text(json.dumps(prop, indent=1), encoding="utf-8")
    if a.world == "measured":
        if "sd_offset" not in prop.get("by_mult", {}).get("1", prop) or a.girth_model != "estimate":
            sys.exit("--world measured needs a measured table as OUT/propagation.json (copy propagation_measured.json there) and --girth-model estimate")
    if a.check_linearity:
        truths = [load_dev_foot(f) for f in feet[:4]]
        (out / "linearity.json").write_text(json.dumps(CL.linearity_check(truths, spec, (1.0, 3.0), 4, a.seed + 50), indent=1), encoding="utf-8")
    rec_path = out / "records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["foot"], r["draw"]))
    jobs = [(f, k, a.seed) for f in feet for k in range(a.draws) if (f, k) not in done]
    print(f"jobs: {len(jobs)} ({len(done)} done)", flush=True)
    fh = open(rec_path, "a", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_setup, initargs=(cfg_kw, spec.to_dict(), prop, mults, a.n_pred, CL.GIRTH_SD_DECISION if a.girth_model == "estimate" else None, a.girth_rho, a.width_tight, a.world == "measured", a.compromise == "on")) as ex:
        for name, k, recs, dt, err in ex.map(_job, jobs):
            if err:
                print(f"  {name}/{k} FAILED\n{err[-1500:]}", flush=True)
                continue
            for r in recs:
                fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            print(f"  {name}/{k} {dt:.0f} s", flush=True)
    fh.close()
    print(f"done in {time.time() - t_all:.0f} s → {out}", flush=True)


if __name__ == "__main__":
    main()
