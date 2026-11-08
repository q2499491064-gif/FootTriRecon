#!/usr/bin/env python3
"""Surface wrap of the cavity on the Foot3D feet: the project's scalar design (``chance.py``, Gaussian tier) against the
wrap design (``wrap_design.py``), both given the same *observed* foot (the Foot3D scan perturbed by a simulated reconstruction
error, ``foot_noise.py``) and both judged against the *true* scan.

Foot3D Multiview scans are development input (private data repository, internal use only): per-foot numbers go to ``--out``
(the shared project folder), not into the repository. The sole is open in these scans, so the covered part of the surface
is the dorsum, the sides, the heel and the toes above the sole (``wrap.sample_foot``) and, of those, what the upper covers.

Usage: python scripts/wrap_eval.py [--feet 0045,0038] [--noise 1.5] [--seed 1] [--out DIR] [--workers 4] [--tag NAME]
       [--set key=value ...]      (WrapSpec / design_wrap overrides, e.g. --set lam_r=0.1 --set sigma_scale=1.5)

Heel shape error of the observed foot (decision thread 2026-10-23, V3′ fits have the heel too far forward and too narrow): ``--heel-bias LOW,MID,HW[,FADE_FROM,FADE_TO]``
adds ``foot_noise.heel_shape_bias`` (lower heel cut short LOW mm, middle heel moved MID mm, heel width lost HW mm) after the random error, so a run is
paired with the run without it (same noise draw). ``--design alt_hw`` / ``alt`` give the scalar design the alternative preset with the heel width on
its tight side / reported only; ``--hw-mode b4[:OFFSET]`` takes the heel width from the population regression on the observed FL (declared OFFSET mm
too narrow) and ``--sigma-hw`` sets its σ. ``summarize_heel_bias.py`` tabulates the paired differences.

Forefoot (forefoot interface, "D"): ``--forefoot-d SIGMA_MESH[,SIGMA_PHOTO]`` corrects the observed foot's forefoot towards a simulated top-view photo outline with
``forefoot_warp.warp_forefoot`` before the foot is measured (the outline is the true foot's orthographic envelope, ``plan_envelope``, plus a smooth radial error of
SIGMA_PHOTO mm, default 0.75, drawn from a stream of its own so that runs with and without it share the observed foot); ``--toe-weight W`` sets the FFD weight of
the toe planes (``FFDConfig.toe_weight``, 25 by default), and the run records what the warp did (``forefoot_d_info``).
"""
from __future__ import annotations

import argparse
import dataclasses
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
from shoe_cavity.chance import ChanceConfig  # noqa: E402
from shoe_cavity.contract import dev_foot_input  # noqa: E402
from shoe_cavity.foot_noise import heel_shape_bias, perturb_foot, toe_shape_bias  # noqa: E402
from shoe_cavity.forefoot_warp import plan_envelope, warp_forefoot  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.last_metrics import allowances, evaluate_last, lattice_style, style_vector  # noqa: E402
from shoe_cavity.wrap import SIDES, Placement, Projector, heel_point_x, sample_foot, seat_range, wrap_metrics  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask, design_wrap  # noqa: E402
from shoe_cavity.cavity import CavityCase  # noqa: E402
from shoe_cavity.chance import Posterior  # noqa: E402

HW_REG = (23.15, 0.151)  # population regression of the heel width on the foot length (HW = a + b·FL, scripts/alt_width_slack.py), σ 4.16 mm
DEV_FEET = ("0045", "0038", "0043")
ALL_FEET = ("0035", "0036", "0037", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045", "0046", "0048")
SPEC_KEYS = set(WrapSpec.__dataclass_fields__)
DESIGN_KEYS = {"n_rounds", "r_max", "step", "lam_d", "lam_r", "lam_r0", "lock_bottom", "lock_margin", "use_ffd", "heel_fallback"}


def _heel_bias(text: str) -> dict | None:
    """'low,mid,hw[,fade_from,fade_to]' → keyword arguments of ``heel_shape_bias``."""
    if not text:
        return None
    v = [float(t) for t in text.split(",")]
    kw = dict(zip(("low_mm", "mid_mm", "hw_mm"), v[:3]))
    if len(v) > 3:
        kw["hw_fade"] = tuple(v[3:5])
    return kw


def _toe_bias(text: str) -> dict | None:
    """'shear_deg[,tip_mm]' → keyword arguments of ``toe_shape_bias``."""
    if not text:
        return None
    v = [float(t) for t in text.split(",")]
    return dict(zip(("shear_deg", "tip_mm"), v[:2]))


def _forefoot_d(text: str) -> dict | None:
    """'sigma_mesh[,sigma_photo]' → {'sigma_mesh': .., 'sigma_photo': ..} (σ of the mesh forefoot outline against the scan, σ of the photo outline; mm)."""
    if not text:
        return None
    v = [float(t) for t in text.split(",")]
    return {"sigma_mesh": v[0], "sigma_photo": v[1] if len(v) > 1 else 0.75}


D_INFO: dict = {}  # foot name → what the forefoot warp did in this process (WarpInfo as dict), read by run_job right after observed_foot


def photo_outline(V: np.ndarray, F: np.ndarray, FL: float, sigma_photo: float, name: str, u_from: float = 0.55, n_theta: int = 181, corr_mm: float = 6.0) -> np.ndarray:
    """A simulated top-view photo outline of the forefoot of the true foot: the orthographic envelope about the mid-section centre at x = ``u_from``·FL (medial → toe →
    lateral, the layout ``warp_forefoot`` takes) plus a radial error of RMS ``sigma_photo`` correlated over ``corr_mm`` along the arc. The error comes from a stream
    seeded by the foot name alone, so the same foot has the same photo error in every run."""
    sec = np.abs(V[:, 0] - u_from * FL) < 2.0
    c = np.array([u_from * FL, 0.5 * (V[sec, 1].min() + V[sec, 1].max())])
    for _ in range(2):  # the centre ``warp_forefoot`` uses is the mean of the outline's end points: iterate to the one the outline is drawn about
        xy = plan_envelope(V, F, c, n_theta)
        c = np.array([u_from * FL, 0.5 * (xy[0, 1] + xy[-1, 1])])
    xy = plan_envelope(V, F, c, n_theta)
    r = np.hypot(*(xy - c).T)
    step = float(np.mean(r)) * np.pi / (n_theta - 1)  # mm along the arc per sample
    k = max(1, round(corr_mm / step))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    e = np.convolve(np.pad(np.random.default_rng(7919 * int(name.split("_")[-1]) + 17).standard_normal(n_theta), 3 * k, mode="edge"), ker, mode="valid")
    e *= sigma_photo / e.std()
    return c + (xy - c) * ((r + e) / r)[:, None]


def _sigma(text: str) -> dict | None:
    """'BG=7.05,IG_GB=11.0' → {'BG': 7.05, 'IG_GB': 11.0}."""
    if not text:
        return None
    out = {}
    for t in text.split(","):
        k, v = t.split("=")
        out[k.strip()] = float(v)
    return out


def cast(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def observed_foot(name: str, rng: np.random.Generator, sigma: float, ground: str = "contact", heel_bias: dict | None = None, sigma_in: dict | None = None, toe_bias: dict | None = None, forefoot_d: dict | None = None, hold_scalars: bool = False):
    """(truth FootInput, observed FootInput): the observed foot is the truth perturbed in its canonical frame, then measured again
    from scratch (axis, floor and the spec-v2.4 quantities from the perturbed mesh). ``heel_bias`` (keys of ``heel_shape_bias``:
    low_mm, mid_mm, hw_mm) adds a systematic heel shape error after the random one, so a run with it is paired with the run without; ``toe_bias`` (keys of
    ``toe_shape_bias``: shear_deg, tip_mm) does the same for the toes. ``forefoot_d`` (sigma_mesh, sigma_photo) then pulls the forefoot of the perturbed mesh
    towards a simulated photo outline of the true foot (``photo_outline``, ``warp_forefoot``); what the warp did is left in ``D_INFO[name]``. With ``hold_scalars`` the
    measured quantities (FL, FW, girths, ..) and their uncertainty are those of the randomly perturbed foot, as if they came from the photos and not from the mesh, so
    that a shape error or a correction of the mesh does not also move the scalars the design is graded and sized from."""
    truth = D.load_foot(name, ground)
    FL, FW = float(truth.targets().FL), float(truth.targets().FW)
    Vp = perturb_foot(truth.V, truth.F, FL, FW, rng, sigma=sigma)
    V_random = Vp
    if heel_bias:
        Vp = heel_shape_bias(Vp, FL, **heel_bias)
    if toe_bias:
        Vp = toe_shape_bias(Vp, FL, **toe_bias)
    if forefoot_d:
        xy = photo_outline(truth.V, truth.F, FL, forefoot_d["sigma_photo"], name)
        Vp, winfo = warp_forefoot(Vp, truth.F, xy, forefoot_d["sigma_photo"], forefoot_d["sigma_mesh"], FL)
        D_INFO[name] = dataclasses.asdict(winfo)
    fi = _measured(Vp, truth.F, ground, sigma_in)
    if hold_scalars and Vp is not V_random:
        fs = _measured(V_random, truth.F, ground, sigma_in)
        fi.measure, fi.uncertainty = fs.measure, fs.uncertainty
    return truth, fi


def _measured(Vp: np.ndarray, F: np.ndarray, ground: str, sigma_in: dict | None):
    fi = dev_foot_input(Vp, F, "left", sigma=sigma_in)
    if ground == "contact":
        z_c = float(fi.features.qc["floor_offset"])
        fi = dev_foot_input(Vp - np.array([0.0, 0.0, z_c]), F, "left", sigma=sigma_in)
    return fi


def metrics_of(lat, S_true, V_true, cover, tg, truth, cfg, dx_range=(-1.0, 3.0)):
    """Wrap statistics against the true foot at the best placement, at the four placements 2 mm away from it (robustness to where the
    foot actually settles), the scalar allowances last − foot against the true foot and the style invariants."""
    pr = Projector(lat)
    pl = best_placement(S_true, V_true, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=dx_range)
    X = pl.apply(S_true.X)
    c = pr.query(X)[0]
    m = cover(X, S_true)
    out = wrap_metrics(c[m], S_true.subset(m), tg[m])
    out["placement"] = {"dx": float(-pl.heel_clearance), "dy": float(pl.dy), "yaw_deg": float(np.degrees(pl.yaw))}
    out["toe_room"] = float(lat.length - S_true.FL + pl.heel_clearance)  # last length − foot length − dx: the room in front of the longest toe
    out["pternion_behind_endpoint"] = float(heel_point_x(lat) + pl.heel_clearance)  # heel_point_x − dx: the GB 後容差 as seated (nominal: the heel clearance)
    shifted = []
    for sx, sy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
        p2 = dataclasses.replace(pl, heel_clearance=pl.heel_clearance - sx, dy=pl.dy + sy)
        X2 = p2.apply(S_true.X)
        c2 = pr.query(X2)[0]
        m2 = cover(X2, S_true)
        a = wrap_metrics(c2[m2], S_true.subset(m2), tg[m2])["all"]
        shifted.append({k: a[k] for k in ("beyond", "pressed", "loose", "pressure_mm")})
    out["shifted2mm"] = {k: float(np.mean([s[k] for s in shifted])) for k in shifted[0]}
    fp = truth.targets().foot_planes()
    q = evaluate_last(lat, fp, cfg)
    out["allowance"] = allowances(q, truth.targets(), cfg)
    st = style_vector(lattice_style(lat))
    out["style"] = {k: float(v) for k, v in st.items()}
    out["heel_detail"] = heel_detail(c[m], S_true.subset(m))
    return out


HEEL_Z_BANDS = ((0.0, 25.0), (25.0, 50.0), (50.0, 200.0))


def heel_detail(c: np.ndarray, samples) -> dict:
    """The heel cup in pieces: room ``c`` (mm) over the heel-zone samples of the true foot, by the side the surface faces (back, lateral,
    medial) and by height above the floor; pressed = c < −2 mm, loose = c > 8 mm, p5 / p50 of c, area share inside the heel zone."""
    heel = samples.zone == 0
    w = samples.area / max(samples.area[heel].sum(), 1e-9)
    z = samples.X[:, 2]
    groups = {"all": heel}
    for k, side in enumerate(SIDES):
        if side in ("back", "lateral", "medial"):
            groups[side] = heel & (samples.side == k)
    for lo, hi in HEEL_Z_BANDS:
        groups[f"z{lo:g}_{hi:g}"] = heel & (z >= lo) & (z < hi)
    out = {}
    for name, mk in groups.items():
        if mk.sum() < 5:
            out[name] = {"share": float(w[mk].sum())}
            continue
        ww = w[mk] / w[mk].sum()
        cc = c[mk]
        out[name] = {"share": float(w[mk].sum()), "pressed": float((ww * (cc < -2.0)).sum()), "loose": float((ww * (cc > 8.0)).sum()),
                     "mean": float((ww * cc).sum()), "p5": float(np.quantile(cc, 0.05)), "p50": float(np.quantile(cc, 0.5))}
    return out


def run_job(args):
    name, noise, seed, spec_kw, design_kw, methods, hc, hpx, tol, *extra = args
    opts = extra[0] if extra else {}
    heel_bias = opts.get("heel_bias")
    toe_bias = opts.get("toe_bias")
    forefoot_d = opts.get("forefoot_d")
    hold_scalars = bool(opts.get("hold_scalars"))
    hw_mode = opts.get("hw_mode", "mesh")
    t0 = time.time()
    try:
        rng = np.random.default_rng(seed * 1000 + int(name))
        design = opts.get("design") or ""
        ov = {"ground": "contact", **({"design": "alternative"} if design else {})}
        cfg = D.make_config(ov)
        if opts.get("toe_weight") is not None:
            cfg.ffd.toe_weight = float(opts["toe_weight"])
        if design:  # the heel-width row is set here whatever the preset says: alt_hw = designed on its tight side, alt = reported only (the v2 default)
            cfg.bands.report_only = ("heel_protrusion",) if design == "alt_hw" else ("heel_protrusion", "heel_width")
        if hc is not None:
            cfg.bands.heel_clearance = hc
        if hpx is not None:
            cfg.bands.heel_point_x = hpx
        base_lat = D.load_base_last("gb")
        lo, hi = seat_range(cfg.bands, tol)  # the foot seats at dx = −frame_offset (GB/T 3293-2017), the search may move it ±tol
        spec_kw = {"dx_min": lo, "dx_max": hi, **spec_kw}
        frame_info = {"frame_version": cfg.bands.frame_version, "heel_clearance": cfg.bands.heel_clearance, "heel_point_x": cfg.bands.heel_point_x, "frame_offset": cfg.bands.frame_offset,
                      "heel_point_x_base_last_45deg": heel_point_x(base_lat), "tol": tol, "dx_range": [spec_kw["dx_min"], spec_kw["dx_max"]]}
        ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
        sigma_in = {"HW": opts["sigma_hw"]} if opts.get("sigma_hw") else None
        if opts.get("sigma"):
            sigma_in = {**(sigma_in or {}), **opts["sigma"]}
        if hw_mode.startswith("b4"):  # HW = population regression on the observed FL, its mean error (offset) declared as a bias, σ from --sigma-hw
            sigma_in = {**(sigma_in or {}), "HW": opts.get("sigma_hw") or (opts.get("sigma") or {}).get("HW") or 4.2}  # keep the other --sigma entries (BG, IG_GB, ..)
        truth, obs = observed_foot("f3d_" + name, rng, noise, heel_bias=heel_bias, sigma_in=sigma_in, toe_bias=toe_bias, forefoot_d=forefoot_d, hold_scalars=hold_scalars)
        assert obs.V.shape == truth.V.shape
        hw_mesh = float(obs.measure["HW"])
        if hw_mode.startswith("b4"):
            off = float(hw_mode.split(":")[1]) if ":" in hw_mode else 3.6
            obs.measure["HW"] = HW_REG[0] + HW_REG[1] * float(obs.measure["FL"])
            k = list(obs.uncertainty.names).index("HW")
            obs.uncertainty.bias = np.array(obs.uncertainty.bias, float)
            obs.uncertainty.bias[k] = -off  # measured = true + bias: the regression is off mm too narrow, the posterior adds it back
        if opts.get("bg_offset") is not None:
            obs.measure["BG"] = float(truth.measured()["BG"]) + float(opts["bg_offset"])
        post = Posterior.from_uncertainty(obs.uncertainty, obs.measured())
        case = CavityCase(obs.targets(), post, base_lat, cfg, ch)
        FL_true = float(truth.targets().FL)
        size = case.size_for("gauss")
        prep = case.prepared(size.n_size)
        spec = WrapSpec(**spec_kw)
        up = UpperParams()
        cover = covered_mask(prep.grade.lattice, up)
        S_true = sample_foot(truth.V, truth.F, FL_true)
        S_obs = S_true.resample(obs.V, obs.F)
        tg = spec.target(S_true)
        qt, qo = truth.measured(), obs.measured()
        out = {"frame": frame_info, "foot": name, "heel_bias": heel_bias or {}, "toe_bias": toe_bias or {}, "forefoot_d": forefoot_d or {}, "hold_scalars": hold_scalars, "forefoot_d_info": D_INFO.get("f3d_" + name), "toe_weight": cfg.ffd.toe_weight,
               "hw_mode": hw_mode, "design": opts.get("design", "default"), "sigma_hw": opts.get("sigma_hw"), "sigma": opts.get("sigma"), "sigma_used": sigma_in, "bg_offset": opts.get("bg_offset"), "hw_mesh_minus_truth": hw_mesh - float(qt["HW"]),
               "obs_minus_truth": {k: float(qo[k] - qt[k]) for k in ("FL", "FW", "BG", "IG", "IH", "HW", "HPH") if k in qo and k in qt and np.isfinite(qo[k]) and np.isfinite(qt[k])}, "n_size": float(size.n_size), "L_last": float(prep.grade.lattice.length), "FL_true": FL_true, "noise": noise, "n_samples": len(S_true), "methods": {}}
        lats = {}
        if "graded" in methods:
            lats["graded"] = prep.grade.lattice
        if "scalar" in methods:
            lats["scalar"] = case.run("gauss", evaluate=False).design.lattice
        if "wrap" in methods:
            wd = design_wrap(prep.grade.lattice, prep.ffd, S_obs, obs.V, spec, cover, upper=up, **design_kw)
            lats["wrap"] = wd.lattice
            out["wrap_log"] = wd.log
            out["wrap_r_rms"] = float(np.sqrt((wd.r**2).mean()))
            out["wrap_r_max"] = float(np.abs(wd.r).max())
            out["wrap_d_max"] = float(np.abs(wd.d).max())
        for k, lat in lats.items():
            out["methods"][k] = metrics_of(lat, S_true, truth.V, cover, tg, truth, cfg, (spec.dx_min, spec.dx_max))
        np.savez_compressed(args_out(out, name, noise, seed, "lattices"), **{k: lat.P for k, lat in lats.items()}, tau=prep.grade.lattice.tau, length=prep.grade.lattice.length)
        out["runtime_s"] = time.time() - t0
        return name, out
    except Exception:  # noqa: BLE001
        import traceback

        return name, {"error": traceback.format_exc()}


OUT_DIR: Path = Path(".")


def args_out(out, name, noise, seed, kind):
    return OUT_DIR / f"{kind}_{name}_s{noise:g}_seed{seed}.npz"


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--feet", default=",".join(DEV_FEET))
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="wrap_eval_out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--methods", default="graded,scalar,wrap")
    ap.add_argument("--heel-clearance", type=float, default=None, help="後容差 (mm); default the project's ShoeConfig value 5.5 for sex unknown (mean of GB/T 3293-2017 table 6, men 6.5 / women 4.5; the 5.5 itself traces to the T/CIDADS draft)")
    ap.add_argument("--heel-point-x", type=float, default=None, help="mm in front of the lattice origin (the rear pole) where the rear endpoint of the last bottom lies (config default 4.75: the 45° convention; 7.0 / 2.75 for the slopes 0.5 / 2; 0 = frame version 1, the origin taken as the heel point)")
    ap.add_argument("--dx-tol", type=float, default=1.5, help="the placement search may move the foot this far (mm) from the nominal seat along the last")
    ap.add_argument("--heel-bias", default="", help="systematic heel shape error of the observed foot, 'low_mm,mid_mm,hw_mm[,fade_from,fade_to]' (foot_noise.heel_shape_bias: lower heel cut short / middle heel moved / heel width lost, mm; fade_from / fade_to the fractions of FL where the narrowing starts to fade and is gone, default 0.24 and 0.36); default none")
    ap.add_argument("--forefoot-d", default="", help="correct the observed forefoot towards a simulated top-view photo outline, 'sigma_mesh[,sigma_photo]' mm (forefoot_warp.warp_forefoot; no default sigma_mesh: take it from the mesh-against-scan forefoot deviation)")
    ap.add_argument("--hold-scalars", action="store_true", help="the measured scalars (FL, FW, girths, ..) are those of the randomly perturbed foot, not re-measured from the biased / corrected mesh (they come from the photos in the pipeline)")
    ap.add_argument("--toe-weight", type=float, default=None, help="FFD weight of the toe planes (FFDConfig.toe_weight, default 25)")
    ap.add_argument("--toe-bias", default="", help="systematic toe error of the observed foot, 'shear_deg[,tip_mm]' (foot_noise.toe_shape_bias: the toe row turned towards +y / lateral by that angle, and moved forward by tip_mm); no default size, take it from the forefoot deviation of the reconstruction against the scan")
    ap.add_argument("--design", default="", choices=("", "alt", "alt_hw"), help="scalar design: '' the two-sided control; 'alt_hw' the alternative design with the heel width on its tight side (BG, IG_GB, HW; loose limits raised); 'alt' the same with the heel width reported only (the v2 default)")
    ap.add_argument("--hw-mode", default="mesh", help="where the scalar design gets the heel width: 'mesh' (measured on the observed mesh), 'b4[:offset]' (population regression on the observed FL, declared as offset mm too narrow, σ from --sigma-hw or 4.2)")
    ap.add_argument("--sigma", default="", help="σ (mm) of measured quantities for the scalar design, 'KEY=VAL[,KEY=VAL...]' with the keys of contract.ASSUMED_SIGMA (e.g. BG=7.05,IG_GB=11.0); the rest keeps the development table; --sigma-hw is a shortcut for HW")
    ap.add_argument("--bg-offset", type=float, default=None, help="the ball girth the scalar design is given is the true one plus this offset (mm) instead of the one measured on the observed mesh, declared unbiased: a girth estimate that is off by that much")
    ap.add_argument("--sigma-hw", type=float, default=0.0, help="σ(HW) in mm for the scalar design (default: the development table value 1.5; the contract's file value is 5.32)")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    OUT_DIR = Path(a.out) / a.tag
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kv = dict(s.split("=", 1) for s in a.set)
    spec_kw = {k: cast(v) for k, v in kv.items() if k in SPEC_KEYS}
    design_kw = {k: cast(v) for k, v in kv.items() if k in DESIGN_KEYS}
    unknown = set(kv) - SPEC_KEYS - DESIGN_KEYS
    if unknown:
        raise SystemExit(f"unknown --set keys: {sorted(unknown)}")
    feet = [f for f in a.feet.split(",") if f]
    if a.feet == "all":
        feet = list(ALL_FEET)
    methods = tuple(a.methods.split(","))
    heel_bias = _heel_bias(a.heel_bias)
    toe_bias = _toe_bias(a.toe_bias)
    jobs = [(f, a.noise, a.seed, spec_kw, design_kw, methods, a.heel_clearance, a.heel_point_x, a.dx_tol, {"heel_bias": heel_bias, "toe_bias": toe_bias, "forefoot_d": _forefoot_d(a.forefoot_d), "hold_scalars": a.hold_scalars, "toe_weight": a.toe_weight, "design": a.design, "hw_mode": a.hw_mode, "sigma_hw": a.sigma_hw, "sigma": _sigma(a.sigma), "bg_offset": a.bg_offset}) for f in feet]
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(str(OUT_DIR),)) as ex:
        for name, out in ex.map(run_job, jobs):
            res[name] = out
            if "error" in out:
                print(name, "FAILED\n", out["error"], flush=True)
                continue
            line = " | ".join(f"{k}: pressed {v['all']['pressed']:.3f} (±2mm {v['shifted2mm']['pressed']:.3f}) loose {v['all']['loose']:.3f} exc {v['all']['excess']:.3f} press {v['all']['pressure_mm']:.2f} trk {v['all']['track_rms']:.2f}" for k, v in out["methods"].items())
            print(f"{name} ({out['runtime_s']:.0f}s) {line}", flush=True)
    (OUT_DIR / f"result_s{a.noise:g}_seed{a.seed}.json").write_text(json.dumps({"args": vars(a), "spec": spec_kw, "design": design_kw, "feet": res}, indent=1, default=float), encoding="utf-8")
    ok = [r for r in res.values() if "error" not in r]
    for k in ok[0]["methods"] if ok else []:
        for key in ("beyond", "pressed", "loose", "excess", "pressure_mm", "track_rms"):
            v = np.array([r["methods"][k]["all"][key] for r in ok])
            print(f"  {k:8s} {key:12s} median {np.median(v):.3f}  mean {v.mean():.3f}  max {v.max():.3f}")


def _init(path):
    global OUT_DIR
    OUT_DIR = Path(path)


if __name__ == "__main__":
    main()
