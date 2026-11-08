#!/usr/bin/env python3
"""Milestone 3 demo: chance-constrained cavity design, baselines C1–C3, Monte-Carlo evaluation, σ sweep.

For four synthetic development feet (small / regular / large / wide, measured with the definitions of the part-1
size-algorithm spec v2.4 — ``foot_measure``; assumed measurement uncertainty σ(FL, FW, BG, IH) = 1.2 / 1.5 / 2.5 / 2.0 mm,
ρ = 0.5, σ(IG) = σ(IG_GB) = σ(BG), σ(HW) = σ(BW) = σ(FW), σ(TH) = σ(BH) = σ(HPH) = σ(IH), plus the common ground-height
term σ_ground = 0.5 mm × the spec 6.4 coefficients), with the allowance bands of GB/T 3293-2017 (``config.py``; the last is
measured in the foot's own planes, absolute registration x_last = x_foot − heel clearance) and the manufacturing
tolerance of the last (±0.5 mm length, ±1.0 mm ball girth, uniform) the script

1. lets every tier choose its own size (the toe-allowance chance constraint is a limit on the discrete last length),
   grades the base last (default: the GB-aligned Open Run, ``base_last``), and linearises the quantities in the FFD
   variables (``cavity.CavityCase``; default: cubic B-spline along the length with 11 control planes, 75 variables);
2. designs the cavity with C1 (deterministic push), C2 (fixed allowance offset), C3 (±2σ dilate/erode), the three
   chance-constrained tiers (Gaussian, distribution-free/Cantelli, scenario/Campi–Garatti) and the Gaussian tier with
   Bonferroni-split ε. Constrained rows: BW, BG, IG_GB, HW (and the length through the size); the heel protrusion is
   reported (decision thread 2026-10-16);
3. evaluates every design on 10 000 Monte-Carlo true feet (Gaussian and Student-t(5) with the same covariance):
   per-quantity tight/loose violation rates, joint rates, reached probability levels, deformation size, variables at
   their bound, style-invariant leakage;
4. repeats 1–3 as variants (``RUNS``): the unreshaped Open Run template (with the instep girth constrained, and with it
   only reported = the previous default), the GB-aligned base with the instep girth only reported, and the first-version
   global Bernstein FFD basis on the GB-aligned base;
5. sweeps the measurement σ (× 0.1 … 1.5) on the main run → violation rate versus σ ("required measurement
   accuracy"), and computes σ_req = (hi − lo) / (z_t + z_l) per quantity.

Writes docs/M3_results.json and docs/figs/m3_*.png. CPU, 4 cores.   Usage: python scripts/demo_milestone3.py [--figs-only]
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shoe_cavity.base_last import load_base_last  # noqa: E402
from shoe_cavity.cavity import ALL_METHODS, CavityCase, CaseResult  # noqa: E402
from shoe_cavity.chance import ChanceConfig, Posterior, kappa_dr, required_sigma, scenario_sample_size, z_gauss  # noqa: E402
from shoe_cavity.config import ALTERNATIVE_SLACK, Band, ShoeConfig, widen_loose_limits  # noqa: E402
from shoe_cavity.contract import FootInput, dev_foot_input  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402
from shoe_cavity.foot_dev import SyntheticFootParams, synthetic_foot  # noqa: E402
from shoe_cavity.last_metrics import LatticeGeometry, paired_x  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402
from shoe_cavity.openrun import OPENRUN_ATTRIBUTION  # noqa: E402
from shoe_cavity.sections import outer_loop_yz  # noqa: E402

FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
FEET = {
    "small": SyntheticFootParams(FL=245.0, FW=92.0, IH=66.0),
    "regular": SyntheticFootParams(FL=258.0, FW=98.0, IH=70.0),
    "large": SyntheticFootParams(FL=270.0, FW=104.0, IH=74.0),
    "wide": SyntheticFootParams(FL=265.0, FW=108.0, IH=72.0),
}
SCALES = (1.5, 1.0, 0.75, 0.5, 0.25, 0.1)  # σ multipliers of the sweep (descending: warm start)
METHOD_COLOURS = {"c1": "0.55", "c2": "C1", "c3": "C3", "gauss": "C0", "dr": "C4", "scenario": "C2", "gauss_joint": "C9"}
METHOD_LABELS = {"c1": "C1 push", "c2": "C2 offset", "c3": "C3 ±2σ", "gauss": "Gaussian", "dr": "dist.-free", "scenario": "scenario", "gauss_joint": "Gaussian+Bonf."}
FOOT3D_ROOT = Path(os.environ.get("FOOT3D_ROOT", "/home/user/foottrirecon-data/Foot3D/Multiview"))


def f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def load_foot(name: str, ground: str = "scene") -> FootInput:
    """Development foot input (measured with the spec-v2.4 definitions, assumed uncertainty): a synthetic development
    foot (built in the canonical frame, axis = +x: it has no toes), or ``f3d_<case>`` = a Foot3D scan (not in the
    repository; private data repository, internal use only; metres → mm, taken as a left foot, axis iterated from the
    second toe). ``ground="contact"``: the scan is lowered by its own plantar contact height before the measurement, so
    that heights and girths are taken against the foot's own sole (the Foot3D scene floor z = 0 lies about 4.5 mm below
    the soles); ``"scene"`` measures against the scene floor as given (the spec's convention)."""
    if name in FEET:
        V, F = synthetic_foot(FEET[name])
        return dev_foot_input(V, F, "left", axis="given")
    if name.startswith("f3d_"):
        V, F = read_obj(FOOT3D_ROOT / name[4:] / "mesh.obj")
        V = V * 1000.0
        fi = dev_foot_input(V, F, "left")
        if ground == "contact":
            z_c = float(fi.features.qc["floor_offset"])
            fi = dev_foot_input(V - np.array([0.0, 0.0, z_c]), F, "left")
        return fi
    raise KeyError(name)


def build_case(foot_name: str, cfg: ShoeConfig, ch: ChanceConfig, ground: str = "scene", base_name: str = "gb"):
    base = load_base_last(base_name)
    fi = load_foot(foot_name, ground)
    post = Posterior.from_uncertainty(fi.uncertainty, fi.measured())
    return fi.V, fi.F, CavityCase(fi.targets(), post, base, cfg, ch)


def summarize(res: CaseResult) -> dict:
    """JSON-ready record of one design."""
    d, prep, sz = res.design, res.prepared, res.size
    tab = prep.table
    lim = d.limits
    return {
        "size": {
            "n_size": float(sz.n_size), "L_last": float(sz.L_last), "toe_allowance": float(sz.allowance), "status": sz.status,
            "L_lo": f(sz.L_lo), "L_hi": f(sz.L_hi), "levels": sz.levels, "candidates": [[float(a), float(b)] for a, b in sz.candidates],
        },
        "allowance": {n: float(v) for n, v in res.allowances().items()},
        "graded_allowance": {n: float(prep.grade.quantities[n] - tab.foot[k]) for k, n in enumerate(tab.names)},
        "graded_instep_minus_ball_girth": float(prep.grade.quantities["instep_girth"] - prep.grade.quantities["ball_girth"]),
        "foot_instep_minus_ball_girth": float(prep.table.foot[prep.table.index("instep_girth")] - prep.table.foot[prep.table.index("ball_girth")]) if "instep_girth" in prep.table.names else None,
        "limits_minus_foot": {"g_lo": [f(x) for x in lim.g_lo - tab.foot], "g_hi": [f(x) for x in lim.g_hi - tab.foot]},
        "scenarios": lim.scenarios,
        "delta_tight_sigma": f(d.delta_tight),
        "delta_loose_sigma": f(d.delta_loose),
        "t_tight_sigma": [float(x) for x in d.t_tight],
        "t_loose_sigma": [float(x) for x in d.t_loose],
        "reached": d.reached,
        "deformation": d.deformation,
        "iterations": d.iterations,
        "relinearizations": d.n_relinearizations,
        "solver_status": d.solver_status,
        "defect_mm": d.defect,
        "converged": bool(d.converged),
        "residual_mm": float(d.residual_mm),
        "n_step_limited": int(d.n_step_limited),
        "diagnostics": res.diagnostics,
        "mc": res.mc,
        "d": [float(x) for x in d.d],
    }


def sweep_foot(case: CavityCase, post: Posterior, ch: ChanceConfig):
    """σ sweep of one foot: every tier re-chooses its size and is re-solved at every σ (C1/C2 designs do not depend
    on σ, only their rates move); Monte-Carlo with Gaussian true feet."""
    out = {m: {} for m in ALL_METHODS}
    for m in ALL_METHODS:
        warm: dict = {}
        for s in SCALES:
            ps = post.scaled(s)
            r = case.run(m, post=ps, warm=warm, evaluate=False)
            case.evaluate(r, ps, kinds=("gauss",), seed=777)
            mc = r.mc["gauss"]
            out[m][str(s)] = {
                "any_tight": mc["any_tight"], "any_loose": mc["any_loose"], "any": mc["any"],
                "any_tight_with_toe": mc["any_tight_with_toe"], "any_loose_with_toe": mc["any_loose_with_toe"], "any_with_toe": mc["any_with_toe"],
                "per_quantity": {q: {"tight": v["tight"], "loose": v["loose"]} for q, v in mc["per_quantity"].items()},
                "toe": mc["toe"], "n_size": float(r.size.n_size), "size_status": r.size.status,
                "delta_tight_sigma": f(r.design.delta_tight), "delta_loose_sigma": f(r.design.delta_loose),
                "n_at_bound": r.design.deformation["n_at_bound"], "surface_max_mm": r.design.deformation["surface_max_mm"],
            }
    return out


def run_job(args):
    """One job ``(foot, tag, with_sweep, overrides[, methods])``; ``overrides`` may hold pairing, d_max, report_only,
    length_basis, n_length, ground, girth_slack / loose_slack ({row: mm}, widen the loose limit of the named rows: ball_girth / instep_girth, resp. any row such as heel_width / ball_width; girth_slack_centre "kept" (default) / "moves": the centring target). An exception is returned as ``{"error": ...}`` so that the other jobs survive."""
    foot_name, tag, with_sweep, ov, *rest = args
    try:
        return _run_job(foot_name, tag, with_sweep, ov, tuple(rest[0]) if rest else ALL_METHODS)
    except Exception:  # noqa: BLE001
        import traceback

        print(f"  FAILED {foot_name} {tag}\n{traceback.format_exc()}", flush=True)
        return (foot_name, tag), {"error": traceback.format_exc()}


def make_config(ov: dict) -> ShoeConfig:
    cfg = ShoeConfig()
    cfg.section_pairing = ov.get("pairing", cfg.section_pairing)
    cfg.ffd.d_max = ov.get("d_max", cfg.ffd.d_max)
    cfg.ffd.length_basis = ov.get("length_basis", cfg.ffd.length_basis)
    cfg.ffd.n_length = ov.get("n_length", cfg.ffd.n_length)
    if "report_only" in ov:
        cfg.bands.report_only = tuple(ov["report_only"])
    if "ih_floor" in ov:  # the instep-height floor (tight side only) of last − foot: a number, or None to report the height only
        cfg.bands.instep_height = None if ov["ih_floor"] is None else Band(float(ov["ih_floor"]), None, "instep-height floor")
    # alternative design: the loose limit of a row = band upper limit + the adjustment that laces and upper elasticity absorb (a girth row; a placeholder
    # until it is measured) or that is simply tolerated (a width row). ``design: "alternative"`` is the preset of the connected parts
    # (``ShoeConfig.alternative()``, the heel width reported only; ``"alternative_hw"`` keeps it on its tight side); ``loose_slack`` / ``girth_slack`` name rows and mm. The centring target stays the ORIGINAL band centre
    # (``girth_slack_centre: "moves"``: the centre of the widened band, as if the band were edited)
    alt = ov.get("design") in ("alternative", "alternative_hw")  # "alternative_hw": the earlier preset with the heel width on its tight side (ShoeConfig.alternative(heel_width="tight"))
    slack = {**(ALTERNATIVE_SLACK if alt else {}), **(ov.get("girth_slack") or {}), **(ov.get("loose_slack") or {})}
    widen_loose_limits(cfg.bands, slack, keep_centre=ov.get("girth_slack_centre", "kept") == "kept")
    if ov.get("design") == "alternative" and "report_only" not in ov:  # the connected default: the heel width is reported, not designed on
        cfg.bands.report_only = tuple(dict.fromkeys((*cfg.bands.report_only, "heel_width")))
    return cfg


def _run_job(foot_name, tag, with_sweep, ov, methods=ALL_METHODS):
    t0 = time.time()
    cfg = make_config(ov)
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)  # scenario sample size for the number of design variables
    _, _, case = build_case(foot_name, cfg, ch, ov.get("ground", "scene"), ov.get("base", "gb"))
    post, foot = case.post, case.foot
    tab = case.prepared().table
    warm: dict = {}
    res, runtimes = {}, {}
    for m in methods:
        t1 = time.time()
        r = case.run(m, warm=warm)
        res[m] = summarize(r)
        res[m]["runtime_s"] = time.time() - t1
    b = cfg.bands.toe
    sig_toe = float(post.std(["FL"])[0])
    tol_toe = float(ch.tolerance.get("toe_allowance", 0.0)) / sqrt(3.0)
    out = {
        "foot": {k: float(v) for k, v in foot.__dict__.items() if isinstance(v, (int, float))},
        "pairing": cfg.section_pairing,
        "d_max": cfg.ffd.d_max,
        "ffd": {"length_basis": cfg.ffd.length_basis, "n_length": cfg.ffd.n_length, "n_var": int(case.prepared().ffd.n_var)},
        "report_only": list(cfg.bands.report_only),
        "ground": ov.get("ground", "scene"),
        "base": ov.get("base", "gb"),
        "quantities": tab.names,
        "constrained": [bool(x) for x in tab.constrained],
        "loose_constrained": [bool(x) for x in tab.loose_constrained],
        "foot_values": [float(x) for x in tab.foot],
        "lo": [float(x) for x in tab.lo],
        "hi": [f(x) for x in tab.hi],
        "keys": list(tab.keys),
        "sigma": {n: float(s) for n, s in zip(tab.names, post.std(tab.keys))},
        "tolerance_sd": {n: float(s) for n, s in zip(tab.names, ch.tol_sd(tab.names))},
        "required_sigma_gauss": required_sigma(tab, ch),
        "required_sigma_dr": required_sigma(tab, ch, dr=True),
        "toe": {
            "lo": b.lo, "hi": b.hi, "sigma_FL": sig_toe, "tolerance_sd": tol_toe,
            "sigma_req_gauss": float(sqrt(max(((b.hi - b.lo) / (z_gauss(ch.eps_tight) + z_gauss(ch.eps_loose))) ** 2 - tol_toe**2, 0.0))),
            "sigma_req_dr": float(sqrt(max(((b.hi - b.lo) / (kappa_dr(ch.eps_tight) + kappa_dr(ch.eps_loose))) ** 2 - tol_toe**2, 0.0))),
            "template_length": float(case.base.length),
        },
        "designs": res,
    }
    if with_sweep:
        out["sweep"] = sweep_foot(case, post, ch)
    out["runtime_s"] = time.time() - t0
    print(f"  done {foot_name:8s} {tag:18s} sweep={with_sweep}  {out['runtime_s']:.0f} s", flush=True)
    return (foot_name, tag), out


# ---------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------


def fig_rates(R, key):
    feet = list(FEET)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    w = 0.8 / len(feet)
    panels = (
        ("any_tight_with_toe", "joint tight-side violation (constrained quantities + toe length)", 0.01),
        ("any_loose_with_toe", "joint loose-side violation", 0.10),
        ("n_at_bound", "design variables at their bound", None),
    )
    for ax, (what, title, line) in zip(axs, panels):
        for i, fn in enumerate(feet):
            d = R[key][fn]["designs"]
            if what == "n_at_bound":
                y = [d[m]["deformation"]["n_at_bound"] for m in ALL_METHODS]
            else:
                y = [d[m]["mc"]["gauss"][what] for m in ALL_METHODS]
            ax.bar(np.arange(len(ALL_METHODS)) + (i - 1.5) * w, y, w, label=fn)
        if line:
            ax.axhline(line, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(ALL_METHODS)))
        ax.set_xticklabels([METHOD_LABELS[m] for m in ALL_METHODS], fontsize=7, rotation=20)
        ax.set_title(title, fontsize=9)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"Nominal σ, {key}: Monte-Carlo (Gaussian true feet, n = 10 000) violation rates on four development feet", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "m3_rates_nominal.png", dpi=90)
    plt.close(fig)


def fig_per_quantity(R, key, foot="regular"):
    r = R[key][foot]
    qs = [(q, c, cl) for q, c, cl in zip(r["quantities"], r["constrained"], r["loose_constrained"]) if c]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    w = 0.8 / len(ALL_METHODS)
    for ax, side, line in zip(axs, ("tight", "loose"), (0.01, 0.10)):
        names = [q for q, c, cl in qs if side == "tight" or cl] + (["toe_allowance"])
        for i, m in enumerate(ALL_METHODS):
            pq = r["designs"][m]["mc"]["gauss"]["per_quantity"]
            y = [pq[q][side] if q != "toe_allowance" else r["designs"][m]["mc"]["gauss"]["toe"][side] for q in names]
            ax.bar(np.arange(len(names)) + (i - 3) * w, y, w, color=METHOD_COLOURS[m], label=METHOD_LABELS[m])
        ax.axhline(line, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        ax.set_title(f"{side}-side violation rate per quantity ({foot} foot, nominal σ)", fontsize=9)
        ax.set_ylim(0, 1)
    axs[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "m3_rates_per_quantity.png", dpi=90)
    plt.close(fig)


def fig_sweep(R, key):
    feet = list(FEET)
    fig, axs = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
    for j, fn in enumerate(feet):
        sw = R[key][fn]["sweep"]
        for i, (what, line, ttl) in enumerate((("any_tight_with_toe", 0.01, "joint tight-side violation"), ("any_loose_with_toe", 0.10, "joint loose-side violation"))):
            ax = axs[i, j]
            for m in ALL_METHODS:
                xs = sorted(float(s) for s in sw[m])
                ax.plot(xs, [sw[m][str(s)][what] for s in xs], "o-", color=METHOD_COLOURS[m], label=METHOD_LABELS[m], ms=4)
            ax.axhline(line, color="k", ls="--", lw=0.8)
            ax.set_title(f"{fn}: {ttl}", fontsize=9)
            if i == 1:
                ax.set_xlabel("measurement σ  ×  assumed (FL 1.2, FW/BW 1.5, BG/IG_GB 2.5, IH 2.0 mm; incl. ground term)")
            ax.set_ylim(-0.02, 1.02)
    axs[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Violation rate versus measurement σ (every tier re-sized and re-solved at every σ; C1/C2 do not depend on σ). Dashed: ε_tight = 1 %, ε_loose = 10 %", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "m3_sigma_sweep.png", dpi=90)
    plt.close(fig)


def fig_required_sigma(R, key):
    r = R[key]["regular"]
    names = list(r["required_sigma_gauss"]) + ["toe_allowance"]
    gs = [r["required_sigma_gauss"][n] for n in names[:-1]] + [r["toe"]["sigma_req_gauss"]]
    ds = [r["required_sigma_dr"][n] for n in names[:-1]] + [r["toe"]["sigma_req_dr"]]
    sg = [r["sigma"][n] for n in names[:-1]] + [r["toe"]["sigma_FL"]]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.27, gs, 0.27, color="C0", label="σ_req Gaussian = (hi − lo)/(z_t + z_l)")
    ax.bar(x, ds, 0.27, color="C4", label="σ_req distribution-free (κ)")
    ax.bar(x + 0.27, sg, 0.27, color="C3", label="assumed measurement σ")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("mm")
    ax.set_title("Required versus assumed measurement accuracy (manufacturing tolerance deducted): a two-sided band holds only where red ≤ blue", fontsize=9)
    ax.set_ylim(0, 3.4)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "m3_required_sigma.png", dpi=90)
    plt.close(fig)


def fig_sections(R, key, cfg):
    fn = "regular"
    V, F, case = build_case(fn, cfg, ChanceConfig(n_design_dim=cfg.ffd.n_var))
    foot = case.foot
    prep0 = case.prepared()
    geoms = {}
    for m in ("c2", "gauss", "scenario"):
        rec = R[key][fn]["designs"][m]
        prep = case.prepared(rec["size"]["n_size"])
        geoms[m] = (LatticeGeometry(prep.ffd.apply(np.array(rec["d"]))), prep.grade.lattice.length)
    g0 = LatticeGeometry(prep0.grade.lattice)
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.4))
    for ax, u in zip(axs, (0.16, 0.30, 0.50, 0.70, 0.90)):
        curves = {"foot (synthetic)": ("k", outer_loop_yz(V, F, u * foot.FL)), "graded last": ("0.5", g0.section(paired_x(u, foot.FL, prep0.grade.lattice.length, cfg)))}
        for m, (gm, L) in geoms.items():
            curves[METHOD_LABELS[m]] = (METHOD_COLOURS[m], gm.section(paired_x(u, foot.FL, L, cfg)))
        for lab, (col, yz) in curves.items():
            z = yz[:, 1]
            patch = yz[z <= z.min() + 3.0]
            sh = patch[:, 0].mean()
            ax.plot(np.r_[yz[:, 0] - sh, yz[0, 0] - sh], np.r_[z - z.min(), z[0] - z.min()], color=col, lw=2.2 if lab == "graded last" else 1.5, label=lab)
        ax.set_aspect("equal")
        ax.set_title(f"{100 * u:.0f} % of length", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Sections of the regular foot, the graded last and three designs (sole midline and sole level aligned; illustration)\n{OPENRUN_ATTRIBUTION}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "m3_sections.png", dpi=90)
    plt.close(fig)


def fig_instep_floor(R, cfg):
    """The regular foot's sections at the instep stations: the graded GB-aligned last and the Gaussian designs without / with
    the instep-height floor (sole midline and sole level aligned)."""
    fn = "regular"
    V, F, case = build_case(fn, cfg, ChanceConfig(n_design_dim=cfg.ffd.n_var))
    foot = case.foot
    prep0 = case.prepared()
    geoms = {}
    for tag, lab, col in (("no_ih_floor", "design, IH only reported", "C3"), ("main", "design with the IH floor", "C2")):
        rec = R[tag][fn]["designs"]["gauss"]
        prep = case.prepared(rec["size"]["n_size"])
        geoms[lab] = (col, LatticeGeometry(prep.ffd.apply(np.array(rec["d"]))), prep.grade.lattice.length)
    g0 = LatticeGeometry(prep0.grade.lattice)
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.0))
    for ax, u in zip(axs, (0.41, 0.50, 0.553, 0.70)):
        curves = {"foot (synthetic)": ("k", outer_loop_yz(V, F, u * foot.FL)), "graded GB-aligned last": ("0.5", g0.section(paired_x(u, foot.FL, prep0.grade.lattice.length, cfg)))}
        for lab, (col, gm, L) in geoms.items():
            curves[lab] = (col, gm.section(paired_x(u, foot.FL, L, cfg)))
        for lab, (col, yz) in curves.items():
            z = yz[:, 1]
            sh = yz[z <= z.min() + 3.0][:, 0].mean()
            ax.plot(np.r_[yz[:, 0] - sh, yz[0, 0] - sh], np.r_[z - z.min(), z[0] - z.min()], color=col, lw=2.2 if lab.startswith("graded") else 1.5, label=lab)
        ax.set_aspect("equal")
        ax.set_title(f"{100 * u:.1f} % of length", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Instep stations of the regular foot: without the instep-height floor the design flattens below the foot (illustration)\n{OPENRUN_ATTRIBUTION}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "m3_instep_floor.png", dpi=90)
    plt.close(fig)


def figures(R, cfg):
    key = "main"
    fig_rates(R, key)
    fig_per_quantity(R, key)
    fig_sweep(R, key)
    fig_required_sigma(R, key)
    fig_sections(R, key, cfg)
    if "no_ih_floor" in R:
        fig_instep_floor(R, cfg)


# run variants: tag → config overrides (see ``make_config``); "main" is the default configuration
RUNS = {
    "main": {},  # GB-aligned base last, cubic B-spline FFD (11 planes), rows BW, BG, IG_GB, HW constrained, instep-height floor −1 mm; HPH reported
    "no_ih_floor": {"ih_floor": None},  # main without the instep-height floor (the height is only reported)
    "ih_floor_0": {"ih_floor": 0.0},  # floor sensitivity: last − foot ≥ 0 mm (main is −1 mm)
    "ih_floor_m2": {"ih_floor": -2.0},  # floor sensitivity: last − foot ≥ −2 mm
    "openrun": {"base": "openrun", "ih_floor": None},  # the unreshaped Open Run template, same rows, no floor (what the pre-shaping buys)
    "openrun_report": {"base": "openrun", "report_only": ("instep_girth", "heel_protrusion"), "ih_floor": None},  # previous default (PR #20)
    "gb_report": {"report_only": ("instep_girth", "heel_protrusion"), "ih_floor": None},  # GB base, instep girth only reported, no floor
    "bernstein6": {"length_basis": "bernstein", "n_length": 6, "ih_floor": None},  # GB base, first-version global FFD basis, no floor
}


def main():
    if "--figs-only" in sys.argv:  # redraw the figures from docs/M3_results.json
        figures(json.loads((ROOT / "docs" / "M3_results.json").read_text(encoding="utf-8"))["runs"], ShoeConfig())
        return
    t0 = time.time()
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None  # run these tags and merge them into the stored result
    tags = {t: ov for t, ov in RUNS.items() if only is None or t in only}
    jobs = [(fn, tag, tag == "main", ov) for tag, ov in tags.items() for fn in FEET]  # σ sweep on the main run only
    print(f"{len(jobs)} jobs on 4 processes", flush=True)
    R: dict = {}
    failed = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (fn, tag), out in ex.map(run_job, jobs):
            R.setdefault(tag, {})[fn] = out
            if "error" in out:
                failed.append((fn, tag))
    cfg = ShoeConfig()
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    result = {
        "config": cfg.to_dict(),
        "chance": ch.__dict__,
        "scenario_N": scenario_sample_size(ch.n_design_dim, ch.eps_scenario, ch.beta),
        "scales": list(SCALES),
        "variants": {t: {k: (list(v) if isinstance(v, tuple) else v) for k, v in ov.items()} for t, ov in RUNS.items()},
        "runs": R,
    }
    if failed:
        (ROOT / "docs" / "M3_results_partial.json").write_text(json.dumps(with_environment(result), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        sys.exit(f"jobs failed: {failed} (partial results in docs/M3_results_partial.json)")
    if only is not None:  # merge into the stored result
        stored = json.loads((ROOT / "docs" / "M3_results.json").read_text(encoding="utf-8"))
        stored["runs"].update(R)
        stored["variants"].update(result["variants"])
        stored["runtime_s"] = stored.get("runtime_s", 0.0) + time.time() - t0
        result, R = stored, stored["runs"]
    figures(R, cfg)
    result.setdefault("runtime_s", time.time() - t0)
    (ROOT / "docs" / "M3_results.json").write_text(json.dumps(with_environment(result), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"done in {result['runtime_s']:.0f} s -> docs/M3_results.json, docs/figs/m3_*.png")


if __name__ == "__main__":
    main()
