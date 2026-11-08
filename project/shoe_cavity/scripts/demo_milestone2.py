#!/usr/bin/env python3
"""Milestone 2 demo: size selection + grading + FFD refinement on development feet.

For four synthetic development feet (small / regular / large / wide) the script

1. selects the size and fit type, grades the Open Run lattice (allowances after grading),
2. builds the 40-variable FFD, linearises the banded quantities, and solves the *deterministic*
   centre-fit problem   min ½ dᵀHd + λ Σ ((g_k(d) − Q_k − c_k)/w_k)²,  |d| ≤ d_max
   with three re-linearisations (this is the deterministic core that the chance constraints of step 5
   will replace by probabilistic limits),
3. verifies the result with the nonlinear evaluation: allowances, style invariants, deformation size,
4. measures how well the linearisation predicts the nonlinear quantities as a function of |d|.

Writes docs/M2_results.json and docs/figs/m2_*.png. CPU, ≈ 3 min.   Usage: python scripts/demo_milestone2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import cvxpy as cp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shoe_cavity.config import ShoeConfig  # noqa: E402
from shoe_cavity.ffd import SectionFFD  # noqa: E402
from shoe_cavity.foot_dev import SyntheticFootParams, synthetic_foot  # noqa: E402
from shoe_cavity.foot_features import extract_features  # noqa: E402
from shoe_cavity.grading import grade  # noqa: E402
from shoe_cavity.last_metrics import FootTargets, LatticeGeometry, allowances, station_refs  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.linearize import QuantityTable, linearize, make_evaluator, style_leakage  # noqa: E402
from shoe_cavity.openrun import OPENRUN_ATTRIBUTION  # noqa: E402
from shoe_cavity.sections import outer_loop_yz  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
LAMBDA = 2000.0  # weight of the centre-fit term against the smoothness energy
FEET = {
    "small": SyntheticFootParams(FL=245.0, FW=92.0, IH=66.0),
    "regular": SyntheticFootParams(FL=258.0, FW=98.0, IH=70.0),
    "large": SyntheticFootParams(FL=270.0, FW=104.0, IH=74.0),
    "wide": SyntheticFootParams(FL=265.0, FW=108.0, IH=72.0),
}


def centre_fit(ffd, ev, tab, d0, n_rounds=3):
    """Deterministic QP with re-linearisation; returns d, per-round diagnostics."""
    d, log = d0.copy(), []
    target = tab.foot + tab.centre
    w = tab.hi - tab.lo
    for it in range(n_rounds):
        lin = linearize(ffd, ev, d, step=0.5)
        idx = [lin.names.index(n) for n in tab.names]
        G, g0 = lin.G[idx], lin.g0[idx]
        x = cp.Variable(ffd.n_var)
        pred = g0 + G @ (x - d)
        obj = 0.5 * cp.quad_form(x, cp.psd_wrap(ffd.H)) + LAMBDA * cp.sum_squares(cp.multiply(1.0 / w, pred - target))
        prob = cp.Problem(cp.Minimize(obj), [cp.abs(x) <= ffd.bounds])
        prob.solve(solver=cp.CLARABEL)
        d = np.asarray(x.value)
        q = ev(ffd.apply(d))
        log.append({"round": it + 1, "status": prob.status, "residual_to_centre_mm": [float(q[n] - tab.foot[k] - tab.centre[k]) for k, n in enumerate(tab.names)], "energy": ffd.energy(d)})
    return d, log


def allowance_table(q, foot, cfg):
    return {k: {"value": v["allowance"], "inside": bool(v["inside"])} for k, v in allowances(q, foot, cfg).items()}


def run_foot(name, params, base, cfg):
    t0 = time.time()
    V, F = synthetic_foot(params)
    feat = extract_features(V, F, axis="given")  # the synthetic foot is built in the canonical frame (it has no toes)
    foot = FootTargets.from_features(feat)
    g = grade(foot, base, cfg)
    ffd = SectionFFD(g.lattice, cfg.ffd)
    ev = make_evaluator(foot.FL, cfg)
    tab = QuantityTable.build(foot, cfg).select(("ball_width", "ball_girth", "instep_girth", "heel_width"))  # the milestone-2 centre fit
    d, log = centre_fit(ffd, ev, tab, np.zeros(ffd.n_var))
    q = ev(ffd.apply(d))
    after = allowance_table(q, foot, cfg)
    dP = ffd.delta_P(d)
    nrm = np.linalg.norm(dP, axis=-1)
    res = {
        "foot": {k: float(v) for k, v in foot.__dict__.items() if isinstance(v, (int, float, np.floating))},
        "size": {"n_size": g.choice.n_size, "L_last": g.choice.L_last, "type_shift_girth": g.choice.type_shift_girth, "scales": g.scales, "grade_iterations": g.solver["iterations"]},
        "allowances_after_grading": allowance_table(g.quantities, foot, cfg),
        "instep_girth_residual_vs_step_target": g.instep_girth_residual,
        "allowances_after_ffd": after,
        "rounds": log,
        "style_leakage_after_ffd": style_leakage(ffd, ev, d),
        "style_graded": g.style_after,
        "deformation": {"d_max_abs": float(np.abs(d).max()), "n_at_bound": int((np.abs(d) > 0.999 * ffd.bounds).sum()), "ctrl_point_rms_mm": float(np.sqrt((nrm**2).mean())), "ctrl_point_max_mm": float(nrm.max()), "energy": ffd.energy(d)},
        "runtime_s": time.time() - t0,
    }
    print(f"{name:10s} n={g.choice.n_size:+.0f} L={g.choice.L_last:.1f}  after grading {[round(v['value'], 2) for v in res['allowances_after_grading'].values()]}  after FFD {[round(v['value'], 2) for v in after.values()]}  |d|max {np.abs(d).max():.2f}  ({res['runtime_s']:.0f} s)", flush=True)
    return res, (V, F, feat, foot, g, ffd, d, ev)


def figure_allowances(results, cfg):
    names = ["ball_width", "ball_girth", "instep_girth", "heel_width"]
    bands = {n: cfg.bands.band(n) for n in names}
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, n in zip(axs, names):
        b = bands[n]
        ax.axhspan(b.lo, b.hi, color="C2", alpha=0.18, label="allowance band")
        ax.axhline(b.centre, color="C2", lw=0.8)
        for i, (fn, r) in enumerate(results.items()):
            ax.plot(i - 0.12, r["allowances_after_grading"][n]["value"], "o", color="C1", label="after grading" if i == 0 else None)
            ax.plot(i + 0.12, r["allowances_after_ffd"][n]["value"], "s", color="C3", label="after FFD" if i == 0 else None)
        ax.set_xticks(range(len(results)))
        ax.set_xticklabels(list(results), fontsize=8)
        ax.set_title(f"{n} (last − foot, mm)", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle("Allowances of the graded Open Run last before and after the FFD centre fit, development feet (synthetic)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "m2_allowances.png", dpi=90)
    plt.close(fig)


def figure_sections(pack, cfg, tag):
    V, F, feat, foot, g, ffd, d, ev = pack
    lat0, lat1 = g.lattice, ffd.apply(d)
    g0, g1 = LatticeGeometry(lat0), LatticeGeometry(lat1)
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.2))
    for ax, u in zip(axs, (0.16, 0.30, 0.50, 0.70, 0.85)):
        yz0, yz1 = g0.section(u * lat0.length), g1.section(u * lat0.length)
        yz_f = outer_loop_yz(V, F, u * foot.FL)
        for yz, col, lab in ((yz_f, "C1", "foot (synthetic)"), (yz0, "0.5", "graded last"), (yz1, "C3", "after FFD")):
            z = yz[:, 1]
            patch = yz[z <= z.min() + 3.0]
            sh = patch[:, 0].mean()
            ax.plot(np.r_[yz[:, 0] - sh, yz[0, 0] - sh], np.r_[z - z.min(), z[0] - z.min()], color=col, lw=1.6 if col != "0.5" else 2.2, label=lab)
        ax.set_aspect("equal")
        ax.set_title(f"{100 * u:.0f} % of length", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Sections of the {tag} foot, the graded last and the FFD-refined last (sole midline and sole level aligned; illustration)\n{OPENRUN_ATTRIBUTION}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "m2_sections.png", dpi=90)
    plt.close(fig)


def linearisation_error(pack, cfg):
    V, F, feat, foot, g, ffd, d, ev = pack
    lin = linearize(ffd, ev, step=0.5)
    names = ["ball_width", "ball_girth", "instep_girth", "heel_width"]
    amps = [0.5, 1.0, 2.0, 3.0, 4.0]
    rng = np.random.default_rng(0)
    out = {n: [] for n in names}
    for a in amps:
        errs = {n: [] for n in names}
        for _ in range(6):
            dd = rng.uniform(-1, 1, ffd.n_var) * a
            got = ev(ffd.apply(dd))
            pred = dict(zip(lin.names, lin.predict(dd)))
            for n in names:
                errs[n].append(abs(got[n] - pred[n]))
        for n in names:
            out[n].append(float(np.max(errs[n])))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n in names:
        ax.plot(amps, out[n], "o-", label=n)
    ax.set_xlabel("|d_i| ≤ amplitude, all 40 variables random (mm)")
    ax.set_ylabel("max |nonlinear − linear| over 6 draws (mm)")
    ax.set_title("Error of the linearisation about d = 0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "m2_linearisation_error.png", dpi=90)
    plt.close(fig)
    return {"amplitudes_mm": amps, **out}


def main():
    t0 = time.time()
    cfg = ShoeConfig()
    base = LastLattice.load(ROOT / "docs" / "openrun42_lattice_S21_M32.npz")
    ffd_probe = SectionFFD(base, cfg.ffd)
    results, packs = {}, {}
    for name, p in FEET.items():
        results[name], packs[name] = run_foot(name, p, base, cfg)
    out = {
        "config": cfg.to_dict(),
        "lambda_centre_fit": LAMBDA,
        "ffd": {"n_var": ffd_probe.n_var, "names": ffd_probe.names, "box_width_mm": ffd_probe.box_width, "box_height_mm": ffd_probe.box_height, "hessian_condition": float(np.linalg.cond(ffd_probe.H))},
        "feet": results,
        "linearisation_error": linearisation_error(packs["wide"], cfg),
    }
    figure_allowances(results, cfg)
    figure_sections(packs["wide"], cfg, "wide")
    out["runtime_s"] = time.time() - t0
    (ROOT / "docs" / "M2_results.json").write_text(json.dumps(with_environment(out), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"done in {out['runtime_s']:.0f} s -> docs/M2_results.json, docs/figs/m2_*.png")


if __name__ == "__main__":
    main()
