#!/usr/bin/env python3
"""Alternative design, part 2: the heel width HW (and, as a variant, the ball width BW) keep only their tight side (decision thread, 2026-10-16).

Part 1 cannot read the heel width directly (the calf widens the silhouette, 5b: +14.5 ± 5.8 mm; the shell upper bound is 20 mm loose); the
estimate is the population regression HW = 23.15 + 0.151·FL, σ = √(3.89² + 1.48²) = 4.16 mm → 4.2 mm (the contract table assumed 5.32 mm,
the development table value). That is far above the 1.11 mm the two-sided HW band needs, so HW is treated like the girths of the
alternative design (``alt_girth_slack.py``): the loose side is relaxed, the tight side stays at ε = 1 %.

Settings (all but ``default`` carry the girth placeholder BG +3.5 / IG_GB +3.7 mm of the alternative design). The loose limit of HW is an ABSOLUTE amount of
last − foot (decision thread 2026-10-17: "the counter more than 3–4 mm wider than the heel does not hold" is an absolute quantity); HW's own band is [−2, +2]:

* ``default``           both sides on every row (the design of PR #44; HW loose limit +2 mm);
* ``alt``               the girth placeholder only (the alternative design as evaluated in ``alt_girth_slack.py``; HW loose limit +2 mm = no relaxation);
* ``alt_hw4``           **the main design** (= ``ShoeConfig.alternative()``): HW loose limit **+4 mm** (the band's +2 plus 2 mm; what the heel counter / lining
                        tolerates: a placeholder; shoe-shop sources: the heel stops holding when the counter is 3–4 mm wider than the heel), BW keeps both sides
                        (BW follows FW, whose σ is near σ_req);
* ``alt_hw6.4``         sensitivity: HW loose limit +6.4 mm (Au 2011 width perception limit);
* ``alt_hw6``           appendix: HW loose limit +6 mm (the first run read the decision's "+4" as an extra 4 mm over the band, i.e. +6 mm; kept as a sensitivity);
* ``alt_hw30``          HW tight side only (loose limit +30 mm: the loose side never binds; the extreme control "HW unconstrained");
* ``alt_hw30_bw``       + BW tight side only as well (ablation for the paper's discussion: the front foot would then slip).

σ of HW (total, σ_ground included; the other rows keep their σ, correlations kept): ``nominal`` (the assumed 1.5 mm), ``hw4.2`` (the part-1
regression estimate), ``hw5.32`` (the development table / the contract table before this change). Gaussian tier; the Foot3D scans
(contact surface) at tight ε = 1 and 10 %: looseness of HW (last − foot − band upper limit +2 mm, median / P90 over the sampled true feet),
share of the feet looser than x mm, the violation rates, the girth rows and the last modification. Aggregates only; the per-scan numbers go
to the shared project folder.

Usage: python scripts/alt_width_slack.py [--hw-eps | --photo | --estimate] [--raw RAW.json] [--resummary]   (CPU, 4 processes, about 25 minutes; ``--smoke``: one synthetic foot, 4 minutes)
Writes docs/alt_width_slack.json (+ .md), docs/figs/alt_width_slack.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import alt_girth_slack as A  # noqa: E402
import demo_milestone3 as D  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

OUT = ROOT / "docs"
ROWS = {"heel_width": "HW", "ball_width": "BW", "ball_girth": "BG", "instep_girth": "IG_GB"}
EPS = (0.01, 0.10)
TIGHT_ONLY = 30.0  # mm over the band's upper limit: the loose limit that never binds
GIRTH = A.PLACEHOLDER_SLACK
HW_BAND_HI = 2.0  # mm, the upper limit of HW's own band
SETTINGS = {  # row → slack in mm over the band's own upper limit; the name carries the HW loose limit in mm (absolute)
    "default": None,
    "alt": GIRTH,
    "alt_hw4": {**GIRTH, "heel_width": 4.0 - HW_BAND_HI},
    "alt_hw6": {**GIRTH, "heel_width": 6.0 - HW_BAND_HI},
    "alt_hw6.4": {**GIRTH, "heel_width": 6.4 - HW_BAND_HI},
    "alt_hw30": {**GIRTH, "heel_width": 30.0 - HW_BAND_HI},
    "alt_hw30_bw": {**GIRTH, "heel_width": 30.0 - HW_BAND_HI, "ball_width": TIGHT_ONLY},
}
# level → (total σ of HW, the settings run at it)
LEVELS = {
    "nominal": (None, ("default", "alt_hw4")),
    "hw4.2": ({"HW": 4.2}, ("default", "alt", "alt_hw4", "alt_hw6.4", "alt_hw6", "alt_hw30", "alt_hw30_bw")),
    "hw5.32": ({"HW": 5.32}, ("alt_hw4",)),
}
LEVEL_LABEL = {"nominal": "HW σ 1.5 (assumed)", "hw4.2": "HW σ 4.2 (regression)", "hw5.32": "HW σ 5.32 (table)"}
EXCEED_X = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
HW_EPS = (0.01, 0.05, 0.10)  # tight ε of HW alone (``ChanceConfig.eps_tight_rows``), every other row 1 %
HW_EPS_SETTING = "alt_hw4"
HW_EPS_LEVELS = ("hw4.2", "hw5.32")
PERCASE = "/mnt/project-files/shoe_cavity/alt_width_slack_foot3d_percase.json"
# "phone photos only" (paper C8, decision thread 2026-10-17): the girth evidence σ of the part-1 5c R2 measurement, BG ≈ 6.0 and IG_GB ≈ 6.1 mm
# (total, σ_ground included), HW at the contract's 5.32 mm; ``alt`` is the connected-parts default (``ShoeConfig.alternative()``), ``control`` the
# two-sided design. photo5 / photo7 bracket the level (equal σ on both girths).
PHOTO_LEVELS = {
    "photo6": ({"BG": 6.0, "IG_GB": 6.1, "HW": 5.32}, ("control", "alt")),
    "photo5": ({"BG": 5.0, "IG_GB": 5.0, "HW": 5.32}, ("alt",)),
    "photo7": ({"BG": 7.0, "IG_GB": 7.0, "HW": 5.32}, ("alt",)),
}
PHOTO_LABEL = {"photo6": "BG 6.0 / IG_GB 6.1 (part-1 5c R2)", "photo5": "BG 5.0 / IG_GB 5.0", "photo7": "BG 7.0 / IG_GB 7.0"}
PHOTO_EPS = (0.01, 0.05, 0.10)
PHOTO_EXCEED = (0.0, 2.0, 3.5, 3.7, 4.0, 6.0, 8.0)
PHOTO_PERCASE = "/mnt/project-files/shoe_cavity/alt_photo_sigma_foot3d_percase.json"
# the contract's ``girth_estimates`` (file contract foot-input-v1.1, decision thread 2026-10-19, part-1 report 围度估计_契约字段_girth_estimates.md): the std of the block is
# sqrt(σ_reg² + b²) = 6.170 (BG) and 7.931 mm (IG_GB; σ_reg 7.457 UQ leave-one-person-out with B4 inputs, b = 2.7 mm hold-out term), without the ground and the
# camera-intrinsics terms, which the loader adds; the totals below are what the design sees (ground term c·0.4 mm, c = 2.0 / 1.9; IG_GB intrinsics 0.52 mm)
ESTIMATE_STD = {"BG": 6.170, "IG_GB": 7.931}
# the correlations of the block (UQ leave-one-person-out, 228 samples): the joint columns of the main table use them, with the constant 0.5 of the development
# model kept as the comparison column (decision thread 2026-10-19: "联合违约用契约相关系数，0.5 那列留作对照"); the pairs the block does not give keep the development model's
ESTIMATE_CORR = {("BG", "IG_GB"): 0.46, ("BG", "FL"): -0.13, ("BG", "FW"): 0.45, ("IG_GB", "FL"): -0.01, ("IG_GB", "FW"): 0.32}
CONTRACT_CORR_LEVELS = ("est",)  # the levels whose main posterior carries the contract correlations
ESTIMATE_PERCASE = "/mnt/project-files/shoe_cavity/alt_estimate_sigma_foot3d_percase.json"


def estimate_totals():
    from shoe_cavity.contract import GROUND_COEFF
    from shoe_cavity.quality import GROUND_SIGMA_FLOOR, SIGMA_TERMS

    return {q: float(np.sqrt(s**2 + (GROUND_COEFF[q] * GROUND_SIGMA_FLOOR) ** 2 + SIGMA_TERMS["intrinsics"].get(q, 0.0) ** 2)) for q, s in ESTIMATE_STD.items()}


ESTIMATE_LEVELS = {"est": ({**estimate_totals(), "HW": 5.32}, ("control", "alt"))}


def exporter_corr(C0, names, corr, iters=2000, tol=1e-12):
    """The correlation matrix part 1 writes into ``foot_uncertainty.json``: ``C0`` (the development model's) with the entries of ``corr`` ({(a, b): r}) set; when that is
    not positive semi-definite, the nearest positive semi-definite matrix (Frobenius norm, Dykstra's alternating projections, unit diagonal) that keeps the given entries
    (the same algorithm as part 1's ``measurement/girth_estimate.py: repair_corr``). The loader then finds the block's entries in the matrix and leaves it alone."""
    C = np.array(C0, float)
    fixed = {}
    for (a, b), r in corr.items():
        i, j = sorted((names.index(a), names.index(b)))
        C[i, j] = C[j, i] = r
        fixed[(i, j)] = r
    if np.linalg.eigvalsh(C).min() >= 1e-9:
        return C

    def pin(M):
        M = M.copy()
        np.fill_diagonal(M, 1.0)
        for (i, j), r in fixed.items():
            M[i, j] = M[j, i] = r
        return M

    def psd(M):
        w, V = np.linalg.eigh((M + M.T) / 2)
        return (V * np.maximum(w, 1e-9)) @ V.T

    Y, dS = pin(C), np.zeros_like(C)
    X = Y
    for _ in range(iters):
        R = Y - dS
        X = psd(R)
        dS = X - R
        Y_new = pin(X)
        done = float(np.abs(Y_new - Y).max()) < tol
        Y = Y_new
        if done:
            break
    d = np.sqrt(np.diag(X))
    X = X / np.outer(d, d)
    np.fill_diagonal(X, 1.0)
    return X


def contract_post(foot, ground, totals):
    """The posterior of a development foot with the girth estimates, as the loader builds it from a part-1 file: the rows of BG and IG_GB from the block (std 6.17 /
    7.93 mm), the correlation matrix of the file (``exporter_corr``: the contract correlations, the other pairs those of the development model, moved as little as the
    matrix needs), then the ground term and the IG_GB intrinsics term as the loader adds them, HW set to its total in ``totals`` (correlations kept). Its marginal σ are
    those of ``totals`` (``estimate_totals``)."""
    from dataclasses import replace

    from shoe_cavity.chance import Posterior
    from shoe_cavity.quality import SIGMA_TERMS

    fi = D.load_foot(foot, ground)
    u0 = fi.uncertainty
    sd = np.sqrt(np.diag(u0.cov))
    for q, v in ESTIMATE_STD.items():
        sd[u0.names.index(q)] = v
    C = exporter_corr(u0.cov / np.outer(np.sqrt(np.diag(u0.cov)), np.sqrt(np.diag(u0.cov))), list(u0.names), ESTIMATE_CORR)
    unc, notes = replace(u0, cov=C * np.outer(sd, sd)).with_girth_estimates({q: {"std": v, "bias": 0.0} for q, v in ESTIMATE_STD.items()}, ESTIMATE_CORR, includes_intrinsics=False)
    assert not any("scaled by" in n for n in notes), notes  # the matrix of the file is already positive semi-definite: the loader leaves it alone
    unc = replace(unc, extra_sigma={**unc.extra_sigma, "intrinsics": {"IG_GB": SIGMA_TERMS["intrinsics"]["IG_GB"]}})
    post = A.scaled_post(Posterior.from_uncertainty(unc, fi.measured()), {"HW": totals["HW"]})
    for q in ESTIMATE_STD:
        assert abs(np.sqrt(post.cov[post.names.index(q), post.names.index(q)]) - totals[q]) < 1e-6, (q, totals[q])
    return post


def width_job(foot):
    import traceback

    try:
        return foot, _width_job(foot)
    except Exception:  # noqa: BLE001
        print(f"  FAILED {foot}\n{traceback.format_exc()}", flush=True)
        return foot, {"error": traceback.format_exc()}


def _record(case, cfg, slack, post, che, toe, warm, eps_label, post_cmp=None):
    """One Gaussian-tier design and its Monte-Carlo evaluation: the numbers of the tables. ``post_cmp``: a second posterior (other correlations, same marginal σ) the
    same design is evaluated under, for the comparison columns of the joint rates (the design itself only reads the marginal σ)."""
    from dataclasses import replace

    from shoe_cavity.chance import monte_carlo

    r = case.run("gauss", post=post, ch=che, warm=warm, evaluate=False)
    case.evaluate(r, post=post, ch=che, kinds=("gauss",), seed=777)
    mc, prep = r.mc["gauss"], r.prepared
    tab = prep.table
    hi_orig = tab.hi.copy()  # the band's own upper limit (the looseness is measured against it)
    for q, a in (slack or {}).items():
        hi_orig[tab.names.index(q)] -= a
    mco = monte_carlo(r.design.g, replace(tab, hi=hi_orig), post, prep.grade.choice.L_last, cfg.bands.frame_offset, toe, che, kind="gauss", seed=777)
    rows = {}
    for q, nm in ROWS.items():
        pq, po, h0 = mc["per_quantity"][q], mco["per_quantity"][q], float(hi_orig[tab.names.index(q)])
        rows[nm] = {
            "tight": pq["tight"], "loose": pq["loose"], "beyond_band_upper": po["loose"], "hi_band": h0, "hi_design": float(tab.hi[tab.names.index(q)]),
            "looseness_p10": pq["allowance_p10"] - h0, "looseness_p50": pq["allowance_p50"] - h0, "looseness_p90": pq["allowance_p90"] - h0,
            "mean_allowance": pq["mean_allowance"], "std_allowance": pq["std_allowance"],
        }
    cmp_ = {}
    if post_cmp is not None:
        mcc = monte_carlo(r.design.g, tab, post_cmp, prep.grade.choice.L_last, cfg.bands.frame_offset, toe, che, kind="gauss", seed=777)
        mcco = monte_carlo(r.design.g, replace(tab, hi=hi_orig), post_cmp, prep.grade.choice.L_last, cfg.bands.frame_offset, toe, che, kind="gauss", seed=777)
        cmp_ = {"joint_tight_const_rho": mcc["any_tight_with_toe"], "joint_loose_const_rho": mcc["any_loose_with_toe"], "joint_loose_vs_band_const_rho": mcco["any_loose_with_toe"]}
    return {
        "eps_tight": eps_label, "n_size": float(r.size.n_size), "converged": bool(r.design.converged),
        "joint_tight": mc["any_tight_with_toe"], "joint_loose": mc["any_loose_with_toe"], "joint_loose_vs_band": mco["any_loose_with_toe"], **cmp_,
        "surface_rms_mm": r.design.deformation["surface_rms_mm"], "surface_max_mm": r.design.deformation["surface_max_mm"],
        "n_at_bound": r.design.deformation["n_at_bound"], "n_var": int(prep.ffd.n_var),
        "delta_loose_sigma": D.f(r.design.delta_loose), "rows": rows,
    }


def _width_job(foot):
    from dataclasses import replace

    from shoe_cavity.chance import ChanceConfig

    t0 = time.time()
    out = {}
    for name, slack in SETTINGS.items():
        levels = [lev for lev, (_, sets) in LEVELS.items() if name in sets]
        if not levels:
            continue
        cfg = D.make_config({"loose_slack": slack} if slack else {})
        ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
        _, _, case = D.build_case(foot, cfg, ch, "contact" if foot.startswith("f3d_") else "scene")
        toe = (cfg.bands.toe.lo, cfg.bands.toe.hi)
        for lev in levels:
            sd = LEVELS[lev][0]
            post = case.post if sd is None else A.scaled_post(case.post, sd)
            warm = {}
            out[f"{lev}|{name}"] = [_record(case, cfg, slack, post, replace(ch, eps_tight=e), toe, warm, e) for e in EPS]
    out["runtime_s"] = time.time() - t0
    print(f"  width {foot:14s} {out['runtime_s']:.0f} s", flush=True)
    return out


def hw_eps_job(foot):
    import traceback

    try:
        return foot, _hw_eps_job(foot)
    except Exception:  # noqa: BLE001
        print(f"  FAILED {foot}\n{traceback.format_exc()}", flush=True)
        return foot, {"error": traceback.format_exc()}


def _hw_eps_job(foot):
    """The main design (HW loose limit +4 mm) with the tight ε of HW alone varied (``eps_tight_rows``); every other row stays at ε 1 %."""
    from dataclasses import replace

    from shoe_cavity.chance import ChanceConfig

    t0 = time.time()
    out = {}
    slack = SETTINGS[HW_EPS_SETTING]
    cfg = D.make_config({"loose_slack": slack})
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    _, _, case = D.build_case(foot, cfg, ch, "contact" if foot.startswith("f3d_") else "scene")
    toe = (cfg.bands.toe.lo, cfg.bands.toe.hi)
    for lev in HW_EPS_LEVELS:
        sd = LEVELS[lev][0]
        post = case.post if sd is None else A.scaled_post(case.post, sd)
        warm = {}
        out[f"{lev}|{HW_EPS_SETTING}"] = [_record(case, cfg, slack, post, replace(ch, eps_tight_rows={"heel_width": e}), toe, warm, e) for e in HW_EPS]
    out["runtime_s"] = time.time() - t0
    print(f"  hw-eps {foot:14s} {out['runtime_s']:.0f} s", flush=True)
    return out


def photo_job(foot, levels=None):
    import traceback

    try:
        return foot, _photo_job(foot, levels or PHOTO_LEVELS)
    except Exception:  # noqa: BLE001
        print(f"  FAILED {foot}\n{traceback.format_exc()}", flush=True)
        return foot, {"error": traceback.format_exc()}


def _photo_job(foot, all_levels):
    """The connected-parts default (``design: alternative``) and the two-sided control at the σ of the girths named in ``all_levels``."""
    from dataclasses import replace

    from shoe_cavity.chance import ChanceConfig
    from shoe_cavity.config import ALTERNATIVE_SLACK

    t0 = time.time()
    out = {}
    for setting, ov, slack in (("control", {}, None), ("alt", {"design": "alternative_hw"}, ALTERNATIVE_SLACK)):
        levels = [lev for lev, (_, sets) in all_levels.items() if setting in sets]
        cfg = D.make_config(ov)
        ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
        _, _, case = D.build_case(foot, cfg, ch, "contact" if foot.startswith("f3d_") else "scene")
        toe = (cfg.bands.toe.lo, cfg.bands.toe.hi)
        for lev in levels:
            post = A.scaled_post(case.post, all_levels[lev][0])  # the correlations of the development model (constant 0.5)
            post_cmp = None
            if lev in CONTRACT_CORR_LEVELS:  # the contract's correlations are the main posterior, the constant 0.5 the comparison
                post, post_cmp = contract_post(foot, "contact" if foot.startswith("f3d_") else "scene", all_levels[lev][0]), post
            warm = {}
            out[f"{lev}|{setting}"] = [_record(case, cfg, slack, post, replace(ch, eps_tight=e), toe, warm, e, post_cmp) for e in PHOTO_EPS]
    out["runtime_s"] = time.time() - t0
    print(f"  photo {foot:14s} {out['runtime_s']:.0f} s", flush=True)
    return out


def keys_of(res):
    return [f"{lev}|{name}" for lev, (_, sets) in LEVELS.items() for name in SETTINGS if name in sets]


def summary(res, feet, keys=None, eps_list=None, exceed=EXCEED_X):
    """{level|setting: {eps: {...}}} over ``feet``."""
    S = {}
    for key in keys or keys_of(res):
        S[key] = {}
        for i, e in enumerate(eps_list or EPS):
            recs = [res[f][key][i] for f in feet]
            d = {
                "joint_tight": A.q5([r["joint_tight"] for r in recs]), "joint_loose": A.q5([r["joint_loose"] for r in recs]),
                **({k: A.q5([r[k] for r in recs]) for k in ("joint_tight_const_rho", "joint_loose_const_rho")} if all("joint_tight_const_rho" in r for r in recs) else {}),
                "surface_rms_mm": A.q5([r["surface_rms_mm"] for r in recs]), "n_at_bound": A.q5([r["n_at_bound"] for r in recs]),
                "n_converged": int(sum(r["converged"] for r in recs)), "n": len(recs),
            }
            for nm in ROWS.values():
                d[nm] = {k: A.q5([r["rows"][nm][k] for r in recs]) for k in ("tight", "loose", "beyond_band_upper", "looseness_p10", "looseness_p50", "looseness_p90")}
                d[nm]["hi_band"], d[nm]["hi_design"] = recs[0]["rows"][nm]["hi_band"], recs[0]["rows"][nm]["hi_design"]
                d[nm]["share_looser_than_mm"] = {
                    f"{x:g}": A.q5([float(norm.sf((r["rows"][nm]["hi_band"] + x - r["rows"][nm]["mean_allowance"]) / r["rows"][nm]["std_allowance"])) for r in recs]) for x in exceed
                }
            S[key][str(e)] = d
    return S


def fmt(s, k=1):
    return f"{s['median']:.{k}f}"


def md(S, n, eps_list=None, eps_label="tight ε %", exceed=EXCEED_X, head=None):
    out = [head or f"\n**{n} Foot3D scans (contact surface)**, median over the feet; Gaussian tier; HW band [−2, +2] mm (loose limit raised as named)\n"]
    cmp_ = any("joint_tight_const_rho" in S[k][str(e)] for k in S for e in (eps_list or EPS))  # the joint columns of the contract correlations, with the constant-0.5 columns beside them
    for nm in ("HW", "BW", "BG", "IG_GB"):
        out.append(f"\n{nm}: looseness = last − foot − band upper limit (mm); share of the feet looser than x mm (x = 0 is the band's own upper limit)\n")
        out.append(f"| HW σ level | setting | {eps_label} | looseness median | P90 | tight viol. % | loose viol. % (own limit) | looser than " + " | ".join(f"{x:g}" for x in exceed[1:]) + " mm (%) | joint tight % | joint loose % | "
                   + ("joint tight % (ρ 0.5) | joint loose % (ρ 0.5) | " if cmp_ else "") + "surface rms (mm) | at bound | converged |")
        out.append("|---|---|---:|---:|---:|---:|---:|" + "---:|" * (len(exceed) - 1) + "---:|---:|" + ("---:|---:|" if cmp_ else "") + "---:|---:|---:|")
        for key in S:
            lev, name = key.split("|")
            for e in eps_list or EPS:
                d = S[key][str(e)]
                x = d[nm]
                sh = " | ".join(f"{100 * x['share_looser_than_mm'][f'{v:g}']['median']:.1f}" for v in exceed[1:])
                cm = (f"{100 * d['joint_tight_const_rho']['median']:.1f} | {100 * d['joint_loose_const_rho']['median']:.1f} | " if "joint_tight_const_rho" in d else ("– | – | " if cmp_ else ""))
                out.append(
                    f"| {lev} | {name} | {100 * e:g} | {fmt(x['looseness_p50'])} | {fmt(x['looseness_p90'])} | {100 * x['tight']['median']:.2f} | {100 * x['loose']['median']:.1f} | {sh} | "
                    f"{100 * d['joint_tight']['median']:.1f} | {100 * d['joint_loose']['median']:.1f} | {cm}{fmt(d['surface_rms_mm'])} | {fmt(d['n_at_bound'], 0)} | {d['n_converged']}/{d['n']} |"
                )
    return "\n".join(out) + "\n"


def fig(S, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(S)
    fig_, axs = plt.subplots(1, 3, figsize=(16, 4.9))
    ax = axs[0]
    xs = np.arange(len(keys))
    p50 = [S[k]["0.01"]["HW"]["looseness_p50"]["median"] for k in keys]
    p90 = [S[k]["0.01"]["HW"]["looseness_p90"]["median"] for k in keys]
    colours = {"nominal": "tab:green", "hw4.2": "tab:orange", "hw5.32": "tab:red"}
    ax.bar(xs, p90, 0.6, color=[colours[k.split("|")[0]] for k in keys], alpha=0.35)
    ax.bar(xs, p50, 0.6, color=[colours[k.split("|")[0]] for k in keys])
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=6.5, rotation=90)
    ax.set_ylabel("HW looseness: last − foot − band upper limit (mm)")
    ax.set_title("HW looseness at tight ε 1 % (dark: median, light: P90)", fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    ax = axs[1]
    for e, ls in zip(EPS, ("-", "--", ":")):
        for key, c in (("hw4.2|alt_hw4", "tab:orange"), ("hw5.32|alt_hw4", "tab:red"), ("nominal|alt_hw4", "tab:green")):
            if key in S:
                ax.plot(EXCEED_X, [100 * S[key][str(e)]["HW"]["share_looser_than_mm"][f"{x:g}"]["median"] for x in EXCEED_X], ls, color=c, marker="o", ms=3,
                        label=f"{LEVEL_LABEL[key.split('|')[0]]}, ε {100 * e:g} %")
    ax.set_xlabel("x: heel looser than the band's upper limit by more than x (mm)")
    ax.set_ylabel("share of the feet (%)")
    ax.set_title("main design (HW loose limit +4 mm): share of the feet looser than x", fontsize=9)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.25)
    ax = axs[2]
    w = 0.38
    ax.bar(xs - w / 2, [100 * S[k]["0.01"]["joint_tight"]["median"] for k in keys], w, color="tab:green", label="joint tight")
    ax.bar(xs + w / 2, [100 * S[k]["0.01"]["joint_loose"]["median"] for k in keys], w, color="tab:orange", label="joint loose")
    ax.axhline(10, color="k", lw=0.7, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=6.5, rotation=90)
    ax.set_ylabel("joint violation rate (%), ε 1 %")
    ax.set_title("joint rates (the girths carry the placeholder in all but 'default')", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, axis="y")
    fig_.suptitle("Heel width keeps only the tight side: HW looseness at the σ of the regression estimate (Gaussian tier, Foot3D)", fontsize=10)
    fig_.tight_layout()
    fig_.savefig(path, dpi=100)
    plt.close(fig_)


def main_hw_eps(a):
    raw = Path(a.raw).with_name("alt_width_slack_hw_eps_runs.json")
    if a.resummary:
        res = json.loads(raw.read_text(encoding="utf-8"))
        f3d, secs = [f for f in res if f.startswith("f3d_")], 0.0
    else:
        t0 = time.time()
        f3d = A.foot3d_cases()
        feet = [A.FEET[0]] if a.smoke else f3d
        res = {}
        with ProcessPoolExecutor(4) as ex:
            for foot, out in ex.map(hw_eps_job, feet):
                if "error" in out:
                    raise SystemExit(f"{foot} failed:\n{out['error']}")
                res[foot] = out
        secs = time.time() - t0
        if not a.smoke:
            raw.write_text(json.dumps(res, default=float), encoding="utf-8")
        f3d = [f for f in res if f.startswith("f3d_")] or list(res)
    print(f"{len(res)} feet in {secs:.0f} s")
    keys = [f"{lev}|{HW_EPS_SETTING}" for lev in HW_EPS_LEVELS]
    S = summary(res, f3d, keys, HW_EPS)
    rec = {
        "note": "main design (HW loose limit +4 mm, girth placeholder); the tight ε of HW alone varied (ChanceConfig.eps_tight_rows), every other row ε 1 %; Gaussian tier; aggregates only",
        "setting_loose_slack_mm": SETTINGS[HW_EPS_SETTING], "levels": {k: LEVELS[k][0] for k in HW_EPS_LEVELS}, "hw_eps": list(HW_EPS), "n_foot3d": len(f3d), "foot3d": S,
    }
    if not a.smoke:
        (OUT / "alt_width_slack_hw_eps.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        (OUT / "alt_width_slack_hw_eps.md").write_text(md(S, len(f3d), HW_EPS, "HW tight ε % (others 1)"), encoding="utf-8")
        if not a.resummary:
            try:
                Path(PERCASE.replace("alt_width_slack_foot3d", "alt_width_slack_hw_eps_foot3d")).write_text(json.dumps(with_environment({f: res[f] for f in f3d}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
            except OSError as e:  # pragma: no cover
                print("per-scan file not written:", e)
    print(md(S, len(f3d), HW_EPS, "HW tight ε % (others 1)"))


def main_photo(a, levels=None, stem="alt_photo_sigma", percase=PHOTO_PERCASE, note=None, head=None, extra=None):
    levels = levels or PHOTO_LEVELS
    raw = Path(a.raw).with_name(f"{stem}_runs.json")
    if a.resummary:
        res = json.loads(raw.read_text(encoding="utf-8"))
        f3d, secs = [f for f in res if f.startswith("f3d_")], 0.0
    else:
        t0 = time.time()
        f3d = A.foot3d_cases()
        feet = [A.FEET[0]] if a.smoke else f3d
        res = {}
        with ProcessPoolExecutor(4) as ex:
            for foot, out in ex.map(photo_job, feet, [levels] * len(feet)):
                if "error" in out:
                    raise SystemExit(f"{foot} failed:\n{out['error']}")
                res[foot] = out
        secs = time.time() - t0
        if not a.smoke:
            raw.write_text(json.dumps(res, default=float), encoding="utf-8")
        f3d = [f for f in res if f.startswith("f3d_")] or list(res)
    print(f"{len(res)} feet in {secs:.0f} s")
    keys = [f"{lev}|{name}" for lev, (_, sets) in levels.items() for name in ("control", "alt") if name in sets]
    S = summary(res, f3d, keys, PHOTO_EPS, PHOTO_EXCEED)
    from shoe_cavity.config import ALTERNATIVE_SLACK

    rec = {
        "note": note or "phone photos only (paper C8): girth σ at the part-1 5c R2 level; alt = ShoeConfig.alternative() (BG +3.5, IG_GB +3.7 over the band upper limit, HW loose limit +4 mm absolute, "
                "tight side only), control = the two-sided design; Gaussian tier; looseness = last − foot − band upper limit (mm); aggregates only",
        "alternative_slack_mm": ALTERNATIVE_SLACK, "levels": {k: v[0] for k, v in levels.items()}, "eps": list(PHOTO_EPS), "exceed_mm": list(PHOTO_EXCEED),
        "n_foot3d": len(f3d), "foot3d": S, **(extra or {}),
    }
    head = head or f"\n**{len(f3d)} Foot3D scans (contact surface)**, median over the feet; Gaussian tier; setting `alt` = ShoeConfig.alternative(), `control` = two-sided; HW σ 5.32\n"
    if not a.smoke:
        (OUT / f"{stem}.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        (OUT / f"{stem}.md").write_text(md(S, len(f3d), PHOTO_EPS, exceed=PHOTO_EXCEED, head=head), encoding="utf-8")
        if not a.resummary:
            try:
                Path(percase).write_text(json.dumps(with_environment({f: res[f] for f in f3d}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
            except OSError as e:  # pragma: no cover
                print("per-scan file not written:", e)
    print(md(S, len(f3d), PHOTO_EPS, exceed=PHOTO_EXCEED, head=head))


def main_estimate(a):
    t = ESTIMATE_LEVELS["est"][0]
    note = (f"girth_estimates of file contract foot-input-v1.1: std BG {ESTIMATE_STD['BG']} / IG_GB {ESTIMATE_STD['IG_GB']} mm (UQ leave-one-person-out regression, hold-out term in σ); "
            f"totals seen by the design (ground term and the IG_GB intrinsics term added): BG {t['BG']:.2f} / IG_GB {t['IG_GB']:.2f} mm, HW 5.32; alt = ShoeConfig.alternative(), "
            "control = the two-sided design; Gaussian tier; the joint columns use the contract's correlations (BG–IG_GB +0.46, BG–FL −0.13, BG–FW +0.45, IG_GB–FL −0.01, IG_GB–FW +0.32; "
            "the other pairs those of the development model, moved as little as the matrix needs, as the part-1 exporter does), the columns marked ρ 0.5 the constant 0.5 of the development model for comparison; "
            "the design reads only the marginal σ, so one design is evaluated under both; looseness = last − foot − band upper limit (mm); aggregates only")
    head = (f"\n**Foot3D scans (contact surface)**, median over the feet; Gaussian tier; setting `alt` = ShoeConfig.alternative(), `control` = two-sided; "
            f"σ BG {t['BG']:.2f} / IG_GB {t['IG_GB']:.2f} (girth_estimates), HW 5.32; joint columns: contract correlations, ρ 0.5 = the constant-0.5 comparison\n")
    extra = {"girth_estimates_std_mm": ESTIMATE_STD, "joint_correlations": {f"{a_},{b_}": r for (a_, b_), r in ESTIMATE_CORR.items()}, "joint_correlations_comparison": "constant 0.5 of the development model (columns *_const_rho)"}
    return main_photo(a, ESTIMATE_LEVELS, "alt_estimate_sigma", ESTIMATE_PERCASE, note, head, extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resummary", action="store_true", help="rebuild the tables from the stored job records next to --raw")
    ap.add_argument("--raw", default=str(OUT / "alt_width_slack_runs.json"), help="the full job records (large; not meant for the repository)")
    ap.add_argument("--smoke", action="store_true", help="one synthetic foot only, to check the code")
    ap.add_argument("--photo", action="store_true", help="paper C8: the connected-parts default (ShoeConfig.alternative()) and the two-sided control at the photos-only girth σ (BG 6.0 / IG_GB 6.1 mm, HW 5.32), ε 1 / 5 / 10 %; about 12 minutes")
    ap.add_argument("--estimate", action="store_true", help="the same at the σ of the contract's girth_estimates (BG 6.17 / IG_GB 7.93 mm before the loader's ground and intrinsics terms); about 8 minutes")
    ap.add_argument("--hw-eps", action="store_true", help="the main design with the tight ε of HW alone at 1 / 5 / 10 % (every other row 1 %), HW σ 4.2 and 5.32 mm; about 10 minutes")
    a = ap.parse_args()
    if a.photo:
        return main_photo(a)
    if a.estimate:
        return main_estimate(a)
    if a.hw_eps:
        return main_hw_eps(a)
    if a.smoke:
        global EPS
        EPS = (0.01,)
    raw = Path(a.raw).with_name("alt_width_slack_runs.json")
    if a.resummary:
        res = json.loads(raw.read_text(encoding="utf-8"))
        f3d, secs = [f for f in res if f.startswith("f3d_")], 0.0
    else:
        t0 = time.time()
        f3d = A.foot3d_cases()
        feet = [A.FEET[0]] if a.smoke else f3d
        res = {}
        with ProcessPoolExecutor(4) as ex:
            for foot, out in ex.map(width_job, feet):
                if "error" in out:
                    raise SystemExit(f"{foot} failed:\n{out['error']}")
                res[foot] = out
        secs = time.time() - t0
        if not a.smoke:
            raw.write_text(json.dumps(res, default=float), encoding="utf-8")
        f3d = [f for f in res if f.startswith("f3d_")] or list(res)
    print(f"{len(res)} feet in {secs:.0f} s")
    S = summary(res, f3d)
    rec = {
        "note": "HW (and BW in alt_hw30_bw) keep only the tight side, the HW loose limit is the number in the setting name (mm, absolute last − foot; the band's own is +2); the girths carry the placeholder slack (BG +3.5, IG_GB +3.7 mm) in all settings but 'default'; Gaussian tier; HW σ replaced at the named levels; aggregates only",
        "sigma_required_hw_mm": {f"loose_limit_{HW_BAND_HI + a:g}": A.sigma_required(a, band_mm=4.0, row="heel_width") for a in (0.0, 2.0, 4.0, 6.4 - HW_BAND_HI, 30.0 - HW_BAND_HI)},
        "slack_needed_hw_mm": {lev: A.delta_adj_needed(sd["HW"] if sd else 1.5, band_mm=4.0, row="heel_width") for lev, (sd, _) in LEVELS.items()},
        "settings_loose_slack_mm": SETTINGS, "tight_only_slack_mm": TIGHT_ONLY, "levels": {k: v[0] for k, v in LEVELS.items()}, "eps": list(EPS), "n_foot3d": len(f3d), "foot3d": S,
    }
    if not a.smoke:
        (OUT / "alt_width_slack.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        (OUT / "alt_width_slack.md").write_text(md(S, len(f3d)), encoding="utf-8")
        fig(S, D.FIGS / "alt_width_slack.png")
        if not a.resummary:
            try:
                Path(PERCASE).write_text(json.dumps(with_environment({f: res[f] for f in f3d}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
            except OSError as e:  # pragma: no cover
                print("per-scan file not written:", e)
    print(md(S, len(f3d)))


if __name__ == "__main__":
    main()
