#!/usr/bin/env python3
"""Alternative design: the girth rows (BG, IG_GB) keep only their tight side (decision thread, 2026-10-16).

The default design bounds BG and IG_GB on both sides of the national-standard band. Here the loose limit of the two girth rows is
the band's upper limit + a slack that the laces and the upper's elasticity absorb. The slack is a PLACEHOLDER (learning thread:
BG +3.5 mm = half a size step of the upper's elasticity, IG_GB +3.7 mm = a size step absorbed by the laces, capped so that the
loose limit is the 10.7 mm of Au et al. 2011; ``PLACEHOLDER_SLACK``); the real range Δ_adj (lace tightening, TPU upper stretch)
has no literature value and is TO BE MEASURED on printed uppers. FL (through the size), BW and HW keep both sides, the tight side
stays at ε = 1 % everywhere (also varied below), the loose side of the other rows at ε = 10 %.

Two parts (default design = ``a = 0`` / ``default``, same code):

* ``--compute``: equal slack a = 2, 3, 5, 8 mm on both girth rows, every tier of ``demo_milestone3``, four synthetic feet — violation
  rates under the nominal σ (joint and for the two girth rows) and the last modification (surface rms / max, variables at bound),
  to show how the answer depends on the slack.
* ``--eps``: the placeholder slack against the default design on the four synthetic feet and the accepted Foot3D scans (contact
  surface), Gaussian tier (the default tier) at tight ε = 0.5 … 20 % (1, 5, 10 % reported): the looseness in mm of BG and IG_GB,
  last − foot − (band upper limit), median / 10th / 90th percentile over the sampled true feet, the violation rates, the last
  modification; the "tight ε vs looseness" curve (also for the paper's C8). The per-scan Foot3D numbers go to the shared project folder.

The Foot3D scans over every tier at the placeholder: ``demo_milestone3_foot3d.py --variant girth_slack_p``.

Usage: python scripts/alt_girth_slack.py [--compute] [--slacks 2,3,5,8] [--eps]   (CPU, 4 processes, about 10 minutes each)
Writes docs/alt_girth_slack.json (+ .md table), docs/alt_girth_slack_eps.json (+ .md), docs/figs/alt_girth_slack_eps.png.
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

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

OUT = ROOT / "docs"
ROWS = ("ball_girth", "instep_girth")
ROW_NAME = {"ball_girth": "BG", "instep_girth": "IG_GB"}
SLACKS = (2.0, 3.0, 5.0, 8.0)
PLACEHOLDER_SLACK = {"ball_girth": 3.5, "instep_girth": 3.7}  # mm over the band upper limit (+4 / +7): loose limits +7.5 / +10.7
EPS_CURVE = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
EPS_REPORT = (0.01, 0.05, 0.10)
EXCEED_MM = (0.0, 1.0, 2.0, 3.0, 3.5, 3.7, 4.0, 5.0, 6.0, 8.0, 8.1)
EXCEED_MD = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)  # columns of the table of the nominal-σ report
# total σ of the two girth rows (mm) the design and the evaluation see; the other rows keep their nominal σ, the correlations are kept
SIGMA_LEVELS = {
    "nominal": None,  # the assumed development σ + σ_ground 0.4 mm (BG 2.6, IG_GB 2.6)
    "regression": {"BG": 4.5, "IG_GB": 7.0},  # what the part-1 regression route gives (P0 step 2)
    "find_alone": {"BG": 8.2, "IG_GB": 8.9},  # FIND on its own (the development table)
}
SIGMA_SETTINGS = ("default", "placeholder")
DELTA_ADJ_REFERENCE = {"BG": (2.0, 8.1), "IG_GB": (2.0, 3.7)}  # mm, the literature range the learning thread found
SETTINGS = {"default": None, "placeholder": PLACEHOLDER_SLACK, "placeholder_centre_moves": PLACEHOLDER_SLACK}  # (the centring target stays at the original band centre; "moves": the widened band's centre)
FOOT3D_PERCASE = "/mnt/project-files/shoe_cavity/alt_girth_slack_foot3d_percase.json"
TIERS = ("c3", "gauss", "gauss_joint", "dr", "scenario")  # (C1 and C2 do not depend on the loose limit's design role: reported in the json)
FEET = list(D.FEET)


def tag(a: float) -> str:
    return f"girth_slack_{a:g}"


def compute(slacks):
    t0 = time.time()
    jobs = [(foot, tag(a), False, {"girth_slack": {q: a for q in ROWS}}) for a in slacks for foot in FEET]  # centring target kept at the original band centre
    out: dict = {}
    with ProcessPoolExecutor(4) as ex:
        for (foot, t), res in ex.map(D.run_job, jobs):
            if "error" in res:
                raise SystemExit(f"{foot}/{t} failed:\n{res['error']}")
            out.setdefault(t, {})[foot] = res
    return out, time.time() - t0


def row(rec, method, a):
    """One design of one foot as the numbers of the table."""
    d = rec["designs"][method]
    mc = d["mc"]["gauss"]
    names = rec["quantities"]
    hi = dict(zip(names, rec["hi"]))
    r = {
        "joint_tight": mc["any_tight_with_toe"], "joint_loose": mc["any_loose_with_toe"],
        "surface_rms_mm": d["deformation"]["surface_rms_mm"], "surface_max_mm": d["deformation"]["surface_max_mm"],
        "n_at_bound": d["deformation"]["n_at_bound"], "n_size": d["size"]["n_size"], "size_status": d["size"]["status"],
        "converged": d["converged"],
    }
    for q in ROWS:
        pq = mc["per_quantity"][q]
        r[f"{ROW_NAME[q]}_tight"], r[f"{ROW_NAME[q]}_loose"] = pq["tight"], pq["loose"]
        r[f"{ROW_NAME[q]}_mean_allowance"], r[f"{ROW_NAME[q]}_std_allowance"] = pq["mean_allowance"], pq["std_allowance"]
        hi_orig = hi[q] - a
        # share of true feet whose allowance exceeds the ORIGINAL band's upper limit (Gaussian approximation of the allowance)
        from scipy.stats import norm

        r[f"{ROW_NAME[q]}_beyond_original_hi"] = float(norm.sf((hi_orig - pq["mean_allowance"]) / pq["std_allowance"]))
        r[f"{ROW_NAME[q]}_sigma_req_gauss"] = rec["required_sigma_gauss"][q]
        r[f"{ROW_NAME[q]}_hi"] = hi[q]
    return r


def table(runs):
    """{a: {tier: {foot: row}}} from the stored default design (a = 0) and the computed runs."""
    stored = json.loads((OUT / "M3_results.json").read_text(encoding="utf-8"))["runs"]["main"]
    T = {0.0: {m: {f: row(stored[f], m, 0.0) for f in FEET} for m in D.ALL_METHODS}}
    for t, per in runs.items():
        a = float(t.removeprefix("girth_slack_"))
        T[a] = {m: {f: row(per[f], m, a) for f in FEET} for m in D.ALL_METHODS}
    return T


def stat(vals):
    v = np.asarray(vals, float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def summarise(T):
    keys = ("joint_tight", "joint_loose", "BG_tight", "BG_loose", "IG_GB_tight", "IG_GB_loose", "BG_beyond_original_hi", "IG_GB_beyond_original_hi",
            "surface_rms_mm", "surface_max_mm", "n_at_bound", "BG_mean_allowance", "IG_GB_mean_allowance", "BG_sigma_req_gauss", "IG_GB_sigma_req_gauss")
    S = {}
    for a, per_m in T.items():
        S[str(a)] = {m: {k: stat([per_m[m][f][k] for f in FEET]) for k in keys} | {"n_converged": int(sum(per_m[m][f]["converged"] for f in FEET))} for m in per_m}
    return S


def to_md(S):
    def c(s, pct=False, nd=1):
        fmt = (lambda x: f"{100 * x:.{nd}f}") if pct else (lambda x: f"{x:.{nd}f}")
        return f"{fmt(s['median'])} ({fmt(s['min'])}–{fmt(s['max'])})"

    lines = []
    for m in TIERS:
        lines.append(f"\n**{D.METHOD_LABELS[m]}** (four synthetic feet: median (min–max); nominal σ)\n")
        lines.append("| a (mm) | joint tight % | joint loose % | BG tight / loose % | IG_GB tight / loose % | last mod. rms (mm) | max (mm) | at bound (of 75) | BG / IG_GB allowance beyond the original upper limit % |")
        lines.append("|---:|---|---|---|---|---|---|---|---|")
        for a in sorted(S, key=float):
            s = S[a][m]
            lines.append(
                f"| {float(a):g}{' (default)' if float(a) == 0 else ''} | {c(s['joint_tight'], True)} | {c(s['joint_loose'], True)} | "
                f"{c(s['BG_tight'], True, 2)} / {c(s['BG_loose'], True)} | {c(s['IG_GB_tight'], True, 2)} / {c(s['IG_GB_loose'], True)} | "
                f"{c(s['surface_rms_mm'])} | {c(s['surface_max_mm'])} | {c(s['n_at_bound'], nd=0)} | "
                f"{c(s['BG_beyond_original_hi'], True)} / {c(s['IG_GB_beyond_original_hi'], True)} |"
            )
    return "\n".join(lines) + "\n"

# ---------------------------------------------------------------------------------------------------------
# tight ε vs looseness (Gaussian tier = the default tier)
# ---------------------------------------------------------------------------------------------------------


def eps_job(args):
    """``(foot, ground[, levels])`` → {setting (or "level|setting"): [record per ε]}; an exception is returned as ``{"error": ...}``."""
    foot, ground, *rest = args
    try:
        return foot, _eps_job(foot, ground, *rest)
    except Exception:  # noqa: BLE001
        import traceback

        print(f"  FAILED {foot}\n{traceback.format_exc()}", flush=True)
        return foot, {"error": traceback.format_exc()}


def scaled_post(post, sd_target):
    """The posterior with the total σ of the named quantities set to ``sd_target`` ({name: mm}); correlations and the other σ unchanged."""
    from shoe_cavity.chance import Posterior

    sd0 = np.sqrt(np.diag(post.cov))
    k = np.ones(len(sd0))
    for n, v in sd_target.items():
        k[post.names.index(n)] = float(v) / sd0[post.names.index(n)]
    return Posterior(post.names, post.mean.copy(), post.cov * np.outer(k, k), None, f"{post.source} [σ set: {sd_target}]")


def _eps_job(foot, ground, levels=None, settings=None):
    """The Gaussian tier at tight ε = ``EPS_CURVE`` for every design setting (``SETTINGS``) and, with ``levels`` ({name: {quantity: σ} | None}),
    every σ level; the design and the Monte-Carlo evaluation see the same σ."""
    from dataclasses import replace

    from shoe_cavity.chance import ChanceConfig, monte_carlo

    t0 = time.time()
    out = {}
    for name, slack in (settings or SETTINGS).items():
        cfg = D.make_config({"girth_slack": slack, "girth_slack_centre": "moves" if name.endswith("moves") else "kept"} if slack else {})
        ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
        _, _, case = D.build_case(foot, cfg, ch, ground)
        toe = (cfg.bands.toe.lo, cfg.bands.toe.hi)
        for lev, sd in (levels or {"": None}).items():
            post = case.post if sd is None else scaled_post(case.post, sd)
            warm, recs = {}, []
            for e in EPS_CURVE:
                che = replace(ch, eps_tight=e)
                r = case.run("gauss", post=post, ch=che, warm=warm, evaluate=False)
                case.evaluate(r, post=post, ch=che, kinds=("gauss",), seed=777)
                mc, prep = r.mc["gauss"], r.prepared
                tab = prep.table
                hi_orig = tab.hi.copy()  # the band's own upper limit (the looseness is measured against it)
                for q, a in (slack or {}).items():
                    hi_orig[tab.names.index(q)] -= a
                mco = monte_carlo(r.design.g, replace(tab, hi=hi_orig), post, prep.grade.choice.L_last, cfg.bands.frame_offset, toe, che, kind="gauss", seed=777)
                rows = {}
                for q in ROWS:
                    pq, po, h0 = mc["per_quantity"][q], mco["per_quantity"][q], float(hi_orig[tab.names.index(q)])
                    rows[ROW_NAME[q]] = {
                        "tight": pq["tight"], "loose": pq["loose"], "beyond_band_upper": po["loose"], "hi_band": h0, "hi_design": float(tab.hi[tab.names.index(q)]),
                        "looseness_p10": pq["allowance_p10"] - h0, "looseness_p50": pq["allowance_p50"] - h0, "looseness_p90": pq["allowance_p90"] - h0,
                        "mean_allowance": pq["mean_allowance"], "std_allowance": pq["std_allowance"],
                    }
                recs.append({
                    "eps_tight": e, "n_size": float(r.size.n_size), "size_status": r.size.status, "converged": bool(r.design.converged),
                    "joint_tight": mc["any_tight_with_toe"], "joint_loose": mc["any_loose_with_toe"], "joint_loose_vs_band": mco["any_loose_with_toe"],
                    "toe_tight": mc["toe"]["tight"], "toe_loose": mc["toe"]["loose"],
                    "tight_rates": {q: v["tight"] for q, v in mc["per_quantity"].items() if v["constrained"]},
                    "surface_rms_mm": r.design.deformation["surface_rms_mm"], "surface_max_mm": r.design.deformation["surface_max_mm"],
                    "n_at_bound": r.design.deformation["n_at_bound"], "n_var": int(prep.ffd.n_var),
                    "delta_tight_sigma": D.f(r.design.delta_tight), "delta_loose_sigma": D.f(r.design.delta_loose),
                    "rows": rows,
                })
            out[f"{lev}|{name}" if lev else name] = recs
    out["runtime_s"] = time.time() - t0
    print(f"  eps {foot:14s} {out['runtime_s']:.0f} s", flush=True)
    return out


def foot3d_cases():
    import os

    import demo_milestone3_foot3d as F3

    os.environ["FOOT3D_ROOT"] = str(D.FOOT3D_ROOT)
    ok, _ = F3.screen(Path(D.FOOT3D_ROOT))
    return [f"f3d_{c}" for c in ok]


def compute_eps(levels=None, settings=None):
    t0 = time.time()
    f3d = foot3d_cases()
    extra = () if levels is None else (levels, {k: v for k, v in SETTINGS.items() if k in settings})
    jobs = [(f, "scene", *extra) for f in FEET] + [(f, "contact", *extra) for f in f3d]
    res = {}
    with ProcessPoolExecutor(4) as ex:
        for foot, out in ex.map(eps_job, jobs):
            if "error" in out:
                raise SystemExit(f"{foot} failed:\n{out['error']}")
            res[foot] = out
    return res, f3d, time.time() - t0


def q5(vals):
    v = np.asarray(vals, float)
    return {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def eps_summary(res, feet, names=None):
    """{setting: {eps: {row: {stat: q5}}}} over ``feet`` (``names``: the result keys, default the design settings)."""
    S = {}
    for name in names or SETTINGS:
        S[name] = {}
        for i, e in enumerate(EPS_CURVE):
            recs = [res[f][name][i] for f in feet]
            d = {
                "joint_tight": q5([r["joint_tight"] for r in recs]), "joint_loose": q5([r["joint_loose"] for r in recs]), "joint_loose_vs_band": q5([r["joint_loose_vs_band"] for r in recs]),
                "surface_rms_mm": q5([r["surface_rms_mm"] for r in recs]), "surface_max_mm": q5([r["surface_max_mm"] for r in recs]), "n_at_bound": q5([r["n_at_bound"] for r in recs]),
                "n_var": recs[0]["n_var"], "n_converged": int(sum(r["converged"] for r in recs)), "n": len(recs),
                "half_sizes_vs_eps1": q5([r["n_size"] - res[f][name][EPS_CURVE.index(0.01)]["n_size"] for f, r in zip(feet, recs)]),
            }
            for row_ in ROW_NAME.values():
                d[row_] = {k: q5([r["rows"][row_][k] for r in recs]) for k in ("tight", "loose", "beyond_band_upper", "looseness_p10", "looseness_p50", "looseness_p90")}
                d[row_]["hi_band"], d[row_]["hi_design"] = recs[0]["rows"][row_]["hi_band"], recs[0]["rows"][row_]["hi_design"]
                # share of the true feet whose looseness exceeds x mm (x = what the laces / the upper can absorb: Δ_adj, to be measured);
                # Gaussian approximation of the allowance from its Monte-Carlo mean and sd
                d[row_]["share_looser_than_mm"] = {f"{x:g}": q5([float(norm.sf((r["rows"][row_]["hi_band"] + x - r["rows"][row_]["mean_allowance"]) / r["rows"][row_]["std_allowance"])) for r in recs]) for x in EXCEED_MM}
            S[name][str(e)] = d
    return S


def eps_md(S, title):
    lines = [f"\n**{title}**\n"]
    for row_ in ROW_NAME.values():
        lines.append(f"\n{row_}: looseness = last − foot − band upper limit (mm), median over the sampled true feet; P90; median over the {S['placeholder']['0.01']['n']} feet (min–max); violation rates vs the design's own limits\n")
        lines.append("| tight ε % | design | looseness median (mm) | looseness P90 (mm) | tight % | loose % (own limit) | beyond band upper limit % | joint tight % | joint loose % | surface rms (mm) | max (mm) | at bound |")
        lines.append("|---:|---|---|---|---|---|---|---|---|---|---|---|")
        for e in EPS_CURVE:
            for name in SETTINGS:
                d = S[name][str(e)]
                x = d[row_]
                c = lambda s, k=1: f"{s['median']:.{k}f} ({s['min']:.{k}f}–{s['max']:.{k}f})"  # noqa: E731
                pc = lambda s, k=1: f"{100 * s['median']:.{k}f} ({100 * s['min']:.{k}f}–{100 * s['max']:.{k}f})"  # noqa: E731
                mark = "**" if e in EPS_REPORT else ""
                lines.append(
                    f"| {mark}{100 * e:g}{mark} | {name} | {c(x['looseness_p50'])} | {c(x['looseness_p90'])} | {pc(x['tight'], 2)} | {pc(x['loose'])} | {pc(x['beyond_band_upper'])} | "
                    f"{pc(d['joint_tight'])} | {pc(d['joint_loose'])} | {c(d['surface_rms_mm'])} | {c(d['surface_max_mm'])} | {c(d['n_at_bound'], 0)} |"
                )
    lines.append("\nShare of the true feet (%) whose looseness (last − foot − band upper limit) exceeds x mm, i.e. that the laces / upper must absorb more than x (median over the feet; Gaussian approximation); placeholder design\n")
    lines.append("| row | tight ε % | " + " | ".join(f"x = {x:g}" for x in EXCEED_MD) + " |")
    lines.append("|---|---:|" + "---:|" * len(EXCEED_MD))
    for row_ in ROW_NAME.values():
        for e in EPS_REPORT:
            t = S["placeholder"][str(e)][row_]["share_looser_than_mm"]
            lines.append(f"| {row_} | {100 * e:g} | " + " | ".join(f"{100 * t[f'{x:g}']['median']:.1f}" for x in EXCEED_MD) + " |")
    return "\n".join(lines) + "\n"


def fig_eps(S_syn, S_f3d, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(16, 8.4))
    x = [100 * e for e in EPS_CURVE]
    col = {"BG": "tab:blue", "IG_GB": "tab:red"}
    for j, (S, ttl) in enumerate(((S_syn, "four synthetic feet (median; band = min–max)"), (S_f3d, "Foot3D scans, contact surface (median; band = quartiles)"))):
        lo_k, hi_k = ("min", "max") if j == 0 else ("q25", "q75")
        ax = axs[0, j]
        for row_ in ROW_NAME.values():
            for k, ls, lab in (("looseness_p50", "-", "median"), ("looseness_p90", "--", "P90")):
                y = [S["placeholder"][str(e)][row_][k]["median"] for e in EPS_CURVE]
                ax.plot(x, y, ls, color=col[row_], marker="o", ms=3, label=f"{row_} {lab} (placeholder design)")
                if k == "looseness_p90":
                    ax.fill_between(x, [S["placeholder"][str(e)][row_][k][lo_k] for e in EPS_CURVE], [S["placeholder"][str(e)][row_][k][hi_k] for e in EPS_CURVE], color=col[row_], alpha=0.10)
            ax.plot(x, [S["default"][str(e)][row_]["looseness_p50"]["median"] for e in EPS_CURVE], ":", color=col[row_], alpha=0.8, label=f"{row_} median (default design)")
            ax.axhline(S["placeholder"]["0.01"][row_]["hi_design"] - S["placeholder"]["0.01"][row_]["hi_band"], color=col[row_], lw=0.6, ls="-.", alpha=0.6)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.set_xlabel("tight-side ε (%)")
        ax.set_ylabel("looseness: last − foot − band upper limit (mm)")
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.25)
        ax = axs[1, j]
        for name, ls in (("default", ":"), ("placeholder", "-")):
            ax.plot(x, [100 * S[name][str(e)]["joint_loose"]["median"] for e in EPS_CURVE], ls, color="tab:orange", marker="o", ms=3, label=f"joint loose, {name}")
            ax.plot(x, [100 * S[name][str(e)]["joint_tight"]["median"] for e in EPS_CURVE], ls, color="tab:green", marker="s", ms=3, label=f"joint tight, {name}")
        ax.axhline(10, color="k", lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.set_xlabel("tight-side ε (%)")
        ax.set_ylabel("joint violation rate (%)")
        ax.grid(alpha=0.25)
        if j == 0:
            ax.legend(fontsize=7)
    for row_, sty in (("BG", "-"), ("IG_GB", "-")):
        ax = axs[0, 2]
        ax.plot(x, [100 * S_f3d["placeholder"][str(e)][row_]["beyond_band_upper"]["median"] for e in EPS_CURVE], sty, color=col[row_], marker="o", ms=3, label=f"{row_}, Foot3D")
        ax.plot(x, [100 * S_syn["placeholder"][str(e)][row_]["beyond_band_upper"]["median"] for e in EPS_CURVE], "--", color=col[row_], marker="^", ms=3, label=f"{row_}, synthetic")
    axs[0, 2].set_xscale("log")
    axs[0, 2].set_xticks([0.5, 1, 2, 5, 10, 20])
    axs[0, 2].set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    axs[0, 2].set_xlabel("tight-side ε (%)")
    axs[0, 2].set_ylabel("share of feet beyond the band upper limit (%)")
    axs[0, 2].set_title("laces / upper must absorb (placeholder design)", fontsize=9)
    axs[0, 2].grid(alpha=0.25)
    axs[0, 2].legend(fontsize=7)
    axs[1, 2].axis("off")
    h, lab = axs[0, 0].get_legend_handles_labels()
    axs[1, 2].legend(h, lab, loc="upper left", fontsize=8, title="left / middle top panels", title_fontsize=8, frameon=False)
    axs[1, 2].text(0, 0.30, "Placeholder slacks: BG +3.5 mm, IG_GB +3.7 mm\n(loose limits +7.5 / +10.7 mm over the foot;\ndash-dot lines in the top panels).\nΔ_adj (lace tightening, TPU upper stretch):\nNOT MEASURED — decides whether the\nfallback holds.", va="top", fontsize=9)
    fig.suptitle("Girths keep only the tight side: looseness of BG and IG_GB vs the tight-side ε (Gaussian tier, nominal σ)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main_eps(a):
    if a.replot:  # redraw the figure and the table from docs/alt_girth_slack_eps.json (no computation)
        rec = json.loads((OUT / "alt_girth_slack_eps.json").read_text(encoding="utf-8"))
        S_syn, S_f3d = rec["synthetic"], rec["foot3d"]
        (OUT / "alt_girth_slack_eps.md").write_text(eps_md(S_syn, "four synthetic feet") + eps_md(S_f3d, f"{rec['n_foot3d']} Foot3D scans (contact surface)"), encoding="utf-8")
        fig_eps(S_syn, S_f3d, D.FIGS / "alt_girth_slack_eps.png")
        return
    raw_runs = Path(a.raw).with_name("alt_girth_slack_eps_runs.json")
    if a.resummary:  # recompute the tables from the stored job records (no computation of the designs)
        res = json.loads(raw_runs.read_text(encoding="utf-8"))
        f3d, secs = [f for f in res if f.startswith("f3d_")], 0.0
    else:
        res, f3d, secs = compute_eps()
    print(f"eps sweep: {len(res)} feet in {secs:.0f} s")
    S_syn, S_f3d = eps_summary(res, FEET), eps_summary(res, f3d)
    rec = {
        "note": "girths keep only the tight side; placeholder slack BG +3.5 / IG_GB +3.7 mm over the band's upper limit; Gaussian tier; tight ε = EPS_CURVE; looseness = last − foot − band upper limit over the sampled true feet; aggregates only",
        "placeholder_slack_mm": PLACEHOLDER_SLACK, "eps_curve": list(EPS_CURVE), "eps_reported": list(EPS_REPORT),
        "synthetic": S_syn, "foot3d": S_f3d, "n_foot3d": len(f3d),
    }
    (OUT / "alt_girth_slack_eps.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    md = eps_md(S_syn, "four synthetic feet") + eps_md(S_f3d, f"{len(f3d)} Foot3D scans (contact surface)")
    (OUT / "alt_girth_slack_eps.md").write_text(md, encoding="utf-8")
    fig_eps(S_syn, S_f3d, D.FIGS / "alt_girth_slack_eps.png")
    try:
        pc = Path(FOOT3D_PERCASE)
        pc.parent.mkdir(parents=True, exist_ok=True)
        pc.write_text(json.dumps(with_environment({f: res[f] for f in f3d}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    except OSError as e:  # pragma: no cover
        print("per-scan file not written:", e)
    raw_runs.write_text(json.dumps(res, default=float), encoding="utf-8")
    print(md)


# ---------------------------------------------------------------------------------------------------------
# the same at the σ the part-1 evidence gives (decision thread 2026-10-16: "required accuracy against the evidence", paper C8)
# ---------------------------------------------------------------------------------------------------------

LEVEL_LABEL = {"nominal": "nominal σ (BG 2.6, IG_GB 2.6)", "regression": "regression route (BG 4.5, IG_GB 7.0)", "find_alone": "FIND alone (BG 8.2, IG_GB 8.9)"}
LEVEL_COLOUR = {"nominal": "tab:green", "regression": "tab:orange", "find_alone": "tab:red"}
DELTA_REPORT = (2.0, 3.5, 8.0)


def sigma_names():
    return [f"{lev}|{s}" for lev in SIGMA_LEVELS for s in SIGMA_SETTINGS]


def sigma_md(S, title):
    n = S[sigma_names()[0]]["0.01"]["n"]
    out = [f"\n**{title}** ({n} feet; median over the feet; Gaussian tier; the girths keep only the tight side = placeholder design, default design for comparison)\n"]
    for row_ in ROW_NAME.values():
        out.append(f"\n{row_}: looseness = last − foot − band upper limit (mm); share of the feet that the laces / upper cannot absorb (looseness above Δ_adj = {', '.join(f'{x:g}' for x in DELTA_REPORT)} mm)\n")
        out.append("| σ level | tight ε % | design | σ_tot (mm) | looseness median | P90 | tight viol. % | loose viol. % (own limit) | > Δ_adj 2 | 3.5 | 8 (%) | joint tight % | surface rms (mm) | at bound | converged |")
        out.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lev in SIGMA_LEVELS:
            for e in EPS_REPORT:
                for sname in SIGMA_SETTINGS:
                    d = S[f"{lev}|{sname}"][str(e)]
                    x = d[row_]
                    sh = x["share_looser_than_mm"]
                    sd_tot = SIGMA_LEVELS[lev][row_] if SIGMA_LEVELS[lev] else float("nan")
                    out.append(
                        f"| {lev} | {100 * e:g} | {sname} | {'' if sd_tot != sd_tot else f'{sd_tot:g}'} | {x['looseness_p50']['median']:+.1f} | {x['looseness_p90']['median']:+.1f} | {100 * x['tight']['median']:.2f} | {100 * x['loose']['median']:.1f} | "
                        f"{100 * sh['2']['median']:.1f} | {100 * sh['3.5']['median']:.1f} | {100 * sh['8']['median']:.1f} | {100 * d['joint_tight']['median']:.1f} | {d['surface_rms_mm']['median']:.1f} | {d['n_at_bound']['median']:.0f} | {d['n_converged']}/{d['n']} |"
                    )
    return "\n".join(out) + "\n"


def fig_sigma(S_syn, S_f3d, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(16, 8.6))
    x = [100 * e for e in EPS_CURVE]
    for j, row_ in enumerate(ROW_NAME.values()):  # top: looseness vs the tight ε, one panel per row (Foot3D; the synthetic feet agree)
        ax = axs[0, j]
        for lev in SIGMA_LEVELS:
            for k, ls, lab in (("looseness_p50", "-", "median"), ("looseness_p90", "--", "P90")):
                ax.plot(x, [S_f3d[f"{lev}|placeholder"][str(e)][row_][k]["median"] for e in EPS_CURVE], ls, color=LEVEL_COLOUR[lev], marker="o", ms=3, label=f"{LEVEL_LABEL[lev]}: {lab}")
        lo, hi = DELTA_ADJ_REFERENCE[row_]
        ax.axhspan(lo, hi, color="tab:blue", alpha=0.12, label=f"Δ_adj reference range {lo:g}–{hi:g} mm")
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.set_xlabel("tight-side ε (%)")
        ax.set_ylabel("looseness: last − foot − band upper limit (mm)")
        ax.set_title(f"{row_}: looseness vs tight ε at three σ levels (Foot3D, tight side kept)", fontsize=9)
        ax.grid(alpha=0.25)
    axs[0, 2].axis("off")
    h, lab = axs[0, 0].get_legend_handles_labels()
    axs[0, 2].legend(h, lab, loc="upper left", fontsize=8, frameon=False)
    # bottom: required accuracy against the evidence (ε = 1 %): the looseness by σ level (tight side kept), and σ_req against Δ_adj
    for j, row_ in enumerate(ROW_NAME.values()):
        ax = axs[1, j]
        levs = list(SIGMA_LEVELS)
        xs = np.arange(len(levs))
        med = [S_f3d[f"{lv}|placeholder"]["0.01"][row_]["looseness_p50"]["median"] for lv in levs]
        p90 = [S_f3d[f"{lv}|placeholder"]["0.01"][row_]["looseness_p90"]["median"] for lv in levs]
        ax.bar(xs, p90, 0.5, color="tab:blue", alpha=0.35, label="P90")
        ax.bar(xs, med, 0.5, color="tab:blue", label="median")
        lo, hi = DELTA_ADJ_REFERENCE[row_]
        ax.axhspan(lo, hi, color="tab:green", alpha=0.18, label=f"Δ_adj reference range {lo:g}–{hi:g} mm")
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{LEVEL_LABEL[lv].split(' (')[0]}\nσ {SIGMA_LEVELS[lv][row_] if SIGMA_LEVELS[lv] else 2.6:g} mm" for lv in levs], fontsize=8)
        ax.set_ylabel("looseness at tight ε = 1 % (mm)")
        ax.set_title(f"{row_}: looseness at the σ of the evidence (tight side kept)", fontsize=9)
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=7, loc="upper left")
    ax = axs[1, 2]
    d = np.linspace(0.0, 10.0, 101)
    ax.plot(d, [sigma_required(x) for x in d], color="k", lw=1.6, label="σ_req(Δ_adj), tight ε 1 %, loose ε 10 %")
    ax.plot(d, [sigma_required(x, eps_t=0.05) for x in d], color="k", lw=1.0, ls="--", label="σ_req(Δ_adj), tight ε 5 %")
    ax.axvspan(*DELTA_ADJ_REFERENCE["BG"], color="tab:blue", alpha=0.10, label="Δ_adj reference BG 2–8.1 mm")
    ax.axvspan(*DELTA_ADJ_REFERENCE["IG_GB"], color="tab:red", alpha=0.12, label="Δ_adj reference IG_GB 2–3.7 mm")
    for lev, c in (("nominal", "tab:green"), ("regression", "tab:orange"), ("find_alone", "tab:red")):
        for row_, ls in (("BG", "-"), ("IG_GB", ":")):
            v = SIGMA_LEVELS[lev][row_] if SIGMA_LEVELS[lev] else 2.6
            ax.hlines(v, 0, 10.0, color=c, ls=ls, lw=1.2)
            if lev != "nominal" or row_ == "BG":
                short = {"nominal": "nominal", "regression": "regress.", "find_alone": "FIND"}[lev]
                ax.text(10.15, v, f"{short}{'' if lev == 'nominal' else ' ' + row_} {v:g}", color=c, fontsize=7, va="center")
    ax.set_xlabel("Δ_adj: what the laces / upper absorb (mm)")
    ax.set_ylabel("σ of the girth (mm)")
    ax.set_title("σ_req against the σ of the evidence (σ_req below the line = met)", fontsize=9)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 14)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Girths keep only the tight side: looseness at the σ nominal, from the regression route and from FIND alone (Gaussian tier)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def sigma_required(delta, eps_t=0.01, eps_l=0.10, band_mm=7.0, row="ball_girth"):
    """σ of a girth (mm) at which the chance constraints (tight ε_t, loose ε_l, the manufacturing tolerance included) fit into the band
    (GB width 7 mm, BG and IG_GB alike; ``row`` / ``band_mm`` for another row) widened by ``delta`` on the loose side: the ``required_sigma`` formula of ``chance``."""
    from shoe_cavity.chance import ChanceConfig, z_gauss

    tol = float(ChanceConfig().tol_sd([row])[0])
    return float(np.sqrt(max(((band_mm + delta) / (z_gauss(eps_t) + z_gauss(eps_l))) ** 2 - tol**2, 0.0)))


def delta_adj_needed(sigma, eps_t=0.01, eps_l=0.10, band_mm=7.0, row="ball_girth"):
    """The inverse of ``sigma_required``: the widening of the loose side (mm; what the laces / upper must absorb) at which a girth of σ ``sigma`` fits
    the band under the chance constraints; negative when σ is already below the σ of the band as it stands."""
    from shoe_cavity.chance import ChanceConfig, z_gauss

    tol = float(ChanceConfig().tol_sd([row])[0])
    return float((z_gauss(eps_t) + z_gauss(eps_l)) * np.sqrt(sigma**2 + tol**2) - band_mm)


def main_sigma(a):
    raw_runs = Path(a.raw).with_name("alt_girth_slack_sigma_runs.json")
    if a.resummary:
        res = json.loads(raw_runs.read_text(encoding="utf-8"))
        f3d, secs = [f for f in res if f.startswith("f3d_")], 0.0
    else:
        res, f3d, secs = compute_eps(SIGMA_LEVELS, SIGMA_SETTINGS)
        raw_runs.write_text(json.dumps(res, default=float), encoding="utf-8")
    print(f"sigma-level sweep: {len(res)} feet in {secs:.0f} s")
    names = sigma_names()
    S_syn, S_f3d = eps_summary(res, FEET, names), eps_summary(res, f3d, names)
    rec = {
        "note": "girths keep only the tight side (placeholder slack BG +3.5 / IG_GB +3.7 mm over the band's upper limit) and the default design; Gaussian tier; design and evaluation at the same total σ of BG and IG_GB (the other rows nominal); aggregates only",
        "sigma_levels_mm": SIGMA_LEVELS, "placeholder_slack_mm": PLACEHOLDER_SLACK, "delta_adj_reference_mm": DELTA_ADJ_REFERENCE,
        "eps_curve": list(EPS_CURVE), "synthetic": S_syn, "foot3d": S_f3d, "n_foot3d": len(f3d),
        "sigma_required_mm": {f"delta_{x:g}": {"tight_1pct_loose_10pct": sigma_required(x), "tight_5pct_loose_10pct": sigma_required(x, eps_t=0.05)} for x in (0.0, 2.0, 3.5, 3.7, 8.0, 8.1)},
        "delta_adj_needed_mm": {lev: {q: delta_adj_needed(SIGMA_LEVELS[lev][q] if SIGMA_LEVELS[lev] else 2.6) for q in ("BG", "IG_GB")} for lev in SIGMA_LEVELS},
    }
    (OUT / "alt_girth_slack_sigma.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    md = sigma_md(S_f3d, f"{len(f3d)} Foot3D scans (contact surface)") + sigma_md(S_syn, "four synthetic feet")
    (OUT / "alt_girth_slack_sigma.md").write_text(md, encoding="utf-8")
    fig_sigma(S_syn, S_f3d, D.FIGS / "alt_girth_slack_sigma.png")
    if not a.resummary:
        try:
            pc = Path(FOOT3D_PERCASE.replace("alt_girth_slack_foot3d_percase", "alt_girth_slack_sigma_foot3d_percase"))
            pc.write_text(json.dumps(with_environment({f: res[f] for f in f3d}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        except OSError as e:  # pragma: no cover
            print("per-scan file not written:", e)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--slacks", default=",".join(f"{a:g}" for a in SLACKS))
    ap.add_argument("--eps", action="store_true", help="tight ε vs looseness at the placeholder slack (synthetic feet and Foot3D scans)")
    ap.add_argument("--replot", action="store_true", help="with --eps: redraw the figure and the table from docs/alt_girth_slack_eps.json")
    ap.add_argument("--sigma", action="store_true", help="the design and the looseness at the total σ of BG and IG_GB the part-1 evidence gives (nominal / regression route / FIND alone); with --resummary: from the stored job records")
    ap.add_argument("--resummary", action="store_true", help="with --eps: rebuild the summary from the stored job records next to --raw")
    ap.add_argument("--raw", default=str(OUT / "alt_girth_slack_runs.json"), help="the full job records of the computed settings (large; not meant for the repository)")
    a = ap.parse_args()
    if a.sigma:
        return main_sigma(a)
    if a.eps or a.replot:
        return main_eps(a)
    slacks = tuple(float(x) for x in a.slacks.split(","))
    raw = Path(a.raw)
    if a.compute:
        runs, secs = compute(slacks)
        raw.write_text(json.dumps(runs, default=float), encoding="utf-8")
        print(f"computed {len(runs)} settings in {secs:.0f} s")
    runs = json.loads(raw.read_text(encoding="utf-8"))
    T = table(runs)
    S = summarise(T)
    rec = {
        "note": "alternative design: loose limit of BG and IG_GB = band upper limit + a (placeholder); a = 0 is the default design; four synthetic feet, nominal σ",
        "slacks_mm": sorted(T), "summary": S,
        "per_foot": {str(a_): {m: {f: T[a_][m][f] for f in FEET} for m in T[a_]} for a_ in T},
    }
    (OUT / "alt_girth_slack.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    md = to_md(S)
    (OUT / "alt_girth_slack.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
