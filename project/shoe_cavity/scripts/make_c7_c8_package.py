#!/usr/bin/env python3
"""Task 9: part-2 results package — C7 (measurement-uncertainty-driven chance-constrained cavity) and C8 (measurement accuracy
required by the allowance bands) as paper-ready tables and figures.

Stored data only (seconds): ``docs/M3_results.json`` (four synthetic development feet, main configuration, σ sweep) and
``docs/M3_foot3d_summary.json`` (Foot3D, aggregate statistics only) →
  docs/c7_c8/table_violation_modification.{csv,md,tex}   violation rates and last modification, tiers C1–C3 vs the three chance tiers
  docs/c7_c8/fig_c7_violation_vs_sigma.{png,pdf}          joint violation rate versus measurement σ
  docs/c7_c8/fig_c8_required_vs_assumed.{png,pdf}         required measurement σ per quantity versus the assumed σ
  docs/c7_c8/fig_c7_tradeoff.{png,pdf}                    violation rate versus last modification (needs tradeoff.json)

``--compute-tradeoff`` (CPU, ≈ 6 min, 4 processes): ε_tight sweep of the Gaussian tier and k sweep of the C3 baseline on the four
synthetic feet → docs/c7_c8/tradeoff.json.
``--deviation FOOT`` (CPU, ≈ 3 min): colour map of the last-surface deviation (designed minus graded base, along the base normal)
for C2, C3, the Gaussian and the scenario tier. FOOT = a synthetic foot → docs/c7_c8/fig_c7_last_deviation.{png,pdf};
FOOT = ``f3d_<case>`` (Foot3D, internal data) → /mnt/project-files/shoe_cavity/c7_c8_<case>/ only, never the repository.

Usage: python scripts/make_c7_c8_package.py [--compute-tradeoff] [--deviation regular]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

OUT = ROOT / "docs" / "c7_c8"
METHODS = ("c1", "c2", "c3", "gauss", "gauss_joint", "dr", "scenario")
LABEL = {"c1": "C1 section push", "c2": "C2 fixed offset", "c3": "C3 ±2σ dilate/erode", "gauss": "Gaussian (SOCP)", "gauss_joint": "Gaussian + Bonferroni", "dr": "Distribution-free", "scenario": "Scenario"}
KIND = {"c1": "baseline", "c2": "baseline", "c3": "baseline", "gauss": "chance", "gauss_joint": "chance", "dr": "chance", "scenario": "chance"}
FEET = list(D.FEET)
QNAME = {"ball_width": "ball width (BW)", "ball_girth": "ball girth (BG)", "instep_girth": "instep girth (IG_GB)", "heel_width": "heel width (HW)"}
FOOT3D_OUT = Path("/mnt/project-files/shoe_cavity")


def load():
    R = json.loads((ROOT / "docs" / "M3_results.json").read_text())
    F3 = json.loads((ROOT / "docs" / "M3_foot3d_summary.json").read_text())
    return R, F3


def save(fig, stem: Path):
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------------------------------------


def stat(v):
    v = np.asarray(v, float)
    return float(np.median(v)), float(v.min()), float(v.max())


def table_data(R, F3) -> list[dict]:
    """One record per tier: synthetic (median, min, max over the four development feet) and Foot3D (median, Q1, Q3 over the accepted scans)."""
    main = R["runs"]["main"]
    rows = []
    for m in METHODS:
        syn = [main[ft]["designs"][m] for ft in FEET]
        f3 = F3["methods"][m]
        rec = {"method": m, "label": LABEL[m], "kind": KIND[m]}
        rec["syn_tight"] = stat([d["mc"]["gauss"]["any_tight_with_toe"] for d in syn])
        rec["syn_loose"] = stat([d["mc"]["gauss"]["any_loose_with_toe"] for d in syn])
        rec["syn_rms"] = stat([d["deformation"]["surface_rms_mm"] for d in syn])
        rec["syn_max"] = stat([d["deformation"]["surface_max_mm"] for d in syn])
        rec["syn_atb"] = stat([d["deformation"]["n_at_bound"] for d in syn])
        g = lambda k: (f3[k]["median"], f3[k]["q25"], f3[k]["q75"])  # noqa: E731
        rec["f3d_tight"], rec["f3d_loose"] = g("joint_tight_gauss"), g("joint_loose_gauss")
        rec["f3d_rms"], rec["f3d_max"], rec["f3d_atb"] = g("surface_rms_mm"), g("surface_max_mm"), g("n_at_bound")
        rows.append(rec)
    return rows


def cell(t, pct=False, nd=1):
    f = (lambda x: f"{100 * x:.{nd}f}") if pct else (lambda x: f"{x:.{nd}f}")
    return f"{f(t[0])} ({f(t[1])}–{f(t[2])})"


def assumed_sigma_note(R) -> str:
    """The assumed total σ as run (incl. the ground term), read from the results, not retyped."""
    r = R["runs"]["main"]["regular"]
    vals = (r["toe"]["sigma_FL"], *(r["sigma"][q] for q in ("ball_width", "ball_girth", "instep_girth", "heel_width")))
    return "Assumed σ(FL, BW, BG, IG_GB, HW) = " + " / ".join(f"{v:.2f}" for v in vals) + " mm incl. the ground term"


def write_table(rows, n_scans: int, R):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = [
        ("Joint tight-side violation (%)", "tight", True, 1),
        ("Joint loose-side violation (%)", "loose", True, 1),
        ("Last modification, surface RMS (mm)", "rms", False, 1),
        ("Last modification, surface max (mm)", "max", False, 1),
        ("Variables at bound (of 75)", "atb", False, 0),
    ]
    # csv (numbers)
    lines = ["method,kind,population,metric,median,low,high"]
    for r in rows:
        for pop, pre in (("synthetic_4_feet", "syn"), ("foot3d_scans", "f3d")):
            for _, key, _, _ in cols:
                m, lo, hi = r[f"{pre}_{key}"]
                lines.append(f"{r['method']},{r['kind']},{pop},{key},{m:.6g},{lo:.6g},{hi:.6g}")
    (OUT / "table_violation_modification.csv").write_text("\n".join(lines) + "\n")
    # markdown
    head = "| Tier | " + " | ".join(c[0] for c in cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    md = ["**Synthetic development feet (n = 4): median (min–max)**\n", head]
    for r in rows:
        md.append(f"| {r['label']} | " + " | ".join(cell(r[f"syn_{k}"], p, nd) for _, k, p, nd in cols) + " |\n")
    md.append(f"\n**Foot3D scans (n = {n_scans}): median (Q1–Q3)**\n\n")
    md.append(head)
    for r in rows:
        md.append(f"| {r['label']} | " + " | ".join(cell(r[f"f3d_{k}"], p, nd) for _, k, p, nd in cols) + " |\n")
    md.append("\nTargets: tight side ≤ 1 % and loose side ≤ 10 % per quantity (the chance tiers constrain every row separately, so their joint rate over BW, BG, IG_GB, HW and the toe length is higher; the Bonferroni row splits ε over the rows to bound the joint tight-side rate near 1 %). "
              f"{assumed_sigma_note(R)}, ρ = 0.5; 10 000 Monte-Carlo true feet per design.\n")
    (OUT / "table_violation_modification.md").write_text("".join(md))
    # latex
    tex = ["\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n", "Tier & " + " & ".join(c[0].replace("%", "\\%") for c in cols) + " \\\\\n\\midrule\n"]
    for pre, title in (("syn", f"Synthetic development feet (n = 4), median (min--max)"), ("f3d", f"Foot3D scans (n = {n_scans}), median (Q1--Q3)")):
        tex.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        for r in rows:
            label = r["label"].replace("±", "$\\pm$").replace("σ", "$\\sigma$")  # (a backslash inside an f-string expression needs Python 3.12, requires-python is 3.10)
            tex.append(f"{label} & " + " & ".join(cell(r[f"{pre}_{k}"], p, nd).replace("–", "--") for _, k, p, nd in cols) + " \\\\\n")
        tex.append("\\midrule\n" if pre == "syn" else "")
    tex.append("\\bottomrule\n\\end{tabular}\n")
    (OUT / "table_violation_modification.tex").write_text("".join(tex))


# ---------------------------------------------------------------------------------------------------------
# figures from stored data
# ---------------------------------------------------------------------------------------------------------

COL = {"c1": "0.45", "c2": "tab:orange", "c3": "tab:green", "gauss": "tab:blue", "gauss_joint": "tab:cyan", "dr": "tab:purple", "scenario": "tab:red"}
STYLE = {"c1": ":", "c2": "--", "c3": "-.", "gauss": "-", "gauss_joint": "--", "dr": "-", "scenario": "-"}


def fig_sigma(R):
    main = R["runs"]["main"]
    scales = sorted(float(s) for s in main["regular"]["sweep"]["gauss"])
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4), sharex=True)
    for ax, (what, ttl, eps) in zip(axs, (("any_tight_with_toe", "joint tight-side violation", 0.01), ("any_loose_with_toe", "joint loose-side violation", 0.10))):
        for m in METHODS:
            Y = np.array([[main[ft]["sweep"][m][str(s)][what] for s in scales] for ft in FEET])
            ax.plot(scales, Y.mean(0), STYLE[m], color=COL[m], marker="o", ms=3.5, lw=1.5, label=LABEL[m])
            ax.fill_between(scales, Y.min(0), Y.max(0), color=COL[m], alpha=0.10, lw=0)
        ax.axhline(eps, color="k", lw=0.8, ls="--")
        ax.text(scales[-1], eps, f" ε = {eps:g}", va="bottom", ha="right", fontsize=7)
        ax.axvline(1.0, color="0.7", lw=0.8)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("measurement σ  ×  assumed σ")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
    axs[0].set_yscale("symlog", linthresh=0.01, linscale=0.4)  # the 1 % line of the tight side needs a stretched low range
    axs[0].set_yticks([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    axs[0].set_yticklabels(["0", "0.5 %", "1 %", "2 %", "5 %", "10 %", "20 %", "50 %", "100 %"], fontsize=7)
    axs[0].set_ylabel("Monte-Carlo violation rate")
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower center", ncol=len(METHODS), frameon=False)
    fig.suptitle("Violation rate versus measurement uncertainty (mean and range over four synthetic feet; every tier re-sized and re-solved at each σ)", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, OUT / "fig_c7_violation_vs_sigma")


def fig_required(R, F3):
    r = R["runs"]["main"]["regular"]
    qs = ["toe", "ball_width", "ball_girth", "instep_girth", "heel_width"]
    names = ["toe length\n(FL)"] + [QNAME[q].replace(" (", "\n(") for q in qs[1:]]
    sig = [r["toe"]["sigma_FL"]] + [r["sigma"][q] for q in qs[1:]]
    req_g = [r["toe"]["sigma_req_gauss"]] + [r["required_sigma_gauss"][q] for q in qs[1:]]
    req_d = [r["toe"]["sigma_req_dr"]] + [r["required_sigma_dr"][q] for q in qs[1:]]
    f3 = F3["required_sigma_gauss_median"]
    req_f3 = [np.nan] + [f3[q] for q in qs[1:]]
    x = np.arange(len(qs))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.bar(x - 1.5 * w, req_g, w, color="tab:blue", label="required σ, Gaussian (ε 1 % / 10 %)")
    ax.bar(x - 0.5 * w, req_d, w, color="tab:purple", label="required σ, distribution-free")
    ax.bar(x + 0.5 * w, req_f3, w, color="tab:cyan", label="required σ, Gaussian, Foot3D median")
    ax.bar(x + 1.5 * w, sig, w, color="tab:red", label="assumed σ of the first part (incl. ground term)")
    for xi, a, b in zip(x, sig, req_g):
        ax.text(xi + 1.5 * w, a + 0.05, f"{a / b:.2f}×", ha="center", va="bottom", fontsize=7, color="tab:red")
    for xi, d in zip(x, req_d):
        if d <= 0:  # the distribution-free (Cantelli) bound cannot be met at any σ for this band
            ax.text(xi - 0.5 * w, 0.04, "0*", ha="center", va="bottom", fontsize=7, color="tab:purple")
    for xi, v in zip(x, req_f3):
        if not np.isfinite(v):
            ax.text(xi + 0.5 * w, 0.04, "n/a", ha="center", va="bottom", fontsize=6.5, color="tab:cyan")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("σ (mm)")
    ax.set_xlabel("* the distribution-free bound cannot be met at any σ (required σ = 0);  n/a: not evaluated on the Foot3D scans", fontsize=7)
    ax.set_ylim(0, 3.7)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Required measurement σ (GB/T 3293-2017 allowance bands) versus assumed σ; label: assumed ÷ required Gaussian", fontsize=8)
    fig.tight_layout()
    save(fig, OUT / "fig_c8_required_vs_assumed")


def fig_tradeoff():
    p = OUT / "tradeoff.json"
    if not p.exists():
        print("  no tradeoff.json (run --compute-tradeoff): trade-off figure skipped")
        return
    T = json.loads(p.read_text())
    R, _ = load()
    main = R["runs"]["main"]
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.5))
    for ax, (what, ttl, eps) in zip(axs, (("tight", "joint tight-side violation", 0.01), ("loose", "joint loose-side violation", 0.10))):
        for series, col, lab, mk in (("gauss_eps", "tab:blue", "Gaussian tier, ε_tight ∈ {0.2 … 20} %", "o"), ("c3_k", "tab:green", "C3 baseline, k ∈ {0 … 4}", "s")):
            xs = sorted({e["param"] for e in T[series]})
            X = np.array([np.mean([e["rms"] for e in T[series] if e["param"] == v]) for v in xs])
            Y = np.array([np.mean([e[what] for e in T[series] if e["param"] == v]) for v in xs])
            ax.plot(X, Y, "-", marker=mk, color=col, ms=4, label=lab)
        for m in ("c1", "c2", "dr", "scenario"):
            X = np.mean([main[ft]["designs"][m]["deformation"]["surface_rms_mm"] for ft in FEET])
            Y = np.mean([main[ft]["designs"][m]["mc"]["gauss"][f"any_{what}_with_toe"] for ft in FEET])
            ax.plot([X], [Y], marker="^", ls="", color=COL[m], ms=7, label=LABEL[m], clip_on=False)
        ax.axhline(eps, color="k", lw=0.8, ls="--")
        ax.set_xlabel("last modification, surface RMS (mm)")
        ax.set_title(ttl, fontsize=9)
        ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
        ax.set_yticklabels(["0", "0.5 %", "1 %", "2 %", "5 %", "10 %", "20 %", "50 %", "100 %"], fontsize=7)
        ax.grid(alpha=0.25)
    axs[0].set_ylabel("violation rate (mean of 4 synthetic feet)")
    axs[1].legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    save(fig, OUT / "fig_c7_tradeoff")


# ---------------------------------------------------------------------------------------------------------
# trade-off sweeps (compute)
# ---------------------------------------------------------------------------------------------------------

EPS = (0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002)
KS = (0.0, 1.0, 2.0, 3.0, 4.0)


def tradeoff_job(foot: str):
    from shoe_cavity.chance import ChanceConfig
    from shoe_cavity.config import ShoeConfig

    cfg = ShoeConfig()
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    _, _, case = D.build_case(foot, cfg, ch)
    out = {"gauss_eps": [], "c3_k": []}
    warm: dict = {}
    for e in EPS:
        r = case.run("gauss", ch=replace(ch, eps_tight=e), warm=warm, evaluate=False)
        case.evaluate(r, ch=replace(ch, eps_tight=e), kinds=("gauss",), seed=777)
        mc = r.mc["gauss"]
        out["gauss_eps"].append({"foot": foot, "param": e, "tight": mc["any_tight_with_toe"], "loose": mc["any_loose_with_toe"], "rms": r.design.deformation["surface_rms_mm"], "max": r.design.deformation["surface_max_mm"]})
    for k in KS:
        r = case.run("c3", ch=replace(ch, c3_k=k), warm=warm, evaluate=False)
        case.evaluate(r, ch=replace(ch, c3_k=k), kinds=("gauss",), seed=777)
        mc = r.mc["gauss"]
        out["c3_k"].append({"foot": foot, "param": k, "tight": mc["any_tight_with_toe"], "loose": mc["any_loose_with_toe"], "rms": r.design.deformation["surface_rms_mm"], "max": r.design.deformation["surface_max_mm"]})
    print(f"  tradeoff {foot} done", flush=True)
    return out


def compute_tradeoff():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(tradeoff_job, FEET))
    T = {"gauss_eps": [e for r in res for e in r["gauss_eps"]], "c3_k": [e for r in res for e in r["c3_k"]], "feet": FEET, "eps": list(EPS), "ks": list(KS), "runtime_s": time.time() - t0}
    (OUT / "tradeoff.json").write_text(json.dumps(with_environment(T), indent=1))
    print(f"tradeoff.json written ({T['runtime_s']:.0f} s)")


# ---------------------------------------------------------------------------------------------------------
# last-surface deviation colour map
# ---------------------------------------------------------------------------------------------------------


VMAX = 8.0


def deviation_maps(foot: str):
    from shoe_cavity.chance import ChanceConfig
    from shoe_cavity.config import ShoeConfig
    from shoe_cavity.printable.checks import vertex_normals
    from shoe_cavity.printable.render import draw_scalar_mesh

    real = foot.startswith("f3d_")
    out = FOOT3D_OUT / f"c7_c8_{foot[4:]}" if real else OUT
    out.mkdir(parents=True, exist_ok=True)
    cfg = ShoeConfig()
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    _, _, case = D.build_case(foot, cfg, ch, "contact" if real else "scene")
    warm: dict = {}
    tiers = ("c2", "c3", "gauss", "scenario")
    views = (("medial", -90, 8), ("lateral", 90, 8), ("top", -90, 82))
    fig, axs = plt.subplots(len(tiers), len(views), figsize=(3.4 * len(views) + 0.9, 1.6 * len(tiers) + 0.5))
    fig.subplots_adjust(left=0.07, right=0.88, top=0.92, bottom=0.01, hspace=0.04, wspace=0.02)
    stats = {}
    mapper = None
    for i, m in enumerate(tiers):
        r = case.run(m, warm=warm, evaluate=False)
        lat0 = r.prepared.grade.lattice
        lat1 = r.prepared.ffd.apply(r.design.d)
        V0, F = lat0.to_mesh(160, 240)
        V1, _ = lat1.to_mesh(160, 240)
        disp = V1 - V0
        dn = np.einsum("ij,ij->i", disp, vertex_normals(V0, F))
        stats[m] = {"rms_mm": float(np.sqrt(np.mean(dn**2))), "max_abs_mm": float(np.abs(dn).max()), "n_size": float(r.size.n_size)}
        for j, (name, az, el) in enumerate(views):
            ax = axs[i, j]
            mapper = draw_scalar_mesh(ax, V0, F, dn, az, el, "coolwarm", -VMAX, VMAX, cell=0.0)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.text(-0.02, 0.5, f"{LABEL[m]}\nRMS {stats[m]['rms_mm']:.1f} mm, max {stats[m]['max_abs_mm']:.1f} mm", transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7)
    cb = fig.colorbar(mapper, cax=fig.add_axes([0.905, 0.25, 0.015, 0.5]))
    cb.set_label(f"normal displacement of the optimised last from the graded base (mm, saturated at ±{VMAX:g})\nred: outward / more room, blue: inward / tighter", fontsize=6.5)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"Last-surface modification of the four designs ({'Foot3D case' if real else foot + ' foot'}, nominal assumed σ)", fontsize=9)
    save(fig, out / "fig_c7_last_deviation")
    (out / "last_deviation_stats.json").write_text(json.dumps(with_environment(stats), indent=1))
    print(f"deviation maps → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute-tradeoff", action="store_true")
    ap.add_argument("--deviation", default=None, metavar="FOOT")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.compute_tradeoff:
        compute_tradeoff()
    if args.deviation:
        deviation_maps(args.deviation)
        return
    R, F3 = load()
    write_table(table_data(R, F3), F3["n_scans"], R)
    fig_sigma(R)
    fig_required(R, F3)
    fig_tradeoff()
    print("c7/c8 package written to", OUT)


if __name__ == "__main__":
    main()
