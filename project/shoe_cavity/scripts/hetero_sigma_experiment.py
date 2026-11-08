#!/usr/bin/env python3
"""Task 9b: does allocating the margin row by row by σ (the Gaussian tier, and C3 with one k) beat a σ-blind margin?

Both the Gaussian tier and C3 already put a σ-proportional margin on every row (Gaussian: z·σ_tot, C3: k·σ_meas, so the
Gaussian tier is C3 with side-specific multipliers plus the manufacturing tolerance), so they are tested against each other
and against the same designs made with a pooled σ (every row gets the same σ̄ = the rms of the assumed row σ's: a σ-blind
margin). The designs see one uncertainty model, the Monte-Carlo evaluation another (the "true" one), so the experiment
answers: what does it cost, in last modification and in violation rate, not to know that the rows differ?

Uncertainty family (rows FL, BW, BG, IG_GB, HW, IH; the rest follow their assumed σ): σ_i(h) = c_h · σ_i^h with c_h chosen so
that the rms over the six rows stays at the assumed σ̄ — h = 0 homoscedastic, h = 1 the assumed values, h = 2 a wider spread —
equicorrelated with ρ = 0.5. Correlation: the designs are made from the marginal (per-row) chance constraints and do not use
ρ, so ρ is varied at evaluation only (same designs, ρ = 0 … 0.9).

CPU, ≈ 10 min on 4 processes (4 synthetic feet) → docs/c7_c8/hetero_sigma.json, docs/c7_c8/fig_c7_hetero_sigma.{png,pdf}.

Usage: python scripts/hetero_sigma_experiment.py [--compute] [--plot]   (default: --plot when the JSON exists)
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
from shoe_cavity.chance import Posterior  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

OUT = ROOT / "docs" / "c7_c8"
FEET = list(D.FEET)
ROWS = ("FL", "BW", "BG", "IG_GB", "HW", "IH")  # quantities that carry a band (the toe allowance is FL)
LEVELS = (0.0, 1.0, 2.0)
LEVEL_NAME = {0.0: "equal σ (h = 0)", 1.0: "assumed σ (h = 1)", 2.0: "wider spread (h = 2)"}
RHO = 0.5
RHOS = (0.0, 0.25, 0.5, 0.75, 0.9)
EPS = (0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002)
KS = (0.0, 1.0, 2.0, 3.0, 4.0)
TARGETS = (0.05, 0.01)  # joint tight-side violation targets of the summary


def make_post(base: Posterior, h: float, rho: float = RHO) -> Posterior:
    """Same mean as ``base``; σ_i(h) = c_h σ_i^h (rms over ROWS fixed at the assumed value), equicorrelated with ρ."""
    sd0 = np.sqrt(np.diag(base.cov))
    idx = [base.names.index(n) for n in ROWS]
    bar = float(np.sqrt(np.mean(sd0[idx] ** 2)))
    if h == 0.0:
        sd = np.full_like(sd0, bar)
    else:
        raw = sd0**h
        sd = raw * bar / float(np.sqrt(np.mean(raw[idx] ** 2)))
    C = rho * np.ones((len(sd), len(sd))) + (1.0 - rho) * np.eye(len(sd))
    return Posterior(base.names, base.mean.copy(), np.outer(sd, sd) * C, None, f"hetero h={h:g} rho={rho:g}")


def crossing(x, y, target: float):
    """Smallest x at which the (descending-ish) curve y(x) reaches ``target``: interpolation between the neighbouring points
    (log-linear; linear when the next point is 0); the first x if the curve starts at or below it; None if it never gets there."""
    pts = sorted(zip(x, y))
    if pts and pts[0][1] <= target:
        return float(pts[0][0])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if y0 > target >= y1:
            f = (y0 - target) / (y0 - y1) if y1 <= 0 else (np.log(y0) - np.log(target)) / (np.log(y0) - np.log(y1))
            return float(x0 + f * (x1 - x0))
    return None


def job(foot: str):
    from shoe_cavity.chance import ChanceConfig
    from shoe_cavity.config import ShoeConfig

    cfg = ShoeConfig()
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    _, _, case = D.build_case(foot, cfg, ch)
    base = case.post
    warm: dict = {}
    rec = {"curves": [], "rho": []}

    def row(r, true, extra):
        mc = r.mc["gauss"]
        return {"foot": foot, **extra, "tight": mc["any_tight_with_toe"], "loose": mc["any_loose_with_toe"], "rms": r.design.deformation["surface_rms_mm"], "max": r.design.deformation["surface_max_mm"]}

    pooled = make_post(base, 0.0)
    for h in LEVELS:
        true = make_post(base, h)
        for design in ("aware", "pooled"):
            if h == 0.0 and design == "pooled":
                continue  # equal σ: nothing to be blind to
            dpost = true if design == "aware" else pooled
            for e in EPS:
                c = replace(ch, eps_tight=e)
                r = case.run("gauss", post=dpost, ch=c, warm=warm, evaluate=False)
                case.evaluate(r, post=true, ch=c, kinds=("gauss",), seed=777)
                rec["curves"].append(row(r, true, {"h": h, "design": design, "method": "gauss", "param": e}))
            for k in KS:
                c = replace(ch, c3_k=k)
                r = case.run("c3", post=dpost, ch=c, warm=warm, evaluate=False)
                case.evaluate(r, post=true, ch=c, kinds=("gauss",), seed=777)
                rec["curves"].append(row(r, true, {"h": h, "design": design, "method": "c3", "param": k}))
    # correlation: the same designs (assumed σ, ε_tight 1 %), evaluated under different ρ
    for method in ("gauss", "gauss_joint"):
        r = case.run(method, post=make_post(base, 1.0, RHO), ch=ch, warm=warm, evaluate=False)
        for rho in RHOS:
            case.evaluate(r, post=make_post(base, 1.0, rho), ch=ch, kinds=("gauss",), seed=777)
            rec["rho"].append(row(r, None, {"method": method, "rho": rho}))
    print(f"  hetero {foot} done", flush=True)
    return rec


def compute():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(job, FEET))
    T = {"curves": [e for r in res for e in r["curves"]], "rho": [e for r in res for e in r["rho"]], "feet": FEET, "levels": list(LEVELS), "eps": list(EPS), "ks": list(KS),
         "rhos": list(RHOS), "rho_default": RHO, "rows": list(ROWS), "runtime_s": time.time() - t0}
    (OUT / "hetero_sigma.json").write_text(json.dumps(with_environment(T), indent=1))
    print(f"hetero_sigma.json written ({T['runtime_s']:.0f} s)")


def curve(T, h, design, method):
    ps = sorted({e["param"] for e in T["curves"] if e["h"] == h and e["design"] == design and e["method"] == method})
    out = []
    for p in ps:
        es = [e for e in T["curves"] if e["h"] == h and e["design"] == design and e["method"] == method and e["param"] == p]
        out.append((p, float(np.mean([e["rms"] for e in es])), float(np.mean([e["tight"] for e in es])), float(np.mean([e["loose"] for e in es]))))
    return out


def summary(T):
    """Per (h, design, method): last modification (surface RMS, mm) at which the joint tight-side violation reaches each target."""
    rows = []
    for h in T["levels"]:
        for design in ("aware", "pooled"):
            for method in ("gauss", "c3"):
                c = curve(T, h, design, method)
                if not c:
                    continue
                x, t = [r[1] for r in c], [r[2] for r in c]
                rows.append({"h": h, "design": design, "method": method, **{f"rms_at_{int(100 * tg)}pct": crossing(x, t, tg) for tg in TARGETS}})
    return rows


def plot(T):
    fig, axs = plt.subplots(2, len(T["levels"]), figsize=(10.5, 6.0), sharex=True)
    sty = {("gauss", "aware"): ("tab:blue", "-", "o", "Gaussian, row σ"), ("gauss", "pooled"): ("tab:blue", "--", "o", "Gaussian, pooled σ"),
           ("c3", "aware"): ("tab:green", "-", "s", "C3 (one k), row σ"), ("c3", "pooled"): ("tab:green", "--", "s", "C3 (one k), pooled σ")}
    for j, h in enumerate(T["levels"]):
        for i, (col, ttl, tg) in enumerate(((2, "joint tight-side violation", 0.01), (3, "joint loose-side violation", 0.10))):
            ax = axs[i, j]
            for (method, design), (c, ls, mk, lab) in sty.items():
                cv = curve(T, h, design, method)
                if not cv:
                    continue
                if h == 0.0 and design == "pooled":
                    continue
                lab2 = lab if h != 0.0 else lab.replace(", row σ", " (σ equal in every row)")
                ax.plot([r[1] for r in cv], [r[col] for r in cv], ls, color=c, marker=mk, ms=3.5, lw=1.3, label=lab2)
            ax.axhline(tg, color="k", lw=0.7, ls=":")
            ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0])
            ax.set_yticklabels(["0", "1 %", "5 %", "10 %", "20 %", "50 %", "100 %"], fontsize=7)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(LEVEL_NAME[h], fontsize=9)
            if j == 0:
                ax.set_ylabel(ttl + "\n(mean of 4 synthetic feet)", fontsize=8)
            if i == 1:
                ax.set_xlabel("last modification, surface RMS (mm)", fontsize=8)
    h_, l_ = [], []
    for ax in axs.ravel():
        for a, b in zip(*ax.get_legend_handles_labels()):
            if b not in l_:
                h_.append(a)
                l_.append(b)
    fig.legend(h_, l_, fontsize=7, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Row-wise σ margins versus a σ-blind (pooled) margin, same rms σ; evaluation against the true σ, ρ = 0.5", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_c7_hetero_sigma.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def rho_table(T):
    out = []
    for method in ("gauss", "gauss_joint"):
        for rho in T["rhos"]:
            es = [e for e in T["rho"] if e["method"] == method and e["rho"] == rho]
            out.append({"method": method, "rho": rho, "tight": float(np.mean([e["tight"] for e in es])), "loose": float(np.mean([e["loose"] for e in es]))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if args.compute:
        compute()
    p = OUT / "hetero_sigma.json"
    if (args.plot or args.compute or p.exists()) and p.exists():
        T = json.loads(p.read_text())
        plot(T)
        S = summary(T)
        R = rho_table(T)
        (OUT / "hetero_sigma_summary.json").write_text(json.dumps(with_environment({"rms_at_target": S, "rho": R, "targets": list(TARGETS)}), indent=1))
        print("hetero figure and summary written")
        for r in S:
            print(r)
        for r in R:
            print(r)


if __name__ == "__main__":
    main()
