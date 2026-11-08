#!/usr/bin/env python3
"""Paired comparison of the designs over several random draws of the reconstruction error, and the "one print" reading of it.

    python scripts/summarize_seeds.py --runs s1.json,s2.json,s3.json [--alt alt1.json,...] [--risk r1.json,r2.json,r3.json] [--boot 4000]

``--runs``: ``wrap_eval.py`` results (13 Foot3D feet each, one error draw per file; methods graded, scalar, wrap). ``--alt``: the same with the v2 scalar default (``--design alt``).
``--risk``: ``wrap_risk_check.py`` results of the same draws (predicted and realised pressing risk per foot).

Declared before the extra draws were looked at (the first draw had been seen):
* a realisation (foot, draw) is a *successful single print* when the covered area pressed deeper than 2 mm is ≤ 5 % and the area looser than 8 mm is ≤ 15 %
  (sensitivity: 3 % and 8 % pressed);
* the wrap design is counted as better than the scalar design when its mean pressed share is below half of the scalar one, its loose share is not higher, and it has the lower
  pressed share in at least 11 of 13 feet in every draw.
The release rule of the pre-print risk report is  predicted pressing risk ≤ θ  (θ over a grid); it is judged by the success rate among the released prints and the share released.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load(path):
    r = json.load(open(path))["feet"]
    return {k: v for k, v in r.items() if "error" not in v}


def getm(res, method, key):
    return {f: v["methods"][method]["all"][key] for f, v in res.items() if method in v["methods"]}


def boot_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--alt", default="")
    ap.add_argument("--risk", default="")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    runs = [load(p) for p in a.runs.split(",")]
    alts = [load(p) for p in a.alt.split(",")] if a.alt else []
    nd = len(runs)
    methods = ["graded", "scalar", "wrap"]
    cols = {m: {k: np.concatenate([[v for _, v in sorted(getm(r, m, k).items())] for r in runs]) for k in ("pressed", "loose", "pressure_mm", "excess")} for m in methods}
    if alts:
        cols["scalar_alt"] = {k: np.concatenate([[v for _, v in sorted(getm(r, "scalar", k).items())] for r in alts]) for k in ("pressed", "loose", "pressure_mm", "excess")}
    print(f"## {nd} 次误差抽样 × 13 脚 = {len(cols['wrap']['pressed'])} 个实现（对真脚评价，覆盖区面积加权）\n")
    print("| 设计 | 压脚>2mm 均值 [95% CI] | 中位 | 过松>8mm 均值 | 中位 | 穿透 RMS 中位 (mm) |")
    print("|---|---|---|---|---|---|")
    for m, c in cols.items():
        lo, hi = boot_ci(c["pressed"], a.boot)
        print(f"| {m} | {100*c['pressed'].mean():.1f} % [{100*lo:.1f}, {100*hi:.1f}] | {100*np.median(c['pressed']):.1f} % | {100*c['loose'].mean():.1f} % | {100*np.median(c['loose']):.1f} % | {np.median(c['pressure_mm']):.2f} |")
    print("\n### 配对差（wrap − 对照，同一只脚同一次抽样）\n")
    print("| 对照 | 压脚差均值 [95% CI] | 过松差均值 [95% CI] | wrap 压脚更低的实现 | 每次抽样里更低的脚数 |")
    print("|---|---|---|---|---|")
    for m in [k for k in cols if k != "wrap"]:
        dp = cols["wrap"]["pressed"] - cols[m]["pressed"]
        dl = cols["wrap"]["loose"] - cols[m]["loose"]
        lo, hi = boot_ci(dp, a.boot)
        lo2, hi2 = boot_ci(dl, a.boot)
        per = [int((dp[i * 13:(i + 1) * 13] < 0).sum()) for i in range(nd)]
        print(f"| {m} | {100*dp.mean():+.1f} pt [{100*lo:+.1f}, {100*hi:+.1f}] | {100*dl.mean():+.1f} pt [{100*lo2:+.1f}, {100*hi2:+.1f}] | {int((dp < 0).sum())}/{len(dp)} | {per} |")
    sc = cols["scalar"]
    wr = cols["wrap"]
    ok_a = wr["pressed"].mean() < 0.5 * sc["pressed"].mean()
    ok_b = wr["loose"].mean() <= sc["loose"].mean()
    ok_c = all((wr["pressed"][i * 13:(i + 1) * 13] < sc["pressed"][i * 13:(i + 1) * 13]).sum() >= 11 for i in range(nd))
    print(f"\n事先写下的“包裹设计优于标量设计”三条：压脚均值低于一半 {'满足' if ok_a else '不满足'}；过松不更高 {'满足' if ok_b else '不满足'}；每次抽样至少 11/13 脚更低 {'满足' if ok_c else '不满足'}。")
    print("\n### 一次打印成功率（压脚 ≤ P 且 过松 ≤ 15 %）\n")
    print("| 设计 | P = 3 % | P = 5 %（事先定） | P = 8 % | 只看压脚 ≤ 5 %（不管过松） |")
    print("|---|---|---|---|---|")
    for m, c in cols.items():
        r = [float(((c["pressed"] <= p) & (c["loose"] <= 0.15)).mean()) for p in (0.03, 0.05, 0.08)]
        print(f"| {m} | {100*r[0]:.0f} % | {100*r[1]:.0f} % | {100*r[2]:.0f} % | {100*float((c['pressed'] <= 0.05).mean()):.0f} % |")
    if a.risk:
        risks = [json.load(open(p))["feet"] for p in a.risk.split(",")]
        pred, real = [], []
        for r in risks:
            for f in sorted(r):
                if "error" in r[f]:
                    continue
                pred.append(r[f]["methods"]["wrap"]["pred"])
                real.append(r[f]["methods"]["wrap"]["real"])
        pred, real = np.array(pred), np.array(real)
        gp = np.array(cols["wrap"]["pressed"])[: len(pred)]
        gl = np.array(cols["wrap"]["loose"])[: len(pred)]
        succ = (gp <= 0.05) & (gl <= 0.15)
        from scipy.stats import spearmanr

        print(f"\n### 打印前风险报告当放行门（{len(pred)} 个实现）\n")
        print(f"预测风险均值 {100*pred.mean():.1f} %，实际越过让位量的面积均值 {100*real.mean():.1f} %，逐实现 Spearman(预测, 实际) = {spearmanr(pred, real)[0]:.2f}，Spearman(预测, 压脚>2mm) = {spearmanr(pred, gp)[0]:.2f}\n")
        print("| 放行门 θ（预测风险 ≤ θ） | 放行的比例 | 放行里的成功率 | 被拦的成功率 |")
        print("|---|---|---|---|")
        print(f"| 不设门 | 100 % | {100*succ.mean():.0f} % | – |")
        for th in (0.03, 0.02, 0.015, 0.01):
            rel = pred <= th
            print(f"| {100*th:g} % | {100*rel.mean():.0f} % | {100*succ[rel].mean() if rel.any() else float('nan'):.0f} % | {100*succ[~rel].mean() if (~rel).any() else float('nan'):.0f} % |")


if __name__ == "__main__":
    main()
