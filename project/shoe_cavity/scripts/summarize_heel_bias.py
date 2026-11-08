#!/usr/bin/env python3
"""Paired tables of the heel shape-bias runs of ``wrap_eval.py --heel-bias``.

    python scripts/summarize_heel_bias.py BASE.json LABEL=SCENARIO.json [LABEL=SCENARIO.json ...]

``BASE`` is the same evaluation without the bias (same feet, noise level and seed, so the random reconstruction error is the same draw);
every scenario is compared with it foot by foot. Per method: the heel zone (area share pressed deeper than 2 mm, loose beyond 8 mm,
penetration RMS, mean room), the heel cup in pieces (``heel_detail``: back / lateral / medial surface, height bands), the heel-width
allowance of the scalar quantity (last − true foot, band −2 … +2), the placement the true foot settles at and the toe room. Means over the
feet of the scenario, of the base and of the paired difference, and the number of feet that get worse (pressed share up by more than 0.02).
"""
from __future__ import annotations

import json
import sys

import numpy as np

METHODS = ("graded", "scalar", "wrap")
DETAIL = ("back", "lateral", "medial", "z0_25", "z25_50", "z50_200")
NAMES = {"back": "后面", "lateral": "外侧", "medial": "内侧", "z0_25": "高 0–25 mm", "z25_50": "高 25–50 mm", "z50_200": "高 >50 mm"}


def load(path):
    r = json.load(open(path))["feet"]
    return {k: v for k, v in r.items() if "error" not in v}


def get(res, feet, meth, path):
    out = []
    for f in feet:
        v = res[f]["methods"][meth]
        for p in path:
            v = v[p]
        out.append(v)
    return np.array(out, float)


def row(label, b, s, worse_up=True, tol=0.02, fmt="{:.3f}"):
    d = s - b
    n_worse = int((d > tol).sum()) if worse_up else int((d < -tol).sum())
    return f"| {label} | " + " | ".join(fmt.format(x) for x in (b.mean(), s.mean(), d.mean())) + f" | {n_worse}/{len(d)} |"


def table(base, scen, name):
    feet = sorted(set(base) & set(scen))
    print(f"\n### {name}（{len(feet)} 脚，与无偏同噪声配对）\n")
    om = {}
    for k in ("FL", "FW", "HW", "HPH", "BG", "IG", "IH"):
        a = [scen[f]["obs_minus_truth"].get(k) for f in feet]
        b = [base[f].get("obs_minus_truth", {}).get(k) for f in feet]
        if all(x is not None for x in a):
            om[k] = (np.mean(a), np.min(a), np.max(a), None if any(x is None for x in b) else np.mean(b))
    print("观测脚量到的量 − 真值（mm，均值 [最小, 最大]；括号内为无偏基线均值）：" + "；".join(
        f"{k} {v[0]:+.2f} [{v[1]:+.1f}, {v[2]:+.1f}]" + (f"（{v[3]:+.2f}）" if v[3] is not None else "") for k, v in om.items()) + "\n")
    for meth in METHODS:
        if meth not in scen[feet[0]]["methods"] or meth not in base[feet[0]]["methods"]:
            continue
        print(f"\n**{meth}**\n\n| 指标 | 无偏 | 有偏 | 差 | 变差脚数 |\n|---|---|---|---|---|")
        for key, label, up in (("pressed", "后跟区 压>2 mm 面积比", True), ("loose", "后跟区 松>8 mm 面积比", True), ("pressure_mm", "后跟区 穿透 RMS (mm)", True), ("mean", "后跟区 平均松量 (mm)", False)):
            print(row(label, get(base, feet, meth, ("zone_heel", key)), get(scen, feet, meth, ("zone_heel", key)), up, tol=0.02 if key != "mean" else 0.5))
        print(row("后跟区外：中足 压>2 mm 面积比", get(base, feet, meth, ("zone_midfoot", "pressed")), get(scen, feet, meth, ("zone_midfoot", "pressed"))))
        for g in DETAIL:
            try:
                b = get(base, feet, meth, ("heel_detail", g, "pressed"))
                s = get(scen, feet, meth, ("heel_detail", g, "pressed"))
                bm = get(base, feet, meth, ("heel_detail", g, "mean"))
                sm = get(scen, feet, meth, ("heel_detail", g, "mean"))
            except KeyError:
                continue
            print(row(f"后跟杯 {NAMES[g]}：压>2 mm 面积比", b, s))
            print(row(f"后跟杯 {NAMES[g]}：平均松量 (mm)", bm, sm, False, tol=0.5, fmt="{:+.2f}"))
        hb = get(base, feet, meth, ("allowance", "heel_width", "allowance"))
        hs = get(scen, feet, meth, ("allowance", "heel_width", "allowance"))
        ib = get(base, feet, meth, ("allowance", "heel_width", "inside"))
        i_s = get(scen, feet, meth, ("allowance", "heel_width", "inside"))
        print(row("HW 余量 楦−真脚 (mm，带 −2…+2)", hb, hs, False, tol=1.0, fmt="{:+.2f}") + f" 带内 {int(ib.sum())}→{int(i_s.sum())} 只")
        for key, label in (("dx", "摆位 dx (mm)"), ("dy", "摆位 dy (mm)"), ("yaw_deg", "摆位 偏转 (°)")):
            print(row(label, get(base, feet, meth, ("placement", key)), get(scen, feet, meth, ("placement", key)), tol=1e9, fmt="{:+.2f}"))
        print(row("后跟在楦底后端点后方 (mm)", get(base, feet, meth, ("pternion_behind_endpoint",)), get(scen, feet, meth, ("pternion_behind_endpoint",)), tol=1e9, fmt="{:+.2f}"))
        print(row("趾前余量 (mm)", get(base, feet, meth, ("toe_room",)), get(scen, feet, meth, ("toe_room",)), tol=1e9, fmt="{:+.2f}"))
        print(row("全表面 压>2 mm 面积比", get(base, feet, meth, ("all", "pressed")), get(scen, feet, meth, ("all", "pressed"))))


def main():
    base = load(sys.argv[1])
    for a in sys.argv[2:]:
        label, path = a.split("=", 1)
        table(base, load(path), label)


if __name__ == "__main__":
    main()
