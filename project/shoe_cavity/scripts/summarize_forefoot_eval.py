#!/usr/bin/env python3
"""Forefoot paired comparison (forefoot interface, section 4): the wrap design as it is (v2) against D (the observed forefoot pulled towards a simulated top-view
photo outline) and D with the toe planes relaxed (D+R, ``--toe-weight``), the same noise draw and the same toe error of the observed foot.

    python scripts/summarize_forefoot_eval.py SCENARIO=V2.json:D.json[:DR.json ...] [SCENARIO=...]  [--labels v2,D,D+R3(5)] [--tol 0.01]

``V2.json`` is the first of each scenario, the others are compared with it (``wrap_eval.py --methods wrap`` results, 13 Foot3D feet; per-foot numbers stay in the
shared folder, not in the repository). Criterion written down before the runs (the forefoot interface, section 4.4), read per scenario against v2:

* the area share pressed deeper than 2 mm in the forefoot zone and in the toe zone: the mean does not go up by more than ``--tol``;
* the other zones (heel, midfoot): pressed and loose shares do not get worse by more than ``--tol`` in the mean;
* not more than 2 of the 13 feet get worse in the forefoot or the toe zone (pressed up by more than ``--tol``);
* no banded quantity (toe allowance, ball width, ball girth, instep girth, heel width) leaves its band on the true foot where it was inside with v2;
* for D: the mean outline residual after the warp is not above the σ of the photo outline the run assumed.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

ZONES = ("zone_heel", "zone_midfoot", "zone_forefoot", "zone_toes")
FORE = ("zone_forefoot", "zone_toes")
OTHER = ("zone_heel", "zone_midfoot")
BANDED = ("toe_allowance", "ball_width", "ball_girth", "instep_girth", "heel_width")
SIDES = ("side_medial", "side_lateral", "side_front")


def load(path):
    with open(path) as fh:
        r = json.load(fh)["feet"]
    return {k: v for k, v in r.items() if "error" not in v}


def col(res, feet, *path):
    out = []
    for f in feet:
        v = res[f]["methods"]["wrap"]
        for p in path:
            v = v[p]
        out.append(v)
    return np.array(out, float)


def inside(res, feet, name):
    return np.array([bool(res[f]["methods"]["wrap"]["allowance"].get(name, {}).get("inside")) for f in feet])


def row(label, res, feet):
    cells = []
    for z in (*ZONES, "all"):
        cells.append(f"{col(res, feet, z, 'pressed').mean():.3f}/{col(res, feet, z, 'loose').mean():.3f}")
    sides = " ".join(f"{col(res, feet, s, 'pressed').mean():.3f}" for s in SIDES)
    return f"| {label} | " + " | ".join(cells) + f" | {sides} | {col(res, feet, 'all', 'pressure_mm').mean():.2f} |"


def verdict(res, ref, feet, tol, sigma_photo):
    d = {}
    d["fore_dp"] = {z: float(col(res, feet, z, "pressed").mean() - col(ref, feet, z, "pressed").mean()) for z in FORE}
    d["other_worse"] = max(float(col(res, feet, z, k).mean() - col(ref, feet, z, k).mean()) for z in OTHER for k in ("pressed", "loose"))
    worse = np.zeros(len(feet), bool)
    for z in FORE:
        worse |= (col(res, feet, z, "pressed") - col(ref, feet, z, "pressed")) > tol
    d["n_worse"] = int(worse.sum())
    left = {n: int((inside(ref, feet, n) & ~inside(res, feet, n)).sum()) for n in BANDED}
    d["left_band"] = {n: c for n, c in left.items() if c}
    d["entered_band"] = {n: c for n, c in ((n, int((~inside(ref, feet, n) & inside(res, feet, n)).sum())) for n in BANDED) if c}
    d["left_margin"] = []  # (band quantity, how far outside its band the quantity is now, mm) of every quantity that left its band
    for n in BANDED:
        for f, was, now in zip(feet, inside(ref, feet, n), inside(res, feet, n)):
            if was and not now:
                a = res[f]["methods"]["wrap"]["allowance"][n]
                d["left_margin"].append((n, round(max(a["lo"] - a["allowance"], a["allowance"] - a["hi"]), 2)))
    dall = col(res, feet, "all", "pressed") - col(ref, feet, "all", "pressed")  # per foot, all covered samples
    d["all_dp"] = {"mean": float(dall.mean()), "median": float(np.median(dall)), "better": int((dall < -0.005).sum()), "worse": int((dall > 0.005).sum()),
                   "largest_worsening": [(feet[i], round(float(dall[i]), 3)) for i in np.argsort(-dall)[:2] if dall[i] > 0.005]}
    info = [res[f].get("forefoot_d_info") for f in feet]
    if all(i is not None for i in info):
        d["rms_before"] = float(np.mean([i["rms_before"] for i in info]))
        d["rms_after"] = float(np.mean([i["rms_after"] for i in info]))
        d["applied"] = int(sum(bool(i["applied"]) for i in info))
        d["max_shift"] = float(np.max([i["max_shift"] for i in info]))
        d["sigma_photo"] = sigma_photo
    d["pass"] = (all(v <= tol for v in d["fore_dp"].values()) and d["other_worse"] <= tol and d["n_worse"] <= 2 and not d["left_band"]
                 and ("rms_after" not in d or d["rms_after"] <= sigma_photo))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+", help="NAME=V2.json:VARIANT.json[:VARIANT2.json ...]")
    ap.add_argument("--labels", default="v2,D,D+R", help="comma list: the label of the first file (v2) and of each variant")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--sigma-photo", type=float, default=0.75, help="σ of the photo outline the runs assumed (mm), the bound of the D residual")
    a = ap.parse_args()
    labels = a.labels.split(",")
    for sc in a.scenarios:
        name, files = sc.split("=", 1)
        runs = [load(p) for p in files.split(":")]
        feet = sorted(set.intersection(*(set(r) for r in runs)))
        print(f"\n### {name}（{len(feet)} 只脚；每格 压>2 mm / 松>8 mm 面积比，均值）\n")
        print("| 方案 | 后跟 | 中足 | 前足 | 趾区 | 全部 | 内侧压 | 外侧压 | 前壁压 | 穿透 RMS (mm) |")
        print("|" + "---|" * 10)
        for lab, r in zip(labels, runs):
            print(row(lab, r, feet))
        for lab, r in zip(labels[1:], runs[1:]):
            d = verdict(r, runs[0], feet, a.tol, a.sigma_photo)
            fd = ", ".join(f"{z[5:]} {v:+.3f}" for z, v in d["fore_dp"].items())
            extra = (f"；轮廓残差 {d['rms_before']:.2f} → {d['rms_after']:.2f} mm（应用 {d['applied']}/{len(feet)}，最大位移 {d['max_shift']:.1f} mm）"
                     if "rms_after" in d else "")
            print(f"\n- {lab} 对 {labels[0]}：前足/趾区压 {fd}；其他区（后跟、中足）最大变差 {d['other_worse']:+.3f}；变差的脚 {d['n_worse']}/{len(feet)}；"
                  f"全部区压逐脚变化 均值 {d['all_dp']['mean']:+.3f}、中位 {d['all_dp']['median']:+.3f}，改善 {d['all_dp']['better']} 脚、变差 {d['all_dp']['worse']} 脚（变差最大 {d['all_dp']['largest_worsening'] or '无'}）；"
                  f"出带 {d['left_band'] or '无'}（超出量 mm {[m for _, m in d['left_margin']] or '无'}），进带 {d['entered_band'] or '无'}{extra}；**{'满足' if d['pass'] else '不满足'}采用条件**")


if __name__ == "__main__":
    main()
