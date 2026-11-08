#!/usr/bin/env python3
"""Heel cup guard comparison (decision thread 2026-10-23): the wrap design with and without a guard on the heel cup, under heel shape errors.

    python scripts/summarize_heel_guard.py BASE.json --unguarded NOBIAS:P01:P02 LABEL=NOBIAS:P01:P02 ... [--stress LABEL=FILE ...]

``BASE`` is the run of the graded base last and of the unguarded wrap design without a bias; each ``LABEL`` names a guard variant and gives the
results of that variant (``wrap_eval.py --methods wrap``) under no bias and the two biases in the order ``NOBIAS.json:P01.json:P02.json``; the
unguarded runs under the same biases are named by ``--unguarded NOBIAS.json:P01.json:P02.json``. ``--stress`` takes runs under one larger bias, the
first of them the unguarded one.

Criterion: with both biases the mean area share of the heel zone pressed deeper than 2 mm is not above that of the graded base last (the same feet,
no bias), and the zones outside the heel (midfoot, forefoot, toes: pressed and loose area shares) are not worse than in the unguarded run under the
same bias by more than ``--tol`` (default 0.01) in the mean ("unchanged" read as "not made worse"; the largest absolute change, better or worse, is
printed as well, and ``--strict`` applies it to the criterion instead). When variants pass, the one with the lower mean heel-zone pressed share over
the two biases wins; a tie goes to the first listed.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

OUTSIDE = ("zone_midfoot", "zone_forefoot", "zone_toes")
HEADER = ("| 方案 | 偏差 | 后跟区 压 | 后跟区 松 | 穿透 RMS (mm) | 后跟杯 0–25 mm 压 | 后跟杯 0–25 mm 松 | 后跟杯 平均松量 (mm) | 比基础楦更差的脚 | 中足 压/松 | 前足 压/松 | 趾 压/松 | 摆位 dx | "
          "区外与不保护之差（最大变差 / 最大绝对变化） |")
SEP = "|" + "---|" * 14


def load(path):
    r = json.load(open(path))["feet"]
    return {k: v for k, v in r.items() if "error" not in v}


def col(res, feet, meth, *path):
    out = []
    for f in feet:
        v = res[f]["methods"][meth]
        for p in path:
            v = v[p]
        out.append(v)
    return np.array(out, float)


def emit(label, scenario, res, ref, unguarded):
    """Print the table row of one run; returns (mean heel pressed, number of feet worse than the graded last, worst worsening outside, worst change outside)."""
    ft = sorted(set(res) & set(ref) & set(unguarded))
    hp = col(res, ft, "wrap", "zone_heel", "pressed")
    gp = col(ref, ft, "graded", "zone_heel", "pressed")
    outs, dworse, dabs = [], 0.0, 0.0
    for z in OUTSIDE:
        p, l = col(res, ft, "wrap", z, "pressed").mean(), col(res, ft, "wrap", z, "loose").mean()
        outs.append(f"{p:.3f}/{l:.3f}")
        dp, dl = p - col(unguarded, ft, "wrap", z, "pressed").mean(), l - col(unguarded, ft, "wrap", z, "loose").mean()
        dworse, dabs = max(dworse, dp, dl), max(dabs, abs(dp), abs(dl))
    n_worse = int((hp > gp).sum())
    print(f"| {label} | {scenario} | {hp.mean():.3f} | {col(res, ft, 'wrap', 'zone_heel', 'loose').mean():.3f} | {col(res, ft, 'wrap', 'zone_heel', 'pressure_mm').mean():.2f} | "
          f"{col(res, ft, 'wrap', 'heel_detail', 'z0_25', 'pressed').mean():.3f} | {col(res, ft, 'wrap', 'heel_detail', 'z0_25', 'loose').mean():.3f} | "
          f"{col(res, ft, 'wrap', 'heel_detail', 'z0_25', 'mean').mean():+.2f} | {n_worse}/{len(ft)} | {' | '.join(outs)} | "
          f"{col(res, ft, 'wrap', 'placement', 'dx').mean():+.2f} | {dworse:.3f} / {dabs:.3f} |")
    return float(hp.mean()), n_worse, dworse, dabs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", help="BASE.json: unguarded, no bias (graded and wrap methods)")
    ap.add_argument("--unguarded", required=True, help="NOBIAS.json:P01.json:P02.json of the unguarded wrap design")
    ap.add_argument("variants", nargs="*", help="LABEL=NOBIAS.json:P01.json:P02.json")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--strict", action="store_true", help="outside the heel zone any change (better or worse) beyond --tol fails")
    ap.add_argument("--stress", nargs="+", metavar="LABEL=FILE.json", help="runs under one larger bias; the first is the unguarded one the others are compared with")
    ap.add_argument("--stress-name", default="压力偏差")
    ap.add_argument("--names", default="无偏,P01 类,P02 类", help="labels of the three bias scenarios, comma separated (the first is the run without bias)")
    a = ap.parse_args()
    ref = load(a.ref)
    feet = sorted(ref)
    graded = col(ref, feet, "graded", "zone_heel", "pressed").mean()
    names = tuple(a.names.split(","))
    unguarded = [load(p) for p in a.unguarded.split(":")]
    rows = [("不保护", unguarded)] + [(v.split("=", 1)[0], [load(p) for p in v.split("=", 1)[1].split(":")]) for v in a.variants]
    print(f"基础楦（分级）后跟区压>2 mm 面积比 {graded:.3f}（13 脚均值，无偏；偏差不改它）\n")
    print(HEADER)
    print(SEP)
    verdict = {}
    for label, runs in rows:
        ok_press, ok_out, means = True, True, []
        for k, (nm, res) in enumerate(zip(names, runs)):
            hm, _, dworse, dabs = emit(label, nm, res, ref, unguarded[k])
            if k > 0:
                ok_press &= hm <= graded
                means.append(hm)
            if label != "不保护":
                ok_out &= (dabs if a.strict else dworse) <= a.tol
        verdict[label] = (ok_press, ok_out, float(np.mean(means)) if means else float("nan"))
    print()
    for label, (p, o, m) in verdict.items():
        if label == "不保护":
            print(f"{label}：两类偏差下后跟区压均值 {m:.3f}，{'满足' if p else '不满足'}压 ≤ 基础楦")
        else:
            print(f"{label}：压 ≤ 基础楦 {'是' if p else '否'}；区外{'变化' if a.strict else '变差'} ≤ {a.tol} {'是' if o else '否'}；两类偏差后跟区压均值 {m:.3f}")
    passed = [(m, i, l) for i, (l, (p, o, m)) in enumerate(verdict.items()) if l != "不保护" and p and o]
    passed.sort(key=lambda t: (round(t[0], 3), t[1]))  # (a tie at three decimals goes to the variant listed first)
    print("\n通过判据的方案：" + (", ".join(l for _, _, l in passed) or "无") + ("；取 " + passed[0][2] if passed else ""))
    if a.stress:
        print(f"\n压力测试（{a.stress_name}）：同一判据；区外与该偏差下的不保护之差；基础楦 {graded:.3f}\n")
        print(HEADER)
        print(SEP)
        runs = {v.split("=", 1)[0]: load(v.split("=", 1)[1]) for v in a.stress}
        first = next(iter(runs))
        for label, res in runs.items():
            hm, _, dworse, _ = emit(label, a.stress_name, res, ref, runs[first])
            if label != first:
                print(f"\n{label}：压 ≤ 基础楦 {'是' if hm <= graded else '否'}；区外变差 {dworse:.3f}\n")


if __name__ == "__main__":
    main()
