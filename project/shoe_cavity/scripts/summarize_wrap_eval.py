#!/usr/bin/env python3
"""Markdown tables from ``wrap_eval.py`` result files.

    python scripts/summarize_wrap_eval.py main EVAL/final/result_s1.5_seed1.json            # methods × statistics, bands, zones
    python scripts/summarize_wrap_eval.py ablation LABEL=EVAL/x/result.json ...            # wrap rows of several runs side by side
    python scripts/summarize_wrap_eval.py noise LABEL=EVAL/x/result.json ...                # every method of several noise levels
    python scripts/summarize_wrap_eval.py sens LABEL=EVAL/x/result.json ...                 # end-point definition / seat window runs: window contact, pternion position
    python scripts/summarize_wrap_eval.py free FREE_SEAT.json                               # ``wrap_free_seat.py`` output: GB window against the free seat
    python scripts/summarize_wrap_eval.py plantar PLANTAR_DIR                               # footbed tables of ``plantar_eval.py`` runs (A_/B_ prefixes p1l3_/p2l3_)

Medians over the feet with the 1000-draw bootstrap 95 % interval of the median; ``wins`` is the number of feet where the wrap design is
below the scalar design (pressed, loose) in the same run.
"""
from __future__ import annotations

import json
import sys

import numpy as np

KEYS = (("pressed", "压>2 mm 面积比"), ("loose", "松>8 mm 面积比"), ("excess", "超出目标>4 mm 面积比"), ("pressure_mm", "穿透 RMS (mm)"), ("track_rms", "与目标松量偏差 RMS (mm)"))
BANDS = ("toe_allowance", "ball_width", "ball_girth", "instep_girth", "heel_width")


def load(path):
    r = json.load(open(path))["feet"]
    return {k: v for k, v in r.items() if "error" not in v}


def boot_median(v, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def vals(res, meth, key):
    return np.array([res[f]["methods"][meth]["all"][key] for f in sorted(res)])


def main_table(path):
    res = load(path)
    meths = list(next(iter(res.values()))["methods"])
    print(f"脚数 {len(res)}\n")
    print("| 指标 | " + " | ".join(meths) + " |\n|---|" + "---|" * len(meths))
    for k, name in KEYS:
        row = []
        for m in meths:
            v = vals(res, m, k)
            md, lo, hi = boot_median(v)
            row.append(f"{md:.3f} [{lo:.3f}, {hi:.3f}]；均值 {v.mean():.3f}；最大 {v.max():.3f}")
        print(f"| {name} | " + " | ".join(row) + " |")
    if "scalar" in meths and "wrap" in meths:
        for k in ("pressed", "loose", "pressure_mm"):
            a, b = vals(res, "scalar", k), vals(res, "wrap", k)
            print(f"\n{k}: wrap 低于 scalar 的脚数 {int((b < a).sum())}/{len(a)}；差值中位数 {np.median(a - b):.3f}")
    print("\n标量带内比例（对真脚；带为项目的松紧带）\n\n| 量 | 带 | " + " | ".join(meths) + " |\n|---|---|" + "---|" * len(meths))
    f0 = next(iter(res.values()))
    for n in BANDS:
        a0 = f0["methods"][meths[0]]["allowance"][n]
        cells = []
        for m in meths:
            a = [res[f]["methods"][m]["allowance"][n] for f in sorted(res)]
            cells.append(f"{np.median([x['allowance'] for x in a]):.1f} 中位；带内 {np.mean([bool(x['inside']) for x in a]):.2f}")
        print(f"| {n} | {a0['lo']}…{a0['hi']} | " + " | ".join(cells) + " |")
    print("\n摆位后趾前余量 L − FL − dx (mm)：" + "；".join(f"{m} 中位 {np.median([res[f]['methods'][m]['toe_room'] for f in res]):.1f}（最小 {min(res[f]['methods'][m]['toe_room'] for f in res):.1f}）" for m in meths))
    print("\n分区（中位数）：均值房量 / 压>2 mm / 松>8 mm\n\n| 区 | " + " | ".join(meths) + " |\n|---|" + "---|" * len(meths))
    for key in ("zone_heel", "zone_midfoot", "zone_forefoot", "zone_toes", "side_dorsal", "side_lateral", "side_medial", "side_back"):
        cells = []
        for m in meths:
            g = lambda k: np.median([res[f]["methods"][m][key][k] for f in res if key in res[f]["methods"][m]])  # noqa: E731
            cells.append(f"{g('mean'):.1f} / {g('pressed'):.3f} / {g('loose'):.3f}")
        print(f"| {key} | " + " | ".join(cells) + " |")


def ablation_table(items):
    print("| 设置 | 压>2 mm 中位（均值） | 松>8 mm 中位 | 穿透 RMS 中位 | 与目标偏差中位 | 带内 BW/BG/IG/HW |\n|---|---|---|---|---|---|")
    for it in items:
        label, path = it.rsplit("=", 1)
        res = load(path)
        m = "wrap"
        g = lambda k: vals(res, m, k)  # noqa: E731
        ins = []
        for n in ("ball_width", "ball_girth", "instep_girth", "heel_width"):
            ins.append(f"{np.mean([bool(res[f]['methods'][m]['allowance'][n]['inside']) for f in res]):.2f}")
        print(f"| {label} | {np.median(g('pressed')):.3f} ({g('pressed').mean():.3f}) | {np.median(g('loose')):.3f} | {np.median(g('pressure_mm')):.2f} | {np.median(g('track_rms')):.2f} | {'/'.join(ins)} |")


def noise_table(items):
    print("| 重建误差 σ | 方法 | 压>2 mm 中位（均值） | 松>8 mm 中位 | 穿透 RMS 中位 |\n|---|---|---|---|---|")
    for it in items:
        label, path = it.rsplit("=", 1)
        res = load(path)
        for m in next(iter(res.values()))["methods"]:
            p, lo, pm = vals(res, m, "pressed"), vals(res, m, "loose"), vals(res, m, "pressure_mm")
            print(f"| {label} | {m} | {np.median(p):.3f} ({p.mean():.3f}) | {np.median(lo):.3f} | {np.median(pm):.2f} |")


def sens_table(items):
    """Medians of the scalar and wrap designs scored at their best seat, how many wrap seats touch the window edge, and where the pternion sits."""
    print("| 设置 | frame_offset / 窗口 | 压>2 mm 中位（scalar / wrap） | 松>8 mm 中位（scalar / wrap） | wrap 压低于 scalar | wrap 摆位触上界 / 下界 | wrap 的 pternion 在该口径后端点后方 mm（国标 5.5；中位，范围） | 趾前余量中位 / 最小 |\n|---|---|---|---|---|---|---|---|")
    for it in items:
        label, path = it.rsplit("=", 1)
        res = load(path)
        fr = next(iter(res.values()))["frame"]
        med = lambda m, k: np.median(vals(res, m, k))  # noqa: E731
        wins = int((vals(res, "wrap", "pressed") < vals(res, "scalar", "pressed")).sum())
        dx = np.array([res[f]["methods"]["wrap"]["placement"]["dx"] for f in sorted(res)])
        lo_, hi_ = fr["dx_range"]
        behind = fr["heel_point_x"] - dx
        toe = np.array([res[f]["methods"]["wrap"]["toe_room"] for f in sorted(res)])
        print(f"| {label} | {fr['frame_offset']:.2f} / ±{fr['tol']:g} | {med('scalar', 'pressed'):.3f} / {med('wrap', 'pressed'):.3f} | {med('scalar', 'loose'):.3f} / {med('wrap', 'loose'):.3f} | {wins}/{len(res)} | {int((abs(dx - hi_) < 1e-6).sum())} / {int((abs(dx - lo_) < 1e-6).sum())} | {np.median(behind):.1f}（{behind.min():.1f}…{behind.max():.1f}） | {np.median(toe):.1f} / {toe.min():.1f} |")


def free_table(path):
    d = json.load(open(path))
    print("| 方法 | 摆位 | dx 中位 (mm) | pternion 在 4.75 mm 端点后方 mm（中位，范围） | 压>2 mm 中位 | 趾前余量中位 (mm) |\n|---|---|---|---|---|---|")
    for m in ("graded", "scalar", "wrap"):
        for mode, lab in (("gb", "国标位置窗口"), ("free", "自由最佳摆位")):
            rows = [v[f"{m}_{mode}"] for v in d.values()]
            get = lambda k: np.array([r[k] for r in rows])  # noqa: E731
            b = get("behind_endpoint")
            print(f"| {m} | {lab} | {np.median(get('dx')):.2f} | {np.median(b):.2f}（{b.min():.2f}…{b.max():.2f}） | {np.median(get('pressed')):.3f} | {np.median(get('toe_room')):.1f} |")


def plantar_table(root):
    import glob
    names = (("flat+E", "平底板 + 最佳均匀 E"), ("conformal+E", "照抄平均足底 + 最佳均匀 E"), ("lower_bound+E", "下界支撑 + 最佳均匀 E"), ("robust", "设计足床（分位数支撑 + 可变 E）"))
    print("| 足 | 先验 σ_free (mm) | 方法 | 峰值压（新样本，kPa） | 四组压力场最差（kPa） | 接触比 | 下沉 95 分位 (mm) | 支撑高度均值/最大 (mm) |\n|---|---|---|---|---|---|---|---|")
    for foot, tag in (("A", "p1l3"), ("B", "p2l3")):
        for sg in ("1.0", "3.0", "5.0"):
            for p in glob.glob(f"{root}/{tag}_plantar_s{sg}.json"):
                rows = json.load(open(p))["rows"]
                for k, lab in names:
                    r = rows[k]
                    worst = max(v["peak"] for kk, v in r.items() if kk.startswith("stress["))
                    print(f"| {foot} | {sg} | {lab} | {r['peak_mean']:.1f} | {worst:.1f} | {r['contact']:.2f} | {r['sink']:.1f} | {r['b_mean']:.1f}/{r['b_max']:.1f} |")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "main":
        main_table(sys.argv[2])
    elif cmd == "ablation":
        ablation_table(sys.argv[2:])
    elif cmd == "noise":
        noise_table(sys.argv[2:])
    elif cmd == "sens":
        sens_table(sys.argv[2:])
    elif cmd == "free":
        free_table(sys.argv[2])
    elif cmd == "plantar":
        plantar_table(sys.argv[2])
