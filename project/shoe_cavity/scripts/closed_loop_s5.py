#!/usr/bin/env python3
"""S5 of the plan: pressing risk against the mean clearance of B and C, with a uniform clearance offset.

    python scripts/closed_loop_s5.py DIR [--sets foot3d,uq] [--draws 3] [--offsets -2 -1 0 1 2 3] [--n-boot 10000]

Reads ``DIR/records.jsonl`` and ``DIR/config.json`` (amplitude 1). Every design of B and C is enlarged by the offset x (mm) in all designed quantities at once (the toe allowance, ball girth,
ball width, instep girth and the first-MTP width: cavity − foot + x); the misfit flags are rebuilt from the shifted differences with the criterion of the run. The *clearance* of a design is the
mean over the designed quantities of its room before the pressing line (cavity − foot + tight line; the toe allowance − the lower end of its window), so an offset moves it by exactly x.
Per group and offset: pressing risk (designed zones, S1 of the plan), loose risk and any, per foot first (mean over the draws), then over feet with a 95 % interval over the feet; and the
mean clearance. Reported: the slope of the pressing risk (points per mm of clearance) around the offset 0 and over the whole range, and the clearance that C saves at the pressing risk that
B has at offset 0 (the offset at which C reaches that risk, by linear interpolation).
``--draws`` keeps only the first draws of every foot (the plan takes 3 from the 10-draw main run).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.fit_risk import FitCriterion, cluster_ci, flags_from_deltas  # noqa: E402
from shoe_cavity.foot_sets import set_of  # noqa: E402

DESIGNED_QUANTITIES = ("toe_allowance", "ball_girth", "ball_width", "instep_girth", "mth_width")
SET_ZH = {"foot3d": "Foot3D", "uq": "UQ", "ningbo": "宁波"}


def criterion(d) -> FitCriterion:
    return FitCriterion(tight=d["tight"], loose=d["loose"], toe_window=tuple(d["toe_window"]))


def clearance(deltas, crit):
    v = [deltas["toe_allowance"] - crit.toe_window[0] if q == "toe_allowance" else deltas[q] + crit.tight[q] for q in DESIGNED_QUANTITIES if q in deltas]
    return float(np.mean(v)) if v else float("nan")


def shifted(deltas, x):
    return {q: v + x if q in DESIGNED_QUANTITIES else v for q, v in deltas.items()}


def curves(recs, crit, offsets, n_boot, seed):
    out = {}
    for g in ("B", "C"):
        rows = []
        for x in offsets:
            tight, loose, anyf, clr = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
            for r in recs:
                d = r["groups"].get(g, {}).get("deltas")
                if not d:
                    continue
                f = flags_from_deltas(shifted(d, x), crit)
                tight[r["foot"]].append(f["designed:tight"])
                loose[r["foot"]].append(f["designed:loose"])
                anyf[r["foot"]].append(f["designed:any"])
                clr[r["foot"]].append(clearance(shifted(d, x), crit))
            pf = lambda acc: np.array([np.mean(v) for v in acc.values()])  # noqa: E731
            row = {"offset": float(x), "n_feet": len(tight), "clearance": float(pf(clr).mean())}
            for name, acc in (("tight", tight), ("loose", loose), ("any", anyf)):
                m, lo, hi = cluster_ci(pf(acc), n_boot, seed)
                row[name] = {"rate": m, "lo": lo, "hi": hi}
            rows.append(row)
        out[g] = rows
    return out


def slope(rows, key="tight", x0=-1.0, x1=1.0):
    """Points of ``key`` risk per mm of clearance between the offsets ``x0`` and ``x1`` (negative: more clearance, less risk)."""
    a = next((r for r in rows if abs(r["offset"] - x0) < 1e-9), rows[0])
    b = next((r for r in rows if abs(r["offset"] - x1) < 1e-9), rows[-1])
    return 100.0 * (b[key]["rate"] - a[key]["rate"]) / (b["clearance"] - a["clearance"])


def saving(cur):
    """Clearance (mm) that C saves at the pressing risk of B with offset 0: B's clearance at 0 minus C's clearance where C's pressing risk first falls to B's level (interpolated); None if C never reaches it."""
    b0 = next(r for r in cur["B"] if abs(r["offset"]) < 1e-9)
    target = b0["tight"]["rate"]
    rows = cur["C"]
    for r0, r1 in zip(rows[:-1], rows[1:]):
        t0, t1 = r0["tight"]["rate"], r1["tight"]["rate"]
        if t0 >= target >= t1 and t0 > t1:
            c = r0["clearance"] + (t0 - target) / (t0 - t1) * (r1["clearance"] - r0["clearance"])
            return float(b0["clearance"] - c)
    return None


def best_any(rows):
    """The offset of the grid with the lowest rate of any misfit (chosen after the fact, from the true feet)."""
    r = min(rows, key=lambda r: r["any"]["rate"])
    return {"offset": r["offset"], "clearance": r["clearance"], "rate": r["any"]["rate"]}


def markdown(cur, title):
    L = [f"# {title}", "", "压脚风险（设计区，S1 口径）对平均间隙的曲线。偏移 = 对设计区所有量同时加的余量（mm）；间隙 = 离压脚线的余量的平均（mm）；区间对脚重抽。", "",
         "| 组 | 偏移 | 平均间隙 | 压脚 | 过松 | 任一 |", "|---|---|---|---|---|---|"]
    for g in ("B", "C"):
        for r in cur[g]:
            ci = lambda k: f"{100 * r[k]['rate']:.1f}% [{100 * r[k]['lo']:.1f}, {100 * r[k]['hi']:.1f}]"  # noqa: E731
            L.append(f"| {g} | {r['offset']:+g} | {r['clearance']:+.2f} | {ci('tight')} | {ci('loose')} | {ci('any')} |")
    L += ["", "每 1 mm 间隙对应的压脚风险（百分点，偏移 −1 到 +1 之间；负 = 间隙大一些、风险小一些）：" + "；".join(f"{g} {slope(cur[g]):+.1f}" for g in ("B", "C")) + "。",
          "整个偏移范围的平均：" + "；".join(f"{g} {slope(cur[g], x0=cur[g][0]['offset'], x1=cur[g][-1]['offset']):+.1f}" for g in ("B", "C")) + "。"]
    s = saving(cur)
    b0 = next(r for r in cur["B"] if abs(r["offset"]) < 1e-9)
    L.append(f"B 在偏移 0 的压脚风险 {100 * b0['tight']['rate']:.1f}%（平均间隙 {b0['clearance']:+.2f} mm）；C 达到同一风险所需的间隙比 B 少 " + (f"{s:+.2f} mm。" if s is not None else "（偏移范围内 C 没有降到 B 的水平）。"))
    ba = {g: best_any(cur[g]) for g in ("B", "C")}
    at0 = {g: next(r for r in cur[g] if abs(r["offset"]) < 1e-9)["any"]["rate"] for g in ("B", "C")}
    L.append("任一不适配对统一偏移的最低点（表中各档里最低的一档；这个偏移要用真值事后挑，设计时没有）：" + "；".join(f"{g} {100 * ba[g]['rate']:.1f}%（偏移 {ba[g]['offset']:+g}，平均间隙 {ba[g]['clearance']:+.2f} mm；不调整的偏移 0 为 {100 * at0[g]:.1f}%）" for g in ("B", "C")) + "。")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--sets", default=None)
    ap.add_argument("--draws", type=int, default=None, help="use only the first N draws of every foot")
    ap.add_argument("--offsets", type=float, nargs="*", default=[-2, -1, 0, 1, 2, 3])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    cfg = json.loads((d / "config.json").read_text())
    recs = [json.loads(line) for line in (d / "records.jsonl").read_text().splitlines() if line.strip()]
    only = a.sets.split(",") if a.sets else None
    recs = [r for r in recs if r["mult"] == 1.0 and "failed" not in r and (only is None or (r.get("set") or set_of(r["foot"])) in only) and (a.draws is None or r["draw"] < a.draws)]
    cur = curves(recs, criterion(cfg["criterion"]), a.offsets, a.n_boot, a.seed)
    title = f"S5：压脚风险—平均间隙（{a.tag or d.name}；{len({r['foot'] for r in recs})} 脚，每脚前 {a.draws or '全部'} 次抽样）"
    stem = "s5" + (f"_{a.tag}" if a.tag else "")
    (d / f"{stem}.json").write_text(json.dumps({"curves": cur, "slope_pt_per_mm": {g: slope(cur[g]) for g in cur}, "saving_mm": saving(cur), "best_any": {g: best_any(cur[g]) for g in cur}, "sets": only, "draws": a.draws}, indent=1), encoding="utf-8")
    (d / f"{stem}.md").write_text(markdown(cur, title), encoding="utf-8")
    print(f"→ {d / (stem + '.md')}")


if __name__ == "__main__":
    main()
