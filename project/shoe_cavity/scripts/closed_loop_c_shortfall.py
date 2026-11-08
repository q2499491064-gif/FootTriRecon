#!/usr/bin/env python3
"""Where is C not better than B? Zone × side × foot set table of a closed-loop run (the shortfall analysis before the freeze).

    python scripts/closed_loop_c_shortfall.py DIR [--mult 1] [--sets foot3d,uq] [--n-boot 10000] [--seed 0]

Reads ``DIR/records.jsonl`` and writes ``c_shortfall.md`` and ``c_shortfall.json`` next to it. For every foot set present (and all feet together), every zone (the designed zones, the heel
reported separately, and the whole foot) and the pressing, the loose and any event it gives the rate of B and of C and their paired difference (per foot, mean over draws; interval resamples
the feet), and flags a row ``C worse`` / ``C better`` when the whole interval is on one side. Next to it the mean design margin (cavity − foot, mm) of B and C of the quantities of the zone and
the margin C adds over B, and a first margin efficiency: pressing events avoided and loose events added per mm of margin added (reported where C adds at least 0.3 mm on average; the
definition of the efficiency is the decision thread's, this is the building block). The head of the report carries the primary and the first secondary metrics of the plan
(M1: any misfit in the designed zones, C − B, paired per foot; S1: pressing only; S4: distance to the nearest misfit line in the designed zones, mm) with 10000 resamples of the feet. ``--sets`` keeps only those foot sets; the output files then carry the set names in their stem.

The Ningbo scans are the hold-out set: without ``--include-holdout`` only the development sets (Foot3D, UQ) are read and the total is the development total; with it Ningbo is reported as its own
section and the total is all feet (the population verdict). The statistical unit is the foot scan (one foot per person in every set; ``--person-map`` takes a JSON {foot: person} when one person has
more than one foot, the per-foot differences are then averaged within the person before the resampling). S4 is also given per designed quantity (supplement).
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

from shoe_cavity.fit_risk import DESIGNED_ZONES, RISK_ZONES, ZONE_NAMES_ZH, cluster_ci  # noqa: E402
from shoe_cavity.foot_sets import SETS, set_of  # noqa: E402

ZONE_QUANTITIES = {"toes": ("toe_allowance",), "forefoot": ("ball_girth", "ball_width"), "waist_instep": ("instep_girth",), "heel": ("heel_width",), "first_mth": ("mth_width",)}
ZONES = list(RISK_ZONES) + ["designed", "all"]
ZONE_ZH = {**ZONE_NAMES_ZH, "designed": "整脚，不含后跟区", "all": "整脚（任一区）"}
SET_ZH = {"foot3d": "Foot3D Multiview", "uq": "UQ", "ningbo": "宁波（留出集）", "total": "合计"}
DEV_SETS = ("foot3d", "uq")
Q_ZH = {"toe_allowance": "趾端余量", "ball_girth": "跖围", "ball_width": "跖趾宽", "instep_girth": "跗围", "mth_width": "第一跖趾宽"}
MIN_MARGIN_MM = 0.3


def per_foot_flag(recs, group, key):
    acc = defaultdict(list)
    for r in recs:
        if key in r["groups"].get(group, {}).get("flags", {}):
            acc[r["foot"]].append(r["groups"][group]["flags"][key])
    return {f: float(np.mean(v)) for f, v in acc.items()}


def per_foot_margin(recs, group, quantities):
    acc = defaultdict(list)
    for r in recs:
        d = r["groups"].get(group, {}).get("deltas", {})
        if all(q in d for q in quantities):
            acc[r["foot"]].append(float(np.mean([d[q] for q in quantities])))
    return {f: float(np.mean(v)) for f, v in acc.items()}


DESIGNED_QUANTITIES = ("toe_allowance", "ball_girth", "ball_width", "instep_girth", "mth_width")  # the quantities of the designed zones (the heel width is reported only)


def line_distance(deltas, crit):
    """Distance (mm) of the design to the nearest misfit line of the designed zones, inside positive: min over the quantities of (cavity − foot) − (−tight line) and loose line − (cavity − foot);
    the toe allowance has the window of the criterion, the first-MTP width only a tight line."""
    d = []
    for q in DESIGNED_QUANTITIES:
        v = deltas.get(q)
        if v is None:
            continue
        if q == "toe_allowance":
            d.append(min(v - crit["toe_window"][0], crit["toe_window"][1] - v))
        else:
            d.append(v + crit["tight"][q])
            if q in crit["loose"]:
                d.append(crit["loose"][q] - v)
    return min(d) if d else float("nan")


def per_foot_distance(recs, group, crit):
    acc = defaultdict(list)
    for r in recs:
        g = r["groups"].get(group)
        if g and "deltas" in g:
            acc[r["foot"]].append(line_distance(g["deltas"], crit))
    return {f: float(np.mean(v)) for f, v in acc.items()}


def distance_quantile(recs, group, crit, q=0.05):
    v = [line_distance(r["groups"][group]["deltas"], crit) for r in recs if group in r["groups"] and "deltas" in r["groups"][group]]
    return float(np.quantile(v, q)) if v else float("nan")


def paired(a, b, n_boot, seed, person=None):
    feet = sorted(set(a) & set(b))
    if not feet:
        return None
    if person:
        by = defaultdict(list)
        for f in feet:
            by[person.get(f, f)].append(a[f] - b[f])
        units = [float(np.mean(v)) for v in by.values()]
    else:
        units = [a[f] - b[f] for f in feet]
    mean, lo, hi = cluster_ci(np.array(units), n_boot, seed)
    return {"diff": mean, "lo": lo, "hi": hi, "n_feet": len(feet), "n_units": len(units)}


def quantity_distance(deltas, q, crit):
    """The distance of ``line_distance`` for one designed quantity only."""
    v = deltas.get(q)
    if v is None:
        return None
    if q == "toe_allowance":
        return min(v - crit["toe_window"][0], crit["toe_window"][1] - v)
    d = [v + crit["tight"][q]]
    if q in crit["loose"]:
        d.append(crit["loose"][q] - v)
    return min(d)


def per_foot_quantity_distance(recs, group, q, crit):
    acc = defaultdict(list)
    for r in recs:
        g = r["groups"].get(group)
        if g and "deltas" in g:
            d = quantity_distance(g["deltas"], q, crit)
            if d is not None:
                acc[r["foot"]].append(d)
    return {f: float(np.mean(v)) for f, v in acc.items()}


def verdict_m1(h):
    """The population rule on M1 (plan 7.1): interval entirely below 0 = C fewer misfits than B; entirely above 0 = more; else uncertain."""
    return "C fewer" if h["hi"] < 0 else "C more" if h["lo"] > 0 else "uncertain"


def analyse(recs, mult, n_boot, seed, only=None, crit=None, person=None):
    recs = [r for r in recs if r["mult"] == mult and "failed" not in r and (only is None or (r.get("set") or set_of(r["foot"])) in only)]
    sets = [s for s in SETS if any((r.get("set") or set_of(r["foot"])) == s for r in recs)]
    out = {}
    for s in sets + ["total"]:
        sub = recs if s == "total" else [r for r in recs if (r.get("set") or set_of(r["foot"])) == s]
        rows = {}
        for z in ZONES:
            row = {}
            for side in ("tight", "loose", "any"):
                key = f"{z}:{side}"
                b, c = per_foot_flag(sub, "B", key), per_foot_flag(sub, "C", key)
                if not b or not c:
                    continue
                d = paired(c, b, n_boot, seed, person)
                row[side] = {"B": float(np.mean(list(b.values()))), "C": float(np.mean(list(c.values()))), **d,
                             "verdict": "C worse" if d["lo"] > 0 else "C better" if d["hi"] < 0 else "no clear difference"}
            if z in ZONE_QUANTITIES:
                mb, mc = per_foot_margin(sub, "B", ZONE_QUANTITIES[z]), per_foot_margin(sub, "C", ZONE_QUANTITIES[z])
                if mb and mc:
                    dm = paired(mc, mb, n_boot, seed, person)
                    row["margin"] = {"B": float(np.mean(list(mb.values()))), "C": float(np.mean(list(mc.values()))), "C_minus_B": dm["diff"], "lo": dm["lo"], "hi": dm["hi"]}
                    if dm["diff"] >= MIN_MARGIN_MM and "tight" in row and "loose" in row:
                        row["efficiency"] = {"pressing_avoided_per_mm": -row["tight"]["diff"] / dm["diff"], "loose_added_per_mm": row["loose"]["diff"] / dm["diff"]}
            rows[z] = row
        head = {}
        for side, name in (("any", "M1"), ("tight", "S1")):
            key = f"designed:{side}"
            b, c = per_foot_flag(sub, "B", key), per_foot_flag(sub, "C", key)
            if b and c:
                head[name] = {"B": float(np.mean(list(b.values()))), "C": float(np.mean(list(c.values()))), **paired(c, b, n_boot, seed, person)}
                if name == "M1":
                    head[name]["verdict"] = verdict_m1(head[name])
        if crit is not None:
            db, dc = per_foot_distance(sub, "B", crit), per_foot_distance(sub, "C", crit)
            if db and dc:
                head["S4"] = {"B": float(np.mean(list(db.values()))), "C": float(np.mean(list(dc.values()))), **paired(dc, db, n_boot, seed, person),
                              "B_p5": distance_quantile(sub, "B", crit), "C_p5": distance_quantile(sub, "C", crit)}
                perq = {}
                for q in DESIGNED_QUANTITIES:
                    qb, qc = per_foot_quantity_distance(sub, "B", q, crit), per_foot_quantity_distance(sub, "C", q, crit)
                    if qb and qc:
                        perq[q] = {"B": float(np.mean(list(qb.values()))), "C": float(np.mean(list(qc.values()))), **paired(qc, qb, n_boot, seed, person)}
                head["S4_by_quantity"] = perq
        out[s] = {"n_feet": len({r["foot"] for r in sub}), "head": head, "zones": rows}
    return out


def pt(d):
    return f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"


def markdown(res, mult, n_draws):
    SET_ZH = {**globals()["SET_ZH"], "total": "合计" if "ningbo" in res else "合计（开发集）"}
    L = [f"# C 的短板分析（误差倍数 {mult:g}）", "",
         f"C 与 B 按脚配对（每脚 {n_draws} 次抽样取平均），单位是频率之差（百分点），区间对脚重抽。负值 = C 比 B 少。“判定”一列：整条区间在 0 的一侧才写 C 较差 / C 较好。",
         "余量 = 鞋腔减真脚（mm，对区内量取平均）；C−B = C 比 B 多放的余量。效率 = 每多放 1 mm 余量避免的压脚事件、增加的过松事件（频率，C 平均多放不到 0.3 mm 的区不报）。", ""]
    L += ["## 指标（预案 7.1）", "", "M1 = 设计区任一不适配（压脚或过松）；S1 = 只压脚；差为 C − B，按脚配对，区间对脚重抽。S4 = 设计区内离最近的不适配线的距离（mm，线内为正，每脚对抽样取平均再对脚平均；括号内是全部抽样的 5 % 分位）。", "",
          "| 集 | 脚数 | M1：B → C（C − B，pt） | M1 判定 | S1：B → C（C − B，pt） | S4：B、C（C − B，mm） |", "|---|---|---|---|---|---|"]
    for s, v in res.items():
        h = v.get("head", {})
        cell = lambda k: "–" if k not in h else f"{100 * h[k]['B']:.1f}% → {100 * h[k]['C']:.1f}%（{pt(h[k])}）"  # noqa: E731
        s4 = "–" if "S4" not in h else f"{h['S4']['B']:+.2f}（{h['S4']['B_p5']:+.2f}）、{h['S4']['C']:+.2f}（{h['S4']['C_p5']:+.2f}）（{h['S4']['diff']:+.2f} [{h['S4']['lo']:+.2f}, {h['S4']['hi']:+.2f}]）"
        vd = {"C fewer": "C 少于 B", "C more": "C 多于 B", "uncertain": "不确定"}.get(h.get("M1", {}).get("verdict"), "–")
        L.append(f"| {SET_ZH.get(s, s)} | {v['n_feet']} | {cell('M1')} | {vd} | {cell('S1')} | {s4} |")
    L.append("")
    L += ["S4 分量（补充，同一定义，只取一个设计量的线距，mm，C − B）：", "", "| 集 | " + " | ".join(Q_ZH[q] for q in DESIGNED_QUANTITIES) + " |", "|---|" + "---|" * len(DESIGNED_QUANTITIES)]
    for s, v in res.items():
        pq = v.get("head", {}).get("S4_by_quantity", {})
        L.append(f"| {SET_ZH.get(s, s)} | " + " | ".join("–" if q not in pq else f"{pq[q]['B']:+.2f}、{pq[q]['C']:+.2f}（{pq[q]['diff']:+.2f} [{pq[q]['lo']:+.2f}, {pq[q]['hi']:+.2f}]）" for q in DESIGNED_QUANTITIES) + " |")
    L.append("")
    for s, v in res.items():
        L += [f"## {SET_ZH.get(s, s)}（{v['n_feet']} 脚）", "", "| 区 | 压脚 B → C（差） | 过松 B → C（差） | 任一 B → C（差） | 判定（任一 / 压脚 / 过松） | 余量 B、C（C−B，mm） | 每多 1 mm：少压脚、多过松 |", "|---|---|---|---|---|---|---|"]
        for z in ZONES:
            r = v["zones"].get(z, {})
            if not r:
                continue
            cell = lambda side: "–" if side not in r else f"{100 * r[side]['B']:.0f}% → {100 * r[side]['C']:.0f}%（{pt(r[side])}）"  # noqa: E731
            verdict = " / ".join(r[side]["verdict"] if side in r else "–" for side in ("any", "tight", "loose"))
            m = r.get("margin")
            mc = "–" if not m else f"{m['B']:+.1f}、{m['C']:+.1f}（{m['C_minus_B']:+.1f}）"
            e = r.get("efficiency")
            ec = "–" if not e else f"{100 * e['pressing_avoided_per_mm']:.1f} pt、{100 * e['loose_added_per_mm']:.1f} pt"
            L.append(f"| {ZONE_ZH[z]} | {cell('tight')} | {cell('loose')} | {cell('any')} | {verdict} | {mc} | {ec} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--sets", default=None, help="comma-separated foot sets to keep (default: the development sets present; with --include-holdout all present)")
    ap.add_argument("--include-holdout", action="store_true", help="also read the Ningbo hold-out set (its own section; the total becomes all feet)")
    ap.add_argument("--person-map", default=None, help="JSON {foot: person}: differences are averaged within the person before the resampling (default: one foot = one person)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    recs = [json.loads(line) for line in (d / "records.jsonl").read_text().splitlines() if line.strip()]
    only = a.sets.split(",") if a.sets else None if a.include_holdout else list(DEV_SETS)
    person = json.loads(Path(a.person_map).read_text()) if a.person_map else None
    cfgp = d / "config.json"
    crit = json.loads(cfgp.read_text())["criterion"] if cfgp.exists() else None
    res = analyse(recs, a.mult, a.n_boot, a.seed, only, crit, person)
    n_draws = len({r["draw"] for r in recs if "draw" in r})
    stem = "c_shortfall" + (f"_{'_'.join(only)}" if a.sets else "" if a.include_holdout else "_dev")
    (d / f"{stem}.json").write_text(json.dumps({"mult": a.mult, "designed_zones": list(DESIGNED_ZONES), "sets": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / f"{stem}.md").write_text(markdown(res, a.mult, n_draws), encoding="utf-8")
    print(f"→ {d / (stem + '.md')}")


if __name__ == "__main__":
    main()
