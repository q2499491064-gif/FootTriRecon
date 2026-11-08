#!/usr/bin/env python3
"""Pool several ``person_report.json`` (``closed_loop_person.py``) into the per-zone table that may leave the machine: for every group and zone the number of persons, the mean pre-print
probability and the number of persons in whom the event happened, plus the Brier score over all (person, zone) pairs. No per-person number is written.

    python scripts/closed_loop_pool.py REPORT1.json REPORT2.json ... [--out pooled.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.closed_loop import GROUPS  # noqa: E402
from shoe_cavity.fit_risk import DESIGNED_ZONES, RISK_ZONES, ZONE_NAMES_ZH, brier_score  # noqa: E402


def pool(paths):
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    for r in reps:  # a report made before the "designed" union existed: its flags from the zone flags
        for g in r["groups"].values():
            f = g["flags"]
            if "designed:any" not in f:
                f["designed:any"] = int(any(f.get(f"{z}:any", 0) for z in DESIGNED_ZONES))
    out = {"n_persons": len(reps), "groups": {}}
    for g in GROUPS:
        rows = {}
        pp, yy = [], []
        for z in list(RISK_ZONES) + ["designed", "all"]:
            key = f"{z}:any"
            p = [r["groups"][g]["pred"][key] for r in reps if g in r["groups"] and key in r["groups"][g]["pred"]]
            y = [r["groups"][g]["flags"][key] for r in reps if g in r["groups"] and key in r["groups"][g]["flags"]]
            if y:
                rows[z] = {"n": len(y), "events": int(sum(y)), "mean_pred": float(np.mean(p)) if p else None}
            if p and len(p) == len(y) and z not in ("all", "designed"):
                pp += p
                yy += y
        out["groups"][g] = {"zones": rows, "brier": brier_score(pp, yy) if pp else None, "n_pairs": len(pp)}
    return out


def markdown(o) -> str:
    L = [f"# 闭环汇总（{o['n_persons']} 人，只含每区计数和平均预测）", "", "| 组 | " + " | ".join(ZONE_NAMES_ZH[z] for z in RISK_ZONES) + " | 整脚不含后跟 | 整脚 | Brier |", "|---|" + "---|" * (len(RISK_ZONES) + 3)]
    for g, v in o["groups"].items():
        cells = []
        for z in list(RISK_ZONES) + ["designed", "all"]:
            r = v["zones"].get(z)
            cells.append("–" if not r else f"{r['events']}/{r['n']}" + (f"（预测 {r['mean_pred']:.2f}）" if r["mean_pred"] is not None else ""))
        brier = "–" if v["brier"] is None else "%.3f" % v["brier"]
        L.append(f"| {g} | " + " | ".join(cells) + f" | {brier} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    o = pool(a.reports)
    md = markdown(o)
    print(md)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
