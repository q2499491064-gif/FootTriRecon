#!/usr/bin/env python3
"""Which rows does the optimiser of B and C relax? Replay of single (foot, draw) jobs of a closed-loop run with the relaxations of every row recorded.

    python scripts/closed_loop_c_relax.py DIR --jobs uq011:5,uq032:3 [--out relax.json]
    python scripts/closed_loop_c_relax.py DIR --odd            # the C records whose δ_t − δ_l is not the compromise value z_t − z_l

``DIR`` holds ``config.json``, ``propagation.json`` and ``records.jsonl`` of the run. A job is replayed exactly as ``closed_loop_sim.py`` runs it (same configuration, same draw seed), amplitude 1 only; the
design results of B and C are caught on the way: per row of the design table the limits, σ, the relaxation of the tight and of the loose limit (σ units), which rows are conflicted (the own band cannot hold both
chance constraints), and δ_t, δ_l, the solver status, the nonlinear residual. The stored record of the same job is compared (δ_t, δ_l must agree). Nothing of the run is changed.

Reading the relaxations: with the compromise a conflicted row has t_tight = s + c_t, t_loose = s + c_l, so δ_t − δ_l = z_t − z_l (1.045 for ε 1 % / 10 %). A δ_t − δ_l above that value means that the largest tight
relaxation came from stage A (a tight limit that the variable bounds do not allow, a row that is not conflicted), below it that the compromise had no solution and the tight-first path ran.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity import closed_loop as CL  # noqa: E402
from shoe_cavity.zone_error import ZoneErrorSpec  # noqa: E402

USUAL = (1.3698, 0.3250)  # δ_t, δ_l of C at the compromise of the rows BG and IG_GB when nothing else is relaxed
Z_DIFF = 1.0448  # z_t − z_l for ε_t 1 %, ε_l 10 %: Φ⁻¹(0.99) − Φ⁻¹(0.90)


def load_sim():
    spec = importlib.util.spec_from_file_location("closed_loop_sim_replay", ROOT / "scripts" / "closed_loop_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def rows_of(res) -> dict:
    d = res.design
    lim = d.limits
    names = list(d.model.names)
    conf = np.isfinite(lim.g_lo) & np.isfinite(lim.g_hi) & (lim.g_lo > lim.g_hi + 1e-9)
    rows = {}
    for i, n in enumerate(names):
        rows[n] = {"sigma": float(lim.sigma[i]), "g_lo": None if not np.isfinite(lim.g_lo[i]) else float(lim.g_lo[i]), "g_hi": None if not np.isfinite(lim.g_hi[i]) else float(lim.g_hi[i]),
                   "conflicted": bool(conf[i]), "t_tight": float(d.t_tight[i]), "t_loose": float(d.t_loose[i]), "value": float(d.g[n])}
    return {"rows": rows, "delta_tight": float(d.delta_tight), "delta_loose": float(d.delta_loose), "solver_status": d.solver_status, "converged": bool(d.converged), "residual_mm": float(d.residual_mm),
            "relaxed_tight": [n for n in names if rows[n]["t_tight"] > 1e-6], "relaxed_loose": [n for n in names if rows[n]["t_loose"] > 1e-6], "conflicted": [n for n in names if rows[n]["conflicted"]]}


def replay(sim, run_dir: Path, cfg: dict, jobs, records) -> list:
    a = cfg["args"]
    prop = json.loads((run_dir / "propagation.json").read_text())
    zspec = ZoneErrorSpec.from_dict(cfg["zone_error"])
    sim._setup(cfg["cfg"], zspec.to_dict(), prop, [1.0], a["n_pred"], CL.GIRTH_SD_DECISION if a["girth_model"] == "estimate" else None, a["girth_rho"], a["width_tight"], a["world"] == "measured", a["compromise"] == "on")
    caught = []
    orig = CL.CompromiseCase.run

    def run(self, *args, **kw):
        res = orig(self, *args, **kw)
        caught.append(res)
        return res

    CL.CompromiseCase.run = run
    out = []
    try:
        for name, k in jobs:
            caught.clear()
            _, _, recs, dt, err = sim._job((name, k, a["seed"]))
            if err:
                out.append({"foot": name, "draw": k, "error": err[-800:]})
                continue
            if len(caught) < 2:  # the scan design D comes first when the foot is loaded, then B and C of the amplitude
                out.append({"foot": name, "draw": k, "error": f"expected the design results of B and C, got {len(caught)}"})
                continue
            rec = next(r for r in recs if r["mult"] == 1.0)
            stored = next((r for r in records if r["foot"] == name and r["draw"] == k and r["mult"] == 1.0), None)
            item = {"foot": name, "draw": k, "B": rows_of(caught[-2]), "C": rows_of(caught[-1]), "seconds": dt}
            ic = rec["groups"]["C"]["info"]
            item["C"]["delta_diff"] = ic["delta_tight"] - ic["delta_loose"]
            item["C"]["compromise_path"] = abs(item["C"]["delta_diff"] - Z_DIFF) < 0.01
            if stored:
                sc = stored["groups"]["C"]["info"]
                item["matches_stored"] = bool(abs(sc["delta_tight"] - ic["delta_tight"]) < 1e-9 and abs(sc["delta_loose"] - ic["delta_loose"]) < 1e-9)
            out.append(item)
    finally:
        CL.CompromiseCase.run = orig
    return out


def markdown(items) -> str:
    L = ["# C（和 B）的放松明细：逐条回放", "",
         "每行：该设计表的一行（设计量），t_tight、t_loose = 压脚限、过松限被放松的量（σ 单位）；冲突行 = 带本身容不下两条机会约束的行。δ_t、δ_l 是各行最大的放松。δ_t − δ_l = z_t − z_l = 1.045 为折中路径。", ""]
    for it in items:
        if "error" in it:
            L += [f"## {it['foot']} 抽样 {it['draw']}：回放失败", "", it["error"], ""]
            continue
        L += [f"## {it['foot']} 抽样 {it['draw']}", "", f"回放与记录一致：{it.get('matches_stored', '无记录')}；C 的 δ_t − δ_l = {it['C']['delta_diff']:.3f}（{'折中路径' if it['C']['compromise_path'] else '不是折中值'}）。", ""]
        for g in ("B", "C"):
            r = it[g]
            L.append(f"{g}：δ_t {r['delta_tight']:.3f}，δ_l {r['delta_loose']:.3f}，求解 {r['solver_status']}，收敛 {r['converged']}，非线性残差 {r['residual_mm']:.3f} mm；冲突行 {', '.join(r['conflicted']) or '无'}；压脚限被放松的行 {', '.join(r['relaxed_tight']) or '无'}；过松限被放松的行 {', '.join(r['relaxed_loose']) or '无'}。")
        L += ["", "| 行 | σ | 压脚下限 | 过松上限 | 冲突 | C 值 | C t_tight | C t_loose | B t_tight | B t_loose |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n, c in it["C"]["rows"].items():
            b = it["B"]["rows"][n]
            f = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
            L.append(f"| {n} | {c['sigma']:.2f} | {f(c['g_lo'])} | {f(c['g_hi'])} | {'是' if c['conflicted'] else ''} | {c['value']:.2f} | {c['t_tight']:.3f} | {c['t_loose']:.3f} | {b['t_tight']:.3f} | {b['t_loose']:.3f} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--jobs", default=None, help="comma list foot:draw")
    ap.add_argument("--odd", action="store_true", help="the C records of the run whose δ_t − δ_l is not the compromise value")
    ap.add_argument("--exceptions", action="store_true", help="every record with a relaxation of B, or of C other than the usual compromise (δ_t 1.370, δ_l 0.325)")
    ap.add_argument("--out", default="relax")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    cfg = json.loads((d / "config.json").read_text())
    records = [json.loads(line) for line in (d / "records.jsonl").read_text().splitlines() if line.strip()]
    jobs = [(x.split(":")[0], int(x.split(":")[1])) for x in a.jobs.split(",")] if a.jobs else []
    if a.odd:
        for r in records:
            c = r["groups"].get("C", {}).get("info", {})
            if r["mult"] == 1.0 and "failed" not in r and c and abs(c["delta_tight"] - c["delta_loose"] - Z_DIFF) > 0.01 and (r["foot"], r["draw"]) not in jobs:
                jobs.append((r["foot"], r["draw"]))
    if a.exceptions:
        for r in records:
            if r["mult"] != 1.0 or "failed" in r or (r["foot"], r["draw"]) in jobs:
                continue
            b, c = r["groups"]["B"]["info"], r["groups"]["C"]["info"]
            if b["delta_tight"] > 1e-6 or b["delta_loose"] > 1e-6 or abs(c["delta_tight"] - USUAL[0]) > 0.01 or abs(c["delta_loose"] - USUAL[1]) > 0.01:
                jobs.append((r["foot"], r["draw"]))
    if not jobs:
        sys.exit("no jobs")
    items = replay(load_sim(), d, cfg, jobs, records)
    (d / f"{a.out}.json").write_text(json.dumps(items, indent=1, default=float), encoding="utf-8")
    (d / f"{a.out}.md").write_text(markdown(items), encoding="utf-8")
    print(f"→ {d / (a.out + '.md')}")


if __name__ == "__main__":
    main()
