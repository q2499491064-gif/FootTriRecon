#!/usr/bin/env python3
"""One person, one reconstruction: cavities A / B / C / D, the pre-print risk report, and the report against the scan taken as the true foot (rings 3 to 6 of the closed loop).

    python scripts/closed_loop_person.py RECON --truth SCAN.obj --propagation propagation.json --out DIR [--name P01a] [--foot left|right]
                                         [--scale 1] [--truth-scale 1] [--posterior zone|contract] [--mult 1] [--hw-design] [--design two-sided|alternative] [--girth-cal none|decision] [--compromise on|off] [--n-pred 20000] [--no-export]

RECON is the reconstructed foot of part 1: an OBJ (mm, any pose; ``--foot`` says which foot) measured here with the part-1 definitions, or a foot-input directory
(``foot_mm.obj`` + ``foot_measure.json`` [+ ``foot_uncertainty.json``]) read through the file contract. SCAN is the reference scan of the same foot (OBJ, mm, any pose).
``--propagation`` is the frozen error propagation of the zone error (``closed_loop_sim.py`` writes ``propagation.json``): the cavity C subtracts its bias and takes its covariance
(``--posterior contract`` takes the foot input's own uncertainty instead). ``--mult`` scales the propagated error (1 = the zone error as measured).

What it does: (3) makes the cavities from the reconstruction (B, C, A_recon) and from the scan (D) and the shelf-size controls A, A_best; (4) writes the pre-print risk report of every cavity
from the reconstruction (probability of each zone event under the posterior); (5) puts the scan in each cavity and judges it with the literature-based fit-risk proxy; (6) lines up predicted
probability and realised event per zone. ``person_report.json`` / ``person_report.md`` hold per-person numbers (differences last − foot, 0/1 events, predicted probabilities, no coordinates)
and ``export/last_*.obj`` the cavity surfaces: both stay on the machine (project rule: real meshes, scan truth and per-person numbers do not leave it); ``--no-export`` skips the surfaces.
``closed_loop_pool.py`` pools several ``person_report.json`` into the per-zone table (predicted against realised, counts over persons) that may leave the machine.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from shoe_cavity import closed_loop as CL  # noqa: E402
from shoe_cavity.base_last import load_base_last  # noqa: E402
from shoe_cavity.chance import ChanceConfig  # noqa: E402
from shoe_cavity.contract import load_foot_input  # noqa: E402
from shoe_cavity.fit_risk import QUANTITIES, QUANTITY_NAMES_ZH, RISK_ZONES, ZONE_NAMES_ZH, FitCriterion  # noqa: E402
from shoe_cavity.meshio import read_obj, write_obj  # noqa: E402


def load_recon(path, foot, scale):
    p = Path(path)
    if p.is_dir():
        fi = load_foot_input(p, mode="development", on_block="return")
        return fi, {"source": "foot-input directory", "provenance": getattr(fi.uncertainty, "provenance", None), "print_blocked": bool(fi.blocked)}
    V, F = read_obj(p)
    return CL.measure_mesh(V * scale, F, foot), {"source": "mesh measured here (development uncertainty, no part-1 flags)"}


def design_note(i: dict) -> str:
    """Did the two-sided design keep all its limits? (A, A_best, A_recon are not designed.)"""
    if "feasible" not in i:
        return "–"
    if i["feasible"]:
        return "全部满足"
    return "号型折中（趾端两条限不能同时成立）" if i.get("status") == "compromise" else "优化器放松了限（--compromise on：带宽容不下两条机会约束的行落在总风险最小的位置；off：紧侧优先）"


def markdown(rep) -> str:
    L = [f"# {rep['name']}：闭环第 3 到 6 环", "", f"重建来源：{rep['recon']['source']}。后验：{rep['posterior']}。判据：基于文献的几何适配风险代理指标（截面围度和宽度层面，足底不算）。", ""]
    L += ["## 重建对扫描的设计量误差（重建 − 扫描，mm）", "", "| 量 | 误差 |", "|---|---|"]
    for k, v in rep["measured_error"].items():
        L.append(f"| {k} | {v:+.1f} |")
    L += ["", "## 各组鞋腔相对扫描（last − foot，mm）", "", "| 组 | " + " | ".join(QUANTITY_NAMES_ZH[q] for q in QUANTITIES) + " | 号型 | 设计的限 |", "|---|" + "---|" * (len(QUANTITIES) + 2)]
    for g, r in rep["groups"].items():
        i = r["info"]
        L.append(f"| {g} | " + " | ".join(f"{r['deltas'][q]:+.1f}" for q in QUANTITIES) + f" | {i.get('n_size', float('nan')):+.0f} 半号 | {design_note(i)} |")
    L += ["", "## 预测与实际（每区：打印前预测概率 / 扫描放进去后是否发生）", "", "| 组 | " + " | ".join(ZONE_NAMES_ZH[z] for z in RISK_ZONES) + " | 整脚不含后跟 | 整脚 |", "|---|" + "---|" * (len(RISK_ZONES) + 2)]
    for g, r in rep["groups"].items():
        cells = []
        for z in list(RISK_ZONES) + ["designed", "all"]:
            k = f"{z}:any"
            p = r["pred"].get(k)
            y = r["flags"].get(k)
            cells.append("–" if y is None else (f"{p:.2f} / {'是' if y else '否'}" if p is not None else f"– / {'是' if y else '否'}"))
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    L += ["", "“是” = 该区出现压脚或过松事件（阈值见 criterion）。第一跖骨头区的打印前概率由重建在该截面处的宽度加传播得到的偏差和标准差给出（与其他量独立）。", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recon")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--propagation", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="person")
    ap.add_argument("--foot", default="left", choices=("left", "right"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--truth-scale", type=float, default=1.0)
    ap.add_argument("--posterior", default="zone", choices=("zone", "contract"))
    ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--hw-design", action="store_true")
    ap.add_argument("--design", default="two-sided", choices=("two-sided", "alternative"), help="scalar design of B, C, D: two-sided = every band keeps both limits (primary); alternative = the earlier preset (sensitivity run)")
    ap.add_argument("--compromise", default="on", choices=("on", "off"), help="a row whose band cannot hold both chance constraints is designed to the least P(pressed) + P(loose) (default); off = tight-first relaxation")
    ap.add_argument("--girth-cal", default="none", choices=("none", "decision"), help="decision: girths Ĝ′ = Ĝ + 6.41 (BG), Ĝ − 1.86 (IG_GB) with σ 2.07 / 3.66 (decision thread 2026-10-26, placeholder until the contract carries them); foot-input directories only")
    ap.add_argument("--size-quantum", type=float, default=None, help="length quantum of the size decision of B, C and D (mm; default: the preset's half size of 5; 0 = continuous length of a custom print). The standard-size "
                    "controls A always use half sizes")
    ap.add_argument("--n-pred", type=int, default=20000)
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "export").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = CL.scalar_config(hw_design=a.hw_design, alternative=a.design == "alternative", size_quantum=a.size_quantum)
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var, compromise=a.compromise == "on")
    crit = FitCriterion()
    base = load_base_last("gb")
    prop = json.loads(Path(a.propagation).read_text())
    print(f"[{a.name}] measuring the scan and the reconstruction", flush=True)
    Vt, Ft = read_obj(a.truth)
    truth = CL.measure_mesh(Vt * a.truth_scale, Ft, a.foot)
    R, info = load_recon(a.recon, a.foot, a.scale)
    if a.girth_cal == "decision":
        if info["source"] != "foot-input directory":
            sys.exit("--girth-cal belongs to the girth estimates of a part-1 foot-input directory; an OBJ is measured on the mesh here")
        R = CL.apply_girth_calibration(R)
        info["girth_calibration"] = CL.GIRTH_CAL_DECISION
    print(f"[{a.name}] scan FL {float(truth.targets().FL):.1f} mm, reconstruction FL {float(R.targets().FL):.1f} mm; designing (A, A_best, D, B, C)", flush=True)
    fg = CL.foot_groups(truth, base, cfg, crit, ch)
    rec, lats = CL.assess_reconstruction(truth, R, fg, base, cfg, crit, prop, a.mult, ch, a.n_pred, a.name, a.posterior, with_lattices=True)
    rep = {"name": a.name, "recon": info, "posterior": f"{a.posterior} (mult {a.mult:g}, propagation n={prop['n']})", "criterion": crit.to_dict(), "groups_note": CL.GROUP_NOTES, "runtime_s": time.time() - t0, **rec}
    (out / "person_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    (out / "person_report.md").write_text(markdown(rep), encoding="utf-8")
    if not a.no_export:
        for k, lat in lats.items():
            write_obj(out / "export" / f"last_{k}.obj", *lat.to_mesh(200, 300))
    print(f"[{a.name}] done in {time.time() - t0:.0f} s → {out}", flush=True)
    return rep


if __name__ == "__main__":
    main()
