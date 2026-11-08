#!/usr/bin/env python3
"""Contract rehearsal on the photo groups (C5, P01) — development data, nothing here is acceptance data (decision thread 2026-10-19).

Same kind as the Foot3D rehearsal (``contract_rehearsal.py``, PR #31): the two parts are not connected for real before part 1 passes its acceptance; this plays
the hand-over with real photo output, to see whether it goes through the file contract and what the loader and the design do with it. No last or shoe is delivered.

For every group: the plan-A MVP fit mesh of the group (C5: configuration ``tight``; P01: ``recommended`` (the plan's default tier) and ``tight``) →
``scripts/export_foot_input.py`` of part 1 (B4 direct measurements for FL / FW, the table σ for the other quantities, BG and IG_GB from ``girth_estimates`` of
``mvp_girth_targets_photo.json``) → ``load_foot_input`` on the development path and on the print path (what the quality rules make of each file) →
``ShoeConfig.alternative()`` design (Gaussian tier, M3 main configuration) on the development input → the looseness of the design.

Inputs (private data repository, ``--data``, the ``derived/`` folder): ``c5/mvp/{tight,v2_tight}``, ``p01_photo_compare/mvp_{recommended,tight}``,
``b4_mvp/{mvp_direct_measurements_v2.json,mvp_girth_targets_photo.json}``, ``p01_photo_compare/mvp_direct_measurements_p01.json``,
``b1_b2_locked/ground_height_mc/formal_cov.json``. Outputs: ``--out`` (default /mnt/project-files/shoe_cavity/照片组联调演练; per-group numbers stay there:
the written foot_input directories under ``work/``, ``per_case.json`` / ``per_case.csv``, the designed lasts) and ``docs/photo_rehearsal/summary.json`` (aggregates only).
Report: project/reports/shoe_cavity_契约演练_照片组_开发数据.md.

Usage: python scripts/photo_rehearsal.py --data <FootTriRecon-data>/derived [--out DIR] [--only c5/people2/leftfoot/leftfoot1,...] [--workers 4] [--no-design]
       python scripts/photo_rehearsal.py --data ... --summarise-only
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from shoe_cavity.envinfo import with_environment  # noqa: E402

PART1 = REPO / "project" / "A4MarkProject" / "project"
EXPORTER = PART1 / "scripts" / "export_foot_input.py"
OUT_DOCS = ROOT / "docs" / "photo_rehearsal"
DEFAULT_OUT = Path("/mnt/project-files/shoe_cavity/照片组联调演练")
ROWS = {"ball_girth": "BG", "instep_girth": "IG_GB", "heel_width": "HW", "ball_width": "BW"}  # the rows whose looseness the rehearsal reports
P01_SIGMA_GROUND = 0.4  # mm: P01 has a new zoom class, no ground-height Monte Carlo (the loader floor, as in the part-1 exports of P01)

C5_GROUPS = [
    "people1/leftfoot/leftfoot2", "people1/leftfoot/leftfoot3", "people1/leftfoot/leftfoot4", "people1/rightfoot/rightfoot1", "people1/rightfoot/rightfoot3",
    "people2/leftfoot/leftfoot1", "people2/leftfoot/leftfoot2", "people2/leftfoot/leftfoot3", "people2/rightfoot/rightfoot1", "people2/rightfoot/rightfoot2",
    "people2/rightfoot/rightfoot4", "people2/rightfoot/rightfoot5",
]
V2_GROUPS = ("people1/leftfoot/leftfoot3", "people1/leftfoot/leftfoot4", "people1/rightfoot/rightfoot3")  # zoom 1.2068: fitted on the v2 chain (B2 locked product v2)


def build_cases(data: Path) -> list[dict]:
    """The groups of the rehearsal: id, mesh, fit record, B4 file and case key, girth case key, footedness, ground σ source."""
    cases = []
    for g in C5_GROUPS:
        tag = g.replace("/", "__")
        v2 = g in V2_GROUPS
        mesh = data / "c5/mvp/v2_tight/meshes" / f"{tag}.obj"
        if not mesh.exists():
            mesh = data / "c5/mvp/v2_tight/unreleased" / tag / "official.obj" if v2 else data / "c5/mvp/tight/meshes" / f"{tag}.obj"  # leftfoot4: interval-free fit (mask anomaly)
        fit = data / ("c5/mvp/v2_tight" if v2 else "c5/mvp/tight") / "groups" / tag / "fit_mvp.json"
        cases.append(dict(
            id=f"c5__{tag}", scene="c5", tier="tight", group=g, mesh=str(mesh), fit_json=str(fit), direct=str(data / "b4_mvp/mvp_direct_measurements_v2.json"), direct_case=f"c5/{g}",
            girth_case=f"c5/{g}", footedness="right" if "rightfoot" in g else "left", formal_cov=str(data / "b1_b2_locked/ground_height_mc/formal_cov.json"), formal_group=g,
        ))
    for tier in ("recommended", "tight"):
        for k in (1, 2, 3):
            tag = f"p01photo__leftfoot__leftfoot{k}"
            cases.append(dict(
                id=f"p01__{tier}__set{k}", scene="p01", tier=tier, group=f"p01photo/leftfoot/leftfoot{k}", mesh=str(data / f"p01_photo_compare/mvp_{tier}/meshes/{tag}.obj"),
                fit_json=str(data / f"p01_photo_compare/mvp_{tier}/groups/{tag}/fit_mvp.json"), direct=str(data / "p01_photo_compare/mvp_direct_measurements_p01.json"),
                direct_case=f"c5/p01photo/leftfoot/leftfoot{k}", girth_case=f"c5/p01photo/leftfoot/leftfoot{k}", footedness="left", formal_cov=None, formal_group=None,
            ))
    return cases


# ---------------------------------------------------------------------------------------------------------
# stage 1: the part-1 exporter
# ---------------------------------------------------------------------------------------------------------


def stage_export(case: dict, data: Path, root: Path) -> dict:
    """``export_foot_input.py`` for one group (the part-1 script, run as a command)."""
    cmd = [
        sys.executable, "-I", str(EXPORTER), "--mesh", case["mesh"], "--out", str(root), "--footedness", case["footedness"], "--ground", "scene", "--fit-json", case["fit_json"],
        "--direct", case["direct"], "--case", case["direct_case"], "--girth-targets", str(data / "b4_mvp/mvp_girth_targets_photo.json"), "--girth-case", case["girth_case"],
    ]
    cmd += ["--formal-cov", case["formal_cov"], "--group", case["formal_group"]] if case["formal_cov"] else ["--sigma-ground", str(P01_SIGMA_GROUND)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PART1))
    root.mkdir(parents=True, exist_ok=True)
    (root / "export.log").write_text(p.stdout + ("\n--- stderr\n" + p.stderr if p.stderr else ""), encoding="utf-8")
    rec = {"returncode": p.returncode, "seconds": time.time() - t0, "exported": p.returncode == 0 and (root / "foot_measure.json").exists()}
    if not rec["exported"]:
        rec["message"] = (p.stdout.strip().splitlines() or [""])[-1] or p.stderr.strip().splitlines()[-1:]
        return rec
    m = json.loads((root / "foot_measure.json").read_text(encoding="utf-8"))
    rec["contract_version"] = m.get("contract_version")
    block = m.get("girth_estimates")
    rec["girth_block"] = {"present": block is not None, "planes": sorted(block) if block else [], "quantities": [q for q in ("BG", "IG_GB") if block and q in block],
                          "planes_given": sorted((block or {}).get("planes", {}))}
    rec["no_block_reason"] = None if block else next((ln.strip() for ln in p.stdout.splitlines() if ln.startswith("no girth estimate")), "no girth_estimates in the file")
    unc = json.loads((root / "foot_uncertainty.json").read_text(encoding="utf-8"))
    rec["uncertainty"] = {"version": unc.get("version"), "provenance": unc.get("provenance"), "std": unc.get("std"), "std_source_kind": unc.get("std_source_kind")}
    return rec


# ---------------------------------------------------------------------------------------------------------
# stage 2: the loader on both paths
# ---------------------------------------------------------------------------------------------------------


def decision_record(disp) -> dict:
    """The decisions of a disposition: item, level and a short reason for every one (the long text is in the loader warnings)."""
    return {"blocked": disp.blocked, "block": [d.item for d in disp.blocks], "warn": [d.item for d in disp.warnings], "ignore": [d.item for d in disp.ignored],
            "sigma_terms": disp.sigma_terms, "nulled": disp.nulled}


def stage_load(root: Path) -> tuple[dict, object]:
    """``load_foot_input`` on the development and on the print path (``on_block="return"``: a blocked input is still tabulated).
    ``tight_only``: the rows the design below keeps on their tight side only, as the loader documents (``AllowanceBands.tight_only_quantities()``); a σ-exceeds-task flag of such a row only warns on the print path."""
    from shoe_cavity.config import ShoeConfig
    from shoe_cavity.contract import ContractError, load_foot_input

    tight_only = ShoeConfig.alternative(heel_width="tight").bands.tight_only_quantities()  # (the HW-tight design of the stored rehearsal; the connected default reports HW only)
    rec: dict = {}
    fi_dev = None
    for mode in ("development", "print"):
        try:
            fi = load_foot_input(root, mode=mode, on_block="return", tight_only=tight_only)
        except ContractError as e:  # an interface finding: the loader refuses the file
            rec[mode] = {"refused": f"{type(e).__name__}: {e}"}
            continue
        r = decision_record(fi.disposition)
        if mode == "development":
            fi_dev = fi
            g = fi.girth
            r["girth_used"] = list(g.get("used", []))
            r["girth"] = {q: {k: info.get(k) for k in ("estimate", "std", "bias", "mesh", "mesh_minus_estimate", "plane", "plane_offset_mm", "plane_angle_deg", "flags")}
                          for q, info in g.get("quantities", {}).items()}
            r["girth_unusable"] = g.get("unusable", {})
            r["girth_source"], r["girth_sources"] = g.get("source"), g.get("sources", {})
            r["consistency_mm"] = {k: float(v) for k, v in fi.consistency.items()}
            r["consistency_over_1mm"] = {k: float(v) for k, v in fi.consistency.items() if abs(v) > 1.0}
            r["measure_FL_FW"] = [float(fi.measure["FL"]), float(fi.measure["FW"])]
            r["warnings"] = list(fi.warnings)
            r["quantities"] = list(fi.uncertainty.names)
            r["std_total"] = {n: float(s) for n, s in zip(fi.uncertainty.names, fi.uncertainty.std)}
        rec[mode] = r
    return rec, fi_dev


# ---------------------------------------------------------------------------------------------------------
# stage 3: the alternative design
# ---------------------------------------------------------------------------------------------------------


def stage_design(fi, out: Path, case_id: str) -> dict:
    """``ShoeConfig.alternative()`` design, Gaussian tier, on the development input; looseness = last − foot − the band's own upper limit (the numbers of paper C8)."""
    from shoe_cavity.base_last import load_base_last
    from shoe_cavity.cavity import CavityCase
    from shoe_cavity.chance import ChanceConfig, Posterior
    from shoe_cavity.config import ALTERNATIVE_SLACK, ShoeConfig

    t0 = time.time()
    cfg = ShoeConfig.alternative(heel_width="tight")  # the numbers of paper C8: HW on its tight side
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    post = Posterior.from_uncertainty(fi.uncertainty, fi.measured())
    case = CavityCase(fi.targets(), post, load_base_last("gb"), cfg, ch)
    try:
        res = case.run("gauss")
    except Exception as e:  # noqa: BLE001 — what the chain does with this input is the finding
        return {"failed": f"{type(e).__name__}: {e}", "seconds": time.time() - t0}
    d, sz, prep = res.design, res.size, res.prepared
    tab = prep.table
    mc = res.mc["gauss"]
    rows = {}
    for row, nm in ROWS.items():
        if row not in tab.names:
            continue
        k = tab.names.index(row)
        hi_band = float(tab.hi[k]) - ALTERNATIVE_SLACK.get(row, 0.0)  # the band's own upper limit (the alternative design raises the loose limit by the slack)
        pq = mc["per_quantity"][row]
        rows[nm] = {
            "foot": float(tab.foot[k]), "last_minus_foot": float(d.g[row] - tab.foot[k]), "band_upper": hi_band, "looseness_nominal": float(d.g[row] - tab.foot[k] - hi_band),
            "looseness_p50": float(pq["allowance_p50"] - hi_band), "looseness_p90": float(pq["allowance_p90"] - hi_band), "tight_violation": float(pq["tight"]), "loose_violation": float(pq["loose"]),
        }
    lat = prep.ffd.apply(d.d)
    odir = out / "lasts"
    odir.mkdir(parents=True, exist_ok=True)
    lat.save(odir / f"{case_id}.npz")
    return {
        "size": {"n_size": float(sz.n_size), "L_last": float(sz.L_last), "toe_allowance": float(sz.allowance), "status": sz.status},
        "rows": rows, "joint_tight": float(mc["any_tight_with_toe"]), "joint_loose": float(mc["any_loose_with_toe"]),
        # tight-first relaxation the solve needed (σ units): >0 means a limit was not reachable inside the deformation bounds
        "relaxation": {
            "delta_tight": float(d.delta_tight), "delta_loose": float(d.delta_loose),
            "t_tight": {n: float(t) for n, t in zip(tab.names, d.t_tight) if t > 1e-6},
            "t_loose": {n: float(t) for n, t in zip(tab.names, d.t_loose) if t > 1e-6},
        },
        "deformation": {"surface_rms_mm": float(d.deformation["surface_rms_mm"]), "surface_max_mm": float(d.deformation["surface_max_mm"]), "n_at_bound": int(d.deformation["n_at_bound"])},
        "converged": bool(d.converged), "solver_status": d.solver_status, "seconds": time.time() - t0,
    }


def run_case(args) -> dict:
    import traceback

    case, data, out, do_design = args
    t0 = time.time()
    rec = {"id": case["id"], "scene": case["scene"], "tier": case["tier"], "group": case["group"], "footedness": case["footedness"]}
    try:
        root = out / "work" / case["id"] / "foot_input"
        rec["export"] = stage_export(case, Path(data), root)
        if rec["export"]["exported"]:
            rec["load"], fi = stage_load(root)
            if do_design and fi is not None:
                rec["design"] = stage_design(fi, out, case["id"])
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()
    rec["seconds"] = time.time() - t0
    print(f"  {case['id']:44s} {rec['seconds']:.0f} s", flush=True)
    return rec


# ---------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------


def kind(item: str) -> str:
    """A decision item without its tag: ``height_steep_view (girth_estimates.BG)`` → ``height_steep_view``, ``girth_estimate_missing:BG`` → ``girth_estimate_missing``;
    a group-level B4 flag keeps its prefix: ``b4:view_pose_uncertain:lateral`` → ``b4:view_pose_uncertain``."""
    head = item.split(" (")[0]
    prefix, rest = ("b4:", head[len("b4:"):]) if head.startswith("b4:") else ("", head)
    return prefix + rest.split(":")[0]


def q5(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return {"n": int(len(x)), "min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())} if len(x) else {"n": 0}


def summarise(recs: list[dict]) -> dict:
    ok = [r for r in recs if r.get("export", {}).get("exported") and "load" in r]
    out: dict = {"n_cases": len(recs), "n_exported": len(ok), "failed_export": [r["id"] for r in recs if not r.get("export", {}).get("exported")],
                 "errors": {r["id"]: r["error"].splitlines()[-1] for r in recs if "error" in r}}
    by = {"c5": [r for r in ok if r["scene"] == "c5"], "p01": [r for r in ok if r["scene"] == "p01"]}
    out["groups"] = {k: len(v) for k, v in by.items()}
    # the girth block
    out["girth_block"] = {"with_block": [r["id"] for r in ok if r["export"]["girth_block"]["present"]], "without_block": {r["id"]: r["export"]["no_block_reason"] for r in ok if not r["export"]["girth_block"]["present"]}}
    out["girth_block"]["n_with_block"] = len(out["girth_block"]["with_block"])
    # the dispositions
    for mode in ("development", "print"):
        loaded = [r for r in ok if "refused" not in r["load"].get(mode, {})]
        out[mode] = {
            "refused": [r["id"] for r in ok if "refused" in r["load"].get(mode, {})],
            "blocked": sum(r["load"][mode]["blocked"] for r in loaded), "of": len(loaded),
            "block_kinds": dict(Counter(k for r in loaded for k in {kind(i) for i in r["load"][mode]["block"]})),
            "warn_kinds": dict(Counter(k for r in loaded for k in {kind(i) for i in r["load"][mode]["warn"]})),
            "ignore_kinds": dict(Counter(k for r in loaded for k in {kind(i) for i in r["load"][mode]["ignore"]})),
            "blocked_by_provenance": sum("provenance" in " ".join(r["load"][mode]["block"]) for r in loaded),
        }
    # what would still block the print path once provenance and the assumed σ are measured (a counterfactual, not a result of the loader)
    rest = {r["id"]: sorted({kind(i) for i in r["load"]["print"]["block"]} - {"provenance=dev_estimate", "assumed_sigma_unvalidated"}) for r in ok if "refused" not in r["load"].get("print", {})}
    out["print_blockers_beyond_provenance"] = {"n_blocked": sum(1 for v in rest.values() if v), "of": len(rest), "kinds": dict(Counter(k for v in rest.values() for k in v)), "cases": [i for i, v in rest.items() if v]}
    dev = [r["load"]["development"] for r in ok if "refused" not in r["load"].get("development", {})]
    # what the girth route did
    diffs = {q: [g["girth"][q]["mesh_minus_estimate"] for g in dev if q in g["girth"]] for q in ("BG", "IG_GB")}
    # what the girth rows of the design are built on (decision thread 2026-10-19: "mesh_table_sigma" numbers are not quoted as design results)
    out["girth_source"] = dict(Counter(g.get("girth_source") for g in dev))
    out["mesh_minus_estimate_mm"] = {q: q5(v) for q, v in diffs.items()}
    out["plane_offset_mm"] = {q: q5([g["girth"][q]["plane_offset_mm"] for g in dev if q in g["girth"] and g["girth"][q].get("plane_offset_mm") is not None]) for q in ("BG", "IG_GB")}
    out["plane_angle_deg"] = {q: q5([g["girth"][q]["plane_angle_deg"] for g in dev if q in g["girth"] and g["girth"][q].get("plane_angle_deg") is not None]) for q in ("BG", "IG_GB")}
    out["plane_note_over_10mm_or_10deg"] = sum(1 for g in dev for q in g["girth"] if (g["girth"][q].get("plane_offset_mm") or 0) > 10 or (g["girth"][q].get("plane_angle_deg") or 0) > 10)
    out["consistency_over_1mm"] = {r["id"]: r["load"]["development"]["consistency_over_1mm"] for r in ok if r["load"].get("development", {}).get("consistency_over_1mm")}
    out["consistency_max_abs_mm"] = q5([max((abs(v) for v in g["consistency_mm"].values()), default=0.0) for g in dev])
    out["std_total_mm"] = {q: q5([g["std_total"].get(q) for g in dev]) for q in ("FL", "FW", "BG", "IG_GB", "HW", "BW")}
    # the design
    ds = [(r["id"], r["scene"], r["design"]) for r in ok if "design" in r]
    done = [(i, s, d) for i, s, d in ds if "failed" not in d]
    out["design"] = {
        "n": len(ds), "failed": {i: d["failed"] for i, s, d in ds if "failed" in d}, "converged": sum(d["converged"] for _, _, d in done), "of": len(done),
        "solver_status": dict(Counter(d["solver_status"] for _, _, d in done)), "size_status": dict(Counter(d["size"]["status"] for _, _, d in done)),
        "n_size": q5([d["size"]["n_size"] for _, _, d in done]), "joint_tight": q5([d["joint_tight"] for _, _, d in done]), "joint_loose": q5([d["joint_loose"] for _, _, d in done]),
        "surface_rms_mm": q5([d["deformation"]["surface_rms_mm"] for _, _, d in done]), "n_at_bound": q5([d["deformation"]["n_at_bound"] for _, _, d in done]),
        "rows": {nm: {k: q5([d["rows"][nm][k] for _, _, d in done if nm in d["rows"]]) for k in ("looseness_nominal", "looseness_p50", "looseness_p90", "tight_violation", "loose_violation")}
                 for nm in ROWS.values()},
        "rows_by_scene": {sc: {nm: q5([d["rows"][nm]["looseness_p50"] for _, s, d in done if s == sc and nm in d["rows"]]) for nm in ROWS.values()} for sc in ("c5", "p01")},
    }
    has_block = {r["id"]: r["export"]["girth_block"]["present"] for r in ok}
    out["design"]["rows_by_block"] = {
        name: {nm: q5([d["rows"][nm]["looseness_p50"] for i, _, d in done if has_block[i] == flag and nm in d["rows"]]) for nm in ROWS.values()}
        for name, flag in (("with_block", True), ("without_block", False))
    }
    # tight-first relaxation: a tight limit that the deformation bounds did not let the design reach (σ units of the row)
    out["design"]["relaxed_tight"] = {
        "n": sum(1 for _, _, d in done if d["relaxation"]["delta_tight"] > 1e-6),
        "quantities": dict(Counter(q for _, _, d in done for q in d["relaxation"]["t_tight"])),
        "delta_tight": q5([d["relaxation"]["delta_tight"] for _, _, d in done]),
        "cases_by_quantity": {q: sorted(i for i, _, d in done if q in d["relaxation"]["t_tight"]) for q in sorted({q for _, _, d in done for q in d["relaxation"]["t_tight"]})},
    }
    out["design"]["relaxed_loose_n"] = sum(1 for _, _, d in done if d["relaxation"]["delta_loose"] > 1e-6)
    return out


def write_tables(recs: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_case.json").write_text(json.dumps(with_environment({r["id"]: r for r in recs}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    cols = ["id", "tier", "block", "girth_source", "dev_blocked", "dev_block", "dev_warn", "print_blocked", "print_block", "girth_used", "BG_mesh_minus_est", "IG_GB_mesh_minus_est", "BG_plane_mm", "IG_GB_plane_mm",
            "size", "converged", "tight_relaxed", "BG_loose_p50", "IG_GB_loose_p50", "HW_loose_p50", "BW_loose_p50", "joint_tight", "joint_loose", "seconds"]
    with open(out / "per_case.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in recs:
            ld, dg = r.get("load", {}), r.get("design", {})
            dv, pr = ld.get("development", {}), ld.get("print", {})
            g = dv.get("girth", {})
            rw = dg.get("rows", {})
            f = lambda x, k=2: "" if x is None else f"{x:.{k}f}"  # noqa: E731
            w.writerow([
                r["id"], r["tier"], r.get("export", {}).get("girth_block", {}).get("present", ""), dv.get("girth_source", ""), dv.get("blocked", ""), ";".join(dv.get("block", [])), ";".join(dv.get("warn", [])),
                pr.get("blocked", ""), ";".join(pr.get("block", [])), ",".join(dv.get("girth_used", [])),
                f(g.get("BG", {}).get("mesh_minus_estimate")), f(g.get("IG_GB", {}).get("mesh_minus_estimate")), f(g.get("BG", {}).get("plane_offset_mm")), f(g.get("IG_GB", {}).get("plane_offset_mm")),
                f(dg.get("size", {}).get("n_size"), 1), dg.get("converged", ""), ";".join(f"{n}:{t:.2f}" for n, t in dg.get("relaxation", {}).get("t_tight", {}).items()), f(rw.get("BG", {}).get("looseness_p50")), f(rw.get("IG_GB", {}).get("looseness_p50")),
                f(rw.get("HW", {}).get("looseness_p50")), f(rw.get("BW", {}).get("looseness_p50")), f(dg.get("joint_tight"), 3), f(dg.get("joint_loose"), 3), f(r.get("seconds"), 0),
            ])


def write_markdown(recs: list[dict], out: Path) -> None:
    """per_case.md: one readable line per group (the numbers of per_case.csv with the flag kinds); stays in ``--out``, never in the repository."""
    f = lambda x, k=1: "" if x is None else f"{x:.{k}f}"  # noqa: E731
    lines = ["# 照片组联调演练（开发数据）：逐组表", "", "逐人逐组数字，只放共享文件夹，不入库。松量 = 楦 − 脚 − 国标带自己的上限（mm，P50）；放松 = 设计为到达紧侧而放松的量（σ 单位）。`girth_source` 是 `mesh_table_sigma` 的组（无围度块，网格值加表 σ）只是开发路径的兜底，**它们的松量不当设计结果引用**。", "",
             "| 组 | 围度块 | girth_source | 开发路径 | 打印路径（除 provenance、假设 σ 外的阻断） | 网格−Ĝ BG / IG_GB | 码差 | 紧侧放松 | 松量 BG | IG_GB | HW | BW | HW 紧侧违约 | 楦修改 RMS | 触界 |", "|" + "---|" * 15]
    for r in recs:
        ld, dg = r.get("load", {}), r.get("design", {})
        dv, pr = ld.get("development", {}), ld.get("print", {})
        g, rw = dv.get("girth", {}), dg.get("rows", {})
        rest = sorted({kind(i) for i in pr.get("block", [])} - {"provenance=dev_estimate", "assumed_sigma_unvalidated"})
        rl = dg.get("relaxation", {}).get("t_tight", {})
        lines.append("| " + " | ".join([
            r["id"], "有" if r.get("export", {}).get("girth_block", {}).get("present") else "无", dv.get("girth_source") or "—", "阻断" if dv.get("blocked") else "通过", "、".join(rest) or "—",
            f"{f(g.get('BG', {}).get('mesh_minus_estimate'))} / {f(g.get('IG_GB', {}).get('mesh_minus_estimate'))}" if g else "—", f(dg.get("size", {}).get("n_size"), 0),
            "、".join(f"{n} {t:.2f}" for n, t in rl.items()) or "—", f(rw.get("BG", {}).get("looseness_p50")), f(rw.get("IG_GB", {}).get("looseness_p50")), f(rw.get("HW", {}).get("looseness_p50")),
            f(rw.get("BW", {}).get("looseness_p50")), f(rw.get("HW", {}).get("tight_violation", 0) * 100) + " %", f(dg.get("deformation", {}).get("surface_rms_mm")), str(dg.get("deformation", {}).get("n_at_bound", "")),
        ]) + " |")
    (out / "per_case.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the derived/ folder of the private data repository")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--only", default="", help="comma-separated case ids or group names")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-design", action="store_true", help="export and load only")
    ap.add_argument("--summarise-only", action="store_true", help="rebuild the summary from per_case.json in --out")
    a = ap.parse_args()
    out, data = Path(a.out), Path(a.data).resolve()  # (the exporter runs in part 1's folder: paths must not depend on the current directory)
    if a.summarise_only:
        recs = [v for k, v in json.loads((out / "per_case.json").read_text(encoding="utf-8")).items() if k != "environment"]
    else:
        cases = build_cases(data)
        if a.only:
            keep = set(a.only.split(","))
            cases = [c for c in cases if c["id"] in keep or c["group"] in keep]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            recs = list(ex.map(run_case, [(c, str(data), out, not a.no_design) for c in cases]))
        print(f"{len(recs)} cases in {time.time() - t0:.0f} s")
        write_tables(recs, out)
    write_markdown(recs, out)
    S = summarise(recs)
    OUT_DOCS.mkdir(parents=True, exist_ok=True)
    if not a.only:
        (OUT_DOCS / "summary.json").write_text(json.dumps(with_environment(S), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(S, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
