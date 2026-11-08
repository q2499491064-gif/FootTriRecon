#!/usr/bin/env python3
"""Milestone 3 on real scans: the chance-constrained designs on the Foot3D feet (development input).

The Foot3D meshes (14 subjects, GT scans) live in the private data repository and are NOT part of this repository
(internal use only, redistribution terms unclear). They are measured by the package's own implementation of the part-1
size-algorithm spec v2.4 (``shoe_cavity.foot_measure``, taken as left feet, axis iterated from the second toe) and given
the assumed uncertainty of the development input. Scans with a failed alignment (``axis_not_converged``) or implausible
dimensions are skipped and listed.

Only aggregate statistics are written to the repository (docs/M3_foot3d_summary[_<variant>].json,
docs/figs/m3_foot3d_rates[_<variant>].png); the per-subject numbers go to the shared project folder (``--percase``,
default /mnt/project-files/shoe_cavity/).

The scans stand on a scene floor z = 0 that lies about 4.5 mm below their soles (Foot3D platform). ``--variant contact``
lowers every scan by its own plantar contact height before the measurement, so that heights and girths are taken against
the foot's own sole (``main``, the development convention); ``scene`` keeps the scene floor (the specification's
convention). The foot-side measures of both conventions are tabulated in ``docs/M3_foot3d_ground_conventions.json``.

Usage: python scripts/demo_milestone3_foot3d.py [--variant main|scene|openrun|openrun_report|gb_report|bernstein6] [--methods m1,m2]
       [--root <Foot3D/Multiview>] [--percase <dir>] [--ground-only]                                              (CPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.foot_measure import measure_foot  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402
from shoe_cavity.quality import BLOCK, FLOOR_FLAGS, WARN, Rule, lookup  # noqa: E402


def screen(root: Path):
    """Measure every scan; returns (accepted case names, table of all cases with the reason for skipping)."""
    ok, table = [], {}
    for case in sorted(p.name for p in root.iterdir() if (p / "mesh.obj").exists()):
        V, F = read_obj(root / case / "mesh.obj")
        ms = measure_foot(V * 1000.0, F, "left")
        kd = ms.values
        reasons = []
        if "axis_not_converged" in ms.flags:
            reasons.append("axis_not_converged")
        if not 230.0 <= kd["FL"] <= 300.0:
            reasons.append(f"FL {kd['FL']:.0f} outside 230–300")
        if not all(np.isfinite(kd[k]) for k in ("BW", "IG_GB", "TH", "BH")) or kd["TH"] > 45.0 or kd["BH"] > 70.0:
            reasons.append("v2.4 measures missing or implausible")  # (HPH is report-only: undefined with an open heel band, rule P4: set to null)
        reasons += [f"blocked by P4 flag {f}" for f in ms.flags if f not in FLOOR_FLAGS and (lookup(f) or Rule(WARN, WARN, "")).dev == BLOCK]
        table[case] = {"FL": kd["FL"], "flags": ms.flags, "skipped": reasons}
        if not reasons:
            ok.append(case)
    return ok, table


# variant → overrides of the run configuration (see ``demo_milestone3.make_config``). The development comparison on Foot3D
# is made against the foot's own contact surface (decision thread 2026-10-16: consistent with the project's own data, where
# the foot stands on the calibration sheet); the scene-floor column stays alongside it for the comparison with the part-1 C3.
VARIANTS = {
    "main": {"ground": "contact"},  # GB-aligned base, B-spline FFD, rows BW, BG, IG_GB, HW constrained, instep-height floor; HPH reported
    "scene": {},  # the same against the scene floor as given (the specification's convention)
    "no_ih_floor": {"ground": "contact", "ih_floor": None},  # main without the instep-height floor
    "ih_floor_0": {"ground": "contact", "ih_floor": 0.0},  # floor sensitivity: last − foot ≥ 0 mm (main is −1 mm)
    "ih_floor_m2": {"ground": "contact", "ih_floor": -2.0},  # floor sensitivity: last − foot ≥ −2 mm
    "openrun": {"ground": "contact", "base": "openrun", "ih_floor": None},  # unreshaped Open Run template, same rows, no floor
    "openrun_report": {"ground": "contact", "base": "openrun", "report_only": ("instep_girth", "heel_protrusion"), "ih_floor": None},  # previous default
    "gb_report": {"ground": "contact", "report_only": ("instep_girth", "heel_protrusion"), "ih_floor": None},
    "bernstein6": {"ground": "contact", "length_basis": "bernstein", "n_length": 6, "ih_floor": None},
    # alternative design (decision thread 2026-10-16): the girths keep only their tight side: the loose limit of BG and IG_GB is the band's
    # upper limit + what the upper's elasticity (BG, half a size step) and the laces (IG_GB, a size step; loose limit 10.7 mm of Au et al. 2011)
    # absorb — PLACEHOLDERS of the learning thread, the real range Δ_adj is to be measured; FL, BW, HW keep both sides
    "girth_slack_p": {"ground": "contact", "girth_slack": {"ball_girth": 3.5, "instep_girth": 3.7}},
}
GROUND_KEYS = ("FL", "FW", "BW", "BG", "IG", "IG_GB", "HW", "IH", "TH", "BH", "HPH")


def ground_table(root: Path, ok: list[str]):
    """Foot-side measures of every accepted scan in both conventions: against the scene floor as given (the
    specification) and against the foot's own plantar contact surface (the scan lowered by its contact height)."""
    per, rows = {}, {k: [] for k in GROUND_KEYS}
    diffs = {k: [] for k in GROUND_KEYS}
    z_c = []
    for case in ok:
        V, F = read_obj(root / case / "mesh.obj")
        V = V * 1000.0
        a = measure_foot(V, F, "left")
        zc = float(a.qc["floor_offset"])
        b = measure_foot(V - np.array([0.0, 0.0, zc]), F, "left")
        per[case] = {"floor_offset": zc, **{k: {"scene": float(a.values[k]), "contact": float(b.values[k])} for k in GROUND_KEYS}}
        z_c.append(zc)
        for k in GROUND_KEYS:
            rows[k].append(a.values[k])
            diffs[k].append(a.values[k] - b.values[k])

    def stat(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]  # a quantity undefined for a scan (HPH with an open heel band) is left out, n says how many remain
        if v.size == 0:
            return {"median": None, "q25": None, "q75": None, "min": None, "max": None, "n": 0}
        return {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}

    agg = {"floor_offset_mm": stat(z_c), **{k: {"scene": stat(rows[k]), "scene_minus_contact": stat(diffs[k])} for k in GROUND_KEYS}}
    for k in GROUND_KEYS:
        agg[k]["contact"] = stat(np.asarray(rows[k]) - np.asarray(diffs[k]))
    return per, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(D.FOOT3D_ROOT))
    ap.add_argument("--percase", default="/mnt/project-files/shoe_cavity")
    ap.add_argument("--variant", default="main", choices=sorted(VARIANTS))
    ap.add_argument("--methods", default="", help="comma-separated subset of the tiers (default all)")
    ap.add_argument("--ground-only", action="store_true", help="only tabulate the foot-side measures in both ground conventions")
    a = ap.parse_args()
    root = Path(a.root)
    D.FOOT3D_ROOT = root
    os.environ["FOOT3D_ROOT"] = str(root)  # also for worker processes started with spawn
    ok, table = screen(root)
    print(f"{len(ok)} of {len(table)} scans accepted; skipped: { {k: v['skipped'] for k, v in table.items() if v['skipped']} }", flush=True)
    pc = Path(a.percase)
    if a.ground_only:
        per, agg = ground_table(root, ok)
        (ROOT / "docs" / "M3_foot3d_ground_conventions.json").write_text(json.dumps(with_environment(agg), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        try:
            pc.mkdir(parents=True, exist_ok=True)
            (pc / "M3_foot3d_ground_percase.json").write_text(json.dumps(with_environment(per), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        except OSError as e:  # pragma: no cover
            print("per-subject file not written:", e)
        return
    ov = VARIANTS[a.variant]
    sfx = "" if a.variant == "main" else f"_{a.variant}"
    methods = tuple(x for x in a.methods.split(",") if x) or D.ALL_METHODS
    jobs = [(f"f3d_{c}", a.variant, False, ov, methods) for c in ok]
    percase = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (name, _), out in ex.map(D.run_job, jobs):
            percase[name] = out
    first = percase[next(iter(percase))]
    qs, constrained, loose_c = first["quantities"], first["constrained"], first["loose_constrained"]

    def stat(vals):
        v = np.asarray(vals, float)
        return {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}

    summary = {
        "variant": a.variant, "overrides": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ov.items()},
        "ffd": first["ffd"], "ground": first["ground"], "report_only": first["report_only"], "n_scans": len(ok), "n_skipped": len(table) - len(ok),
        "skipped_reasons": sorted({r.split(" ")[0] for v in table.values() for r in v["skipped"]}),
        "note": "aggregate statistics only (median / quartiles / range over the accepted scans); per-subject numbers are kept in the shared project folder",
        "methods": {},
    }
    for m in methods:
        rows = [percase[n]["designs"][m] for n in percase]
        mc = lambda r, k="gauss": r["mc"][k]  # noqa: E731
        summary["methods"][m] = {
            "joint_tight_gauss": stat([mc(r)["any_tight_with_toe"] for r in rows]),
            "joint_loose_gauss": stat([mc(r)["any_loose_with_toe"] for r in rows]),
            "joint_tight_t5": stat([mc(r, "t")["any_tight_with_toe"] for r in rows]),
            "joint_loose_t5": stat([mc(r, "t")["any_loose_with_toe"] for r in rows]),
            "toe_tight": stat([mc(r)["toe"]["tight"] for r in rows]),
            "toe_loose": stat([mc(r)["toe"]["loose"] for r in rows]),
            "half_sizes_above_nearest": stat([percase[n]["designs"][m]["size"]["n_size"] - percase[n]["designs"]["c2"]["size"]["n_size"] for n in percase]),
            "size_status_counts": {s: int(sum(r["size"]["status"] == s for r in rows)) for s in sorted({r["size"]["status"] for r in rows})},
            "n_at_bound": stat([r["deformation"]["n_at_bound"] for r in rows]),
            "surface_max_mm": stat([r["deformation"]["surface_max_mm"] for r in rows]),
            "surface_rms_mm": stat([r["deformation"]["surface_rms_mm"] for r in rows]),
            "delta_tight_sigma": stat([r["delta_tight_sigma"] for r in rows]),
            "delta_loose_sigma": stat([r["delta_loose_sigma"] for r in rows]),
            "defect_mm_max": float(max(r["defect_mm"] for r in rows)),
            "n_converged": int(sum(r["converged"] for r in rows)),
            "residual_mm_max": float(max(r["residual_mm"] for r in rows)),
            "n_step_limited": stat([r["n_step_limited"] for r in rows]),
            "relinearizations": stat([r["relinearizations"] for r in rows]),
            "allowance": {q: stat([r["allowance"][q] for r in rows if q in r["allowance"]]) for q in qs},
            "graded_allowance": {q: stat([r["graded_allowance"][q] for r in rows if q in r["graded_allowance"]]) for q in qs},
            "unbanded_diagnostics": {k: stat([r["diagnostics"][k] for r in rows if k in r["diagnostics"]]) for k in ("instep_height_allowance", "ball_height_allowance", "toe_thickness_allowance", "graded_instep_height_allowance", "graded_ball_height_allowance", "graded_toe_thickness_allowance") if k in rows[0]["diagnostics"]},
            "per_quantity_tight": {q: stat([mc(r)["per_quantity"][q]["tight"] for r in rows if q in mc(r)["per_quantity"]]) for q, c in zip(qs, constrained) if c},
            "per_quantity_loose": {q: stat([mc(r)["per_quantity"][q]["loose"] for r in rows if q in mc(r)["per_quantity"]]) for q, c, cl in zip(qs, constrained, loose_c) if c and cl},
            "reported_rows": {
                q: {"tight": stat([mc(r)["per_quantity"][q]["tight"] for r in rows if q in mc(r)["per_quantity"]]), "loose": stat([mc(r)["per_quantity"][q]["loose"] for r in rows if q in mc(r)["per_quantity"]])}
                for q, c in zip(qs, constrained) if not c
            },
            "heel_protrusion_loose_report_only": stat([mc(r)["per_quantity"]["heel_protrusion"]["loose"] for r in rows if "heel_protrusion" in mc(r)["per_quantity"]]),
            "n_scans_without_heel_protrusion": int(sum("heel_protrusion" not in mc(r)["per_quantity"] for r in rows)),  # (HPH undefined: open heel band, set to null by the P4 rules)
            "inaccurate_solves": int(sum(r["solver_status"] != "optimal" for r in rows)),
        }
    summary["required_sigma_gauss_median"] = {q: float(np.median([percase[n]["required_sigma_gauss"][q] for n in percase if q in percase[n]["required_sigma_gauss"]])) for q in first["required_sigma_gauss"]}
    (ROOT / "docs" / f"M3_foot3d_summary{sfx}.json").write_text(json.dumps(with_environment(summary), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    try:
        pc.mkdir(parents=True, exist_ok=True)
        (pc / f"M3_foot3d_percase{sfx}.json").write_text(json.dumps(with_environment({"screening": table, "results": percase}), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    except OSError as e:  # pragma: no cover
        print("per-subject file not written:", e)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title, line in ((axs[0], "any_tight", "joint tight-side violation rate", 0.01), (axs[1], "any_loose", "joint loose-side violation rate", 0.10)):
        data = [[percase[n]["designs"][m]["mc"]["gauss"][key + "_with_toe"] for n in percase] for m in methods]
        ax.boxplot(data, tick_labels=[D.METHOD_LABELS[m] for m in methods], showmeans=True)
        ax.axhline(line, color="k", ls="--", lw=0.8)
        ax.set_title(f"{title}  (n = {len(percase)} Foot3D scans, nominal σ)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=20)
    fig.tight_layout()
    fig.savefig(D.FIGS / f"m3_foot3d_rates{sfx}.png", dpi=90)
    plt.close(fig)
    print("done ->", ROOT / "docs" / f"M3_foot3d_summary{sfx}.json")


if __name__ == "__main__":
    main()
