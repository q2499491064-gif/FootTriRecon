#!/usr/bin/env python3
"""Reproduce stored M3 design records and judge them against the cross-run tolerance (not against equality).

Reruns the chosen (foot, configuration) jobs of ``demo_milestone3.py`` and compares each with ``docs/M3_results.json`` (or
``--results``): largest differences of the allowances and the surface displacement (mm), of the Monte-Carlo violation rates
(percentage points) and of the selected size, against ``shoe_cavity.envinfo.REPRODUCIBILITY_TOLERANCE``; these decide. The
largest difference of the design variables (mm) is printed as a reference only. Exit status 1 if any job is outside the
tolerance.

Usage: python scripts/check_m3_reproduction.py [--feet small,regular,large,wide] [--configs main] [--results <json>] [--out <json>]
(CPU, about 1.5 min per job, jobs run one after the other)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.envinfo import REPRODUCIBILITY_TOLERANCE, compare_job_records, environment_record  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feet", default=",".join(D.FEET))
    ap.add_argument("--configs", default="main")
    ap.add_argument("--results", default=str(ROOT / "docs" / "M3_results.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="", help="directory for the rerun job records (one JSON per job), for a closer look")
    a = ap.parse_args()
    stored = json.loads(Path(a.results).read_text(encoding="utf-8"))
    print(f"stored environment: {stored.get('environment', {}).get('packages', 'not recorded (older file)')}")
    rows, ok = [], True
    for tag in a.configs.split(","):
        for foot in a.feet.split(","):
            (_, _), new = D.run_job((foot, tag, False, D.RUNS[tag]))
            if "error" in new:
                raise SystemExit(f"{foot}/{tag} failed:\n{new['error']}")
            if a.dump:
                Path(a.dump).mkdir(parents=True, exist_ok=True)
                (Path(a.dump) / f"{foot}_{tag}.json").write_text(json.dumps(new, default=float), encoding="utf-8")
            r = {"foot": foot, "config": tag, **compare_job_records(new, stored["runs"][tag][foot])}
            rows.append(r)
            ok &= r["within_tolerance"]
            print(f"{foot:8s} {tag:14s} allowances ≤ {r['max_allowance_diff_mm']:.4f} mm, surface max ≤ {r['max_surface_max_diff_mm']:.3f} mm, "
                  f"violation rates ≤ {r['max_violation_rate_diff_pp']:.3f} pp ({r['where_violation_rate']}), "
                  f"size mismatch {r['size_mismatch'] or 'none'} → {'within' if r['within_tolerance'] else 'OUTSIDE'} the tolerance; "
                  f"[reference] design variables ≤ {r['max_design_variable_diff_mm']:.3f} mm ({r['where_design_variable']}, "
                  f"{'within' if r['design_variable_within_reference'] else 'beyond'} {REPRODUCIBILITY_TOLERANCE['design_variable_mm_reference']:g} mm)", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"environment": environment_record(), "jobs": rows}, indent=1, default=float), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
