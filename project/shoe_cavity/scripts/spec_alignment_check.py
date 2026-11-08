#!/usr/bin/env python3
"""Definition-version check: ``shoe_cavity.foot_measure`` (part 2's own implementation) against the part-1 measurement code.

Both implement the part-1 size-algorithm specification (``尺寸算法规格书``); part 2 implements it from the text and imports no
part-1 code. This script is the one place that puts the two side by side: it measures the same meshes with both and compares
every value, the flags and the second-toe path. It is run whenever the specification version moves (v2.4 now; again when v2.5
lands) and its aggregate goes to ``docs/spec_alignment/summary.json``; the per-mesh table goes to the shared folder.

Mesh sets are named ``NAME=DIR[:FILE[:SCALE]]``: every ``DIR/<case>/FILE`` is one left foot (default file ``mesh.obj``, scale 1000
= metres → mm), e.g. ``gt=/home/user/foottrirecon-data/Foot3D/Multiview`` or
``colmap=/home/user/foottrirecon-data/Foot3D/Multiview:colmap_mesh.obj``. The synthetic development foot (``foot_dev``) is always
added as the set ``synthetic`` (axis iterated, posed).

Usage: python scripts/spec_alignment_check.py --set gt=<dir> [--set ...] [--out docs/spec_alignment/summary.json] [--percase <dir>]
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART1_ROOT = ROOT.parent / "A4MarkProject" / "project"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.foot_dev import add_shank, random_pose, synthetic_foot  # noqa: E402
from shoe_cavity.foot_measure import SPEC_VERSION, measure_foot  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

QUANTITIES = ("FL", "FW", "FWd", "FBmax", "BW", "BG", "BG_allproj", "BH", "IG", "IG_GB", "IH", "TH", "HPH", "HW", "AL", "AHI")
TOL_MM = 1e-3  # two implementations of the same definition: agreement to a micrometre counts as identical
DEFAULT_PERCASE = Path("/mnt/project-files/shoe_cavity/定义对齐")
OUT_DOCS = ROOT / "docs" / "spec_alignment" / "summary.json"


def part1():
    """The part-1 measurement module (imported by path; it shares no code with ``shoe_cavity``)."""
    if str(PART1_ROOT) not in sys.path:
        sys.path.insert(0, str(PART1_ROOT))
    return importlib.import_module("measurement.foot_measure")


def load_set(spec: str):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    root, fname, scale = Path(parts[0]), (parts[1] if len(parts) > 1 and parts[1] else "mesh.obj"), float(parts[2]) if len(parts) > 2 else 1000.0
    for case in sorted(p.name for p in root.iterdir() if (p / fname).exists()):
        V, F = read_obj(root / case / fname)
        yield f"{name}/{case}", V * scale, F


def synthetic():
    """The parametric development foot, posed at random (smooth tip: the second toe comes from the anatomical window), and the
    same with a shank cylinder above the ankle."""
    rng = np.random.default_rng(7)
    V, F = synthetic_foot()
    yield "synthetic/posed", *random_pose(V, F, rng)
    yield "synthetic/shank", *random_pose(*add_shank(V, F), rng)


def comparable(flags) -> set:
    """Flags both implementations can produce: part 1 evaluates the sections 0 / 20 / ... / 100 %, part 2 a 5 % grid, so the
    section flags of the in-between stations have no counterpart."""
    def has_counterpart(f: str) -> bool:
        kind, _, tag = f.partition(":")
        return not (kind in ("leg_component_removed", "section_empty") and tag.isdigit() and int(tag) % 20)
    return {f for f in flags if has_counterpart(f)}


def compare(label: str, V: np.ndarray, F: np.ndarray, p1) -> dict:
    ours = measure_foot(V, F, "left")
    theirs = p1.measure_foot(V, F, "left")
    row: dict = {"case": label}
    row["undefined_mismatch"] = []  # one implementation has the quantity, the other reports it undefined (NaN)
    for k in QUANTITIES:
        a, b = ours.values.get(k, float("nan")), theirs.get(k, float("nan"))
        if np.isfinite(a) and np.isfinite(b):
            row[k] = float(abs(a - b))
        else:
            row[k] = 0.0
            if np.isfinite(a) != np.isfinite(b):
                row["undefined_mismatch"].append(k)
    qa, qb = ours.qc, theirs["qc"]
    row["floor_offset"] = abs(qa["floor_offset"] - qb["floor_offset"])
    row["toe2_method"] = f"{qa['toe2_method']}|{qb['toe2_method']}"
    fa, fb = comparable(ours.flags), comparable(qb["flags"])
    row["flags_only_ours"] = sorted(fa - fb)
    row["flags_only_part1"] = sorted(fb - fa)
    row["flags"] = sorted(ours.flags)
    for k in ("toe2_r", "toe2_skyline_dm", "toe2_sky_runs", "toe2_sky_agree"):
        a, b = qa.get(k), qb.get(k)
        row[f"qc_{k}"] = (None if a is None else float(a), None if b is None else float(b))
    return row


def summarise(rows: list[dict]) -> dict:
    by_set: dict = {}
    for r in rows:
        by_set.setdefault(r["case"].split("/")[0], []).append(r)
    out = {}
    for name, rs in by_set.items():
        worst = {k: max(r[k] for r in rs) for k in QUANTITIES}
        methods: dict = {}
        for r in rs:
            methods[r["toe2_method"]] = methods.get(r["toe2_method"], 0) + 1
        flag_counts: dict = {}
        for r in rs:
            for f in r["flags"]:
                flag_counts[f] = flag_counts.get(f, 0) + 1
        qc_diff = {}
        for k in ("toe2_r", "toe2_skyline_dm", "toe2_sky_runs", "toe2_sky_agree"):
            d = [abs(r[f"qc_{k}"][0] - r[f"qc_{k}"][1]) for r in rs if r[f"qc_{k}"][0] is not None and r[f"qc_{k}"][1] is not None
                 and np.isfinite(r[f"qc_{k}"][0]) and np.isfinite(r[f"qc_{k}"][1])]
            qc_diff[k] = {"n_compared": len(d), "max_abs_difference": float(max(d)) if d else None}
        out[name] = {
            "n": len(rs),
            "max_abs_difference_mm": {k: float(v) for k, v in worst.items()},
            "max_qc_difference": qc_diff,
            "max_floor_offset_difference_mm": float(max(r["floor_offset"] for r in rs)),
            "cases_with_value_difference": sorted(r["case"].split("/")[1] for r in rs if any(r[k] > TOL_MM for k in QUANTITIES)),
            "cases_with_undefined_mismatch": {r["case"].split("/")[1]: r["undefined_mismatch"] for r in rs if r["undefined_mismatch"]},
            "cases_with_flag_difference": sorted(r["case"].split("/")[1] for r in rs if r["flags_only_ours"] or r["flags_only_part1"]),
            "toe2_method_part2_part1": methods,
            "flag_counts_part2": dict(sorted(flag_counts.items())),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="NAME=DIR[:FILE[:SCALE]], repeatable")
    ap.add_argument("--out", type=Path, default=OUT_DOCS)
    ap.add_argument("--percase", type=Path, default=DEFAULT_PERCASE)
    a = ap.parse_args()
    p1 = part1()
    rows = []
    gens = [synthetic()] + [load_set(s) for s in a.set]
    for g in gens:
        for label, V, F in g:
            rows.append(compare(label, V, F, p1))
            r = rows[-1]
            worst = max(r[k] for k in QUANTITIES)
            print(f"{label:28s} max|Δ| {worst:9.4f} mm  undefined-mismatch {r['undefined_mismatch']}  toe2 {r['toe2_method']:20s} flags only ours {r['flags_only_ours']} only part1 {r['flags_only_part1']}", flush=True)
    summ = {"part2_spec_version": SPEC_VERSION, "part1_spec_version": p1.SPEC_VERSION, "tolerance_mm": TOL_MM, "sets": summarise(rows)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(with_environment(summ), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    a.percase.mkdir(parents=True, exist_ok=True)
    with open(a.percase / "per_case.csv", "w", newline="", encoding="utf-8") as fh:
        keys = ["case", *QUANTITIES, "undefined_mismatch", "floor_offset", "toe2_method", "flags_only_ours", "flags_only_part1", "flags"]
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            w.writerow([r[k] if not isinstance(r[k], list) else ";".join(r[k]) for k in keys])
    keep = ("n", "cases_with_value_difference", "cases_with_undefined_mismatch", "cases_with_flag_difference")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in keep} for k, v in summ["sets"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
