#!/usr/bin/env python3
"""Frame check of foot input directories: is the pternion (and axis) the file gives the mesh's own?

    python scripts/check_foot_input_frame.py ROOT [ROOT ...] [--json OUT.json]

Every directory below a ROOT that holds ``foot_measure.json`` and ``foot_mm.obj`` is checked with the loader's own rule
(``contract.frame_consistency``): the built-in aligner finds the pternion and the axis on the mesh, and they are compared with the frame
the loader would use — the file's ``landmarks.pternion`` + ``axis`` (world input) or the origin and +x axis (declared canonical input).
The table gives where the mesh's own pternion lies in the frame in use (``along`` the axis, + towards the toes; ``across``), the
floor-plane distance, the angle between the axes, and PASS / FAIL against ``PTERNION_TOL_MM`` / ``AXIS_TOL_DEG`` (1 mm / 1°; the axis is
not judged when the aligner flags its own axis as uncertain — a second-toe flag — and is then shown as is). A world
file without ``axis`` + ``landmarks.pternion`` is aligned by the loader itself and is listed as such (nothing to compare).
Read-only; the exit status is 1 when any input fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoe_cavity.contract import AXIS_TOL_DEG, PTERNION_TOL_MM, _frame_from_axis, axis_reference_uncertain, frame_consistency  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402


def check(d: Path) -> dict:
    m = json.loads((d / "foot_measure.json").read_text(encoding="utf-8"))
    V, F = read_obj(d / "foot_mm.obj")
    foot = m.get("footedness", "left")
    if m.get("frame", "world") == "canonical":
        frame, how = None, "canonical (trusted)"
    else:
        frame = _frame_from_axis(m, foot)
        how = "world, file axis + pternion"
        if frame is None:
            return {"dir": str(d), "frame": "world, aligned by the loader", "status": "n/a (the loader aligns the mesh itself)"}
    fc = frame_consistency(V, F, foot, frame)
    ok = fc["dist_mm"] <= PTERNION_TOL_MM and (fc["axis_deg"] <= AXIS_TOL_DEG or axis_reference_uncertain(fc["flags"]))
    return {"dir": str(d), "frame": how, **{k: (round(v, 3) + 0.0 if isinstance(v, float) else v) for k, v in fc.items()}, "status": "PASS" if ok else "FAIL"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    dirs = sorted({p.parent for r in a.roots for p in Path(r).rglob("foot_measure.json") if (p.parent / "foot_mm.obj").exists()})
    rows = []
    for d in dirs:
        try:
            rows.append(check(d))
        except Exception as e:  # keep going: one broken input must not hide the others
            rows.append({"dir": str(d), "status": f"ERROR {type(e).__name__}: {e}"})
    print("| 输入 | 框架 | 沿轴 (mm) | 横向 (mm) | 距离 (mm) | 轴差 (°) | aligner 标记 | 结论 |\n|---|---|---|---|---|---|---|---|")
    base = Path(a.roots[0])
    for r in rows:
        name = str(Path(r["dir"]).relative_to(base)) if Path(r["dir"]).is_relative_to(base) else r["dir"]
        print(f"| {name} | {r.get('frame', '')} | {r.get('along_mm', '')} | {r.get('across_mm', '')} | {r.get('dist_mm', '')} | {r.get('axis_deg', '')} | {', '.join(r.get('flags', []))} | {r['status']} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return 1 if any(r["status"].startswith(("FAIL", "ERROR")) for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
