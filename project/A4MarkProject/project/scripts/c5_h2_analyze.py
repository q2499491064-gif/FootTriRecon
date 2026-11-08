"""H2 analysis (CPU): where does the heel term move the mesh? Sole-plane foot axis, heel and toe end points, bounding boxes, heel diagnostics.

For every group and every heel variant (``<h2>/<variant>/<group>``) against the original final mesh (``<runs>/<group>/final``) and the control refit
(``<h2>/control``): the foot axis is the principal axis of the vertices within 6 mm of the paper (the sole), the heel end is the end of the axis
where the mesh is narrower... here simply the end that moves more under the term is not assumed: the toe end is the end with the larger width
(the ball of the foot lies on the toe side). Reported (mm): length of the sole footprint along the axis (a proxy, not FL of the specification),
shift of the heel end and of the toe end along the axis (positive = outward), extents of the bounding box, and the per-view heel diagnostics of the run.

    python scripts/c5_h2_analyze.py --runs outputs/c5/locked --h2 outputs/c5_h2 --output outputs/c5_h2_analysis
"""
import argparse
import json
from pathlib import Path

import numpy as np

SOLE_MM = 6.0


def vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith('v ')])


def footprint(v):
    sole = v[v[:, 2] <= v[:, 2].min() + SOLE_MM]
    xy = sole[:, :2]
    centre = xy.mean(0)
    axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    t = (xy - centre) @ axis
    p = (xy - centre) @ np.array([-axis[1], axis[0]])
    lo, hi = np.percentile(t, 0.2), np.percentile(t, 99.8)
    edges = np.linspace(lo, hi, 11)
    width = [float(p[(t >= a) & (t < b)].max() - p[(t >= a) & (t < b)].min()) if ((t >= a) & (t < b)).sum() > 3 else 0.0
             for a, b in zip(edges[:-1], edges[1:])]
    toe_on_plus = int(np.argmax(width)) >= 5
    return dict(centre=centre, axis=axis if toe_on_plus else -axis, lo=lo, hi=hi)


def measure(v, ref):
    """Heel and toe end of the sole footprint along the reference axis (mm, from the reference centre), toe positive."""
    sole = v[v[:, 2] <= v[:, 2].min() + SOLE_MM]
    t = (sole[:, :2] - ref['centre']) @ ref['axis']
    return float(np.percentile(t, 0.2)), float(np.percentile(t, 99.8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--h2', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    variants = sorted(p.name for p in args.h2.iterdir() if p.is_dir() and p.name.startswith(('heel_', 'foot_')))
    rows, lines = {}, []
    header = '| 组 | 变体 | 足迹长度 对照 → 加后跟项 (mm) | 后跟端位移 | 趾端位移 | 包围盒 x / y / z 变化 (mm) | 后跟项 各视图 够到中位距离 (px) | 后跟顶点越出 mask 比例 |'
    lines += [header, '|---|---|---|---:|---:|---|---|---|']
    for run in sorted(p for p in args.runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name):
        base = vertices(run / 'final/candidate_mm.obj')
        ref = footprint(base)
        heel0, toe0 = measure(base, ref)
        for variant in variants:
            out = args.h2 / variant / run.name
            if not (out / 'candidate_mm.obj').exists():
                continue
            v = vertices(out / 'candidate_mm.obj')
            heel1, toe1 = measure(v, ref)
            result = json.loads((out / 'result.json').read_text(encoding='utf-8'))
            stats = (result.get('heel_term') or {}).get('final_per_view') or []
            row = dict(sole_length_base=toe0 - heel0, sole_length_heel=toe1 - heel1, heel_shift_outward=heel0 - heel1, toe_shift_outward=toe1 - toe0,
                       bbox_change=(np.ptp(v, 0) - np.ptp(base, 0)).tolist(), heel_weight=(result.get('heel_term') or {}).get('weight'),
                       reach_median_px=[s['median_reach_px'] for s in stats], outside_share=[s['share_heel_vertices_outside'] for s in stats])
            rows.setdefault(run.name.replace('__', '/'), {})[variant] = row
            lines.append(f"| {run.name.replace('__', '/')} | {variant} | {row['sole_length_base']:.1f} → {row['sole_length_heel']:.1f} | {row['heel_shift_outward']:+.1f} | "
                         f"{row['toe_shift_outward']:+.1f} | {' / '.join(f'{x:+.1f}' for x in row['bbox_change'])} | "
                         f"{' / '.join('-' if x is None else f'{x:.1f}' for x in row['reach_median_px'])} | {' / '.join(f'{x:.2f}' for x in row['outside_share'])} |")
    summary = []
    for variant in variants:
        sel = [r[variant] for r in rows.values() if variant in r]
        if sel:
            summary.append(f"| {variant} | {len(sel)} | {np.median([r['heel_shift_outward'] for r in sel]):+.1f} | {np.median([r['toe_shift_outward'] for r in sel]):+.1f} | "
                           f"{np.median([r['sole_length_heel'] - r['sole_length_base'] for r in sel]):+.1f} | "
                           f"{np.median([r['bbox_change'][1] for r in sel]):+.1f} |")
    table = '\n'.join(lines + ['', '| 变体 | 组数 | 后跟端位移中位数 | 趾端位移中位数 | 足迹长度变化中位数 | 包围盒 y 变化中位数 |', '|---|---:|---:|---:|---:|---:|'] + summary)
    (args.output / 'h2_table.md').write_text(table + '\n', encoding='utf-8')
    (args.output / 'h2_summary.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(table)


if __name__ == '__main__':
    main()
