"""Check the second-toe ratio r (spec 2.4: anatomical window centred at m(M1) - r FW; v2.2-v2.3 fallback 0.45, draft 0.35; v2.4 window centre toe2_r = 0.44) against the FIND template keypoints.

Usage (from the code root): python scripts/c3_find_template_check.py <P> --out <OUT>
FOUND and FOCUS_O fits share the FIND template topology (44,395 vertices); the template keypoints are vertex 42683 (second toe tip),
10354 (medial extreme, 'inner extrema') and 29270 (lateral extreme, 'outer extrema'). For every such fit the mesh is measured with the
spec-v2 algorithm (footedness inferred once on the GT scan), and in the final foot-axis frame the position of the second toe between the
medial and the lateral ball extreme is
    r_caliper  = (m(M1) - m(v42683)) / (m(M1) - m(M5))        M1, M5 = the algorithm's own caliper points (what the anatomical window uses)
    r_template = (m(v10354) - m(v42683)) / (m(v10354) - m(v29270))     the template's own extremes (reference)
where m is the medial coordinate across the axis. The same ratio r_caliper is taken on the GT scans where the anterior-profile rule
found the second toe (toe2_method == 'profile'), using the measured second-toe tip. The window centre should sit in
the middle of the distributions of the measured second toes (profile rows). The template vertex 42683 is NOT the point the
profile rule finds (6-11 mm further lateral on the slope of the peak), so its ratio is reported but not used for the calibration.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement.evaluation import infer_footedness  # noqa: E402
from measurement.foot_measure import DEFAULTS, measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

TOE2, INNER, OUTER = 42683, 10354, 29270
TEMPLATE_METHODS = ['FOUND', 'FOCUS_O']


def mcoord(m, pt):
    """Medial coordinate of a scene point across the measured axis (larger = more medial); anchored at the pternion."""
    ax = np.array(m['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    return m['medial_sign'] * ((np.asarray(pt)[:2] - np.array(m['landmarks']['pternion'])[:2]) @ perp)


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), std=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)), min=float(x.min()), max=float(x.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, gt_ratio, caliper, templ, mismatch = [], [], {k: [] for k in TEMPLATE_METHODS}, {k: [] for k in TEMPLATE_METHODS}, []
    meas = {k: [] for k in TEMPLATE_METHODS}
    for sid in sorted(os.listdir(gt_root(a.data))):
        V, F = load_obj(f'{gt_root(a.data)}/{sid}/mesh.obj')
        V = V * 1000.0
        side = infer_footedness(V, F)
        g = measure_foot(V, F, footedness=side)
        row = dict(sid=sid, side=side, GT_toe2_method=g['qc']['toe2_method'])
        if g['qc']['toe2_method'] == 'profile':
            r = (mcoord(g, g['landmarks']['M1']) - mcoord(g, g['landmarks']['toe2'])) / g['FW']
            gt_ratio.append(float(r))
            row['GT_r_caliper'] = float(r)
        for meth in TEMPLATE_METHODS:
            Vf, Ff = load_obj(f'{a.data}/paper_fits/{meth}/{sid}/mesh.obj')
            Vf = Vf * 1000.0
            if len(Vf) <= max(TOE2, INNER, OUTER):
                mismatch.append(f'{meth}/{sid}')
                continue
            f = measure_foot(Vf, Ff, footedness=side)
            mm = {k: mcoord(f, Vf[i]) for k, i in (('toe2', TOE2), ('inner', INNER), ('outer', OUTER))}
            m1, m5 = mcoord(f, f['landmarks']['M1']), mcoord(f, f['landmarks']['M5'])
            rc = (m1 - mm['toe2']) / (m1 - m5)
            rt = (mm['inner'] - mm['toe2']) / (mm['inner'] - mm['outer'])
            caliper[meth].append(float(rc))
            if f['qc']['toe2_method'] == 'profile':
                meas[meth].append(float((m1 - mcoord(f, f['landmarks']['toe2'])) / (m1 - m5)))
            templ[meth].append(float(rt))
            row[meth] = dict(r_caliper=float(rc), r_template=float(rt), toe2_method=f['qc']['toe2_method'],
                             template_toe2_vs_measured_mm=float(np.linalg.norm(Vf[TOE2] - np.array(f['landmarks']['toe2']))))
        rows.append(row)
    summary = dict(gt_profile_r_caliper=stats(gt_ratio) if gt_ratio else None,
                   fit_r_caliper={k: stats(v) for k, v in caliper.items() if v},
                   fit_r_template={k: stats(v) for k, v in templ.items() if v},
                   fit_measured_r_caliper={k: stats(v) for k, v in meas.items() if v},
                   pooled_fit_r_caliper=stats(sum(caliper.values(), [])) if any(caliper.values()) else None,
                   topology_mismatch=mismatch, fallback_ratio_in_spec_draft=0.35, window_centre_now=DEFAULTS['toe2_r'], window_halfwidth_now=DEFAULTS['toe2_halfwidth'])
    json.dump(dict(rows=rows, summary=summary), open(os.path.join(a.out, 'find_template_check.json'), 'w'), indent=1)
    lines = ['# Second-toe ratio r vs FIND template keypoints', '',
             'r = (medial extreme - second toe tip) / (medial extreme - lateral extreme), across the final foot axis. Draft value 0.35; fallback 0.45 (v2.2-v2.3); anatomical window centre 0.44 +- 0.05 (v2.4).', '',
             '| source | n | mean | median | std | p10 | p90 | min | max |', '|---|---|---|---|---|---|---|---|---|']

    def line(name, s):
        return f'| {name} | {s["n"]} | {s["mean"]:.3f} | {s["median"]:.3f} | {s["std"]:.3f} | {s["p10"]:.3f} | {s["p90"]:.3f} | {s["min"]:.3f} | {s["max"]:.3f} |'

    for k in TEMPLATE_METHODS:
        if caliper[k]:
            lines.append(line(f'{k} fit, caliper M1/M5 (what the anatomical window uses), second toe = vertex {TOE2}', summary['fit_r_caliper'][k]))
    if summary['pooled_fit_r_caliper']:
        lines.append(line('FOUND + FOCUS_O pooled, caliper', summary['pooled_fit_r_caliper']))
    for k in TEMPLATE_METHODS:
        if templ[k]:
            lines.append(line(f'{k} fit, template extremes {INNER} / {OUTER}', summary['fit_r_template'][k]))
    for k in TEMPLATE_METHODS:
        if meas[k]:
            lines.append(line(f'{k} fit, second toe tip measured by the anterior profile (toe2_method = profile), caliper', summary['fit_measured_r_caliper'][k]))
    if gt_ratio:
        lines.append(line('GT scans where the anterior profile found the second toe, caliper', summary['gt_profile_r_caliper']))
    lines += ['', 'Topology mismatch (vertex id out of range): ' + (', '.join(mismatch) or 'none')]
    open(os.path.join(a.out, 'find_template_check.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
