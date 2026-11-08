"""Uncertainty budget of the single-capture FL / FW from B4: which term stands between the first part and "FL and FW within 2 mm".

    python scripts/b4_budget_table.py "SAM=<b4_run_c5 dir>" "SAM edge refined=<b4_run_c5 dir>" --out budget.md

Per source (median over the C5 groups of the Monte-Carlo components) and per focal-length scenario: the shared terms (focal, pose, paper height, block scale) and
non-shared terms (contour, mask, widest-point height prior) in quadrature, then the probability |error| <= 2 mm under a Gaussian error with that sigma
(independent FL and FW for the joint column).  The focal term scales linearly with the relative focal sd; the run dir's own value is read from the records.
Model-error terms (the part of the Foot3D error that the Monte Carlo does not contain: FL 1.65, FW 0.85 mm for SAM masks) are added in
a second block, as a proxy for every source.

Focal scenarios (relative sd of the effective focal length of one capture):
  pooled formal          0.19 %   tied fit of the two zoom levels (b2_zoom_tied_fit.py, tie_f_r2)
  main (earlier)         0.50 %   the choice of the B4 report (matches the zoom-ratio check)
  per-capture scatter    1.09 %   sqrt(0.19^2 + 1.07^2): the scatter of the group focal factors about the pooled value (b2_group_focal_scatter.py)
  extras, formal x4      0.24 %   5-10 paper-only photos in the capture: formal sd 0.06 % (b2_extra_photo_sim.py) inflated by the ratio 4 of the out-of-fold dispersion to the formal sd of the pool
  extras, formal         0.06 %
"""
import argparse
import json
import math
import os

import numpy as np

SCENARIOS = (('pooled formal', 0.19), ('main (earlier B4 report)', 0.50), ('per-capture scatter', 1.09), ('paper-only extras, formal x4', 0.24), ('paper-only extras, formal', 0.06))
# the part of the Foot3D error beyond the Monte Carlo of the same cases, with the physical focal draw and the height prior inside the MC total (b4_export_mvp.foot3d_error: n = 9 / 11, SAM unrefined);
# before 2026-10-17: FL 1.37, FW 1.34 (legacy focal draw, height prior not in the MC variance that was subtracted, so FW absorbed it: double counted next to the MC total)
MODEL = dict(FL=1.65, FW=0.85)


def p_within(sigma, lim=2.0):
    return math.erf(lim / (sigma * math.sqrt(2.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='label=dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    L = ['| source | focal sd | quantity | focal | other shared (pose, paper height, block scale) | contour | mask | height prior | MC total (rss) | P(abs err <= 2 mm) | + model term: total | P(abs err <= 2 mm) |',
         '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for spec in a.runs:
        label, d = spec.split('=', 1)
        b = json.load(open(os.path.join(d, 'direct_measurements.json')))
        f_rel = float(np.median([b[g]['f_rel_sigma'] for g in b])) * 100.0
        comp = {}
        for q in ('FL', 'FW'):
            cs = [b[g]['direct'][q]['sigma_components'] for g in b if not b[g]['direct'][q]['bounds_only']]

            def md(grp, name):
                return float(np.nanmedian([c[grp].get(name, np.nan) for c in cs]))
            other = math.sqrt(md('shared', 'pose') ** 2 + md('shared', 'plane') ** 2 + md('shared', 'block_scale') ** 2)
            comp[q] = dict(per_percent=md('shared', 'focal') / f_rel, other=other, contour=md('nonshared', 'contour'), mask=md('nonshared', 'mask'), height=md('nonshared', 'height'))
        for name, f in SCENARIOS:
            sig = {}
            for q in ('FL', 'FW'):
                c = comp[q]
                focal = c['per_percent'] * f
                tot = math.sqrt(focal ** 2 + c['other'] ** 2 + c['contour'] ** 2 + c['mask'] ** 2 + c['height'] ** 2)
                tot_m = math.sqrt(tot ** 2 + MODEL[q] ** 2)
                sig[q] = (tot, tot_m)
                L.append(f"| {label} | {name} ({f:.2f} %) | {q} | {focal:.2f} | {c['other']:.2f} | {c['contour']:.2f} | {c['mask']:.2f} | {c['height']:.2f} | **{tot:.2f}** | {100 * p_within(tot):.0f} % | {tot_m:.2f} | {100 * p_within(tot_m):.0f} % |")
            L.append(f"| {label} | {name} | FL and FW both | | | | | | | {100 * p_within(sig['FL'][0]) * p_within(sig['FW'][0]):.0f} % | | {100 * p_within(sig['FL'][1]) * p_within(sig['FW'][1]):.0f} % |")
    text = '\n'.join(L) + '\n'
    print(text)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text)


if __name__ == '__main__':
    main()
