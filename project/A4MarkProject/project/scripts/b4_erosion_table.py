"""Sensitivity of the Foot3D B4 result to the SAM mask boundary: the same SAM masks, eroded by 0 / 1 / 2 px (kinds sam, sam_e1, sam_e2 of
b4_eval_foot3d.py), next to the silhouettes of the scan (upper limit).  Raw estimates, no calibration.

    python scripts/b4_erosion_table.py --res <b4_eval_foot3d output with the four kinds> [--out table.md]
"""
import argparse
import glob
import json
import os

import numpy as np

KINDS = ('gt_render', 'sam', 'sam_ref', 'sam_e1', 'sam_e2')
LABEL = {'gt_render': 'scan silhouettes (upper limit)', 'sam': 'SAM masks', 'sam_ref': 'SAM masks, edge refined (b4_refine_masks.py)', 'sam_e1': 'SAM masks eroded by 1 px',
         'sam_e2': 'SAM masks eroded by 2 px'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    recs = {}
    for f in sorted(glob.glob(os.path.join(a.res, '*.json'))):
        r = json.load(open(f))
        if 'error' not in r and r['kind'] in KINDS:
            recs[(r['sid'], r['kind'])] = r
    sids = sorted({s for s, _ in recs})
    L = [f'| mask | cases (runs / usable FL / usable FW) | FL mean / median abs / max abs error (usable) | FW mean / median abs / max abs error (usable) | FL and FW both within 2 mm (usable in both) | FL flagged (bounds only) |',
         '|---|---|---|---|---|---|']
    for k in KINDS:
        rs = [recs[(s, k)] for s in sids if (s, k) in recs]
        if not rs:
            continue
        e = {q: [(r['direct'][q]['estimate'] - r['truth'][q], bool(r['direct'][q]['bounds_only'])) for r in rs] for q in ('FL', 'FW')}
        use = {q: np.array([x for x, fl in e[q] if not fl and np.isfinite(x)]) for q in e}       # a run without an estimate counts as not usable
        both = [(abs(r['direct']['FL']['estimate'] - r['truth']['FL']) <= 2 and abs(r['direct']['FW']['estimate'] - r['truth']['FW']) <= 2) for r in rs
                if not r['direct']['FL']['bounds_only'] and not r['direct']['FW']['bounds_only'] and np.isfinite(r['direct']['FL']['estimate']) and np.isfinite(r['direct']['FW']['estimate'])]

        def cell(x):
            return f'{x.mean():+.2f} / {np.median(np.abs(x)):.2f} / {np.abs(x).max():.1f}' if len(x) else 'n/a'
        L.append(f"| {LABEL[k]} | {len(rs)} / {len(use['FL'])} / {len(use['FW'])} | {cell(use['FL'])} | {cell(use['FW'])} | {sum(both)} / {len(both)} | {sum(fl for _, fl in e['FL'])} |")
    text = '\n'.join(L) + '\n'
    print(text)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text)


if __name__ == '__main__':
    main()
