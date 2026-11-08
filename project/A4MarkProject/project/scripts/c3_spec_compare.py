"""Per-size change between two C3 runs (e.g. spec-v2 -> spec-v2.1): python scripts/c3_spec_compare.py <OLD results_c3.json> <NEW results_c3.json> --out <OUT>

For every mesh set (GT scans and the four published fits) and every size present in both runs: the signed change (new - old) per scene,
reported as median / min / max over the 14 scenes. Also the change of the accuracy counts (FL, FW, BG, both) per method, and the mean
absolute IG error against the GT (old GT vs old fit, new GT vs new fit).
"""
import argparse
import json
import os

import numpy as np

SIZES = ['FL', 'FW', 'FWd', 'FBmax', 'BW', 'BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH', 'HW', 'AL']   # every size both runs have


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--out', required=True)
    ap.add_argument('--old-name', default='spec-v2')
    ap.add_argument('--new-name', default='spec-v2.1')
    a = ap.parse_args()
    old, new = json.load(open(a.old)), json.load(open(a.new))
    ro, rn = {r['sid']: r for r in old['rows']}, {r['sid']: r for r in new['rows']}
    sids = sorted(set(ro) & set(rn))
    meshes = ['GT'] + [m for m in ('FOUND', 'FOCUS_O', 'FOCUS_SFM', 'COLMAP') if all(m in ro[s] and m in rn[s] for s in sids)]
    res = {}
    lines = [f'# C3 sizes: {a.old_name} -> {a.new_name} ({len(sids)} scenes)', '',
             f'Change = {a.new_name} - {a.old_name} per scene, median [min, max] over scenes (mm). Sizes not in {a.old_name} are not listed.', '',
             '| mesh | ' + ' | '.join(SIZES) + ' |', '|---|' + '---|' * len(SIZES)]
    for m in meshes:
        row, res[m] = [], {}
        for k in SIZES:
            d = np.array([rn[s][m][k] - ro[s][m][k] for s in sids if rn[s][m] and ro[s][m] and k in rn[s][m] and k in ro[s][m]], float)
            d = d[np.isfinite(d)]                    # a size that is undefined (NaN, e.g. HPH with an open band) in either run is left out
            res[m][k] = [float(np.median(d)), float(d.min()), float(d.max())] if len(d) else None
            row.append(f'{np.median(d):+.2f} [{d.min():+.2f}, {d.max():+.2f}]' if len(d) else '-')
        lines.append(f'| {m} | ' + ' | '.join(row) + ' |')
    lines += ['', '## IG against the GT scan (fit - GT), bias / MAE / max abs (mm)', '', f'| method | {a.old_name} | {a.new_name} |', '|---|---|---|']
    for m in meshes[1:]:
        cells = []
        for rows in (ro, rn):
            e = np.array([rows[s][m]['IG'] - rows[s]['GT']['IG'] for s in sids], float)
            cells.append(f'{e.mean():+.2f} / {np.abs(e).mean():.2f} / {np.abs(e).max():.2f}')
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Accuracy counts (of %d): FL <= 2 mm, FW <= min(2 mm, 2 %%), both, BG <= 4 mm' % len(sids), '',
              f'| method | {a.old_name} | {a.new_name} |', '|---|---|---|']
    for m in meshes[1:]:
        cells = []
        for rows in (ro, rn):
            fl = [abs(rows[s][m]['FL'] - rows[s]['GT']['FL']) <= 2.0 for s in sids]
            fw = [abs(rows[s][m]['FW'] - rows[s]['GT']['FW']) <= min(2.0, 0.02 * rows[s]['GT']['FW']) for s in sids]
            bg = [abs(rows[s][m]['BG'] - rows[s]['GT']['BG']) <= 4.0 for s in sids]
            cells.append(f'{sum(fl)} / {sum(fw)} / {sum(x and y for x, y in zip(fl, fw))} / {sum(bg)}')
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'spec_compare.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'spec_compare.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
