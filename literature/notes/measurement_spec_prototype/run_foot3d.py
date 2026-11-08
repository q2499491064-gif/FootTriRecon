"""Apply the spec-v2.4 prototype to Foot3D Multiview GT scans and the authors' published fits.

Usage: python -I run_foot3d.py <P>
  <P>/foot3d_mv/<sid>/mesh.obj            GT scans (metres)
  <P>/paper_fits/<METHOD>/<sid>/mesh.obj   published fits (metres)
Writes results_foot3d_v2_4.json next to this script and prints summaries.
Footedness of Foot3D Multiview is not recorded, so it is inferred once from the GT scan (toe-line slope and
arch gap, with bands taken above the plantar contact height) and then passed explicitly to every mesh of that scene.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from foot_measure import (CONSTANT_SENSITIVITY, DEFAULTS, STABILITY_VARIANTS,  # noqa: E402
                          measure_foot, measurement_points)
from objio import load_obj  # noqa: E402

KEYS = ['FL', 'FW', 'FWd', 'FBmax', 'BW', 'BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH', 'HW', 'AL']
METHODS = ['FOUND', 'FOCUS_O', 'FOCUS_SFM', 'COLMAP']


def scalars(m):
    return {k: float(m[k]) for k in KEYS}


def ranges(V, F, side, pts, variants):
    vals = []
    for prm in variants:
        own = pts if 'resample_h' not in prm else None  # a new spacing needs a new point set
        vals.append(scalars(measure_foot(V, F, footedness=side, params=prm, points=own)))
    return {k: float(np.ptp([x[k] for x in vals])) for k in KEYS}


def main(P):
    rows = {}
    h, k = DEFAULTS['resample_h'], DEFAULTS['contact_q']
    for sid in sorted(os.listdir(f'{P}/foot3d_mv')):
        V, F = load_obj(f'{P}/foot3d_mv/{sid}/mesh.obj')
        V = V * 1000.0
        pts = measurement_points(V, F, h, k)
        g = measure_foot(V, F, points=pts)
        side = 'left' if g['medial_sign'] == -1 else 'right'
        g = measure_foot(V, F, footedness=side, points=pts)
        row = dict(footedness_inferred=side, GT=scalars(g), GT_flags=g['qc']['flags'],
                   GT_toe2_method=g['qc']['toe2_method'], GT_floor_offset=g['qc']['floor_offset'])
        row['stability_range_mm'] = {'GT': ranges(V, F, side, pts, STABILITY_VARIANTS)}
        row['constant_sensitivity_mm'] = {'GT': ranges(V, F, side, pts, CONSTANT_SENSITIVITY)}
        # mirror invariance check
        Vm, Fm = V * np.array([1.0, -1.0, 1.0]), F[:, ::-1]
        mm = scalars(measure_foot(Vm, Fm, footedness='right' if side == 'left' else 'left'))
        row['mirror_max_diff'] = max(abs(mm[k] - row['GT'][k]) for k in KEYS)
        # vertical translation (spec 8.2): FL and FW must not move (acceptance); heights and girths are measured
        # against the scene floor and move on purpose (sigma_ground transfer, spec 6.4)
        zs = {dz: scalars(measure_foot(V + [0.0, 0.0, dz], F, footedness=side)) for dz in (-20.0, -2.0, 2.0, 20.0)}
        row['z_shift_max_diff'] = max(abs(x[k] - row['GT'][k]) for x in zs.values() for k in ('FL', 'FW'))
        row['z_shift_slope'] = {k: float((zs[2.0][k] - zs[-2.0][k]) / 4.0) for k in ('BG', 'IG', 'IG_GB', 'IH', 'TH', 'BH', 'HPH', 'HW')}
        for meth in METHODS:
            pth = f'{P}/paper_fits/{meth}/{sid}/mesh.obj'
            if os.path.exists(pth):
                Vf, Ff = load_obj(pth)
                Vf = Vf * 1000.0
                pf = measurement_points(Vf, Ff, h, k)
                r = measure_foot(Vf, Ff, footedness=side, points=pf)
                row[meth] = scalars(r)
                row[meth + '_flags'] = r['qc']['flags']
                row[meth + '_toe2_method'] = r['qc']['toe2_method']
                row['stability_range_mm'][meth] = ranges(Vf, Ff, side, pf, STABILITY_VARIANTS)
        rows[sid] = row
        print(sid, side, {k: round(v, 1) for k, v in row['GT'].items()}, row['GT_flags'], flush=True)
    json.dump(dict(spec='spec-v2.4', rows=rows), open(os.path.join(HERE, 'results_foot3d_v2_4.json'), 'w'), indent=1)

    print('\nDefinition stability: range over', len(STABILITY_VARIANTS), 'search-parameter variants (mm), median / max')
    for name in ['GT'] + METHODS:
        have = [rows[s]['stability_range_mm'][name] for s in rows if name in rows[s]['stability_range_mm']]
        if have:
            print(f'  {name:9s} ' + '  '.join(f'{k} {np.median([x[k] for x in have]):.2f}/{max(x[k] for x in have):.2f}'
                                          for k in KEYS))
    print('Constant sensitivity on GT (information): range over', len(CONSTANT_SENSITIVITY), 'variants, median / max')
    have = [rows[s]['constant_sensitivity_mm']['GT'] for s in rows]
    print('  ' + '  '.join(f'{k} {np.median([x[k] for x in have]):.2f}/{max(x[k] for x in have):.2f}' for k in KEYS))
    print('mirror invariance, max diff over feet (mm):', round(max(rows[s]['mirror_max_diff'] for s in rows), 3))
    print('vertical shift +-2 / +-20 mm, FL and FW max diff over feet (mm, target <= 0.3):',
          round(max(rows[s]['z_shift_max_diff'] for s in rows), 3))
    print('height transfer d(size)/d(shift) at +-2 mm, median over feet:',
          {k: round(float(np.median([rows[s]['z_shift_slope'][k] for s in rows])), 2) for k in ('BG', 'IG', 'IG_GB', 'IH', 'TH', 'BH', 'HPH', 'HW')})
    print('GT meshes flagged toe2_split (report sizes with and without them):', [s_ for s_ in rows if 'toe2_split' in rows[s_]['GT_flags']])
    print('second-toe method on GT:', {m: sum(rows[s]['GT_toe2_method'] == m for s in rows)
                                       for m in ('profile', 'window', 'none')})
    print('\nError (method - GT), mm: mean | mean abs | max abs | share |err|<=2')
    for meth in METHODS:
        print(meth)
        for k in KEYS:
            e = np.array([rows[s][meth][k] - rows[s]['GT'][k] for s in rows if meth in rows[s]])
            print(f'  {k:6s} {e.mean():+7.2f} | {np.abs(e).mean():6.2f} | {np.abs(e).max():6.2f} | {np.mean(np.abs(e) <= 2):.2f}')
        ok = [abs(rows[s][meth]['FL'] - rows[s]['GT']['FL']) <= 2 and
              abs(rows[s][meth]['FW'] - rows[s]['GT']['FW']) <= min(2.0, 0.02 * rows[s]['GT']['FW'])
              for s in rows if meth in rows[s]]
        print(f'  FL<=2 mm and FW<=min(2 mm, 2%): {sum(ok)}/{len(ok)}')


if __name__ == '__main__':
    main(sys.argv[1])
