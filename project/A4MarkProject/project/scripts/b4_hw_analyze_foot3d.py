"""Heel width HW (B4) on Foot3D Multiview: error of the direct hull reading (`measure_heel_width`) and of its upper bound, the Monte-Carlo sd and its components, and
the population-regression alternative HW ~ FL (+ FW) fitted on Foot3D Meshes (leave one person out) and applied with the B4 FL / FW of the case.

    python scripts/b4_hw_analyze_foot3d.py --dir <hw eval dir> --meshes-hw <hw_truth.json> --meshes-truth <meshes_truth.json> [--exclude-sam 0042] [--out report.md]
"""
import argparse
import glob
import json
import os

import numpy as np

PARTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'edge', 'rho')


def stat(e):
    e = np.asarray([v for v in e if v is not None and np.isfinite(v)], float)
    if len(e) < 2:
        return f'n={len(e)}'
    return f'n={len(e)} bias {e.mean():+.2f} sd {e.std(ddof=1):.2f} med|e| {np.median(np.abs(e)):.2f} max|e| {np.abs(e).max():.2f}'


def load_regression(hw_path, truth_path, exclude=('0006',)):
    hw = {r['sid']: r for r in json.load(open(hw_path))['scans']}
    mt = {r['sid']: r for r in json.load(open(truth_path))['scans']}
    ids = sorted((set(hw) & set(mt)) - set(exclude))
    FL = np.array([mt[i]['FL'] for i in ids])
    FW = np.array([mt[i]['FW'] for i in ids])
    HW = np.array([hw[i]['truth']['W'] for i in ids])
    out = {}
    for name, X in (('FL', FL[:, None]), ('FL+FW', np.c_[FL, FW]), ('const', np.zeros((len(ids), 0)))):
        A = np.c_[np.ones(len(ids)), X]
        coef = np.linalg.lstsq(A, HW, rcond=None)[0]
        loo = []
        for i in range(len(ids)):
            m = np.arange(len(ids)) != i
            c = np.linalg.lstsq(A[m], HW[m], rcond=None)[0]
            loo.append(HW[i] - A[i] @ c)
        loo = np.array(loo)
        out[name] = dict(coef=coef, sd_loo=float(loo.std(ddof=1)), rms_loo=float(np.sqrt(np.mean(loo ** 2))), n=len(ids))
    return out


def predict(model, name, fl, fw):
    c = model[name]['coef']
    return c[0] + (c[1] * fl if name == 'FL' else (c[1] * fl + c[2] * fw if name == 'FL+FW' else 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--meshes-hw', required=True)
    ap.add_argument('--meshes-truth', required=True)
    ap.add_argument('--exclude-sam', nargs='*', default=['0042'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--write-regression', default=None, help='write heel_width_regression.json (HW ~ FL of the Meshes, with the Foot3D hold-out statistics)')
    a = ap.parse_args()
    recs = []
    for f in sorted(glob.glob(os.path.join(a.dir, '*.json'))):
        r = json.load(open(f))
        if 'error' in r:
            print('ERROR', f, r['error'][-200:])
            continue
        if r['kind'] == 'sam' and r['sid'] in a.exclude_sam:
            continue
        recs.append(r)
    reg = load_regression(a.meshes_hw, a.meshes_truth)
    L = ['Regression on Foot3D Meshes (32 scans, pose A): ' + '; '.join(f"HW ~ {k}: leave-one-person-out sd {v['sd_loo']:.2f} mm" for k, v in reg.items()), '']
    holdout = {}
    for kind in ('gt_render', 'sam'):
        sel = [r for r in recs if r['kind'] == kind]
        if not sel:
            continue
        t = np.array([r['truth']['HW'] for r in sel])
        est = np.array([r['hw']['HW'] for r in sel], float)
        hull = np.array([r['hw']['HW_hull'] for r in sel], float)
        up = np.array([r['upper']['HW_hull'] for r in sel], float)
        L += [f'### {kind} ({len(sel)} cases)', '',
              f'HW truth {t.mean():.1f} +- {t.std(ddof=1):.1f} mm',
              f'- direct (hull at the prior heights): {stat(est - t)}',
              f'- hull over 1..25 mm: {stat(hull - t)}',
              f'- upper bound (masks dilated): covers {int((up >= t).sum())}/{len(t)}, excess median {np.median(up - t):+.1f} mm',
              f'- direct minus the width of the whole foot-plus-leg silhouette is the leg effect: median FW-independent bias {np.median(est - t):+.1f} mm']
        for name in ('FL', 'FL+FW'):
            p = np.array([predict(reg, name, r['B4']['FL'], r['B4']['FW']) for r in sel])
            pt = np.array([predict(reg, name, r['truth']['FL'], r['truth']['FW']) for r in sel])
            L.append(f'- regression HW ~ {name} (B4 inputs): {stat(p - t)};  (truth FL / FW as inputs): {stat(pt - t)}')
            if name == 'FL':
                holdout[kind] = dict(n=len(t), bias=float((p - t).mean()), sd=float((p - t).std(ddof=1)), median_abs=float(np.median(np.abs(p - t))))
        L += ['', '| case | HW truth | direct | hull band | upper | camera elevations (deg) | azimuths (deg) |', '|---|---|---|---|---|---|---|']
        for r, tt, e, h, u in zip(sel, t, est, hull, up):
            L.append(f"| {r['sid']} | {tt:.1f} | {e - tt:+.1f} | {h - tt:+.1f} | {u - tt:+.1f} | " + ' / '.join(f"{c['elevation_deg']:.0f}" for c in r['cameras']) + ' | ' + ' / '.join(f"{c['azimuth_deg']:.0f}" for c in r['cameras']) + ' |')
        L += ['', '| quantity | median MC sd | ' + ' | '.join(PARTS) + ' |', '|---|---|' + '---|' * len(PARTS)]
        for q in ('HW', 'HW_hull'):
            tot = [r['mc']['total'].get(q, {}).get('sd') for r in sel]
            row = []
            for p in PARTS:
                v = [r['mc']['parts'].get(p, {}).get(q, {}).get('sd') for r in sel]
                v = [x for x in v if x is not None and np.isfinite(x)]
                row.append(f'{np.median(v):.2f}' if v else 'nan')
            L.append(f'| {q} | {np.nanmedian([x for x in tot if x is not None]):.2f} | ' + ' | '.join(row) + ' |')
        L.append('')
    if a.write_regression:
        reg = dict(model='FL', coef=[float(x) for x in reg['FL']['coef']], sd_loo=reg['FL']['sd_loo'], rms_loo=reg['FL']['rms_loo'], n=reg['FL']['n'], holdout=holdout,
                   holdout_bias_mm=float(np.mean([v['bias'] for v in holdout.values()])) if holdout else 0.0,
                   alt_FL_FW=dict(coef=[float(x) for x in reg['FL+FW']['coef']], sd_loo=reg['FL+FW']['sd_loo']), const_sd_loo=reg['const']['sd_loo'],
                   source='Foot3D Meshes pose A (32 persons, 0006 left out) HW = width of the section at u=0.16 FL, 1 <= z <= 25 mm (spec v2.4) against the truth FL; holdout = Foot3D Multiview '
                          '14 cases with the B4 FL (gt_render and unrefined SAM masks), mean of the two biases')
        json.dump(reg, open(a.write_regression, 'w'), indent=1)
    txt = '\n'.join(L)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)


if __name__ == '__main__':
    main()
