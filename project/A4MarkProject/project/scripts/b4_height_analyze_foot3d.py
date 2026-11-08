"""Tables of the B4 height measurement on Foot3D Multiview (records of `b4_height_eval_foot3d.py`): per mask type and plane the error of the hull (E0), the arc (E1),
the conic (E2) and the learned correction (E3, `direct_measure/height_e3.json`, G tier) against the scan, the acceptance line of the specification (median |e|,
SD, coverage of the upper bound), the calibration of the Monte-Carlo sd, the components, the section widths and the flags.

    python scripts/b4_height_analyze_foot3d.py --dir <eval dir> [--e3 direct_measure/height_e3.json] [--exclude-sam 0042] [--out report.md]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from direct_measure.height_e3 import apply_e3, plane_features  # noqa: E402
from direct_measure.height_output import DEFAULT_METHODS, model_sd as class_sd, uncertainty_class  # noqa: E402

PLANES = ('IG', 'D', 'BG', 'IG_GB')
NAMES = {'IG': 'IH (IG, u=0.50)', 'D': 'H_D (u=0.553)', 'BG': 'BH (ball plane)', 'IG_GB': 'H_IGGB (oblique)'}
PARTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'edge', 'R', 'rho')


def stat(e):
    e = np.asarray([v for v in e if v is not None and np.isfinite(v)], float)
    if len(e) < 2:
        return f'n={len(e)}'
    return f'n={len(e)} bias {e.mean():+.2f} sd {e.std(ddof=1):.2f} med|e| {np.median(np.abs(e)):.2f} max|e| {np.abs(e).max():.2f}'


def load(d, exclude):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        r = json.load(open(f))
        if 'error' in r:
            print('ERROR', f, r['error'][-200:])
            continue
        if r['kind'] == 'sam' and r['sid'] in exclude:
            continue
        recs.append(r)
    return recs


def estimates(r, n, e3):
    h = r['heights'][n]
    t = r['truth']['planes'][n]['H']
    out = dict(hull=h['H_hull'], E1=h['E1']['H'] if h.get('E1') else np.nan, E2=h['E2']['H'] if h.get('E2') and 'H' in h['E2'] else np.nan,
               upper=r['upper'][n], truth=t)
    out['E3'] = apply_e3(h, r['cameras'], e3['planes'], n) if e3 and r.get('cameras') else None
    if out['E3'] is None:
        out['E3'] = np.nan
    f = plane_features(h, r['cameras']) if r.get('cameras') else None
    out['cls'] = 'single' if f and f['single'] else ('steep' if f and f['steep'] else 'regular')
    return out


def model_sd(e3, n, cls):
    """Residual sd of E3 on the G tier (leave one person out) for the uncertainty class of the plane record."""
    if not e3 or n not in e3['planes']:
        return 0.0
    bc = e3['planes'][n].get('loso_by_class', {})
    return bc.get(cls, {}).get('sd', e3['planes'][n]['loso_resid']['sd'])


def report(recs, kind, e3):
    sel = [r for r in recs if r['kind'] == kind]
    L = [f'### mask type: {kind}   ({len(sel)} cases)', '']
    if not sel:
        return L
    for n in PLANES:
        E = [estimates(r, n, e3) for r in sel]
        L.append(f'**{NAMES[n]}**')
        L.append('')
        L.append('| estimate | n | bias | SD | median abs error | max abs error |')
        L.append('|---|---|---|---|---|---|')
        for m in ('hull', 'E1', 'E2', 'E3'):
            e = np.array([x[m] - x['truth'] for x in E], float)
            e = e[np.isfinite(e)]
            if len(e) < 2:
                continue
            L.append(f'| {m} | {len(e)} | {e.mean():+.2f} | {e.std(ddof=1):.2f} | {np.median(np.abs(e)):.2f} | {np.abs(e).max():.2f} |')
        up = np.array([x['upper'] - x['truth'] for x in E], float)
        L.append('')
        L.append(f'upper bound (hull of masks dilated by hull_margin_k sigma_px): covers truth in {int((up >= 0).sum())}/{len(up)}; excess median {np.median(up):+.1f} mm, max {up.max():+.1f} mm. '
                 f'Nominal hull below truth in {int(sum(x["hull"] < x["truth"] for x in E))}/{len(E)}.')
        L.append('')
    return L


def calibration(recs, kind, e3, planes=PLANES):
    sel = [r for r in recs if r['kind'] == kind]
    L = [f'### Monte-Carlo sd against the error, {kind}', '', '| plane | estimate | median MC sd | mean z | SD of z | within 1 sd | within 2 sd | + model sd of the class (E3 LOSO, G tier) within 1 / 2 sd |', '|---|---|---|---|---|---|---|---|']
    for n in planes:
        for m in ('E1', 'E3'):
            z, sds, zt, hit1, hit2 = [], [], [], 0, 0
            for r in sel:
                est = estimates(r, n, e3)
                x = est[m]
                sd = r['mc']['total'].get(f'{n}.E1', {}).get('sd')
                if not np.isfinite(x) or sd is None or not np.isfinite(sd):
                    continue
                err = x - est['truth']
                z.append(err / max(sd, 1e-6))
                sds.append(sd)
                if m == 'E3' and e3 and n in e3['planes']:
                    zt.append(err / np.hypot(sd, model_sd(e3, n, est['cls'])))
            if len(z) < 3:
                continue
            z = np.array(z)
            tail = ''
            if zt:
                zt = np.array(zt)
                tail = f'{(np.abs(zt) <= 1).mean():.2f} / {(np.abs(zt) <= 2).mean():.2f}'
            L.append(f'| {n} | {m} | {np.median(sds):.2f} | {z.mean():+.2f} | {z.std(ddof=1):.2f} | {(np.abs(z) <= 1).mean():.2f} | {(np.abs(z) <= 2).mean():.2f} | {tail} |')
    L.append('')
    return L


def final_table(recs, kind, e3):
    """The reported height (DEFAULT_METHODS per plane), its sigma = hypot(MC sd, model sd of the uncertainty class incl. its bias) and how often the truth lies within
    +-1 sigma / +-1.96 sigma, next to the acceptance numbers."""
    sel = [r for r in recs if r['kind'] == kind]
    L = [f'### Reported height and sigma, {kind} (method per plane: {DEFAULT_METHODS})', '',
         '| plane | method | n | bias | SD | median abs error | max abs error | median sigma | within 1 sigma | within 1.96 sigma | upper bound covers |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for n in PLANES:
        m = DEFAULT_METHODS[n] if e3 else 'E1'
        err, sig, up = [], [], []
        for r in sel:
            est = estimates(r, n, e3)
            x = est[m]
            if not np.isfinite(x):
                continue
            key = f'{n}.E2' if m == 'E2' else f'{n}.E1'
            sd = r['mc']['total'].get(key, {}).get('sd')
            if sd is None or not np.isfinite(sd):
                continue
            err.append(x - est['truth'])
            sig.append(np.hypot(sd, class_sd(e3, n, m, est['cls'])))
            up.append(est['upper'] - est['truth'])
        if len(err) < 3:
            continue
        err, sig, up = np.array(err), np.array(sig), np.array(up)
        L.append(f'| {n} | {m} | {len(err)} | {err.mean():+.2f} | {err.std(ddof=1):.2f} | {np.median(np.abs(err)):.2f} | {np.abs(err).max():.2f} | {np.median(sig):.2f} | {(np.abs(err) <= sig).mean():.2f} | '
                 f'{(np.abs(err) <= 1.96 * sig).mean():.2f} | {int((up >= 0).sum())}/{len(up)} |')
    L.append('')
    return L


def components(recs, kind, planes=PLANES):
    sel = [r for r in recs if r['kind'] == kind]
    L = [f'### Components of the sd of E1 (median over cases), {kind}', '', '| plane | ' + ' | '.join(PARTS) + ' | total | RSS of parts |', '|---|' + '---|' * (len(PARTS) + 2)]
    for n in planes:
        cells, sq = [], 0.0
        for p in PARTS:
            v = [r['mc']['parts'][p].get(f'{n}.E1', {}).get('sd') for r in sel if p in r['mc']['parts']]
            v = [x for x in v if x is not None and np.isfinite(x)]
            med = float(np.median(v)) if v else np.nan
            cells.append(f'{med:.2f}')
            sq += med ** 2 if np.isfinite(med) else 0.0
        tot = [r['mc']['total'].get(f'{n}.E1', {}).get('sd') for r in sel]
        tot = [x for x in tot if x is not None and np.isfinite(x)]
        L.append(f'| {n} | ' + ' | '.join(cells) + f' | {np.median(tot):.2f} | {np.sqrt(sq):.2f} |')
    L.append('')
    edge = []
    for n in planes:
        d = [r['mc']['parts']['edge'].get(f'{n}.E1', {}).get('mean') - r['heights'][n]['E1']['H'] for r in sel if 'edge' in r['mc']['parts'] and r['heights'][n].get('E1')
             and r['mc']['parts']['edge'].get(f'{n}.E1', {}).get('mean') is not None]
        if d:
            edge.append(f'{n}: mean shift of E1 by the edge-bias draws {np.mean(d):+.2f} mm (median {np.median(d):+.2f})')
    L.append('Edge bias (one-sided erosion U(0, 1 mm), the mean is shifted down, SD of the part above): ' + '; '.join(edge))
    L.append('')
    return L


def widths(recs, kind):
    sel = [r for r in recs if r['kind'] == kind]
    L = [f'### Section widths and flags, {kind}', '', '| plane | W (prior heights) | W_hull | flags (cases) |', '|---|---|---|---|']
    for n in PLANES:
        eW = [r['heights'][n].get('W', np.nan) - r['truth']['planes'][n]['W'] for r in sel]
        eH = [r['heights'][n].get('W_hull', np.nan) - r['truth']['planes'][n]['W'] for r in sel]
        flags = {}
        for r in sel:
            for f in r['heights'][n]['flags']:
                flags[f] = flags.get(f, 0) + 1
        L.append(f'| {n} | {stat(eW)} | {stat(eH)} | ' + ', '.join(f'{k} {v}' for k, v in sorted(flags.items())) + ' |')
    L.append('')
    return L


def betas(recs, kind):
    sel = [r for r in recs if r['kind'] == kind]
    L = [f'### Effective depression angles beta (deg) of the roof lines, {kind}', '', '| case | IG | D | BG | IG_GB |', '|---|---|---|---|---|']
    for r in sel:
        cells = []
        for n in PLANES:
            h = r['heights'][n]
            e1 = h.get('E1') or {}
            cells.append(f'{e1.get("beta_left", float("nan")):.0f} / {e1.get("beta_right", float("nan")):.0f}')
        L.append(f'| {r["sid"]} | ' + ' | '.join(cells) + ' |')
    L.append('')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--e3', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'direct_measure', 'height_e3.json'))
    ap.add_argument('--exclude-sam', nargs='*', default=['0042'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    e3 = json.load(open(a.e3)) if os.path.exists(a.e3) else None
    recs = load(a.dir, a.exclude_sam)
    L = [f'cases: {sorted({r["sid"] for r in recs})}; SAM excluded: {a.exclude_sam}', '']
    for kind in ('gt_render', 'sam'):
        L += report(recs, kind, e3) + final_table(recs, kind, e3) + calibration(recs, kind, e3) + components(recs, kind) + widths(recs, kind) + betas(recs, kind)
    txt = '\n'.join(L)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)


if __name__ == '__main__':
    main()
