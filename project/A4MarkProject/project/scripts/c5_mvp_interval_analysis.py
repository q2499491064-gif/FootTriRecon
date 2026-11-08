"""Where does the MVP fit sit inside the B4 interval, and what makes the within-foot spread (plan A "tight", C5, 12 groups)?  CPU only, reads `summary.json` of `derived/c5/mvp/tight`.

For every group with a B4 point estimate and every size (FL, FW): d = fit - m_hat, the position t = (fit - lo) / (hi - lo) in the feasible interval [lo, hi] (0 = lower edge, 1 = upper edge), whether
the fit sits on an edge (distance to the nearest edge <= EDGE_MM), the interval width and whether the MC interval clipped it.  Then the within-foot variance (pooled over the feet with >= 2 groups, df
weighted) of fit = m_hat + d is split: var(m_hat) + var(d) + 2 cov(m_hat, d).  'fit' is the size of the selected mesh by spec v2.4 (`measurement.FL / FW`), 'M' the constrained quantity.

    python scripts/c5_mvp_interval_analysis.py --tight <derived/c5/mvp/tight> [--out report.md] [--json per_group.json]
"""
import argparse
import json
import os

import numpy as np

EDGE_MM = 0.05


def load(tight):
    s = json.load(open(os.path.join(tight, 'summary.json')))['groups']
    out = []
    for r in s:
        g = r['group'].replace('__', '/')
        row = dict(group=g, foot=g.rsplit('/', 1)[0], selected=r['selected'], flags=r['flags'], v1=False)
        for q in ('FL', 'FW'):
            c = r['constraints'][q]
            row[q] = dict(mode=c['mode'], m_hat=c['m_hat'], lo=c['lo'], hi=c['hi'], L=c.get('L'), U=c.get('U'), clipped=c.get('clipped_by_mc_interval'), M=c['M_final'], fit=r['measurement'][q],
                          violation=c['violation'], active=c['active'])
        out.append(row)
    return out


def pooled(rows, key):
    """df-weighted pooled within-foot variance of the per-group values key(row) and, for two keys, the covariance."""
    feet = {}
    for r in rows:
        feet.setdefault(r['foot'], []).append(r)
    return feet


def decompose(rows, q, which='fit'):
    feet = pooled(rows, None)
    ss = dict(fit=0.0, mh=0.0, d=0.0, cov=0.0)
    df = 0
    for f, rs in feet.items():
        if len(rs) < 2:
            continue
        mh = np.array([r[q]['m_hat'] for r in rs], float)
        ft = np.array([r[q][which] for r in rs], float)
        d = ft - mh
        n = len(rs) - 1
        ss['fit'] += np.var(ft, ddof=1) * n
        ss['mh'] += np.var(mh, ddof=1) * n
        ss['d'] += np.var(d, ddof=1) * n
        ss['cov'] += np.cov(mh, d, ddof=1)[0, 1] * n
        df += n
    if not df:
        return None
    return dict(df=df, sd_fit=float(np.sqrt(ss['fit'] / df)), sd_mhat=float(np.sqrt(ss['mh'] / df)), sd_d=float(np.sqrt(ss['d'] / df)), cov=float(ss['cov'] / df),
                share_mhat=float(ss['mh'] / ss['fit']), share_d=float(ss['d'] / ss['fit']), share_cov=float(2 * ss['cov'] / ss['fit']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tight', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--json', default=None)
    ap.add_argument('--v1', nargs='*', default=['people1/leftfoot/leftfoot3', 'people1/leftfoot/leftfoot4', 'people1/rightfoot/rightfoot3'], help='groups built on the v1 chain')
    a = ap.parse_args()
    rows = load(a.tight)
    for r in rows:
        r['v1'] = r['group'] in a.v1
    pt = {q: [r for r in rows if r[q]['mode'] == 'point'] for q in ('FL', 'FW')}
    L = ['# MVP (tight) against the B4 interval: position of the fit and split of the within-foot spread', '',
         f'{len(rows)} C5 groups; point estimates: FL {len(pt["FL"])}, FW {len(pt["FW"])}.  d = fit - m_hat, t = (fit - lo) / (hi - lo); on an edge = within {EDGE_MM} mm of lo or hi.', '']
    recs = []
    for q in ('FL', 'FW'):
        L += [f'## {q}', '', '| statistic | all point groups | without the v1 groups |', '|---|---|---|']
        sets = (pt[q], [r for r in pt[q] if not r['v1']])
        vals = []
        for rs in sets:
            d = np.array([r[q]['fit'] - r[q]['m_hat'] for r in rs])
            Md = np.array([r[q]['M'] - r[q]['m_hat'] for r in rs])
            w = np.array([r[q]['hi'] - r[q]['lo'] for r in rs])
            t = np.array([(r[q]['M'] - r[q]['lo']) / (r[q]['hi'] - r[q]['lo']) for r in rs])
            edge = np.array([min(r[q]['M'] - r[q]['lo'], r[q]['hi'] - r[q]['M']) <= EDGE_MM for r in rs])
            vals.append(dict(n=len(rs), d_mean=d.mean(), d_sd=d.std(ddof=1), d_absmax=np.abs(d).max(), Md_mean=Md.mean(), Md_sd=Md.std(ddof=1), w_med=np.median(w), w_min=w.min(), w_max=w.max(),
                             t_med=np.median(t), t_min=t.min(), t_max=t.max(), edge=int(edge.sum()), inside=int(sum(1 for r in rs if r[q]['violation'] <= 1e-6)),
                             clipped=int(sum(bool(r[q]['clipped']) for r in rs)), active=int(sum(bool(r[q]['active']) for r in rs))))
        def row(label, k, f='{:.2f}'):
            return f'| {label} | ' + ' | '.join(f.format(v[k]) for v in vals) + ' |'
        L += [row('groups', 'n', '{}'), row('d = fit - m_hat: mean (mm)', 'd_mean', '{:+.2f}'), row('d: SD (mm)', 'd_sd'), row('d: largest |d| (mm)', 'd_absmax'),
              row('constrained M - m_hat: mean (mm)', 'Md_mean', '{:+.2f}'), row('interval width: median (mm)', 'w_med'), row('interval width: smallest (mm)', 'w_min'), row('interval width: largest (mm)', 'w_max'),
              row('position t of M: median', 't_med'), row('position t: smallest', 't_min'), row('position t: largest', 't_max'),
              row(f'on an edge (<= {EDGE_MM} mm)', 'edge', '{}'), row('constraint active', 'active', '{}'), row('interval clipped by the MC interval', 'clipped', '{}'), '']
        L += [f'Within-foot split of the spread of the fit (pooled over feet with >= 2 groups; df = degrees of freedom):', '',
              '| scope | df | SD fit | SD m_hat | SD (fit - m_hat) | cov(m_hat, d) | share m_hat | share d | share 2 cov |', '|---|---|---|---|---|---|---|---|---|']
        for lab, rs in (('all point groups', pt[q]), ('without the v1 groups', [r for r in pt[q] if not r['v1']]),
                        ('the 9 groups of the B4 repeatability table (B4 usable, FIND converged)', [r for r in pt[q] if r['group'] in NINE])):
            x = decompose(rs, q)
            L.append(f"| {lab} | {x['df']} | {x['sd_fit']:.2f} | {x['sd_mhat']:.2f} | {x['sd_d']:.2f} | {x['cov']:+.2f} | {x['share_mhat']:.0%} | {x['share_d']:.0%} | {x['share_cov']:+.0%} |" if x else f'| {lab} | - | | | | | | | |')
        L.append('')
        for r in rows:
            recs.append(dict(group=r['group'], size=q, **{k: r[q][k] for k in ('mode', 'm_hat', 'lo', 'hi', 'M', 'fit', 'violation', 'active')}, v1=r['v1']))
    # per group table
    L += ['## Per group (mm)', '', '| group | v1 | FL m_hat | FL lo | FL hi | FL M | FL d | FL t | FW m_hat | FW lo | FW hi | FW M | FW d | FW t |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        c = []
        for q in ('FL', 'FW'):
            x = r[q]
            if x['mode'] != 'point':
                c += ['-', f"{x['lo']:.1f}", f"{x['hi']:.1f}", f"{x['M']:.2f}", '-', '-']
            else:
                c += [f"{x['m_hat']:.2f}", f"{x['lo']:.2f}", f"{x['hi']:.2f}", f"{x['M']:.2f}", f"{x['fit'] - x['m_hat']:+.2f}", f"{(x['M'] - x['lo']) / (x['hi'] - x['lo']):.2f}"]
        L.append(f"| {r['group']} | {'v1' if r['v1'] else ''} | " + ' | '.join(c) + ' |')
    txt = '\n'.join(L) + '\n'
    if a.out:
        open(a.out, 'w').write(txt)
    if a.json:
        json.dump(recs, open(a.json, 'w'), indent=1)
    print(txt)


NINE = ["people1/leftfoot/leftfoot3", "people1/leftfoot/leftfoot4", "people1/rightfoot/rightfoot1", "people1/rightfoot/rightfoot3", "people2/leftfoot/leftfoot3", "people2/rightfoot/rightfoot1",
        "people2/rightfoot/rightfoot2", "people2/rightfoot/rightfoot4", "people2/rightfoot/rightfoot5"]

if __name__ == '__main__':
    main()
