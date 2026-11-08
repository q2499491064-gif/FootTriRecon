"""Fit E3 (`direct_measure.height_e3`: E1 + learned correction) per plane on the synthetic G tier (`b4_height_synth.py` samples) and report it with
leave-one-person-out (LOSO) residuals.

    python scripts/b4_height_e3_fit.py --g <dir of samples> --out direct_measure/height_e3.json [--variant oracle|b4|both] [--lams 1 3 10]

`--variant`: which stations the training heights come from (`b4` = the B4 result of the sample, samples with a failed B4 FL / FW dropped; `oracle` = truth
axis / pternion / FL; `both` = the two stacked).  The deployed pipeline has B4 stations, so `b4` rows are always reported in the evaluation table.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from direct_measure.height_e3 import FEATURES, fit_ridge, plane_features, predict  # noqa: E402

PLANES = ('IG', 'D', 'BG', 'IG_GB')
VIEWS = ('top', 'medial', 'lateral')


def rows_of(g, variant, max_fl_err=6.0, max_fw_err=8.0):
    out = []
    for f in sorted(glob.glob(f'{g}/*.json')):
        r = json.load(open(f))
        if 'error' in r:
            continue
        b4_ok = abs(r['B4']['FL'] - r['truth']['FL']) <= max_fl_err and abs(r['B4']['FW'] - r['truth']['FW']) <= max_fw_err
        cams = [r['cameras'][v] for v in VIEWS]
        for var, key in (('b4', 'heights'), ('oracle', 'heights_oracle')):
            if var not in variant or (var == 'b4' and not b4_ok):
                continue
            for n in PLANES:
                h = r[key].get(n)
                t = r['truth']['planes'][n]
                feats = plane_features(h, cams) if h else None
                if feats is None:
                    continue
                out.append(dict(sid=r['sid'], k=r['k'], variant=var, plane=n, feats=feats, truth=t['H'], E1=h['E1']['H'], hull=h['H_hull'],
                                E2=h['E2']['H'] if h.get('E2') and 'H' in h['E2'] else np.nan))
    return out


def flag_class(f):
    """Uncertainty class of a plane record: 'single' (one roof line), 'steep' (beta > 30 deg) or 'regular'."""
    return 'single' if f['single'] else ('steep' if f['steep'] else 'regular')


def stat(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if len(e) < 2:
        return f'n={len(e)}'
    return f'n={len(e)} bias {e.mean():+.2f} sd {e.std(ddof=1):.2f} med|e| {np.median(np.abs(e)):.2f} p95|e| {np.quantile(np.abs(e), .95):.2f}'


def loso(rows, lam):
    sids = np.array([r['sid'] for r in rows])
    X = np.array([[r['feats'][k] for k in FEATURES] for r in rows])
    y = np.array([r['truth'] - r['E1'] for r in rows])
    pred = np.zeros(len(rows))
    for s in np.unique(sids):
        te = sids == s
        m = fit_ridge(X[~te], y[~te], lam)
        pred[te] = predict(m, [rows[i]['feats'] for i in np.nonzero(te)[0]])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variant', default='both', choices=['b4', 'oracle', 'both'])
    ap.add_argument('--lams', type=float, nargs='*', default=[1.0, 3.0, 10.0, 30.0])
    ap.add_argument('--report', default=None)
    a = ap.parse_args()
    variants = ('b4', 'oracle') if a.variant == 'both' else (a.variant,)
    L = []
    models = {}
    for n in PLANES:
        R = [r for r in rows_of(a.g, variants) if r['plane'] == n]
        if len(R) < 30:
            L.append(f'{n}: only {len(R)} rows, no model')
            continue
        best = None
        for lam in a.lams:
            p = loso(R, lam)
            e = np.array([r['truth'] - r['E1'] for r in R]) - p
            sd = float(np.sqrt(np.mean(e ** 2)))
            if best is None or sd < best[0]:
                best = (sd, lam, p)
        sd, lam, p = best
        X = np.array([[r['feats'][k] for k in FEATURES] for r in R])
        y = np.array([r['truth'] - r['E1'] for r in R])
        model = fit_ridge(X, y, lam)
        e3 = np.array([r['E1'] for r in R]) + p - np.array([r['truth'] for r in R])                          # LOSO E3 error
        L.append(f'== {n}  rows {len(R)} ({", ".join(variants)})  lam {lam}  persons {len({r["sid"] for r in R})}')
        L.append(f'   hull {stat([r["hull"] - r["truth"] for r in R])}')
        L.append(f'   E1   {stat([r["E1"] - r["truth"] for r in R])}')
        L.append(f'   E2   {stat([r["E2"] - r["truth"] for r in R])}')
        L.append(f'   E3   {stat(e3)}   (leave-one-person-out)')
        for v in ('b4', 'oracle'):
            sel = np.array([r['variant'] == v for r in R])
            if sel.sum() > 5:
                L.append(f'      E3 on {v:6s} rows: {stat(e3[sel])}')
        L.append('   weights (standardised): ' + ', '.join(f'{k} {w:+.2f}' for k, w in zip(FEATURES, model['w'])) + f'  intercept {model["b"]:+.2f}')
        cls = np.array([flag_class(r['feats']) for r in R])
        by_class, e1_by_class = {}, {}
        e1_err = np.array([r['E1'] - r['truth'] for r in R])
        for c in ('regular', 'steep', 'single'):
            m_ = cls == c
            if m_.sum() >= 5:
                e1_by_class[c] = dict(n=int(m_.sum()), bias=float(e1_err[m_].mean()), sd=float(e1_err[m_].std(ddof=1)), abs_q95=float(np.quantile(np.abs(e1_err[m_]), 0.95)))
                L.append(f'      E3 {c:8s} rows: {stat(e3[m_])}   |  E1: {stat(np.array([r["E1"] - r["truth"] for r in R])[m_])}')
                by_class[c] = dict(n=int(m_.sum()), bias=float(e3[m_].mean()), sd=float(e3[m_].std(ddof=1)), abs_q95=float(np.quantile(np.abs(e3[m_]), 0.95)), rms=float(np.sqrt(np.mean(e3[m_] ** 2))))
        models[n] = dict(model=model, lam=lam, n_rows=len(R), n_persons=len({r['sid'] for r in R}), loso_by_class=by_class, e1_by_class=e1_by_class, loso_resid=dict(sd=float(e3.std(ddof=1)), bias=float(e3.mean()),
                         q=[float(np.quantile(e3, q)) for q in (0.025, 0.16, 0.5, 0.84, 0.975)], abs_q95=float(np.quantile(np.abs(e3), 0.95))),
                         trained_on=a.variant)
    json.dump(dict(features=list(FEATURES), planes=models, note='E3 = E1 + b + w . z(features); fitted on the G tier (Foot3D Meshes pose A, exact masks); LOSO = leave one person out'), open(a.out, 'w'), indent=1)
    txt = '\n'.join(L)
    print(txt)
    if a.report:
        open(a.report, 'w').write(txt)


if __name__ == '__main__':
    main()
