"""Girth method v4: the regression m1 refitted on the scan width read the way B4 reads it (step 0 of the closed-loop route, 2026-10-26).

The model is unchanged (G = a + b W + c H' per plane, BG and IG_GB); only the training width changes: W_rule of `ghat_b4rule_width.py` (rows rho_med H', rho_lat H' of the scan section, the priors
of `direct_measure/height_priors.json`) in place of the scan width W (full extent in z >= 1 mm).  BG and IG_GB are fitted together with the same recipe.  The width prior of the clip
(W_prior(FL, FW) +- 3 sd, `girth_regression_r2.robust_w`) is refitted on W_rule too.

    python scripts/wp1/ghat_b4rule_refit.py --w-rule <w_rule.json> --uq-truth <data>/derived/uq_foot/truth.json --addviews <5d sim dir> --data <data> \\
        --coef-out measurement/girth_coef_v4.json --sigma-out measurement/girth_sigma_v4.json --out <json> [--md <md>]

What it writes / prints (aggregates only):
  * the coefficients and the prior (`--coef-out`, read by `b4_export_girth_targets.py --girth-method v4`);
  * leave-one-person-out on the true inputs of the UQ scans (W_rule or W, H') for the two trainings;
  * the 5d synthetic samples (C0, d0, `ghat_width_sigma.addviews_rows`), leave one person out: v2 (deployed), v4 with the clipped B4 width, v4 with the raw B4 width; and the diagnosis
    B4 width - width of the same scan by the same rule (W_rule) and by the old definition (W);
  * the sigma file of the chosen recipe (`--sigma-out`, same format as `girth_sigma_v2.json`);
  * the Foot3D guard: G_hat - rule truth of the 13 cases for v2 and v4 (`b4_export_girth_targets.build`), the limit being v2 + 1 mm in RMSE per plane.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, HERE)
import girth_regression_r2 as G2  # noqa: E402
from girth_regression_r2 import robust_w  # noqa: E402
from ghat_width_sigma import PLANES, addviews_rows, m1, st, w_prior  # noqa: E402

GUARD_LIMIT_MM = 1.0


def stm(e):
    """`ghat_width_sigma.st` with the mean absolute error."""
    return dict(st(e), mae=float(np.abs(np.asarray(e, float)).mean()))


def v4_rows(w_rule_doc, scans):
    """{plane: [dict(pid, W, Hp, G, FL, FW)]}: the W_rule rows of the fBW qc-ok scans, G, H', FL, FW from the truth file (checked equal to the rows of `ghat_b4rule_width.py`)."""
    by = {r['sid']: r for r in w_rule_doc['scans']}
    out = {n: [] for n in PLANES}
    for r in scans:
        w = by.get(r['sid'])
        if w is None:
            continue
        for n in PLANES:
            p = w['planes'][n]
            if p.get('W_rule') is None:
                continue
            out[n].append(dict(pid=r['pid'], W=p['W_rule'], W_full=r['planes'][n]['W'], Hp=r['planes'][n]['Hp'], G=r['planes'][n]['G'], FL=r['FL'], FW=r['FW']))
    return out


def fit_m1(rows, key):
    X = np.array([[1.0, x[key], x['Hp']] for x in rows])
    return np.linalg.lstsq(X, np.array([x['G'] for x in rows]), rcond=None)[0]


def prior_of(rows, key):
    W = np.array([x[key] for x in rows])
    A = np.c_[np.ones(len(W)), [x['FW'] for x in rows], [x['FL'] for x in rows]]
    c = np.linalg.lstsq(A, W, rcond=None)[0]
    return dict(coef=c.tolist(), sd=float((W - A @ c).std(ddof=3)), clip_k=3.0)


def loso_true(rows, key):
    pids = np.array([x['pid'] for x in rows])
    e = np.zeros(len(rows))
    for p in np.unique(pids):
        te = pids == p
        c = fit_m1([x for x, k in zip(rows, te) if not k], key)
        for i in np.nonzero(te)[0]:
            e[i] = rows[i]['G'] - (c[0] + c[1] * rows[i][key] + c[2] * rows[i]['Hp'])
    return e


def synthetic(R, rows4, scans, wp_old, wp_new):
    """Leave one person out on the 5d samples.  Columns: v2 (coefficients on W, prior of W, robust B4 width: the deployed recipe), v4_robust (coefficients and prior on W_rule, robust B4 width),
    v4_raw (coefficients on W_rule, raw B4 width), and the diagnosis B4 width - scan width (same rule, old definition)."""
    out = {}
    for n in PLANES:
        X = R[n]
        sids = np.array([x['pid'] for x in X])
        W = np.array([x['W'] for x in X])
        FL, FW = [x['FL'] for x in X], [x['FW'] for x in X]
        Hp, G = np.array([x['Hp'] for x in X]), np.array([x['G'] for x in X])
        W_old, W_new = robust_w(W, FL, FW, wp_old[n]), robust_w(W, FL, FW, wp_new[n])
        wr = {x['pid']: x['W'] for x in rows4[n]}
        wf = {x['pid']: x['W_full'] for x in rows4[n]}
        d_rule = np.array([w - wr[p] if p in wr else np.nan for w, p in zip(W, sids)])
        d_full = np.array([w - wf[p] if p in wf else np.nan for w, p in zip(W, sids)])
        e = {k: np.zeros(len(X)) for k in ('v2', 'v4_robust', 'v4_raw')}
        for p in np.unique(sids):
            te = sids == p
            c2 = m1([r for r in scans if r['pid'] != p], n)
            c4 = fit_m1([x for x in rows4[n] if x['pid'] != p], 'W')
            e['v2'][te] = G[te] - (c2[0] + c2[1] * W_old[te] + c2[2] * Hp[te])
            e['v4_robust'][te] = G[te] - (c4[0] + c4[1] * W_new[te] + c4[2] * Hp[te])
            e['v4_raw'][te] = G[te] - (c4[0] + c4[1] * W[te] + c4[2] * Hp[te])
        out[n] = dict(persons=int(len(np.unique(sids))), rows=len(X), moved_old=int(np.sum(np.abs(W_old - W) > 1e-9)), moved_new=int(np.sum(np.abs(W_new - W) > 1e-9)),
                      b4_minus_rule=dict(mean=float(np.nanmean(d_rule)), sd=float(np.nanstd(d_rule, ddof=1)), n=int(np.isfinite(d_rule).sum())),
                      b4_minus_full=dict(mean=float(np.nanmean(d_full)), sd=float(np.nanstd(d_full, ddof=1)), n=int(np.isfinite(d_full).sum())),
                      **{k: stm(v) for k, v in e.items()})
    return out


def foot3d_guard(data, extra=None):
    """G_hat - rule truth of the Foot3D cases for v2 and v4 (the files `b4_export_girth_targets.build` writes), per plane."""
    import b4_export_girth_targets as X
    cases = json.load(open(f'{data}/derived/c2_foot3d/mvp_girth_offline/cases.json'))
    truth = {c['sid']: c['truth'] for c in cases}
    out = {}
    files = {m: X.build(data, X.width_of(m), m) for m in ('v2', 'v4')}
    for n in PLANES:
        ent = {}
        for m, doc in files.items():
            ee = {k.split('/')[-1]: p['planes'][n]['G_hat'] - truth[k.split('/')[-1]][n]['rule'] for k, p in sorted(doc['cases'].items()) if p['planes'][n].get('G_hat') is not None}
            e = np.array(list(ee.values()))
            ent[m] = dict(st(e), mae=float(np.abs(e).mean()), per_case={k: round(float(v), 2) for k, v in ee.items()})
        lim = ent['v2']['rms'] + GUARD_LIMIT_MM
        ent['limit_rms'] = lim
        ent['pass'] = bool(ent['v4']['rms'] <= lim)
        if extra:                                                    # other coefficient sets on the v2 inputs of the same cases (robust width, default heights)
            for tag, cf in extra.items():
                ee = np.array([cf[n] @ np.array([1.0, p['planes'][n]['W'], p['planes'][n]['Hp']]) - truth[k.split('/')[-1]][n]['rule'] for k, p in sorted(files['v2']['cases'].items())
                               if p['planes'][n].get('G_hat') is not None])
                ent[tag] = dict(st(ee), mae=float(np.abs(ee).mean()))
        out[n] = ent
    return out


def foot3d_width_diag(data):
    """B4 width (as it enters G_hat, before the clip) - the width of the truth scan (full extent, z >= 1 mm) on the Foot3D cases: the B4 reading against the training definition in this domain."""
    import b4_export_girth_targets as X
    e3 = json.load(open(f'{data}/derived/b4_heights/height_e3.json'))
    mv = G2.load_multiview(f'{data}/derived/b4_heights/f3d_eval', e3, 'default', exclude_sam=())['sam']
    out = {}
    for n in PLANES:
        d = np.array([x['W_raw'] - x['W_true'] for x in mv[n] if x['sid'] in X.CASES and x['sid'] != '0042' and np.isfinite(x['W_raw']) and np.isfinite(x['W_true'])])     # 0042: mask anomaly, no girth
        out[n] = dict(n=int(len(d)), mean=float(d.mean()), sd=float(d.std(ddof=1)))
    return out


def sigma_v4(res, recipe_key):
    return dict(schema='girth_sigma_v2/1', provenance='dev_estimate', girth_method='v4',
                recipe=f'm1 fitted on W_rule, H\', G of the UQ fBW scans (qc ok; W_rule = the scan width read at rho_med H\' / rho_lat H\' of height_priors.json, ghat_b4rule_width.py), '
                       f'{"robust B4 width with the prior refitted on W_rule" if recipe_key == "v4_robust" else "raw B4 width"}, default heights (E3 for BG, E1 for IG_GB)',
                samples='b4_addviews_sim.py --mode uq --n 3 --sets C0 --masks d0 --seed 0, B4 gate |FL error| <= 6, |FW error| <= 8 mm, E3 leave one person out (girth_estimate_stats.sample_rows)',
                statistic='sigma_reg = RMS of the leave-one-person-out residual, bias included; k68, k95 = quantiles of |residual| / sigma_reg',
                notes=['Synthetic leave-one-person-out: the coefficients are refitted without the held-out person; the width prior of the clip is fitted on all scans, as for v2.',
                       'The sigma includes the residual bias of the recipe; the error in the target domain is rechecked on real persons (P01 / P02, local).'],
                planes={n: dict(sigma_reg=res[n][recipe_key]['rms'], k68=res[n][recipe_key]['k68_rms'], k95=res[n][recipe_key]['k95_rms'], bias=res[n][recipe_key]['bias'], sd=res[n][recipe_key]['sd'],
                                n=res[n][recipe_key]['n'], persons=res[n]['persons']) for n in PLANES})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--w-rule', required=True)
    ap.add_argument('--uq-truth', required=True)
    ap.add_argument('--addviews', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--coef-out', default=None)
    ap.add_argument('--sigma-out', default=None)
    ap.add_argument('--sigma-recipe', choices=['v4_robust', 'v4_raw'], default='v4_robust')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    scans = [r for r in json.load(open(a.uq_truth))['scans'] if r['loading'] == 'fBW' and r.get('qc_ok', True)]
    doc = json.load(open(a.w_rule))
    rows4 = v4_rows(doc, scans)
    res = dict(w_rule_priors=doc['priors'], n_mismatch_truth=doc.get('n_mismatch_truth'))
    wp_old = {n: w_prior(scans, n) for n in PLANES}
    wp_new = {n: prior_of(rows4[n], 'W') for n in PLANES}
    coef = {n: fit_m1(rows4[n], 'W') for n in PLANES}
    coef_old = {n: m1(scans, n) for n in PLANES}
    res['planes'] = {}
    for n in PLANES:
        e_old, e_new = loso_true([dict(x, W=x['W_full']) for x in rows4[n]], 'W'), loso_true(rows4[n], 'W')
        dw = np.array([x['W'] - x['W_full'] for x in rows4[n]])
        res['planes'][n] = dict(n=len(rows4[n]), coef_v4=coef[n].tolist(), coef_v2=coef_old[n].tolist(), w_prior_v4=wp_new[n], w_prior_v2=wp_old[n],
                                w_rule_minus_w_full=dict(mean=float(dw.mean()), sd=float(dw.std(ddof=1)), min=float(dw.min()), max=float(dw.max())),
                                uq_true_inputs_loso=dict(v2=stm(e_old), v4=stm(e_new)))
    R, n_samples = addviews_rows(a.addviews, a.uq_truth)
    res['synthetic'] = synthetic(R, rows4, scans, wp_old, wp_new)
    res['synthetic']['n_samples'] = n_samples
    res['coef_5d_synthetic_trained'] = {n: np.linalg.lstsq(np.c_[np.ones(len(R[n])), robust_w([x['W'] for x in R[n]], [x['FL'] for x in R[n]], [x['FW'] for x in R[n]], wp_old[n]), [x['Hp'] for x in R[n]]],
                                                          np.array([x['G'] for x in R[n]]), rcond=None)[0].tolist() for n in PLANES}
    if a.coef_out:
        json.dump(dict(schema='girth_coef_v4/1', provenance='dev_estimate', girth_method='v4',
                       recipe='m1 (G = a + b W + c H\') fitted on W_rule, H\', G of the UQ fBW scans (qc ok); W_rule = scan width read at rho_med H\' (medial extreme) and rho_lat H\' (lateral extreme) '
                              'with the priors of direct_measure/height_priors.json (scripts/wp1/ghat_b4rule_width.py); the width prior of the clip refitted on W_rule',
                       rule_priors=doc['priors'], n_scans=len(scans),
                       planes={n: dict(coef=coef[n].tolist(), n=len(rows4[n]), w_prior=wp_new[n]) for n in PLANES}),
                  open(a.coef_out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    if a.sigma_out:
        json.dump(sigma_v4(res['synthetic'], a.sigma_recipe), open(a.sigma_out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    extra = {}
    for n in PLANES:                                                 # the 5d recipe: m1 fitted on the B4 rows (robust width of v2) of all persons, for reference
        X = R[n]
        Wr = robust_w([x['W'] for x in X], [x['FL'] for x in X], [x['FW'] for x in X], wp_old[n])
        extra.setdefault('coef_5d_synthetic_trained', {})[n] = np.linalg.lstsq(np.c_[np.ones(len(X)), Wr, [x['Hp'] for x in X]], np.array([x['G'] for x in X]), rcond=None)[0]
    res['foot3d_guard'] = foot3d_guard(a.data, extra)
    res['foot3d_b4_width_minus_scan_width'] = foot3d_width_diag(a.data)
    json.dump(res, open(a.out, 'w'), indent=1)
    for n in PLANES:
        r = res['planes'][n]
        print(n, 'n', r['n'], 'coef v2', np.round(r['coef_v2'], 3), 'v4', np.round(r['coef_v4'], 3), 'W_rule - W_full', {k: round(v, 2) for k, v in r['w_rule_minus_w_full'].items()})
        print('  UQ true-input LOSO', {k: (round(v['bias'], 2), round(v['sd'], 2), round(v['rms'], 2)) for k, v in r['uq_true_inputs_loso'].items()})
        s = res['synthetic'][n]
        print('  synthetic persons', s['persons'], 'rows', s['rows'], 'B4 W - W_rule', {k: round(v, 2) for k, v in s['b4_minus_rule'].items()}, 'B4 W - W_full', {k: round(v, 2) for k, v in s['b4_minus_full'].items()})
        print('  ', {k: (round(s[k]['bias'], 2), round(s[k]['sd'], 2), round(s[k]['rms'], 2)) for k in ('v2', 'v4_robust', 'v4_raw')})
    for n in PLANES:
        g = res['foot3d_guard'][n]
        print('Foot3D', n, {m: (round(g[m]['bias'], 2), round(g[m]['sd'], 2), round(g[m]['rms'], 2)) for m in ('v2', 'v4', 'coef_5d_synthetic_trained')}, 'limit', round(g['limit_rms'], 2), 'pass', g['pass'],
              'B4 W - scan W', {k: round(v, 2) for k, v in res['foot3d_b4_width_minus_scan_width'][n].items()})


if __name__ == '__main__':
    main()
