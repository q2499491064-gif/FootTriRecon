"""Compare the B4 direct measurement with the C2 3-view fits on Foot3D Multiview (size errors against the scan, spec v2.4).

    python scripts/b4_analyze_foot3d.py --res <b4_eval_foot3d output> --c2 <results_c2.json> --out <dir> [--no-fig]

The G-tier calibration belongs to a 10x finer image scale and is not transferred. For Foot3D the bias correction and the model-error sigma are fitted
on the other 13 cases (leave-one-case-out), per mask type, on the cases whose quantity is not flagged underconstrained; the interval column is a
development estimate with k = 1.96. The outputs are
  b4_foot3d_report.md                  the tables
  direct_measurements_foot3d.json      per case and mask type the calibrated direct_measurements record (leave-one-case-out calibration)
  cal_foot3d_<kind>.json               the intercept-only calibration fitted on all cases (used for the C5 groups, FOCUS masks)
Per-case numbers of the scans are the public Foot3D Multiview dataset (not person data); the output stays in the scratch / private repository anyway.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from direct_measure.calibration import Calibration, finalize  # noqa: E402

C2_METHODS = [('FOCUS_O_3v_multistart', 'FOCUS-O 3 views, metric-prior multistart'), ('FOCUS_O_3v', 'FOCUS-O 3 views, default start'),
              ('FOUND_fit_3v', 'FOUND fit, 3 views')]
KINDS = ('gt_render', 'sam', 'focus')
LABEL = {'gt_render': 'scan silhouettes (upper limit)', 'sam': 'SAM foot + leg masks', 'focus': 'FOCUS predictor masks'}
QS = ('FL', 'FW')
K_DEV = 1.96
SIGMA_MODEL_FLOOR = 0.3


def load(res_dir):
    recs = {}
    for f in sorted(glob.glob(os.path.join(res_dir, '*.json'))):
        r = json.load(open(f))
        if 'error' not in r:
            recs[(r['sid'], r['kind'])] = r
    return recs


def pstats(e):
    e = np.asarray([x for x in e if np.isfinite(x)])
    return (np.nan,) * 4 if len(e) == 0 else (float(e.mean()), float(np.median(np.abs(e))), float(np.quantile(np.abs(e), 0.9)), float(np.abs(e).max()))


def raw_record(r):
    """Record of the form `finalize` needs (raw estimate, Monte Carlo of camera + contour + mask, the one-source Monte Carlo)."""
    d = r['direct']
    est = dict(FL=d['FL']['estimate'], FW=d['FW']['estimate'], FL_upper=d['FL']['hull_upper'], FW_upper=d['FW']['hull_upper'], qc=dict(flags=list(d['qc']['flags'])))
    mc = {q: dict(sd=d['mc']['raw'][q]['sd']) for q in QS}
    mc_parts = {k: {q: dict(sd=v[q]['sd']) for q in QS} for k, v in d['mc']['parts'].items()}
    return dict(estimate=est, mc=mc, mc_parts=mc_parts, geom={})


def fit_intercept_calibration(rows, q_flagged):
    """Intercept-only calibration: bias = mean error of the usable cases, sigma_model from the residual spread beyond the Monte-Carlo sd."""
    cal = Calibration(fl_features=[], fl_coef=[0.0], fw_features=[], fw_coef=[0.0], sigma_model=dict(FL=1.0, FW=1.0), k95=dict(FL=K_DEV, FW=K_DEV))
    for q in QS:
        use = [(e, s) for e, s, fl in rows[q] if not fl and np.isfinite(e)]
        if len(use) < 4:
            continue
        e = np.array([u[0] for u in use])
        s = np.array([u[1] for u in use])
        bias = float(e.mean())
        resid = e - bias
        var = max(float(np.mean(resid ** 2) - np.mean(s ** 2)), SIGMA_MODEL_FLOOR ** 2)
        if q == 'FL':
            cal.fl_coef = [bias]
        else:
            cal.fw_coef = [bias]
        cal.sigma_model[q] = float(np.sqrt(var))
    cal.meta = dict(domain='Foot3D Multiview 3-view subsets', n_cases=int(len(rows['FL'])), note='intercept-only bias + sigma_model from the usable cases; development estimate')
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--c2', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-fig', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    recs = load(a.res)
    sids = sorted(rows)
    n = len(sids)
    have = lambda s, k: (s, k) in recs                                           # noqa: E731  (a failed run has no record: counted as flagged / no estimate)
    nan = float('nan')
    err = {k: {q: np.array([recs[(s, k)]['direct'][q]['estimate'] - rows[s]['GT'][q] if have(s, k) else nan for s in sids]) for q in QS} for k in KINDS}
    flagged = {k: {q: np.array([bool(recs[(s, k)]['direct'][q]['bounds_only']) or not np.isfinite(err[k][q][i]) if have(s, k) else True for i, s in enumerate(sids)]) for q in QS} for k in KINDS}
    mc_sd = {k: {q: np.array([recs[(s, k)]['direct']['mc']['raw'][q]['sd'] if have(s, k) else nan for s in sids]) for q in QS} for k in KINDS}
    failed = {k: [s for s in sids if not have(s, k)] for k in KINDS}
    c2 = {}
    for key, _ in C2_METHODS:
        c2[key] = {q: np.array([rows[s][key][q] - rows[s]['GT'][q] if rows[s].get(key) else np.nan for s in sids]) for q in QS}

    # leave-one-case-out calibration per mask type
    loo_cal, corr, lo, up, sig = {}, {k: {q: np.full(n, np.nan) for q in QS} for k in KINDS}, {}, {}, {}
    full_cal = {}
    for k in KINDS:
        loo_cal[k] = []
        for i in range(n):
            tr = {q: [(err[k][q][j], mc_sd[k][q][j], flagged[k][q][j]) for j in range(n) if j != i] for q in QS}
            cal = fit_intercept_calibration(tr, None)
            loo_cal[k].append(cal)
            if not have(sids[i], k):
                continue
            res = finalize(raw_record(recs[(sids[i], k)]), cal)
            for q in QS:
                corr[k][q][i] = res[q]['estimate'] - rows[sids[i]]['GT'][q]
        full_cal[k] = fit_intercept_calibration({q: [(err[k][q][j], mc_sd[k][q][j], flagged[k][q][j]) for j in range(n)] for q in QS}, None)
        full_cal[k].meta['n_failed_runs'] = len(failed[k])
        full_cal[k].to_json(os.path.join(a.out, f'cal_foot3d_{k}.json'))

    # export of the calibrated records (leave-one-case-out calibration)
    export = {}
    for k in KINDS:
        for i, s in enumerate(sids):
            if not have(s, k):
                continue
            r = recs[(s, k)]
            d = json.loads(json.dumps(r['direct']))
            fin = finalize(raw_record(r), loo_cal[k][i])
            for q in QS:
                raw_est = d[q]['estimate']
                d[q].update(estimate=fin[q]['estimate'], sigma=fin[q]['sigma'], lower=fin[q]['lower'], upper=fin[q]['upper'], bounds_only=fin[q]['bounds_only'],
                            flags=fin[q]['flags'], raw_estimate=raw_est)
                if 'components' in fin[q]:                       # runs made with --no-components (the FOCUS comparison) have no split
                    d[q].update(sigma_components=fin[q]['components'], sigma_shared=fin[q]['sigma_shared'], sigma_nonshared=fin[q]['sigma_nonshared'],
                                sigma_all_components=fin[q]['sigma_all_components'])
            d['qc']['flags'] = [f for f in d['qc']['flags'] if f != 'uncalibrated'] + ['calibration_foot3d_leave_one_case_out']
            d['interval']['calibrated'] = True
            export.setdefault(s, {})[k] = dict(direct=d, truth=r['truth'], views=r['views'], n_views=r['n_views'])
    json.dump(export, open(os.path.join(a.out, 'direct_measurements_foot3d.json'), 'w'), indent=1, default=float)

    L = ['# B4 direct measurement against the C2 3-view fits on Foot3D Multiview', '',
         f'Size errors (mm) against the scan, spec v2.4, {n} cases, the C2 3-view subsets. B4 uses silhouettes rendered from the scan ("gt render", an upper limit) '
         'or the FOCUS-O predictor masks ("focus"); no template, no learned prior except the heights of the widest points (population mean). '
         'Raw = the estimate of the method; corrected = minus the mean error of the other cases (leave-one-case-out, usable cases only).', '',
         '## Per case (error = estimate - scan; * = flagged underconstrained: bounds only)', '',
         '| case | foot | views | B4 gt render FL / FW | B4 sam FL / FW | B4 focus FL / FW | multistart FL / FW | FOCUS-O default FL / FW | FOUND fit FL / FW |', '|---|---|---:|---|---|---|---|---|---|']

    def cell(arr, flag, i):
        v = arr[i]
        return 'n/a' if not np.isfinite(v) else f'{v:+.1f}' + ('*' if flag is not None and flag[i] else '')

    for i, s in enumerate(sids):
        nv = recs[(s, 'sam')]['n_views'] if have(s, 'sam') else 'failed'
        L.append(f"| {s} | {rows[s]['footedness_inferred']} | {nv} | "
                 + ' | '.join(f"{cell(err[k]['FL'], flagged[k]['FL'], i)} / {cell(err[k]['FW'], flagged[k]['FW'], i)}" for k in ('gt_render', 'sam', 'focus')) + ' | '
                 + ' | '.join(f"{cell(c2[key]['FL'], None, i)} / {cell(c2[key]['FW'], None, i)}" for key, _ in C2_METHODS) + ' |')

    def summary_row(label, fl, fw, mask=None):
        m = np.ones(n, bool) if mask is None else mask
        ok = np.isfinite(fl) & np.isfinite(fw) & m
        both = int(((np.abs(fl) <= 2) & (np.abs(fw) <= 2))[ok].sum())
        a1, a2 = pstats(fl[np.isfinite(fl) & m]), pstats(fw[np.isfinite(fw) & m])
        return (f"| {label} | {int((np.isfinite(fl) & m).sum())} / {int((np.isfinite(fw) & m).sum())} | {a1[0]:+.2f} / {a1[1]:.2f} / {a1[2]:.2f} / {a1[3]:.2f} | "
                f"{a2[0]:+.2f} / {a2[1]:.2f} / {a2[2]:.2f} / {a2[3]:.2f} | {both} of {int(ok.sum())} |")

    hdr = ['| method | n FL / FW | FL: mean / median abs / p90 abs / max abs | FW: mean / median abs / p90 abs / max abs | FL and FW both within 2 mm |', '|---|---|---|---|---:|']
    L += ['', '## Summary over the cases (every case, including the flagged ones)', ''] + hdr
    for k in KINDS:
        L.append(summary_row(f'B4 direct, {LABEL[k]}, raw', err[k]['FL'], err[k]['FW']))
    for key, label in C2_METHODS:
        L.append(summary_row(label, c2[key]['FL'], c2[key]['FW']))
    L += ['', '## B4 on the usable quantities (flagged quantities left out; each quantity has its own set of cases)', ''] + hdr
    for k in KINDS:
        label = f'B4 direct, {LABEL[k]}'
        for tag, e in (('raw', err[k]), ('corrected, leave-one-case-out', corr[k])):
            fl = np.where(flagged[k]['FL'], np.nan, e['FL'])
            fw = np.where(flagged[k]['FW'], np.nan, e['FW'])
            L.append(summary_row(f'{label}, {tag}', fl, fw))
    # same cases for the C2 numbers: where B4 FOCUS is usable
    use_both = ~flagged['sam']['FL'] & ~flagged['sam']['FW']
    L += ['', f'Same cases for every method (the {int(use_both.sum())} cases where B4 with SAM masks has both quantities usable):', ''] + hdr
    for k in KINDS:
        L.append(summary_row(f'B4 direct, {LABEL[k]}, raw', err[k]['FL'], err[k]['FW'], use_both))
        L.append(summary_row(f'B4 direct, {LABEL[k]}, corrected', corr[k]['FL'], corr[k]['FW'], use_both))
    for key, label in C2_METHODS:
        L.append(summary_row(label, c2[key]['FL'], c2[key]['FW'], use_both))

    L += ['', '## Spread, bounds and coverage of B4', '',
          '| mask | quantity | n usable / flagged | MC sd (median, camera + contour + mask) | calibrated sigma (median) | hull upper bound holds | median hull slack | 95 % interval coverage (corrected, k = 1.96) | k that covers every usable case | median |corrected error| |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    cov_out = {}
    for k in KINDS:
        for q in QS:
            fl = flagged[k][q]
            u = ~fl
            truth = np.array([rows[s]['GT'][q] for s in sids])
            av = [i for i, s in enumerate(sids) if have(s, k)]
            hold = np.mean([recs[(sids[i], k)]['direct'][q]['hull_upper'] >= truth[i] for i in av])
            slack = np.nanmedian([recs[(sids[i], k)]['direct'][q]['hull_upper'] - truth[i] for i in av])
            sg = np.array([export[s][k]['direct'][q]['sigma'] if have(s, k) else nan for s in sids])
            cov = float(np.mean(np.abs(corr[k][q][u]) <= K_DEV * sg[u])) if u.any() else float('nan')
            cov_out[(k, q)] = cov
            kneed = float(np.nanmax(np.abs(corr[k][q][u]) / sg[u])) if u.any() else float('nan')
            L.append(f"| {k} | {q} | {int(u.sum())} / {int(fl.sum())} | {np.nanmedian(mc_sd[k][q]):.2f} | {np.nanmedian(sg):.2f} | {hold * 100:.0f} % | {slack:.1f} | "
                     f"{cov * 100:.0f} % | {kneed:.2f} | {np.median(np.abs(corr[k][q][u])):.2f} |")
    L += ['', '## Sigma components (median over the cases; calibrated records)', '',
          '| mask | quantity | focal | pose | plane | block scale | shared total | contour | mask | model (leave-one-case-out) | non-shared total | sigma (all components) |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in KINDS:
        for q in QS:
            comps = [export[s][k]['direct'][q]['sigma_components'] for s in sids if have(s, k) and 'sigma_components' in export[s][k]['direct'][q]]
            if not comps:
                continue
            md = lambda grp, name: np.nanmedian([c[grp].get(name, np.nan) for c in comps])           # noqa: E731
            L.append(f"| {k} | {q} | {md('shared', 'focal'):.2f} | {md('shared', 'pose'):.2f} | {md('shared', 'plane'):.2f} | {md('shared', 'block_scale'):.2f} | {md('shared', 'rss'):.2f} | "
                     f"{md('nonshared', 'contour'):.2f} | {md('nonshared', 'mask'):.2f} | {md('nonshared', 'model'):.2f} | {md('nonshared', 'rss'):.2f} | "
                     f"{np.nanmedian([export[s][k]['direct'][q]['sigma_all_components'] for s in sids if have(s, k) and 'sigma_all_components' in export[s][k]['direct'][q]]):.2f} |")
    L += ['', 'Sensitivity of the width to the heights of the widest points (population prior, not part of the calibrated sigma): median sd '
          + ', '.join(f"{k} {np.nanmedian([recs[(s, k)]['direct']['mc']['parts']['height']['FW']['sd'] for s in sids if have(s, k)]):.2f} mm" for k in KINDS
                  if any('height' in recs[(s, k)]['direct']['mc']['parts'] for s in sids if have(s, k))) + '.', '']
    L += ['Runs without a result (the visual hull is empty near the floor): ' + '; '.join(f"{k}: {', '.join(v) or 'none'}" for k, v in failed.items()) + '. They count as no estimate (flagged).', '']
    L += ['## Calibration constants fitted on all cases (development estimate; not applied to the C5 groups)', '']
    for k in KINDS:
        c = full_cal[k]
        L.append(f"- {k}: FL bias {c.fl_coef[0]:+.2f} mm, sigma_model {c.sigma_model['FL']:.2f} mm; FW bias {c.fw_coef[0]:+.2f} mm, sigma_model {c.sigma_model['FW']:.2f} mm.")
    open(os.path.join(a.out, 'b4_foot3d_report.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    if not a.no_fig:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        x = np.arange(n)
        for ax, q in zip(axs, QS):
            for j, (arr, label) in enumerate([(err['gt_render'][q], 'B4, scan silhouettes'), (err['sam'][q], 'B4, SAM masks'), (err['focus'][q], 'B4, FOCUS masks'), (c2['FOCUS_O_3v_multistart'][q], 'multistart (C2)')]):
                ax.plot(x + (j - 1.5) * 0.2, arr, 'o', ms=5, label=label)
            ax.axhspan(-2, 2, color='0.9', zorder=0)
            ax.set_xticks(x)
            ax.set_xticklabels(sids, rotation=60, fontsize=7)
            ax.set_ylabel(f'{q} error (mm)')
            ax.axhline(0, color='k', lw=0.5)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'fig_b4_foot3d.png'), dpi=140)


if __name__ == '__main__':
    main()
