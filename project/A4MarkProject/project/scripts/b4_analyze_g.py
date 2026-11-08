"""Calibrate and evaluate the B4 direct measurement on the G tier (results of b4_eval_g.py).

Protocol (split by scan = subject, fixed by the G-tier spec): the correction and sigma_model are fitted on `train`, the interval factor
k95 on `calib` (split-conformal), and everything is reported on `test` (and on calib for the record). A leave-one-scan-out
check over all 14 scans (fit on 13, evaluate on the 14th) shows how much the numbers depend on which scans are held out.

    python scripts/b4_analyze_g.py --res <b4_eval_g output dir> --out <dir> [--no-fig]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from direct_measure.calibration import Calibration, design, feature_value, finalize, fit_correction, model_sigma, underconstrained  # noqa: E402

FL_MODELS = {'constant': [], 'azimuth': ['abs_az_medial', 'abs_az_lateral']}
FW_MODELS = {'constant': [], 'top_tilt': ['top_lat'], 'top_tilt+slack': ['top_lat', 'fw_slack']}
SCALE_MODELS = {'FL': {'constant': [], 'geometry': ['fl_slack', 'side_sep', 'radius_dev']}, 'FW': {'constant': [], 'geometry': ['top_lat', 'fw_slack']}}


def load(res_dir):
    recs, bad = [], []
    for f in sorted(glob.glob(os.path.join(res_dir, '*.json'))):
        r = json.load(open(f))
        (bad if 'error' in r else recs).append(r)
    return recs, bad


def errs(recs):
    e_fl = np.array([r['estimate']['FL'] - r['truth']['FL'] for r in recs])
    e_fw = np.array([r['estimate']['FW'] - r['truth']['FW'] for r in recs])
    return e_fl, e_fw


def stats(e):
    e = np.asarray(e)
    return dict(n=len(e), mean=float(e.mean()), sd=float(e.std()), med_abs=float(np.median(np.abs(e))), p90_abs=float(np.quantile(np.abs(e), 0.9)),
                max_abs=float(np.abs(e).max()))


def loso_rmse(features, recs, err):
    """Leave-one-scan-out RMS error of the corrected estimate."""
    scans = np.array([r['scan'] for r in recs])
    res = np.zeros(len(recs))
    for s in np.unique(scans):
        m = scans == s
        coef = fit_correction(features, [r for r, k in zip(recs, m) if not k], err[~m])
        res[m] = err[m] - design(features, [r for r, k in zip(recs, m) if k]) @ coef
    return float(np.sqrt(np.mean(res ** 2)))


def choose(models, recs, err):
    scores = {k: loso_rmse(v, recs, err) for k, v in models.items()}
    best = 'constant'
    for k in models:                                     # a richer model must win by >= 5 % of the RMS error
        if k != 'constant' and scores[k] < 0.95 * scores[best]:
            best = k
    return best, scores


def fit_scale(recs, resid, feats):
    """log(|r| + 0.3) regressed on the features: returns the coefficients of the features (the constant is absorbed into kappa)."""
    if not feats:
        return []
    A = np.array([[feature_value(f, r) for f in feats] for r in recs])
    A = A - A.mean(0)
    y = np.log(np.abs(resid) + 0.3)
    return np.linalg.solve(A.T @ A + 1e-3 * len(y) * np.eye(A.shape[1]), A.T @ (y - y.mean())).tolist()


def usable(recs, kind):
    """Samples whose quantity is a point estimate (not flagged heel / toe / fw underconstrained)."""
    return [r for r in recs if not underconstrained(r['estimate'])[kind]]


def fit_calibration(train, calib, scale_choice=None):
    """Correction, model-error scale and k95 are fitted per quantity on the usable (unflagged) samples only: a flagged quantity is reported
    as bounds, so the point-estimate calibration should not be bent by it."""
    scale_choice = scale_choice or {'FL': 'geometry', 'FW': 'geometry'}
    tr = {k: usable(train, k) for k in ('FL', 'FW')}
    e = {k: np.array([r['estimate'][k] - r['truth'][k] for r in tr[k]]) for k in tr}
    fl_name, fl_scores = choose(FL_MODELS, tr['FL'], e['FL'])
    fw_name, fw_scores = choose(FW_MODELS, tr['FW'], e['FW'])
    cal = Calibration(fl_features=FL_MODELS[fl_name], fw_features=FW_MODELS[fw_name])
    cal.fl_coef = fit_correction(cal.fl_features, tr['FL'], e['FL']).tolist()
    cal.fw_coef = fit_correction(cal.fw_features, tr['FW'], e['FW']).tolist()
    for kind in ('FL', 'FW'):
        feats, coef = (cal.fl_features, cal.fl_coef) if kind == 'FL' else (cal.fw_features, cal.fw_coef)
        resid = e[kind] - design(feats, tr[kind]) @ np.asarray(coef)
        sf = SCALE_MODELS[kind][scale_choice[kind]]
        cal.scale_features[kind] = sf
        cal.scale_coef[kind] = fit_scale(tr[kind], resid, sf)
        cal.sigma_model[kind] = 1.0
        unit = np.array([model_sigma(cal, kind, r) for r in tr[kind]])            # exp(coef . x) for kappa = 1
        s_mc = np.array([r['mc'][kind]['sd'] for r in tr[kind]])
        # kappa: root-mean-square of the residual in units of the scale model, with the Monte-Carlo variance taken out
        cal.sigma_model[kind] = float(np.sqrt(max(np.mean(resid ** 2 / unit ** 2) - np.nanmean(s_mc ** 2 / unit ** 2), 0.05 ** 2)))
    cal.meta = dict(model_choice=dict(FL=fl_name, FW=fw_name), scale_choice=scale_choice, loso_rmse=dict(FL=fl_scores, FW=fw_scores),
                    n_train=dict(FL=len(tr['FL']), FW=len(tr['FW'])), train_scans=sorted({r['scan'] for r in train}), fw_slack_max=12.0)
    if calib:
        for kind in ('FL', 'FW'):
            z = []
            for r in usable(calib, kind):
                f = finalize(r, cal)[kind]
                z.append(abs(f['estimate'] - r['truth'][kind]) / f['sigma'])
            cal.k95[kind] = float(np.quantile(z, min(1.0, np.ceil((len(z) + 1) * 0.95) / len(z))))
        cal.meta['n_calib'] = dict(FL=len(usable(calib, 'FL')), FW=len(usable(calib, 'FW')))
    return cal


def evaluate(recs, cal):
    """Per quantity: point-estimate statistics on the usable samples; the flagged ones (bounds only) are counted and checked against the hull bound."""
    out = {}
    for kind in ('FL', 'FW'):
        use = usable(recs, kind)
        flagged = [r for r in recs if r not in use]
        entry = dict(n=len(recs), n_flagged=len(flagged))
        if flagged:
            tr_f = np.array([r['truth'][kind] for r in flagged])
            entry['flagged_hull_holds'] = float(np.mean([r['estimate'][kind + '_upper'] >= t for r, t in zip(flagged, tr_f)]))
            entry['flagged_raw_med_abs'] = float(np.median([abs(r['estimate'][kind] - t) for r, t in zip(flagged, tr_f)]))
            entry['flagged_raw_max_abs'] = float(max(abs(r['estimate'][kind] - t) for r, t in zip(flagged, tr_f)))
        if not use:
            out[kind] = entry
            continue
        raw = np.array([r['estimate'][kind] - r['truth'][kind] for r in use])
        fin = [finalize(r, cal)[kind] for r in use]
        tr = np.array([r['truth'][kind] for r in use])
        e = np.array([f['estimate'] for f in fin]) - tr
        cover = np.array([f['lower'] <= t <= f['upper'] for f, t in zip(fin, tr)])
        hull = np.array([f['hull_upper'] >= t for f, t in zip(fin, tr)])
        width = np.array([f['upper'] - f['lower'] for f in fin])
        z = np.abs(e) / np.array([f['sigma'] for f in fin])
        entry.update(raw=stats(raw), corrected=stats(e), coverage=float(cover.mean()), hull_coverage=float(hull.mean()),
                     hull_slack_med=float(np.median([r['estimate'][kind + '_upper'] - t for r, t in zip(use, tr)])),
                     width_med=float(np.median(width)), z_med=float(np.median(z)), z95=float(np.quantile(z, 0.95)),
                     sigma_mc_med=float(np.nanmedian([r['mc'][kind]['sd'] for r in use])),
                     sigma_total_med=float(np.median([f['sigma'] for f in fin])))
        out[kind] = entry
    return out


def loso_all(recs, scans):
    """Fit on all scans but one (the 13 scans are split into fit and conformal halves by scan parity), evaluate on the held-out scan."""
    rows = []
    for s in scans:
        rest = [r for r in recs if r['scan'] != s]
        rest_scans = sorted({r['scan'] for r in rest})
        fit_scans = set(rest_scans[::2] + rest_scans[1::4]) if len(rest_scans) > 4 else set(rest_scans)
        fit = [r for r in rest if r['scan'] in fit_scans]
        conf = [r for r in rest if r['scan'] not in fit_scans]
        cal = fit_calibration(fit, conf)
        held = [r for r in recs if r['scan'] == s]
        ev = evaluate(held, cal)
        rows.append((s, len(held), ev))
    return rows


def fmt(x, d=2):
    return f'{x:.{d}f}'


def scale_comparison(splits):
    """Fit the whole calibration once with a constant model-error scale and once with the geometry-dependent scale, report calib / test."""
    rows = []
    for choice in ('constant', 'geometry'):
        cal = fit_calibration(splits['train'], splits['calib'], {'FL': choice, 'FW': choice})
        for name in ('calib', 'test'):
            ev = evaluate(splits[name], cal)
            rows.append((choice, name, ev))
    return rows


def landmark_errors(recs):
    out = {}
    for key in ('pternion', 'acropodion'):
        d = np.array([np.array(r['estimate'][key]) - np.array(r['truth'][key]) for r in recs])
        ax = np.array([r['truth']['axis'] for r in recs])
        along = np.einsum('ij,ij->i', d[:, :2], ax)
        out[key] = dict(norm_med=float(np.median(np.linalg.norm(d, axis=1))), norm_p90=float(np.quantile(np.linalg.norm(d, axis=1), 0.9)),
                        along_mean=float(along.mean()), along_med_abs=float(np.median(np.abs(along))), along_p90_abs=float(np.quantile(np.abs(along), 0.9)))
    return out


def geometry_table(recs, cal, feature, edges):
    """Median |error| of the corrected estimate by bins of one geometry feature (descriptive, all splits)."""
    x = np.array([feature_value(feature, r) for r in recs])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() < 5:
            continue
        sub = [r for r, k in zip(recs, m) if k]
        ev = evaluate(sub, cal)
        if 'corrected' not in ev['FL'] or 'corrected' not in ev['FW']:
            continue
        rows.append((lo, hi, int(m.sum()), ev['FL']['corrected']['med_abs'], ev['FL']['corrected']['p90_abs'], ev['FW']['corrected']['med_abs'], ev['FW']['corrected']['p90_abs']))
    return rows


SHARED_PARTS = ('focal', 'pose', 'plane')              # + the analytic block scale: shared by every measurement of the same photos / calibration
NONSHARED_PARTS = ('contour', 'mask', 'height')        # + the model error (calibration), which is not a Monte-Carlo part


def component_table(recs, block_scale_rel=0.001):
    """Median sd of every noise source and of the shared / non-shared groups (quadrature of the parts; the block scale is analytic, rel * estimate)."""
    rows = []
    rr = [r for r in recs if r.get('mc_parts')]
    if not rr:
        return rows
    for part in SHARED_PARTS + NONSHARED_PARTS:
        v = [r['mc_parts'][part] for r in rr if part in r['mc_parts']]
        if v:
            grp = 'shared' if part in SHARED_PARTS else 'non-shared'
            rows.append((f'{part} ({grp})', len(v), float(np.nanmedian([a['FL']['sd'] for a in v])), float(np.nanmedian([a['FW']['sd'] for a in v]))))
    scale = {k: float(np.median([r['estimate'][k] for r in rr])) * block_scale_rel for k in ('FL', 'FW')}
    rows.append(('block scale (shared, analytic)', len(rr), scale['FL'], scale['FW']))
    for name, parts in (('shared total', SHARED_PARTS), ('non-shared MC total', NONSHARED_PARTS)):
        vals = {k: [] for k in ('FL', 'FW')}
        for r in rr:
            for k in vals:
                q = [r['mc_parts'][p][k]['sd'] ** 2 for p in parts if p in r['mc_parts']]
                if k in ('FL', 'FW') and name == 'shared total':
                    q.append((r['estimate'][k] * block_scale_rel) ** 2)
                vals[k].append(np.sqrt(np.nansum(q)))
        rows.append((name, len(rr), float(np.median(vals['FL'])), float(np.median(vals['FW']))))
    full = [r['mc'] for r in rr]
    rows.append(('all MC parts together (one run)', len(full), float(np.nanmedian([a['FL']['sd'] for a in full])), float(np.nanmedian([a['FW']['sd'] for a in full]))))
    return rows


def report(recs, bad, cal, splits, loso, out_dir):
    L = ['# B4 direct measurement on the synthetic G tier: calibration and evaluation', '',
         f'{len(recs)} samples evaluated, {len(bad)} failed. Split by scan: train {sorted({r["scan"] for r in splits["train"]})}, '
         f'calib {sorted({r["scan"] for r in splits["calib"]})}, test {sorted({r["scan"] for r in splits["test"]})}.', '']
    L += ['## Calibration (fitted on train; k95 on calib)', '',
          f"- FL correction model: **{cal.meta['model_choice']['FL']}** (leave-one-scan-out RMS on train: "
          f"{', '.join(f'{k} {v:.2f}' for k, v in cal.meta['loso_rmse']['FL'].items())} mm); coefficients (intercept first) {np.round(cal.fl_coef, 3).tolist()} "
          f"on {cal.fl_features}.",
          f"- FW correction model: **{cal.meta['model_choice']['FW']}** (RMS: {', '.join(f'{k} {v:.2f}' for k, v in cal.meta['loso_rmse']['FW'].items())} mm); "
          f"coefficients {np.round(cal.fw_coef, 3).tolist()} on {cal.fw_features}.",
          f"- model-error scale: FL kappa {cal.sigma_model['FL']:.2f} mm x exp(coef . {cal.scale_features['FL']}) with coef {np.round(cal.scale_coef['FL'], 2).tolist()}; "
          f"FW kappa {cal.sigma_model['FW']:.2f} mm x exp(coef . {cal.scale_features['FW']}) with coef {np.round(cal.scale_coef['FW'], 2).tolist()}.",
          f"- k95 (split-conformal on calib): FL {cal.k95['FL']:.2f}, FW {cal.k95['FW']:.2f}.", '']
    for name in ('train', 'calib', 'test'):
        ev = evaluate(splits[name], cal)
        L += [f'## {name} (n = {len(splits[name])})', '',
              'Point estimates on the samples that are not flagged underconstrained; the flagged ones are bounds only (last two columns).', '',
              '| quantity | n usable / flagged | raw: mean / median abs / p90 abs / max abs | corrected: mean / median abs / p90 abs / max abs | 95 % interval coverage | median width | hull upper bound holds | hull slack (median) | sigma_mc (median) | sigma_total (median) | flagged: hull holds / raw median abs / raw max abs |',
              '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|']
        for kind in ('FL', 'FW'):
            e = ev[kind]
            r, c = e['raw'], e['corrected']
            fl = f"{e['flagged_hull_holds'] * 100:.0f} % / {e['flagged_raw_med_abs']:.2f} / {e['flagged_raw_max_abs']:.2f}" if e['n_flagged'] else '-'
            L.append(f"| {kind} | {e['n'] - e['n_flagged']} / {e['n_flagged']} | {r['mean']:+.2f} / {r['med_abs']:.2f} / {r['p90_abs']:.2f} / {r['max_abs']:.2f} | "
                     f"{c['mean']:+.2f} / {c['med_abs']:.2f} / {c['p90_abs']:.2f} / {c['max_abs']:.2f} | {e['coverage'] * 100:.0f} % | {e['width_med']:.1f} | "
                     f"{e['hull_coverage'] * 100:.0f} % | {e['hull_slack_med']:.1f} | {e['sigma_mc_med']:.2f} | {e['sigma_total_med']:.2f} | {fl} |")
        L.append('')
    L += ['## Leave-one-scan-out over all scans (fit on the other 13; usable samples)', '',
          '| held-out scan | n | FL corrected: mean / median abs | FL coverage | FW corrected: mean / median abs | FW coverage |', '|---|---:|---|---:|---|---:|']
    cov = {'FL': 0.0, 'FW': 0.0}
    nuse = {'FL': 0, 'FW': 0}
    ab = {'FL': [], 'FW': []}
    for s_, n, ev in loso:
        a_, b_ = ev['FL'], ev['FW']
        L.append(f"| {s_} | {n} | {a_['corrected']['mean']:+.2f} / {a_['corrected']['med_abs']:.2f} | {a_['coverage'] * 100:.0f} % | "
                 f"{b_['corrected']['mean']:+.2f} / {b_['corrected']['med_abs']:.2f} | {b_['coverage'] * 100:.0f} % |")
        for kind, x in (('FL', a_), ('FW', b_)):
            m = x['n'] - x['n_flagged']
            cov[kind] += x['coverage'] * m
            nuse[kind] += m
            ab[kind].append(x['corrected']['med_abs'])
    L += ['', f"Pooled over the held-out scans: FL coverage {cov['FL'] / nuse['FL'] * 100:.0f} % (n = {nuse['FL']}), FW coverage {cov['FW'] / nuse['FW'] * 100:.0f} % "
          f"(n = {nuse['FW']}); median over scans of the median abs error: FL {np.median(ab['FL']):.2f} mm, FW {np.median(ab['FW']):.2f} mm.", '']
    cmp_rows = scale_comparison(splits)
    L += ['## Constant model-error scale against the geometry-dependent scale', '',
          '| scale | split | FL coverage | FL median width | FL median abs | FW coverage | FW median width | FW median abs |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for choice, name, ev in cmp_rows:
        a_, b_ = ev['FL'], ev['FW']
        L.append(f"| {choice} | {name} | {a_['coverage'] * 100:.0f} % | {a_['width_med']:.1f} | {a_['corrected']['med_abs']:.2f} | {b_['coverage'] * 100:.0f} % | {b_['width_med']:.1f} | {b_['corrected']['med_abs']:.2f} |")
    L.append('')
    allr = splits['train'] + splits['calib'] + splits['test']
    lm = landmark_errors(allr)
    L += ['## Heel and toe landmarks (raw, all samples; 3-D distance and the signed error along the foot axis)', '',
          '| landmark | 3-D median / p90 | along axis: mean / median abs / p90 abs |', '|---|---|---|']
    for key, v in lm.items():
        L.append(f"| {key} | {v['norm_med']:.2f} / {v['norm_p90']:.2f} | {v['along_mean']:+.2f} / {v['along_med_abs']:.2f} / {v['along_p90_abs']:.2f} |")
    L += ['', '## Error against the camera geometry (corrected, usable samples)', '']
    for feat, edges, label in (('top_lat', [0, 0.15, 0.3, 0.5, 1.01], 'lateral tilt of the top camera cos(el)*|sin(az)|'),
                               ('abs_az_medial', [0, 0.5, 1.0, 1.5, 2.01], '|azimuth| of the medial camera / 90 deg'),
                               ('abs_az_lateral', [0, 0.5, 1.0, 1.5, 2.01], '|azimuth| of the lateral camera / 90 deg')):
        L += [f'{label}:', '', '| bin | n | FL median / p90 abs | FW median / p90 abs |', '|---|---:|---|---|']
        for lo, hi, n, a, b, c, d in geometry_table(allr, cal, feat, edges):
            L.append(f'| {lo:.2f} - {hi:.2f} | {n} | {a:.2f} / {b:.2f} | {c:.2f} / {d:.2f} |')
        L.append('')
    comp = component_table(allr)
    if comp:
        L += ['## Monte-Carlo spread by noise source (median sd, mm; samples run with --components)', '', '| source | n | FL | FW |', '|---|---:|---:|---:|']
        for name, n, a, b in comp:
            L.append(f'| {name} | {n} | {a:.2f} | {b:.2f} |')
        L.append('')
    path = os.path.join(out_dir, 'b4_g_report.md')
    open(path, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', choices=['constant', 'geometry'], default='geometry', help='model-error scale of the saved calibration')
    ap.add_argument('--components', default=None, help='b4_eval_g output dir of a run with --components (a subset); merged into the component table')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs, bad = load(a.res)
    splits = {k: [r for r in recs if r['split'] == k] for k in ('train', 'calib', 'test')}
    cal = fit_calibration(splits['train'], splits['calib'], {'FL': a.scale, 'FW': a.scale})
    if a.components:
        comp_recs, _ = load(a.components)
        for r in recs:
            m = next((c for c in comp_recs if c['name'] == r['name']), None)
            if m:
                r['mc_parts'] = m['mc_parts']
                r['mc'] = m['mc']
    cal.to_json(os.path.join(a.out, 'b4_calibration_train.json'))
    loso = loso_all(recs, sorted({r['scan'] for r in recs}))
    print(report(recs, bad, cal, splits, loso, a.out))


if __name__ == '__main__':
    main()
