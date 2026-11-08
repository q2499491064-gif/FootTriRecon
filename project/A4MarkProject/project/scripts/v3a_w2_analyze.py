"""v3 part A, W2: conditional prior of the widest-point heights (M1 medial, M5 lateral) learned on the scan renders, and the longest-toe check.

Input: the `w2` files of `v3a_pass2.py` (frame tier; per render the hull width profiles m1(z), m5(z) at B4's reading windows, the specification's M1 / M5 heights and FW of the scan, B4's FW).
Targets: h1 = height of the scan's M1, h5 = height of its M5.  Predictors (camera-only): the profile shape (width deficit relative to the profile's own extreme at z = 0, 4, 8, 12, 16, 24 mm, both sides),
the heights of the profile extremes (argmax of m1, argmin of m5, parabolic refinement), the profile width, FL of B4, the heel sphere radius and centre height.
Methods, all leave-one-scan-out (the 5 renders of a scan stay together): the population constants now in B4 (12.63 / 8.18 mm), the training-fold mean, the profile extremes read directly, ridge, GP.
FW consequence: FW(h1, h5) = m1(h1) - m5(h5) read on the profile; error against the specification's FW of the scan, and the part of it that comes from the height alone,
FW(h_pred) - FW(h_true) (the 'height term' of FW), for the constants and for the learned prior.

    python scripts/v3a_w2_analyze.py --w2 <dir of v3a_pass2 w2 files> --out <dir> [--kinds ...]
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):          # the folds are small: BLAS threads of forked workers only fight over the cores
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_models as M  # noqa: E402
from v3a_analyze import metrics  # noqa: E402

Z_GRID = np.arange(0.0, 41.0, 2.0)
POP = (12.63, 8.18)                      # B4 reading heights (mm), `direct_measure.measure.DEFAULT_PRIORS`
POP_SD = (4.54, 2.74)
Z_FEAT = (0.0, 4.0, 8.0, 12.0, 16.0, 24.0)
N_BOOT = 2000


def peak(z, f, sign):
    """Height of the extreme of a profile (sign +1 maximum, -1 minimum) with a parabolic refinement through the neighbours."""
    f = np.where(np.isfinite(f), f, -np.inf * sign)
    i = int(np.argmax(sign * f))
    if 0 < i < len(z) - 1 and np.all(np.isfinite(f[i - 1:i + 2])):
        y0, y1, y2 = sign * f[i - 1], sign * f[i], sign * f[i + 1]
        den = y0 - 2 * y1 + y2
        if den < -1e-9:
            return float(z[i] + 0.5 * (z[1] - z[0]) * (y0 - y2) / den)
    return float(z[i])


def features(r):
    m1, m5 = np.array(r['m1'], float), np.array(r['m5'], float)
    top1 = np.nanmax(m1)
    bot5 = np.nanmin(m5)
    d1 = [top1 - np.interp(z, Z_GRID, m1) for z in Z_FEAT]
    d5 = [np.interp(z, Z_GRID, m5) - bot5 for z in Z_FEAT]
    return np.array([*d1, *d5, peak(Z_GRID, m1, +1), peak(Z_GRID, m5, -1), top1 - bot5, r['FL_b4'], r['heel_rho'], r['heel_centre_z']], float)


def load(w2_dir, kind):
    d = os.path.join(w2_dir, kind)
    out = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.json'):
            continue
        j = json.load(open(os.path.join(d, fn)))
        if 'error' in j:
            continue
        for r in j['runs']:
            m1, m5 = np.array(r['m1'], float), np.array(r['m5'], float)
            if not (np.isfinite(m1).all() and np.isfinite(m5).all()):
                continue
            out.append(dict(subject=j['mesh'], r=r, x=features(r), y=np.array([r['truth']['M1_z'], r['truth']['M5_z']]), kind=kind))
    return out


def fw_at(r, h1, h5):
    return float(np.interp(h1, Z_GRID, np.array(r['m1'], float)) - np.interp(h5, Z_GRID, np.array(r['m5'], float)))


def loo_models(runs, hyper=True):
    """Leave-one-scan-out predictions of (h1, h5): mean, ridge, GP; hyper-parameters by grouped CV / marginal likelihood inside every training fold."""
    subs = sorted({q['subject'] for q in runs})
    X = np.stack([q['x'] for q in runs])
    Y = np.stack([q['y'] for q in runs])
    sid = np.array([q['subject'] for q in runs])
    P = {k: np.full_like(Y, np.nan) for k in ('mean', 'ridge', 'gp')}
    gp_sd = np.full_like(Y, np.nan)
    for s in subs:
        te = sid == s
        tr = ~te
        Xt, Yt = X[tr], Y[tr]
        folds = M.grouped_folds(list(sid[tr]))
        for j in range(2):
            P['mean'][te, j] = Yt[:, j].mean()
            best_a, best_e = 10.0, np.inf
            for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
                e = 0.0
                for f in range(5):
                    fr = M.fit_ridge(Xt[folds != f], Yt[folds != f, j], alpha)
                    e += np.sum((fr(Xt[folds == f]) - Yt[folds == f, j]) ** 2)
                if e < best_e:
                    best_a, best_e = alpha, e
            P['ridge'][te, j] = M.fit_ridge(Xt, Yt[:, j], best_a)(X[te])
            best_g, best_l = (4.0, 0.2), -np.inf
            for ell in (2.0, 4.0, 8.0, 16.0):
                for nz in (0.05, 0.2, 0.8):
                    try:
                        lm = M.gp_log_marginal(Xt, Yt[:, j], ell, nz)
                    except np.linalg.LinAlgError:
                        continue
                    if lm > best_l:
                        best_g, best_l = (ell, nz), lm
            m, sd = M.fit_gp(Xt, Yt[:, j], *best_g)(X[te], sd=True)
            P['gp'][te, j], gp_sd[te, j] = m, sd
    return P, gp_sd


def boot_sd(err, subj, n=N_BOOT, seed=0):
    subs = sorted(set(subj))
    idx = {s: np.flatnonzero(np.asarray(subj) == s) for s in subs}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(subs), len(subs))
        out.append(np.std(err[np.concatenate([idx[subs[j]] for j in pick])], ddof=1))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def evaluate(runs):
    subj = np.array([q['subject'] for q in runs])
    Y = np.stack([q['y'] for q in runs])
    P, gp_sd = loo_models(runs)
    hull = np.stack([[q['x'][-6], q['x'][-5]] for q in runs])                      # profile extremes read directly (indices of peak1, peak5 in `features`)
    pop = np.tile(np.array(POP), (len(runs), 1))
    preds = dict(population=pop, train_mean=P['mean'], hull_extreme=hull, ridge=P['ridge'], gp=P['gp'])
    out = dict(n_runs=len(runs), n_scans=len(set(subj)), truth=dict(mean=[float(x) for x in Y.mean(0)], sd=[float(x) for x in Y.std(0, ddof=1)], pop_const=list(POP), pop_sd_now=list(POP_SD)))
    FWt = np.array([q['r']['truth']['FW'] for q in runs])
    FWb4 = np.array([q['r']['FW_b4'] for q in runs])
    fw_true_h = np.array([fw_at(q['r'], *q['y']) for q in runs])
    out['FW'] = dict(b4_at_constants=metrics(FWb4 - FWt, subj), profile_at_true_heights=metrics(fw_true_h - FWt, subj))
    for name, Pm in preds.items():
        d = {}
        for j, tg in enumerate(('M1', 'M5')):
            e = Pm[:, j] - Y[:, j]
            d[tg] = metrics(e, subj)
            if name != 'population':
                d[tg]['sd_ci95_boot'] = boot_sd(e, subj)
            d[tg]['residual_sd_loo'] = float(np.std(e, ddof=1))
        fw = np.array([fw_at(q['r'], *Pm[i]) for i, q in enumerate(runs)])
        d['FW_error'] = metrics(fw - FWt, subj)
        d['FW_height_term'] = metrics(fw - fw_true_h, subj)
        out[name] = d
    out['gp_posterior_sd_median'] = [float(np.median(gp_sd[:, 0])), float(np.median(gp_sd[:, 1]))]
    out['table'] = dict(subject=subj.tolist(), y=Y.tolist(), **{k: v.tolist() for k, v in preds.items()})
    return out


def toe_summary(w2_dir, kinds):
    """Longest-toe check: is B4's toe apex on the toe the scan reaches farthest with?"""
    res = {}
    for kind in kinds:
        d = os.path.join(w2_dir, kind)
        rows = []
        for fn in sorted(os.listdir(d)):
            j = json.load(open(os.path.join(d, fn)))
            if 'error' in j:
                continue
            rows += [dict(subject=j['mesh'], **r['toe']) for r in j['runs']]
        if not rows:
            continue
        g = lambda k: np.array([(x[k] if x.get(k) is not None else np.nan) for x in rows], float)             # noqa: E731
        gap, lat = g('gap_at_apex'), g('lateral_apex_minus_front')
        ds_apex = g('apex_s') - g('scan_front_s')
        e_toe = g('toe_front_s') - g('scan_front_s')
        rk = np.array([x['scan_front_rank'] for x in rows])
        ak = np.array([x['apex_rank'] for x in rows])
        subj = [x['subject'] for x in rows]
        r = dict(n_renders=len(rows), n_scans=len(set(subj)),
                 gap_at_apex=dict(mean=float(np.nanmean(gap)), median=float(np.nanmedian(gap)), p95=float(np.nanquantile(gap, 0.95)), max=float(np.nanmax(gap)),
                                  share_le_1mm=float(np.nanmean(gap <= 1.0)), share_le_2mm=float(np.nanmean(gap <= 2.0)), share_gt_3mm=float(np.nanmean(gap > 3.0))),
                 lateral_apex_minus_front=dict(median_abs=float(np.nanmedian(np.abs(lat))), share_within_8mm=float(np.nanmean(np.abs(lat) <= 8.0))),
                 apex_minus_scan_front_axial=metrics(ds_apex, subj), toe_front_minus_scan_front_axial=metrics(e_toe, subj),
                 scan_longest_toe_rank={k: float(np.mean(rk == k)) for k in ('hallux_side', 'second', 'lateral')}, b4_apex_rank={k: float(np.mean(ak == k)) for k in ('hallux_side', 'second', 'lateral')},
                 same_rank=float(np.mean(rk == ak)),
                 toe_sphere_end_error_by_scan_rank={k: metrics(e_toe[rk == k], [s for s, x in zip(subj, rk) if x == k]) for k in ('hallux_side', 'second', 'lateral') if (rk == k).sum() >= 3},
                 scan_front_z=dict(median=float(np.nanmedian(g('scan_front_z'))), p95=float(np.nanquantile(g('scan_front_z'), 0.95))), apex_z=dict(median=float(np.nanmedian(g('apex_z')))),
                 toe_rho=dict(median=float(np.nanmedian(g('toe_rho'))), q05=float(np.nanquantile(g('toe_rho'), 0.05)), q95=float(np.nanquantile(g('toe_rho'), 0.95))),
                 mismatch_cases=int(np.sum(gap > 2.0)))
        res[kind] = r
        print('toe check', kind, 'gap<=1mm', round(r['gap_at_apex']['share_le_1mm'], 3), 'gap>3mm', round(r['gap_at_apex']['share_gt_3mm'], 3), 'ranks', r['scan_longest_toe_rank'], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--w2', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', nargs='+', default=['uq_fBW', 'uq_mBW', 'f3d_A', 'f3d_mv'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    sets = {k: load(a.w2, k) for k in a.kinds if os.path.isdir(os.path.join(a.w2, k))}
    for k, runs in sets.items():
        if len(runs) < 20:
            continue
        res[k] = evaluate(runs)
        e = res[k]
        print('W2', k, e['n_scans'], 'scans; M1 SD pop/mean/hull/ridge/gp',
              [round(e[m]['M1']['residual_sd_loo'], 2) for m in ('population', 'train_mean', 'hull_extreme', 'ridge', 'gp')], 'M5',
              [round(e[m]['M5']['residual_sd_loo'], 2) for m in ('population', 'train_mean', 'hull_extreme', 'ridge', 'gp')], flush=True)
    f3d = sets.get('f3d_A', []) + sets.get('f3d_mv', [])
    if len(f3d) >= 20:
        res['foot3d_pooled'] = evaluate(f3d)
    # train UQ fBW, test Foot3D (report only)
    if 'uq_fBW' in sets and f3d:
        tr, te = sets['uq_fBW'], f3d
        Xt, Yt = np.stack([q['x'] for q in tr]), np.stack([q['y'] for q in tr])
        Xe, Ye = np.stack([q['x'] for q in te]), np.stack([q['y'] for q in te])
        subj = [q['subject'] for q in te]
        cross = {}
        for j, tg in enumerate(('M1', 'M5')):
            fr = M.fit_ridge(Xt, Yt[:, j], 10.0)
            cross[tg] = dict(ridge_alpha10=metrics(fr(Xe) - Ye[:, j], subj), population=metrics(np.full(len(te), POP[j]) - Ye[:, j], subj), hull_extreme=metrics(Xe[:, -6 + j] - Ye[:, j], subj))
        res['cross_uq_fBW_to_foot3d'] = cross
    json.dump(res, open(os.path.join(a.out, 'w2_summary.json'), 'w'), indent=1, default=float)
    tc = toe_summary(a.w2, list(sets))
    json.dump(tc, open(os.path.join(a.out, 'toe_check_summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
