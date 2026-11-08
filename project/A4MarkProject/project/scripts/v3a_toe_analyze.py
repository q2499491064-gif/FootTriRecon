"""v3 part A, A4b (toe-end support-function prior) and A4c (T1 local toe-tip fit): comparison on the second render pass, and the two ends together (FL).

All quantities are in the flipped frame of `v3a_pass2.py` (x along -axis: the toe end is "rear"): y = position of the scan's acropodion relative to the tangent-sphere toe end of B4, the error of an
estimate is estimate - y; reported in forward terms (positive = the estimate is in front of the truth, FL too long), the bias changes sign (|bias| and SD are the same in both frames).

Methods on the same renders (unit = scan x group x tier; error of the toe end along the B4 axis, mm):
  sphere   the tangent toe sphere of B4 (the current B4 toe end)
  shell    the toe end by the specification's rule on the hull (frontmost hull point up to 0.4 FL)
  cand1    A4b: PPCA support-function prior of the toe cap + conditioning on the front tangent rays (top view and both side views, last 15 mm, ground), nested leave-one-scan-out
  ridge, gp  candidate 2, toe version (target: true acropodion - tangent-sphere toe end)
  t1       A4c: the longest toe from the curvature of the top-view outline, a small tangent sphere fitted to the rays on that toe only (`direct_measure.tangent`), radius prior = mean and SD of the
           tip curvature radii of the training scans (UQ fBW + Foot3D, the scan itself and the same Foot3D person left out), toe end = front of the sphere
Criterion (A4b, A4c; UQ fBW, per resolution tier): |bias| <= 0.3 mm and SD <= 0.8 mm.

    python scripts/v3a_toe_analyze.py --data <data repo> --toe <dir of v3a_pass2> --heel-runs <v3a_runs dir> --heel-res <v3a_analyze output> --out <dir> [--workers 4]
"""
import argparse
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):          # the folds are small: BLAS threads of forked workers only fight over the cores
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_analyze as A  # noqa: E402
import v3a_models as M  # noqa: E402
import v3a_render as R  # noqa: E402
from direct_measure.tangent import ellipsoid_residuals, frame_matrix  # noqa: E402

SIGMA_PX = 1.0                    # pixel noise of the toe fits (B4's sigma_px on the renders)
SIGMA_MODEL_TOE = 0.5             # B4's model sigma of the toe sphere fit (mm)
SEG_MAX_LATERAL = 12.0            # mm, the longest toe's segment extends at most this far (laterally) to either side of the tip
SMOOTH_MM = 3.0                   # outline smoothing for the curvature (mm)
SIDE_MARGIN = 3.0                 # mm, side-view rays whose tangent point lies this close to the lateral range of the segment are used
CFG = M.Cfg(use_top=True, cap_z_mm=30.0)          # A4b: top view and both side views, front 15 mm, rays tangent at or below 30 mm


def person_key(subject):
    return subject[-5:-1] if subject.startswith('f3d') else (subject[2:] if subject.startswith('mv') else subject)


def flip_summary(S):
    """Forward terms: the bias changes sign, limits of agreement and intervals swap."""
    for d in S.values():
        if 'bias' in d:
            d['bias'] = -d['bias']
            d['loa_lo'], d['loa_hi'] = -d['loa_hi'], -d['loa_lo']
            if 'bias_ci95' in d:
                d['bias_ci95'] = [-d['bias_ci95'][1], -d['bias_ci95'][0]]
    return S


# --------------------------------------------------------------------------------------------------------------------------------------------------- T1

def tip_radius(rec, half_window=6.0):
    """Curvature radius (mm) of the longest toe's tip in the top-down outline of the scan cap: parabola fit to the front profile within +-half_window of the tip; NaN if not determined."""
    fp = np.array(rec['front_profile'], float)
    y = np.array(rec['front_profile_y'], float)
    ok = np.isfinite(fp)
    if ok.sum() < 8:
        return np.nan
    i = int(np.argmin(np.where(ok, fp, np.inf)))
    sel = ok & (np.abs(y - y[i]) <= half_window)
    if sel.sum() < 6:
        return np.nan
    dy = y[sel] - y[i]
    c = np.linalg.lstsq(np.c_[np.ones(sel.sum()), dy, dy ** 2], fp[sel], rcond=None)[0]
    k = 2.0 * c[2]
    return float(np.clip(1.0 / k, 3.0, 40.0)) if k > 1e-4 else np.nan


def top_outline(run, groups):
    """Top-view outline points near the toe in the ground plane at the height of B4's toe sphere centre: scene coordinates (x along -axis from the sphere front, y lateral), ordered along the contour."""
    rec, arr = run['rec'], run['arr']
    if 'obs_view' not in arr:
        return None
    a2 = np.array(rec['axis_b4'], float)
    a2 /= np.linalg.norm(a2)
    perp2 = np.array([-a2[1], a2[0]])
    sph = np.array(rec['sphere_pternion'], float)
    cams = run['cams'] if 'cams' in run else [R.to_camera(c) for c in R.tier_cameras(groups[rec['group']]['cams'], rec['tier'])]            # run['cams']: real photographs
    idx = np.flatnonzero(arr['obs_view'] == 0)
    if len(idx) < 8:
        return None
    idx = idx[np.argsort(arr['obs_s'][idx])]
    d = cams[0].rays(arr['obs_uv'][idx].astype(float))
    C = cams[0].centre
    t = (sph[2] - C[2]) / d[:, 2]
    P = C[None, :] + t[:, None] * d
    xy = np.stack([(P[:, :2] - sph[:2]) @ a2, (P[:, :2] - sph[:2]) @ perp2], 1)
    jump = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if len(jump) and jump.max() > 6.0:                                       # the arc length of the closed contour started inside the toe region: roll the order to be continuous
        j = int(np.argmax(jump)) + 1
        idx, xy = np.roll(idx, -j), np.roll(xy, -j, axis=0)
    return idx, xy


def longest_toe_segment(xy):
    """Index range of the arc around the frontmost point (smallest x) that stays convex (curvature of the tip's sign) and within SEG_MAX_LATERAL of the tip laterally."""
    n = len(xy)
    step = np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1))
    sg = max(SMOOTH_MM / max(step, 1e-3), 1.0)
    x, y = gaussian_filter1d(xy[:, 0], sg, mode='nearest'), gaussian_filter1d(xy[:, 1], sg, mode='nearest')
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    kappa = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
    i0 = int(np.argmin(x))
    sgn = np.sign(kappa[max(i0 - 1, 0):i0 + 2].mean()) or 1.0
    lo = hi = i0
    while lo > 0 and np.sign(kappa[lo - 1]) == sgn and abs(y[lo - 1] - y[i0]) <= SEG_MAX_LATERAL:
        lo -= 1
    while hi < n - 1 and np.sign(kappa[hi + 1]) == sgn and abs(y[hi + 1] - y[i0]) <= SEG_MAX_LATERAL:
        hi += 1
    return lo, hi, i0, (x[i0], y[i0])


def t1_estimate(run, groups, mu_r, sd_r):
    """T1 for one run -> dict(est (position of the toe end relative to B4's sphere front along -axis, flipped frame), radius, n_rays, segment) or None."""
    rec, arr = run['rec'], run['arr']
    out = top_outline(run, groups)
    if out is None:
        return None
    idx, xy = out
    lo, hi, i0, tip = longest_toe_segment(xy)
    if hi - lo < 4:
        return None
    a2 = np.array(rec['axis_b4'], float)
    a2 /= np.linalg.norm(a2)
    a = -a2
    perp2 = np.array([-a2[1], a2[0]])
    sph = np.array(rec['sphere_pternion'], float)
    cams = run['cams'] if 'cams' in run else [R.to_camera(c) for c in R.tier_cameras(groups[rec['group']]['cams'], rec['tier'])]
    y_lo, y_hi = xy[lo:hi + 1, 1].min(), xy[lo:hi + 1, 1].max()
    centre_b4 = np.array([*(sph[:2] + rec['heel_rho'] * a2), sph[2]])
    view, uv, sP = arr['obs_view'].astype(int), arr['obs_uv'].astype(float), arr['obs_sP'].astype(float)
    Os, Ds, sig = [], [], []
    sel_top = idx[lo:hi + 1]
    for v in range(3):
        m = sel_top if v == 0 else np.flatnonzero(view == v)
        if len(m) == 0:
            continue
        d = cams[v].rays(uv[m])
        C = cams[v].centre
        if v > 0:
            tt = (centre_b4 - C) @ d.T
            P = C[None, :] + tt[:, None] * d
            ycp = (P[:, :2] - sph[:2]) @ perp2
            keep = (ycp >= y_lo - SIDE_MARGIN) & (ycp <= y_hi + SIDE_MARGIN) & (P[:, 2] <= 30.0) & (sP[m] <= sP[m].min() + 15.0)
            m, d = m[keep], d[keep]
            if len(m) == 0:
                continue
        depth = (centre_b4 - C) @ d.T
        Os.append(np.repeat(C[None, :], len(m), 0))
        Ds.append(d)
        sig.append(np.sqrt((SIGMA_PX * depth / cams[v].f) ** 2 + SIGMA_MODEL_TOE ** 2))
    if not Os:
        return None
    O, D, sg = np.concatenate(Os), np.concatenate(Ds), np.concatenate(sig)
    if len(O) < 12:
        return None
    Fm = frame_matrix(a)                                                    # foot frame: x forward = toward the toe
    tip_w = sph[:2] + tip[0] * a2 + tip[1] * perp2
    c0 = np.array([*(tip_w - mu_r * a), max(0.8 * mu_r, 6.0)])
    x0 = np.r_[Fm @ c0, mu_r]
    lo_b, hi_b = np.r_[[-np.inf] * 3, 2.0], np.r_[[np.inf] * 3, 60.0]
    f = lambda p: np.r_[ellipsoid_residuals(p, O, D, sg, Fm, 'sphere'), (p[3] - mu_r) / sd_r]                  # noqa: E731
    r = least_squares(f, x0, loss='huber', f_scale=2.0, bounds=(lo_b, hi_b), max_nfev=200)
    c = Fm.T @ r.x[:3]
    rho = float(r.x[3])
    s_forward = (c[:2] - sph[:2]) @ a + rho                                  # front of the sphere relative to B4's toe sphere front, forward
    return dict(est=float(-s_forward), radius=rho, n_rays=int(len(O)), seg_mm=float(y_hi - y_lo), success=bool(r.success))


def run_t1(runs, groups, pool_runs):
    """Leave-one-scan-out T1 over `runs`; the radius prior of a test scan from `pool_runs` without that scan and without the same Foot3D person."""
    radii = np.array([tip_radius(q['rec']) for q in pool_runs])
    keys = np.array([person_key(q['subject']) for q in pool_runs])
    out = [None] * len(runs)
    cache = {}
    for i, q in enumerate(runs):
        k = person_key(q['subject'])
        if k not in cache:
            m = (keys != k) & np.isfinite(radii)
            cache[k] = (float(radii[m].mean()), float(radii[m].std(ddof=1)), int(m.sum()))
        mu, sd, n = cache[k]
        try:
            out[i] = t1_estimate(q, groups, mu, max(sd, 0.5))
        except Exception:                                                      # noqa: BLE001
            out[i] = None
        if out[i] is not None:
            out[i].update(prior_mean=mu, prior_sd=sd, prior_n=n)
    return out


# --------------------------------------------------------------------------------------------------------------------------------------------------- stages

def stage_toe(args, groups):
    res = {}
    pool_cache = {}
    for kind in args.kinds:
        runs_all, n_err = M.load_runs(args.toe, 'toe', kind, groups)
        for tier in ('frame', 'rect'):
            runs = [r for r in runs_all if r['tier'] == tier]
            if not runs:
                continue
            fn = os.path.join(args.out, f'table_toe_{kind}_{tier}.json')
            if os.path.exists(fn) and not args.force:
                T = json.load(open(fn))
            else:
                nested = kind == 'uq_fBW'
                k_fixed = None if nested else res[f'uq_fBW/{tier}']['summary']['c1']['k_modal']
                print(f'toe {kind} {tier}: {len(runs)} runs, {len({r["subject"] for r in runs})} scans, nested={nested}', flush=True)
                T = A.evaluate_set(runs, groups, CFG, args.workers, nested=nested, k_fixed=k_fixed)
                if tier not in pool_cache:
                    pool_cache[tier] = sum((M.load_runs(args.toe, 'toe', kk, groups)[0] for kk in ('uq_fBW', 'f3d_A', 'f3d_mv') if os.path.isdir(os.path.join(args.toe, 'toe', kk))), [])
                    pool_cache[tier] = [q for q in pool_cache[tier] if q['tier'] == tier]
                t1 = run_t1(runs, groups, pool_cache[tier])
                T['t1'] = np.array([d['est'] if d else np.nan for d in t1])
                T['t1_radius'] = np.array([d['radius'] if d else np.nan for d in t1])
                T['t1_prior'] = [[d['prior_mean'], d['prior_sd'], d['prior_n']] if d else None for d in t1]
                A.save_table(T, fn)
            S = A.summarise(T)
            S['t1'] = A.metrics(np.asarray(T['t1'], float) - np.asarray(T['y'], float), np.array(T['subject']))
            flip_summary(S)
            res[f'{kind}/{tier}'] = dict(summary=S, n_runs=len(runs), n_subjects=len({r['subject'] for r in runs}), n_run_errors=n_err,
                                         verdict=dict(cand1=A.verdict(S), t1=dict(pass_=bool(S['t1'].get('n', 0) >= 3 and abs(S['t1']['bias']) <= A.CRIT_BIAS and S['t1']['sd'] <= A.CRIT_SD),
                                                                           bias=S['t1'].get('bias'), sd=S['t1'].get('sd'), n=S['t1'].get('n'))) if kind == 'uq_fBW' else None)
            print(kind, tier, {m: (round(S[m]['bias'], 2), round(S[m]['sd'], 2)) for m in A.METHODS + ('t1',) if 'bias' in S[m]}, flush=True)
    json.dump(res, open(os.path.join(args.out, 'summary_toe.json'), 'w'), indent=1, default=float)
    return res


def stage_fl(args, groups):
    """FL from both ends: FL_est = FL_b4 - est_heel - est_toe (est in the flipped frames, see the module docstring), against the specification's FL of the scan."""
    res = {}
    for kind in args.kinds:
        for tier in ('frame', 'rect'):
            fh, ft = os.path.join(args.heel_res, f'table_main_{kind}_{tier}.json'), os.path.join(args.out, f'table_toe_{kind}_{tier}.json')
            if not (os.path.exists(fh) and os.path.exists(ft)):
                continue
            Th, Tt = json.load(open(fh)), json.load(open(ft))
            rh, _ = M.load_runs(args.heel_runs, 'main', kind, groups)
            rt, _ = M.load_runs(args.toe, 'toe', kind, groups)
            key = lambda q: (q['subject'], q['group'])                                              # noqa: E731
            rh = {key(q): q for q in rh if q['tier'] == tier}
            rt = {key(q): q for q in rt if q['tier'] == tier}
            ih = {(s, g): i for i, (s, g) in enumerate(zip(Th['subject'], Th['group']))}
            it = {(s, g): i for i, (s, g) in enumerate(zip(Tt['subject'], Tt['group']))}
            keys = sorted(set(ih) & set(it) & set(rh) & set(rt))
            if len(keys) < 10:
                continue
            fl_true = np.array([rh[k]['rec']['FL_true'] for k in keys])
            fl_b4 = np.array([rh[k]['rec']['FL_b4_sphere'] for k in keys])
            subj = [k[0] for k in keys]
            g = lambda T, i, name: np.array([np.nan if T[name][i[k]] is None else T[name][i[k]] for k in keys], float)             # noqa: E731
            est = {}
            for m in ('c1', 'ridge', 'gp'):
                est[m] = fl_b4 - g(Th, ih, m) - g(Tt, it, m)
            est['heel_c1_toe_sphere'] = fl_b4 - g(Th, ih, 'c1')
            est['heel_sphere_toe_c1'] = fl_b4 - g(Tt, it, 'c1')
            est['sphere'] = fl_b4
            if 't1' in Tt:
                est['heel_c1_toe_t1'] = fl_b4 - g(Th, ih, 'c1') - g(Tt, it, 't1')
                est['toe_t1_only'] = fl_b4 - g(Tt, it, 't1')
            res[f'{kind}/{tier}'] = dict(n=len(keys), n_scans=len(set(subj)), **{m: A.metrics(e - fl_true, subj) for m, e in est.items()})
            print('FL', kind, tier, {m: (round(v['bias'], 2), round(v['sd'], 2)) for m, v in res[f'{kind}/{tier}'].items() if isinstance(v, dict) and 'bias' in v}, flush=True)
    json.dump(res, open(os.path.join(args.out, 'fl_both_ends.json'), 'w'), indent=1, default=float)
    return res


def stage_prior(args, groups):
    """Training sets of the toe priors for the real-photograph probe (`v3a_real_check.py --end toe`): support functions of the UQ fBW toe caps, k, and the T1 radius prior."""
    summ = json.load(open(os.path.join(args.out, 'summary_toe.json')))
    runs_all, _ = M.load_runs(args.toe, 'toe', 'uq_fBW', groups)
    pool = sum((M.load_runs(args.toe, 'toe', kk, groups)[0] for kk in ('uq_fBW', 'f3d_A', 'f3d_mv')), [])
    for tier in ('frame', 'rect'):
        runs = [r for r in runs_all if r['tier'] == tier and 'h' in r['arr']]
        k = int(summ[f'uq_fBW/{tier}']['summary']['c1']['k_modal'])
        radii = np.array([tip_radius(q['rec']) for q in pool if q['tier'] == tier])
        radii = radii[np.isfinite(radii)]
        fn = os.path.join(args.out, f'prior_toe_uq_fBW_{tier}.npz')
        np.savez_compressed(fn, H=np.stack([r['arr']['h'] for r in runs]).astype(np.float32), k=k, radius_mean=float(radii.mean()), radius_sd=float(radii.std(ddof=1)),
                            source=f'UQ fBW toe caps, tier {tier}, {len(runs)} runs of {len({r["subject"] for r in runs})} scans, A4b cap (40 mm, 30 mm), k = modal k of the nested leave-one-scan-out; T1 radius prior from UQ fBW + Foot3D')
        print('prior toe', tier, 'k', k, 'R', round(float(radii.mean()), 2), round(float(radii.std(ddof=1)), 2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--toe', required=True, help='output directory of v3a_pass2.py (holds toe/ and w2/)')
    ap.add_argument('--heel-runs', required=True)
    ap.add_argument('--heel-res', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', nargs='+', default=['uq_fBW', 'uq_mBW', 'f3d_A', 'f3d_mv'])
    ap.add_argument('--stages', nargs='+', default=['toe', 'fl', 'prior'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    groups = R.load_groups(args.data)
    if 'toe' in args.stages:
        stage_toe(args, groups)
    if 'fl' in args.stages:
        stage_fl(args, groups)
    if 'prior' in args.stages:
        stage_prior(args, groups)


if __name__ == '__main__':
    main()
