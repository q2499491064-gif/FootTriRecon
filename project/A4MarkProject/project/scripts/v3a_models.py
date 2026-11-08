"""v3 part A, step 2: candidate 1 (PPCA support-function prior + Gaussian conditioning) and candidate 2 (ridge / GP regression) on the runs of `v3a_runs.py`.

Everything is leave-one-subject-out: the prior of a test scan is trained on the other scans only (the five groups of one scan are one subject).  The number of
principal components k of candidate 1 is chosen inside the training fold by a nested leave-one-subject-out, k in {3, 5, 8, 12}, by the root-mean-square recovery error
of the heel point t_x over the training runs' own renders (my fixed choice, written before the runs were looked at: the criterion is the quantity of the plan's
criterion, on training data only, per resolution tier).  The same inner models give the leave-one-out residuals and predictions of the jackknife+ intervals.

Target of both candidates: the position of the specification's pternion along the B4 axis relative to the tangent-sphere end point of B4, t_x (mm); the error
of a candidate is its estimate minus the truth; the error of the tangent sphere itself is -t_x.
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_render as R  # noqa: E402
from direct_measure import heel_support as HS  # noqa: E402

CAP_Z_FRAC_B4 = HS.CAP_Z_FRAC
THIN_PX = {'frame': 2, 'rect': 6}          # one observation per 2 px (chain frame) / 6 px (rectified): 1.4 mm along the contour in both tiers


@dataclass
class Cfg:
    noise_px: float = 1.0            # pixel sd of the contour noise assumed by the observation model (the jitter of the render)
    corr_px: float = 15.0
    seg_mm: float = 15.0             # rear segment: contour points within this many mm (along the axis) of the rearmost one, per view
    use_top: bool = False            # the plan's observations are the side-view silhouettes; the top view is a variant
    cap_top: bool = True             # keep only rays whose closest approach to the B4 heel sphere centre lies at or below the cap top 0.2 FL_b4 (the observation is a support of the cap)
    free_z: bool = False             # ground constraint off: t_z free
    thin: float = 1.0                # multiplies THIN_PX
    cap_z_mm: float = None           # cap top (mm) of the cap_top rule instead of 0.2 FL_b4: 30 mm for the toe cap (A4b)


# --------------------------------------------------------------------------------------------------------------------------------------------------- data

def load_runs(out_dir, tag, kind, groups):
    """Runs of one set: list of dict(rec, arr, subject, tier, group, truth t_x, features) (runs with an error are dropped and counted)."""
    import json
    d = os.path.join(out_dir, tag, kind)
    runs, n_err = [], 0
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.json'):
            continue
        j = json.load(open(os.path.join(d, fn)))
        if 'error' in j:
            n_err += 1
            continue
        z = np.load(os.path.join(d, fn[:-5] + '.npz')) if os.path.exists(os.path.join(d, fn[:-5] + '.npz')) else {}
        for i, r in enumerate(j['runs']):
            if 'error' in r:
                n_err += 1
                continue
            arr = {k[len(str(i)) + 1:]: z[k] for k in z.keys() if k.startswith(f'{i}_')}
            runs.append(dict(rec=r, arr=arr, subject=j['mesh'], tier=r['tier'], group=r['group'], y=float(r['t_true'][0])))
    return runs, n_err


def scene_transform(rec):
    a = np.array(rec['axis_b4'], float)
    a /= np.linalg.norm(a)
    perp = np.array([-a[1], a[0]])
    sph = np.array(rec['sphere_pternion'], float)
    return a, perp, np.array([sph[0], sph[1]]), sph


def build_rays(run, groups, cfg):
    """Tangent rays of one run in the scene frame (x along the B4 axis, origin at the tangent-sphere end), thinned, with noise sd in mm; None without observations."""
    rec, arr = run['rec'], run['arr']
    if 'obs_view' not in arr or len(arr['obs_view']) < 8:
        return None
    a, perp, o_xy, sph = scene_transform(rec)
    cams = run['cams'] if 'cams' in run else [R.to_camera(c) for c in R.tier_cameras(groups[rec['group']]['cams'], rec['tier'])]      # run['cams']: real photographs
    centre = np.array([*(sph[:2] + rec['heel_rho'] * a), sph[2]])
    view = arr['obs_view'].astype(int)
    uv = arr['obs_uv'].astype(float)
    s_arc = arr['obs_s'].astype(float)
    sP = arr['obs_sP'].astype(float)
    step = max(int(round(THIN_PX[rec['tier']] * cfg.thin)), 1)
    sel = []
    for v in range(3):
        if v == 0 and not cfg.use_top:
            continue
        m = np.flatnonzero(view == v)
        if len(m) == 0:
            continue
        if cfg.cap_top:
            d = cams[v].rays(uv[m])
            Pz = cams[v].centre[2] + ((centre - cams[v].centre) @ d.T) * d[:, 2]
            m = m[Pz <= (CAP_Z_FRAC_B4 * rec['FL_b4_sphere'] if cfg.cap_z_mm is None else cfg.cap_z_mm)]
            if len(m) == 0:
                continue
        m = m[sP[m] <= sP[m].min() + cfg.seg_mm]
        sel.append(m[::step])
    if not sel:
        return None
    sel = np.concatenate(sel)
    Cs, ds, sg = [], [], []
    for v in range(3):
        m = sel[view[sel] == v]
        if len(m) == 0:
            continue
        d = cams[v].rays(uv[m])
        C = cams[v].centre
        depth = (centre - C) @ d.T
        ds.append(np.stack([d[:, :2] @ a, d[:, :2] @ perp, d[:, 2]], 1))
        Cs.append(np.repeat(np.array([(C[:2] - o_xy) @ a, (C[:2] - o_xy) @ perp, C[2]])[None, :], len(m), 0))
        sg.append(cfg.noise_px * depth / cams[v].f)
    order = np.concatenate([sel[view[sel] == v] for v in range(3) if (view[sel] == v).any()])
    if len(order) < 8:
        return None
    return HS.Rays(np.concatenate(Cs), np.concatenate(ds), np.concatenate(sg), s_arc[order], view[order], corr_px=cfg.corr_px)


# --------------------------------------------------------------------------------------------------------------------------------------------------- jackknife+

def jackknife_plus(pred_test, resid_abs, alpha):
    """Jackknife+ interval of one test point: pred_test, resid_abs (n,) = prediction of the leave-subject-out model of every training run at the test point, and
    that run's absolute leave-subject-out residual.  Returns (lower, upper) with the finite-sample quantile ranks."""
    ok = np.isfinite(pred_test) & np.isfinite(resid_abs)
    lo, hi = np.sort((pred_test - resid_abs)[ok]), np.sort((pred_test + resid_abs)[ok])
    n = len(lo)
    if n < 10:
        return np.nan, np.nan
    k_lo = int(np.floor(alpha * (n + 1)))
    k_hi = int(np.ceil((1 - alpha) * (n + 1)))
    return (lo[max(k_lo - 1, 0)] if k_lo >= 1 else -np.inf), (hi[min(k_hi - 1, n - 1)] if k_hi <= n else np.inf)


# --------------------------------------------------------------------------------------------------------------------------------------------------- candidate 1

_CTX = {}


def init_ctx(ctx):
    _CTX.clear()
    _CTX.update(ctx)


def cond_run(rays, ppca, k, cfg):
    if rays is None:
        return np.nan, np.nan
    r = HS.condition(rays, ppca, k, free_z=cfg.free_z)
    return r['t_x'], r['sd_tx']


def cand1_fold(s):
    """Outer fold: test subject index s -> list of per-run dicts (estimate, posterior sd, k, jackknife+ intervals, number of inner models)."""
    c = _CTX
    subs, rows_of, H, rays, y, cfg, K = c['subjects'], c['rows_of'], c['H'], c['rays'], c['y'], c['cfg'], c['K']
    train = [j for j in range(len(subs)) if j != s]
    test_rows = rows_of[s]
    resid = {k: {} for k in K}                       # k -> inner subject -> signed residuals of its runs
    inner = {}                                       # inner subject -> PPCA of the other training subjects (the test subject s and i left out)
    for i in train:
        T = [j for j in train if j != i]
        rows_T = np.concatenate([rows_of[j] for j in T])
        inner[i] = HS.PPCA(H[rows_T])
        for k in K:
            resid[k][i] = np.array([cond_run(rays[r], inner[i], k, cfg)[0] - y[r] for r in rows_of[i]])
    rmse = {k: float(np.sqrt(np.nanmean(np.concatenate([resid[k][i] for i in train]) ** 2))) for k in K}
    k_sel = min(K, key=lambda k: rmse[k])
    pred = {i: np.array([cond_run(rays[r], inner[i], k_sel, cfg)[0] for r in test_rows]) for i in train}      # inner models' predictions of the test runs, at the selected k only
    rows_D = np.concatenate([rows_of[j] for j in train])
    ppD = HS.PPCA(H[rows_D])
    res_abs = np.concatenate([np.abs(resid[k_sel][i]) for i in train])
    out = []
    for q, r in enumerate(test_rows):
        est, sd = cond_run(rays[r], ppD, k_sel, cfg)
        pt = np.concatenate([np.full(len(resid[k_sel][i]), pred[i][q]) for i in train])
        lo90, hi90 = jackknife_plus(pt, res_abs, 0.10)
        lo95, hi95 = jackknife_plus(pt, res_abs, 0.05)
        out.append(dict(row=int(r), est=est, sd=sd, k=k_sel, rmse_k=rmse, lo90=lo90, hi90=hi90, lo95=lo95, hi95=hi95, y=float(y[r])))
    return out


def run_cand1(runs, groups, cfg, workers=4, nested=True, k_fixed=None, K=HS.K_CHOICES, ppca_runs=None):
    """Candidate 1 on a list of runs of one set and tier, leave-one-subject-out.  nested=True: k by nested LOO + jackknife+ intervals; otherwise `k_fixed`, plain LOO.
    Returns a list of per-run dicts aligned with `runs` (NaN where no observations)."""
    import multiprocessing as mp
    subjects = sorted({r['subject'] for r in runs})
    sidx = {s: i for i, s in enumerate(subjects)}
    rows_of = [np.array([i for i, r in enumerate(runs) if r['subject'] == s]) for s in subjects]
    H = np.stack([r['arr']['h'].astype(float) for r in runs])
    rays = [build_rays(r, groups, cfg) for r in runs]
    y = np.array([r['y'] for r in runs])
    have = np.array([x is not None for x in rays])
    ctx = dict(subjects=subjects, rows_of=[np.array([i for i in rw]) for rw in rows_of], H=H, rays=rays, y=y, cfg=cfg, K=tuple(K), k_fixed=k_fixed)
    init_ctx(ctx)
    fold = cand1_fold if nested else cand1_plain_fold
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            res = pool.map(fold, range(len(subjects)), chunksize=1)
    else:
        res = [fold(s) for s in range(len(subjects))]
    out = [None] * len(runs)
    for fr in res:
        for d in fr:
            out[d['row']] = d
    return out, have


def cand1_plain_fold(s):
    c = _CTX
    subs, rows_of, H, rays, y, cfg = c['subjects'], c['rows_of'], c['H'], c['rays'], c['y'], c['cfg']
    train = [j for j in range(len(subs)) if j != s]
    pp = HS.PPCA(H[np.concatenate([rows_of[j] for j in train])])
    out = []
    for r in rows_of[s]:
        est, sd = cond_run(rays[r], pp, c['k_fixed'], cfg)
        out.append(dict(row=int(r), est=est, sd=sd, k=c['k_fixed'], y=float(y[r])))
    return out


def train_test_cand1(train_runs, test_runs, groups, cfg, k):
    """Prior trained on `train_runs`, applied to `test_runs` (cross-domain probes): list of dict(est, sd, y)."""
    pp = HS.PPCA(np.stack([r['arr']['h'].astype(float) for r in train_runs]))
    out = []
    for r in test_runs:
        est, sd = cond_run(build_rays(r, groups, cfg), pp, k, cfg)
        out.append(dict(est=est, sd=sd, y=r['y']))
    return out


# --------------------------------------------------------------------------------------------------------------------------------------------------- candidate 2

FEATURES = ('heel_centre_z', 'heel_rho', 'rear12', 'rear20', 'rear30', 'w5', 'w15', 'w25', 'tp_median', 'tp_min', 'tp_max')


def features(rec):
    hr, hw = rec['hull_rear'], rec['heel_width']
    return np.array([rec['heel_centre_z'], rec['heel_rho'], hr[0], hr[1], hr[2], hw[0], hw[1], hw[2], rec.get('obs_sP_median', np.nan), rec.get('obs_sP_min', np.nan),
                     rec.get('obs_sP_max', np.nan)], float)


class Standardiser:
    def __init__(self, X):
        self.med = np.nanmedian(X, axis=0)
        Xf = np.where(np.isfinite(X), X, self.med)
        self.mu, self.sd = Xf.mean(0), np.maximum(Xf.std(0), 1e-9)

    def __call__(self, X):
        return (np.where(np.isfinite(X), X, self.med) - self.mu) / self.sd


def fit_ridge(X, y, alpha):
    st = Standardiser(X)
    Z = st(X)
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: st(Xn) @ w + ym


def gp_kernel(A, B, ell):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-0.5 * d2 / ell ** 2)


def fit_gp(X, y, ell, noise_rel):
    st = Standardiser(X)
    Z = st(X)
    ym, yv = y.mean(), max(y.var(), 1e-6)
    Kz = yv * gp_kernel(Z, Z, ell) + noise_rel * yv * np.eye(len(Z))
    cf = cho_factor(Kz, lower=True)
    alpha = cho_solve(cf, y - ym)

    def pred(Xn, sd=False):
        Zn = st(Xn)
        Ks = yv * gp_kernel(Zn, Z, ell)
        m = Ks @ alpha + ym
        if not sd:
            return m
        v = cho_solve(cf, Ks.T)
        return m, np.sqrt(np.maximum(yv - np.einsum('ij,ji->i', Ks, v), 1e-9))
    return pred


def gp_log_marginal(X, y, ell, noise_rel):
    Z = Standardiser(X)(X)
    yv = max(y.var(), 1e-6)
    Kz = yv * gp_kernel(Z, Z, ell) + noise_rel * yv * np.eye(len(Z))
    cf = cho_factor(Kz, lower=True)
    r = y - y.mean()
    return -0.5 * r @ cho_solve(cf, r) - np.log(np.diag(cf[0])).sum()


def grouped_folds(subj_ids, n_folds=5, seed=0):
    subs = sorted(set(subj_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(subs))
    fold_of = {subs[p]: i % n_folds for i, p in enumerate(perm)}
    return np.array([fold_of[s] for s in subj_ids])


def cand2_fold(s):
    c = _CTX
    subs, rows_of, X, y = c['subjects'], c['rows_of'], c['X'], c['y']
    train = [j for j in range(len(subs)) if j != s]
    rows_D = np.concatenate([rows_of[j] for j in train])
    XD, yD = X[rows_D], y[rows_D]
    sid = np.concatenate([np.full(len(rows_of[j]), j) for j in train])
    folds = grouped_folds(sid)
    # ridge: alpha by grouped 5-fold CV inside the training fold
    best_a, best_e = None, np.inf
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        e = 0.0
        for f in range(5):
            fr = fit_ridge(XD[folds != f], yD[folds != f], alpha)
            e += np.sum((fr(XD[folds == f]) - yD[folds == f]) ** 2)
        if e < best_e:
            best_a, best_e = alpha, e
    # GP: length scale and noise by the marginal likelihood on the training fold
    best_g, best_l = None, -np.inf
    for ell in (1.0, 2.0, 4.0, 8.0):
        for nz in (0.05, 0.2, 0.8):
            try:
                lm = gp_log_marginal(XD, yD, ell, nz)
            except np.linalg.LinAlgError:
                continue
            if lm > best_l:
                best_g, best_l = (ell, nz), lm
    test_rows = rows_of[s]
    out = [dict(row=int(r), y=float(y[r]), alpha=best_a, gp=best_g) for r in test_rows]
    res_r, res_g, pr_r, pr_g = [], [], [], []
    for i in train:
        T = [j for j in train if j != i]
        rows_T = np.concatenate([rows_of[j] for j in T])
        fr = fit_ridge(X[rows_T], y[rows_T], best_a)
        fg = fit_gp(X[rows_T], y[rows_T], *best_g)
        res_r.append(np.abs(fr(X[rows_of[i]]) - y[rows_of[i]]))
        res_g.append(np.abs(fg(X[rows_of[i]]) - y[rows_of[i]]))
        pr_r.append(np.tile(fr(X[test_rows]), (len(rows_of[i]), 1)))
        pr_g.append(np.tile(fg(X[test_rows]), (len(rows_of[i]), 1)))
    res_r, res_g = np.concatenate(res_r), np.concatenate(res_g)
    pr_r, pr_g = np.concatenate(pr_r), np.concatenate(pr_g)
    fr, fg = fit_ridge(XD, yD, best_a), fit_gp(XD, yD, *best_g)
    mg, sg = fg(X[test_rows], sd=True)
    for q, d in enumerate(out):
        d.update(ridge=float(fr(X[test_rows][q:q + 1])[0]), gp=float(mg[q]), gp_sd=float(sg[q]), alpha=best_a, gp_hyper=best_g)
        for nm, pr, rs in (('ridge', pr_r, res_r), ('gp', pr_g, res_g)):
            d[f'{nm}_lo90'], d[f'{nm}_hi90'] = jackknife_plus(pr[:, q], rs, 0.10)
            d[f'{nm}_lo95'], d[f'{nm}_hi95'] = jackknife_plus(pr[:, q], rs, 0.05)
    return out


def run_cand2(runs, workers=4):
    import multiprocessing as mp
    subjects = sorted({r['subject'] for r in runs})
    rows_of = [np.array([i for i, r in enumerate(runs) if r['subject'] == s]) for s in subjects]
    X = np.stack([features(r['rec']) for r in runs])
    y = np.array([r['y'] for r in runs])
    init_ctx(dict(subjects=subjects, rows_of=rows_of, X=X, y=y))
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            res = pool.map(cand2_fold, range(len(subjects)), chunksize=1)
    else:
        res = [cand2_fold(s) for s in range(len(subjects))]
    out = [None] * len(runs)
    for fr in res:
        for d in fr:
            out[d['row']] = d
    return out
