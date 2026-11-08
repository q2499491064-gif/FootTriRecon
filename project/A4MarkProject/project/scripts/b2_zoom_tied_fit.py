"""B2 P0: joint calibration of the two digital-zoom levels of one phone with the focal lengths tied by the known zoom ratio.

The merged calibration of B2 fits the zoom levels 1.1667 (28 views, 10 groups) and 1.2068 (9 views, 3 groups) separately; the physical check
of their fx ratio (expected 1.2068 / 1.1667 = 1.0344, found 1.0401 for the rigid board, +0.55 %, 1.2 sigma) says that the two fits describe one lens
with a digital crop.  Tying fx and fy of the two levels (fx_z = fx_0 * z / z_0) puts all 37 views on one focal length.  Further tie levels:

    sep_locked  : separate intrinsics, the models chosen by the locked selection (radial2 for 1.1667, pinhole for 1.2068)   [control]
    tie_f_locked: fx, fy tied, same models, principal point and distortion separate
    sep_r2      : separate intrinsics, radial2 for both levels
    tie_f_r2    : fx, fy tied, radial2 for both levels, distortion and principal point separate
    tie_fk      : fx, fy tied, the distortion (k1, k2 in normalised coordinates: a digital crop does not change it) shared, principal point separate
    tie_all     : fx, fy, distortion shared and the principal point offset from the image centre scaled by the zoom ratio (crop about the centre)

Each variant: formal std of the fx of both levels (parameter covariance of the robust fit, scaled by chi2 / dof as in calibrate._covariance),
RMS per level, leave-one-diamond-out held-out RMS, leave-one-group-out fx dispersion (fold-to-fold spread of the fx of each level).

    python scripts/b2_zoom_tied_fit.py --detections <b1 dir> --manifest <manifest.json> --locked <rigid/locked_intrinsics.json> --out <dir> [--jobs 4]

Needs opencv-python-headless 4.10.0.84 (like all of B1 / B2).
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.sparse import lil_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from b2_locked_calibration import prepare, pooled_sets, tagged  # noqa: E402
from calibrate_new_board_batch import LANDSCAPE_SIZE  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv  # noqa: E402

cv2.setNumThreads(1)
CENTRE = np.array([(LANDSCAPE_SIZE[0] - 1) / 2.0, (LANDSCAPE_SIZE[1] - 1) / 2.0])
STATE = {}

# variant -> (models of the two levels, tie fx/fy, share distortion, scale principal point)
VARIANTS = {
    'sep_locked': (('radial2', 'pinhole'), False, False, False),
    'tie_f_locked': (('radial2', 'pinhole'), True, False, False),
    'sep_r2': (('radial2', 'radial2'), False, False, False),
    'tie_f_r2': (('radial2', 'radial2'), True, False, False),
    'tie_fk': (('radial2', 'radial2'), True, True, False),
    'tie_all': (('radial2', 'radial2'), True, True, True),
}


def n_dist(model):
    return {'pinhole': 0, 'radial1': 1, 'radial2': 2}[model]


class Layout:
    """Parameter vector: [head parameters of the variant] + 6 pose parameters per view."""

    def __init__(self, variant, zoom_ratio):
        self.models, self.tie_f, self.share_k, self.scale_pp = VARIANTS[variant]
        self.r = zoom_ratio
        names = []
        if self.tie_f:
            names += ['fx0', 'fy0']
        else:
            names += ['fx_a', 'fy_a', 'fx_b', 'fy_b']
        names += ['cx_a', 'cy_a']
        if not self.scale_pp:
            names += ['cx_b', 'cy_b']
        if self.share_k:
            names += ['k1', 'k2']
        else:
            names += [f'k{i + 1}_a' for i in range(n_dist(self.models[0]))] + [f'k{i + 1}_b' for i in range(n_dist(self.models[1]))]
        self.names = names
        self.n_head = len(names)

    def intrinsics(self, head):
        """-> [(K, dist5)] for the two levels."""
        d = dict(zip(self.names, head))
        if self.tie_f:
            fa, ga, fb, gb = d['fx0'], d['fy0'], d['fx0'] * self.r, d['fy0'] * self.r
        else:
            fa, ga, fb, gb = d['fx_a'], d['fy_a'], d['fx_b'], d['fy_b']
        ca = np.array([d['cx_a'], d['cy_a']])
        cb = CENTRE + self.r * (ca - CENTRE) if self.scale_pp else np.array([d['cx_b'], d['cy_b']])
        out = []
        for (f, g, c), model, tag in (((fa, ga, ca), self.models[0], 'a'), ((fb, gb, cb), self.models[1], 'b')):
            dist = np.zeros(5)
            for i in range(n_dist(model)):
                dist[i] = d[f'k{i + 1}'] if self.share_k else d[f'k{i + 1}_{tag}']
            out.append((np.array([[f, 0, c[0]], [0, g, c[1]], [0, 0, 1.0]]), dist))
        return out

    def initial_head(self, locked_a, locked_b):
        """Start from the separate locked fits (same names as the variant needs)."""
        ka, kb = np.array(locked_a['K']), np.array(locked_b['K'])
        da, db = locked_a['distortion_k1_k2_p1_p2'], locked_b['distortion_k1_k2_p1_p2']
        v = dict(fx0=ka[0, 0], fy0=ka[1, 1], fx_a=ka[0, 0], fy_a=ka[1, 1], fx_b=kb[0, 0], fy_b=kb[1, 1], cx_a=ka[0, 2], cy_a=ka[1, 2],
                 cx_b=kb[0, 2], cy_b=kb[1, 2], k1=da[0], k2=da[1], k1_a=da[0], k2_a=da[1], k1_b=db[0], k2_b=db[1])
        return np.array([v[n] for n in self.names], float)


def build_views(obs):
    return cal.views_from_observations(obs)


def make_weights(views, sigma):
    return [np.where(v.kind == 'saddle', 1.0 / sigma['saddle'], 1.0 / sigma['marker_corner']) for v in views]


def fit_joint(lay, views, level, head0, poses0, sigma, mask=None):
    """views: list of cal._View; level[i] in (0, 1); mask[i]: boolean per point (False = held out) or None. Returns the solution."""
    n_head = lay.n_head
    w = make_weights(views, sigma)
    keep = [np.ones(len(v.obj), bool) if mask is None or mask[i] is None else mask[i] for i, v in enumerate(views)]
    x0 = np.concatenate([head0] + [np.concatenate(p) for p in poses0])

    def residual(x):
        intr = lay.intrinsics(x[:n_head])
        out = []
        for i, v in enumerate(views):
            k, dist = intr[level[i]]
            o = n_head + 6 * i
            proj = cv2.projectPoints(v.obj[keep[i]], x[o:o + 3], x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            out.append(((proj - v.img[keep[i]]) * w[i][keep[i]][:, None]).ravel())
        return np.concatenate(out)

    rows = sum(2 * int(k.sum()) for k in keep)
    sp = lil_matrix((rows, len(x0)), dtype=int)
    r0 = 0
    for i in range(len(views)):
        n = 2 * int(keep[i].sum())
        sp[r0:r0 + n, :n_head] = 1
        sp[r0:r0 + n, n_head + 6 * i:n_head + 6 * i + 6] = 1
        r0 += n
    sol = least_squares(residual, x0, jac_sparsity=sp, loss='soft_l1', f_scale=3.0, x_scale='jac', method='trf', **cal.SOLVER)
    sol.keep = keep
    return sol


def initial_poses(views, level, locked):
    out = []
    for i, v in enumerate(views):
        k = np.array(locked[level[i]]['K'])
        out.append(tuple(np.asarray(a, float) for a in cal._homography_pose(v, k)))
    return out


def covariance(sol, n_head):
    jt = sol.jac.T @ sol.jac
    jt = jt.toarray() if hasattr(jt, 'toarray') else jt
    try:
        cov = np.linalg.inv(jt)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(jt)
    dof = max(1, len(sol.fun) - len(sol.x))
    chi2 = float(np.sum(sol.fun ** 2))
    return cov * (chi2 / dof), chi2, dof


def summarise(lay, sol, views, level, head_cov, chi2, dof):
    intr = lay.intrinsics(sol.x[:lay.n_head])
    fx = [intr[0][0][0, 0], intr[1][0][0, 0]]
    # std of fx of each level by propagation (linear) from the head covariance
    std = []
    for lev in (0, 1):
        g = np.zeros(lay.n_head)
        for j in range(lay.n_head):
            step = max(abs(sol.x[j]) * 1e-6, 1e-8)
            xp, xm = sol.x[:lay.n_head].copy(), sol.x[:lay.n_head].copy()
            xp[j] += step
            xm[j] -= step
            g[j] = (lay.intrinsics(xp)[lev][0][0, 0] - lay.intrinsics(xm)[lev][0][0, 0]) / (2 * step)
        std.append(float(np.sqrt(max(g @ head_cov[:lay.n_head, :lay.n_head] @ g, 0.0))))
    rms = []
    for lev in (0, 1):
        e = []
        for i, v in enumerate(views):
            if level[i] != lev:
                continue
            k, dist = intr[lev]
            o = lay.n_head + 6 * i
            proj = cv2.projectPoints(v.obj, sol.x[o:o + 3], sol.x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            e.append(np.linalg.norm(proj - v.img, axis=1))
        rms.append(float(np.sqrt(np.mean(np.concatenate(e) ** 2))))
    return dict(head=dict(zip(lay.names, map(float, sol.x[:lay.n_head]))), fx=[float(f) for f in fx], fx_std=std, fx_rel_std=[s / f for s, f in zip(std, fx)],
                ratio=float(fx[1] / fx[0]), rms_px=rms, chi2=chi2, dof=dof, robust_cost=float(sol.cost), converged=bool(sol.success), nfev=int(sol.nfev),
                head_std=dict(zip(lay.names, np.sqrt(np.maximum(np.diag(head_cov)[:lay.n_head], 0)).tolist())))


def run_task(task):
    kind, variant, arg = task
    t0 = time.time()
    lay = Layout(variant, STATE['ratio'])
    views, level, gid = STATE['views'], STATE['level'], STATE['gid']
    sigma = cal.DEFAULT_SIGMA_PX
    head0 = lay.initial_head(*STATE['locked'])
    poses0 = initial_poses(views, level, STATE['locked'])
    if kind == 'full':
        sol = fit_joint(lay, views, level, head0, poses0, sigma)
        cov, chi2, dof = covariance(sol, lay.n_head)
        res = summarise(lay, sol, views, level, cov, chi2, dof)
        res['x'] = sol.x.tolist()
        return task, res, time.time() - t0
    full = STATE['full'][variant]
    x_full = np.array(full['x'])
    head1 = x_full[:lay.n_head]
    poses1 = [(x_full[lay.n_head + 6 * i:lay.n_head + 6 * i + 3], x_full[lay.n_head + 6 * i + 3:lay.n_head + 6 * i + 6]) for i in range(len(views))]
    if kind == 'logo':                                   # leave one group out: refit without its views
        idx = [i for i in range(len(views)) if gid[i] != arg]
        sub_views, sub_level, sub_poses = [views[i] for i in idx], [level[i] for i in idx], [poses1[i] for i in idx]
        if sum(1 for lv in sub_level if lv == 1) < 3 or sum(1 for lv in sub_level if lv == 0) < 3:
            return task, dict(failed='too few views left'), time.time() - t0
        sol = fit_joint(lay, sub_views, sub_level, head1, sub_poses, sigma)
        intr = lay.intrinsics(sol.x[:lay.n_head])
        return task, dict(group=arg, level=int(next(level[i] for i in range(len(views)) if gid[i] == arg)), fx=[float(intr[0][0][0, 0]), float(intr[1][0][0, 0])],
                          converged=bool(sol.success)), time.time() - t0
    if kind == 'fold':                                   # leave one diamond out (all views), held-out error on the left-out points
        diamond = arg
        mask = []
        held = []
        for v in views:
            d = cal._diamond_of(v.obj[:, :2])
            mask.append(d != diamond)
            held.append(d == diamond)
        sol = fit_joint(lay, views, level, head1, poses1, sigma, mask=mask)
        intr = lay.intrinsics(sol.x[:lay.n_head])
        errs = [[], []]
        for i, v in enumerate(views):
            if held[i].sum() == 0:
                continue
            k, dist = intr[level[i]]
            o = lay.n_head + 6 * i
            proj = cv2.projectPoints(v.obj[held[i]], sol.x[o:o + 3], sol.x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            errs[level[i]].extend(np.linalg.norm(proj - v.img[held[i]], axis=1).tolist())
        return task, dict(diamond=int(diamond), rms_px=[float(np.sqrt(np.mean(np.square(e)))) for e in errs], fx=[float(intr[0][0][0, 0]), float(intr[1][0][0, 0])],
                          converged=bool(sol.success)), time.time() - t0
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detections', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--locked', type=Path, required=True, help='rigid/locked_intrinsics.json of the locked B2 run')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    a = ap.parse_args()
    check_opencv(strict=True)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(a.manifest.read_text(encoding='utf-8'))
    prep = prepare(a.detections, manifest)
    pools = pooled_sets(prep)
    zooms = sorted(pools)
    assert len(zooms) == 2, zooms
    locked_all = json.loads(a.locked.read_text(encoding='utf-8'))
    locked = [locked_all[str(z)] for z in zooms]
    ratio = zooms[1][0] / zooms[0][0]
    views, level, gid = [], [], []
    for lev, z in enumerate(zooms):
        for g in pools[z]:
            vs = cal.views_from_observations(tagged(prep, [g]))
            views += vs
            level += [lev] * len(vs)
            gid += [g] * len(vs)
    print('zooms', zooms, 'ratio', ratio, 'views per level', [level.count(0), level.count(1)], flush=True)
    STATE.update(views=views, level=level, gid=gid, locked=locked, ratio=ratio, full={})
    # 1. full fits
    with Pool(a.jobs, initializer=STATE.update, initargs=(dict(STATE),)) as pool:
        for task, res, sec in pool.imap_unordered(run_task, [('full', v, None) for v in a.variants]):
            STATE['full'][task[1]] = res
            print(task, 'fx', [round(f, 1) for f in res['fx']], 'rel std %', [round(100 * s, 3) for s in res['fx_rel_std']], 'ratio', round(res['ratio'], 4),
                  'rms', [round(r, 3) for r in res['rms_px']], 'chi2', round(res['chi2'], 1), 'dof', res['dof'], '%.0fs' % sec, flush=True)
    # 2. folds: leave-one-diamond-out and leave-one-group-out
    tasks = [('fold', v, d) for v in a.variants for d in range(4)] + [('logo', v, g) for v in a.variants for g in sorted(set(gid))]
    results = {'fold': {}, 'logo': {}}
    with Pool(a.jobs, initializer=STATE.update, initargs=(dict(STATE),)) as pool:
        for task, res, sec in pool.imap_unordered(run_task, tasks):
            results[task[0]].setdefault(task[1], []).append(res)
            print(task[:2], task[2], 'done %.0fs' % sec, flush=True)
    report = {}
    for v in a.variants:
        full = STATE['full'][v]
        folds = results['fold'].get(v, [])
        logo = [r for r in results['logo'].get(v, []) if 'failed' not in r]
        disp = {}
        for lev in (0, 1):
            fxs = np.array([r['fx'][lev] for r in logo])
            if len(fxs):
                disp[str(lev)] = dict(n=len(fxs), mean=float(fxs.mean()), sd_rel=float(fxs.std(ddof=1) / fxs.mean()) if len(fxs) > 1 else None,
                                      range_rel=float(np.ptp(fxs) / fxs.mean()))
        report[v] = dict(full={k: x for k, x in full.items() if k != 'x'}, heldout_rms_px=[float(np.mean([f['rms_px'][lev] for f in folds])) for lev in (0, 1)] if folds else None,
                         fold_fx_rel_range=[float(np.ptp([f['fx'][lev] for f in folds]) / np.mean([f['fx'][lev] for f in folds])) for lev in (0, 1)] if folds else None,
                         logo_dispersion=disp, logo=logo)
    (a.out / 'zoom_tied.json').write_text(json.dumps(dict(zooms=[list(z) for z in zooms], ratio=ratio, views=[level.count(0), level.count(1)], variants=report), indent=1), encoding='utf-8')
    # markdown
    L = ['# B2: two zoom levels with tied focal length', '', f'zoom ratio {ratio:.4f}; views per level {level.count(0)} / {level.count(1)}.', '',
         '| variant | fx (1.1667) | fx (1.2068) | rel std % | fx ratio | RMS px | chi2 | held-out RMS px (diamond folds) | LOGO fx sd % | LOGO fx range % |',
         '|---|---:|---:|---|---:|---|---:|---|---|---|']
    for v in a.variants:
        r = report[v]
        f = r['full']
        L.append(f"| {v} | {f['fx'][0]:.1f} | {f['fx'][1]:.1f} | {100 * f['fx_rel_std'][0]:.3f} / {100 * f['fx_rel_std'][1]:.3f} | {f['ratio']:.4f} | "
                 f"{f['rms_px'][0]:.2f} / {f['rms_px'][1]:.2f} | {f['chi2']:.0f} | "
                 + (' / '.join(f'{x:.2f}' for x in r['heldout_rms_px']) if r['heldout_rms_px'] else '-') + ' | '
                 + ' / '.join((f"{100 * r['logo_dispersion'][k]['sd_rel']:.2f}" if r['logo_dispersion'].get(k) and r['logo_dispersion'][k]['sd_rel'] is not None else '-') for k in ('0', '1')) + ' | '
                 + ' / '.join((f"{100 * r['logo_dispersion'][k]['range_rel']:.2f}" if r['logo_dispersion'].get(k) else '-') for k in ('0', '1')) + ' |')
    (a.out / 'zoom_tied.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
