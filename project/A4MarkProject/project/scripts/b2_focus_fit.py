"""B2 P0 (2): does the effective focal length of a view follow the lens focus state the phone records in the Apple MakerNote?

The tied fit of the two zoom levels (b2_zoom_tied_fit.py, variant tie_f_r2) leaves a scatter of 1.2 % between the focal factors of the capture groups
(b2_group_focal_scatter.py).  An iPhone main camera moves the lens to focus, and with it the image distance, so the pinhole focal length changes with the
focus distance ("focus breathing", thin lens: d ln f / d(1/u) = f_phys, about 1 % between 30 cm and 50 cm).  Here the per-view focal length is modelled as

    fx_view = fx_level * exp(sum_c beta_c * z_c(view)),     z_c = (x_c - mean) / sd   (over the fitted views)

with the covariates x_c from the MakerNote (tag 0x2F, called FocusPosition in the tables that ExifTool and others publish, and tag 0x38, AFMeasuredDepth, in cm)
and, as a physical check that uses no tag, 1 / distance from the camera centre to the centroid of the detected board points (from the pose of the no-covariate fit).
One beta per covariate, shared by both zoom levels (a digital crop does not move the lens).  Variants:

    none         the tied fit without a covariate (reference, = tie_f_r2)
    fp, afd, invafd (1 / AFD), invd (1 / distance), fp_afd, fp_invd
    top, tilt     geometry controls: the view type (top view or not) and the tilt of the optical axis against the board normal; if they explain what the focus
                  tags explain, the focus tags are only proxies for the viewpoint
    group        reference: one free focal factor per capture group (the upper bound of what a group-level quantity can do)
    fp_group ... the covariate plus the group factors: does the group scatter fall?

For each variant: chi2 and the formal beta std, the diamond-fold held-out RMS (leave one of the four diamonds out), and the out-of-sample group factors: refit the
head parameters and beta without one group, then estimate that group's own factor with everything else fixed; the scatter of these 13 factors is the part of the
group-to-group focal scatter that the covariates did not predict.

    python scripts/b2_focus_fit.py --detections <b1 dir> --manifest <manifest.json> --locked <rigid/locked_intrinsics.json> --focus <focus_exif_by_group.json> --out <dir>

Needs opencv-python-headless 4.10.0.84.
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
import b2_zoom_tied_fit as zt  # noqa: E402
from b2_locked_calibration import prepare, pooled_sets, tagged  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv  # noqa: E402

cv2.setNumThreads(1)
STATE = {}

VARIANTS = {
    'none': ([], False),
    'fp': (['fp'], False),
    'afd': (['afd'], False),
    'invafd': (['invafd'], False),
    'invd': (['invd'], False),
    'fp_afd': (['fp', 'afd'], False),
    'fp_invd': (['fp', 'invd'], False),
    'top': (['top'], False),
    'tilt': (['tilt'], False),
    'fp_top': (['fp', 'top'], False),
    'afd_top': (['afd', 'top'], False),
    'fp_tilt': (['fp', 'tilt'], False),
    'afd_tilt': (['afd', 'tilt'], False),
    'group': ([], True),
    'fp_group': (['fp'], True),
    'afd_group': (['afd'], True),
    'invd_group': (['invd'], True),
}


def fit_general(lay, views, level, cov, gidx, n_groups, head0, beta0, g0, poses0, sigma, mask=None, fixed_head=None):
    """Joint fit: head + beta (len cov.shape[1]) + group log-factors g (n_groups, sum fixed to 0 if n_groups > 1) + poses.
    fixed_head: (head, beta) -> only g (and poses) are free (used for the out-of-sample factor of a left-out group)."""
    n_head, m = lay.n_head, cov.shape[1]
    w = zt.make_weights(views, sigma)
    keep = [np.ones(len(v.obj), bool) if mask is None or mask[i] is None else mask[i] for i, v in enumerate(views)]
    free_head = fixed_head is None
    n_fix = (n_head + m) if free_head else 0
    n_par = n_fix + n_groups
    x0 = np.concatenate(([np.concatenate([head0, beta0])] if free_head else []) + [g0] + [np.concatenate(p) for p in poses0])

    def residual(x):
        if free_head:
            head, beta = x[:n_head], x[n_head:n_head + m]
        else:
            head, beta = fixed_head
        g = x[n_fix:n_par]
        intr = lay.intrinsics(head)
        out = []
        for i, v in enumerate(views):
            k, dist = intr[level[i]]
            k = k.copy()
            s = float(cov[i] @ beta) + (g[gidx[i]] if n_groups else 0.0)
            k[0, 0] *= np.exp(s)
            k[1, 1] *= np.exp(s)
            o = n_par + 6 * i
            proj = cv2.projectPoints(v.obj[keep[i]], x[o:o + 3], x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            out.append(((proj - v.img[keep[i]]) * w[i][keep[i]][:, None]).ravel())
        if n_groups > 1 and free_head:
            out.append(np.array([1e3 * g.sum()]))
        return np.concatenate(out)

    rows = sum(2 * int(k.sum()) for k in keep) + (1 if (n_groups > 1 and free_head) else 0)
    sp = lil_matrix((rows, len(x0)), dtype=int)
    r0 = 0
    for i in range(len(views)):
        n = 2 * int(keep[i].sum())
        sp[r0:r0 + n, :n_fix] = 1
        if n_groups:
            sp[r0:r0 + n, n_fix + gidx[i]] = 1
        sp[r0:r0 + n, n_par + 6 * i:n_par + 6 * i + 6] = 1
        r0 += n
    if n_groups > 1 and free_head:
        sp[r0, n_fix:n_par] = 1
    sol = least_squares(residual, x0, jac_sparsity=sp, loss='soft_l1', f_scale=3.0, x_scale='jac', method='trf', **cal.SOLVER)
    sol.n_fix, sol.n_par, sol.keep = n_fix, n_par, keep
    return sol


def unpack(lay, m, n_groups, sol, fixed_head=None):
    n_head = lay.n_head
    if fixed_head is None:
        head, beta = sol.x[:n_head], sol.x[n_head:n_head + m]
    else:
        head, beta = fixed_head
    g = sol.x[sol.n_fix:sol.n_par]
    return head, beta, g


def view_k(lay, head, beta, g, cov_i, gi, lev, n_groups):
    k, dist = lay.intrinsics(head)[lev]
    k = k.copy()
    s = float(cov_i @ beta) + (g[gi] if n_groups else 0.0)
    k[0, 0] *= np.exp(s)
    k[1, 1] *= np.exp(s)
    return k, dist


def formal_cov(sol):
    jt = sol.jac.T @ sol.jac
    jt = jt.toarray() if hasattr(jt, 'toarray') else jt
    cov = np.linalg.pinv(jt)
    chi2 = float(np.sum(sol.fun ** 2))
    dof = max(1, len(sol.fun) - len(sol.x))
    return cov * (chi2 / dof), chi2, dof


def level_stats(lay, head, beta, g, views, level, cov, gidx, n_groups, sol, covm):
    """fx per level at the covariate mean and rms px per level."""
    intr = lay.intrinsics(head)
    rms = []
    for lev in (0, 1):
        e = []
        for i, v in enumerate(views):
            if level[i] != lev:
                continue
            k, dist = view_k(lay, head, beta, g, cov[i], gidx[i], lev, n_groups)
            o = sol.n_par + 6 * i
            proj = cv2.projectPoints(v.obj, sol.x[o:o + 3], sol.x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            e.append(np.linalg.norm(proj - v.img, axis=1))
        rms.append(float(np.sqrt(np.mean(np.concatenate(e) ** 2))))
    return [float(intr[0][0][0, 0]), float(intr[1][0][0, 0])], rms


def covariates(views, focus, poses_none):
    """Raw covariates per view: fp, afd (cm), invafd, invd (1/m), top (1 for the top view), tilt (deg between the optical axis and the board normal).
    poses_none: [(rvec, tvec)] of the no-covariate fit."""
    out = {k: [] for k in ('fp', 'afd', 'invafd', 'invd', 'top', 'tilt')}
    for i, v in enumerate(views):
        gid, vk = v.name.rsplit(':', 1)
        f = focus[gid]['views'][vk]
        out['fp'].append(float(f['focus_position']))
        out['afd'].append(float(f['af_measured_depth']))
        out['invafd'].append(1.0 / float(f['af_measured_depth']))
        r = cv2.Rodrigues(np.asarray(poses_none[i][0], float))[0]
        c = r @ v.obj.mean(axis=0) + np.asarray(poses_none[i][1], float)
        out['invd'].append(1000.0 / float(np.linalg.norm(c)))
        out['top'].append(1.0 if vk == 'top' else 0.0)
        out['tilt'].append(float(np.degrees(np.arccos(min(1.0, abs(r[2, 2]))))))
    return {k: np.array(x) for k, x in out.items()}


def design(names, raw):
    """Standardised covariate matrix (n_views x len(names)) and (mean, sd) per name."""
    cols, stats = [], {}
    for n in names:
        x = raw[n]
        stats[n] = (float(x.mean()), float(x.std(ddof=1)))
        cols.append((x - x.mean()) / x.std(ddof=1))
    return (np.column_stack(cols) if cols else np.zeros((len(raw['fp']), 0))), stats


def run_task(task):
    kind, variant, arg = task
    t0 = time.time()
    lay = zt.Layout('tie_f_r2', STATE['ratio'])
    views, level, gid, gidx = STATE['views'], STATE['level'], STATE['gid'], STATE['gidx']
    groups = STATE['groups']
    sigma = cal.DEFAULT_SIGMA_PX
    names, use_groups = VARIANTS[variant]
    cov, stats = design(names, STATE['raw'])
    m = cov.shape[1]
    ng = len(groups) if use_groups else 0
    head0 = lay.initial_head(*STATE['locked'])
    poses0 = zt.initial_poses(views, level, STATE['locked'])
    if kind == 'full':
        sol = fit_general(lay, views, level, cov, gidx, ng, head0, np.zeros(m), np.zeros(ng), poses0, sigma)
        fcov, chi2, dof = formal_cov(sol)
        head, beta, g = unpack(lay, m, ng, sol)
        fx, rms = level_stats(lay, head, beta, g, views, level, cov, gidx, ng, sol, None)
        n_fix = sol.n_fix
        bstd = np.sqrt(np.maximum(np.diag(fcov)[lay.n_head:lay.n_head + m], 0))
        # relative fx std at the covariate mean (head only, linear): d fx_a / d head
        gstd = np.sqrt(np.maximum(np.diag(fcov)[n_fix:sol.n_par], 0)) if ng else np.zeros(0)
        # fx std per level
        stds = []
        for lev in (0, 1):
            gr = np.zeros(lay.n_head)
            for j in range(lay.n_head):
                step = max(abs(head[j]) * 1e-6, 1e-8)
                hp, hm = head.copy(), head.copy()
                hp[j] += step
                hm[j] -= step
                gr[j] = (lay.intrinsics(hp)[lev][0][0, 0] - lay.intrinsics(hm)[lev][0][0, 0]) / (2 * step)
            stds.append(float(np.sqrt(max(gr @ fcov[:lay.n_head, :lay.n_head] @ gr, 0.0))) / fx[lev])
        poses = [(sol.x[sol.n_par + 6 * i:sol.n_par + 6 * i + 3].tolist(), sol.x[sol.n_par + 6 * i + 3:sol.n_par + 6 * i + 6].tolist()) for i in range(len(views))]
        res = dict(variant=variant, covariates=names, beta=[float(b) for b in beta], beta_std=[float(b) for b in bstd], stats=stats, group_log_factors=[float(x) for x in g],
                   group_std=[float(x) for x in gstd], fx=fx, fx_rel_std=stds, rms_px=rms, chi2=chi2, dof=dof, robust_cost=float(sol.cost), converged=bool(sol.success),
                   x=sol.x.tolist(), poses=poses)
        return task, res, time.time() - t0
    full = STATE['full'][variant]
    x_full = np.array(full['x'])
    n_head = lay.n_head
    fix_n = n_head + m
    head1, beta1 = x_full[:n_head], x_full[n_head:fix_n]
    g1 = x_full[fix_n:fix_n + ng]
    off = fix_n + ng
    poses1 = [(x_full[off + 6 * i:off + 6 * i + 3], x_full[off + 6 * i + 3:off + 6 * i + 6]) for i in range(len(views))]
    if kind == 'fold':                                   # leave one diamond out
        diamond = arg
        mask, held = [], []
        for v in views:
            d = cal._diamond_of(v.obj[:, :2])
            mask.append(d != diamond)
            held.append(d == diamond)
        sol = fit_general(lay, views, level, cov, gidx, ng, head1, beta1, g1, poses1, sigma, mask=mask)
        head, beta, g = unpack(lay, m, ng, sol)
        errs = [[], []]
        for i, v in enumerate(views):
            if held[i].sum() == 0:
                continue
            k, dist = view_k(lay, head, beta, g, cov[i], gidx[i], level[i], ng)
            o = sol.n_par + 6 * i
            proj = cv2.projectPoints(v.obj[held[i]], sol.x[o:o + 3], sol.x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            errs[level[i]].extend(np.linalg.norm(proj - v.img[held[i]], axis=1).tolist())
        return task, dict(diamond=int(diamond), rms_px=[float(np.sqrt(np.mean(np.square(e)))) for e in errs], converged=bool(sol.success)), time.time() - t0
    if kind == 'logo':                                   # leave one group out; then its own factor with head and beta fixed
        keep_idx = [i for i in range(len(views)) if gid[i] != arg]
        out_idx = [i for i in range(len(views)) if gid[i] == arg]
        # the covariate standardisation stays that of the full data (the beta of the sub-fit is per the same unit)
        sub_groups = [g for g in groups if g != arg]
        sg = {g: j for j, g in enumerate(sub_groups)}
        sub_views = [views[i] for i in keep_idx]
        sub_level = [level[i] for i in keep_idx]
        sub_gidx = [sg[gid[i]] for i in keep_idx]
        sub_cov = cov[keep_idx]
        sub_g1 = np.array([g1[groups.index(g)] for g in sub_groups]) if ng else np.zeros(0)
        sub_ng = len(sub_groups) if ng else 0
        sol = fit_general(lay, sub_views, sub_level, sub_cov, sub_gidx, sub_ng, head1, beta1, sub_g1, [poses1[i] for i in keep_idx], sigma)
        head, beta, _ = unpack(lay, m, sub_ng, sol)
        # own factor of the left-out group: one factor, head and beta fixed
        ov = [views[i] for i in out_idx]
        sol2 = fit_general(lay, ov, [level[i] for i in out_idx], cov[out_idx], [0] * len(out_idx), 1, None, None, np.zeros(1), [poses1[i] for i in out_idx], sigma,
                           fixed_head=(head, beta))
        jt = sol2.jac.T @ sol2.jac
        jt = jt.toarray() if hasattr(jt, 'toarray') else jt
        c2 = np.linalg.pinv(jt) * (float(np.sum(sol2.fun ** 2)) / max(1, len(sol2.fun) - len(sol2.x)))
        intr = lay.intrinsics(head)
        return task, dict(group=arg, level=int(level[out_idx[0]]), g=float(sol2.x[0]), g_std=float(np.sqrt(max(c2[0, 0], 0))), beta=[float(b) for b in beta],
                          fx=[float(intr[0][0][0, 0]), float(intr[1][0][0, 0])], n_views=len(out_idx), converged=bool(sol.success and sol2.success)), time.time() - t0
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detections', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--locked', type=Path, required=True)
    ap.add_argument('--focus', type=Path, required=True, help='focus_exif_by_group.json (group -> views -> focus_position, af_measured_depth)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    ap.add_argument('--no-cv', action='store_true', help='full fits only')
    a = ap.parse_args()
    check_opencv(strict=True)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(a.manifest.read_text(encoding='utf-8'))
    prep = prepare(a.detections, manifest)
    pools = pooled_sets(prep)
    zooms = sorted(pools)
    locked_all = json.loads(a.locked.read_text(encoding='utf-8'))
    locked = [locked_all[str(z)] for z in zooms]
    ratio = zooms[1][0] / zooms[0][0]
    focus = json.loads(a.focus.read_text(encoding='utf-8'))
    views, level, gid = [], [], []
    for lev, z in enumerate(zooms):
        for g in pools[z]:
            vs = cal.views_from_observations(tagged(prep, [g]))
            views += vs
            level += [lev] * len(vs)
            gid += [g] * len(vs)
    groups = list(dict.fromkeys(gid))
    gidx = [groups.index(g) for g in gid]
    STATE.update(views=views, level=level, gid=gid, gidx=gidx, groups=groups, locked=locked, ratio=ratio, full={}, raw=None)
    # no-covariate fit first: its poses give the distance covariate
    lay = zt.Layout('tie_f_r2', ratio)
    poses0 = zt.initial_poses(views, level, locked)
    base = zt.fit_joint(lay, views, level, lay.initial_head(*locked), poses0, cal.DEFAULT_SIGMA_PX)
    n_head = lay.n_head
    pn = [(base.x[n_head + 6 * i:n_head + 6 * i + 3], base.x[n_head + 6 * i + 3:n_head + 6 * i + 6]) for i in range(len(views))]
    raw = covariates(views, focus, pn)
    STATE['raw'] = raw
    names = list(raw)
    corr = np.corrcoef(np.vstack([raw[n] for n in names]))
    print('views', len(views), 'groups', len(groups), 'covariate ranges',
          {n: (round(float(raw[n].min()), 3), round(float(raw[n].max()), 3), round(float(raw[n].std(ddof=1)), 3)) for n in names}, flush=True)
    print('corr', names, '\n', np.round(corr, 3), flush=True)
    with Pool(a.jobs, initializer=STATE.update, initargs=(dict(STATE),)) as pool:
        for task, res, sec in pool.imap_unordered(run_task, [('full', v, None) for v in a.variants]):
            STATE['full'][task[1]] = res
            print(task[1], 'beta', [round(b, 5) for b in res['beta']], 'std', [round(b, 5) for b in res['beta_std']], 'chi2', round(res['chi2'], 1), 'dof', res['dof'],
                  'fx', [round(f, 1) for f in res['fx']], 'rel std %', [round(100 * s, 3) for s in res['fx_rel_std']], '%.0fs' % sec, flush=True)
    results = {'fold': {}, 'logo': {}}
    if not a.no_cv:
        tasks = [('fold', v, d) for v in a.variants for d in range(4)] + [('logo', v, g) for v in a.variants for g in groups]
        with Pool(a.jobs, initializer=STATE.update, initargs=(dict(STATE),)) as pool:
            for task, res, sec in pool.imap_unordered(run_task, tasks):
                results[task[0]].setdefault(task[1], []).append(res)
                print(task[:2], task[2], 'done %.0fs' % sec, flush=True)
    report = {}
    s2_none = None
    for v in a.variants:
        full = STATE['full'][v]
        folds = results['fold'].get(v, [])
        logo = [r for r in results['logo'].get(v, []) if r.get('converged')]
        gs = np.array([r['g'] for r in logo]) if logo else np.array([])
        gstd = np.array([r['g_std'] for r in logo]) if logo else np.array([])
        oos = None
        if len(gs) > 2:
            # about zero (the no-covariate model predicts factor 0 for everybody; the other models predict through the covariate, whose effect is inside the fit)
            oos = dict(n=len(gs), sd_percent=float(100 * gs.std(ddof=1)), rms_percent=float(100 * np.sqrt(np.mean(gs ** 2))), mean_formal_std_percent=float(100 * gstd.mean()),
                       chi2_about_zero=float(np.sum((gs / gstd) ** 2)), by_group={r['group']: dict(g_percent=100 * r['g'], std_percent=100 * r['g_std'], level=r['level']) for r in logo},
                       beta_logo=[list(r['beta']) for r in logo])
        report[v] = dict(full={k: x for k, x in full.items() if k not in ('x', 'poses')}, heldout_rms_px=[float(np.mean([f['rms_px'][lev] for f in folds])) for lev in (0, 1)] if folds else None,
                         out_of_sample_group_factors=oos, logo_fx=[r['fx'] for r in logo])
    dump = dict(covariate_corr=dict(names=names, matrix=corr.tolist()), variants=report, groups=groups, views=[v.name for v in views],
                raw={k: x.tolist() for k, x in raw.items()}, level=level)
    (a.out / 'focus_fit.json').write_text(json.dumps(dump, indent=1), encoding='utf-8')
    L = ['# B2: focal length against the lens focus state', '', f'views {len(views)}, groups {len(groups)}, zoom ratio {ratio:.4f}; tied fx and fy of the two levels, radial2 for both; chi2 is in the units of the fit (residual scale s^2 about 28).', '',
         'covariate correlation: ' + ', '.join(names), '', '```', str(np.round(corr, 3)), '```', '',
         '| variant | beta (per sd of the covariate) | beta / std | chi2 | held-out RMS px | out-of-sample group factor sd % | rms % | mean formal std % |', '|---|---|---|---:|---|---:|---:|---:|']
    for v in a.variants:
        r = report[v]
        f = r['full']
        o = r['out_of_sample_group_factors']
        b = ' / '.join(f'{100 * x:+.2f} %' for x in f['beta']) or '-'
        bz = ' / '.join(f'{x / s:+.1f}' for x, s in zip(f['beta'], f['beta_std'])) or '-'
        L.append(f"| {v} | {b} | {bz} | {f['chi2']:.0f} | " + (' / '.join(f'{x:.2f}' for x in r['heldout_rms_px']) if r['heldout_rms_px'] else '-') + ' | '
                 + (f"{o['sd_percent']:.2f} | {o['rms_percent']:.2f} | {o['mean_formal_std_percent']:.2f}" if o else '- | - | -') + ' |')
    (a.out / 'focus_fit.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
