"""Does the focal length vary from capture to capture?  (focus breathing, lens state; versus the fold-to-fold dispersion of the merged fit)

Tied fit of both zoom levels (b2_zoom_tied_fit.py, variant tie_f_r2) plus one relative focal factor exp(g_k) per group k (applied to fx and fy of its
views; sum of g = 0 fixes the gauge).  Distortion and principal point stay shared, so a group's factor is determined by its 2-3 views.  Reported: the
fitted factors with their formal std, the scatter of the factors against the mean formal std (chi2 of the factors about zero), the drop of the fit
cost against the fit without factors, and the correlation of the factors with the mean camera distance of the group.

    python scripts/b2_group_focal_scatter.py --detections <b1 dir> --manifest <manifest.json> --locked <rigid/locked_intrinsics.json> --out <dir>
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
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


def fit_scatter(lay, views, level, gidx, n_groups, head0, poses0, sigma):
    n_head = lay.n_head
    n_par = n_head + n_groups
    w = zt.make_weights(views, sigma)
    x0 = np.concatenate([head0, np.zeros(n_groups)] + [np.concatenate(p) for p in poses0])

    def residual(x):
        intr = lay.intrinsics(x[:n_head])
        g = x[n_head:n_par]
        out = []
        for i, v in enumerate(views):
            k, dist = intr[level[i]]
            k = k.copy()
            k[0, 0] *= np.exp(g[gidx[i]])
            k[1, 1] *= np.exp(g[gidx[i]])
            o = n_par + 6 * i
            proj = cv2.projectPoints(v.obj, x[o:o + 3], x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            out.append(((proj - v.img) * w[i][:, None]).ravel())
        out.append(np.array([1e3 * g.sum()]))
        return np.concatenate(out)

    rows = sum(2 * len(v.obj) for v in views) + 1
    sp = lil_matrix((rows, len(x0)), dtype=int)
    r0 = 0
    for i, v in enumerate(views):
        n = 2 * len(v.obj)
        sp[r0:r0 + n, :n_head] = 1
        sp[r0:r0 + n, n_head + gidx[i]] = 1
        sp[r0:r0 + n, n_par + 6 * i:n_par + 6 * i + 6] = 1
        r0 += n
    sp[r0, n_head:n_par] = 1
    sol = least_squares(residual, x0, jac_sparsity=sp, loss='soft_l1', f_scale=3.0, x_scale='jac', method='trf', **cal.SOLVER)
    return sol, n_par


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detections', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--locked', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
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
    views, level, gid = [], [], []
    for lev, z in enumerate(zooms):
        for g in pools[z]:
            vs = cal.views_from_observations(tagged(prep, [g]))
            views += vs
            level += [lev] * len(vs)
            gid += [g] * len(vs)
    groups = list(dict.fromkeys(gid))
    gidx = [groups.index(g) for g in gid]
    lay = zt.Layout('tie_f_r2', ratio)
    sigma = cal.DEFAULT_SIGMA_PX
    poses0 = zt.initial_poses(views, level, locked)
    base = zt.fit_joint(lay, views, level, lay.initial_head(*locked), poses0, sigma)
    base_chi2 = float(np.sum(base.fun ** 2))
    n_head = lay.n_head
    poses1 = [(base.x[n_head + 6 * i:n_head + 6 * i + 3], base.x[n_head + 6 * i + 3:n_head + 6 * i + 6]) for i in range(len(views))]
    sol, n_par = fit_scatter(lay, views, level, gidx, len(groups), base.x[:n_head].copy(), poses1, sigma)
    j = sol.jac
    jt = (j.T @ j)
    jt = jt.toarray() if hasattr(jt, 'toarray') else jt
    cov = np.linalg.pinv(jt)
    chi2 = float(np.sum(sol.fun ** 2))
    dof = len(sol.fun) - len(sol.x)
    cov *= chi2 / dof
    g = sol.x[n_head:n_par]
    gstd = np.sqrt(np.diag(cov)[n_head:n_par])
    dist = []
    for k in groups:
        d = []
        for i, v in enumerate(views):
            if gid[i] == k:
                r = cv2.Rodrigues(sol.x[n_par + 6 * i:n_par + 6 * i + 3])[0]
                d.append(float(np.linalg.norm(-r.T @ sol.x[n_par + 6 * i + 3:n_par + 6 * i + 6])))
        dist.append(float(np.mean(d)))
    rows = [dict(group=k, level=int(level[gid.index(k)]), n_views=gid.count(k), g_percent=float(100 * g[i]), std_percent=float(100 * gstd[i]), mean_distance_mm=dist[i])
            for i, k in enumerate(groups)]
    z = g / gstd
    chi_g = float(np.sum(z ** 2))
    corr = float(np.corrcoef(g, dist)[0, 1])
    delta = (base_chi2 - chi2) / (base_chi2 / (len(base.fun) - len(base.x)))
    out = dict(groups=rows, chi2_of_factors=chi_g, n_factors=len(groups) - 1, sd_of_factors_percent=float(100 * g.std(ddof=1)), mean_formal_std_percent=float(100 * gstd.mean()),
               cost_drop_in_s2_units=float(delta), corr_with_distance=corr, base_chi2=base_chi2, chi2=chi2,
               head_std_fx0_percent=float(100 * np.sqrt(cov[0, 0]) / sol.x[0]))
    (a.out / 'group_focal_scatter.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    L = ['# Per-group focal factors (tied fit, shared distortion and principal point)', '',
         f"scatter of the factors {out['sd_of_factors_percent']:.2f} % against a mean formal std {out['mean_formal_std_percent']:.2f} %; chi2 of the factors about zero {chi_g:.1f} for {out['n_factors']} dof; "
         f"fit cost drop against no factors {delta:.1f} (in units of the residual scale s^2, ~chi2 with {out['n_factors']} dof); correlation with camera distance {corr:+.2f}.", '',
         '| group | level | views | g % | std % | mean camera distance mm |', '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        L.append(f"| {r['group']} | {r['level']} | {r['n_views']} | {r['g_percent']:+.2f} | {r['std_percent']:.2f} | {r['mean_distance_mm']:.0f} |")
    (a.out / 'group_focal_scatter.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
