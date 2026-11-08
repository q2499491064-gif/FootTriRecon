"""How much would extra paper-only photos (several angles, same phone, same zoom) lower the focal-length uncertainty of the merged calibration?

Linearised (Gauss-Newton / Fisher) analysis around the real tied fit (b2_zoom_tied_fit.py, variant tie_f_r2): the precision matrix of the head
parameters (fx0, fy0, principal points, k1, k2 of both levels) of the real 37 views is the inverse of the head block of the fit covariance
(already scaled by the real residual scale s^2 = chi2 / dof); a synthetic view adds (J_h' W J_h - J_h' W J_p (J_p' W J_p)^-1 J_p' W J_h) / s^2 with the
nominal landmark weights W, the pose parameters of the view marginalised.  Synthetic views are the board seen from a random camera (distance, tilt,
azimuth, roll about the optical axis), landmark set and kinds of a real view, landmarks outside the image dropped.

Scenarios:
  pooled   : the real pool + E extra views at zoom 1.1667 (E = captures x views per capture) -> std of fx0 (relative) and of the FL focal term;
  single   : one capture alone, its own 3 views (real poses) + n extra views, only fx, fy, cx, cy free (distortion fixed at the pooled values).
Optimistic in one respect (all landmarks of a complete view are assumed detected) and blind to model error (the formal std is smaller than
the out-of-fold dispersion of the real data), so the numbers are a relative comparison, not a promise.

    python scripts/b2_extra_photo_sim.py --detections <b1 dir> --manifest <manifest.json> --locked <rigid/locked_intrinsics.json> --out <dir> [--draws 30]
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import b2_zoom_tied_fit as zt  # noqa: E402
from b2_locked_calibration import prepare, pooled_sets, tagged  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv  # noqa: E402

W, H = zt.LANDSCAPE_SIZE
BOARD_CENTRE = np.array([105.0, 148.5, 0.0])
FL_PER_REL_FOCAL = 2.10            # mm of FL sigma per 1 % relative focal sigma (B4 sigma table: 1.05 mm at 0.5 %, 2.11 mm at 1 %)


def look_at_pose(centre, target, roll):
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    R = np.array([x, y, z])
    return cv2.Rodrigues(R)[0].ravel(), -R @ centre


def random_view(rng, template, intr, tilt=(20.0, 55.0), dist=(250.0, 450.0), min_visible=0.8):
    """One synthetic view (board seen from a random camera): returns (view, pose) or None if too few landmarks are in the frame."""
    for _ in range(50):
        d = rng.uniform(*dist)
        th = np.radians(rng.uniform(*tilt))
        ph = rng.uniform(0, 2 * np.pi)
        target = BOARD_CENTRE + np.array([rng.uniform(-20, 20), rng.uniform(-20, 20), 0.0])
        centre = BOARD_CENTRE + d * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
        roll = np.radians(rng.choice([0.0, 90.0, 180.0, 270.0]) + rng.uniform(-15, 15))
        rvec, tvec = look_at_pose(centre, target, roll)
        k, dist5 = intr
        proj = cv2.projectPoints(template.obj, rvec, tvec, k, dist5)[0].reshape(-1, 2)
        z = (cv2.Rodrigues(rvec)[0] @ template.obj.T).T[:, 2] + tvec[2]
        inside = (proj[:, 0] > 20) & (proj[:, 0] < W - 20) & (proj[:, 1] > 20) & (proj[:, 1] < H - 20) & (z > 1)
        if inside.mean() >= min_visible:
            v = cal._View('syn', template.obj[inside, :2], proj[inside], template.kind[inside])
            return v, (rvec, tvec)
    return None


def view_information(view, pose, head_fun, head, weights, free):
    """Precision of the head parameters ``free`` (indices) from one view with its 6 pose parameters marginalised (nominal weights)."""
    def res(h, p):
        k, dist = head_fun(h)
        proj = cv2.projectPoints(view.obj, p[:3], p[3:], k, dist)[0].reshape(-1, 2)
        return ((proj - view.img) * weights[:, None]).ravel()

    p0 = np.concatenate(pose)
    Jh = np.zeros((2 * len(view.obj), len(free)))
    for j, idx in enumerate(free):
        step = max(abs(head[idx]) * 1e-6, 1e-8)
        hp, hm = head.copy(), head.copy()
        hp[idx] += step
        hm[idx] -= step
        Jh[:, j] = (res(hp, p0) - res(hm, p0)) / (2 * step)
    Jp = np.zeros((2 * len(view.obj), 6))
    for j in range(6):
        step = 1e-6 * max(1.0, abs(p0[j]))
        pp, pm = p0.copy(), p0.copy()
        pp[j] += step
        pm[j] -= step
        Jp[:, j] = (res(head, pp) - res(head, pm)) / (2 * step)
    A = Jh.T @ Jh
    B = Jh.T @ Jp
    C = Jp.T @ Jp
    return A - B @ np.linalg.solve(C, B.T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detections', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--locked', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--draws', type=int, default=30)
    ap.add_argument('--seed', type=int, default=11)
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
    lay = zt.Layout('tie_f_r2', ratio)
    sigma = cal.DEFAULT_SIGMA_PX
    sol = zt.fit_joint(lay, views, level, lay.initial_head(*locked), zt.initial_poses(views, level, locked), sigma)
    cov, chi2, dof = zt.covariance(sol, lay.n_head)
    s2 = chi2 / dof
    head = sol.x[:lay.n_head].copy()
    cov_h = cov[:lay.n_head, :lay.n_head]
    prec_base = np.linalg.inv(cov_h)                        # real-noise units
    names = lay.names
    i_f0 = names.index('fx0')

    def rel_std_fx(prec):
        c = np.linalg.inv(prec)
        return float(np.sqrt(c[i_f0, i_f0]) / head[i_f0])

    base = rel_std_fx(prec_base)
    print(f'baseline pooled (tie_f_r2): fx0 rel std {100 * base:.3f} %, s2 = {s2:.1f}, views {len(views)}', flush=True)
    template = max(views, key=lambda v: len(v.obj))
    print('template landmarks', len(template.obj), flush=True)

    def head_fun_factory(free_idx, base_head):
        def f(h):
            full = base_head.copy()
            full[free_idx] = h
            return lay.intrinsics(full)[0]
        return f

    rng = np.random.default_rng(a.seed)
    intr0 = lay.intrinsics(head)[0]
    w_tpl = np.where(template.kind == 'saddle', 1.0 / sigma['saddle'], 1.0 / sigma['marker_corner'])
    all_idx = np.arange(lay.n_head)

    def head_fun(h):
        return lay.intrinsics(h)[0]

    def info_of(view, pose):
        w = np.where(view.kind == 'saddle', 1.0 / sigma['saddle'], 1.0 / sigma['marker_corner'])
        return view_information(view, pose, head_fun, head, w, all_idx)

    # pooled scenarios
    out = dict(baseline=dict(views=len(views), fx_rel_std=base, fl_focal_term_mm=FL_PER_REL_FOCAL * 100 * base), pooled=[], single=[], assumptions=dict(
        s2=float(s2), template_landmarks=int(len(template.obj)), tilt_deg=[20, 55], distance_mm=[250, 450], fl_mm_per_percent_focal=FL_PER_REL_FOCAL))
    for E in (5, 10, 20, 50, 100, 200):
        stds = []
        for _ in range(a.draws):
            prec = prec_base.copy()
            n = 0
            while n < E:
                rv = random_view(rng, template, intr0)
                if rv is None:
                    continue
                prec += info_of(*rv) / s2
                n += 1
            stds.append(rel_std_fx(prec))
        med = float(np.median(stds))
        out['pooled'].append(dict(extra_views=E, fx_rel_std_median=med, fx_rel_std_min=float(np.min(stds)), fx_rel_std_max=float(np.max(stds)),
                                  fl_focal_term_mm=FL_PER_REL_FOCAL * 100 * med))
        print(f'pooled + {E} extra views: fx rel std {100 * med:.3f} % (draws {100 * np.min(stds):.3f}..{100 * np.max(stds):.3f}), FL focal term {FL_PER_REL_FOCAL * 100 * med:.2f} mm', flush=True)
    # single capture: its own 3 real views (first complete group of level 0), fx, fy, cx, cy free, distortion at the pooled values
    free = [names.index(n) for n in ('fx0', 'fy0', 'cx_a', 'cy_a')]
    g0 = next(g for g in dict.fromkeys(gid) if level[gid.index(g)] == 0 and gid.count(g) == 3)
    own = [(views[i], (sol.x[lay.n_head + 6 * i:lay.n_head + 6 * i + 3], sol.x[lay.n_head + 6 * i + 3:lay.n_head + 6 * i + 6])) for i in range(len(views)) if gid[i] == g0]

    def info_free(view, pose):
        w = np.where(view.kind == 'saddle', 1.0 / sigma['saddle'], 1.0 / sigma['marker_corner'])
        return view_information(view, pose, head_fun, head, w, free)

    prec_own = sum(info_free(v, p) for v, p in own) / s2

    def rel_free(prec):
        c = np.linalg.inv(prec)
        return float(np.sqrt(c[0, 0]) / head[i_f0])

    # the 3 views alone with fx, fy, cx, cy free are weakly determined: report, with and without a weak prior on the principal point (25 px)
    pp_prior = np.diag([0, 0, 1 / 25.0 ** 2, 1 / 25.0 ** 2])
    for label, prior in (('free principal point', 0.0), ('principal point prior 25 px', 1.0)):
        for n in (0, 5, 10):
            stds = []
            for _ in range(a.draws if n else 1):
                prec = prec_own + prior * pp_prior
                m = 0
                while m < n:
                    rv = random_view(rng, template, intr0)
                    if rv is None:
                        continue
                    prec = prec + info_free(*rv) / s2
                    m += 1
                try:
                    stds.append(rel_free(prec))
                except np.linalg.LinAlgError:
                    stds.append(float('inf'))
            med = float(np.median(stds))
            out['single'].append(dict(case=label, own_views=len(own), extra_views=n, fx_rel_std_median=med, fl_focal_term_mm=FL_PER_REL_FOCAL * 100 * med))
            print(f'single capture ({label}), own {len(own)} views + {n} extra: fx rel std {100 * med:.3f} %, FL focal term {FL_PER_REL_FOCAL * 100 * med:.2f} mm', flush=True)
    (a.out / 'extra_photo_sim.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
