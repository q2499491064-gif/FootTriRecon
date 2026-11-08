"""What the intrinsic uncertainty of the merged calibration does to the height of a reconstructed point above the paper (B2, CPU).

``camera_height_total_std_mm`` of ``locked_extrinsics.json`` is the std of the *distance of one camera centre from the board plane*
(pose-only part from the PnP covariance + the part propagated from the pooled intrinsics by finite differences). It is not the
uncertainty of where the paper lies relative to a reconstructed foot: the board is seen in every image, so a pose fitted under wrong
intrinsics still puts the board plane where the pixels say, and the intrinsic error moves the cameras along their optical axes, i.e.
it scales the scene. This script measures that directly:

* draw the intrinsics from the covariance of the pooled fit (same draw for every group of a zoom),
* refit the pose of every view of a group under the drawn intrinsics from the same board corners,
* take test points above the paper (heights h = 0 ... 100 mm), project them with the locked calibration ("truth"), back-project those
  pixels with the drawn intrinsics and refitted poses and triangulate the three rays (least squares),
* report the error of the triangulated point per height (z = height above the paper, x / y in the paper plane).

    python scripts/b2_ground_height_mc.py --b2 <derived/b1_b2_locked/rigid> --detections <derived/b1_b2_locked/detections>
        --manifest <manifest.json> --draws 60 --out <dir>
"""
import argparse
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from calibrate_new_board_batch import LANDSCAPE_SIZE, load_group, to_landscape  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402

HEIGHTS = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
OFFSETS = [(dx, dy) for dx in (-60.0, 0.0, 60.0) for dy in (-100.0, 0.0, 100.0)]


def intrinsics_from(names, theta):
    d = dict(zip(names, theta))
    k = np.array([[d['fx'], 0, d['cx']], [0, d['fy'], d['cy']], [0, 0, 1.0]])
    dist = np.zeros(5)
    for i, n in enumerate(('k1', 'k2', 'p1', 'p2')):
        dist[i] = d.get(n, 0.0)
    return k, dist


def triangulate(centres, dirs):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(centres, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.solve(A, b)


def rays_of(pixels, k, dist, rvec, tvec):
    r = cv2.Rodrigues(np.asarray(rvec, float))[0]
    centre = -r.T @ np.asarray(tvec, float)
    n = cv2.undistortPoints(pixels.reshape(-1, 1, 2).astype(np.float64), k, dist).reshape(-1, 2)
    d = (r.T @ np.column_stack((n, np.ones(len(n)))).T).T
    return centre, d / np.linalg.norm(d, axis=1, keepdims=True)


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--b2', required=True)
    ap.add_argument('--detections', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--draws', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--fx-rel-std', type=float, default=None,
                    help='scale the covariance of the pooled intrinsics so that the relative std of fx is this value (default: the formal one; '
                         'the leave-one-diamond-out folds scatter by 0.8 - 1.0 %%)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    b2 = Path(a.b2)
    ext = json.load(open(b2 / 'locked_extrinsics.json'))
    pooled = json.load(open(b2 / 'pooled.json'))
    manifest = json.load(open(a.manifest, encoding='utf-8'))
    groups = {g['group_id']: g for g in manifest['groups']}
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    # one set of intrinsics draws per zoom
    draws = {}
    for zoom, p in pooled.items():
        fit = p['fit']
        names = fit['parameter_names']
        value = dict(fx=fit['fx'], fy=fit['fy'], cx=fit['cx'], cy=fit['cy'], k1=fit['distortion'][0], k2=fit['distortion'][1],
                     p1=fit['distortion'][2], p2=fit['distortion'][3])
        theta = np.array([value[n] for n in names])
        cov = np.array(fit['parameter_cov'])
        if a.fx_rel_std:
            cov = cov * (a.fx_rel_std / (np.sqrt(cov[names.index('fx'), names.index('fx')]) / fit['fx'])) ** 2
        draws[zoom] = (names, theta, rng.multivariate_normal(theta, cov, size=a.draws), fit)
    results = {}
    for gid, e in ext.items():
        if a.groups and gid not in a.groups:
            continue
        if e.get('role') != 'primary' or len(e['views']) < 3:
            continue
        zoom = str(tuple(e['zoom']))
        if zoom not in draws:
            continue
        names, theta0, theta_draws, fit = draws[zoom]
        k0, dist0 = intrinsics_from(names, theta0)
        obs = {o['view']: o for o in load_group(Path(a.detections), groups[gid])}
        views = []
        for v in e['views']:
            o = obs[v['view']]
            if tuple(o['image_size_wh']) != LANDSCAPE_SIZE:
                o = to_landscape(o, e['portrait_hypothesis'])
            if o.get('orientation_ambiguous') or v.get('orientation_ambiguous'):
                o['orientation_ambiguous'] = True
            views.append((v, o))
        centre_xy = np.mean([p_['board_mm'][:2] for _, o in views for p_ in o['points']], axis=0)
        # test points: above the middle of the observed board points
        pts = []
        for dx, dy in OFFSETS:
            for h in HEIGHTS:
                pts.append((centre_xy[0] + dx, centre_xy[1] + dy, -h))
        pts = np.array(pts)
        # "truth" pixels: locked calibration and locked poses
        pix = [cv2.projectPoints(pts, np.array(v['rvec']), np.array(v['tvec_mm']), k0, dist0)[0].reshape(-1, 2) for v, _ in views]
        t0 = time.time()
        err = np.zeros((a.draws, len(pts), 3))
        height_d = np.zeros((a.draws, len(views)))
        for i, th in enumerate(theta_draws):
            k, dist = intrinsics_from(names, th)
            poses = cal.fit_poses_fixed_intrinsics([o for _, o in views], LANDSCAPE_SIZE, k, dist)
            cs, ds = [], []
            for (v, _), pose, px in zip(views, poses, pix):
                c, d = rays_of(px, k, dist, pose['rvec'], pose['tvec_mm'])
                cs.append(c)
                ds.append(d)
            height_d[i] = [p_['camera_height_mm'] for p_ in poses]
            for j in range(len(pts)):
                err[i, j] = triangulate([c for c in cs], [d[j] for d in ds]) - pts[j]
        # pose-only part: the truth poses scatter around the locked ones with the formal pose covariance of each view
        err_pose = np.zeros((a.draws, len(pts), 3))
        for i in range(a.draws):
            cs, ds = [], []
            for (v, _), px0 in zip(views, pix):
                truth = np.array(v['rvec'] + v['tvec_mm']) + rng.multivariate_normal(np.zeros(6), np.array(v['pose_cov']))
                px = cv2.projectPoints(pts, truth[:3], truth[3:], k0, dist0)[0].reshape(-1, 2)
                c, d = rays_of(px, k0, dist0, v['rvec'], v['tvec_mm'])
                cs.append(c)
                ds.append(d)
            for j in range(len(pts)):
                err_pose[i, j] = triangulate(cs, [d[j] for d in ds]) - pts[j]
        sel = lambda arr, h: arr[:, [j for j in range(len(pts)) if pts[j, 2] == -h]]
        results[gid] = dict(zoom=zoom, n_views=len(views), centre_xy=centre_xy.tolist(), seconds=time.time() - t0,
                            camera_height_sd_mm=height_d.std(axis=0, ddof=1).tolist(),
                            camera_height_sd_locked_total=[v['camera_height_total_std_mm'] for v, _ in views],
                            err_z_by_height={str(h): dict(mean=float(-err[:, [j for j in range(len(pts)) if pts[j, 2] == -h], 2].mean()),
                                                          sd=float(err[:, [j for j in range(len(pts)) if pts[j, 2] == -h], 2].std()),
                                                          rms=float(np.sqrt((err[:, [j for j in range(len(pts)) if pts[j, 2] == -h], 2] ** 2).mean())))
                                             for h in HEIGHTS},
                            err_z_pose_only_rms_by_height={str(h): float(np.sqrt((sel(err_pose, h)[..., 2] ** 2).mean())) for h in HEIGHTS},
                            err_xy_rms_by_height={str(h): float(np.sqrt((err[:, [j for j in range(len(pts)) if pts[j, 2] == -h], :2] ** 2).sum(-1).mean()))
                                                  for h in HEIGHTS})
        print(gid, f"{results[gid]['seconds']:.0f}s", {h: round(results[gid]['err_z_by_height'][str(h)]['rms'], 2) for h in HEIGHTS}, flush=True)
    json.dump(results, open(os.path.join(a.out, 'ground_height_mc.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
