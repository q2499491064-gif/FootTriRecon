"""Effect of a focal-length (fx) error on the reconstructed foot sizes, on the C4 synthetic samples.

Per sample the three cameras (K, distortion, pose) and the placed foot mesh are known. A reconstruction made with a
wrong focal length is simulated the way the real pipeline would meet it:

1. K' = K with fx and fy scaled by (1 + delta) (square pixels; principal point and distortion kept);
2. the board pose of every view is re-estimated from the detected board corners (``uv_obs`` of the sample) with K'
   (PnP, then Levenberg-Marquardt), so the board plane keeps its millimetre scale and only the depth structure changes;
3. every mesh vertex is triangulated from its three exact pixel projections (true cameras) with the K', pose' cameras
   (least squares on the normalised image coordinates). This is an ideal three-view reconstruction with perfect
   correspondences, so the displacement of the surface is the effect of the camera error alone;
4. sizes are measured on the displaced mesh with ``measurement.foot_measure.measure_foot`` (spec v2.4); the effect of
   the focal-length error is size(delta) - size(0), the control size(0) carries the pose noise of step 2.

A second reconstruction is run on a subset (``--hull``): the visual hull of the three silhouettes (foot and leg masks of
the sample, signed-distance field intersected over the views, marching cubes at 1 mm, cut at the floor and at z = 100 mm)
with the same K', pose' cameras. Silhouette rays of different views do not meet at the same surface point, so the
hull answers what a contour-driven reconstruction does with inconsistent rays (shrinking), which the point
triangulation cannot show. The effect is again size(delta) - size(0) of the hull with the same pipeline.

    python scripts/b2_fx_sensitivity.py --samples <c4 shard dirs...> --out <dir> [--per-foot 2] [--jobs 4] [--hull-per-foot 1]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from measurement.foot_measure import measure_foot  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
DELTAS = (-0.02, -0.01, 0.0, 0.01, 0.02)
QUANTITIES = ('FL', 'FW', 'BW', 'BG', 'IG', 'IH', 'HW', 'IG_GB')


def load_sample(directory):
    d = Path(directory)
    cams = json.loads((d / 'cameras.json').read_text())
    corners = json.loads((d / 'corners.json').read_text())
    meta = json.loads((d / 'meta.json').read_text())
    mesh = np.load(d / 'foot_mm.npz')
    return cams, corners, meta, mesh['V'].astype(float), mesh['F'].astype(int)


def true_camera(cam):
    return (np.array(cam['K'], float), np.array(cam['dist'], float),
            np.array(cam['R'], float), np.array(cam['t'], float))


def estimate_pose(cam, corner_list, k_est):
    """Board pose from the detected board corners with intrinsics ``k_est`` (true distortion). Returns R, t, rms_px."""
    pts = [c for c in corner_list if c['detected']]
    obj = np.array([c['world'] for c in pts], float)
    img = np.array([c['uv_obs'] for c in pts], float)
    dist = np.array(cam['dist'], float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, k_est, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError('PnP failed')
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, k_est, dist, rvec, tvec)
    proj = cv2.projectPoints(obj, rvec, tvec, k_est, dist)[0].reshape(-1, 2)
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))


def triangulate(points, true_cams, est_cams, iterations=4):
    """Least-squares point for every row of ``points`` seen by the estimated cameras at the true pixel positions."""
    n = len(points)
    obs, poses = [], []
    for (k, dist, r, t), (k_est, dist_est, r_est, t_est) in zip(true_cams, est_cams):
        rvec = cv2.Rodrigues(r)[0]
        uv = cv2.projectPoints(points, rvec, t, k, dist)[0].reshape(-1, 1, 2)
        obs.append(cv2.undistortPoints(uv, k_est, dist_est).reshape(-1, 2))  # normalised under the wrong K'
        poses.append((r_est, t_est))
    a = np.zeros((n, 2 * len(poses), 4))
    for i, ((r, t), x) in enumerate(zip(poses, obs)):
        p = np.hstack((r, t[:, None]))
        a[:, 2 * i] = x[:, 0:1] * p[2] - p[0]
        a[:, 2 * i + 1] = x[:, 1:2] * p[2] - p[1]
    xh = np.linalg.svd(a, full_matrices=False)[2][:, -1]
    x = xh[:, :3] / xh[:, 3:4]
    for _ in range(iterations):
        jtj = np.zeros((n, 3, 3))
        jtr = np.zeros((n, 3))
        for (r, t), o in zip(poses, obs):
            xc = x @ r.T + t
            z = xc[:, 2]
            res = xc[:, :2] / z[:, None] - o
            j = (r[:2][None, :, :] - (xc[:, :2] / z[:, None])[:, :, None] * r[2][None, None, :]) / z[:, None, None]
            jtj += np.einsum('nki,nkj->nij', j, j)
            jtr += np.einsum('nki,nk->ni', j, res)
        x = x - np.linalg.solve(jtj + 1e-12 * np.eye(3), jtr[:, :, None])[:, :, 0]
    return x


def run_sample(args):
    directory, deltas = args
    cams, corners, meta, v, f = load_sample(directory)
    true_cams = [true_camera(cams[view]) for view in VIEWS]
    foot = meta['footedness']
    out = dict(name=Path(directory).name, scan_id=meta['scan_id'], variant=meta['variant'], footedness=foot, rows={})
    truth = measure_foot(v, f, footedness=foot)
    out['truth'] = {q: truth.get(q) for q in QUANTITIES}
    out['truth']['z_c'] = truth['qc']['floor_offset']
    out['truth']['flags'] = truth['qc']['flags']
    for delta in deltas:
        est_cams, rms, dz = [], [], []
        for view, (k, dist, r, t) in zip(VIEWS, true_cams):
            k_est = k.copy()
            k_est[0, 0] *= 1.0 + delta
            k_est[1, 1] *= 1.0 + delta
            r_est, t_est, e = estimate_pose(cams[view], corners[view], k_est)
            est_cams.append((k_est, dist, r_est, t_est))
            rms.append(e)
            dz.append(t_est[2] / t[2] - 1.0)           # relative change of the board-plane distance along the axis
        v_est = triangulate(v, true_cams, est_cams)
        m = measure_foot(v_est, f, footedness=foot)
        row = {q: m.get(q) for q in QUANTITIES}
        row['z_c'] = m['qc']['floor_offset']
        row['flags'] = m['qc']['flags']
        row['corner_rms_px'] = rms
        row['distance_change'] = dz
        row['vertex_shift_mm'] = dict(mean=float(np.linalg.norm(v_est - v, axis=1).mean()),
                                      max=float(np.linalg.norm(v_est - v, axis=1).max()),
                                      dz_mean=float((v_est[:, 2] - v[:, 2]).mean()))
        out['rows'][f'{delta:+.3f}'] = row
    return out


def run_refit_sample(args):
    """fx locked at the wrong value, but principal point and k1 re-estimated jointly from the three views (what a
    badly conditioned calibration does: the other parameters move to compensate)."""
    directory, deltas = args
    cams, corners, meta, v, f = load_sample(directory)
    true_cams = [true_camera(cams[view]) for view in VIEWS]
    foot = meta['footedness']
    size_wh = tuple(cams['top']['image_size'])
    observations = [dict(view=view, points=[dict(board_mm=c['world'][:2], image_px=c['uv_obs'],
                                                 kind='saddle' if c['type'] == 'saddle' else 'marker_corner')
                                            for c in corners[view] if c['detected']]) for view in VIEWS]
    truth = measure_foot(v, f, footedness=foot)
    out = dict(name=Path(directory).name, scan_id=meta['scan_id'], variant=meta['variant'], footedness=foot, rows={},
               truth={q: truth.get(q) for q in QUANTITIES})
    out['truth']['z_c'] = truth['qc']['floor_offset']
    fx_true = true_cams[0][0][0, 0]
    try:
        out['rows'] = refit_rows(observations, size_wh, true_cams, cams, v, f, foot, fx_true, deltas, out['truth'])
    except Exception as exc:      # a diverged fit or a broken reconstruction: the sample is reported as dropped
        out['failed'] = f'{type(exc).__name__}: {exc}'
    return out


def refit_rows(observations, size_wh, true_cams, cams, v, f, foot, fx_true, deltas, truth):
    from reconstruction.marked_a4_v2.calibrate import calibrate
    rows = {}
    for delta in deltas:
        fit = calibrate(observations, size_wh, model='radial1', fix_aspect=True, fix_principal=False, heldout=False,
                        fx_prior=(fx_true * (1.0 + delta), 1e-5))
        k_est = np.array(fit['K'])
        dist_est = np.array(fit['distortion'])
        est_cams = []
        for pv in fit['per_view']:
            rot = cv2.Rodrigues(np.array(pv['rvec']))[0]
            est_cams.append((k_est, dist_est, rot, np.array(pv['tvec_mm'])))
        v_est = triangulate(v, true_cams, est_cams)
        m = measure_foot(v_est, f, footedness=foot)
        row = {q: m.get(q) for q in QUANTITIES}
        row['z_c'] = m['qc']['floor_offset']
        row['flags'] = m['qc']['flags']
        row['corner_rms_px'] = [pv['rms_px'] for pv in fit['per_view']]
        row['distance_change'] = [pv['distance_mm'] / float(np.linalg.norm(t)) - 1.0 for pv, (_, _, _, t) in zip(fit['per_view'], true_cams)]
        row['cx_cy_k1'] = [float(fit['cx'] - true_cams[0][0][0, 2]), float(fit['cy'] - true_cams[0][0][1, 2]),
                           float(fit['distortion'][0] - true_cams[0][1][0])]
        row['vertex_shift_mm'] = dict(mean=float(np.linalg.norm(v_est - v, axis=1).mean()),
                                      max=float(np.linalg.norm(v_est - v, axis=1).max()),
                                      dz_mean=float((v_est[:, 2] - v[:, 2]).mean()))
        rows[f'{delta:+.3f}'] = row
    return rows


def _signed_distance_px(mask):
    inside = (mask > 0).astype(np.uint8)
    d_in = cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_out = cv2.distanceTransform(1 - inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (d_in - d_out).astype(np.float32)


def hull_mesh(sdfs, cams, bounds, step=1.0, z_top=100.0):
    """Visual hull of signed-distance silhouettes as a triangle mesh (mm); cameras = list of (K, dist, R, t)."""
    from skimage.measure import marching_cubes
    (x0, x1), (y0, y1) = bounds
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    zs = np.arange(-step, z_top + step + 1e-9, step)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    phi = np.full(len(pts), np.inf)
    for sdf, (k, dist, r, t) in zip(sdfs, cams):
        h, w = sdf.shape
        uv = cv2.projectPoints(pts, cv2.Rodrigues(r)[0], t, k, dist)[0].reshape(-1, 2)
        depth = (pts @ r.T + t)[:, 2]
        u32, v32 = uv[:, 0].astype(np.float32), uv[:, 1].astype(np.float32)
        val = np.empty(len(pts), np.float32)
        for i in range(0, len(pts), 16384):                                 # cv2.remap needs both sides < 32767
            sl = slice(i, i + 16384)
            val[sl] = cv2.remap(sdf, u32[sl].reshape(1, -1), v32[sl].reshape(1, -1), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=-1000.0).ravel()
        val = np.where(depth > 1.0, val * depth / k[0, 0], -1000.0)          # pixels -> millimetres at the point
        phi = np.minimum(phi, val)
    phi = phi.reshape(gx.shape)
    phi[:, :, 0] = -1.0                          # below the floor
    phi[:, :, -1] = -1.0                         # cut at z_top
    phi[0], phi[-1], phi[:, 0], phi[:, -1] = -1.0, -1.0, -1.0, -1.0
    verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=(step, step, step), gradient_direction='descent')
    return verts + np.array([x0, y0, -step]), faces


def run_hull_sample(args):
    directory, deltas = args
    cams, corners, meta, v, f = load_sample(directory)
    d = Path(directory)
    true_cams = [true_camera(cams[view]) for view in VIEWS]
    sdfs = [_signed_distance_px(cv2.imread(str(d / 'views' / f'{view}_mask.png'), cv2.IMREAD_GRAYSCALE)) for view in VIEWS]
    pad = 12.0
    bounds = ((v[:, 0].min() - pad, v[:, 0].max() + pad), (v[:, 1].min() - pad, v[:, 1].max() + pad))
    foot = meta['footedness']
    truth = measure_foot(v, f, footedness=foot)
    out = dict(name=d.name, scan_id=meta['scan_id'], variant=meta['variant'], footedness=foot, rows={},
               truth={q: truth.get(q) for q in QUANTITIES})
    out['truth']['z_c'] = truth['qc']['floor_offset']
    for delta in deltas:
        est_cams = []
        for view, (k, dist, r, t) in zip(VIEWS, true_cams):
            k_est = k.copy()
            k_est[0, 0] *= 1.0 + delta
            k_est[1, 1] *= 1.0 + delta
            r_est, t_est, _ = estimate_pose(cams[view], corners[view], k_est)
            est_cams.append((k_est, dist, r_est, t_est))
        hv, hf = hull_mesh(sdfs, est_cams, bounds)
        m = measure_foot(hv, hf, footedness=foot)
        row = {q: m.get(q) for q in QUANTITIES}
        row['z_c'] = m['qc']['floor_offset']
        row['flags'] = m['qc']['flags']
        row['n_faces'] = int(len(hf))
        out['rows'][f'{delta:+.3f}'] = row
    return out


def pick_samples(shards, per_foot):
    chosen = []
    for shard in shards:
        for item in json.loads((Path(shard) / 'index.json').read_text()):
            tail = int(item['name'].rsplit('_', 1)[1])
            if tail < per_foot:
                chosen.append(Path(shard) / item['name'])
    return chosen


def summarise(results, deltas):
    table = {}
    for delta in deltas:
        key = f'{delta:+.3f}'
        for q in QUANTITIES + ('z_c',):
            vs_control = [r['rows'][key][q] - r['rows']['+0.000'][q] for r in results
                          if r['rows'][key].get(q) is not None and r['rows']['+0.000'].get(q) is not None]
            vs_truth = [r['rows'][key][q] - r['truth'][q] for r in results
                        if r['rows'][key].get(q) is not None and r['truth'].get(q) is not None]
            if not vs_control:
                continue
            a, b = np.array(vs_control), np.array(vs_truth)
            table.setdefault(q, {})[key] = dict(
                n=len(a), median=float(np.median(a)), mean=float(a.mean()), std=float(a.std(ddof=1)),
                p05=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)), max_abs=float(np.abs(a).max()),
                truth_median=float(np.median(b)), truth_max_abs=float(np.abs(b).max()))
    return table


def write_markdown(path, table, deltas, results, title):
    pct = lambda d: f'{d * 100:+.0f}%'  # noqa: E731
    lines = [f'### {title}', '', f'样本 {len(results)} 个（{len({r["scan_id"] for r in results})} 只脚）。表内是 size(δ) − size(0)，单位 mm，'
             '格式：中位（5% 到 95% 分位），最大绝对值。', '', '| 量 | ' + ' | '.join(pct(d) for d in deltas if d != 0) + ' |',
             '|---|' + '---:|' * (len(deltas) - 1)]
    for q in QUANTITIES + ('z_c',):
        if q not in table:
            continue
        cells = []
        for d in deltas:
            if d == 0:
                continue
            c = table[q][f'{d:+.3f}']
            cells.append(f"{c['median']:+.2f}（{c['p05']:+.2f} 到 {c['p95']:+.2f}），{c['max_abs']:.2f}")
        lines.append(f'| {q} | ' + ' | '.join(cells) + ' |')
    d0 = [r['rows']['+0.000'] for r in results]
    lines += ['', f"δ=0 对照与真值的差（位姿噪声或重建偏差）：FL 中位 {np.median([a['FL'] - r['truth']['FL'] for a, r in zip(d0, results)]):+.3f} mm，"
              f"FW 中位 {np.median([a['FW'] - r['truth']['FW'] for a, r in zip(d0, results)]):+.3f} mm。"]
    if 'corner_rms_px' in d0[0]:
        for delta in deltas:
            if delta == 0:
                continue
            rows = [r['rows'][f'{delta:+.3f}'] for r in results]
            rms = np.array([x['corner_rms_px'] for x in rows])
            dist = np.array([x['distance_change'] for x in rows])
            lines.append(f'- δ={pct(delta)}：角点重投影 RMS 中位 {np.median(rms):.2f} px（δ=0 时 {np.median([x["corner_rms_px"] for x in d0]):.2f}），'
                         f'板面到相机距离变化中位 {np.median(dist) * 100:+.2f}%，三角化后表面点位移均值中位 '
                         f'{np.median([x["vertex_shift_mm"]["mean"] for x in rows]):.2f} mm。')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', nargs='+', type=Path, required=True, help='C4 shard directories')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-foot', type=int, default=2, help='samples per (scan, orig|mirror) for the triangulation')
    parser.add_argument('--hull-per-foot', type=int, default=1, help='samples per scan (orig only) for the visual hull; 0 = skip')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--refit', action='store_true', help='also run the locked-fx joint refit variant')
    parser.add_argument('--skip-triangulation', action='store_true')
    parser.add_argument('--deltas', nargs='*', type=float, default=list(DELTAS))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must not exist')
    args.out.mkdir(parents=True)
    deltas = sorted(set(args.deltas) | {0.0})
    runs = [] if args.skip_triangulation else [('triangulation', run_sample, pick_samples(args.samples, args.per_foot),
                                               '点三角化（完美对应点的理想三视图重建）')]
    if args.hull_per_foot:
        runs.append(('hull', run_hull_sample, [d for d in pick_samples(args.samples, args.hull_per_foot) if '_orig_' in d.name],
                     '三视图轮廓的视觉外壳（射线不一致时的收缩）'))
    if args.refit:
        runs.append(('refit', run_refit_sample, pick_samples(args.samples, args.per_foot),
                     '焦距锁在错误值，主点与 k1 由三视图联合重估（其他参数补偿）'))
    for key, func, dirs, title in runs:
        with Pool(args.jobs) as pool:
            results = pool.map(func, [(d, deltas) for d in dirs], chunksize=1)
        dropped = [dict(name=r['name'], reason=r['failed']) for r in results if r.get('failed')]
        results = [r for r in results if not r.get('failed')]
        table = summarise(results, deltas)
        (args.out / f'fx_sensitivity_{key}.json').write_text(json.dumps(dict(deltas=deltas, summary=table, samples=results,
                                                                             dropped=dropped), indent=1))
        write_markdown(args.out / f'fx_sensitivity_{key}.md', table, deltas, results, title)
        print((args.out / f'fx_sensitivity_{key}.md').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
