"""B2 locked product v2: the two digital-zoom levels with tied focal length (`tie_f_r2` of b2_zoom_tied_fit.py), poses re-estimated under it.

v1 (the locked product of the B1/B2 PR) fitted the zoom levels 1.1667 and 1.2068 separately and selected radial2 for the first and pinhole for the second,
which put the fx ratio at 1.0401 against the physical 1.2068 / 1.1667 = 1.0344 (+0.55 %).  v2 ties fx and fy of the two levels by that ratio and uses radial2 for
both (distortion and principal point separate): one lens, one focal length; the first level hardly moves (4732.4 -> 4732.3 px), the second goes from 4922.1 to 4895.0 px.

Output (`<out>/rigid/`, the layout of the v1 files so that the downstream scripts read it unchanged):
    locked_intrinsics.json   per zoom: K, distortion, parameter_std (marginals of the joint covariance), rms, groups, the tie
    locked_extrinsics.json   per group and view: pose under the fixed intrinsics, pose_cov, camera_height_std_mm (pose only), camera_height_total_std_mm
                             (with the intrinsics' covariance propagated by finite differences, as in v1 but with the tied covariance)
    pooled.json              per zoom: the fit with parameter_names / parameter_cov (b2_ground_height_mc.py reads it)
    zoom_check.json          the ratio is tied, so the check is trivially met; the untied same-model ratio of v1 is kept for the record
    compare_v1_v2.md         intrinsics, camera centre and height changes against the v1 files
and `<out>/VERSION.json`.

    python scripts/b2_lock_tied.py --detections <b1 dir> --manifest <manifest.json> --v1 <v1 rigid dir> --out <dir> [--code-commit <sha>]

Needs opencv-python-headless 4.10.0.84.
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
from b2_locked_calibration import locked_extrinsics, pooled_sets, prepare, tagged  # noqa: E402
from b2_zoom_tied_fit import Layout, covariance, fit_joint, initial_poses, summarise  # noqa: E402
from calibrate_new_board_batch import LANDSCAPE_SIZE  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv  # noqa: E402

cv2.setNumThreads(1)
VARIANT = 'tie_f_r2'
NAMES = ['fx', 'fy', 'cx', 'cy', 'k1', 'k2']


def level_params(lay, head, lev):
    k, dist = lay.intrinsics(head)[lev]
    return np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2], dist[0], dist[1]])


def level_fit(lay, head, head_cov, lev, rms, n_views):
    """The fit dict of one zoom level (what locked_extrinsics / b2_ground_height_mc read): marginal covariance of (fx, fy, cx, cy, k1, k2)."""
    theta = level_params(lay, head, lev)
    jac = np.zeros((len(NAMES), len(head)))
    for j in range(len(head)):
        step = max(abs(head[j]) * 1e-6, 1e-8)
        hp, hm = head.copy(), head.copy()
        hp[j] += step
        hm[j] -= step
        jac[:, j] = (level_params(lay, hp, lev) - level_params(lay, hm, lev)) / (2 * step)
    cov = jac @ head_cov @ jac.T
    k, dist = lay.intrinsics(head)[lev]
    return dict(model='radial2', K=k.tolist(), distortion=dist.tolist(), fx=float(theta[0]), fy=float(theta[1]), cx=float(theta[2]), cy=float(theta[3]),
                parameter_names=NAMES, parameter_cov=cov.tolist(), parameter_std=dict(zip(NAMES, np.sqrt(np.maximum(np.diag(cov), 0)).tolist())),
                rms_px=rms, n_views=n_views, block_offsets=None)


def default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detections', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--v1', type=Path, required=True, help='rigid/ directory of the v1 locked product (locked_intrinsics.json, locked_extrinsics.json)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--code-commit', default=None)
    a = ap.parse_args()
    check_opencv(strict=True)
    out = a.out / 'rigid'
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(a.manifest.read_text(encoding='utf-8'))
    prep = prepare(a.detections, manifest)
    pools = pooled_sets(prep)
    zooms = sorted(pools)
    assert len(zooms) == 2, zooms
    v1_int = json.loads((a.v1 / 'locked_intrinsics.json').read_text(encoding='utf-8'))
    v1_ext = json.loads((a.v1 / 'locked_extrinsics.json').read_text(encoding='utf-8'))
    ratio = zooms[1][0] / zooms[0][0]
    views, level, gid = [], [], []
    for lev, z in enumerate(zooms):
        for g in pools[z]:
            vs = cal.views_from_observations(tagged(prep, [g]))
            views += vs
            level += [lev] * len(vs)
            gid += [g] * len(vs)
    lay = Layout(VARIANT, ratio)
    locked = [v1_int[str(z)] for z in zooms]
    sol = fit_joint(lay, views, level, lay.initial_head(*locked), initial_poses(views, level, locked), cal.DEFAULT_SIGMA_PX)
    cov, chi2, dof = covariance(sol, lay.n_head)
    summ = summarise(lay, sol, views, level, cov, chi2, dof)
    head, head_cov = sol.x[:lay.n_head], cov[:lay.n_head, :lay.n_head]
    print('fx', [round(f, 1) for f in summ['fx']], 'rel std %', [round(100 * s, 3) for s in summ['fx_rel_std']], 'ratio', round(summ['ratio'], 5), 'rms', summ['rms_px'],
          'chi2', round(chi2, 1), 'dof', dof, 'converged', summ['converged'], flush=True)

    fits = {z: level_fit(lay, head, head_cov, lev, summ['rms_px'][lev], level.count(lev)) for lev, z in enumerate(zooms)}
    intr, pooled = {}, {}
    for lev, z in enumerate(zooms):
        f = fits[z]
        tie = dict(variant=VARIANT, zoom_ratio=ratio, fx0=float(head[lay.names.index('fx0')]), fx0_rel_std=float(np.sqrt(head_cov[0, 0]) / head[0]), chi2=chi2, dof=dof,
                   joint_views=len(views), converged=summ['converged'], level=lev)
        intr[str(z)] = dict(zoom=list(z), size_wh=list(LANDSCAPE_SIZE), model='radial2', K=f['K'], distortion_k1_k2_p1_p2=f['distortion'][:4], block_offsets=None,
                            parameter_std=f['parameter_std'], rms_px=f['rms_px'], n_views=f['n_views'], groups=pools[z], selection_status='zoom_tied', tie=tie,
                            v1=dict(model=v1_int[str(z)]['model'], fx=v1_int[str(z)]['K'][0][0], fy=v1_int[str(z)]['K'][1][1]))
        pooled[str(z)] = dict(groups=pools[z], n_views=f['n_views'], selected='radial2', status='zoom_tied', fit=f, tie=tie)

    ext = {}
    for g, e in prep.items():
        if e['zoom'] not in fits:
            continue
        loc = locked_extrinsics(prep, g, fits[e['zoom']])
        ext[g] = dict(role=e['role'], zoom=list(e['zoom']), model='radial2', skipped_views=loc['skipped_views'], portrait_hypothesis=e['hypothesis'],
                      views=[{k: v for k, v in view.items() if k != 'height_gradient'} for view in loc['views']])
        print(g, len(loc['views']), 'views', flush=True)
    zc = dict(expected_ratio=ratio, tied=True, ratio=float(summ['ratio']), v1_selected_ratio=v1_int[str(zooms[1])]['K'][0][0] / v1_int[str(zooms[0])]['K'][0][0],
              v1_deviation=v1_int[str(zooms[1])]['K'][0][0] / v1_int[str(zooms[0])]['K'][0][0] / ratio - 1.0)
    for name, obj in (('locked_intrinsics', intr), ('locked_extrinsics', ext), ('pooled', pooled), ('zoom_check', zc)):
        (out / f'{name}.json').write_text(json.dumps(obj, indent=1, default=default), encoding='utf-8')
    (a.out / 'VERSION.json').write_text(json.dumps(dict(
        version=2, supersedes=1, product='B1/B2 locked calibration (rigid board)', change='the two zoom levels with tied fx, fy (ratio %.4f) and radial2 for both levels' % ratio,
        code_commit=a.code_commit, opencv='4.10.0.84'), indent=1), encoding='utf-8')

    # comparison with v1
    L = ['# B2 locked product v2 against v1', '', 'tie_f_r2: fx, fy tied by the zoom ratio %.4f, radial2 for both levels, chi2 %.0f / dof %d.' % (ratio, chi2, dof), '',
         '| zoom | model v1 -> v2 | fx v1 | fx v2 | change % | fx rel. std v1 -> v2 % | cx v2 | cy v2 | k1 v2 | k2 v2 |', '|---|---|---:|---:|---:|---|---:|---:|---:|---:|']
    for z in zooms:
        v1, f = v1_int[str(z)], fits[z]
        L.append('| %s | %s -> radial2 | %.1f | %.1f | %+.2f | %.3f -> %.3f | %.1f | %.1f | %.4f | %.4f |' % (
            z, v1['model'], v1['K'][0][0], f['fx'], 100 * (f['fx'] / v1['K'][0][0] - 1), 100 * v1['parameter_std']['fx'] / v1['K'][0][0], 100 * f['parameter_std']['fx'] / f['fx'],
            f['cx'], f['cy'], f['distortion'][0], f['distortion'][1]))
    rows = []
    for g, e in ext.items():
        o = v1_ext.get(g)
        if not o:
            continue
        for v in e['views']:
            w = next((x for x in o['views'] if x['view'] == v['view']), None)
            if w is None:
                continue
            rows.append((tuple(e['zoom']), g, v['view'], float(np.linalg.norm(np.array(v['camera_center_mm']) - np.array(w['camera_center_mm']))),
                         v['camera_height_mm'] - w['camera_height_mm'], v['camera_height_total_std_mm'], w['camera_height_total_std_mm'], v['rms_px'] - w['rms_px']))
    L += ['', '## Poses: change of the camera centre and of the height above the board (v2 - v1)', '', '| zoom | views | centre shift median / max (mm) | height change median (mm) | height total std v1 -> v2 median (mm) | RMS change median (px) |', '|---|---:|---|---:|---|---:|']
    for z in zooms:
        r = [x for x in rows if x[0] == z]
        L.append('| %s | %d | %.2f / %.2f | %+.2f | %.2f -> %.2f | %+.3f |' % (z, len(r), np.median([x[3] for x in r]), max(x[3] for x in r), np.median([x[4] for x in r]),
                                                                        np.median([x[6] for x in r]), np.median([x[5] for x in r]), np.median([x[7] for x in r])))
    L += ['', 'Per group (views of the group: centre shift mm / height change mm / total height std v2 mm):', '']
    for g in ext:
        r = [x for x in rows if x[1] == g]
        if r:
            L.append('* %s (%s): ' % (g, ext[g]['zoom'][0]) + '; '.join('%s %.1f / %+.1f / %.2f' % (x[2], x[3], x[4], x[5]) for x in r))
    (a.out / 'compare_v1_v2.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[:12]))


if __name__ == '__main__':
    main()
