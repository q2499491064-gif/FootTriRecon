"""v3 V3-1 input: the standard deviation of B4's heel end point along the B4 axis (sigma_B4,heel), from the same Monte Carlo that gives sigma_FL.

The B4 Monte Carlo of `b4_run_c5.py` is repeated on the v2 path (A2 ends-60 masks, `--sd-mode remap`, `--masks sam`, no edge bias, `--mc 40`, `--fx-rel 0.001903`) with the one change that
`measure_direct` is wrapped at run time (`unittest.mock.patch` of the name used by `direct_measure.uncertainty.monte_carlo`) to record the pternion of every draw: its coordinate along the
nominal B4 axis (heel -> toe), next to FL.  B4's code and the existing records stay as they are.  Run per source of noise like the components of FL (`COMPONENT_PARTS`: focal, pose, plane,
contour, mask, height); the non-shared part of the heel end is the root of the sum of squares of the contour, mask and height components (`direct_measure.calibration.sigma_components`, the
way sigma_FL,nonshared is built), the shared part that of focal, pose, plane (and the analytic block scale, which does not apply to a position in a frame whose origin moves with the board; it is
left out here and reported as 0).  The draws of the 'camera' / 'contour' / 'mask' sum (the sigma_mc of FL) are recorded too.

Output (`mvp_heel_pin/1`, one entry per group, keys as in the B4 record files):
  {"schema": "mvp_heel_pin/1", "cases": {"c5/<group>": {"axis_b4": [x, y], "pternion_b4_xy": [x, y], "sigma_nonshared": mm}}}
`axis_b4` is `direct.axis` (heel -> toe), `pternion_b4_xy` the raw `direct.landmarks3d.pternion[:2]` in paper-corner coordinates.  A second file holds the components per group and the
check against a reference record set (the standard deviations of FL per part must agree with the reference's `mc.parts.<part>.FL.sd` bit for bit when the code and the inputs are the same).

    python scripts/v3_sigma_b4_heel.py --data <data repo> --inputs derived/p2scan_photo_compare/b4_inputs --masks <masks_480.zip> --out <dir> [--reference <dir of b4 record files>] [--workers 4]
"""
import argparse
import json
import os
import sys
import zipfile
from dataclasses import replace
from multiprocessing import Pool
from unittest import mock

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import direct_measure.uncertainty as unc  # noqa: E402
from b4_run_c5 import BOX, SIGMA_PX, VIEWS, camera_from_entry, PAPER_EXTENT  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.uncertainty import McConfig, monte_carlo, synthetic_board  # noqa: E402
from run_b4_direct import COMPONENT_PARTS  # noqa: E402

SIL_PAD = 60
NONSHARED = ('contour', 'mask', 'height')
SHARED = ('focal', 'pose', 'plane')


class Recorder:
    """Wraps `measure_direct`: appends (FL, pternion x, pternion y, own axis x, own axis y) of every successful call; a failed call raises as before and is not recorded."""

    def __init__(self):
        self.rows = []

    def __call__(self, *a, **k):
        r = measure_direct(*a, **k)
        p = np.asarray(r['landmarks']['pternion'], float)
        ax = np.asarray(r['axis'], float)
        self.rows.append([float(r['FL']), float(p[0]), float(p[1]), float(ax[0]), float(ax[1])])
        return r


def sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1)) if len(x) >= 3 else float('nan')


def rss(vals):
    v = np.array([x for x in vals if np.isfinite(x)], float)
    return float(np.sqrt((v ** 2).sum())) if len(v) else float('nan')


def one_group(job):
    data, inputs, mask_zip, group, mc_n, fx_rel, sd_mode, seed = job
    b4 = os.path.join(data, inputs)
    cams_json = json.load(open(os.path.join(b4, 'cameras.json')))
    info = json.load(open(os.path.join(b4, 'groups.json')))[group]
    cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
    with zipfile.ZipFile(mask_zip) as z:
        masks = [cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for v in VIEWS]
    contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
    sd_view = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
    ms = 1 if info['footedness'] == 'R' else -1
    params = Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd_view, end_mode='sphere')
    board = [synthetic_board(c, m, PAPER_EXTENT) for c, m in zip(cams, masks)]
    cfg = McConfig(n=mc_n, seed=seed, sigma_px=SIGMA_PX, plane_sigma_mm=0.4, view_sigma_mm=sd_view, f_rel_sigma=fx_rel, focal_resolve=True, mask_sigma_px=None)
    hull = VisualHull(cams, [Silhouette(m, pad=SIL_PAD, sd_mode=sd_mode) for m in masks])
    res = measure_direct(cams, None, contours, ms, params, hull=hull)
    axis = np.asarray(res['axis'], float)
    axis_u = axis / np.linalg.norm(axis)
    pt = np.asarray(res['landmarks']['pternion'], float)
    out = dict(group=group, axis_b4=axis.tolist(), pternion_b4_xy=pt[:2].tolist(), FL=float(res['FL']), parts={})
    for name, parts, sd_seed in [('sum_camera_contour_mask', ('camera', 'contour', 'mask'), seed)] + [(p, (p,), seed + 101) for p in COMPONENT_PARTS]:
        rec = Recorder()
        with mock.patch.object(unc, 'measure_direct', rec):
            draws = monte_carlo(cams, hull, contours, ms, res, params, replace(cfg, seed=sd_seed), board=board, parts=parts)
        R = np.array(rec.rows)
        if len(R):
            s_nom = (R[:, 1:3] - pt[None, :2]) @ axis_u                                     # heel end along the nominal axis, relative to the nominal pternion
            own = R[:, 3:5] / np.linalg.norm(R[:, 3:5], axis=1, keepdims=True)
            s_own = np.einsum('ij,ij->i', R[:, 1:3] - pt[None, :2], own)
        else:
            s_nom = s_own = np.zeros(0)
        ok = np.isfinite(draws[:, :2]).all(axis=1)
        out['parts'][name] = dict(n=int(len(draws)), n_recorded=int(len(R)), n_failed_fl=int((~ok).sum()), sd_FL=sd(draws[ok, 0]), sd_pternion_axis=sd(s_nom), sd_pternion_ownaxis=sd(s_own),
                                  mean_pternion_axis=float(np.mean(s_nom)) if len(s_nom) else float('nan'), sd_pternion_xy=[sd(R[:, 1]), sd(R[:, 2])] if len(R) else [float('nan')] * 2)
    P = out['parts']
    out['sigma_nonshared'] = rss(P[n]['sd_pternion_axis'] for n in NONSHARED)
    out['sigma_shared'] = rss(P[n]['sd_pternion_axis'] for n in SHARED)
    out['sigma_all'] = float(np.hypot(out['sigma_nonshared'], out['sigma_shared']))
    out['sigma_nonshared_FL'] = rss(P[n]['sd_FL'] for n in NONSHARED)
    out['sigma_nonshared_ownaxis'] = rss(P[n]['sd_pternion_ownaxis'] for n in NONSHARED)
    out['sigma_mc_pternion_axis'] = P['sum_camera_contour_mask']['sd_pternion_axis']
    return out


def check_reference(rec, ref_dir):
    """Compare with the B4 record of the group in `ref_dir`: nominal axis and pternion, FL sd per part and sigma_nonshared of FL."""
    fn = os.path.join(ref_dir, rec['group'].replace('/', '__') + '.json')
    if not os.path.exists(fn):
        return dict(error='no reference record')
    d = json.load(open(fn))['direct']
    parts = d['mc']['parts']
    diff = {p: abs(rec['parts'][p]['sd_FL'] - parts[p]['FL']['sd']) for p in COMPONENT_PARTS}
    return dict(axis_max_abs_diff=float(np.abs(np.array(rec['axis_b4']) - np.array(d['axis'])).max()),
                pternion_max_abs_diff=float(np.abs(np.array(rec['pternion_b4_xy']) - np.array(d['landmarks3d']['pternion'][:2])).max()),
                sd_FL_part_abs_diff=diff, sd_FL_max_abs_diff=float(max(diff.values())),
                sd_mc_FL_abs_diff=float(abs(rec['parts']['sum_camera_contour_mask']['sd_FL'] - d['mc']['raw']['FL']['sd'])),
                sigma_nonshared_FL=dict(ours=rec['sigma_nonshared_FL'], reference=float(d['FL']['sigma_nonshared']), abs_diff=float(abs(rec['sigma_nonshared_FL'] - d['FL']['sigma_nonshared']))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--inputs', nargs='+', required=True, help='B4 input folders relative to --data')
    ap.add_argument('--masks', nargs='+', required=True, help='mask zips (<group>/<view>.png), one per --inputs')
    ap.add_argument('--reference', nargs='*', default=None, help='folders of reference B4 record files, one per --inputs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mc', type=int, default=40)
    ap.add_argument('--fx-rel', type=float, default=0.001903)
    ap.add_argument('--sd-mode', choices=['legacy', 'remap'], default='remap')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--groups', nargs='*', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs, refdir = [], {}
    for i, (inp, mz) in enumerate(zip(a.inputs, a.masks)):
        info = json.load(open(os.path.join(a.data, inp, 'groups.json')))
        for g in info:
            if a.groups and g not in a.groups:
                continue
            jobs.append((a.data, inp, mz, g, a.mc, a.fx_rel, a.sd_mode, a.seed))
            if a.reference:
                refdir[g] = a.reference[i]
    with Pool(a.workers) as pool:
        recs = []
        for r in pool.imap(one_group, jobs):
            print(r['group'], 'sigma_nonshared', round(r['sigma_nonshared'], 3), 'FL', round(r['sigma_nonshared_FL'], 3), flush=True)
            recs.append(r)
    cases = {f'c5/{r["group"]}': dict(axis_b4=r['axis_b4'], pternion_b4_xy=r['pternion_b4_xy'], sigma_nonshared=r['sigma_nonshared']) for r in recs}
    json.dump(dict(schema='mvp_heel_pin/1', cases=cases), open(os.path.join(a.out, 'sigma_b4_heel.json'), 'w'), indent=1, default=float)
    detail = dict(settings=dict(mc=a.mc, fx_rel=a.fx_rel, sd_mode=a.sd_mode, seed=a.seed, end_mode='sphere', sigma_px=SIGMA_PX, plane_sigma_mm=0.4, parts=list(COMPONENT_PARTS), nonshared=list(NONSHARED), shared=list(SHARED)),
                  groups={r['group']: dict(r, reference_check=check_reference(r, refdir[r['group']]) if r['group'] in refdir else None) for r in recs})
    json.dump(detail, open(os.path.join(a.out, 'sigma_b4_heel_detail.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
