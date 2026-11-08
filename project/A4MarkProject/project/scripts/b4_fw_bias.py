"""Where does the +1.5 mm bias of the B4 width come from? (Foot3D, silhouettes rendered from the scan)

The spec v2.4 width is the caliper distance between the medial extreme M1 and the lateral extreme M5 over all heights (m(M1) - m(M5), each the
extreme of the outline within its station window, any height below 0.4 FL). B4 reads the width of the visual hull at the population heights of the
two extremes (m1_height, m5_height). Variants on the same case, same cameras and same silhouettes:

  b4            3-view hull, population heights                 (the method)
  b4_oracle_h   3-view hull, the heights of M1 / M5 of the scan  (height prior removed)
  b4_maxh       3-view hull, extreme over a height grid         (spec definition on the hull: no height prior at all)
  all_*         the same with the hull of all 40 views of the scan (a nearly exact hull: no hull slack)

so that  b4 - truth = [all_b4 - truth] (height prior + definition) + [b4 - all_b4] (hull slack of three views).

    python scripts/b4_fw_bias.py --data <FootTriRecon-data> --c2 <results_c2.json> --out fw_bias.json [--workers 2]
"""
import argparse
import json
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_eval_foot3d import BOX, camera_from_entry, canonical, render_mesh_mask  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

HEIGHTS = (6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0)


def case(args):
    data, sid, side, floor = args
    b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
    cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
    ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
    V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
    V = V * 1000.0
    truth = measure_foot(V, F, side)
    cams0 = [camera_from_entry(cam_all[i]) for i in ids]
    cams3, delta = canonical(cams0, floor)
    all_ids = sorted(cam_all)
    cams_all = [Camera(c.K, c.dist, c.R, c.t + c.R @ delta, c.size) for c in (camera_from_entry(cam_all[i]) for i in all_ids)]
    masks_all = [render_mesh_mask(V, F, camera_from_entry(cam_all[i])) for i in all_ids]
    masks3 = [masks_all[all_ids.index(i)] for i in ids]
    ms = 1 if side == 'right' else -1
    contours = [drop_border(contour_from_mask(m), m.shape) for m in masks3]
    hull3 = VisualHull(cams3, [Silhouette(m, pad=60) for m in masks3])
    hull_all = VisualHull(cams_all, [Silhouette(m, pad=60) for m in masks_all])
    h1 = float(truth['landmarks']['M1'][2]) - floor
    h5 = float(truth['landmarks']['M5'][2]) - floor
    p0 = Params(box=BOX, sigma_px=0.7)
    out = dict(sid=sid, FW_truth=truth['FW'], FBmax=truth['FBmax'], FWd=truth['FWd'], h_M1_true=h1, h_M5_true=h5, h_M1_prior=p0.priors['m1_height'][0],
               h_M5_prior=p0.priors['m5_height'][0])
    for tag, hull in (('', hull3), ('all_', hull_all)):
        r = measure_direct(cams3, None, contours, ms, p0, hull=hull, bounds=False)
        out[tag + 'b4'] = r['FW']
        out[tag + 'b4_FL'] = r['FL']
        p1 = replace(p0, priors=dict(m1_height=(h1, 1.0), m5_height=(h5, 1.0)))
        out[tag + 'b4_oracle_h'] = measure_direct(cams3, None, contours, ms, p1, hull=hull, bounds=False)['FW']
        m1, m5 = [], []
        for h in HEIGHTS:
            ph = replace(p0, priors=dict(m1_height=(h, 1.0), m5_height=(h, 1.0)))
            rr = measure_direct(cams3, None, contours, ms, ph, hull=hull, bounds=False)
            m1.append(rr['M1_m'])
            m5.append(rr['M5_m'])
        out[tag + 'b4_maxh'] = float(np.nanmax(m1) - np.nanmin(m5))
        out[tag + 'M1_by_h'] = m1
        out[tag + 'M5_by_h'] = m5
    return out


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--c2', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--floor', type=float, default=4.5)
    a = ap.parse_args()
    rows = json.load(open(a.c2, encoding='utf-8'))['rows']
    jobs = [(a.data, r['sid'], r['footedness_inferred'], a.floor) for r in rows]
    with Pool(a.workers) as pool:
        res = []
        for o in pool.imap(case, jobs):
            res.append(o)
            print(o['sid'], 'truth %.1f | b4 %+.1f oracle_h %+.1f maxh %+.1f | all-view hull: b4 %+.1f oracle_h %+.1f maxh %+.1f | heights true %.1f / %.1f prior %.1f / %.1f' % (
                o['FW_truth'], o['b4'] - o['FW_truth'], o['b4_oracle_h'] - o['FW_truth'], o['b4_maxh'] - o['FW_truth'], o['all_b4'] - o['FW_truth'],
                o['all_b4_oracle_h'] - o['FW_truth'], o['all_b4_maxh'] - o['FW_truth'], o['h_M1_true'], o['h_M5_true'], o['h_M1_prior'], o['h_M5_prior']), flush=True)
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
    print('\n| variant | mean error | median abs | max abs |\n|---|---:|---:|---:|')
    for k in ('b4', 'b4_oracle_h', 'b4_maxh', 'all_b4', 'all_b4_oracle_h', 'all_b4_maxh'):
        e = np.array([o[k] - o['FW_truth'] for o in res])
        print(f'| {k} | {e.mean():+.2f} | {np.median(np.abs(e)):.2f} | {np.abs(e).max():.2f} |')
    print('FW truth - FBmax: mean %+.2f; FWd - FW: mean %+.2f' % (np.mean([o['FW_truth'] - o['FBmax'] for o in res]), np.mean([o['FWd'] - o['FW_truth'] for o in res])))
    print('true height of M1 / M5 (sole frame): mean %.1f / %.1f, sd %.1f / %.1f' % (np.mean([o['h_M1_true'] for o in res]), np.mean([o['h_M5_true'] for o in res]),
                                                                              np.std([o['h_M1_true'] for o in res]), np.std([o['h_M5_true'] for o in res])))


if __name__ == '__main__':
    main()
