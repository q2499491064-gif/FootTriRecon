"""B4 direct measurement on the synthetic G tier (C4): one JSON per sample with the raw estimate, bounds, Monte-Carlo summary and the
camera geometry, for the calibration / evaluation in b4_analyze_g.py.

What the estimator gets is what a real run gets: the observed (noisy) contour, a mask filled from that contour (the exact rendered
mask is never used) and cameras re-posed from noisy board corners with a focal-length error (direct_measure.uncertainty); the
ground truth is read only to be stored next to the result.

    python scripts/b4_eval_g.py --g <G-tier dir with shard*/<sample>/> --out <dir> [--mc 40] [--workers 4] [--step 1] [--limit N]
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # one thread per worker process
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from direct_measure.calibration import geometry_features  # noqa: E402
from direct_measure.contours import mask_from_contour  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.uncertainty import McConfig, monte_carlo, perturb_camera, summarize  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
SPLITS = {'train': range(35, 43), 'calib': range(43, 46), 'test': range(46, 49)}
F_REL_SIGMA = 0.005          # relative sd of the focal length assumed for the calibrated cameras (C5 locks it to <= 1 %)
CORNER_SIGMA_PX = 0.3
COMPONENT_PARTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'height')       # one noise source at a time (shared: focal, pose, plane)


def split_of(scan_id):
    for k, r in SPLITS.items():
        if int(scan_id) in r:
            return k
    return 'other'


def load_sample(d):
    cams_true = json.load(open(d + 'cameras.json'))
    cams = [Camera.from_dict(cams_true[v]) for v in VIEWS]
    Z = np.load(d + 'contours.npz')
    corners = json.load(open(d + 'corners.json'))
    board = []
    for v in VIEWS:
        pts = np.array([c['world'] for c in corners[v] if c['detected']], float)
        board.append(pts if len(pts) >= 6 else np.array([c['world'] for c in corners[v]], float))
    return cams, Z, board, json.load(open(d + 'measurements.json')), json.load(open(d + 'meta.json'))


def run_sample(args):
    d, mc_n, out_dir, components = args
    name = d.rstrip('/').split('/')[-1]
    path = os.path.join(out_dir, name + '.json')
    if os.path.exists(path):
        return name, 'cached'
    t0 = time.time()
    try:
        cams_true, Z, board, T, meta = load_sample(d)
        rng = np.random.default_rng(int(meta['seed']) % (2 ** 32) + 17)
        fs = 1.0 + F_REL_SIGMA * rng.normal()
        cams = [perturb_camera(c, b, rng, CORNER_SIGMA_PX, fs) for c, b in zip(cams_true, board)]
        contours, masks = [], []
        for v, c in zip(VIEWS, cams):
            uv = Z[v + '_uv_obs']
            lab = Z[v + '_label']
            contours.append(uv[lab < 2])
            masks.append(mask_from_contour(uv, (c.size[1], c.size[0])))
        hull = VisualHull(cams, [Silhouette(m) for m in masks])
        params = Params()
        res = measure_direct(cams, None, contours, T['medial_sign'], params, hull=hull)
        t1 = time.time()
        draws = monte_carlo(cams, hull, contours, T['medial_sign'], res, params, McConfig(n=mc_n, seed=int(meta['seed']) % 1000 + 3), board=board)
        mc = summarize(draws)
        mc_parts = {}
        if components:                                  # one source of noise at a time: where does the spread come from
            for part in COMPONENT_PARTS:
                dd = monte_carlo(cams, hull, contours, T['medial_sign'], res, params, McConfig(n=mc_n, seed=int(meta['seed']) % 1000 + 5), board=board,
                                 parts=(part,))
                mc_parts[part] = summarize(dd)
        L = T['landmarks']
        rec = dict(name=name, scan=meta['scan_id'], variant=meta['variant'], split=split_of(meta['scan_id']), medial_sign=T['medial_sign'],
                   truth=dict(FL=T['FL'], FW=T['FW'], pternion=L['pternion'], acropodion=L['acropodion'], M1=L['M1'], M5=L['M5'],
                              axis=T['axis']['direction']),
                   estimate={k: res[k] for k in ('FL', 'FW', 'FL_upper', 'FW_upper', 'axis', 'pternion', 'acropodion', 'M1_m', 'M5_m', 'heel_rho',
                                                 'toe_rho', 'heel_rays', 'toe_rays', 'qc', 'init')},
                   mc=mc, mc_parts=mc_parts, geom=geometry_features(cams, res, VIEWS), f_scale=fs, seconds=dict(nominal=t1 - t0, mc=time.time() - t1))
    except Exception:
        rec = dict(name=name, error=traceback.format_exc())
    json.dump(rec, open(path, 'w'), default=float)
    return name, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mc', type=int, default=40)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--components', action='store_true', help='also run the Monte Carlo with one noise source at a time')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = sorted(os.path.join(os.path.dirname(p), '') for p in glob.glob(os.path.join(a.g, '**', 'cameras.json'), recursive=True))
    ds = ds[::a.step]
    if a.limit:
        ds = ds[:a.limit]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (name, st) in enumerate(pool.imap_unordered(run_sample, [(d, a.mc, a.out, a.components) for d in ds])):
            print(f'{i + 1}/{len(ds)} {name} {st} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
