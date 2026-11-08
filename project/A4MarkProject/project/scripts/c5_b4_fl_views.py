"""B4 foot length on the C5 groups with one view's contour rays left out of the end-sphere fits (leave-one-view-out), and the visual-hull-only length.  Point estimates only (no Monte Carlo).

The SAM silhouettes, cameras and parameters are those of `b4_run_c5.py --masks sam` (same `Params`, same contours), so the `full` run reproduces `raw_estimate` of
`derived/c5/b4/sam/direct_measurements.json`.  In a leave-one-view-out run the contour of the view is emptied for the ray set the heel and toe spheres are fitted to; the visual hull
(all three silhouettes) and the second-toe / axis steps are unchanged.  `hull` = apex-to-apex length of the visual hull along the first-pass axis (no sphere model).

    python scripts/c5_b4_fl_views.py --data <FootTriRecon-data> --out <dir> [--workers 2] [--groups g ...] [--inputs <B4 input folder>] [--full-only]
"""
import argparse
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_run_c5 import BOX, SIGMA_PX, VIEWS, camera_from_entry  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402


def one(args):
    data, group, out_dir, inputs, full_only = args
    path = os.path.join(out_dir, group.replace('/', '__') + '.json')
    if os.path.exists(path):
        return group, 'cached'
    t0 = time.time()
    try:
        b4 = os.path.join(data, inputs)
        cams_json = json.load(open(os.path.join(b4, 'cameras.json')))
        info = json.load(open(os.path.join(b4, 'groups.json')))[group]
        cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
            masks = [cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for v in VIEWS]
        contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
        ms = 1 if info['footedness'] == 'R' else -1
        p = Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd)
        sil_pad = 60                                                       # as run_b4_direct.run(..., 60)
        hull = VisualHull(cams, [Silhouette(m, pad=sil_pad) for m in masks])
        rec = dict(group=group, runs={})

        def go(name, cts):
            r = measure_direct(cams, None, cts, ms, p, hull=hull, bounds=False)
            ax0 = np.array(r['init']['axis'], float)
            hl = float((np.array(r['init']['toe_apex'])[:2] - np.array(r['init']['heel_apex'])[:2]) @ ax0)
            rec['runs'][name] = dict(FL=r['FL'], FW=r['FW'], hull_FL=hl, axis=r['axis'], pternion=r['pternion'], acropodion=r['acropodion'], heel_rho=r['heel_rho'], toe_rho=r['toe_rho'],
                                     heel_rays=r['heel_rays'], toe_rays=r['toe_rays'], heel_rms=r['heel_rms_mm'], toe_rms=r['toe_rms_mm'], flags=r['qc']['flags'])
        go('full', contours)
        for i, v in enumerate(VIEWS):
            if full_only:
                break
            cts = list(contours)
            cts[i] = np.zeros((0, 2), float)
            go(f'without_{v}', cts)
        rec['seconds'] = time.time() - t0
    except Exception:
        import traceback
        rec = dict(group=group, error=traceback.format_exc())
    json.dump(rec, open(path, 'w'), default=float)
    return group, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--full-only', action='store_true', help='only the all-views run (skip the leave-one-view-out runs)')
    ap.add_argument('--inputs', default='derived/c5/b4_inputs', help='B4 input folder, relative to --data or absolute (e.g. a rule folder of c5_resegment_low_score.py)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    groups = sorted(json.load(open(os.path.join(a.data, a.inputs, 'groups.json'))))
    if a.groups:
        groups = [g for g in groups if g in a.groups]
    jobs = [(a.data, g, a.out, a.inputs, a.full_only) for g in groups]
    with Pool(a.workers) as pool:
        for i, (g, st) in enumerate(pool.imap_unordered(one, jobs)):
            print(f'{i + 1}/{len(jobs)} {g} {st}', flush=True)
    out = {g: json.load(open(os.path.join(a.out, g.replace('/', '__') + '.json'))) for g in groups}
    json.dump(out, open(os.path.join(a.out, 'views.json'), 'w'), default=float)


if __name__ == '__main__':
    main()
