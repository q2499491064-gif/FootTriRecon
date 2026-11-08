"""Deterministic focal-length sensitivity of the B4 direct measurement on the C5 groups: with the poses re-solved from the board, and without.

The Monte Carlo of direct_measure.uncertainty draws a focal length for the three views of a group.  With board corner points (`board=` of `run`) the pose of
every camera is re-solved with the scaled K from the corner pixels of the nominal camera, which is what a wrong calibrated focal length does to a real chain
(the board plane keeps its millimetre scale, the camera distance follows fx).  Without board points (`board=None`, what b4_run_c5.py passes: the exported
C5 inputs hold the cameras, not the corner detections) K is scaled and the pose is left where it is, which turns a 1 % focal error into a 1 % scale error of
the silhouette cones and so of FL.  This script measures both, one signed step at a time:

    A  scale K by (1 + d), pose unchanged                              (what the C5 Monte Carlo 'focal' part did)
    B  scale K by (1 + d), pose re-solved from noiseless board corners (what a real calibration error does)

for d in {-1 %, -0.5 %, +0.5 %, +1 %}, and reports the slope in mm per % of fx for FL and FW per group and as the median.  The board corners are synthetic:
a 10 mm grid over the paper outside the foot silhouette of each view, projected with the nominal camera (the real corners are not in the exported inputs).

    python scripts/b4_focal_sensitivity.py --data <FootTriRecon-data> --out <dir> [--masks sam] [--workers 4]
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_run_c5 import BOX, PAPER_EXTENT, SIGMA_PX, VIEWS, camera_from_entry  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.uncertainty import perturb_camera, synthetic_board  # noqa: E402

STEPS = (-0.01, -0.005, 0.005, 0.01)


def run_group(args):
    data, group, mask_set, inputs = args
    try:
        b4 = os.path.join(data, inputs)
        cams_json = json.load(open(os.path.join(b4, 'cameras.json')))
        info = json.load(open(os.path.join(b4, 'groups.json')))[group]
        cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
        masks = []
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip' if mask_set == 'sam' else 'masks_focus.zip')) as z:
            for v in VIEWS:
                masks.append(cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE))
        contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
        ms = 1 if info['footedness'] == 'R' else -1
        params = Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd)
        hull = VisualHull(cams, [Silhouette(m, pad=60) for m in masks])
        nominal = measure_direct(cams, None, contours, ms, params, hull=hull)
        boards = [synthetic_board(c, m, PAPER_EXTENT) for c, m in zip(cams, masks)]
        rng = np.random.default_rng(0)
        out = dict(group=group, nominal=dict(FL=nominal['FL'], FW=nominal['FW']), n_board=[len(b) for b in boards], steps={})
        for d in STEPS:
            res = {}
            for label in ('A', 'B'):
                if label == 'A':
                    c2 = [Camera(_scaled(c.K, d), c.dist, c.R, c.t, c.size) for c in cams]
                else:
                    c2 = [perturb_camera(c, b, rng, 0.0, 1.0 + d) for c, b in zip(cams, boards)]
                h2 = hull.with_cameras(c2, margin_px=0.0)
                try:
                    r = measure_direct(c2, None, contours, ms, params, hull=h2, init=nominal['init'])
                    res[label] = dict(FL=float(r['FL']), FW=float(r['FW']), centre_shift_mm=[float(np.linalg.norm(a.centre - b.centre)) for a, b in zip(c2, cams)])
                except Exception as e:                       # noqa: BLE001
                    res[label] = dict(error=str(e))
            out['steps'][str(d)] = res
    except Exception:                                         # noqa: BLE001
        import traceback
        out = dict(group=group, error=traceback.format_exc())
    return out


def _scaled(k, d):
    k2 = k.copy()
    k2[0, 0] *= 1 + d
    k2[1, 1] *= 1 + d
    return k2


def slope(rows, label, q):
    """Least-squares slope (mm per % of fx) of quantity q against the step, through the nominal point."""
    num = den = 0.0
    for d in STEPS:
        r = rows['steps'][str(d)][label]
        if 'error' in r or not np.isfinite(r[q]):
            continue
        y = r[q] - rows['nominal'][q]
        num += y * (100 * d)
        den += (100 * d) ** 2
    return num / den if den else float('nan')


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--masks', choices=['focus', 'sam'], default='sam')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--inputs', default='derived/c5/b4_inputs', help='B4 input folder, relative to --data')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    groups = sorted(json.load(open(os.path.join(a.data, a.inputs, 'groups.json'))))
    if a.groups:
        groups = [g for g in groups if g in a.groups]
    with Pool(a.workers) as pool:
        rows = pool.map(run_group, [(a.data, g, a.masks, a.inputs) for g in groups])
    for r in rows:
        if 'error' in r:
            print(r['group'], 'ERROR', r['error'][-300:])
    rows = [r for r in rows if 'error' not in r]
    summary = {}
    L = ['| group | FL slope A (mm per % fx) | FL slope B | FW slope A | FW slope B | camera centre shift at +1 % (A / B), mm |', '|---|---:|---:|---:|---:|---|']
    for r in rows:
        s = {(lab, q): slope(r, lab, q) for lab in ('A', 'B') for q in ('FL', 'FW')}
        sh = {lab: float(np.mean(r['steps']['0.01'][lab]['centre_shift_mm'])) if 'centre_shift_mm' in r['steps']['0.01'][lab] else float('nan') for lab in ('A', 'B')}
        r['slopes'] = {f'{lab}_{q}': v for (lab, q), v in s.items()}
        L.append(f"| {r['group']} | {s[('A', 'FL')]:+.2f} | {s[('B', 'FL')]:+.2f} | {s[('A', 'FW')]:+.2f} | {s[('B', 'FW')]:+.2f} | {sh['A']:.1f} / {sh['B']:.1f} |")
    for lab in ('A', 'B'):
        for q in ('FL', 'FW'):
            v = np.array([r['slopes'][f'{lab}_{q}'] for r in rows], float)
            summary[f'{lab}_{q}'] = dict(median=float(np.nanmedian(v)), mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)), min=float(np.nanmin(v)), max=float(np.nanmax(v)), median_abs=float(np.nanmedian(np.abs(v))))
    L += ['', '| slope (mm per % fx) | median | mean | sd | min | max |', '|---|---:|---:|---:|---:|---:|']
    for k, s in summary.items():
        L.append(f"| {k} | {s['median']:+.2f} | {s['mean']:+.2f} | {s['sd']:.2f} | {s['min']:+.2f} | {s['max']:+.2f} |")
    json.dump(dict(rows=rows, summary=summary), open(os.path.join(a.out, 'focal_sensitivity.json'), 'w'), default=float, indent=1)
    open(os.path.join(a.out, 'focal_sensitivity.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
