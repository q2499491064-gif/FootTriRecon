"""Where the paper edges are in the photos, against the printed layout: the photo side of the sheet registration (`measurement.sheet_registration.detect_photo_sheet`) run on photo groups with locked B2 cameras.

    python scripts/photo_sheet_edges_check.py --data <FootTriRecon-data> --out <dir> [--groups people2/leftfoot/leftfoot2 ...] [--zoom-intrinsics <locked_intrinsics.json>]

For every group (default: all groups of the locked extrinsics that are upright landscape photos): the sheet lines from all three views together, and from every view alone.  Output: for each side the offset of
the detected paper edge from the page layout (mm, positive outward), the turn of the edge (degrees), points and covered length, the sheet centre and yaw against the layout.  Only the photos and the cameras are
read: no scan, no size.  The development photos (people1, people2) are what this is run on; the acceptance photos use the same code with their own locked cameras.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement import sheet_registration as shr  # noqa: E402


def load_cameras(data, group, intr_path=None, extr_path=None):
    b2 = os.path.join(data, 'derived', 'b1_b2_locked', 'rigid')
    I = json.load(open(intr_path or os.path.join(b2, 'locked_intrinsics.json')))
    E = json.load(open(extr_path or os.path.join(b2, 'locked_extrinsics.json')))[group]
    z = E['zoom']
    intr = I[f'({z[0]},)']
    cams = {}
    for v in E['views']:
        cams[v['view']] = dict(K=np.array(intr['K']), dist=np.array(intr['distortion_k1_k2_p1_p2'], float), rvec=np.array(v['rvec'], float), tvec=np.array(v['tvec_mm'], float))
    return cams, E


def group_views(data, group, cams):
    out = {}
    for name, cam in cams.items():
        im = cv2.imread(os.path.join(data, 'MarkA4photos-new', group, f'{name}.jpg'), cv2.IMREAD_COLOR)
        if im is not None:
            out[name] = dict(cam, image=im)
    return out


def sheet_deviation(res):
    """Detected sheet against the layout: per side offset (mm, outward positive; S1 lines), the sheet centre shift and the yaw."""
    d = {}
    nominal = {'right': (np.array([1.0, 0.0]), 210.0), 'top': (np.array([0.0, 1.0]), 0.0), 'left': (np.array([-1.0, 0.0]), 0.0), 'bottom': (np.array([0.0, -1.0]), 297.0)}      # S1: outward normal, n . p of the layout side
    for q, side in enumerate(shr.SIDES):
        ln = res['lines'][q]
        n, d0 = nominal[side]
        d[side] = None if ln is None else float(np.asarray(ln['centroid'], float) @ n - d0)             # at the centroid of the detected run
    pose = res['pose']
    dev = dict(sides_mm=d)
    if pose['ok']:
        dev['centre_shift_mm'] = [float(pose['centre'][0] - 105.0), float(pose['centre'][1] + 148.5)]
        dev['yaw_deg'] = float(((pose['theta_deg'] + 45.0) % 90.0) - 45.0)
        dev['lengths_mm'] = {k: (None if v is None else float(v)) for k, v in pose['lengths_mm'].items()}
    return dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--groups', nargs='*')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b2 = os.path.join(a.data, 'derived', 'b1_b2_locked', 'rigid')
    E = json.load(open(os.path.join(b2, 'locked_extrinsics.json')))
    groups = a.groups or [g for g, e in E.items() if e.get('portrait_hypothesis') is None and len(e['views']) >= 2]
    rows = []
    for g in groups:
        cams, e = load_cameras(a.data, g)
        views = group_views(a.data, g, cams)
        if not views:
            continue
        res = shr.detect_photo_sheet(list(views.values()))
        row = dict(group=g, views=list(views), together=dict(ok=res['ok'], n_edges=res['n_edges'], residual_mm=res['residual_mm'], per_side=res['per_side'], deviation=sheet_deviation(res)), single={})
        for name, v in views.items():
            r1 = shr.detect_photo_sheet([v])
            row['single'][name] = dict(ok=r1['ok'], n_edges=r1['n_edges'], residual_mm=r1['residual_mm'], deviation=sheet_deviation(r1))
        rows.append(row)
        print(g, 'edges', res['n_edges'], 'resid', None if res['residual_mm'] is None else round(res['residual_mm'], 2), 'sides', {k: (None if x is None else round(x, 2)) for k, x in row['together']['deviation']['sides_mm'].items()},
              'centre', [round(x, 2) for x in row['together']['deviation'].get('centre_shift_mm', [])], 'yaw', row['together']['deviation'].get('yaw_deg'), flush=True)
    json.dump(rows, open(os.path.join(a.out, 'photo_sheet_edges.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
