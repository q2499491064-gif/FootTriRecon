"""D12 under a coarse mask on Foot3D Multiview (diagnosis of the D12 failure on P01/P02, no method change): the photo masks of the v2 path are SAM masks in the 480 x 640 frame
(about 0.75-0.9 mm per pixel on the floor for P02, 0.85-1.35 mm for the Foot3D views), the synthetic development used exact masks at 0.5 x 5712 x 3213 (about 0.2 mm per pixel).
Here the scan of each case is rendered with its most vertical view and D12 (z0 = 15 mm) of degraded masks is compared with D12 of the exact render at the view's resolution - the main
reference of `acceptance_forefoot_items.py` - with the identification codes of `forefoot_d12_diagnose.py`:

    res4         exact render at 4 x the view's resolution
    res1         exact render at the view's resolution (= the main reference)
    sam256       res1 area-averaged onto the SAM low-resolution mask grid (256 cells on the long side, 2.5 px of 640) and bilinearly back, > 0.5: the grid of the SAM mask decoder
    sam256+d08   sam256 dilated by 0.8 mm (the size of the ends-only b_end offset, applied everywhere as a bound)
    res4_sam256  res4 through the 256 grid (a finer photo through the same decoder grid)

    python scripts/topview/forefoot_d12_mask_grid_foot3d.py --data <FootTriRecon-data> --out <json>
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from b4_eval_foot3d import camera_from_entry, render_mesh_mask  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from forefoot_d12_diagnose import diagnose  # noqa: E402
from forefoot_foot3d import FLOOR, shift_camera, tilt_deg, top_views  # noqa: E402
from measurement import topview_forefoot as T  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

Z0 = 15.0
SAM_GRID = 256
B_END_MM = 0.8


def scaled(cam, k):
    K = cam.K.copy()
    K[0, 0] *= k
    K[1, 1] *= k
    K[0, 2] = (K[0, 2] + 0.5) * k - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * k - 0.5
    return Camera(K, cam.dist, cam.R, cam.t, (cam.size[0] * k, cam.size[1] * k))


def sam_grid(mask, n=SAM_GRID):
    h, w = mask.shape
    s = n / max(h, w)
    lo = cv2.resize(mask.astype(np.float32) / 255.0, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return (cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255


def dilate(mask, px):
    r = max(1, int(round(px)))
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def fin(v):
    return v is not None and np.isfinite(v)


def run_case(data, sid, entry, side):
    V, F = load_obj(os.path.join(gt_root(data), sid, 'mesh.obj'))
    V = np.asarray(V, float) * 1000.0
    V[:, 2] -= FLOOR
    F = np.asarray(F, int)
    cam = shift_camera(camera_from_entry(entry), FLOOR)
    m = measure_foot(V, F, footedness=side)
    pt, ax, ms, FL = np.array(m['landmarks']['pternion'], float), np.array(m['axis']['direction'], float), 1 if side == 'right' else -1, float(m['FL'])
    mm_px = float(cam.centre[2]) / cam.K[0, 0]
    ortho = T.forefoot_items(T.ortho_outline(V, F), pt, ax, FL, ms, heel_outline=True)
    native = render_mesh_mask(V, F, cam)
    c4 = scaled(cam, 4)
    hi = render_mesh_mask(V, F, c4)
    masks = dict(res4=(hi, c4), res1=(native, cam), sam256=(sam_grid(native), cam), **{'sam256+d08': (dilate(sam_grid(native), B_END_MM / mm_px), cam)}, res4_sam256=(sam_grid(hi), c4))
    main = T.forefoot_items(T.rectify(T.mask_outline(native), cam, Z0), pt, ax, FL, ms)
    rec = dict(sid=sid, tilt_deg=tilt_deg(entry), mm_per_px=mm_px, main_D12=main['D12'], main_tips=len(main['toe_peaks']), ortho_D12=ortho['D12'], runs={})
    for k, (mk, c) in masks.items():
        r = T.forefoot_items(T.rectify(T.mask_outline(mk), c, Z0), pt, ax, FL, ms)
        g = dict(group=sid, photo=r, main=main, ortho=ortho, scan_toes_merged=len(main['toe_peaks']) < 2, reference_unavailable=False,
                 errors=dict(D12=r['D12'] - main['D12'] if fin(r['D12']) and fin(main['D12']) else None))
        d = diagnose(g, 5.0)
        rec['runs'][k] = dict(D12=r['D12'], error=g['errors']['D12'], error_ortho=r['D12'] - ortho['D12'] if fin(r['D12']) and fin(ortho['D12']) else None, code=d['code'],
                              tips=d['n_tips']['photo'], cleft_photo=d.get('cleft_photo'), cleft_main=d.get('cleft_main'), flags=[f for f in r['flags'] if 'notch' not in f])
    return rec


def summarize(recs):
    out = {}
    for k in recs[0]['runs']:
        rows = [r['runs'][k] for r in recs if r['main_tips'] >= 2]
        e = [x['error'] for x in rows if fin(x['error'])]
        out[k] = dict(cases=len(rows), codes={c: sum(x['code'] == c for x in rows) for c in sorted({x['code'] for x in rows})}, n=len(e),
                      bias=float(np.mean(e)) if e else None, sd=float(np.std(e, ddof=1)) if len(e) > 1 else None, max_abs=float(np.max(np.abs(e))) if e else None,
                      cleft_photo_min=min((x['cleft_photo'] for x in rows if fin(x['cleft_photo'])), default=None))
    eo = [r['runs']['res1']['error_ortho'] for r in recs if fin(r['runs']['res1']['error_ortho'])]
    return dict(views=out, cases=len(recs), main_without_d12=[r['sid'] for r in recs if r['main_tips'] < 2],
                cleft_main=sorted(round(r['runs']['res1']['cleft_main'], 1) for r in recs if fin(r['runs']['res1'].get('cleft_main'))),
                mm_per_px=[min(r['mm_per_px'] for r in recs), max(r['mm_per_px'] for r in recs)],
                main_vs_ortho=dict(n=len(eo), bias=float(np.mean(eo)), sd=float(np.std(eo, ddof=1))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    with open(os.path.join(a.data, a.inputs, 'cameras.json')) as fh:
        cams = json.load(fh)['cameras']
    views = top_views(cams)
    sides = {}
    for f in glob.glob(os.path.join(a.data, 'derived/b4_heights/f3d_eval/*_sam.json')):
        with open(f) as fh:
            sides[os.path.basename(f).split('_')[0]] = json.load(fh)['side']
    recs = [run_case(a.data, sid, cams[sid][views[sid]], sides[sid]) for sid in sorted(views)
            if sid in sides and os.path.exists(os.path.join(gt_root(a.data), sid, 'mesh.obj'))]
    s = summarize(recs)
    with open(a.out, 'w') as fh:
        json.dump(dict(summary=s, cases=recs), fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
