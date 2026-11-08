"""B4 visual hull as the reference foot of the plausibility check of the sheet registration (v2, decision thread 2026-10-19) -> <out>/<group>.json (CPU, seconds per group).

`scripts/s1_from_sheet.py` puts a scan on the page by the paper sheet and checks that the scan foot stands where the photos saw it.  The reference for that is the visual hull of the photos (the footprint below 30 mm of the
hull of the three SAM masks in the cameras of the group) and the B4 foot axis: both come straight from the photos, no shape prior and no fitted mesh.  The hull is rebuilt here exactly as `run_b4_direct.run` builds it
(`Silhouette(mask, pad=60)`, `VisualHull`, the search box of `b4_run_c5`), then sampled on a grid of 1.5 mm (z step 3 mm) below `FOOT_Z_MAX_MM`; the reference is the area centroid of the convex hull of those points, in
S1 (X right, Y up the page, origin at the top-left corner of the page).  The axis is the principal axis of that same footprint (the scan side is described the same way); the `axis` of the B4 record of the group only decides
which end of it is the toes and is kept as `b4_axis`.

The record also says whether the hull can be used (`reliable`, `reasons`; `measurement.sheet_registration.b4_reference_reasons`): B4's own flags `mask_anomaly` and `axis_unstable`, a footprint of fewer than 20 grid points,
a hull axis that the leg could not orient, a B4 axis more than 90 degrees from the leg-oriented principal axis of the hull footprint.  Where it is not reliable, `s1_from_sheet.py` falls back on the chain mesh.

    python scripts/b4_reference_foot.py --data <FootTriRecon-data> --inputs derived/p01_photo_compare/b4_inputs --b4 derived/p01_photo_compare/b4 --out <dir> [--groups p01photo/leftfoot/leftfoot1 ...] [--masks sam]

`--inputs` and `--b4` are relative to `--data`; `--b4` is the folder of the `<group>.json` records of `b4_run_c5.py` (the `axis` and `qc` of `direct`).  Nothing here reads a size or a scan.
"""
import argparse
import json
import os
import sys
import zipfile

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from direct_measure.hull import Silhouette, VisualHull, coarse_footprint, grid_points  # noqa: E402
from measurement import sheet_registration as shr  # noqa: E402

SIL_PAD = 60                                  # as run_b4_direct.run is called by b4_run_c5
BOX = ((-40.0, 250.0), (-40.0, 340.0))        # search box of the hull on the paper (working frame of B4), as b4_run_c5
STEP_XY_MM = 1.5
STEP_Z_MM = 3.0
SCHEMA = 'b4_reference_foot/1'


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(float(a @ b) / float(np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def hull_footprint(hull, box=BOX, z_max=shr.FOOT_Z_MAX_MM, step_xy=STEP_XY_MM, step_z=STEP_Z_MM):
    """The grid points of the visual hull below `z_max` (working frame of B4: x right, y up the page, z up)."""
    (x0, x1), (y0, y1) = box
    G, _ = grid_points((x0, y0, 0.0), (x1, y1, z_max), (step_xy, step_xy, step_z))
    return G[hull.inside(G)]


def reference_from_masks(cams, masks, b4_axis, qc_flags, box=BOX, sil_pad=SIL_PAD, **info):
    """The reference foot (`shr.reference_foot_from_hull`) of the hull of `masks` in `cams` (working frame of B4) with the B4 axis `b4_axis` (xy, heel to toe: the end of the principal axis of the footprint) and the QC flags of the B4 record."""
    try:
        hull = VisualHull(cams, [Silhouette(m, pad=sil_pad) for m in masks])
        coarse = coarse_footprint(hull, box)
        oriented_by, hull_axis = coarse['oriented_by'], np.asarray(coarse['axis'], float)
        pts = hull_footprint(hull, box)
    except ValueError:                                                         # an empty mask, or the hull is empty near the floor
        return dict(kind=None, centroid=None, heel_to_toe=None, reliable=False, reasons=['hull_empty'], **info)
    reasons = shr.b4_reference_reasons(qc_flags, oriented_by, len(pts), angle_deg(b4_axis, hull_axis))
    if len(pts) < 20:
        return dict(kind=None, centroid=None, heel_to_toe=None, reliable=False, reasons=reasons, **info)
    ref = shr.reference_foot_from_hull(pts[:, :2], b4_axis, reliable=not reasons, reasons=reasons, **info)
    ref['footprint'] = dict(z_max_mm=shr.FOOT_Z_MAX_MM, step_xy_mm=STEP_XY_MM, step_z_mm=STEP_Z_MM, n_points=int(len(pts)),
                            bbox_working_frame_mm=[[float(v) for v in pts[:, :2].min(0)], [float(v) for v in pts[:, :2].max(0)]])
    ref['axes_working_frame'] = dict(b4=[float(v) for v in b4_axis], hull_principal=[float(v) for v in hull_axis], oriented_by=oriented_by,
                                     b4_vs_hull_deg=angle_deg(b4_axis, hull_axis))
    return ref


def run_group(data, inputs, b4_dir, group, mask_set='sam'):
    from b4_run_c5 import VIEWS, camera_from_entry
    b4 = os.path.join(data, inputs)
    cams_json = json.load(open(os.path.join(b4, 'cameras.json'), encoding='utf-8'))
    cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
    with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip' if mask_set == 'sam' else 'masks_focus.zip')) as z:
        masks = [cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for v in VIEWS]
    rec = json.load(open(os.path.join(data, b4_dir, group.replace('/', '__') + '.json'), encoding='utf-8'))
    if 'direct' not in rec:
        return dict(schema=SCHEMA, group=group, kind=None, reliable=False, reasons=['b4_record_missing'], error=rec.get('error'))
    d = rec['direct']
    ref = reference_from_masks(cams, masks, d['axis'], d['qc']['flags'], group=group, mask_set=mask_set, b4_flags=list(d['qc']['flags']))
    return dict(ref, schema=SCHEMA, frame='S1: X right, Y up the page, origin at the top-left corner of the page; centroid in mm, heel_to_toe a unit vector')


def main(argv=None):
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--inputs', required=True, help='folder (relative to --data) of the B4 export: cameras.json, masks_sam_leg.zip')
    ap.add_argument('--b4', required=True, help='folder (relative to --data) of the <group>.json records of b4_run_c5.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--groups', nargs='+')
    ap.add_argument('--masks', choices=['sam', 'focus'], default='sam')
    a = ap.parse_args(argv)
    groups = a.groups or sorted(g for g in json.load(open(os.path.join(a.data, a.inputs, 'groups.json'), encoding='utf-8')))
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for g in groups:
        rec = run_group(a.data, a.inputs, a.b4, g, a.masks)
        path = os.path.join(a.out, g.replace('/', '__') + '.json')
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(rec, fh, indent=1, default=float, ensure_ascii=False)
        out[g] = rec
        print(g, 'reliable' if rec.get('reliable') else 'NOT reliable: ' + ', '.join(rec.get('reasons') or []), '->', path)
    return out


if __name__ == '__main__':
    main()
