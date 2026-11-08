"""SAM native / crop masks of C5: where the mask edge moved, split into the two ends of the foot (along the foot axis) and the two sides (across it).  CPU.

`sam_native_eval.py` reports one number per view for the edge shift (area difference / perimeter).  The inference of the third-round specification (S1.0) is that the finer SAM grid of the native mode helps only the
short image side, so the ends of the foot, which lie along the long image side when the foot runs along it, would gain nothing.  Two checks:

  1. the direction of the foot axis in every view of the 480 x 640 frame (angle against the long image side), from the heel / toe end points of the B4 records of the base masks;
  2. the displacement of the new mask edge (the new mask brought back into the 480 x 640 frame, `masks_480.zip`) against the base mask edge at the boundary points of the base mask, in mm (+ = the new mask is larger):
       heel end   boundary within 15 mm of the projected heel end point, outward normal within 60 deg of the backward axis
       toe end    boundary within 15 mm of the projected toe end point, outward normal within 60 deg of the forward axis
       sides      boundary between 0.2 and 0.8 of the foot length, outward normal within 20 deg of perpendicular to the axis
     (the displacement is the difference of the signed distance maps of the base and the new mask sampled at the base boundary points, so the half-pixel of the boundary pixels cancels).
There is no truth for C5 here: the numbers say where the edge moved relative to the current masks, not whether it moved to the right place (rigid objects: `sam_native_eval.py --set rigid`, left-right / top-bottom edges).

    python scripts/sam_native_ends.py --data <FootTriRecon-data> --sam <folder with masks_480.zip> --out-json <file>
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from b4_run_c5 import camera_from_entry  # noqa: E402
from direct_measure.hull import Silhouette  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
END_R_MM = 15.0
END_COS = np.cos(np.radians(60.0))
SIDE_SIN = np.sin(np.radians(20.0))
OUTLIER_MM = 3.0      # a view whose mean displacement at a class exceeds this is a changed segmentation (a leak or a cut), not an edge shift: listed, and left out of the `without_outliers` statistics


def masks_of(path, keys):
    z = zipfile.ZipFile(path)
    return {k: cv2.imdecode(np.frombuffer(z.read(f'{k}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for k in keys}


def boundary_points(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(float)
    h, w = mask.shape
    keep = (c[:, 0] > 3) & (c[:, 0] < w - 4) & (c[:, 1] > 3) & (c[:, 1] < h - 4)
    return c[keep]


def per_view(base, new, cam, heel, toe):
    uh, ut = (cam.project(np.array([heel, toe], float))[0])
    ax = ut - uh
    L = float(np.linalg.norm(ax))
    ax /= L
    mm = float(cam.t[2] / cam.K[0, 0])
    P = boundary_points(base)
    sb, sn = Silhouette(base, pad=40), Silhouette(new, pad=40)
    d = (sn.signed_distance(P) - sb.signed_distance(P)) * mm          # + = the new mask edge lies outside the base edge (signed distance is + inside: a larger mask reads larger)
    n = sb.outward_normals(P)
    along = n @ ax
    tau = (P - uh) @ ax
    r = END_R_MM / mm
    cls = dict(heel=(np.linalg.norm(P - uh, axis=1) <= r) & (-along >= END_COS),
               toe=(np.linalg.norm(P - ut, axis=1) <= r) & (along >= END_COS),
               side=(np.abs(along) <= SIDE_SIN) & (tau >= 0.2 * L) & (tau <= 0.8 * L))
    out = dict(axis_angle_to_long_side_deg=float(np.degrees(np.arccos(abs(ax[1])))), foot_length_px=L, mm_per_px=mm)
    for k, m in cls.items():
        out[k] = dict(n=int(m.sum()), mean_mm=float(np.mean(d[m])) if m.sum() >= 5 else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--sam', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--inputs', default='derived/c5/b4_inputs')
    ap.add_argument('--b4', default='derived/c5/b4/sam/direct_measurements.json', help='B4 records of the base masks (landmarks3d)')
    a = ap.parse_args()
    data = Path(a.data)
    cams = json.loads((data / a.inputs / 'cameras.json').read_text())['cameras']
    b4 = json.loads((data / a.b4).read_text())
    groups = [g for g in sorted(cams) if g in b4 and 'direct' in b4[g]]
    keys = [f'{g}/{v}' for g in groups for v in VIEWS]
    base = masks_of(data / a.inputs / 'masks_sam_leg.zip', keys)
    new = masks_of(Path(a.sam) / 'masks_480.zip', keys)
    rows = {}
    for g in groups:
        lm = b4[g]['direct']['landmarks3d']
        for v in VIEWS:
            rows[f'{g}/{v}'] = per_view(base[f'{g}/{v}'], new[f'{g}/{v}'], camera_from_entry(cams[g][v]), lm['pternion'], lm['acropodion'])
    summ = {}
    ang = np.array([r['axis_angle_to_long_side_deg'] for r in rows.values()])
    summ['axis_angle_to_long_side_deg'] = dict(median=float(np.median(ang)), within_30=int((ang <= 30).sum()), between_30_60=int(((ang > 30) & (ang <= 60)).sum()), over_60=int((ang > 60).sum()), n=len(ang),
                                              by_view={v: dict(median=float(np.median([r['axis_angle_to_long_side_deg'] for k, r in rows.items() if k.endswith('/' + v)]))) for v in VIEWS})
    for c in ('heel', 'toe', 'side'):
        items = [(k, r[c]['mean_mm']) for k, r in rows.items() if r[c]['mean_mm'] is not None]
        x = np.array([v for _, v in items])
        keep = np.abs(x) <= OUTLIER_MM
        y = x[keep]
        summ[c] = dict(n_views=int(len(x)), median=float(np.median(x)), mean_all=float(x.mean()), sd_all=float(x.std(ddof=1)),
                       outliers=[dict(view=k, mean_mm=v) for k, v in items if abs(v) > OUTLIER_MM],
                       without_outliers=dict(n_views=int(len(y)), mean=float(y.mean()), sd=float(y.std(ddof=1)), abs_mean=float(np.abs(y).mean()), abs_median=float(np.median(np.abs(y)))),
                       by_view={v: dict(n=int(len(z)), mean=float(np.mean(z)) if len(z) else None) for v in VIEWS for z in [[val for k, val in items if k.endswith('/' + v) and abs(val) <= OUTLIER_MM]]})
    Path(a.out_json).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
