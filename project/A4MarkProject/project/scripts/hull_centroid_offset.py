"""How far the footprint centroid of the B4 visual hull is from the footprint centroid of the true scan, measured where the truth is known (v2, decision thread 2026-10-19) -> <out>/hull_centroid_offset.json (+ .md).

`measurement.sheet_registration.check_plausibility` sets the footprint centroid of the registered scan against the footprint centroid of the B4 hull of the same photos (areas of the convex hulls of the vertices / grid points below
30 mm, along and across the principal axis of the hull footprint, positive toward the toes / to the left).  The first limits (3 mm across, 6 mm along, 2 degrees) were set without knowing how the hull footprint itself sits against a scan
of the same foot: the first real test (P01 left foot) suggested a systematic shift along the axis.  Here the question is asked where the answer is known.  For every Foot3D case (3-view subsets of C2, SAM masks, the dataset
cameras, scan co-registered by the dataset) the hull is built exactly as `scripts/b4_reference_foot.py` builds it for a group and compared with the footprint of the truth scan by the same `check_plausibility` the registration uses
(R = identity: the truth scan is in the frame of the cameras): `along_mm`, `lateral_mm`, `angle_deg` are scan minus hull, the numbers the check compares with its limits.

    python scripts/hull_centroid_offset.py --data <FootTriRecon-data> [--records derived/b4/foot3d/records] [--inputs derived/c2_foot3d/b4_inputs] --out <dir> [--drop 0042]

Cases whose hull is not reliable by `b4_reference_reasons` are listed but are not in the statistics of the reliable hull (the check never uses their hull).  Rule (`limits_from_offsets`, decision thread 2026-10-19): no offset is taken off; the limit of a direction is three times
the root mean square of the differences about zero, not below 3 mm; the angle limit stays 2 degrees unless the SD of the angle between the hull axis and the truth axis exceeds 1 degree (then three times that SD).  Nothing here reads a P01 / P02 / P03 value.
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
from direct_measure.hull import Silhouette, VisualHull, coarse_footprint  # noqa: E402
from measurement import sheet_registration as shr  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from b4_eval_foot3d import BOX, camera_from_entry, canonical  # noqa: E402
from b4_reference_foot import SIL_PAD, angle_deg, hull_footprint  # noqa: E402

SCHEMA = 'hull_centroid_offset/1'
MIN_LIMIT_MM = 3.0                    # the limit of a direction is never below this
SD_FACTOR = 3.0
ANGLE_KEEP_DEG = 2.0                  # the angle limit stays this unless the axis of the hull itself scatters more than ANGLE_SD_KEEP_DEG
ANGLE_SD_KEEP_DEG = 1.0


def case_offset(data, inputs, sid, rec, mask_set='sam'):
    """One Foot3D case: the hull reference of its 3-view subset (working frame of B4), the truth footprint, and the numbers of `check_plausibility` between them."""
    b4 = os.path.join(data, inputs)
    cam_all = json.load(open(os.path.join(b4, 'cameras.json'), encoding='utf-8'))['cameras'][sid]
    ids = rec['views']
    delta = np.array(rec['delta'], float)
    cams0 = [camera_from_entry(cam_all[i]) for i in ids]
    cams, delta_c = canonical(cams0, float(delta[2]))
    assert np.allclose(delta_c, delta, atol=1e-6), (sid, delta_c, delta)
    with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip' if mask_set == 'sam' else 'masks_focus_rot3.zip')) as z:
        masks = []
        for i in ids:
            name = [n for n in z.namelist() if n.endswith(f'{sid}/{i}.png')][0]
            masks.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
    hull = VisualHull(cams, [Silhouette(m, pad=SIL_PAD) for m in masks])
    coarse = coarse_footprint(hull, BOX)
    pts = hull_footprint(hull, BOX)
    d = rec['direct']
    b4_axis = np.asarray(d['axis'], float)
    flags = list(d['qc']['flags'])
    hull_axis = np.asarray(coarse['axis'], float)
    reasons = shr.b4_reference_reasons(flags, coarse['oriented_by'], len(pts), angle_deg(b4_axis, hull_axis))
    c, ax = shr.polygon_moments(pts[:, :2])
    ax = ax if float(ax @ b4_axis[:2]) >= 0.0 else -ax
    ref = dict(kind='b4_hull', centroid=c.tolist(), heel_to_toe=ax.tolist())
    V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
    V = np.asarray(V, float) * 1000.0 - delta
    pl = shr.check_plausibility(np.eye(2), np.zeros(2), V, F, rec['side'], ref)
    tc, tax = shr.footprint_frame(V, ax)
    signed = float(np.degrees(np.arctan2(ax[0] * tax[1] - ax[1] * tax[0], ax @ tax)))
    tp = shr.footprint_points(V)
    ends = dict(hull=[float(v) for v in np.quantile(pts[:, :2] @ ax, [0.0, 1.0])], truth=[float(v) for v in np.quantile(tp @ ax, [0.0, 1.0])])        # heel and toe end of the two footprints along the hull axis
    return dict(sid=sid, side=rec['side'], n_views=len(ids), reliable=not reasons, reasons=reasons, b4_flags=flags, oriented_by=coarse['oriented_by'], n_footprint_points=int(len(pts)),
                hull_centroid=[float(x) for x in c], truth_centroid=[float(x) for x in tc], hull_axis=[float(x) for x in ax], truth_axis=[float(x) for x in tax],
                ends_along_mm=ends, along_mm=pl['along_mm'], lateral_mm=pl['lateral_mm'], centroid_distance_mm=pl['centroid_distance_mm'], angle_deg=pl['angle_deg'], angle_signed_deg=signed,
                truth_z_min_mm=float(V[:, 2].min()))


def rigid_offsets(data, prep='derived/rigid/b4_inputs', masks='derived/rigid/sam/masks_sam.zip', fit='derived/rigid/eval/rigid_eval_sam.json'):
    """The same comparison on the rigid objects (9 groups of 3 views on the A4 sheet, SAM masks, the cameras of the foot photographs): the hull footprint centroid of the three masks against the centre of the solid fitted to the
    silhouettes (`derived/rigid/eval`: the centre of the footprint of a box, a pentagon prism or a lying cylinder).  The objects have no heel-to-toe: the offset is given in the page frame, `along_page_mm` toward the top of the page
    (where the toes point in the photographs of the feet, S1 +Y) and `lateral_page_mm` to the left of that (S1 -X), `distance_mm` the length.  The pose is a fit to the masks of the same photographs, not an independent truth."""
    from b4_run_c5 import VIEWS, camera_from_entry
    b4 = os.path.join(data, prep)
    cams_json = json.load(open(os.path.join(b4, 'cameras.json'), encoding='utf-8'))['cameras']
    poses = json.load(open(os.path.join(data, fit), encoding='utf-8'))['groups']
    rows = []
    with zipfile.ZipFile(os.path.join(data, masks)) as z:
        for g in sorted(cams_json):
            cams = [camera_from_entry(cams_json[g][v]) for v in VIEWS]
            ms = [cv2.imdecode(np.frombuffer(z.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for v in VIEWS]
            hull = VisualHull(cams, [Silhouette(m, pad=SIL_PAD) for m in ms])
            pts = hull_footprint(hull, ((-40.0, 250.0), (-40.0, 340.0)))
            c, _ = shr.polygon_moments(pts[:, :2])
            pose = np.asarray(poses[g]['fit']['pose'][:2], float)
            d = pose - c
            rows.append(dict(group=g, kind=poses[g]['kind'], hull_centroid=[float(v) for v in c], solid_centre=[float(v) for v in pose], dx_mm=float(d[0]), dy_mm=float(d[1]),
                             along_page_mm=float(d[1]), lateral_page_mm=float(-d[0]), distance_mm=float(np.linalg.norm(d))))
    return rows


def _sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def limits_from_offsets(rows, min_limit=MIN_LIMIT_MM, factor=SD_FACTOR):
    """The limits from the reliable cases of `rows`: -> dict(n, along: dict(mean_mm, se_mm, sd_mm, rms_mm, limit_mm, ...), lateral: ..., angle: dict(mean_deg, sd_deg, limit_deg), rule).  No offset is taken off (decision thread
    2026-10-19: the mean along the axis of the Foot3D camera layout is not shown to hold for S1 photographs, see the rigid objects); the limit of a direction is `factor` x the root mean square of the differences about zero,
    not below `min_limit`.  Mean and standard error are given as information."""
    r = [x for x in rows if x['reliable']]
    n = len(r)
    out = dict(n=n)
    for key in ('along', 'lateral'):
        v = np.array([x[f'{key}_mm'] for x in r], float)
        rms = float(np.sqrt((v ** 2).sum() / (n - 1)))
        out[key] = dict(mean_mm=float(v.mean()), sd_mm=_sd(v), se_mm=float(_sd(v) / np.sqrt(n)), rms_mm=rms, limit_mm=float(max(min_limit, factor * rms)), min_mm=float(v.min()), max_mm=float(v.max()))
    a = np.array([x['angle_signed_deg'] for x in r], float)
    sd = _sd(a)
    out['angle'] = dict(mean_deg=float(a.mean()), sd_deg=sd, limit_deg=float(ANGLE_KEEP_DEG if sd <= ANGLE_SD_KEEP_DEG else factor * sd),
                        unsigned_max_deg=float(np.abs(a).max()), keep_deg=ANGLE_KEEP_DEG, keep_if_sd_at_most_deg=ANGLE_SD_KEEP_DEG)
    out['rule'] = (f'per direction (along, across the foot axis): the limit is {factor} x the root mean square of the differences about zero (no offset is taken off), not below {min_limit} mm; the angle limit is '
                   f'{ANGLE_KEEP_DEG} deg unless the SD of the angle between hull axis and truth axis is above {ANGLE_SD_KEEP_DEG} deg (then {factor} x SD)')
    return out


def markdown(res):
    L = ['# Hull footprint centroid against the truth scan (Foot3D)', '',
         'scan minus hull, the numbers `check_plausibility` compares with its limits: along (positive toward the toes), lateral (positive to the left of heel-to-toe), angle between the principal axes of the two footprints.', '',
         '| case | side | hull reliable | along mm | lateral mm | angle deg (signed) | b4 flags |', '|---|---|---|---:|---:|---:|---|']
    for x in res['cases']:
        L.append(f"| {x['sid']} | {x['side']} | {'yes' if x['reliable'] else 'no: ' + ', '.join(x['reasons'])} | {x['along_mm']:+.2f} | {x['lateral_mm']:+.2f} | {x['angle_signed_deg']:+.2f} | {', '.join(x['b4_flags'])} |")
    s = res['stats']
    L += ['', f"Reliable-hull cases: {s['n']} of {len(res['cases'])}.", '',
          '| | mean | SE | SD | min | max | RMS about zero | limit |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, name in (('along', 'along mm'), ('lateral', 'lateral mm')):
        t = s[key]
        L.append(f"| {name} | {t['mean_mm']:+.2f} | {t['se_mm']:.2f} | {t['sd_mm']:.2f} | {t['min_mm']:+.2f} | {t['max_mm']:+.2f} | {t['rms_mm']:.2f} | {t['limit_mm']:.2f} |")
    t = s['angle']
    L += [f"| angle deg (signed) | {t['mean_deg']:+.2f} | | {t['sd_deg']:.2f} | | | | {t['limit_deg']:.2f} |", '', s['rule'], '']
    ends = [(x['sid'], x['ends_along_mm']) for x in res['cases'] if x['reliable']]
    if ends:
        heel = np.array([e['hull'][0] - e['truth'][0] for _, e in ends])
        toe = np.array([e['hull'][1] - e['truth'][1] for _, e in ends])
        L += ['Hull ends against the truth footprint ends (hull minus truth along the hull axis, reliable cases; positive = the hull reaches further toward the toes): '
              f'heel end mean {heel.mean():+.2f} mm (SD {heel.std(ddof=1):.2f}), toe end mean {toe.mean():+.2f} mm (SD {toe.std(ddof=1):.2f}).', '']
    if res.get('rigid'):
        r = res['rigid']
        al, la = np.array([x['along_page_mm'] for x in r]), np.array([x['lateral_page_mm'] for x in r])
        L += ['## Rigid objects (extra points, not in the statistics above)', '',
              'Centre of the solid fitted to the silhouettes minus footprint centroid of the hull of the same three SAM masks, in the page frame (along: toward the top of the page, where the toes point; lateral: to the left of that).  '
              'The pose is a fit to the masks of the same photographs.', '', '| group | along mm | lateral mm |', '|---|---:|---:|']
        L += [f"| {x['group']} | {x['along_page_mm']:+.2f} | {x['lateral_page_mm']:+.2f} |" for x in r]
        L += ['', f"along mean {al.mean():+.2f} (SD {al.std(ddof=1):.2f}), lateral mean {la.mean():+.2f} (SD {la.std(ddof=1):.2f}), n = {len(r)}.", '']
    return '\n'.join(L)


def main(argv=None):
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--records', default='derived/b4/foot3d/records', help='folder (relative to --data) of the <case>_sam.json records of b4_eval_foot3d.py (side, views, delta, axis, QC flags)')
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--drop', nargs='*', default=['0042'], help='cases left out (0042: mask_anomaly, as in the E1 evaluation)')
    ap.add_argument('--masks', choices=['sam', 'focus'], default='sam')
    ap.add_argument('--rigid', action='store_true', help='also the rigid objects of derived/rigid (hull centroid against the centre of the fitted solid)')
    a = ap.parse_args(argv)
    kind = a.masks
    names = sorted(f[:-len(f'_{kind}.json')] for f in os.listdir(os.path.join(a.data, a.records)) if f.endswith(f'_{kind}.json'))
    rows = []
    for sid in names:
        if sid in a.drop:
            continue
        rec = json.load(open(os.path.join(a.data, a.records, f'{sid}_{kind}.json'), encoding='utf-8'))
        if 'direct' not in rec:
            print(sid, 'no B4 record, left out')
            continue
        x = case_offset(a.data, a.inputs, sid, rec, kind)
        rows.append(x)
        print(f"{sid} {x['side']:5s} reliable={x['reliable']!s:5s} along {x['along_mm']:+6.2f} lateral {x['lateral_mm']:+6.2f} angle {x['angle_signed_deg']:+5.2f}", flush=True)
    res = dict(schema=SCHEMA, masks=kind, dropped=a.drop, cases=rows, stats=limits_from_offsets(rows),
               by_side={s: limits_from_offsets([x for x in rows if x['side'] == s]) for s in ('left', 'right') if any(x['side'] == s and x['reliable'] for x in rows)},
               all_cases=limits_from_offsets([dict(x, reliable=True) for x in rows]))
    if a.rigid:
        res['rigid'] = rigid_offsets(a.data)
        for x in res['rigid']:
            print(f"{x['group']:16s} solid centre - hull: along page {x['along_page_mm']:+6.2f} lateral {x['lateral_page_mm']:+6.2f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'hull_centroid_offset.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False, default=float)
    with open(os.path.join(a.out, 'hull_centroid_offset.md'), 'w', encoding='utf-8') as fh:
        fh.write(markdown(res))
    print(markdown(res))
    return res


if __name__ == '__main__':
    main()
