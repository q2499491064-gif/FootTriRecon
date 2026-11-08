"""Correction 1 of the A2 ends block (the block extended downward to the ground) on the rigid objects with caliper truth.  CPU, no scan.

The rigid solids have no heel or toe, but B4 gives their two axis end points like those of a foot (`measure_direct` on the SAM masks: `landmarks` pternion and acropodion, projected into every view).  Around them the same
ends-only masks as for the feet are made (block 60 mm, `end_block_weights`), in two forms: the square block (the current A2 ends mask) and the block extended to the ground (`--block-to-ground` of the foot scripts).  The edge offset
delta of the known solid is read as in `a2_rigid_eval.py` (poses fixed at the poses fitted to the base SAM masks, reading B = exact distance of the model outline to the mask boundary, negative = mask thin), here on the
model outline points that lie on contour samples of the ground block with weight > 0.5 (the region the corrected block can act on), for the base mask, the whole-contour A2, the current ends mask and the ground ends mask.

Criterion (decision thread, 2026-10-24): the residual of the ground block is not larger than that of the current A2 ends mask.  Read as: |mean delta| over the usable views with at least `MIN_POINTS` outline points in the region,
pooled and per object, and the mean |delta| per view; reported next to the whole-contour A2.  `--masks` is the base mask zip (default `derived/rigid/sam/masks_sam.zip`: the SAM masks; a re-segmentation can be put there) and
`--b4-masks` the 480 x 640 masks B4 reads for the end points (default: the same).

    python scripts/a2_rigid_ends_eval.py --data <FootTriRecon-data> --out <dir> [--masks <zip>]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from a2_rigid_eval import mask_zip, to_rect  # noqa: E402
from b4_run_c5 import BOX, SIGMA_PX, camera_from_entry  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.edge_relocate import end_block_weights, relocate_edge  # noqa: E402
from direct_measure.exact_edge import ExactEdge  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from rigid_b4_eval import kind_of, model_outline  # noqa: E402
from sam_native_frames import affine, camera_of_frame, photos_rigid, rectified, rotate_back  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
NEAR_PX = 2.0               # an outline point belongs to the contour sample nearest to it only if that sample is within this distance
MIN_POINTS = 10             # outline points in the region needed for a view to count
USABLE_EXTRA = 0.01         # as a2_rigid_eval: views whose base mask takes >= 1 % of the area outside the model are the shadow failures of the earlier report
BLOCK_MM = 60.0
NAMES = ('base', 'a2', 'ends60', 'ends60_ground')


def b4_ends(cams, masks, info):
    """(pternion, acropodion) of B4 on the 480 x 640 masks of a group, in the working frame (mm), and the B4 flags."""
    contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
    sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
    p = Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd)
    hull = VisualHull(cams, [Silhouette(m, pad=60) for m in masks])
    r = measure_direct(cams, None, contours, 1, p, hull=hull, bounds=False)
    lm = r['landmarks']
    return np.array([lm['pternion'], lm['acropodion']], float), list(r['qc']['flags'])


def stat(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else None, mean_abs=float(np.abs(x).mean()), max_abs=float(np.abs(x).max())) if len(x) else dict(n=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--masks', default='derived/rigid/sam/masks_sam.zip', help='base masks (480 x 640 frame of the chain), relative to --data')
    ap.add_argument('--b4-masks', default=None, help='masks B4 reads for the end points (default: --masks)')
    ap.add_argument('--block-mm', type=float, default=BLOCK_MM)
    ap.add_argument('--half-band-mm', type=float, default=3.0)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = data / 'derived/rigid/b4_inputs'
    cams480 = json.loads((inputs / 'cameras.json').read_text())['cameras']
    info = json.loads((inputs / 'groups.json').read_text())
    fit = json.loads((data / 'derived/rigid/eval/rigid_eval_sam.json').read_text())['groups']
    prev = json.loads((data / 'derived/a2_edge_relocate/rigid/a2_rigid_eval.json').read_text())['rows']
    photos = photos_rigid(data)
    masks_zip = data / a.masks
    b4_zip = data / (a.b4_masks or a.masks)
    rows = {}
    for g in sorted(cams480):
        kind = kind_of(g)
        pose = fit[g]['fit']['pose']
        p = (pose[0], pose[1], np.radians(pose[2]))
        frame = info[g]['frame']
        m480 = np.array(frame['resize']['matrix'], float)
        cams_b4 = [camera_from_entry(cams480[g][v]) for v in VIEWS]
        try:
            ends, b4_flags = b4_ends(cams_b4, [mask_zip(b4_zip, f'{g}/{v}').astype(np.uint8) * 255 for v in VIEWS], info[g])
        except Exception as e:                      # noqa: BLE001
            print(g, 'B4 failed:', repr(e), flush=True)
            for v in VIEWS:
                rows[f'{g}/{v}'] = dict(kind=kind, ok=False, reason='B4 failed: ' + repr(e))
            continue
        for v in VIEWS:
            key = f'{g}/{v}'
            img = cv2.imdecode(np.fromfile(str(photos[g][v]), np.uint8), cv2.IMREAD_COLOR)
            img = rotate_back(img, g, v, info[g].get('portrait_hypothesis'))
            rect = rectified(img, frame)
            h, w = rect.shape[:2]
            cj = camera_of_frame(cams480[g][v], m480, affine(1.0, 1.0))
            cj['width'], cj['height'] = int(w), int(h)
            cam = camera_from_entry(cj)
            base_rect = to_rect(mask_zip(masks_zip, key), m480, (w, h))
            mm_px = float((cam.R @ np.array([pose[0], pose[1], 30.0]) + cam.t)[2] / cam.f)
            uv = cam.project(ends)[0]
            ground = cam.project(ends * np.array([1.0, 1.0, 0.0]))[0]
            rec = dict(kind=kind, mm_per_px=mm_px, usable=bool(prev[key]['base']['extra_area_frac'] < USABLE_EXTRA), end_height_mm=[float(ends[0][2]), float(ends[1][2])],
                       block_extension_mm=[float(np.linalg.norm(ground[i] - uv[i]) * mm_px) for i in range(2)], b4_flags=b4_flags)
            runs = {}
            for name, wts in (('a2', None), ('ends60', end_block_weights(uv, mm_px, a.block_mm)), ('ends60_ground', end_block_weights(uv, mm_px, a.block_mm, ground_px=ground))):
                runs[name] = relocate_edge(rect, base_rect, mm_px, half_band_mm=a.half_band_mm, weights=wts)
            if not all(r['ok'] for r in runs.values()):
                rec.update(ok=False, reason='A2 failed: ' + ','.join(f'{n}:{r["reason"]}' for n, r in runs.items() if not r['ok']))
                rows[key] = rec
                print(key, rec['reason'], flush=True)
                continue
            gr = runs['ends60_ground']
            pts, _ = model_outline(cam, kind, p, n=720)
            d, idx = cKDTree(gr['points']).query(pts)
            in_ground = (gr['weights'][idx] > 0.5) & (d <= NEAR_PX)
            in_square = (runs['ends60']['weights'][idx] > 0.5) & (d <= NEAR_PX)
            rec.update(ok=True, n_outline=int(len(pts)), n_points_ground=int(in_ground.sum()), n_points_square=int(in_square.sum()), block_share_ground=float(np.mean(gr['weights'] > 0.5)),
                       block_share_square=float(np.mean(runs['ends60']['weights'] > 0.5)))
            masks = dict(base=base_rect, a2=runs['a2']['mask'], ends60=runs['ends60']['mask'], ends60_ground=gr['mask'])
            if in_ground.sum() >= 3:
                for n, m in masks.items():
                    ee = ExactEdge(m)
                    rec[n] = float(np.median(ee.signed_distance(pts[in_ground])) * mm_px)
                    rec[n + '_all'] = float(np.median(ee.signed_distance(pts)) * mm_px)
            rows[key] = rec
            print(key, f"points in the ground block {int(in_ground.sum())} (square {int(in_square.sum())}) of {len(pts)}", ' '.join(f"{n} {rec[n]:+.2f}" for n in NAMES if n in rec), flush=True)
    summ = {}
    for label, kinds in (('all', ('cube', 'cuboid', 'pentagon', 'cylinder')), ('red', ('cube', 'cuboid', 'pentagon')), ('cube', ('cube',)), ('cuboid', ('cuboid',)), ('pentagon', ('pentagon',)), ('cylinder', ('cylinder',))):
        use = [k for k, r in rows.items() if r.get('ok') and r['kind'] in kinds and r['usable'] and r['n_points_ground'] >= MIN_POINTS and 'base' in r]
        summ[label] = dict(n_views=len(use), views=use, **{n: stat([rows[k][n] for k in use]) for n in NAMES})
    verdict = {}
    for label in ('all', 'red'):
        s = summ[label]
        if s['n_views']:
            m_new, m_old = s['ends60_ground']['mean'], s['ends60']['mean']
            verdict[label] = dict(mean_new=m_new, mean_old=m_old, mean_a2_whole=s['a2']['mean'], mean_abs_new=s['ends60_ground']['mean_abs'], mean_abs_old=s['ends60']['mean_abs'],
                                  ok_abs_mean=bool(abs(m_new) <= abs(m_old) + 1e-9), ok_mean_abs=bool(s['ends60_ground']['mean_abs'] <= s['ends60']['mean_abs'] + 1e-9))
    ext = np.array([r['block_extension_mm'] for r in rows.values() if r.get('ok')], float)
    summ['block_extension_mm'] = {name: dict(n_views=int((ext[:, i] > 0.5).sum()), of=int(len(ext)), mean_of_extended=float(ext[ext[:, i] > 0.5, i].mean()) if (ext[:, i] > 0.5).any() else None, max=float(ext[:, i].max()))
                                  for i, name in enumerate(('heel', 'toe'))} if len(ext) else None
    summ['verdict'] = verdict
    (out / 'a2_rigid_ends_eval.json').write_text(json.dumps(dict(summary=summ, limits=dict(near_px=NEAR_PX, min_points=MIN_POINTS, block_mm=a.block_mm), masks=a.masks, rows=rows), indent=1))
    L = ['# A2 ends block extended to the ground: rigid objects', '',
         f"Reading B (exact distance), delta in mm on the outline points inside the ground block (weight > 0.5), negative = mask thin.  Views with >= {MIN_POINTS} such points, usable (no shadow failure of the earlier report).", '',
         '| objects | views | base | A2 whole contour | ends 60 (current) | ends 60 to the ground | mean abs: current / ground |', '|---|---:|---:|---:|---:|---:|---|']
    for label, s in summ.items():
        if label in ('block_extension_mm', 'verdict'):
            continue
        L.append(f"| {label} | {s['n_views']} | " + ' | '.join((f"{s[n]['mean']:+.2f}" if s[n]['n'] else '-') for n in NAMES) + f" | " + (f"{s['ends60']['mean_abs']:.2f} / {s['ends60_ground']['mean_abs']:.2f}" if s['n_views'] else '-') + ' |')
    L.append('')
    for label, v in verdict.items():
        L.append(f"{label}: |mean delta| ground {abs(v['mean_new']):.2f} against current {abs(v['mean_old']):.2f} mm: {'not larger' if v['ok_abs_mean'] else 'LARGER'}; mean |delta| per view {v['mean_abs_new']:.2f} against {v['mean_abs_old']:.2f}: {'not larger' if v['ok_mean_abs'] else 'LARGER'}.")
    L += ['', 'Per view (outline points in the ground block / square block, delta of base / A2 / ends 60 / ends 60 to the ground):', '', '| view | usable | points ground / square | end heights (mm) | extension (mm) | base | A2 | ends 60 | ground |', '|---|---|---|---|---|---:|---:|---:|---:|']
    for k, r in rows.items():
        if not r.get('ok'):
            L.append(f"| {k} | | failed: {r.get('reason')} | | | | | | |")
            continue
        L.append(f"| {k} | {'yes' if r['usable'] else 'no'} | {r['n_points_ground']} / {r['n_points_square']} | {r['end_height_mm'][0]:.0f} / {r['end_height_mm'][1]:.0f} | {r['block_extension_mm'][0]:.1f} / {r['block_extension_mm'][1]:.1f} | "
                 + ' | '.join((f"{r[n]:+.2f}" if n in r else '-') for n in NAMES) + ' |')
    (out / 'a2_rigid_ends_eval.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[:16]))


if __name__ == '__main__':
    main()
