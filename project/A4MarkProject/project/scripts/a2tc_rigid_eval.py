"""Criterion R of the A2-TC analysis plan ("A2 两端延伸到趾尖贴地带", section 3): the toe-tip contact band rule on the rigid objects with caliper truth.  CPU, no scan.

The band rule is applied to the whole contour of the rigid solids (no toe end block: `toe_weights` None, and no ends restriction: M2 is A2 on the whole contour, so tc differs from A2 only inside the band); conditions 2
(0.5 mm from the convex hull), 3 (dark strip outside the A2 edge) and the black-square exclusion apply.  The edge offset delta of the known solid is read as in `a2_rigid_eval.py` (poses fixed at the poses fitted to
the base SAM masks, reading B = exact distance of the model outline to the mask boundary, negative = mask thin) but only on the model outline points that lie on a band segment of the contour (band weight > 0.5, nearest
contour sample within `NEAR_PX`), for the base mask, A2, tc and n0.

R: on the red objects (cube, cuboid, pentagon) the mean over the usable views of the band-segment delta of tc must satisfy |mean| <= 0.3 mm and be no worse than A2's by 0.1 mm (|mean tc| <= |mean A2| + 0.1); the black
cylinder is reported only (its chroma angle is unreliable by design).  R failing stops the candidate (no feet).  A view needs at least `MIN_POINTS` outline points on band segments to count.

    python scripts/a2tc_rigid_eval.py --data <FootTriRecon-data> --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from a2_rigid_eval import mask_zip, to_rect  # noqa: E402
from b4_run_c5 import camera_from_entry  # noqa: E402
from direct_measure.exact_edge import ExactEdge  # noqa: E402
from direct_measure.toe_contact import black_mask, relocate_band  # noqa: E402
from rigid_b4_eval import kind_of, model_outline  # noqa: E402
from sam_native_frames import affine, camera_of_frame, photos_rigid, rectified, rotate_back  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
RED = ('cube', 'cuboid', 'pentagon')
NEAR_PX = 2.0               # an outline point belongs to the band segment of the contour sample nearest to it only if that sample is within this distance
MIN_POINTS = 10             # outline points on band segments needed for a view to count (as the minimum of `offsets_at` for an edge class)
MEAN_LIMIT_MM = 0.3         # R: |mean delta of tc| on the band segments of the red objects
WORSE_MM = 0.1              # R: no worse than A2 by more than this
USABLE_EXTRA = 0.01         # as a2_rigid_eval: views whose base mask takes >= 1 % of the area outside the model are the shadow failures of the earlier report


def read_delta(mask, pts, mm_px):
    return float(np.median(ExactEdge(mask).signed_distance(pts)) * mm_px)


def stat(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else None, min=float(x.min()), max=float(x.max())) if len(x) else dict(n=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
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
    masks_zip = data / 'derived/rigid/sam/masks_sam.zip'
    rows = {}
    for g in sorted(cams480):
        kind = kind_of(g)
        pose = fit[g]['fit']['pose']
        p = (pose[0], pose[1], np.radians(pose[2]))
        frame = info[g]['frame']
        m480 = np.array(frame['resize']['matrix'], float)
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
            centre = np.array([pose[0], pose[1], 30.0])
            mm_px = float((cam.R @ centre + cam.t)[2] / cam.f)
            rec = dict(kind=kind, mm_per_px=mm_px, usable=bool(prev[key]['base']['extra_area_frac'] < USABLE_EXTRA))
            r = relocate_band(rect, base_rect, mm_px, half_band_mm=a.half_band_mm, weights=None, toe_weights=None, black=black_mask(cam, (w, h)))
            if not r['ok']:
                rec.update(ok=False, reason=r['reason'])
                rows[key] = rec
                print(key, 'failed:', r['reason'], flush=True)
                continue
            pts, _ = model_outline(cam, kind, p, n=720)
            d, idx = cKDTree(r['points']).query(pts)
            on_band = (r['w_band'][idx] > 0.5) & (d <= NEAR_PX)
            rec.update(ok=True, n_outline=int(len(pts)), n_band_points=int(on_band.sum()), n_band_samples=int(r['stats']['n_band']), flags=r['flags'], band_stats=r['stats'])
            if on_band.sum() >= 3:
                sel = pts[on_band]
                for name, m in (('base', base_rect), ('a2', r['masks']['m2']), ('tc', r['masks']['tc']), ('n0', r['masks']['n0'])):
                    rec[name] = read_delta(m, sel, mm_px)
                rec['a2_all'] = read_delta(r['masks']['m2'], pts, mm_px)
                rec['tc_all'] = read_delta(r['masks']['tc'], pts, mm_px)
            rows[key] = rec
            print(key, f"band points {int(on_band.sum())}/{len(pts)}", ' '.join(f"{n} {rec[n]:+.2f}" for n in ('base', 'a2', 'tc', 'n0') if n in rec), r['flags'], flush=True)
    summ = {}
    for label, kinds in (('red', RED), ('black', ('cylinder',))):
        use = [k for k, r in rows.items() if r['ok'] and r['kind'] in kinds and r['usable'] and r['n_band_points'] >= MIN_POINTS and 'tc' in r]
        summ[label] = dict(n_views=len(use), views=use, **{n: stat([rows[k][n] for k in use]) for n in ('base', 'a2', 'tc', 'n0')})
        per = {}
        for kd in kinds:
            u = [k for k in use if rows[k]['kind'] == kd]
            per[kd] = dict(n_views=len(u), **{n: stat([rows[k][n] for k in u]) for n in ('base', 'a2', 'tc', 'n0')})
        summ[label]['by_object'] = per
    red = summ['red']
    verdict = None
    if red['n_views']:
        m_tc, m_a2 = red['tc']['mean'], red['a2']['mean']
        verdict = dict(mean_tc=m_tc, mean_a2=m_a2, ok_mean=bool(abs(m_tc) <= MEAN_LIMIT_MM), ok_not_worse=bool(abs(m_tc) <= abs(m_a2) + WORSE_MM), passed=bool(abs(m_tc) <= MEAN_LIMIT_MM and abs(m_tc) <= abs(m_a2) + WORSE_MM))
    all_views = [k for k, r in rows.items() if r['ok']]
    summ['verdict_R'] = verdict
    summ['n_views_total'] = len(rows)
    summ['n_views_with_band_points'] = int(sum(1 for r in rows.values() if r.get('ok') and r['n_band_points'] >= MIN_POINTS))
    summ['n_views_usable'] = int(sum(1 for r in rows.values() if r.get('usable')))
    (out / 'a2tc_rigid_eval.json').write_text(json.dumps(dict(summary=summ, limits=dict(mean_limit_mm=MEAN_LIMIT_MM, worse_mm=WORSE_MM, min_points=MIN_POINTS, near_px=NEAR_PX), rows=rows), indent=1))
    L = ['# A2-TC criterion R: the band rule on the rigid objects', '',
         f"Reading B (exact distance), delta in mm on the band segments of the contour, negative = mask thin.  {summ['n_views_usable']} usable of {summ['n_views_total']} views, {summ['n_views_with_band_points']} with >= {MIN_POINTS} outline points on band segments.", '',
         '| objects | views | base | A2 | tc | n0 |', '|---|---:|---:|---:|---:|---:|']
    for label in ('red', 'black'):
        s = summ[label]
        L.append(f"| {label} | {s['n_views']} | " + ' | '.join((f"{s[n]['mean']:+.2f}" if s[n]['n'] else '-') for n in ('base', 'a2', 'tc', 'n0')) + ' |')
        for kd, d in s['by_object'].items():
            L.append(f"| &nbsp;&nbsp;{kd} | {d['n_views']} | " + ' | '.join((f"{d[n]['mean']:+.2f}" if d[n]['n'] else '-') for n in ('base', 'a2', 'tc', 'n0')) + ' |')
    L += ['']
    if verdict:
        L += [f"R (red objects): mean delta of tc {verdict['mean_tc']:+.2f} mm (limit |.| <= {MEAN_LIMIT_MM}), A2 on the same segments {verdict['mean_a2']:+.2f} mm; "
              f"|tc| <= |A2| + {WORSE_MM}: {'yes' if verdict['ok_not_worse'] else 'no'}.  **R {'passed' if verdict['passed'] else 'NOT passed'}**.", '']
    else:
        L += ['R: no red-object view has outline points on band segments: R cannot be read.', '']
    L += ['Per view (band segment points, delta of base / A2 / tc / n0):', '', '| view | usable | band points | base | A2 | tc | n0 | flags |', '|---|---|---:|---:|---:|---:|---:|---|']
    for k, r in rows.items():
        if not r['ok']:
            L.append(f"| {k} | | failed: {r['reason']} | | | | | |")
            continue
        L.append(f"| {k} | {'yes' if r['usable'] else 'no'} | {r['n_band_points']} | " + ' | '.join((f"{r[n]:+.2f}" if n in r else '-') for n in ('base', 'a2', 'tc', 'n0')) + f" | {', '.join(r['flags']) or '-'} |")
    (out / 'a2tc_rigid_eval.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[:20]))


if __name__ == '__main__':
    main()
