"""A2 "ends only" on Foot3D Multiview: the SAM leg masks of the C2 three-view subsets with the edge relocated in the blocks around the heel and toe end points (`direct_measure/edge_relocate.py`).  CPU.

Foot3D has no paper sheet and no rectification: the photo is the 480 x 640 frame of the dataset camera (0.9-1.3 mm per pixel at the foot, JPEG), the base mask lives in the same frame, so the image is read as it is
(`relocate_edge` needs only the image, the mask and the scale at the object; the background colour is the ring 5-15 mm outside the mask, whatever is there).  Everything else is as in `a2_feet_masks.py --region ends`:
band +-3 mm, prior 1 mm, linear RGB, a contour sample keeps its shift only inside the square block of side `--end-block-mm` around the heel and toe end points of B4's own axis (the plain B4 records, projected into
the view), tapered with the 3 mm taper of the b_end correction; elsewhere the mask is the base mask exactly.  No scan, no truth and no free parameter is used.

    python scripts/a2_foot3d_masks.py --data <FootTriRecon-data> --b4-records <folder of <case>_sam.json of the plain B4 run> --end-block-mm 60 --out <dir>

`--toe-contact` (v3 candidate A2-TC, `direct_measure/toe_contact.py`): besides M2 (= the ends-only masks above) the toe-tip contact band with the shadow colour model (tc) and without the position prior (n0); `<out>/{m2,tc,n0}/masks_480.zip` and
`a2_views.json`, `<out>/toe_band.json` as in `a2_feet_masks.py --toe-contact`.  Foot3D has no board: no black squares.  The toe block is `--toe-block-mm` (60 mm, pre-set).

Output: `masks_480.zip` (`<case>/<view>.png`, 0/255, the frame and the file layout of `masks_sam_leg.zip` of `derived/c2_foot3d/b4_inputs`, usable as it), `a2_views.json` (per view the applied shift statistics and the
class means of the applied shift; views that B4 does not use because the mask covers < 2 % of the frame keep the base mask, flag `not_used_by_b4`).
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
from a2_feet_masks import added_part, added_summary, band_constants, class_shifts, object_scale, shift_record  # noqa: E402
from b4_eval_foot3d import camera_from_entry  # noqa: E402
from direct_measure.edge_relocate import END_BLOCK_MM, end_block_weights, relocate_edge  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.toe_contact import relocate_band  # noqa: E402


def working_camera(entry, delta):
    """The dataset camera in the working frame of B4 (the world moved by `delta`, as `b4_eval_foot3d.canonical` does)."""
    k = camera_from_entry(entry)
    return Camera(k.K, k.dist, k.R, k.t + k.R @ np.asarray(delta, float), k.size)


def ends_mask(image_bgr, base, cam, ends_xyz, block_mm, half_band_mm=3.0, prior_mm=1.0, to_ground=False):
    """(mask, record) of one view: `base` bool mask of the image's size, `cam` the working-frame camera, `ends_xyz` the (heel, toe) points of B4 in the working frame (mm).  `to_ground`: the blocks are swept along the vertical
    from their end point to the end point dropped onto the sheet (`end_block_weights(ground_px=...)`); the record has the heights of the end points and the length of that vertical in the image either way."""
    mm_px = object_scale(cam, base)
    ends_xyz = np.asarray(ends_xyz, float)
    uv = cam.project(ends_xyz)[0]
    ground = cam.project(ends_xyz * np.array([1.0, 1.0, 0.0]))[0]
    r = relocate_edge(image_bgr, base, mm_px, half_band_mm=half_band_mm, prior_mm=prior_mm or None, weights=end_block_weights(uv, mm_px, block_mm, ground_px=ground if to_ground else None))
    rec = dict(mm_per_px=mm_px, end_height_mm=[float(ends_xyz[0][2]), float(ends_xyz[1][2])], block_extension_mm=[float(np.linalg.norm(ground[i] - uv[i]) * mm_px) for i in range(2)], ground_offset_mm=[[float(x) for x in (ground[i] - uv[i]) * mm_px] for i in range(2)])
    if not r['ok']:
        rec.update(ok=False, reason=r['reason'], flags=['a2_failed'])
        return base, rec
    sh = r['shift_px'] * mm_px
    rec.update(ok=True, median_shift_mm=float(np.median(sh)), mean_shift_mm=float(sh.mean()), sd_shift_mm=float(sh.std()), clear_share=r['n_ok'] / r['n_samples'], contrast=r['contrast'],
               band_limit_share=float(np.mean(np.abs(r['shift_px']) >= 0.9 * r['half_band_px'])), n_samples=r['n_samples'], end_block_share=float(np.mean(r['weights'] > 0.5)),
               classes=class_shifts(r['points'], r['normals'], sh, uv[0], uv[1], mm_px))
    if to_ground:
        rec['added_part'] = added_part(r, end_block_weights(uv, mm_px, block_mm), uv[0], uv[1], mm_px)
    return r['mask'], rec


def toe_contact_masks(image_bgr, base, cam, ends_xyz, block_mm, toe_block_mm, half_band_mm=3.0, **kw):
    """({variant: mask}, {variant: record}, band record) of one view for M2, tc and n0 (`relocate_band`)."""
    mm_px = object_scale(cam, base)
    uv = cam.project(np.asarray(ends_xyz, float))[0]
    r = relocate_band(image_bgr, base, mm_px, half_band_mm=half_band_mm, weights=end_block_weights(uv, mm_px, block_mm), toe_weights=end_block_weights(uv[1:2], mm_px, toe_block_mm), black=None, **kw)
    if not r['ok']:
        rec = dict(mm_per_px=mm_px, ok=False, reason=r['reason'], flags=['a2_failed'])
        return {n: base for n in ('m2', 'tc', 'n0')}, {n: rec for n in ('m2', 'tc', 'n0')}, dict(ok=False, reason=r['reason'])
    masks = {n: r['masks'][n] for n in ('m2', 'tc', 'n0')}
    recs = {}
    for n in masks:
        rec = shift_record(r['shifts'][n], mm_px, r, uv, None)
        rec['flags'] = r['flags'] if n == 'tc' else []
        recs[n] = rec
    return masks, recs, dict(ok=True, flags=r['flags'], **r['stats'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs', help='B4 input folder (cameras.json, three_view_subsets.json, masks_sam_leg.zip, frames_three_views.zip), relative to --data')
    ap.add_argument('--b4-records', required=True, help='folder of the plain B4 records <case>_sam.json (b4_eval_foot3d.py --kinds sam, no edge bias); gives the views B4 uses, the working frame and the end points')
    ap.add_argument('--end-block-mm', type=float, default=END_BLOCK_MM)
    ap.add_argument('--block-to-ground', action='store_true', help='sweep each end block along the vertical from its end point down to the end point dropped onto the sheet (z = 0); default: the square block')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', nargs='*', default=None)
    ap.add_argument('--toe-contact', action='store_true', help='A2-TC: also tc and n0 (needs --end-block-mm 60)')
    ap.add_argument('--toe-block-mm', type=float, default=60.0)
    a = ap.parse_args()
    inputs = Path(a.data) / a.inputs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = json.loads((inputs / 'cameras.json').read_text())['cameras']
    subsets = json.loads((inputs / 'three_view_subsets.json').read_text())
    zbase, zimg = zipfile.ZipFile(inputs / 'masks_sam_leg.zip'), zipfile.ZipFile(inputs / 'frames_three_views.zip')
    names = {n.split('/')[-2] + '/' + n.split('/')[-1]: n for n in zbase.namelist() if n.endswith('.png')}
    if a.toe_contact:
        for n in ('m2', 'tc', 'n0'):
            (out / n).mkdir(exist_ok=True)
        zouts = {n: zipfile.ZipFile(out / n / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED) for n in ('m2', 'tc', 'n0')}
        vviews, band_json = {n: {} for n in zouts}, {}
    else:
        zout = zipfile.ZipFile(out / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED)
    views = {}
    for sid in sorted(subsets):
        if a.cases and sid not in a.cases:
            continue
        rec = json.loads((Path(a.b4_records) / f'{sid}_sam.json').read_text())
        lm = rec['direct']['landmarks3d']
        ends = np.array([lm['pternion'], lm['acropodion']], float)
        for v in subsets[sid]['requested']:
            base = cv2.imdecode(np.frombuffer(zbase.read(names[f'{sid}/{v}.png']), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
            key = f'{sid}/{v}'
            if a.toe_contact:
                if v not in rec['views']:
                    nvr = dict(ok=False, reason='not used by B4', flags=['not_used_by_b4'])
                    masks_v, recs_v, band_v = {n: base for n in zouts}, {n: nvr for n in zouts}, dict(ok=False, reason='not used by B4')
                else:
                    img = cv2.imdecode(np.frombuffer(zimg.read(f'{sid}/{v}.jpeg'), np.uint8), cv2.IMREAD_COLOR)
                    masks_v, recs_v, band_v = toe_contact_masks(img, base, working_camera(cams[sid][v], rec['delta']), ends, a.end_block_mm, a.toe_block_mm)
                for n, zz in zouts.items():
                    zz.writestr(f'{key}.png', cv2.imencode('.png', masks_v[n].astype(np.uint8) * 255)[1].tobytes())
                    vviews[n][key] = recs_v[n]
                band_json[key] = band_v
                print(key, 'not used' if not band_v['ok'] else f"band {band_v['n_band']}/{band_v['n_cond1']}  single/double/dark {band_v['census']['single']:.2f}/{band_v['census']['double']:.2f}/{band_v['census']['dark_edge']:.2f}  tc-m2 "
                      f"{(band_v.get('tc_minus_m2_mm') or {}).get('median')}  flags {band_v['flags']}", flush=True)
                continue
            if v not in rec['views']:
                new, vr = base, dict(ok=False, reason='not used by B4', flags=['not_used_by_b4'])
            else:
                img = cv2.imdecode(np.frombuffer(zimg.read(f'{sid}/{v}.jpeg'), np.uint8), cv2.IMREAD_COLOR)
                new, vr = ends_mask(img, base, working_camera(cams[sid][v], rec['delta']), ends, a.end_block_mm, to_ground=a.block_to_ground)
            zout.writestr(f'{key}.png', cv2.imencode('.png', new.astype(np.uint8) * 255)[1].tobytes())
            views[key] = vr
            print(key, 'not relocated: ' + str(vr.get('reason')) if not vr['ok'] else f"mm/px {vr['mm_per_px']:.2f}, median shift {vr['median_shift_mm']:+.2f} mm, clear {vr['clear_share']:.2f}, block share {vr['end_block_share']:.2f}", flush=True)
    if a.toe_contact:
        for n, zz in zouts.items():
            zz.close()
            (out / n / 'a2_views.json').write_text(json.dumps(dict(half_band_mm=3.0, prior_mm=1.0, region='ends', end_block_mm=a.end_block_mm, toe_block_mm=a.toe_block_mm, variant=n, views=vviews[n]), indent=1))
        (out / 'toe_band.json').write_text(json.dumps(dict(constants=band_constants(), options=dict(end_block_mm=a.end_block_mm, toe_block_mm=a.toe_block_mm), views=band_json), indent=1))
        return
    zout.close()
    ok = [r for r in views.values() if r['ok']]
    summ = dict(n_views=len(views), n_ok=len(ok), n_not_used=sum('not_used_by_b4' in r.get('flags', []) for r in views.values()), n_failed=sum('a2_failed' in r.get('flags', []) for r in views.values()),
                mm_per_px=dict(min=float(min(r['mm_per_px'] for r in ok)), max=float(max(r['mm_per_px'] for r in ok))))
    for c in ('heel', 'toe', 'side'):
        x = np.array([r['classes'][c]['mean_mm'] for r in ok if r['classes'][c]['mean_mm'] is not None])
        if len(x):
            summ[c] = dict(n_views=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else None)
    ext = np.array([r['block_extension_mm'] for r in ok if 'block_extension_mm' in r], float)
    if len(ext):                                                  # length of the vertical from the end point to its ground point (what --block-to-ground adds to the block), views with more than 0.5 mm
        summ['block_extension_mm'] = {name: dict(n_views=int((ext[:, i] > 0.5).sum()), of=int(len(ext)), mean_of_extended=float(ext[ext[:, i] > 0.5, i].mean()) if (ext[:, i] > 0.5).any() else None, max=float(ext[:, i].max())) for i, name in enumerate(('heel', 'toe'))}
    add = [r['added_part'] for r in ok if 'added_part' in r]
    if add:                                                       # the part the block to the ground adds, over the views, per end: samples, applied shift, samples facing the side of the foot
        summ['added_part'] = {name: added_summary([x[name] for x in add]) for name in ('heel', 'toe')}
        summ['added_part']['n_square_block'] = int(sum(x['n_square_block'] for x in add))
    (out / 'a2_views.json').write_text(json.dumps(dict(summary=summ, half_band_mm=3.0, prior_mm=1.0, region='ends', end_block_mm=a.end_block_mm, block_to_ground=bool(a.block_to_ground), views=views), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
