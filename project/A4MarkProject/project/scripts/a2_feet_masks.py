"""A2 on the foot photos: the SAM leg masks of a B4 input set with the edge relocated in a narrow band from the rectified photo (`direct_measure/edge_relocate.py`).  CPU.

For every view of every group: photo -> rectified portrait image (1080 x 1920, 0.2-0.3 mm per pixel at the foot) -> the base mask of the 480 x 640 frame brought into it -> `relocate_edge` -> the corrected mask, in the
rectified frame (`masks_hi.zip`) and brought back to the 480 x 640 frame of the chain (`masks_480.zip`: soft mask, 0.5 level, the form the chain takes as it is, like the `new480` masks of `sam_native/`).  A view whose
band has too few clear transitions keeps its base mask (flag `a2_failed`).

Output folder (same layout as `derived/sam_native/<set>_<mode>/`, so `sam_native_ends.py --sam <folder>` and the rest of that tool chain read it):
    masks_hi.zip, masks_480.zip   <group>/<view>.png, 0/255
    cameras_hi.json, frames_hi.json   the camera and the frame (A = identity) of the rectified image
    a2_views.json   per view: median / SD of the edge shift (mm, + = outward), share of samples with a clear transition, share at the limit of the band, and - with the B4 records of the base masks - the mean shift on
                    the heel end, the toe end and the sides (same classes as `sam_native_ends.py`: end = within 15 mm of the projected end point and the outward normal within 60 deg of the foot axis, sides = 0.2-0.8 of
                    the length with the normal within 20 deg of perpendicular)

    python scripts/a2_feet_masks.py --data <FootTriRecon-data> --b4-inputs derived/c5/b4_inputs --manifest MarkA4photos-new/manifest.json --b4-records derived/c5/b4/sam/direct_measurements.json --out <dir>
    python scripts/a2_feet_masks.py --data <FootTriRecon-data> --b4-inputs derived/p1scan_photo_compare/b4_inputs --manifest derived/p1scan_photo_compare/manifest.json \\
        --b4-records derived/p1scan_photo_compare/b4 --out <dir>

`--toe-contact` (v3 candidate A2-TC, analysis plan "A2 两端延伸到趾尖贴地带"; needs `--region ends --end-block-mm 60` and `--b4-records`): besides M2 (the ends-only masks) the toe-tip contact band is read with the
shadow colour model (tc) and without the position prior (n0, diagnostic), see `direct_measure/toe_contact.py`.  `<out>/{m2,tc,n0}/` each have `masks_hi.zip`, `masks_480.zip`, `cameras_hi.json`, `frames_hi.json`, `a2_views.json` (the
layout above, M2 is what `--region ends` alone gives, bit for bit), `<out>/toe_band.json` has per view the band counts, the census (profile classes, nail-edge candidates), the double / captured shares, the TC - M2 and N0 - M2
shift distributions, the dark-pixel share and the flags (`toe_band_shadow_capture`, `toe_band_marker_near`, `toe_band_empty`).  `--sensitivity` adds the sensitivity variants (`sens_*` folders, masks and statistics only);
`--census-only` runs the census alone (no mask files): `scripts/a2_toe_census.py` tabulates `toe_band.json`.

`--manifest`: the photo manifest (`groups[].group_id`, `groups[].views.<view>.path` relative to the manifest folder).  `--b4-records`: one JSON {group: {direct: {landmarks3d}}} or a folder of per-group JSONs
(`<group with / -> __>.json`); without it only the shift statistics over the whole contour are written.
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
from direct_measure.edge_relocate import END_BLOCK_MM, end_block_weights, relocate_edge  # noqa: E402
from direct_measure.toe_contact import black_mask, relocate_band  # noqa: E402
from sam_native_frames import affine, camera_of_frame, rectified, rotate_back, to_480  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
END_R_MM = 15.0
END_COS = np.cos(np.radians(60.0))
SIDE_SIN = np.sin(np.radians(20.0))
FOOT_PLANE_Z = 40.0           # height of the plane at which the scale of the view (mm per pixel) is taken


def photos_from_manifest(path):
    root = Path(path).parent
    m = json.loads(Path(path).read_text(encoding='utf-8'))
    return {g['group_id']: {v: root / x['path'] for v, x in g['views'].items() if v in VIEWS} for g in m['groups']}


def b4_landmarks(records, group):
    """(pternion, acropodion) of the B4 record of a group, or None."""
    if records is None:
        return None
    p = Path(records)
    if p.is_dir():
        f = p / (group.replace('/', '__') + '.json')
        if not f.exists():
            return None
        r = json.loads(f.read_text())
    else:
        r = json.loads(p.read_text()).get(group)
    if not r or 'direct' not in r or 'landmarks3d' not in r['direct']:
        return None
    lm = r['direct']['landmarks3d']
    return np.array(lm['pternion'], float), np.array(lm['acropodion'], float)


def object_scale(cam, mask):
    """mm per pixel of the rectified frame at the foot: the ray through the mask centroid cut with the plane z = FOOT_PLANE_Z, depth / focal length."""
    ys, xs = np.nonzero(mask)
    u = np.array([xs.mean(), ys.mean(), 1.0])
    d = cam.R.T @ np.linalg.solve(cam.K, u)
    c = -cam.R.T @ cam.t
    s = (FOOT_PLANE_Z - c[2]) / d[2]
    depth = float((cam.R @ (c + s * d) + cam.t)[2])
    return depth / float(cam.K[0, 0])


def class_shifts(points, normals, shift_mm, uh, ut, mm_px):
    ax = ut - uh
    length = float(np.linalg.norm(ax))
    ax = ax / length
    along = normals @ ax
    tau = (points - uh) @ ax
    r = END_R_MM / mm_px
    cls = dict(heel=(np.linalg.norm(points - uh, axis=1) <= r) & (-along >= END_COS), toe=(np.linalg.norm(points - ut, axis=1) <= r) & (along >= END_COS),
               side=(np.abs(along) <= SIDE_SIN) & (tau >= 0.2 * length) & (tau <= 0.8 * length))
    return {k: dict(n=int(m.sum()), mean_mm=float(np.mean(shift_mm[m])) if m.sum() >= 20 else None) for k, m in cls.items()}


SENSITIVITY = dict(sens_tc_noprior=dict(prior_mm=0), sens_tc_rg=dict(chroma='rg'), sens_outer0p4=dict(outer_max=0.4), sens_outer0p6=dict(outer_max=0.6), sens_floor0p05=dict(dark_floor=0.05),
                   sens_floor0p2=dict(dark_floor=0.2))


class Sink:
    """One set of masks (`masks_hi.zip`, `masks_480.zip`, per-view records) in a folder."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.zhi = zipfile.ZipFile(self.folder / 'masks_hi.zip', 'w', zipfile.ZIP_DEFLATED)
        self.z480 = zipfile.ZipFile(self.folder / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED)
        self.views = {}

    def add(self, key, new_rect, frame, w, h, rec):
        soft480 = to_480(new_rect, frame['resize'], affine(1.0, 1.0), (0, 0, w, h), (w, h))
        self.zhi.writestr(f'{key}.png', cv2.imencode('.png', new_rect.astype(np.uint8) * 255)[1].tobytes())
        self.z480.writestr(f'{key}.png', cv2.imencode('.png', (soft480 >= 0.5).astype(np.uint8) * 255)[1].tobytes())
        self.views[key] = rec

    def close(self, cams_hi, frames, meta):
        self.zhi.close()
        self.z480.close()
        (self.folder / 'cameras_hi.json').write_text(json.dumps(dict(convention='OpenCV, rectified portrait frame (A = identity)', cameras=cams_hi)))
        (self.folder / 'frames_hi.json').write_text(json.dumps(frames, indent=1))
        ok = [r for r in self.views.values() if r['ok']]
        summ = dict(n_views=len(self.views), n_ok=len(ok))
        if ok:
            summ['median_shift_mm'] = dict(median=float(np.median([r['median_shift_mm'] for r in ok])), min=float(np.min([r['median_shift_mm'] for r in ok])), max=float(np.max([r['median_shift_mm'] for r in ok])))
            for c in ('heel', 'toe', 'side'):
                x = np.array([r['classes'][c]['mean_mm'] for r in ok if 'classes' in r and r['classes'][c]['mean_mm'] is not None])
                if len(x):
                    summ[c] = dict(n_views=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else None)
        (self.folder / 'a2_views.json').write_text(json.dumps(dict(summary=summ, **meta, views=self.views), indent=1))
        return summ


def shift_record(shift_px, mm_px, r, uv_ends, a):
    """The per-view record of a variant from its total shift (px along the normals of the starting contour)."""
    sh = shift_px * mm_px
    rec = dict(mm_per_px=mm_px, ok=True, median_shift_mm=float(np.median(sh)), mean_shift_mm=float(sh.mean()), sd_shift_mm=float(sh.std()), clear_share=r['n_ok'] / r['n_samples'], contrast=r['contrast'],
               band_limit_share=float(np.mean(np.abs(shift_px) >= 0.9 * r['half_band_px'])), n_samples=r['n_samples'], end_block_share=float(np.mean(r['end_weights'] > 0.5)))
    if uv_ends is not None:
        rec['classes'] = class_shifts(r['points'], r['normals'], sh, uv_ends[0], uv_ends[1], mm_px)
    return rec


def band_constants():
    from direct_measure import toe_contact as tc
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(tc).items() if k.isupper() and isinstance(v, (int, float, tuple, dict)) and not k.startswith('_')}


def toe_contact_view(a, key, rect, base_rect, mm_px, cam, uv_ends, frame, sinks, band_json, m2_stored=None):
    """One view of the A2-TC run: M2, tc, n0 (and the sensitivity variants) from `relocate_band`; the masks go to the sinks, the band statistics to `band_json`."""
    h, w = base_rect.shape
    w_end = end_block_weights(uv_ends, mm_px, a.end_block_mm)
    w_toe = end_block_weights(uv_ends[1:2], mm_px, a.toe_block_mm)
    black = black_mask(cam, (w, h))
    common = dict(half_band_mm=a.half_band_mm, weights=w_end, toe_weights=w_toe, black=black, outer_ref=a.outer_ref)
    cache = {}
    r = relocate_band(rect, base_rect, mm_px, census_only=a.census_only, cache=cache, **common)
    if not r['ok']:
        for sink in sinks.values():
            sink.add(key, base_rect, frame, w, h, dict(mm_per_px=mm_px, ok=False, reason=r['reason'], flags=['a2_failed']))
        band_json[key] = dict(ok=False, reason=r['reason'])
        print(key, 'failed: ' + str(r['reason']), flush=True)
        return
    band_json[key] = dict(ok=True, flags=r['flags'], **r['stats'])
    if m2_stored is not None:
        stored = cv2.imdecode(np.frombuffer(m2_stored.read(f'{key}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        band_json[key]['m2_equal_stored'] = bool(np.array_equal(stored, r['masks']['m2']))
        band_json[key]['m2_n_pixels_differ'] = int((stored ^ r['masks']['m2']).sum())
    runs = {'m2': r, 'tc': r, 'n0': r}
    if a.sensitivity and not a.census_only:
        for n, kw in SENSITIVITY.items():
            rs = relocate_band(rect, base_rect, mm_px, want=('tc',), cache=cache, **common, **kw)
            runs[n] = rs
            band_json[key][n] = dict(flags=rs['flags'], tc_minus_m2_mm=rs['stats'].get('tc_minus_m2_mm'), double_captured_share=rs['stats'].get('double_captured_share'), n_band=rs['stats']['n_band'],
                                     weak_share=rs['stats'].get('weak_share'), dark_pixel_share=rs['stats'].get('dark_pixel_share'))
    for n, sink in sinks.items():
        rr = runs[n]
        variant = 'tc' if n.startswith('sens_') else n
        rec = shift_record(rr['shifts'][variant], mm_px, rr, uv_ends, a)
        rec['flags'] = rr['flags'] if variant == 'tc' else []
        sink.add(key, rr['masks'][variant], frame, w, h, rec)
    s = r['stats']
    tcm = (s.get('tc_minus_m2_mm') or {}).get('median')
    print(key, f"band {s['n_band']}/{s['n_cond1']}  single/double/dark {s['census']['single']:.2f}/{s['census']['double']:.2f}/{s['census']['dark_edge']:.2f}  nail {s['census']['nail_candidate']:.2f}  "
               f"tc-m2 {('%+.2f' % tcm) if tcm is not None else 'n/a'} mm  flags {r['flags']}", flush=True)


def added_summary(rows):
    """Over views: the `added_part` entries of one end summed (shifts averaged with the sample counts as weights)."""
    def avg(key, count):
        w = [x[count] for x in rows if x[count]]
        return float(np.average([x[key] for x in rows if x[count]], weights=w)) if w else None
    return dict(n=int(sum(x['n'] for x in rows)), mean_shift_mm=avg('mean_shift_mm', 'n'), side_facing_n=int(sum(x['side_facing_n'] for x in rows)), side_facing_mean_shift_mm=avg('side_facing_mean_shift_mm', 'side_facing_n'),
                tau_frac_max=max([x['tau_frac_max'] for x in rows if x['tau_frac_max'] is not None], default=None))


def added_part(r, square_weights, uh, ut, mm_px):
    """What the block to the ground adds to the square block, on the contour samples of a relocation `r` made with it: the samples with weight > 0.5 that the square block (`square_weights`) leaves at <= 0.5, split by the nearer
    end point (heel, toe): their number, the applied shift on them (mm), how many of them face the side of the foot (normal within 20 deg of perpendicular to the axis, as the 'side' class), and the largest distance along the
    axis from the end point toward the other end, as a fraction of the heel-toe length."""
    p = r['points']
    w0 = square_weights(p, float(np.linalg.norm(np.diff(p, axis=0), axis=1).mean()))
    add = (r['weights'] > 0.5) & (w0 <= 0.5)
    ax = ut - uh
    length = float(np.linalg.norm(ax))
    ax = ax / length
    sidef = np.abs(r['normals'] @ ax) <= SIDE_SIN
    sh = r['shift_px'] * mm_px
    heel = np.linalg.norm(p - uh, axis=1) <= np.linalg.norm(p - ut, axis=1)
    out = dict(n_square_block=int((w0 > 0.5).sum()))
    for name, near, tau in (('heel', heel, (p - uh) @ ax / length), ('toe', ~heel, (ut - p) @ ax / length)):
        m, ms = add & near, add & near & sidef
        out[name] = dict(n=int(m.sum()), mean_shift_mm=float(sh[m].mean()) if m.any() else None, side_facing_n=int(ms.sum()), side_facing_mean_shift_mm=float(sh[ms].mean()) if ms.any() else None,
                         tau_frac_max=float(tau[m].max()) if m.any() else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--b4-inputs', required=True, help='folder (relative to --data) with cameras.json, groups.json and the masks zip')
    ap.add_argument('--masks', default='masks_sam_leg.zip')
    ap.add_argument('--manifest', required=True, help='photo manifest (relative to --data)')
    ap.add_argument('--b4-records', default=None, help='B4 records of the base masks (relative to --data), for the end / side statistics')
    ap.add_argument('--out', required=True)
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--half-band-mm', type=float, default=3.0)
    ap.add_argument('--prior-mm', type=float, default=1.0, help='SD of the Gaussian weight on the position of the transition (0 = none)')
    ap.add_argument('--region', choices=['all', 'ends'], default='all', help="'all': the narrow band all around the outline (A2); 'ends': only in the blocks around the heel and toe points of B4 (needs --b4-records), the rest of the outline stays the base mask; the transition is tapered with the b_end taper")
    ap.add_argument('--end-block-mm', type=float, default=END_BLOCK_MM, help='ends only: side of the square block around each end point; fixed beforehand (120 mm, second tier 60 mm: third-round specification S1.2)')
    ap.add_argument('--block-to-ground', action='store_true', help="ends only: sweep each block along the vertical from its end point down to the end point dropped onto the sheet (z = 0), width unchanged, taper as before (correction 1 of the ends block; default: the square block)")
    ap.add_argument('--overlays', action='store_true')
    ap.add_argument('--toe-contact', action='store_true', help='A2-TC: also the toe-tip contact band (tc) and its diagnostic without the prior (n0), M2 as the start; needs --region ends --end-block-mm 60 and --b4-records')
    ap.add_argument('--toe-block-mm', type=float, default=60.0, help='toe-tip contact band, condition 1: side of the square block around the toe end point (pre-set: 60 mm)')
    ap.add_argument('--sensitivity', action='store_true', help='with --toe-contact: also the sensitivity variants of the analysis plan (tc without prior, rg chromaticity, band threshold 0.4 / 0.6, dark floor 0.05 / 0.2)')
    ap.add_argument('--census-only', action='store_true', help='with --toe-contact: only the band and the census (toe_band.json), no mask files')
    ap.add_argument('--outer-ref', choices=['a2', 'start'], default='a2', help="with --toe-contact: the edge that the outer segment of band condition 3 and the census windows are measured from: the A2 / M2 edge (pre-set) or the starting SAM contour (information only)")
    ap.add_argument('--check-m2', default=None, help='with --toe-contact: folder (relative to --data) with the stored masks_hi.zip of the same ends-only run; the M2 masks of this run must equal them bit for bit (recorded as m2_check in toe_band.json)')
    a = ap.parse_args()
    if a.toe_contact and (a.region != 'ends' or not a.b4_records):
        raise SystemExit('--toe-contact needs --region ends and --b4-records')
    if a.block_to_ground and a.region != 'ends':
        raise SystemExit('--block-to-ground needs --region ends')
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = data / a.b4_inputs
    cams480 = json.loads((inputs / 'cameras.json').read_text())['cameras']
    info = json.loads((inputs / 'groups.json').read_text())
    photos = photos_from_manifest(data / a.manifest)
    base_zip = zipfile.ZipFile(inputs / a.masks)
    records = data / a.b4_records if a.b4_records else None
    cams_hi, frames, views = {}, {}, {}
    sinks, band_json = {}, {}
    m2_stored = zipfile.ZipFile(data / a.check_m2 / 'masks_hi.zip') if a.check_m2 else None
    if a.toe_contact:
        if not a.census_only:
            names = ['m2', 'tc', 'n0'] + (list(SENSITIVITY) if a.sensitivity else [])
            sinks = {n: Sink(out / n) for n in names}
    else:
        zhi = zipfile.ZipFile(out / 'masks_hi.zip', 'w', zipfile.ZIP_DEFLATED)
        z480 = zipfile.ZipFile(out / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED)
    for g in sorted(cams480):
        if a.groups and g not in a.groups:
            continue
        if g not in photos:
            print('no photos for', g, flush=True)
            continue
        frame = info[g]['frame']
        m480 = np.array(frame['resize']['matrix'], float)
        lm = b4_landmarks(records, g)
        cams_hi[g] = {}
        for v in VIEWS:
            img = cv2.imdecode(np.fromfile(str(photos[g][v]), np.uint8), cv2.IMREAD_COLOR)
            img = rotate_back(img, g, v, info[g].get('portrait_hypothesis'))
            rect = rectified(img, frame)
            h, w = rect.shape[:2]
            cam_json = camera_of_frame(cams480[g][v], m480, affine(1.0, 1.0))
            cam_json['width'], cam_json['height'] = int(w), int(h)
            cams_hi[g][v] = cam_json
            cam = camera_from_entry(cam_json)
            base480 = cv2.imdecode(np.frombuffer(base_zip.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
            base_rect = cv2.warpAffine(base480.astype(np.float32), np.linalg.inv(m480)[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= 0.5
            mm_px = object_scale(cam, base_rect)
            uv_ends, uv_ground = None, None
            if lm is not None:
                cam480 = camera_from_entry(cams480[g][v])
                uv_ends = cam480.project(np.array(lm, float))[0]
                uv_ends = (np.c_[uv_ends, np.ones(2)] @ np.linalg.inv(m480).T)[:, :2]               # the end points in the rectified frame
                uv_ground = cam480.project(np.array(lm, float) * np.array([1.0, 1.0, 0.0]))[0]       # the same points dropped onto the sheet (z = 0)
                uv_ground = (np.c_[uv_ground, np.ones(2)] @ np.linalg.inv(m480).T)[:, :2]
            if a.region == 'ends' and uv_ends is None:
                raise SystemExit(f'--region ends needs the B4 record of {g} (--b4-records)')
            if a.toe_contact:
                toe_contact_view(a, f'{g}/{v}', rect, base_rect, mm_px, cam, uv_ends, frame, sinks, band_json, m2_stored)
                continue
            r = relocate_edge(rect, base_rect, mm_px, half_band_mm=a.half_band_mm, prior_mm=a.prior_mm or None,
                              weights=end_block_weights(uv_ends, mm_px, a.end_block_mm, ground_px=uv_ground if a.block_to_ground else None) if a.region == 'ends' else None)
            key = f'{g}/{v}'
            rec = dict(mm_per_px=mm_px)
            if r['ok']:
                new_rect = r['mask']
                sh = r['shift_px'] * mm_px
                rec.update(ok=True, median_shift_mm=float(np.median(sh)), mean_shift_mm=float(sh.mean()), sd_shift_mm=float(sh.std()), clear_share=r['n_ok'] / r['n_samples'], contrast=r['contrast'],
                           band_limit_share=float(np.mean(np.abs(r['shift_px']) >= 0.9 * r['half_band_px'])), n_samples=r['n_samples'])
                if uv_ends is not None:
                    rec['classes'] = class_shifts(r['points'], r['normals'], sh, uv_ends[0], uv_ends[1], mm_px)
                if a.region == 'ends':
                    rec['end_block_share'] = float(np.mean(r['weights'] > 0.5))
                    rec['end_height_mm'] = [float(lm[0][2]), float(lm[1][2])]
                    rec['block_extension_mm'] = [float(np.linalg.norm(uv_ground[i] - uv_ends[i]) * mm_px) for i in range(2)]                                   # length of the vertical from the end point to its ground point in the image (heel, toe): how far --block-to-ground grows the block
                    rec['ground_offset_mm'] = [[float(x) for x in (uv_ground[i] - uv_ends[i]) * mm_px] for i in range(2)]                                      # (dx, dy) of that vertical, image axes
                    if a.block_to_ground:
                        rec['added_part'] = added_part(r, end_block_weights(uv_ends, mm_px, a.end_block_mm), uv_ends[0], uv_ends[1], mm_px)
            else:
                new_rect = base_rect
                rec.update(ok=False, reason=r['reason'], flags=['a2_failed'])
            soft480 = to_480(new_rect, frame['resize'], affine(1.0, 1.0), (0, 0, w, h), (w, h))
            zhi.writestr(f'{key}.png', cv2.imencode('.png', new_rect.astype(np.uint8) * 255)[1].tobytes())
            z480.writestr(f'{key}.png', cv2.imencode('.png', (soft480 >= 0.5).astype(np.uint8) * 255)[1].tobytes())
            frames[key] = dict(size_wh=[int(w), int(h)], A=affine(1.0, 1.0).tolist(), window=[0, 0, int(w), int(h)], rect_wh=[int(w), int(h)])
            views[key] = rec
            if a.overlays:
                ys, xs = np.nonzero(base_rect | new_rect)
                x0, x1, y0, y1 = max(xs.min() - 40, 0), min(xs.max() + 40, w), max(ys.min() - 40, 0), min(ys.max() + 40, h)
                ov = rect[y0:y1, x0:x1].copy()
                for m, col in ((base_rect, (0, 0, 255)), (new_rect, (0, 255, 0))):
                    cs, _ = cv2.findContours(m[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(ov, cs, -1, col, 1)
                (out / 'overlays').mkdir(exist_ok=True)
                cv2.imwrite(str(out / 'overlays' / (key.replace('/', '__') + '.jpg')), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(key, 'failed: ' + str(rec.get('reason')) if not rec['ok'] else f"median shift {rec['median_shift_mm']:+.2f} mm, clear {rec['clear_share']:.2f}, band limit {rec['band_limit_share']:.2f}", flush=True)
    if a.toe_contact:
        meta = dict(half_band_mm=a.half_band_mm, region='ends', end_block_mm=a.end_block_mm, toe_block_mm=a.toe_block_mm)
        for n, sink in sinks.items():
            summ = sink.close(cams_hi, frames, dict(meta, variant=n))
            print(n, json.dumps(summ))
        (out / 'toe_band.json').write_text(json.dumps(dict(constants=band_constants(), options=dict(end_block_mm=a.end_block_mm, toe_block_mm=a.toe_block_mm, census_only=a.census_only, outer_ref=a.outer_ref), views=band_json), indent=1))
        return
    zhi.close()
    z480.close()
    (out / 'cameras_hi.json').write_text(json.dumps(dict(convention='OpenCV, rectified portrait frame (A = identity)', cameras=cams_hi)))
    (out / 'frames_hi.json').write_text(json.dumps(frames, indent=1))
    summ = {}
    ok = [r for r in views.values() if r['ok']]
    summ['n_views'], summ['n_ok'] = len(views), len(ok)
    summ['median_shift_mm'] = dict(median=float(np.median([r['median_shift_mm'] for r in ok])), min=float(np.min([r['median_shift_mm'] for r in ok])), max=float(np.max([r['median_shift_mm'] for r in ok])))
    for c in ('heel', 'toe', 'side'):
        x = np.array([r['classes'][c]['mean_mm'] for r in ok if 'classes' in r and r['classes'][c]['mean_mm'] is not None])
        if len(x):
            summ[c] = dict(n_views=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else None)
    ext = np.array([r['block_extension_mm'] for r in ok if 'block_extension_mm' in r], float)
    if len(ext):                                                  # length of the vertical from the end point to its ground point (what --block-to-ground adds to the block), views with more than 0.5 mm
        summ['block_extension_mm'] = {name: dict(n_views=int((ext[:, i] > 0.5).sum()), of=int(len(ext)), mean_of_extended=float(ext[ext[:, i] > 0.5, i].mean()) if (ext[:, i] > 0.5).any() else None, max=float(ext[:, i].max())) for i, name in enumerate(('heel', 'toe'))}
    add = [r['added_part'] for r in ok if 'added_part' in r]
    if add:                                                       # the part the block to the ground adds, over the views, per end: samples, applied shift, samples facing the side of the foot
        summ['added_part'] = {name: added_summary([x[name] for x in add]) for name in ('heel', 'toe')}
        summ['added_part']['n_square_block'] = int(sum(x['n_square_block'] for x in add))
    (out / 'a2_views.json').write_text(json.dumps(dict(summary=summ, half_band_mm=a.half_band_mm, region=a.region, end_block_mm=a.end_block_mm if a.region == 'ends' else None, block_to_ground=bool(a.block_to_ground), views=views), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
