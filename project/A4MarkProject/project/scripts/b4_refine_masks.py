"""Edge refinement of learned silhouettes on the original photo for B4: the chromatic change-point edge of
`reconstruction/marked_a4/contour_evidence.extract_external_contour` (parameters unchanged: 12 px search, Lab a/b change point, Otsu on the log
contrast, paper-palette check) moves every contour point of a mask along its normal to the observed skin / background edge. SAM masks of the foot
sit about 1 px outside the scan silhouette (B4 report, section "SAM masks"); the refinement is meant to remove that bloat at the toe and the heel
without tuning anything on the Foot3D scans.

    python scripts/b4_refine_masks.py c5 --data <FootTriRecon-data> --out <dir> [--masks masks_sam_leg.zip]
    python scripts/b4_refine_masks.py frames --frames <frames.zip> --masks <masks.zip> --out <dir> [--cameras cameras.json]

Output in `--out`: `masks.zip` (`<id>/<view>.png`, the filled refined contour), `contours.npz` (key `<id>/<view>`: (n, 2) contour in pixel coordinates, the
centre of pixel (row i, column j) is (x = j, y = i)), `stats.json` (per view: points, accepted fraction, shift quantiles, area change).

Points the function rejects (uniform interior cut, background colour not in the paper palette, low contrast) keep the mask boundary (half a pixel outside the
pixel centres of the outermost mask pixels, as `contour_from_mask` traces it). Views where the function raises (no background support) keep the mask and
are listed in stats with `status = 'unrefined: <reason>'`.

`c5` rebuilds the 480 x 640 frame of every view from the original photo exactly as the chain does (landscape image, pooled intrinsics, rectification R, resize with
padding; `groups.json[group].frame`); the paper region for the background palette is the A4 sheet projected with the exported camera.
"""
import argparse
import io
import json
import os
import sys
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from direct_measure.contours import contour_from_mask, mask_from_contour  # noqa: E402
from reconstruction.marked_a4.contour_evidence import extract_external_contour, projected_a4_region  # noqa: E402
from reconstruction.marked_a4_v2_chain.calibration_adapter import load_landscape_image  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
SEARCH_PX = 12.0                                   # search radius of extract_external_contour


_MANIFEST = {}


def photo_paths(data):
    """{group: {view: path under MarkA4photos-new}} from the manifest (the files of one group are not all named <view>.jpg)."""
    if data not in _MANIFEST:
        m = json.load(open(os.path.join(data, 'MarkA4photos-new', 'manifest.json')))
        _MANIFEST[data] = {g['group_id']: {v: e['path'] for v, e in g['views'].items()} for g in m['groups']}
    return _MANIFEST[data]


def c5_frame(data, group, view, info):
    """480 x 640 RGB frame of a C5 view, rebuilt from the original photo (BGR -> RGB)."""
    fr = info['frame']
    raw = load_landscape_image(os.path.join(data, 'MarkA4photos-new', photo_paths(data)[group][view]), info.get('portrait_hypothesis'))
    k, d = np.array(fr['source_K']), np.array(fr['source_distortion'])
    q, newk = np.array(fr['rectification_R']), np.array(fr['rectified_K'])
    size = tuple(int(x) for x in fr['rectified_size_wh'])
    mapx, mapy = cv2.initUndistortRectifyMap(k, d, q, newk, size, cv2.CV_32FC1)
    rect = cv2.remap(raw, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rs = fr['resize']
    small = cv2.resize(rect, tuple(rs['resized_size_wh']), interpolation=cv2.INTER_AREA)
    l, t, r, b = rs['padding_ltrb']
    out = cv2.copyMakeBorder(small, t, b, l, r, cv2.BORDER_CONSTANT, value=0)
    assert out.shape[:2] == (rs['target_size_wh'][1], rs['target_size_wh'][0]), out.shape
    return out[:, :, ::-1].copy()


def refine_view(rgb, mask, region=None):
    """Returns (contour (n, 2), refined mask uint8, stats). `rgb` is RGB, `mask` 0/255 in the same frame."""
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    base = contour_from_mask(m)
    try:
        e = extract_external_contour(rgb, m, region)
    except ValueError as ex:
        return base, m, dict(status=f'unrefined: {ex}', n_points=int(len(base)))
    p, acc = e['original_contour_px'], e['accepted'].copy()
    ref = e['refined_contour_px']
    H, W = m.shape
    near_border = (p[:, 0] < SEARCH_PX + 1) | (p[:, 1] < SEARCH_PX + 1) | (p[:, 0] > W - 2 - SEARCH_PX) | (p[:, 1] > H - 2 - SEARCH_PX)
    acc &= ~near_border             # the 12 px search window leaves the frame there (the mask is cut by the frame, there is no edge to find)
    n = np.roll(p, -2, 0) - np.roll(p, 2, 0)
    n = np.column_stack([-n[:, 1], n[:, 0]]) / np.maximum(np.linalg.norm(n, axis=1), 1e-8)[:, None]
    # outward unit normal: the one that leaves the mask
    probe = lambda s: np.array([m[int(np.clip(round(y), 0, m.shape[0] - 1)), int(np.clip(round(x), 0, m.shape[1] - 1))] > 0 for x, y in p + n * s])   # noqa: E731
    out_sign = 1.0 if probe(+3.0).mean() < probe(-3.0).mean() else -1.0
    pts = np.where(acc[:, None], ref, p + 0.5 * out_sign * n)
    shift = np.linalg.norm(ref - p, axis=1)[acc] * np.sign(((ref - p) * (out_sign * n)).sum(1))[acc]
    rm = mask_from_contour(pts, m.shape)
    # fill the slivers of a locally self-crossing polygon and keep the largest component
    cs, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rm2 = np.zeros_like(rm)
    cv2.drawContours(rm2, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    stats = dict(status='refined', n_points=int(len(p)), accepted_fraction=float(acc.mean()), outward_normal_sign=out_sign,
                 shift_px_outward_positive=dict(q05=float(np.quantile(shift, .05)), q50=float(np.median(shift)), q95=float(np.quantile(shift, .95))) if acc.any() else None,
                 area_before=int((m > 0).sum()), area_after=int((rm2 > 0).sum()), chromatic_fraction=e['chromatic_profile_fraction'],
                 palette_colors=e['palette_color_count'])
    return pts, rm2, stats


def read_zip_png(z, name, flags=cv2.IMREAD_GRAYSCALE):
    return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), flags)


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['c5', 'frames'])
    ap.add_argument('--data', default=None, help='FootTriRecon-data (c5)')
    ap.add_argument('--masks', default=None, help='masks zip <id>/<view>.png; c5 default derived/c5/b4_inputs/masks_sam_leg.zip')
    ap.add_argument('--frames', default=None, help='frames zip <id>/<view>.<ext> (BGR images, mask frame)')
    ap.add_argument('--cameras', default=None, help='cameras.json with the A4 world (c5 only: paper region); frames mode: none')
    ap.add_argument('--out', required=True)
    ap.add_argument('--groups', nargs='*', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stats, contours = {}, {}
    zout = zipfile.ZipFile(os.path.join(a.out, 'masks.zip'), 'w', zipfile.ZIP_DEFLATED)
    if a.mode == 'c5':
        b4 = os.path.join(a.data, 'derived', 'c5', 'b4_inputs')
        zm = zipfile.ZipFile(a.masks or os.path.join(b4, 'masks_sam_leg.zip'))
        groups = json.load(open(os.path.join(b4, 'groups.json')))
        cams = json.load(open(os.path.join(b4, 'cameras.json')))['cameras']
        for g in sorted(groups):
            if a.groups and g not in a.groups:
                continue
            for v in VIEWS:
                key = f'{g}/{v}'
                rgb = c5_frame(a.data, g, v, groups[g])
                cam = cams[g][v]
                region = projected_a4_region(dict(rotation=cam['R'], translation=cam['t'], K=cam['K'], native_to_mm=1.0), shape=(cam['height'], cam['width']))
                c, rm, st = refine_view(rgb, read_zip_png(zm, key + '.png'), region)
                stats[key], contours[key] = st, c
                zout.writestr(key + '.png', cv2.imencode('.png', rm)[1].tobytes())
                print(key, st['status'], st.get('accepted_fraction'), st.get('shift_px_outward_positive'), flush=True)
    else:
        zm, zf = zipfile.ZipFile(a.masks), zipfile.ZipFile(a.frames)
        frames = {os.path.splitext(n)[0]: n for n in zf.namelist() if n.lower().endswith(('.png', '.jpg', '.jpeg'))}
        for key in sorted(n[:-4] for n in zm.namelist() if n.endswith('.png')):
            if key not in frames:
                continue
            if a.groups and key.split('/')[0] not in a.groups:
                continue
            rgb = read_zip_png(zf, frames[key], cv2.IMREAD_COLOR)[:, :, ::-1].copy()
            mask = read_zip_png(zm, key + '.png')
            if mask.shape != rgb.shape[:2]:
                stats[key] = dict(status=f'unrefined: mask {mask.shape} and frame {rgb.shape[:2]} differ')
                continue
            c, rm, st = refine_view(rgb, mask, None)
            stats[key], contours[key] = st, c
            zout.writestr(key + '.png', cv2.imencode('.png', rm)[1].tobytes())
            print(key, st['status'], st.get('accepted_fraction'), st.get('shift_px_outward_positive'), flush=True)
    zout.close()
    np.savez_compressed(os.path.join(a.out, 'contours.npz'), **{k: v for k, v in contours.items()})
    json.dump(stats, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
