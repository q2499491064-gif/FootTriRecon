"""D12 v3 step 2 (analysis plan `reports/俯视前掌_D12_v3第2步_趾区SAM_分析方案.md`): SAM 2.1 again, on a small window around the toes of the top view only, at the resolution of the
image the base mask lives in; the result replaces the base mask in the toe zone, the rest of the base mask stays.  Local GPU (one forward pass per view), no new model.

Per view (`toe_window`):
    window      the base-mask pixels whose camera rays cut the plane z = z0 at s >= WINDOW_S0 FL (s along the axis of the group's frame), their bounding box grown by WINDOW_GROW_MM on every side
                (mm per pixel at the window), clamped to the image
    prompts     box = bounding box of the base mask inside the window grown by BOX_GROW; 3 positive points deep inside the base mask eroded by POS_ERODE_MM (away from the toe clefts the base
                mask has filled); 4 negative points outside the box (`segment_sam_leg.outside_box_points`); multimask output
    candidate   by score, the first that keeps >= KEEP_SHARE of the base mask eroded by KEEP_ERODE_MM (eroded: a candidate that opens a filled cleft is not refused) and leaks <= LEAK_SHARE of the
                window's base-mask area outside the base mask dilated by LEAK_DILATE_MM; reduced to the components touching the base mask, holes filled (`segment_sam_leg.clean`).  None passes: the
                base mask is kept, flag `toe_window_fallback` (scored as it is, not dropped)
    merge       in the window, pixels at s >= MERGE_S0 FL take the window mask, every other pixel keeps the base mask (MERGE_S0 is behind the toe_s_min 0.75 of the toe tips)
The parameters are fixed before any result (analysis plan section 2).

    P01 / P02 (the pairs.json of step 1: top_mask = masks_hi, top_camera = the hi top camera, B4 frame):
    python scripts/topview/toe_window_sam.py pairs --pairs <step-1 pairs.json> --out <dir> (--images <json {group: image in the frame of top_mask}> |
        --data <FootTriRecon-data> --b4-inputs <folder with cameras.json, groups.json> --manifest <photo manifest>) [--checkpoint <sam2.1_hiera_large.pt>] [--overlays]
        -> <dir>/masks/<group>.png, <dir>/toe_window.json (per view: window, score, choice, kept, leak, flags) and, beside the step-1 pairs.json (so that its relative paths stay valid),
           <basename of dir>_pairs_toe_window.json: the step-1 pairs with top_mask replaced
        then acceptance_forefoot_items.py --stage toe-check / score on pairs_toe_window.json, and forefoot_d12_diagnose.py
    Foot3D guard (the 13 cases of 8.2):
    python scripts/topview/toe_window_sam.py foot3d --data <FootTriRecon-data> --images <dir of <case>/<view>.jpg|png, the frame of the base masks> --base-zip <masks_sam_leg_top.zip> --out <dir> [--exclude 0045]
        -> <dir>/masks_toe_window.zip (same layout), then forefoot_foot3d.py --sam-zip <that zip> --out <records>, and
    python scripts/topview/toe_window_sam.py guard --records <forefoot_foot3d records dir> [--exclude 0045]
        -> D12 of the masks against the exact render of the view (`gt_render|z15`): within +-2 mm, no value, misidentified (codes of forefoot_d12_diagnose)
"""
import argparse
import glob
import json
import math
import os
import sys
import zipfile
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from measurement import topview_forefoot as T  # noqa: E402

Z0 = 15.0
WINDOW_S0 = 0.70            # x FL: base-mask pixels from here forward define the window
WINDOW_GROW_MM = 12.0       # the window's bounding box grown by this on every side
BOX_GROW = 0.05             # SAM box = base mask bounding box in the window grown by this share of its size
POS_ERODE_MM = 3.0          # positive points inside the base mask eroded by this
KEEP_ERODE_MM = 2.0         # a candidate must keep KEEP_SHARE of the base mask eroded by this
KEEP_SHARE = 0.90
LEAK_DILATE_MM = 3.0        # leak = candidate pixels outside the base mask dilated by this ...
LEAK_SHARE = 0.03           # ... at most this share of the window's base-mask area
MERGE_S0 = 0.72             # x FL: window pixels from here forward take the window mask
D12_LINE_MM = 2.0
MISIDENTIFIED = ('second_is_third', 'hallux_shifted', 'second_unmatched')


def disc(px):
    r = max(1, int(round(px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def s_of_pixels(uv, cam, frame, ms, z0):
    """s (mm along the axis of the frame) where the rays of the pixels uv (n, 2) cut z = z0; NaN where they do not reach the plane."""
    pt, ax, _ = frame
    X = T._cut(np.asarray(uv, float), cam, z0)[0]
    ok = T.rectify_mask(np.asarray(uv, float), cam, z0)
    s = np.full(len(uv), np.nan)
    if ok.any():
        s[ok] = T.to_frame(X[ok, :2], pt, ax, ms)[:, 0]
    return s


def mm_per_px(cam, uv, z0):
    """mm per pixel at the plane z0 around the pixel uv: the distance of the plane points of uv and uv + (1, 0), (0, 1)."""
    P = T._cut(np.array([uv, uv + np.array([1.0, 0.0]), uv + np.array([0.0, 1.0])], float), cam, z0)[0]
    return float(0.5 * (np.linalg.norm(P[1, :2] - P[0, :2]) + np.linalg.norm(P[2, :2] - P[0, :2])))


def toe_window(image_bgr, base, cam, frame, ms, predictor, z0=Z0):
    """(mask, record) of one view: `base` the mask (bool, the image's frame), `cam` the camera of that frame, `frame` (pternion, axis, FL) of the group, `ms` +1 right / -1 left."""
    from segment_sam_leg import clean, outside_box_points
    from reconstruction.foot_seg.sam_wrapper import interior_points
    base = np.asarray(base) > 0
    h, w = base.shape
    FL = frame[2]
    ys, xs = np.nonzero(base)
    s = s_of_pixels(np.c_[xs, ys], cam, frame, ms, z0)
    front = np.isfinite(s) & (s >= WINDOW_S0 * FL)
    rec = dict(flags=[])
    if front.sum() < 50:
        rec['flags'].append('toe_window_fallback')
        rec['reason'] = 'no base-mask pixels in the toe zone'
        return base.copy(), rec
    fx, fy = xs[front], ys[front]
    mpp = mm_per_px(cam, np.array([fx.mean(), fy.mean()]), z0)
    g = WINDOW_GROW_MM / mpp
    x0, x1 = max(int(math.floor(fx.min() - g)), 0), min(int(math.ceil(fx.max() + g)) + 1, w)
    y0, y1 = max(int(math.floor(fy.min() - g)), 0), min(int(math.ceil(fy.max() + g)) + 1, h)
    win = base[y0:y1, x0:x1]
    crop = image_bgr[y0:y1, x0:x1]
    rec.update(window=[x0, y0, x1, y1], mm_per_px=mpp)
    wy, wx = np.nonzero(win)
    bw, bh = wx.max() - wx.min() + 1, wy.max() - wy.min() + 1
    box = np.array([max(wx.min() - BOX_GROW * bw, 0), max(wy.min() - BOX_GROW * bh, 0), min(wx.max() + BOX_GROW * bw, x1 - x0 - 1), min(wy.max() + BOX_GROW * bh, y1 - y0 - 1)], float)
    inner = cv2.erode(win.astype(np.uint8), disc(POS_ERODE_MM / mpp)) > 0
    pos = interior_points(inner if inner.any() else win, 3)
    neg = outside_box_points(box, (x1 - x0, y1 - y0), 4)
    coords = np.concatenate([pos, neg]) if len(neg) else pos
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    masks, scores = _predict(predictor, rgb, coords, labels, box)
    keep_ref = cv2.erode(win.astype(np.uint8), disc(KEEP_ERODE_MM / mpp)) > 0
    leak_ref = cv2.dilate(win.astype(np.uint8), disc(LEAK_DILATE_MM / mpp)) > 0
    area = float(win.sum())
    cands = []
    for i in np.argsort(-np.asarray(scores)):
        m = np.asarray(masks[i]) > 0
        kept = float((m & keep_ref).sum() / max(keep_ref.sum(), 1))
        leak = float((m & ~leak_ref).sum() / area)
        cands.append(dict(index=int(i), score=float(scores[i]), kept=kept, leak=leak, ok=kept >= KEEP_SHARE and leak <= LEAK_SHARE))
    rec.update(box=box.tolist(), n_pos=len(pos), n_neg=len(neg), candidates=cands)
    chosen = next((c for c in cands if c['ok']), None)
    if chosen is None:
        rec['flags'].append('toe_window_fallback')
        rec['reason'] = 'no candidate keeps the eroded base mask without leaking'
        return base.copy(), rec
    m = clean(np.asarray(masks[chosen['index']]) > 0, win)
    rec['chosen'] = chosen['index']
    gy, gx = np.mgrid[y0:y1, x0:x1]
    sw = s_of_pixels(np.c_[gx.ravel(), gy.ravel()], cam, frame, ms, z0).reshape(gx.shape)
    zone = np.isfinite(sw) & (sw >= MERGE_S0 * FL)
    out = base.copy()
    out[y0:y1, x0:x1] = np.where(zone, m, win)
    rec['changed_px'] = int((out != base).sum())
    rec['added_px'] = int((out & ~base).sum())
    rec['removed_px'] = int((base & ~out).sum())
    return out, rec


def _predict(predictor, rgb, coords, labels, box):
    try:
        import torch
        ctx = (torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16)) if torch.cuda.is_available() else (torch.inference_mode(),)
    except ImportError:
        ctx = ()
    from contextlib import ExitStack
    with ExitStack() as st:
        for c in ctx:
            st.enter_context(c)
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, box=box[None], multimask_output=True)
    return masks, scores


def load_predictor(checkpoint):
    from reconstruction.foot_seg.sam_wrapper import load_sam2
    from segment_sam_leg import CHECKPOINT
    return load_sam2(checkpoint or CHECKPOINT, device='cuda')


# ------------------------------------------------------------------------------------------------------------------------------------ drivers
def run_pairs(a, predictor=None):
    import acceptance_forefoot_items as A
    base_dir = os.path.dirname(os.path.abspath(a.pairs))
    with open(a.pairs, encoding='utf-8') as fh:
        pairs = json.load(fh)
    images = None
    if a.images:
        with open(a.images, encoding='utf-8') as fh:
            images = json.load(fh)
        img_dir = os.path.dirname(os.path.abspath(a.images))
    else:
        from a2_feet_masks import photos_from_manifest
        from pathlib import Path
        from sam_native_frames import rectified, rotate_back
        info = json.loads((Path(a.data) / a.b4_inputs / 'groups.json').read_text())
        photos = photos_from_manifest(Path(a.data) / a.manifest)
    predictor = predictor or load_predictor(a.checkpoint)
    os.makedirs(os.path.join(a.out, 'masks'), exist_ok=True)
    recs, groups = {}, []
    for g in pairs['groups']:
        name = g['group']
        if images is not None:
            img = cv2.imread(os.path.join(img_dir, images[name]), cv2.IMREAD_COLOR)
        else:
            img = cv2.imdecode(np.fromfile(str(photos[name]['top']), np.uint8), cv2.IMREAD_COLOR)
            img = rectified(rotate_back(img, name, 'top', info[name].get('portrait_hypothesis')), info[name]['frame'])
        base = cv2.imread(os.path.join(base_dir, g['top_mask']), cv2.IMREAD_GRAYSCALE) > 0
        if img is None or img.shape[:2] != base.shape:
            raise SystemExit(f'{name}: the image is not in the frame of top_mask ({None if img is None else img.shape[:2]} against {base.shape})')
        cam = A.camera_of(A._load(base_dir, g.get('top_camera') or g['top_camera_file']))
        frame = A.frame_of(base_dir, g)
        ms = 1 if g['side'] == 'right' else -1
        mask, rec = toe_window(img, base, cam, frame, ms, predictor, a.z0)
        path = os.path.join(a.out, 'masks', name.replace('/', '__') + '.png')
        cv2.imwrite(path, mask.astype(np.uint8) * 255)
        recs[name] = rec
        groups.append(dict(g, top_mask=os.path.relpath(path, base_dir)))
        if a.overlays:
            _overlay(img, base, mask, rec, os.path.join(a.out, 'overlays', name.replace('/', '__') + '.jpg'))
        print(name, rec['flags'] or 'ok', 'changed', rec.get('changed_px'), flush=True)
    out_pairs = dict(pairs, groups=groups)
    out_pairs.pop('_sha256', None)
    pairs_path = os.path.join(base_dir, os.path.basename(a.out.rstrip('/')) + '_pairs_toe_window.json')
    with open(pairs_path, 'w', encoding='utf-8') as fh:
        json.dump(out_pairs, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, 'toe_window.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(parameters=PARAMETERS, z0=a.z0, views=recs), fh, indent=1)
    print('pairs for acceptance_forefoot_items.py:', pairs_path)
    return recs


def run_foot3d(a, predictor=None):
    from b4_eval_foot3d import camera_from_entry
    from forefoot_foot3d import FLOOR, shift_camera, top_views
    from measurement.foot_measure import measure_foot
    from measurement.objio import gt_root, load_obj
    with open(os.path.join(a.data, a.inputs, 'cameras.json')) as fh:
        cams = json.load(fh)['cameras']
    views = top_views(cams)
    sides = {}
    for f in glob.glob(os.path.join(a.data, 'derived/b4_heights/f3d_eval/*_sam.json')):
        with open(f) as fh:
            sides[os.path.basename(f).split('_')[0]] = json.load(fh)['side']
    predictor = predictor or load_predictor(a.checkpoint)
    zin = zipfile.ZipFile(a.base_zip)
    os.makedirs(a.out, exist_ok=True)
    zout = zipfile.ZipFile(os.path.join(a.out, 'masks_toe_window.zip'), 'w', zipfile.ZIP_DEFLATED)
    recs = {}
    for sid in sorted(views):
        key = f'{sid}/{views[sid]}.png'
        if sid in (a.exclude or []) or key not in zin.namelist():
            continue
        base = cv2.imdecode(np.frombuffer(zin.read(key), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        img = next((cv2.imread(p, cv2.IMREAD_COLOR) for p in (os.path.join(a.images, sid, views[sid] + e) for e in ('.jpg', '.png', '.JPG')) if os.path.exists(p)), None)
        if img is None or img.shape[:2] != base.shape:
            raise SystemExit(f'{sid}: no image in the frame of the base mask under {a.images}')
        V, F = load_obj(os.path.join(gt_root(a.data), sid, 'mesh.obj'))
        V = np.asarray(V, float) * 1000.0
        V[:, 2] -= FLOOR
        m = measure_foot(V, np.asarray(F, int), footedness=sides[sid])
        frame = (np.array(m['landmarks']['pternion'], float)[:2], np.array(m['axis']['direction'], float)[:2], float(m['FL']))
        cam = shift_camera(camera_from_entry(cams[sid][views[sid]]), FLOOR)
        mask, rec = toe_window(img, base, cam, frame, 1 if sides[sid] == 'right' else -1, predictor, a.z0)
        zout.writestr(key, cv2.imencode('.png', mask.astype(np.uint8) * 255)[1].tobytes())
        recs[sid] = rec
        if a.overlays:
            _overlay(img, base, mask, rec, os.path.join(a.out, 'overlays', sid + '.jpg'))
        print(sid, rec['flags'] or 'ok', 'changed', rec.get('changed_px'), flush=True)
    zout.close()
    with open(os.path.join(a.out, 'toe_window_foot3d.json'), 'w') as fh:
        json.dump(dict(parameters=PARAMETERS, z0=a.z0, excluded=a.exclude or [], views=recs), fh, indent=1)
    return recs


def guard(records, exclude=()):
    """Foot3D guard (analysis plan section 3): per case the mask run `sam|z15` against the exact render of the view `gt_render|z15`; cases whose render has fewer than two toe tips are not
    scorable.  Returns counts: scorable, within +-2 mm, no value, misidentified (codes of `forefoot_d12_diagnose.diagnose`)."""
    from forefoot_d12_diagnose import diagnose
    codes, errs, n = Counter(), [], 0
    for r in records:
        if r['sid'] in exclude or 'sam|z15' not in r['runs']:
            continue
        ph, mn = r['runs']['sam|z15'], r['runs']['gt_render|z15']
        if len(mn.get('toe_peaks') or []) < 2:
            continue
        n += 1
        fin = lambda v: v is not None and math.isfinite(v)                                       # noqa: E731
        e = ph['D12'] - mn['D12'] if fin(ph.get('D12')) and fin(mn.get('D12')) else None
        d = diagnose(dict(group=r['sid'], photo=ph, main=mn, ortho=r['truth'], scan_toes_merged=False, reference_unavailable=False, errors=dict(D12=e)), 5.0)
        codes[d['code']] += 1
        if e is not None:
            errs.append(e)
    within = sum(abs(e) <= D12_LINE_MM for e in errs)
    mis = sum(codes[c] for c in MISIDENTIFIED)
    return dict(scorable=n, within_2mm=within, no_value=codes['no_value'], misidentified=mis, codes=dict(codes),
                bias=float(np.mean(errs)) if errs else None, sd=float(np.std(errs, ddof=1)) if len(errs) > 1 else None,
                baseline_v2=dict(scorable=10, within_2mm=6, no_value=4, misidentified=0), passed=bool(within >= 6 and mis <= 0))


def _overlay(img, base, mask, rec, path):
    x0, y0, x1, y1 = rec.get('window') or (0, 0, img.shape[1], img.shape[0])
    ov = img[y0:y1, x0:x1].copy()
    for m, col in ((base, (0, 0, 255)), (mask, (0, 255, 0))):
        cs, _ = cv2.findContours(m[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, col, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, ov)


PARAMETERS = dict(z0=Z0, window_s0=WINDOW_S0, window_grow_mm=WINDOW_GROW_MM, box_grow=BOX_GROW, pos_erode_mm=POS_ERODE_MM, keep_erode_mm=KEEP_ERODE_MM, keep_share=KEEP_SHARE,
                  leak_dilate_mm=LEAK_DILATE_MM, leak_share=LEAK_SHARE, merge_s0=MERGE_S0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('pairs')
    p.add_argument('--pairs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--images')
    p.add_argument('--data')
    p.add_argument('--b4-inputs')
    p.add_argument('--manifest')
    f = sub.add_parser('foot3d')
    f.add_argument('--data', required=True)
    f.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    f.add_argument('--images', required=True)
    f.add_argument('--base-zip', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--exclude', nargs='*', default=['0045'])
    for q in (p, f):
        q.add_argument('--checkpoint')
        q.add_argument('--z0', type=float, default=Z0)
        q.add_argument('--overlays', action='store_true')
    gd = sub.add_parser('guard')
    gd.add_argument('--records', required=True)
    gd.add_argument('--exclude', nargs='*', default=['0045'])
    a = ap.parse_args(argv)
    if a.mode == 'pairs':
        if not a.images and not (a.data and a.b4_inputs and a.manifest):
            ap.error('pairs: --images, or --data with --b4-inputs and --manifest')
        return run_pairs(a)
    if a.mode == 'foot3d':
        return run_foot3d(a)
    recs = []
    for fn in sorted(glob.glob(os.path.join(a.records, '*.json'))):
        with open(fn) as fh:
            recs.append(json.load(fh))
    out = guard(recs, a.exclude)
    print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    main()
