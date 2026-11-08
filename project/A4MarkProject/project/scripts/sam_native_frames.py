"""Higher-resolution frames of the B4 photos, for SAM at its native resolution (long side 1024) or on a crop of the rectified photo.

The chain's frame is 480 x 640: source photo (5712 x 3213) -> undistorted and rotated to the rectified portrait image 1080 x 1920 (`groups.json[group].frame`: source K, distortion, rectification,
rectified K) -> resized by 1/3 (area average) to 360 x 640 and zero-padded to 480 x 640.  SAM then upsamples that frame by 1.6 to its 1024 input, so one pixel of the frame (0.64-0.80 mm at the
sheet) is the finest thing it sees.  Here the same rectified image is cut differently:

    native   whole rectified image resized to 576 x 1024 (0.40-0.50 mm per pixel): the SAM input without any resampling inside SAM
    crop     the prompt box (FOCUS / colour mask grown by 0.75 of its size on each side, clamped to the photographed part) cut out of the rectified image, scale 1 (or less if the crop is larger than
             1024 on the long side)

Every frame has the affine `A` (3 x 3, rectified-image pixel -> frame pixel, pixel centres at integer coordinates) and the camera of the frame: K_frame = A inv(M480) K480 with M480 the matrix of
the 480 x 640 resize (R and t are the same).  `to_480` brings a mask of the new frame back to the 480 x 640 frame by the same area average the image went through (soft mask, 0.5 level = binary).

    python scripts/sam_native_frames.py --data <FootTriRecon-data> --set rigid|c5 --mode native|crop --check    # CPU: rebuild the frames of the chain and compare them with the stored ones

`--check` (rigid: the stored `frames.zip` exists) compares the 480 x 640 frame rebuilt here with the stored one (must be equal); (c5: no stored frames) compares the mean image gradient along the FOCUS
mask outline of the rebuilt frame with the one of the same outline shifted by 6 px (the outline must lie on an edge).  Needs OpenCV 4.10.0.84.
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
VIEWS = ('top', 'medial', 'lateral')
SAM_SIDE = 1024
CROP_GROW = 0.75                                   # crop = prompt bounding box grown by this share of its size on each side (the SAM box itself is grown by 0.5; the rest leaves room for negative points)

DEFAULTS = {
    'rigid': dict(inputs='derived/rigid/b4_inputs', prompts='masks_coarse.zip'),
    'c5': dict(inputs='derived/c5/b4_inputs', prompts='masks_focus.zip'),
}


def rectified(image_bgr, frame):
    """The rectified portrait image (rectified_size_wh) of the chain: undistort + rotate of the landscape sensor image."""
    k, dist = np.array(frame['source_K'], float), np.array(frame['source_distortion'], float)
    q, newk = np.array(frame['rectification_R'], float), np.array(frame['rectified_K'], float)
    size = tuple(int(x) for x in frame['rectified_size_wh'])
    mapx, mapy = cv2.initUndistortRectifyMap(k, dist, q, newk, size, cv2.CV_32FC1)
    return cv2.remap(image_bgr, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def frame_480(rect, resize):
    """The 480 x 640 FOCUS frame: area-average resize and zero padding, as in the chain."""
    small = cv2.resize(rect, tuple(resize['resized_size_wh']), interpolation=cv2.INTER_AREA)
    left, top, right, bottom = resize['padding_ltrb']
    return cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)


def affine(sx, sy, x0=0.0, y0=0.0):
    """Rectified pixel -> frame pixel for a window starting at (x0, y0) and scales (sx, sy); pixel centres at integer coordinates."""
    return np.array([[sx, 0.0, sx * (0.5 - x0) - 0.5], [0.0, sy, sy * (0.5 - y0) - 0.5], [0.0, 0.0, 1.0]])


def crop_window(prompt480, m480, rect_wh):
    """Window (x0, y0, x1, y1) of the rectified image that holds the prompt bounding box grown by CROP_GROW, clamped to the photographed part of the frame."""
    ys, xs = np.nonzero(prompt480)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x1 - x0, y1 - y0
    corners = np.array([[x0 - CROP_GROW * w, y0 - CROP_GROW * h, 1.0], [x1 + CROP_GROW * w, y1 + CROP_GROW * h, 1.0]])
    inv = np.linalg.inv(m480)
    r = corners @ inv.T
    W, H = rect_wh
    x_lo, y_lo = max(int(np.floor(r[0, 0])), 0), max(int(np.floor(r[0, 1])), 0)
    x_hi, y_hi = min(int(np.ceil(r[1, 0])), W), min(int(np.ceil(r[1, 1])), H)
    return x_lo, y_lo, x_hi, y_hi


def new_frame(rect, resize, mode, prompt480=None):
    """(frame BGR, A, window) of the requested mode."""
    h, w = rect.shape[:2]
    if mode == 'native':
        s = SAM_SIDE / max(w, h)
        size = (int(round(w * s)), int(round(h * s)))
        return cv2.resize(rect, size, interpolation=cv2.INTER_AREA), affine(size[0] / w, size[1] / h), (0, 0, w, h)
    if mode == 'crop':
        m480 = np.array(resize['matrix'], float)
        x0, y0, x1, y1 = crop_window(prompt480, m480, (w, h))
        cw, ch = x1 - x0, y1 - y0
        s = min(1.0, SAM_SIDE / max(cw, ch))
        crop = rect[y0:y1, x0:x1]
        if s < 1.0:
            size = (int(round(cw * s)), int(round(ch * s)))
            return cv2.resize(crop, size, interpolation=cv2.INTER_AREA), affine(size[0] / cw, size[1] / ch, x0, y0), (x0, y0, x1, y1)
        return crop.copy(), affine(1.0, 1.0, x0, y0), (x0, y0, x1, y1)
    raise ValueError(mode)


def camera_of_frame(cam480, m480, a):
    """Camera of the new frame: same R, t; K = A inv(M480) K480."""
    k = a @ np.linalg.inv(m480) @ np.array(cam480['K'], float)
    return dict(cam480, K=k.tolist(), width=None, height=None)


def prompt_to_frame(prompt480, m480, a, size_wh):
    """The 480 x 640 prompt mask (FOCUS / colour mask) in the new frame (nearest neighbour)."""
    m = a @ np.linalg.inv(m480)                                       # 480 frame pixel -> new frame pixel
    return cv2.warpAffine(prompt480.astype(np.uint8), m[:2], size_wh, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0


def to_480(mask_new, resize, a, window, rect_wh):
    """A mask of the new frame as a soft (float32, 0..1) mask in the 480 x 640 frame, by the same resampling the image went through: back to the rectified image
    (linear), area average to the 480 x 640 frame."""
    W, H = rect_wh
    x0, y0, x1, y1 = window
    soft = mask_new.astype(np.float32)
    rect = np.zeros((H, W), np.float32)
    rect[y0:y1, x0:x1] = cv2.resize(soft, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) if soft.shape[:2] != (y1 - y0, x1 - x0) else soft
    small = cv2.resize(rect, tuple(resize['resized_size_wh']), interpolation=cv2.INTER_AREA)
    left, top, right, bottom = resize['padding_ltrb']
    return cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)


def read_mask(zf, name):
    return cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_GRAYSCALE) > 0


# -------------------------------------------------------------------------------------------------------------------------------- photo lists
def photos_rigid(data):
    from rigid_b4_prepare import group_id
    rigid = Path(data) / '参考真值/rigid'
    manifest = json.loads((rigid / 'manifest.json').read_text(encoding='utf-8'))
    out = {}
    for obj, rec in manifest['objects'].items():
        for folder, files in rec['groups'].items():
            out[group_id(obj, folder)] = {f['view']: rigid / f['file'] for f in files}
    return out


def photos_c5(data):
    root = Path(data) / 'MarkA4photos-new'
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    return {g['group_id']: {v: root / x['path'] for v, x in g['views'].items()} for g in manifest['groups']}


def rotate_back(image, group, view, hyps):
    """Portrait files are turned back to the landscape sensor image by the B2 hypothesis of the chain (cw: rot90 once, ccw: three times)."""
    if image.shape[1] >= image.shape[0]:
        return image
    hyp = hyps.get(view) if isinstance(hyps, dict) else hyps
    if isinstance(hyp, dict):
        hyp = hyp['hypothesis']
    if hyp not in ('cw', 'ccw'):
        raise RuntimeError(f'{group}/{view}: portrait photo without a hypothesis')
    return np.rot90(image, 1 if hyp == 'cw' else 3).copy()


def iterate(data, kind, mode, inputs=None, groups=None):
    """Yield (group, view, rect_wh, frame_bgr, A, window, camera480, camera_new, prompt480, prompt_new, frame480_rebuilt) for every view of the data set."""
    spec = DEFAULTS[kind]
    inputs = Path(data) / (inputs or spec['inputs'])
    cams = json.loads((inputs / 'cameras.json').read_text(encoding='utf-8'))['cameras']
    info = json.loads((inputs / 'groups.json').read_text(encoding='utf-8'))
    prompts = zipfile.ZipFile(inputs / spec['prompts'])
    photos = photos_rigid(data) if kind == 'rigid' else photos_c5(data)
    for g in sorted(cams):
        if groups and g not in groups:
            continue
        frame = info[g]['frame']
        resize = frame['resize']
        m480 = np.array(resize['matrix'], float)
        hyps = info[g].get('portrait_hypothesis')
        for v in VIEWS:
            img = cv2.imdecode(np.fromfile(str(photos[g][v]), np.uint8), cv2.IMREAD_COLOR)                  # not imread: it cannot open non-ASCII paths on Windows
            img = rotate_back(img, g, v, hyps)
            rect = rectified(img, frame)
            p480 = read_mask(prompts, f'{g}/{v}.png')
            f_new, a, window = new_frame(rect, resize, mode, p480)
            cam_new = camera_of_frame(cams[g][v], m480, a)
            cam_new['width'], cam_new['height'] = int(f_new.shape[1]), int(f_new.shape[0])
            size_wh = (f_new.shape[1], f_new.shape[0])
            yield dict(group=g, view=v, rect_wh=(rect.shape[1], rect.shape[0]), frame=f_new, A=a, window=window, camera480=cams[g][v], camera=cam_new, prompt480=p480,
                       prompt=prompt_to_frame(p480, m480, a, size_wh), frame480=frame_480(rect, resize), resize=resize, m480=m480)


# -------------------------------------------------------------------------------------------------------------------------------- checks
def outline_gradient(gray, mask, shift=0):
    """Mean Sobel gradient magnitude on the outline of `mask`, the outline shifted by `shift` px along x (a mask that does not sit on an edge gives the same value as the shifted one)."""
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cs, key=cv2.contourArea).reshape(-1, 2)
    xs = np.clip(pts[:, 0] + shift, 0, mag.shape[1] - 1)
    return float(mag[pts[:, 1], xs].mean())


def check(data, kind, mode, inputs=None):
    rows = []
    spec = DEFAULTS[kind]
    stored = None
    if kind == 'rigid':
        stored = zipfile.ZipFile(Path(data) / (inputs or spec['inputs']) / 'frames.zip')
    for r in iterate(data, kind, mode, inputs):
        key = f"{r['group']}/{r['view']}"
        row = dict(view=key, size_wh=[r['frame'].shape[1], r['frame'].shape[0]], window=list(r['window']))
        if stored is not None:
            ref = cv2.imdecode(np.frombuffer(stored.read(f'{key}.png'), np.uint8), cv2.IMREAD_COLOR)
            row['max_abs_diff_480'] = int(np.abs(ref.astype(int) - r['frame480'].astype(int)).max())
        else:
            gray = cv2.cvtColor(r['frame480'], cv2.COLOR_BGR2GRAY).astype(np.float32)
            on = outline_gradient(gray, r['prompt480'], 0)
            off = float(np.mean([outline_gradient(gray, r['prompt480'], s) for s in (-8, -6, 6, 8)]))
            row.update(gradient_on_outline=on, gradient_shifted=off)
        # the prompt mask in the new frame, back in the 480 frame, against the original
        back = to_480(r['prompt'], r['resize'], r['A'], r['window'], r['rect_wh']) >= 0.5
        inter, union = float((back & r['prompt480']).sum()), float((back | r['prompt480']).sum())
        row['prompt_roundtrip_iou'] = inter / union if union else float('nan')
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--set', choices=sorted(DEFAULTS), required=True)
    ap.add_argument('--mode', choices=('native', 'crop'), default='native')
    ap.add_argument('--inputs', default=None, help='B4 input folder relative to --data (default: derived/rigid/b4_inputs or derived/c5/b4_inputs)')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--out-json', default=None)
    a = ap.parse_args()
    if a.check:
        rows = check(a.data, a.set, a.mode, a.inputs)
        if a.out_json:
            Path(a.out_json).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
