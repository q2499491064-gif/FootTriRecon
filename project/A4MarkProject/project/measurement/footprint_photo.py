"""Ink footprint from the photo taken straight above the liner paper (A7, spec 6.2b input): photo -> top view of the page in S1 coordinates -> ink mask -> `ink_section.Footprint` in the S1 frame of
`scan_register` (X right, Y up the page).  The page homography comes from the ChArUco blocks (`marked_a4_v2.detect_board`); lens distortion is removed first when the intrinsics are given (B2).

    footprint_from_photo(image, spec, ...)    -> dict(ok, footprint, stats, flags)
    find_photo_markers(rect, kind, ...)       -> centres (S1 X, Y) of the 6 mm dots or the 15 mm cone bases seen from above, for the marker tiers of the registration

The ink is the dark region on the white liner strip (S1 X 46-164 mm): Otsu threshold inside the strip, small specks out, small holes filled, islands of at least 30 mm^2 kept (the toes).
"""
import cv2
import numpy as np

from .ink_section import Footprint

STRIP_X = (46.0, 164.0)                  # board x of the liner strip between the two columns of blocks (mm)
STRIP_INSET = 2.0                        # mm from the strip edge that is not read (the paper edge shadows)
MIN_ISLAND_MM2 = 30.0
MAX_HOLE_MM2 = 20.0
MIN_CONTRAST = 40.0                      # grey levels between the median of the paper and of the ink


def rectify_page(image, spec, ppm=8.0, margin=20.0, intrinsics=None):
    """Top view of the page at ppm px/mm with a margin: dict(image (BGR), ppm, margin, homography_rms_px, status).  Pixel (u, v) has its centre at board x = (u + 0.5) / ppm - margin,
    y = (v + 0.5) / ppm - margin (mm, y down the page).  intrinsics = (K, dist) removes the lens distortion before the detection."""
    from reconstruction.marked_a4_v2.detect import detect_board
    img = image
    if intrinsics is not None:
        K, dist = intrinsics
        img = cv2.undistort(img, np.asarray(K, float), np.asarray(dist, float))
    obs = detect_board(img, spec)
    out = dict(ok=False, status=obs['status'], reason=obs.get('reason'), homography_rms_px=obs.get('homography_rms_px'), n_points=obs.get('n_points'))
    if obs['status'] != 'ok':
        return out
    H = np.array(obs['homography'], float)                                       # board mm -> image px
    W, Hh = int(round((spec.page_mm[0] + 2 * margin) * ppm)), int(round((spec.page_mm[1] + 2 * margin) * ppm))
    A = np.array([[ppm, 0.0, margin * ppm - 0.5], [0.0, ppm, margin * ppm - 0.5], [0.0, 0.0, 1.0]])
    rect = cv2.warpPerspective(img, A @ np.linalg.inv(H), (W, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out.update(ok=True, image=rect, ppm=float(ppm), margin=float(margin), mean_px_per_mm=obs.get('mean_px_per_mm'))
    return out


def board_of_pixel(rect, u, v):
    """Board mm (x, y down the page) of top-view pixels."""
    return (np.asarray(u, float) + 0.5) / rect['ppm'] - rect['margin'], (np.asarray(v, float) + 0.5) / rect['ppm'] - rect['margin']


def _flatten(roi, paper_mask, step=6):
    """Grey values of the strip divided by a quadratic surface fitted to the paper pixels (uneven light, shadow of the phone), scaled to the median paper level; uint8."""
    h, w = roi.shape
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    sel = paper_mask[::step, ::step]
    if sel.sum() < 200:
        return roi
    u, v = xx / w - 0.5, yy / h - 0.5
    A = np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], axis=-1)
    coef, *_ = np.linalg.lstsq(A[sel], roi[::step, ::step][sel].astype(np.float64), rcond=None)
    yy2, xx2 = np.mgrid[0:h, 0:w]
    u2, v2 = xx2 / w - 0.5, yy2 / h - 0.5
    model = coef[0] + coef[1] * u2 + coef[2] * v2 + coef[3] * u2 * v2 + coef[4] * u2 * u2 + coef[5] * v2 * v2
    level = float(np.median(roi[paper_mask]))
    return np.clip(roi.astype(np.float32) * (level / np.maximum(model, 1.0)).astype(np.float32), 0, 255).astype(np.uint8)


def segment_ink(rect, strip_x=STRIP_X, inset=STRIP_INSET, min_island_mm2=MIN_ISLAND_MM2, max_hole_mm2=MAX_HOLE_MM2, spec=None):
    """Ink mask (bool, same grid as the top view) and statistics: Otsu threshold of the grey values inside the strip."""
    img, ppm, margin = rect['image'], rect['ppm'], rect['margin']
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.medianBlur(gray, 5)
    H, W = gray.shape
    page_h = (H / ppm) - 2 * margin
    x0, x1 = int(round((strip_x[0] + inset + margin) * ppm)), int(round((strip_x[1] - inset + margin) * ppm))
    y0, y1 = int(round((inset + margin) * ppm)), int(round((page_h - inset + margin) * ppm))
    roi = gray[y0:y1, x0:x1]
    thr, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for _ in range(2):                                                          # shading: quadratic surface through the paper pixels, divided out, Otsu again
        roi = _flatten(roi, roi >= thr)
        thr, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = np.zeros(gray.shape, bool)
    mask[y0:y1, x0:x1] = roi < thr
    paper = float(np.median(roi[roi >= thr])) if (roi >= thr).any() else float('nan')
    ink = float(np.median(roi[roi < thr])) if (roi < thr).any() else float('nan')
    k = max(3, int(round(0.5 * ppm)) | 1)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    sizes = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA] / ppm ** 2
        if a >= min_island_mm2:
            keep |= lab == i
            sizes.append(float(a))
    inv = (~keep).astype(np.uint8)                                              # holes: background pieces that do not touch the border and are small
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n2):
        x, y, w, h, a = st2[i]
        if x > 0 and y > 0 and x + w < W and y + h < H and a / ppm ** 2 <= max_hole_mm2:
            keep |= lab2 == i
    return keep, dict(threshold=float(thr), paper_level=paper, ink_level=ink, contrast=float(paper - ink) if np.isfinite(paper) and np.isfinite(ink) else float('nan'), islands_mm2=sorted(sizes, reverse=True),
                      area_mm2=float(keep.sum() / ppm ** 2))


def footprint_from_photo(image, spec, ppm=8.0, res=0.25, margin_mm=60.0, intrinsics=None):
    """The ink footprint of a footprint photo as a `Footprint` in the S1 frame (X right, Y up the page, mm), plus statistics and flags.
    flags: footprint_low_contrast (paper and ink levels closer than MIN_CONTRAST grey levels), footprint_no_ink, footprint_touches_strip_edge (ink at the edge of the readable strip),
    footprint_fragmented (more than 6 islands: toes should give at most 5 plus the main print)."""
    rect = rectify_page(image, spec, ppm=ppm, intrinsics=intrinsics)
    out = dict(ok=False, flags=[], rectify={k: v for k, v in rect.items() if k != 'image'})
    if not rect['ok']:
        out['reason'] = f"board not found in the footprint photo: {rect['status']} ({rect.get('reason')})"
        return out
    mask, st = segment_ink(rect)
    out['stats'] = st
    if not mask.any() or not st['contrast'] >= 0.5 * MIN_CONTRAST:                 # no print on the paper: Otsu would only split the noise
        out['flags'].append('footprint_no_ink')
        out['reason'] = 'no ink found'
        return out
    if not st['contrast'] >= MIN_CONTRAST:
        out['flags'].append('footprint_low_contrast')
    if len(st['islands_mm2']) > 6:
        out['flags'].append('footprint_fragmented')
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    edge = max(2, int(round(3 * ppm)))
    x_lo, x_hi = int(round((STRIP_X[0] + rect['margin']) * ppm)), int(round((STRIP_X[1] + rect['margin']) * ppm))
    if xs.min() <= x_lo + int(round((STRIP_INSET + 0.5) * ppm)) or xs.max() >= x_hi - int(round((STRIP_INSET + 0.5) * ppm)):
        out['flags'].append('footprint_touches_strip_edge')
    # S1 raster: rows flipped (Y up), cropped around the ink, downsampled to `res`
    f = int(round(res * ppm))
    pad = int(round(margin_mm * ppm))
    r0, r1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    c0, c1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    r1 -= (r1 - r0) % f
    c1 -= (c1 - c0) % f
    sub = mask[r0:r1, c0:c1].astype(np.float32)
    small = cv2.resize(sub, ((c1 - c0) // f, (r1 - r0) // f), interpolation=cv2.INTER_AREA) >= 0.5
    flipped = small[::-1]
    # pixel (i', j') of `flipped` covers the top-view pixels rows r1 - (i'+1) f .. r1 - i' f - 1 and columns c0 + j' f .. c0 + (j'+1) f - 1: its centre in S1 mm
    xb_c = lambda j: ((c0 + j * f + 0.5 * (f - 1)) + 0.5) / ppm - rect['margin']
    yb_c = lambda i: ((r1 - 1 - i * f - 0.5 * (f - 1)) + 0.5) / ppm - rect['margin']
    X0, Y0 = xb_c(0), -yb_c(0)
    fp = Footprint(flipped, X0, Y0, res)
    # footprint geometry for the log (principal axes of the mask in S1)
    pts = np.c_[xs, ys].astype(float)
    xb, yb = board_of_pixel(rect, pts[:, 0], pts[:, 1])
    P = np.c_[xb, -yb]
    cen = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - cen).T))
    a = (P - cen) @ v[:, 1]
    b = (P - cen) @ v[:, 0]
    out.update(ok=True, footprint=fp, rect=rect, stats=dict(st, centroid_s1=cen.tolist(), length_mm=float(np.ptp(a)), width_mm=float(np.ptp(b)), axis_s1=v[:, 1].tolist(), res_mm=res))
    return out


def find_photo_markers(rect, kind='dot', n_expected=4, region_mm=60.0, min_contrast=30.0):
    """Centres (S1 X, Y; mm) of the registration markers seen in the top view, one per corner region of the page (within `region_mm` of the page corners, outside the blocks): a 6 mm dot
    ('dot') or the 15 mm circle of the cone base ('cone').  A marker differs from the paper by at least `min_contrast` grey levels (reflective dots are bright or dark depending on the light; both
    are taken).  Returns dict(centres (k, 2), diameters (k,)); the number found may differ from n_expected, the caller decides."""
    img, ppm, margin = rect['image'], rect['ppm'], rect['margin']
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    diam = 6.0 if kind == 'dot' else 15.0
    page_w = gray.shape[1] / ppm - 2 * margin
    page_h = gray.shape[0] / ppm - 2 * margin
    centres, diams = [], []
    for (cx, cy) in ((0, 0), (page_w, 0), (0, page_h), (page_w, page_h)):
        x0, x1 = max(0.0, cx - (0 if cx == 0 else region_mm)), (region_mm if cx == 0 else page_w)
        y0, y1 = max(0.0, cy - (0 if cy == 0 else region_mm)), (region_mm if cy == 0 else page_h)
        u0, u1 = int((x0 + margin) * ppm), int((x1 + margin) * ppm)
        v0, v1 = int((y0 + margin) * ppm), int((y1 + margin) * ppm)
        sub = cv2.medianBlur(gray[v0:v1, u0:u1], 5)
        bg = np.median(sub)
        cand = np.abs(sub.astype(float) - bg) > min_contrast
        # the blocks (dark squares with a black-and-white pattern) are not circles of the right size: area and circularity decide
        n, lab, st, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        best = None
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA] / ppm ** 2
            d_eq = 2.0 * np.sqrt(area / np.pi)
            w, h = st[i, cv2.CC_STAT_WIDTH] / ppm, st[i, cv2.CC_STAT_HEIGHT] / ppm
            if not (0.7 * diam <= d_eq <= 1.3 * diam) or max(w, h) > 1.4 * diam or min(w, h) < 0.6 * max(w, h):
                continue
            fill = area / (w * h) if w * h > 0 else 0.0
            if fill < 0.6:
                continue
            score = abs(d_eq - diam)
            if best is None or score < best[0]:
                m = lab == i
                yy, xx = np.nonzero(m)
                best = (score, float(xx.mean() + u0), float(yy.mean() + v0), d_eq)
        if best is not None:
            xb, yb = board_of_pixel(rect, best[1], best[2])
            centres.append([float(xb), float(-yb)])
            diams.append(best[3])
    return dict(centres=np.array(centres).reshape(-1, 2), diameters=np.array(diams))
