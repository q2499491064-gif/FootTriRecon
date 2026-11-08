"""A2-TC: the A2 edge relocation extended to the toe-tip contact band (analysis plan "A2 两端延伸到趾尖贴地带", v3 candidate).

Starting point is M2, the A2 "ends only" mask (60 mm blocks).  Inside a band of the outline - the toe end block, close to the 2D convex hull of the view mask, with a dark strip (skin or contact shadow) just outside
the A2 edge - the edge is read a second time with a colour model that treats the contact shadow as background: the angle between the linear RGB vector of a pixel and the bright-paper colour (a shadow keeps the
chromaticity of the sheet and only lowers the brightness, Horprasert et al. 1999).  Everywhere else the mask is M2, bit for bit.

    relocate_band(image_bgr, mask, mm_per_px, weights=<A2 end weights>, toe_weights=<toe block>, black=<projected black board squares>)
        -> dict(ok, mask (the variant asked for with `model` / `prior_mm`), masks {m2, n1, n0, tc}, stats, flags, ...)

All profiles are read on the outward normals of the starting (SAM) contour exactly as `relocate_edge` does; positions are pixels along the normal, + = outward, relative to that contour.

    m2  A2 with the end weights (what `relocate_edge(weights=...)` gives)
    n1  the plain colour axis (skin -> paper) with the position prior of A2, in the band: equal to m2 (a check, bit for bit)
    n0  the same colour axis without the position prior in the band (diagnostic: with a shadow it lands on the outer edge of the shadow; never adopted)
    tc  the shadow colour model in the band: chroma angle to the paper colour, gradient 0 on dark pixels, search +-3 mm and position prior (SD `prior_mm`) around the A2 edge, the weak-peak reference is the
        median of the peaks of the band samples of the view and a sample weaker than 0.25 of it keeps the A2 edge (no fall-back to SAM), shadow-capture guard (below)

The band (analysis plan 2.2): per contour sample (1) inside the toe end block (`toe_weights` > 0.5); (2) at most `HULL_MM` from the 2D convex hull of the view mask; (3) the median projection of the profile on
the A2 colour axis over +0.5..+2.5 mm outside the A2 edge is < `OUTER_MAX` (0 = skin median colour, 1 = bright paper); not (4) the +-3 mm profile touches a black square of the board (projected with the view calibration:
`black`).  The sample flags are made a contiguous band the way A2 makes its shifts a contour: majority filter over `MEDIAN_MM`, then a Gaussian taper of `ENDS_TAPER_MM` (the taper of the block edge); the band weight w
multiplies the change of the shift: shift = shift(M2) + w * (shift(model) - shift(A2)).  Where w = 0 the mask is M2.

Shadow-capture guard (2.4): a band sample is `double` when the unweighted A2 transition (n0) is >= `DOUBLE_MM` beyond the weighted one (n1), and `captured` when the tc edge is >= n0 - `CAPTURE_MM`; a view whose band
has more than `CAPTURE_SHARE` double-and-captured samples reverts its tc band to M2, flag `toe_band_shadow_capture`.  Census (2.1): profile classes single / double / dark edge and the share of nail-edge candidates.
Nothing here uses a scan.  The constants below are those of table 2.6 of the analysis plan; the others are those of `edge_relocate.py`.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from .edge_bias import ENDS_TAPER_MM
from .edge_relocate import (HALF_BAND_MM, IMAGE_SIGMA_PX, MEDIAN_MM, MIN_REL_STRENGTH, NORMAL_SIGMA_PX, PRIOR_MM, PROFILE_SIGMA_PX, SMOOTH_MM, SS, STEP_PX, _contour, _normals, _resample, colour_axis,
                            relocate_edge, to_space)

# analysis plan table 2.6 (all fixed before any TC run)
HULL_MM = 0.5                  # band condition 2: distance to the 2D convex hull of the view mask
OUTER_MM = (0.5, 2.5)          # band condition 3: the segment outside the A2 edge
OUTER_MAX = 0.5                # band condition 3: median projection on the A2 colour axis below this (midpoint skin - paper)
DARK_FLOOR = 0.1               # pixels with |I| < DARK_FLOOR * |c_P| have no reliable chroma angle: gradient 0
DOUBLE_MM = 1.0                # double transition: n0 - n1 >= this
CAPTURE_MM = 0.5               # captured: tc >= n0 - this
CAPTURE_SHARE = 0.30           # a view with more than this share of double-and-captured band samples reverts its band to M2

# census only (2.1): the analysis plan names the three profile classes and the nail-edge candidate, the operational reading is fixed here, before the first run, and is not a criterion
INNER_MM = (-2.0, -0.5)        # dark edge: the outer segment is darker than this segment inside the A2 edge, and its chroma angle is still skin-like (projection < OUTER_MAX)
NAIL_MM = (-4.0, -0.5)         # nail-edge candidate: a bright -> dark transition (outward) in this window inside the A2 edge ...
NAIL_HALF_MM = 0.75            # ... read as the luminance difference between its two sides at this distance
NAIL_MIN_REL = MIN_REL_STRENGTH  # ... of at least this share of the skin - paper luminance difference, with a rising chroma angle ...
NAIL_CHROMA_RISE = 0.10        # ... by at least this share of the skin - paper chroma angle (skin-likeness projection falls by this)
DIAG_HALF_MM = 5.0             # half-width of the diagnostic profile of the conditions and of the census
BLACK_MARGIN_PX = int(np.ceil(2.0 * IMAGE_SIGMA_PX))      # the black squares are grown by the reach of the image smoothing (2 sigma) before the profiles are tested against them
LUMA_BGR = np.array([0.0722, 0.7152, 0.2126])
MIN_CHROMA_CONTRAST = dict(angle=0.05, rg=0.02)    # implementation guard (not in table 2.6): an object whose colour is within ~3 deg (rg: 0.02) of the paper chromaticity (a black object) has no chroma contrast to read: the band keeps M2

# the board (marked_a4_v2: four 30 mm diamond blocks at the corners of the A4 page).  The cameras handed to `black_mask` are the working-frame cameras of B4 (`b4_run_c5.camera_from_entry`): the page frame, origin at the corner of the
# page, x to the right of the page, y toward its top, z out of the paper.  The `cameras.json` files (`derived/c5/b4_inputs`, p1scan, p2scan, rigid) hold the world "A4 centre" (origin at the page centre); `camera_from_entry` shifts it by (105, 148.5, 0).
BLOCK_CENTRES = [(30.0, 30.0), (180.0, 30.0), (30.0, 267.0), (180.0, 267.0)]


def black_squares_mm():
    """The black parts of the four diamond blocks in the working frame of the cameras (mm, page frame, origin at the page corner): the five 10 mm chess squares and the four 7 mm marker squares of every block, as a list of 4 x 2 polygons.  The four blocks and
    every block are symmetric under mirroring in x and in y, so the sense of the y axis does not matter."""
    polys = []
    for bx, by in BLOCK_CENTRES:
        for dx, dy, side in [(0, 0, 10.0), (10, 10, 10.0), (-10, 10, 10.0), (10, -10, 10.0), (-10, -10, 10.0), (0, 10, 7.0), (0, -10, 7.0), (10, 0, 7.0), (-10, 0, 7.0)]:
            cx, cy = bx + dx, by + dy
            h = side / 2
            polys.append(np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]]))
    return polys


def black_mask(camera, size_wh):
    """Bool image (size_wh = (width, height)) of the black board squares projected with `camera` (a `direct_measure.geometry.Camera` of that image), grown by `BLACK_MARGIN_PX`."""
    m = np.zeros((size_wh[1], size_wh[0]), np.uint8)
    for poly in black_squares_mm():
        uv = camera.project(np.c_[poly, np.zeros(4)])[0]
        if np.all(np.isfinite(uv)):
            cv2.fillConvexPoly(m, np.round(uv).astype(np.int32).reshape(-1, 1, 2), 1)
    if BLACK_MARGIN_PX:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BLACK_MARGIN_PX + 1,) * 2))
    return m > 0


def _sample(img, p, nrm, centre_px, t, interp=cv2.INTER_LINEAR):
    """img (h, w[, 3]) read at p + nrm * (centre + t) for every contour sample (n) and offset (T): (n, T[, 3])."""
    off = np.asarray(centre_px, float)[:, None] + t[None, :]
    xs = (p[:, 0:1] + nrm[:, 0:1] * off).astype(np.float32)
    ys = (p[:, 1:2] + nrm[:, 1:2] * off).astype(np.float32)
    if img.ndim == 2:
        return cv2.remap(img, xs, ys, interp, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([cv2.remap(img[..., k], xs, ys, interp, borderMode=cv2.BORDER_REPLICATE) for k in range(img.shape[2])], axis=-1)


def chroma_feature(v, fg, bg, kind='angle'):
    """(s, |v|, contrast) of linear RGB vectors v (..., 3 in BGR order): s = 1 - theta / theta_skin, with theta the angle between v and the paper colour `bg` and theta_skin the angle of the skin colour `fg`
    (0 = skin, 1 = paper or its shadow); kind 'rg': the distance between the normalised rg chromaticities instead of the angle.  contrast = theta_skin (rad) or the rg distance of the skin."""
    nv = np.linalg.norm(v, axis=-1)
    if kind == 'angle':
        nb = np.linalg.norm(bg)
        ang = np.arccos(np.clip((v @ bg) / np.maximum(nv * nb, 1e-12), -1.0, 1.0))
        c = float(np.arccos(np.clip(fg @ bg / max(np.linalg.norm(fg) * nb, 1e-12), -1.0, 1.0)))
        return 1.0 - ang / max(c, 1e-12), nv, c
    if kind == 'rg':
        def rg(x):
            return (x / np.maximum(x.sum(axis=-1, keepdims=True), 1e-12))[..., [2, 1]]
        d = np.linalg.norm(rg(v) - rg(bg), axis=-1)
        c = float(np.linalg.norm(rg(fg) - rg(bg)))
        return 1.0 - d / max(c, 1e-12), nv, c
    raise ValueError(kind)


def _peaks(g, t, wt, min_rel, ref_mask=None):
    """The steepest transition of every profile (rows of g, offsets t, optional position weight wt): (shift, strength, inner, ok, ref).  The reference strength is the median over the `inner` samples (of ref_mask if given)."""
    k = np.argmax(g * wt[None, :], axis=1)
    ar = np.arange(len(g))
    inner = (k > 0) & (k < len(t) - 1)
    k1 = np.clip(k, 1, len(t) - 2)
    ym, y0, yp = g[ar, k1 - 1], g[ar, k1], g[ar, k1 + 1]
    den = ym - 2 * y0 + yp
    with np.errstate(divide='ignore', invalid='ignore'):
        sub = np.where(np.abs(den) > 1e-12, 0.5 * (ym - yp) / den, 0.0)
    shift = t[k1] + np.clip(sub, -1, 1) * STEP_PX
    sel = inner if ref_mask is None else inner & ref_mask
    ref = float(np.median(y0[sel])) if sel.any() else 0.0
    ok = inner & (y0 >= min_rel * ref) & (ref > 0)
    return shift, y0, inner, ok, ref


def _filter(d, mm_per_px, spacing, median_mm=MEDIAN_MM, smooth_mm=SMOOTH_MM):
    mw = max(int(round(median_mm / mm_per_px / spacing)) | 1, 3)
    d = median_filter(d, size=mw, mode='wrap')
    return gaussian_filter1d(d, max(smooth_mm / mm_per_px / spacing, 0.5), mode='wrap')


def _raster(p, nrm, shift, shape):
    poly = p + nrm * shift[:, None]
    h, w = shape
    big = np.zeros((h * SS, w * SS), np.uint8)
    cv2.fillPoly(big, [np.round((poly + 0.5) * SS - 0.5).astype(np.int32).reshape(-1, 1, 2)], 1)
    return cv2.resize(big.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5


def _assemble(mask, p, nrm, shift, composed, ref_zero=None):
    """The mask of a total shift: composed (ends / band variants): only the pixels the shift changes against the unshifted re-rasterisation, as `relocate_edge` with `weights`; otherwise the re-rasterised contour."""
    new = _raster(p, nrm, shift, mask.shape)
    if not composed:
        return new
    ref = _raster(p, nrm, np.zeros(len(p)), mask.shape) if ref_zero is None else ref_zero
    return (mask | (new & ~ref)) & ~(ref & ~new)


def _dist_stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(n=0, median=None, mean=None, p10=None, p90=None)
    return dict(n=int(len(x)), median=float(np.median(x)), mean=float(x.mean()), p10=float(np.quantile(x, 0.1)), p90=float(np.quantile(x, 0.9)))


def relocate_band(image_bgr, mask, mm_per_px, band='toe_contact', model='shadow', half_band_mm=HALF_BAND_MM, median_mm=MEDIAN_MM, smooth_mm=SMOOTH_MM, min_rel_strength=MIN_REL_STRENGTH,
                  prior_mm=PRIOR_MM, weights=None, toe_weights=None, black=None, chroma='angle', outer_max=OUTER_MAX, dark_floor=DARK_FLOOR, guard=True, a2_prior_mm=PRIOR_MM, census_only=False, outer_ref='a2', want=('m2', 'n1', 'n0', 'tc'), cache=None):
    """The toe-tip contact band variants of one view.  `mask`: bool starting (SAM) mask of the image's size; `weights`: the A2 end weights (function (points, spacing) -> 0..1, `end_block_weights` of the heel and
    toe end points) that make the mask M2, None = A2 on the whole contour (the rigid-object check); `toe_weights`: the same for the toe end point only (band condition 1), None = the whole contour; `black`: bool
    image of the projected black board squares or None; `model`: 'shadow' (tc) or 'plain' (n1 when `prior_mm` is truthy, else n0) selects `out['mask']`; `prior_mm` is the position prior of tc (0 = none).
    `census_only`: only the band and the census, no tc.  `want`: the masks to rasterise (speed only; the others are None); `cache`: a dict that keeps the A2 runs, the image and the M2 mask between calls on the same view (the sensitivity variants).  `outer_ref`: the edge the segments of band condition 3 and of the census are measured from: 'a2' = the A2 / M2 edge (pre-set reading), 'start' = the starting
    (SAM) contour (information only, for the reading of "the edge" in 2.2).  Returns dict(ok, reason, mask, masks, stats, flags, points, normals, w_band, ...)."""
    if band != 'toe_contact':
        raise ValueError(band)
    out = dict(ok=False, reason=None, flags=[])
    common = dict(half_band_mm=half_band_mm, median_mm=median_mm, smooth_mm=smooth_mm, min_rel_strength=min_rel_strength, space='linear')
    cache = {} if cache is None else cache
    if 'r1' not in cache:
        cache['r1'] = relocate_edge(image_bgr, mask, mm_per_px, prior_mm=a2_prior_mm or None, **common)                # A2 on the whole contour, with the prior: n1
        if cache['r1']['ok']:
            cache['r0'] = relocate_edge(image_bgr, mask, mm_per_px, prior_mm=None, **common)                           # n0: no prior
            cache['img'] = to_space(image_bgr, 'linear')
            cache['axis'] = colour_axis(cache['img'], mask, mm_per_px)
    r1 = cache['r1']
    if not r1['ok']:
        out['reason'] = 'a2: ' + str(r1['reason'])
        return out
    r0 = cache['r0']
    c = _contour(mask)
    p, spacing = _resample(c, 1.0)
    q, nrm = _normals(p, NORMAL_SIGMA_PX / 1.0)
    p = q + 0.5 * nrm
    assert np.array_equal(p, r1['points'])
    n = len(p)
    h, w = mask.shape
    img = cache['img']
    fg, bg, u, contrast = cache['axis']
    sh1 = r1['shift_px']                                                                                      # A2 shift of every sample (px), the A2 edge is p + nrm * sh1
    w_end = np.ones(n) if weights is None else np.asarray(weights(p, spacing), float)
    s_m2 = sh1 * w_end
    composed = weights is not None
    if 'ref0' not in cache:
        cache['ref0'] = _raster(p, nrm, np.zeros(n), mask.shape) if composed else None
        cache['m2'] = _assemble(mask, p, nrm, s_m2, composed, cache['ref0'])
    ref0 = cache['ref0']
    masks = dict(m2=cache['m2'])

    # ---- the band
    td = np.arange(-DIAG_HALF_MM / mm_per_px, DIAG_HALF_MM / mm_per_px + 1e-9, STEP_PX)
    t_mm = td * mm_per_px
    prof_d = _sample(img, p, nrm, sh1 if outer_ref == 'a2' else np.zeros(n), td)                              # profile centred on the A2 edge (or the starting contour)
    s_axis = ((prof_d - fg[None, None, :]) @ u) / contrast                                                    # the A2 colour axis, 0 skin, 1 paper
    outer = (t_mm >= OUTER_MM[0]) & (t_mm <= OUTER_MM[1])
    inner = (t_mm >= INNER_MM[0]) & (t_mm <= INNER_MM[1])
    cond3 = np.median(s_axis[:, outer], axis=1) < outer_max
    hull = cv2.convexHull(p.astype(np.float32))
    hull_d = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in p])                 # + inside, 0 on the hull
    cond2 = np.abs(hull_d) * mm_per_px <= HULL_MM
    cond1 = np.ones(n, bool) if toe_weights is None else np.asarray(toe_weights(p, spacing), float) > 0.5
    half = half_band_mm / mm_per_px
    t = np.arange(-half, half + 1e-9, STEP_PX)
    touch = np.zeros(n, bool)
    if black is not None and black.any():
        b8 = black.astype(np.uint8)
        touch = (_sample(b8, p, nrm, np.zeros(n), t, cv2.INTER_NEAREST) > 0).any(axis=1) | (_sample(b8, p, nrm, sh1, t, cv2.INTER_NEAREST) > 0).any(axis=1)
    cand = cond1 & cond2 & cond3
    band = cand & ~touch
    mwb = max(int(round(median_mm / mm_per_px / spacing)) | 1, 3)
    in_f = median_filter(band.astype(float), size=mwb, mode='wrap') > 0.5
    w_band = np.clip(gaussian_filter1d(in_f.astype(float), max(ENDS_TAPER_MM / mm_per_px / spacing, 0.5), mode='wrap'), 0.0, 1.0)
    stats = dict(n_samples=int(n), mm_per_px=float(mm_per_px), n_cond1=int(cond1.sum()), n_cond12=int((cond1 & cond2).sum()), n_cond123=int(cand.sum()), toe_band_marker_near=int((cand & touch).sum()),
                 n_touch_black=int((cond1 & touch).sum()), n_band=int(band.sum()), band_share_of_block=float(band.sum() / max(cond1.sum(), 1)), band_weight_share=float(np.mean(w_band > 0.5)))
    out.update(points=p, normals=nrm, w_band=w_band, band_samples=band, a2_shift_px=sh1, m2_shift_px=s_m2, spacing=spacing, contrast=float(r1['contrast']), n_ok=int(r1['n_ok']), n_samples=int(n),
               half_band_px=float(r1['half_band_px']), end_weights=w_end)

    # ---- the three transitions of the plain colour axis (n1 = A2 with the prior, n0 = without) on their own profiles, as relocate_edge read them
    ok1, raw1 = r1['ok_samples'], r1['raw_shift_px']
    ok0, raw0 = (r0['ok_samples'], r0['raw_shift_px']) if r0['ok'] or 'ok_samples' in r0 else (np.zeros(n, bool), np.zeros(n))
    d0 = (r0['shift_px'] - sh1) if r0['ok'] else np.zeros(n)
    double = ok1 & ok0 & ((raw0 - raw1) * mm_per_px >= DOUBLE_MM)

    # ---- census (2.1): the profile classes of the band samples, photo side only
    lum = prof_d @ LUMA_BGR
    s_ang_d, nv_d, theta_skin = chroma_feature(prof_d, fg, bg, 'angle')
    dark_edge = (np.median(lum[:, outer], axis=1) < np.median(lum[:, inner], axis=1)) & (np.median(s_ang_d[:, outer], axis=1) < outer_max)
    nail_sel = np.where((t_mm >= NAIL_MM[0]) & (t_mm <= NAIL_MM[1]))[0]
    g_lum = gaussian_filter1d(np.gradient(lum, STEP_PX, axis=1), PROFILE_SIGMA_PX / STEP_PX, axis=1, mode='nearest')
    ar = np.arange(n)
    kk = nail_sel[np.argmin(g_lum[:, nail_sel], axis=1)]
    hs = int(round(NAIL_HALF_MM / mm_per_px / STEP_PX))
    kin, kout = np.clip(kk - hs, 0, len(td) - 1), np.clip(kk + hs, 0, len(td) - 1)
    lum_contrast = abs(float((bg - fg) @ LUMA_BGR))
    nail = ((lum[ar, kin] - lum[ar, kout]) >= NAIL_MIN_REL * lum_contrast) & ((s_ang_d[ar, kin] - s_ang_d[ar, kout]) >= NAIL_CHROMA_RISE)
    nb = max(int(band.sum()), 1)
    cls_double = band & double
    cls_dark = band & ~double & dark_edge
    cls_single = band & ~double & ~dark_edge
    stats.update(census=dict(single=float(cls_single.sum() / nb), double=float(cls_double.sum() / nb), dark_edge=float(cls_dark.sum() / nb), double_or_dark=float((cls_double | cls_dark).sum() / nb),
                             dark_edge_any=float((band & dark_edge).sum() / nb), nail_candidate=float((band & nail).sum() / nb), n_band=int(band.sum())))

    # ---- n0 / n1 variants: the band takes the A2 shift (n1, = M2) or the A2 shift without the prior (n0)
    s_n1 = s_m2 + w_band * 0.0
    s_n0 = s_m2 + w_band * d0
    masks['n1'] = _assemble(mask, p, nrm, s_n1, composed, ref0) if 'n1' in want else None
    masks['n0'] = _assemble(mask, p, nrm, s_n0, composed, ref0) if 'n0' in want else None
    shifts = dict(m2=s_m2, n1=s_n1, n0=s_n0, tc=s_m2)
    out['shifts'] = shifts
    stats['n0_minus_m2_mm'] = _dist_stats(((w_band * d0) * mm_per_px)[w_band > 0.5])
    stats['double_share'] = float(double[band].sum() / nb)

    flags = ['toe_band_marker_near'] if stats['toe_band_marker_near'] else []
    if census_only or band.sum() == 0:
        if band.sum() == 0:
            flags.append('toe_band_empty')
        stats['tc_diff_pixels'] = 0
        masks['tc'] = masks['m2']
        stats['tc_minus_m2_mm'] = _dist_stats([])
        out.update(ok=True, masks=masks, stats=stats, flags=flags)
        out['mask'] = masks['tc'] if model == 'shadow' else (masks['n1'] if prior_mm else masks['n0'])
        return out

    # ---- tc: the chroma-angle edge, search +-3 mm and prior around the A2 edge
    prof = _sample(img, p, nrm, sh1, t)
    s_tc, nv, c_theta = chroma_feature(prof, fg, bg, chroma)
    if c_theta < MIN_CHROMA_CONTRAST[chroma]:
        flags.append('toe_band_no_chroma_contrast')
        masks['tc'] = masks['m2']
        stats['tc_minus_m2_mm'] = _dist_stats([])
        out.update(ok=True, masks=masks, stats=stats, flags=flags)
        out['mask'] = masks['tc'] if model == 'shadow' else (masks['n1'] if prior_mm else masks['n0'])
        return out
    floor = dark_floor * np.linalg.norm(bg)
    dark = nv < floor
    bad = dark.copy()
    bad[:, 1:] |= dark[:, :-1]
    bad[:, :-1] |= dark[:, 1:]
    g = np.gradient(s_tc, STEP_PX, axis=1)
    g[bad] = 0.0
    g = gaussian_filter1d(g, PROFILE_SIGMA_PX / STEP_PX, axis=1, mode='nearest')
    wt = np.exp(-0.5 * (t * mm_per_px / prior_mm) ** 2) if prior_mm else np.ones_like(t)
    shift_t, strength_t, inner_t, ok_t, ref_t = _peaks(g, t, wt, min_rel_strength, ref_mask=band)
    use = ok_t & (w_band > 1e-3)
    d_raw = np.where(use, shift_t, 0.0)                                                                       # offset from the A2 edge; 0 = keep the A2 edge (weak peak or outside the band)
    d_tc = _filter(d_raw, mm_per_px, spacing, median_mm, smooth_mm)
    captured = ok_t & ok0 & ((sh1 + shift_t - raw0) * mm_per_px >= -CAPTURE_MM)
    dc = double & captured
    dc_share = float(dc[band].sum() / nb)
    w_tc = w_band
    if guard and dc_share > CAPTURE_SHARE:
        flags.append('toe_band_shadow_capture')
        w_tc = np.zeros(n)
    s_tc_total = s_m2 + w_tc * d_tc
    shifts['tc'] = s_tc_total
    masks['tc'] = _assemble(mask, p, nrm, s_tc_total, composed, ref0)
    diff = masks['tc'] ^ masks['m2']
    near = w_band > 1e-3
    ys, xs = np.nonzero(diff)
    stats['tc_diff_pixels'] = int(diff.sum())
    stats['tc_diff_max_dist_mm'] = float(cKDTree(p[near]).query(np.c_[xs, ys].astype(float))[0].max() * mm_per_px) if len(xs) and near.any() else 0.0
    px_dark = dark[band]
    stats.update(double_captured_share=dc_share, captured_share=float(captured[band].sum() / nb), weak_share=float((~ok_t)[band].sum() / nb), dark_pixel_share=float(px_dark.mean()) if px_dark.size else None,
                 tc_ref_strength=ref_t, chroma_contrast=c_theta, tc_minus_m2_mm=_dist_stats(((w_tc * d_tc) * mm_per_px)[w_band > 0.5]), tc_raw_offset_mm=_dist_stats((d_raw * mm_per_px)[band & use]),
                 w_tc_share=float(np.mean(w_tc > 0.5)))
    out.update(tc_offset_px=d_tc, n0_offset_px=d0, tc_raw_offset_px=d_raw, tc_strength=strength_t, captured=captured, double=double)
    out.update(ok=True, masks=masks, stats=stats, flags=flags)
    out['mask'] = masks['tc'] if model == 'shadow' else (masks['n1'] if prior_mm else masks['n0'])
    return out
