"""A2: relocate the edge of a mask inside a narrow band from the image gradient (sub-pixel).

The silhouette edge of an object lies where the image passes from the object colour to the background colour.  A mask that comes from a segmentation network sits at its own decision boundary, which can be
a fraction of a millimetre off that edge (rigid objects: 0.74 mm inside the model edge, per side).  Here the boundary of the mask is only the starting line: along the outward normal of every boundary sample
the image is read over +-`half_band_mm`, projected on the object -> background colour axis, and the position of the steepest transition is taken as the edge (parabolic sub-pixel peak).  Samples without a clear
transition are replaced by their neighbours, the shifts are median-filtered and smoothed along the contour, and the corrected boundary is rasterised again.

  relocate_edge(image_bgr, mask, mm_per_px, ...)  ->  dict(mask, shift_px (per sample, + = outward), points, normals, ok, strength, ...)

The image should be the highest-resolution one that is available (the rectified photo, 0.2-0.3 mm per pixel); the mask may come from any frame, brought into the image frame first.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .edge_bias import ENDS_TAPER_MM

HALF_BAND_MM = 3.0
STEP_PX = 0.25                 # profile sampling step along the normal
IMAGE_SIGMA_PX = 0.8           # smoothing of the image before sampling (sensor / JPEG noise), symmetric, does not move an edge
PROFILE_SIGMA_PX = 1.0         # smoothing of the derivative profile
NORMAL_SIGMA_PX = 3.0          # smoothing of the contour for the normals
MEDIAN_MM = 5.0                # median filter of the shifts along the contour
SMOOTH_MM = 1.2                # Gaussian smoothing of the shifts along the contour
MIN_REL_STRENGTH = 0.25        # a sample whose peak is weaker than this share of the median peak is replaced by its neighbours
RING_MM = (5.0, 15.0)          # background colour: ring outside the mask
CORE_MM = 6.0                  # object colour: mask eroded by this
SS = 4                         # supersampling of the re-rasterised mask
PRIOR_MM = 1.0                 # the transition is searched with a Gaussian weight (SD in mm, centre = the starting boundary): of two transitions the nearer one wins unless the other is much steeper; None = unweighted
END_BLOCK_MM = 120.0           # ends only: side of the square block around each end point (the S1.2 specification, third-round specification: 120 mm; its second tier is 60 mm); fixed beforehand, not tuned on any foot
END_BLOCK_TIERS_MM = (120.0, 60.0)
GAP_TAPER_MM = 4.0             # a sample without a clear transition takes the interpolated shift of its neighbours, faded out with the distance (along the contour) to the nearest sample that has one


def _contour(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    return c if len(c) >= 20 else None


def _resample(c, step=1.0):
    """Closed polyline resampled at uniform arc length `step` (pixels)."""
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))]
    total = d[-1]
    n = max(int(round(total / step)), 20)
    s = np.linspace(0.0, total, n, endpoint=False)
    cc = np.vstack([c, c[:1]])
    return np.c_[np.interp(s, d, cc[:, 0]), np.interp(s, d, cc[:, 1])], total / n


def _normals(p, sigma_samples):
    """Outward unit normals of a closed polyline (a copy of the polyline smoothed along its length is differentiated)."""
    q = np.c_[gaussian_filter1d(p[:, 0], sigma_samples, mode='wrap'), gaussian_filter1d(p[:, 1], sigma_samples, mode='wrap')]
    t = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.c_[t[:, 1], -t[:, 0]]
    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])      # image coordinates (y down): positive area = clockwise on screen
    return q, (nrm if area > 0 else -nrm)


def to_space(image_bgr, space):
    """The image in the colour space the edge is read in, float32, smoothed by IMAGE_SIGMA_PX.  'linear': linear RGB (inverse sRGB curve, so values are proportional to the light and a blurred edge
    has its steepest slope where half of the pixel is covered); 'lab': CIE Lab (cube-root lightness: the steepest slope of a blurred edge lies toward the dark side)."""
    if space == 'linear':
        c = image_bgr.astype(np.float32) / 255.0
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
        return cv2.GaussianBlur(lin, (0, 0), IMAGE_SIGMA_PX)
    if space == 'lab':
        return cv2.cvtColor(cv2.GaussianBlur(image_bgr, (0, 0), IMAGE_SIGMA_PX), cv2.COLOR_BGR2LAB).astype(np.float32)
    raise ValueError(space)


def colour_axis(img, mask, mm_per_px):
    """Object and background colour (medians of the eroded mask and of a ring outside it) and the unit axis from the object to the background."""
    core = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(CORE_MM / mm_per_px)) + 1,) * 2)) > 0
    lo, hi = (int(round(r / mm_per_px)) for r in RING_MM)
    outer = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hi + 1,) * 2)) > 0
    inner = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lo + 1,) * 2)) > 0
    ring = outer & ~inner
    if core.sum() < 50 or ring.sum() < 50:
        return None
    fg, bg = np.median(img[core], axis=0), np.median(img[ring], axis=0)
    ax = bg - fg
    n = float(np.linalg.norm(ax))
    return (fg, bg, ax / n, n) if n > 1e-6 else None


def end_block_weights(centres_px, mm_per_px, block_mm=END_BLOCK_MM, taper_mm=ENDS_TAPER_MM, ground_px=None):
    """The `weights` argument of `relocate_edge` for the ends-only variant: a function (points, spacing) -> weight per contour sample, 1 inside the square block of side `block_mm` (axis-parallel in the image) around
    any of the end points `centres_px` (the heel and toe points of B4, projected into the image), 0 elsewhere, smoothed along the contour with a Gaussian of `taper_mm` (the taper of the b_end correction,
    `edge_bias.ENDS_TAPER_MM`) so that the moved outline has no step where it enters or leaves a block.  The classes are those of the photo side (B4's own axis and end points), nothing of a scan.

    `ground_px` (optional, one image point (x, y) per end point: where the end point dropped vertically onto the sheet, z = 0, projects to): the block to the ground.  The end point of B4 sits 20-30 mm above the sheet,
    so the square around it is not centred on the contact line of the foot; with `ground_px` the block is the square swept along the vertical, from the end point down to its ground point (the union of the squares around
    every point of that segment: the width, and the edge on the far side of the ground point, are those of the square, the block grows by the length of the segment toward the ground).  The taper is the same, no new
    constant.  `ground_px=None`: the square block as before."""
    half = 0.5 * block_mm / mm_per_px
    centres = np.asarray(centres_px, float).reshape(-1, 2)
    grounds = centres if ground_px is None else np.asarray(ground_px, float).reshape(-1, 2)

    def weights(points, spacing):
        ind = np.zeros(len(points))
        for c, g in zip(centres, grounds):
            reach = np.full(len(points), np.inf)                                                                   # Chebyshev distance of each sample to the segment c -> g
            for t in np.linspace(0.0, 1.0, int(np.ceil(np.linalg.norm(g - c) / 0.5)) + 1):
                reach = np.minimum(reach, np.abs(points - (c + t * (g - c))).max(axis=1))
            ind = np.maximum(ind, reach <= half)
        return np.clip(gaussian_filter1d(ind, max(taper_mm / mm_per_px / spacing, 0.5), mode='wrap'), 0.0, 1.0)

    return weights


def relocate_edge(image_bgr, mask, mm_per_px, half_band_mm=HALF_BAND_MM, median_mm=MEDIAN_MM, smooth_mm=SMOOTH_MM, min_rel_strength=MIN_REL_STRENGTH, space='linear', prior_mm=PRIOR_MM, weights=None, band=None, model='shadow',
                  **band_kw):
    """Corrected mask and the per-sample edge shifts (pixels, + = outward of the starting boundary).  `mask` is a bool array of the image's size, `mm_per_px` the scale at the object.
    `weights` (a function (points, spacing) -> weights in 0..1 per boundary sample, e.g. `end_block_weights`): the shifts are multiplied by them before the boundary is rasterised, so that the mask
    keeps its starting boundary where the weight is 0 (the ends-only variant); `shift_px` is then the weighted shift and `weights` the weights.
    `band='toe_contact'` (v3 candidate A2-TC, `toe_contact.py`): the toe-tip contact band is read a second time, `model='shadow'` with the chroma-angle colour model (tc) or `model='plain'` with the A2 colour axis
    (`prior_mm` 0: n0, else n1 = M2); `weights` is then the A2 end weights that make M2 and the extra keyword arguments (`toe_weights`, `black`, ...) are those of `toe_contact.relocate_band`, whose result dict is returned."""
    if band is not None:
        if space != 'linear':
            raise ValueError('the toe-tip contact band is read in linear RGB')
        from .toe_contact import relocate_band
        return relocate_band(image_bgr, mask, mm_per_px, band=band, model=model, half_band_mm=half_band_mm, median_mm=median_mm, smooth_mm=smooth_mm, min_rel_strength=min_rel_strength, prior_mm=prior_mm,
                             weights=weights, **band_kw)
    h, w = mask.shape
    out = dict(ok=False, reason=None)
    c = _contour(mask)
    if c is None:
        out['reason'] = 'no contour'
        return out
    # the pixel-centre contour lies half a pixel inside the boundary of the mask region
    p, spacing = _resample(c, 1.0)
    q, nrm = _normals(p, NORMAL_SIGMA_PX / 1.0)
    p = q + 0.5 * nrm
    img = to_space(image_bgr, space)
    axis = colour_axis(img, mask, mm_per_px)
    if axis is None:
        out['reason'] = 'colour axis'
        return out
    fg, bg, u, contrast = axis
    half = half_band_mm / mm_per_px
    t = np.arange(-half, half + 1e-9, STEP_PX)
    xs = (p[:, 0:1] + nrm[:, 0:1] * t[None, :]).astype(np.float32)
    ys = (p[:, 1:2] + nrm[:, 1:2] * t[None, :]).astype(np.float32)
    prof = np.stack([cv2.remap(img[..., k], xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(3)], axis=-1)     # (n, T, 3)
    s = ((prof - fg[None, None, :]) @ u) / contrast                                                         # 0 = object colour, 1 = background colour
    g = np.gradient(s, STEP_PX, axis=1)                                                                    # per pixel along the outward normal; > 0 where the object turns into background
    g = gaussian_filter1d(g, PROFILE_SIGMA_PX / STEP_PX, axis=1, mode='nearest')
    wt = np.exp(-0.5 * (t * mm_per_px / prior_mm) ** 2) if prior_mm else np.ones_like(t)
    k = np.argmax(g * wt[None, :], axis=1)
    n = len(p)
    ar = np.arange(n)
    inner = (k > 0) & (k < len(t) - 1)
    k1 = np.clip(k, 1, len(t) - 2)
    ym, y0, yp = g[ar, k1 - 1], g[ar, k1], g[ar, k1 + 1]
    den = ym - 2 * y0 + yp
    sub = np.where(np.abs(den) > 1e-12, 0.5 * (ym - yp) / den, 0.0)
    shift = t[k1] + np.clip(sub, -1, 1) * STEP_PX
    strength = y0
    ref = np.median(strength[inner]) if inner.any() else 0.0
    ok = inner & (strength >= min_rel_strength * ref) & (ref > 0)
    out.update(strength=strength, ok_samples=ok, n_samples=int(n), n_ok=int(ok.sum()), contrast=float(contrast), half_band_px=float(half), points=p, normals=nrm, raw_shift_px=shift)
    if ok.sum() < 0.3 * n:
        out['reason'] = 'few clear transitions'
        return out
    sh = shift.copy()
    idx = np.arange(n)
    gap = idx[~ok]
    if len(gap):
        oki = idx[ok]
        pos = np.searchsorted(oki, gap)
        left, right = oki[(pos - 1) % len(oki)], oki[pos % len(oki)]
        dist_mm = np.minimum((gap - left) % n, (right - gap) % n) * spacing * mm_per_px
        sh[gap] = np.interp(gap, oki, shift[ok], period=n) * np.exp(-dist_mm / GAP_TAPER_MM)
    mw = max(int(round(median_mm / mm_per_px / spacing)) | 1, 3)
    sh = median_filter(sh, size=mw, mode='wrap')
    sh = gaussian_filter1d(sh, max(smooth_mm / mm_per_px / spacing, 0.5), mode='wrap')
    if weights is not None:
        wts = np.asarray(weights(p, spacing), float)
        sh = sh * wts
        out['weights'] = wts

    def raster(shift):
        poly = p + nrm * shift[:, None]
        big = np.zeros((h * SS, w * SS), np.uint8)
        cv2.fillPoly(big, [np.round((poly + 0.5) * SS - 0.5).astype(np.int32).reshape(-1, 1, 2)], 1)
        return cv2.resize(big.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5, poly

    new, poly = raster(sh)
    if weights is not None:                                   # only the pixels the weighted shift changes against the unshifted contour: elsewhere the mask is the starting one, not the re-rasterised smoothed contour
        ref, _ = raster(np.zeros(n))
        new = (mask | (new & ~ref)) & ~(ref & ~new)
    out.update(ok=True, mask=new, shift_px=sh, polygon=poly)
    return out


def shifted_start(mask, mm, mm_per_px):
    """The starting mask dilated (mm > 0) or eroded (mm < 0) by |mm|: a start from the wrong side of the edge, for the convergence check."""
    r = int(round(abs(mm) / mm_per_px))
    if r == 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return (cv2.dilate if mm > 0 else cv2.erode)(mask.astype(np.uint8), k) > 0
