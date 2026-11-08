"""Visual hull of the foot from calibrated silhouettes (the conservative upper bound of every extent).

A silhouette keeps a signed distance map (positive inside, pixels) on a crop around the mask; a world point is inside a view
when its projection has signed distance >= -margin (margin > 0 dilates the mask, which can only loosen the hull). Points
that project outside the image are cut by that view when `outside_cut` (the default: the foot below 0.4 FL is entirely
in every image, which the quality check on the contour border labels verifies), otherwise they are not cut (unknown region).

Two readings of that signed distance (`sd_mode`).  'legacy' (the default: what every v1 result was made with): the Euclidean transform between pixel centres, `din - dout`.  Its zero level is the pixel-edge boundary of
the mask, but it is not a distance to that boundary: across the boundary it climbs 2 per pixel (+1 at the last inside pixel centre, -1 at the first outside one) and beyond it 1 per pixel, 0.3 - 0.5 px ahead of the
true distance.  A shift by k px (`Silhouette.eroded`, a hull margin `VisualHull.inside(margin_px)`) therefore moves the boundary by about k / 2 up to 1 px and by k - 0.4 px beyond.  'remap' (v2): the same map and the
same zero level, read through `legacy_to_px`, so that a shift or margin of k px moves the boundary by k px (residual <= 0.1 px on discs and rectangles of any orientation and curvature, `tests/test_silhouette_remap.py`;
`reports/Silhouette_eroded偏差.md`).  Nothing changes at margin 0: the set of points inside is the same in both modes, bit for bit.
"""
import copy

import cv2
import numpy as np

SD_MODES = ('legacy', 'remap')

# How far the boundary of a mask moves when the legacy signed distance is shifted by t px: T (shift of the map) -> F (displacement of the boundary), px.  Measured on synthetic masks only (area of the level set
# {legacy sd >= -t} against the analytic area of the disc / rectangle moved by m; discs of radius 30, 45, 60, 80 px and rectangles 180 x 120 px at 12 orientations, 3 random sub-pixel positions each, dilation and
# erosion averaged; disc and rectangle agree to 0.01 px, dilation and erosion to 0.07 px); beyond the last knot the slope is 1.  Odd in t.  `scripts/sd_remap_check.py table` regenerates it.  No photo, mask of a
# foot or scan enters the table.
REMAP_T = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
REMAP_F = np.array([0.0, 0.112, 0.248, 0.383, 0.566, 1.099, 1.605, 2.639, 3.685, 5.694, 7.729, 11.749])


def legacy_to_px(d):
    """Boundary displacement (px; > 0 inside) that a level `d` of the legacy signed distance corresponds to: d = 0 stays 0, the sign is kept, inf stays inf."""
    d = np.asarray(d, float)
    a = np.abs(d)
    return np.sign(d) * np.where(a <= REMAP_T[-1], np.interp(a, REMAP_T, REMAP_F), a - (REMAP_T[-1] - REMAP_F[-1]))


def px_to_legacy(m):
    """Inverse of `legacy_to_px`: the level of the legacy signed distance at which the boundary has moved by `m` px (the threshold a margin of m px stands for)."""
    m = np.asarray(m, float)
    a = np.abs(m)
    return np.sign(m) * np.where(a <= REMAP_F[-1], np.interp(a, REMAP_F, REMAP_T), a + (REMAP_T[-1] - REMAP_F[-1]))


class Silhouette:
    def __init__(self, mask, pad=160, outside_cut=True, sd_mode='legacy'):
        if sd_mode not in SD_MODES:
            raise ValueError(f'sd_mode {sd_mode!r}: expected one of {SD_MODES}')
        self.outside_cut = outside_cut
        self.sd_mode = sd_mode
        self.shift = 0.0                                                      # 'remap': the boundary has been moved inward by this many px (a scalar, or a field on the crop) by `eroded`
        m = np.asarray(mask) > 0
        self.shape = m.shape
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            raise ValueError('empty silhouette')
        self.x0, self.x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, m.shape[1])
        self.y0, self.y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, m.shape[0])
        c = np.ascontiguousarray(m[self.y0:self.y1, self.x0:self.x1]).astype(np.uint8)
        # signed distance to the boundary between pixel centres: +d inside, -d outside (exact Euclidean transform)
        din = cv2.distanceTransform(c, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        dout = cv2.distanceTransform(1 - c, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.sd = (din - dout).astype(np.float32)
        self.pad = pad

    def eroded(self, offset_px):
        """The same silhouette with its boundary moved inward by `offset_px` pixels (negative: outward), to a fraction of a pixel: the signed distance
        map is shifted, so every query (hull, constraints, Monte-Carlo margins added on top) sees the moved boundary.  The distance map is shared
        with nothing: the original is not changed.  `offset_px` may also be a field of the shape of the mask image (one value per pixel; the part
        of the crop is used): the boundary then moves by the value of the field where it runs.  In 'legacy' mode the boundary moves by about
        half of `offset_px` up to 1 px and by `offset_px` - 0.4 px beyond (module docstring); in 'remap' mode by `offset_px`, and shifts add up (the shift is kept
        beside the map and taken off after `legacy_to_px`)."""
        out = copy.copy(self)
        if np.ndim(offset_px) == 2:
            field = np.asarray(offset_px, np.float32)
            if field.shape != self.shape:
                raise ValueError(f'offset field {field.shape} does not match the mask image {self.shape}')
            offset_px = field[self.y0:self.y1, self.x0:self.x1]
        if self.sd_mode == 'remap':
            out.shift = self.shift + np.asarray(offset_px, np.float32)
        else:
            out.sd = (self.sd - np.asarray(offset_px, np.float32)).astype(np.float32)
        return out

    def distance_px(self):
        """The signed distance map of the crop in pixels of boundary displacement (what `signed_distance` samples): the stored map in 'legacy' mode, `legacy_to_px(map) - shift` in 'remap' mode."""
        if self.sd_mode == 'remap':
            return (legacy_to_px(self.sd) - self.shift).astype(np.float32)
        return self.sd

    def _sample(self, x, y, arr=None):
        """Bilinear sample of the distance map (or of `arr`, a map of the same size) at crop coordinates (cv2.remap, 8x faster than scipy; destination limited to 32k rows)."""
        n = len(x)
        w = 1024
        m = -(-n // w) * w
        mx = np.zeros(m, np.float32)
        my = np.zeros(m, np.float32)
        mx[:n], my[:n] = x, y
        r = cv2.remap(self.sd if arr is None else arr, mx.reshape(-1, w), my.reshape(-1, w), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return r.reshape(-1)[:n]

    def outward_normals(self, uv, h=1.0):
        """Unit outward normals (n,2) of the mask boundary at pixel positions uv (n,2), from the gradient of the signed distance."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        x, y = uv[:, 0] - self.x0, uv[:, 1] - self.y0
        gx = self._sample(x + h, y) - self._sample(x - h, y)
        gy = self._sample(x, y + h) - self._sample(x, y - h)
        g = -np.stack([gx, gy], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def signed_distance(self, uv):
        """Interpolated signed distance (px; in 'legacy' mode what the map holds, in 'remap' mode pixels of boundary displacement) at pixel coordinates (n,2); -inf outside the crop, +inf outside the image."""
        u, v = uv[:, 0], uv[:, 1]
        H, W = self.shape
        out = np.full(len(uv), -np.inf)
        outside_img = (u < -0.5) | (v < -0.5) | (u > W - 0.5) | (v > H - 0.5)
        inb = (u >= self.x0) & (u <= self.x1 - 1) & (v >= self.y0) & (v <= self.y1 - 1) & ~outside_img
        if inb.any():
            x, y = u[inb] - self.x0, v[inb] - self.y0
            if self.sd_mode == 'remap':
                out[inb] = legacy_to_px(self._sample(x, y)) - (self._sample(x, y, self.shift) if np.ndim(self.shift) == 2 else self.shift)
            else:
                out[inb] = self._sample(x, y)
        out[outside_img] = -np.inf if self.outside_cut else np.inf   # see the module docstring
        return out


class VisualHull:
    """Visual hull of calibrated silhouettes. `margin_px` (scalar or one value per view) dilates each mask by that many pixels
    (negative: erodes); it can be overridden per call."""

    def __init__(self, cams, masks, margin_px=0.0, sd_mode='legacy'):
        self.cams = list(cams)
        self.sil = [m if isinstance(m, Silhouette) else Silhouette(m, sd_mode=sd_mode) for m in masks]
        self.margin = margin_px

    def with_cameras(self, cams, margin_px=None):
        """The same silhouettes seen by other cameras (Monte-Carlo draws): no distance transform is repeated."""
        h = VisualHull.__new__(VisualHull)
        h.cams, h.sil = list(cams), self.sil
        h.margin = self.margin if margin_px is None else margin_px
        return h

    def margins(self, margin_px=None):
        mg = self.margin if margin_px is None else margin_px
        return np.broadcast_to(np.asarray(mg, float), (len(self.cams),))

    def signed(self, X, view):
        uv, depth = self.cams[view].project(X)
        sd = self.sil[view].signed_distance(uv)
        sd[depth <= 1.0] = -np.inf if self.sil[view].outside_cut else np.inf   # behind the camera
        return sd

    def inside(self, X, margin_px=None):
        """Boolean mask of the points inside every silhouette (dilated by margin px). Views are applied in turn to the survivors."""
        mg = self.margins(margin_px)
        X = np.asarray(X, float).reshape(-1, 3)
        ok = np.ones(len(X), bool)
        idx = np.arange(len(X))
        for v in range(len(self.cams)):
            if len(idx) == 0:
                break
            keep = self.signed(X[idx], v) >= -mg[v]
            ok[idx[~keep]] = False
            idx = idx[keep]
        return ok

    def min_signed(self, X):
        """Smallest signed distance over the views (>= 0: inside the hull with room of that many pixels)."""
        s = np.full(len(X), np.inf)
        for v in range(len(self.cams)):
            s = np.minimum(s, self.signed(X, v))
        return s


def grid_points(lo, hi, step):
    axes = [np.arange(l, h + 1e-9, s) for l, h, s in zip(lo, hi, np.broadcast_to(step, 3))]
    G = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    return G.reshape(-1, 3), G.shape[:3]


def extreme_along(hull, direction, origin, lines_t, z_levels, s_lo, s_hi, ds, sign, margin_px=None):
    """Extreme (sign=+1: largest, -1: smallest) coordinate s along `direction` (unit, horizontal) of the hull points on the
    lines {origin + s*direction + t*perp + z*e_z}, s in [s_lo, s_hi] step ds, for t in lines_t and z in z_levels.
    Returns (s_extreme, t, z) of the extreme point, or None when the hull has no point there. Assumes the hull intersects each line
    in an interval that contains the extreme end (true for the nearly convex foot hull); points are scanned from the outside in."""
    perp = np.array([-direction[1], direction[0], 0.0])
    d3 = np.array([direction[0], direction[1], 0.0])
    ss = np.arange(s_lo, s_hi + 1e-9, ds)
    T, Z = np.meshgrid(lines_t, z_levels, indexing='ij')
    T, Z = T.reshape(-1), Z.reshape(-1)
    pts = (origin[None, None, :] + ss[None, :, None] * d3[None, None, :] + T[:, None, None] * perp[None, None, :]
           + np.array([0, 0, 1.0])[None, None, :] * Z[:, None, None])
    ok = hull.inside(pts.reshape(-1, 3), margin_px).reshape(len(T), len(ss))
    if not ok.any():
        return None
    best = np.where(ok, ss[None, :] * sign, -np.inf)
    j = np.unravel_index(np.argmax(best), best.shape)
    return float(ss[j[1]]), float(T[j[0]]), float(Z[j[0]])


# ---------------------------------------------------------------- coarse frame, apexes, width extents

def coarse_footprint(hull, box, step=3.0, z_foot=30.0, z_leg=(100.0, 170.0)):
    """Horizontal foot axis from the hull: principal axis of the hull footprint near the floor (z <= z_foot); heel -> toe orientation
    from the lower leg (the leg stands over the heel half). Returns dict(axis (unit xy, heel -> toe), centre_xy, points)."""
    (x0, x1), (y0, y1) = box
    G, _ = grid_points((x0, y0, 0.0), (x1, y1, z_leg[1]), step)
    P = G[hull.inside(G)]
    foot = P[P[:, 2] <= z_foot][:, :2]
    if len(foot) < 20:
        raise ValueError('visual hull is empty near the floor')
    c = foot.mean(0)
    w, v = np.linalg.eigh(np.cov((foot - c).T))
    axis = v[:, np.argmax(w)]
    leg = P[(P[:, 2] >= z_leg[0]) & (P[:, 2] <= z_leg[1])][:, :2]
    if len(leg) >= 20:
        if (c - leg.mean(0)) @ axis < 0:
            axis = -axis
        oriented_by = 'leg'
    else:
        axis, oriented_by = axis, 'none'
    return dict(axis=axis, centre=c, points=P, oriented_by=oriented_by)


def end_apex(hull, axis, sign, points, z_hi, margin_px=None, ds=0.25, dt=0.5, guess=None, reach=8.0):
    """Rearmost (sign=-1) or frontmost (sign=+1) hull point along `axis` among heights <= z_hi: coarse from `points` (or from the
    3-D point `guess`, searched within +-reach mm), then refined by scanning lines parallel to the axis. Returns the 3-D point (mm)."""
    perp = np.array([-axis[1], axis[0]])
    org = np.zeros(3)
    if guess is not None:
        s_c, tc0 = float(guess[:2] @ axis), float(guess[:2] @ perp)
        t_lo, t_hi, lo, hi = tc0 - 12.0, tc0 + 12.0, s_c - reach, s_c + reach
    else:
        s = points[:, :2] @ axis
        sel = points[:, 2] <= z_hi
        s_c = s[sel].max() if sign > 0 else s[sel].min()
        near = sel & (np.abs(s - s_c) < 15)
        tc = points[near][:, :2] @ perp
        t_lo, t_hi, lo, hi = tc.min() - 4, tc.max() + 4, s_c - 5, s_c + 8
    r = extreme_along(hull, axis, org, np.arange(t_lo, t_hi, dt), np.arange(0, z_hi + 0.1, 1.0), lo, hi, ds, sign, margin_px)
    if r is None:
        r = (s_c, 0.5 * (t_lo + t_hi), 0.5 * z_hi)
    r2 = extreme_along(hull, axis, org, np.arange(r[1] - 1.0, r[1] + 1.01, 0.1), np.arange(max(r[2] - 1.5, 0), r[2] + 1.51, 0.25),
                       r[0] - 0.6, r[0] + 0.6, 0.05, sign, margin_px)
    s1, t1, z1 = r2 if r2 is not None else r
    return s1 * np.array([axis[0], axis[1], 0.0]) + t1 * np.array([-axis[1], axis[0], 0.0]) + np.array([0, 0, z1])


def width_extent(hull, axis, s_range, h, sign_m, medial_sign, t_guess, margin_px=None, t_half=75.0):
    """Extreme of m = medial_sign * (x . perp) (sign_m=+1: largest = medial, -1: smallest = lateral) over the hull points at height h
    with axis coordinate s in s_range (mm). Returns (m_extreme, s_at_extreme).

    The boundary of the hull cross-section is located for every s (coarse grid from the outside in, then refined to 0.05 mm) and the
    extreme taken over all s, so that the result does not depend on where a flat stretch of the boundary happens to be sampled."""
    perp = np.array([-axis[1], axis[0], 0.0])
    d3 = np.array([axis[0], axis[1], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    k = sign_m * medial_sign                                  # the extreme is the largest of k * t
    s_c = np.arange(s_range[0], s_range[1] + 1e-9, 2.0)
    ts = np.arange(t_guess - t_half, t_guess + t_half + 1e-9, 1.0)
    S_, T_ = np.meshgrid(s_c, ts, indexing='ij')
    ok = hull.inside((S_[..., None] * d3 + T_[..., None] * perp + h * up).reshape(-1, 3), margin_px).reshape(S_.shape)
    if not ok.any():
        return np.nan, np.nan
    val = np.where(ok, k * T_, -np.inf)
    tb = k * val.max(axis=1)                                  # boundary per coarse s (inf where the hull is empty)
    good = np.isfinite(tb)
    s_f = np.arange(s_range[0], s_range[1] + 1e-9, 1.0)
    tb_f = np.interp(s_f, s_c[good], tb[good])
    off = np.arange(-2.5, 2.5 + 1e-9, 0.05)
    T_f = tb_f[:, None] + k * off[None, :]
    P = s_f[:, None, None] * d3 + T_f[..., None] * perp + h * up
    ok_f = hull.inside(P.reshape(-1, 3), margin_px).reshape(T_f.shape)
    val_f = np.where(ok_f, k * T_f, -np.inf)
    if not np.isfinite(val_f).any():
        return np.nan, np.nan
    j = int(np.argmax(val_f.max(axis=1)))
    best_s, best_t = s_f[j], k * val_f[j].max()
    # last refinement around the best station
    s_g = best_s + np.arange(-1.0, 1.0 + 1e-9, 0.1)
    t_g = best_t + k * np.arange(-0.6, 0.6 + 1e-9, 0.02)
    S2, T2 = np.meshgrid(s_g, t_g, indexing='ij')
    ok2 = hull.inside((S2[..., None] * d3 + T2[..., None] * perp + h * up).reshape(-1, 3), margin_px).reshape(S2.shape)
    if ok2.any():
        v2 = np.where(ok2, k * T2, -np.inf)
        jj = np.unravel_index(np.argmax(v2), v2.shape)
        best_s, best_t = S2[jj], T2[jj]
    return float(medial_sign * best_t), float(best_s)
