"""B4 extension: heights of the instep (IH, BH, H_D, H_IGGB) and widths of the sections from calibrated silhouettes
(spec: B4高度测量规格, 2026-10-17; the definitions are those of 尺寸算法规格书 v2.4).

For a measuring plane Pi (a vertical plane across the foot axis, the ball plane through M1s and M5s, or the oblique IG_GB plane) every view v
gives a region R_v of Pi: the plane points whose image lies inside the mask of v (the central-projection shadow of the whole foot). The slice of the
visual hull is S = intersection of the R_v, restricted to the component that stands on the floor. In plane coordinates (l horizontal, w up from the
floor line of the plane; a vertical plane has w = z):

  E0  the top of S (and of S computed with the masks dilated by hull_margin_k * sigma_px): an upper bound, not an estimate.
  E1  the two upper boundary lines of the views that form the roof of S at its apex are fitted over +-15 mm around the apex (the effective
      depression angles beta); the estimate is the top of the circle of radius R (prior of the dorsum, conditioned on the width) tangent to both
      lines from below: apex - R (1 / cos beta - 1) for equal angles, solved exactly for different angles.
  E2  the conic tangent to the two roof lines, the two side lines of S near the widest points and the floor line (dual conic, Cross and Zisserman 1998);
      its top is the estimate when it is an ellipse.

The widths are read at the prior heights of the widest points (rho * H), the hull width is the upper bound. No surface point is triangulated.
Everything is mm in the working frame of the paper (z up).
"""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

UP = np.array([0.0, 0.0, 1.0])

# population priors of the dorsal arc and of the heights of the widest points, estimated on Foot3D Meshes (scripts/girth_meshes_prepare.py ->
# height_priors.json). 'R': radius of the circle fitted to the top +-10 mm of the section (mean, sd, slope on the width W, sd of the residual of that
# regression); 'rho_med' / 'rho_lat': height of the extreme points of the medial / lateral outline relative to the section height (mean, sd).
# These numbers are placeholders until height_priors.json is loaded (Params.priors).
DEFAULT_PRIORS = {
    'IG': dict(R=dict(mean=40.0, sd=10.0, slope=0.0, sd_resid=10.0, w_mean=90.0), rho_med=dict(mean=0.3, sd=0.1), rho_lat=dict(mean=0.3, sd=0.1)),
    'D': dict(R=dict(mean=40.0, sd=10.0, slope=0.0, sd_resid=10.0, w_mean=90.0), rho_med=dict(mean=0.3, sd=0.1), rho_lat=dict(mean=0.3, sd=0.1)),
    'BG': dict(R=dict(mean=40.0, sd=10.0, slope=0.0, sd_resid=10.0, w_mean=95.0), rho_med=dict(mean=0.3, sd=0.1), rho_lat=dict(mean=0.3, sd=0.1)),
    'IG_GB': dict(R=dict(mean=40.0, sd=10.0, slope=0.0, sd_resid=10.0, w_mean=90.0), rho_med=dict(mean=0.3, sd=0.1), rho_lat=dict(mean=0.3, sd=0.1)),
}


def load_priors(path=None):
    """Priors of the dorsal arc and of the widest-point heights from `height_priors.json` (Foot3D Meshes pose A, scripts/girth_meshes_prepare.py)."""
    import json
    import os
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'height_priors.json')
    if not os.path.exists(path):
        return {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in DEFAULT_PRIORS.items()}
    d = json.load(open(path))
    return {k: {kk: dict(vv) for kk, vv in v.items() if kk in ('R', 'rho_med', 'rho_lat')} for k, v in d.items() if not k.startswith('_')}


@dataclass
class HeightParams:
    u_ig: float = 0.50
    u_d: float = 0.553
    u_gb_bottom: float = 0.41
    u_m1: float = 0.725
    u_m5: float = 0.635
    z_cap_frac: float = 0.40               # sections ignore heights above this x FL
    step: float = 0.25                     # grid step of the slice (mm)
    l_half: float = 80.0                   # half width of the slice grid (mm)
    window: float = 15.0                   # +-window around the apex for the roof lines (mm)
    top_margin: float = 3.0                # columns closer than this to the apex are not used to name the roof view
    refine_iter: int = 9                   # bisection steps of the boundary points (step / 2^iter)
    z_foot: float = 4.0                    # contact band of the girth rule (mm)
    width_z_min: float = 1.0               # section points below this height do not count for the width (mm)
    min_roof_points: int = 12              # fewer boundary points than this: no line
    steep_deg: float = 30.0                # effective depression angle above which height_steep_view is raised
    priors: dict = field(default_factory=load_priors)
    r_min: float = 8.0                     # smallest radius the arc is shrunk to when it does not fit into S
    rho_use_relative: bool = True          # widest points at rho * H (relative to the section height) instead of an absolute height
    single_side_sigma_factor: float = 2.0


class PlaneFrame:
    """Plane through `origin` with horizontal-free normal `normal` (any vertical or oblique plane that contains a horizontal line). Coordinates:
    l along h = z x n, w along ew = n x h (up in the plane); x = o0 + l h + w ew with o0 the point of the plane on the floor below `origin`."""

    def __init__(self, origin, normal):
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        h = np.cross(UP, n)
        h /= np.linalg.norm(h)
        ew = np.cross(n, h)
        ew /= np.linalg.norm(ew)
        if ew[2] < 0:
            ew = -ew
        self.n, self.h, self.ew = n, h, ew
        self.ewz = float(ew[2])
        o = np.asarray(origin, float)
        self.origin = o
        self.o0 = o - (o[2] / ew[2]) * ew

    def point(self, l, w):
        l, w = np.asarray(l, float), np.asarray(w, float)
        return self.o0[None, :] + np.reshape(l, (-1, 1)) * self.h[None, :] + np.reshape(w, (-1, 1)) * self.ew[None, :]

    def lw(self, X):
        d = np.asarray(X, float) - self.o0
        return d @ self.h, d @ self.ew


# ------------------------------------------------------------------ slices of the visual hull

class Slice:
    """Regions R_v of one plane on a regular (l, w) grid and their intersection S (component standing on the floor)."""

    def __init__(self, hull, frame, l0, w_max, margin, step, l_half):
        self.hull, self.frame, self.step = hull, frame, step
        self.margin = np.broadcast_to(np.asarray(margin, float), (len(hull.cams),))
        self.ls = np.arange(l0 - l_half, l0 + l_half + 1e-9, step)
        self.ws = np.arange(0.0, w_max + 1e-9, step)
        L, W = np.meshgrid(self.ls, self.ws, indexing='ij')
        X = frame.point(L.ravel(), W.ravel())
        nv = len(hull.cams)
        self.ok = np.empty((nv,) + L.shape, bool)
        for v in range(nv):
            self.ok[v] = (hull.signed(X, v) >= -self.margin[v]).reshape(L.shape)
        S = self.ok.all(0)
        lab, n = ndimage.label(S)
        self.S = np.zeros_like(S)
        if n > 0:
            floor_labels = np.unique(lab[:, 0][lab[:, 0] > 0])
            if len(floor_labels):
                sizes = ndimage.sum(S, lab, floor_labels)
                keep = floor_labels[int(np.argmax(sizes))]
            else:
                keep = 1 + int(np.argmax(ndimage.sum(S, lab, np.arange(1, n + 1))))
            self.S = lab == keep
        self.empty = not self.S.any()
        self._region = {}

    def region(self, v):
        """R_v restricted to the components that touch S (the shadow that bounds the foot section from this view)."""
        if v not in self._region:
            lab, n = ndimage.label(self.ok[v])
            keep = np.unique(lab[self.S])
            keep = keep[keep > 0]
            self._region[v] = np.isin(lab, keep)
        return self._region[v]

    def top_index(self, mask):
        """Per column: index of the highest True row (-1 for an empty column)."""
        any_ = mask.any(1)
        top = np.where(any_, mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1), -1)
        return top

    def inside_all(self, l, w):
        X = self.frame.point(l, w)
        return self.hull.inside(X, self.margin)

    def inside_view(self, v, l, w):
        X = self.frame.point(l, w)
        return self.hull.signed(X, v) >= -self.margin[v]

    def refine_top(self, v, cols, iters):
        """Boundary w of view v (v=None: all views) above the columns `cols` (indices), bisected between the last inside grid row and the next one."""
        cols = np.asarray(cols, int)
        mask = self.S if v is None else self.region(v)
        top = self.top_index(mask)[cols]
        ok = top >= 0
        lo = np.where(ok, self.ws[np.clip(top, 0, len(self.ws) - 1)], np.nan)
        hi = lo + self.step
        l = self.ls[cols]
        f = (lambda ll, ww: self.inside_all(ll, ww)) if v is None else (lambda ll, ww: self.inside_view(v, ll, ww))
        idx = np.nonzero(ok)[0]
        a, b = lo[idx].copy(), hi[idx].copy()
        capped = top[idx] >= len(self.ws) - 1
        for _ in range(iters):
            mid = 0.5 * (a + b)
            inside = f(l[idx], mid)
            a = np.where(inside, mid, a)
            b = np.where(inside, b, mid)
        out = np.full(len(cols), np.nan)
        out[idx] = 0.5 * (a + b)
        out[idx[capped]] = np.nan                # the region reaches the top of the grid: no boundary there
        return out


def _bisect_row(sl, w, l_start, direction, iters):
    """l at which the row w of S ends going from l_start (inside) in `direction` (+1 / -1): grid scan then bisection."""
    step = sl.step
    ls = np.arange(0, sl.ls[-1] - sl.ls[0] + step, step)
    cand = l_start + direction * ls
    inside = sl.inside_all(cand, np.full(len(cand), w))
    out = np.nonzero(~inside)[0]
    if len(out) == 0:
        return np.nan
    k = out[0]
    a, b = cand[k - 1] if k > 0 else l_start, cand[k]
    for _ in range(iters):
        m = 0.5 * (a + b)
        if sl.inside_all(np.array([m]), np.array([w]))[0]:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def row_extent(sl, w, l_inside, iters=10):
    """(l_min, l_max) of S on the row w around the inside point l_inside (nan when the row is empty there)."""
    if not sl.inside_all(np.array([l_inside]), np.array([w]))[0]:
        # nearest inside column of the grid row
        j = int(np.clip(np.round(w / sl.step), 0, len(sl.ws) - 1))
        cols = np.nonzero(sl.S[:, j])[0]
        if len(cols) == 0:
            return np.nan, np.nan
        l_inside = sl.ls[cols[len(cols) // 2]]
    lo = _bisect_row(sl, w, l_inside, -1, iters)
    hi = _bisect_row(sl, w, l_inside, +1, iters)
    return lo, hi


# ------------------------------------------------------------------ lines, circle, conic

def fit_line(l, w, n_pass=3):
    """w = a + k l by least squares with two passes of 3 MAD outlier removal. Returns (a, k, rms, n)."""
    l, w = np.asarray(l, float), np.asarray(w, float)
    keep = np.isfinite(l) & np.isfinite(w)
    if keep.sum() < 3:
        return np.nan, np.nan, np.nan, int(keep.sum())
    for _ in range(n_pass):
        A = np.c_[np.ones(keep.sum()), l[keep]]
        (a, k), *_ = np.linalg.lstsq(A, w[keep], rcond=None)
        r = w - (a + k * l)
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        new = keep & (np.abs(r) <= max(3.0 * mad, 0.05))
        if new.sum() < 3 or new.sum() == keep.sum():
            break
        keep = new
    rms = float(np.sqrt(np.mean((w[keep] - (a + k * l[keep])) ** 2)))
    return float(a), float(k), rms, int(keep.sum())


def arc_under_lines(L1, L2, R):
    """Circle of radius R tangent from below to the lines w = a + k l (L = (a, k)). Returns (l0, w0) of the centre; the top of the circle is w0 + R."""
    (a1, k1), (a2, k2) = L1, L2
    s1, s2 = np.sqrt(1 + k1 * k1), np.sqrt(1 + k2 * k2)
    # (a_i + k_i l0 - w0) / s_i = R
    A = np.array([[k1 / s1, -1 / s1], [k2 / s2, -1 / s2]])
    b = np.array([R - a1 / s1, R - a2 / s2])
    if abs(np.linalg.det(A)) < 1e-9:
        return np.nan, np.nan
    l0, w0 = np.linalg.solve(A, b)
    return float(l0), float(w0)


def conic_top(lines):
    """Dual-conic fit through 5 tangent lines given as (a, b, c) with a l + b w + c = 0. Returns dict(top, bottom, centre, is_ellipse)."""
    lines = np.asarray(lines, float)
    M = np.array([[a * a, b * b, c * c, 2 * a * b, 2 * a * c, 2 * b * c] for a, b, c in lines])
    _, _, Vt = np.linalg.svd(M)
    q = Vt[-1]
    Cd = np.array([[q[0], q[3], q[4]], [q[3], q[1], q[5]], [q[4], q[5], q[2]]])      # dual conic C* (symmetric)
    try:
        C = np.linalg.inv(Cd)
    except np.linalg.LinAlgError:
        return dict(top=np.nan, is_ellipse=False)
    C = C / np.abs(C).max()
    A2 = C[:2, :2]
    is_ell = bool(np.linalg.det(A2) > 0 and np.linalg.det(C) * np.trace(A2) < 0)
    # horizontal tangents: line (0, 1, -y): C*22 - 2 y C*23 + y^2 C*33 = 0
    c2, c1, c0 = Cd[2, 2], -2.0 * Cd[1, 2], Cd[1, 1]
    disc = c1 * c1 - 4 * c2 * c0
    if abs(c2) < 1e-14 or disc < 0:
        return dict(top=np.nan, is_ellipse=is_ell)
    ys = sorted([(-c1 + np.sqrt(disc)) / (2 * c2), (-c1 - np.sqrt(disc)) / (2 * c2)])
    # vertical tangents for the centre: line (1, 0, -x): C*11 - 2 x C*13 + x^2 C*33 = 0
    xs = np.sort(np.roots([Cd[2, 2], -2.0 * Cd[0, 2], Cd[0, 0]]).real)
    return dict(top=float(ys[1]), bottom=float(ys[0]), centre_l=float(xs.mean()) if len(xs) == 2 else np.nan, is_ellipse=is_ell)


# ------------------------------------------------------------------ one plane

def _prior(priors, name, key):
    return priors[name][key]


def analyze_plane(sl, name, hp, medial_dir, sigma_px_margin=None, overrides=None):
    """Heights and widths on one slice. `medial_dir` = +1 / -1: the medial side lies at larger / smaller l.
    `overrides`: dict(R, rho_med, rho_lat) replacing the priors' means (Monte-Carlo draws). Returns a dict (no 3D yet)."""
    out = dict(flags=[])
    if sl.empty:
        out['flags'].append('station_empty')
        return out
    S = sl.S
    top = sl.top_index(S)
    cols = np.nonzero(top >= 0)[0]
    # apex of S: highest columns (plateaus -> centre), refined by bisection
    fine = sl.refine_top(None, cols, hp.refine_iter)
    j = int(np.nanargmax(fine))
    w_hull = float(fine[j])
    plateau = cols[fine >= w_hull - 0.15]
    ia = int(plateau[len(plateau) // 2])
    l_a = float(sl.ls[ia])
    out.update(H_hull_w=w_hull, l_apex=l_a)
    # --- widths (hull): extreme over z >= width_z_min
    z_of_w = lambda w: w * sl.frame.ewz               # noqa: E731
    rows_ok = sl.ws * sl.frame.ewz >= hp.width_z_min
    Sm = S[:, rows_ok]
    if Sm.any():
        cols_any = np.nonzero(Sm.any(1))[0]
        out['W_hull'] = float(sl.ls[cols_any.max()] - sl.ls[cols_any.min()]) + sl.step
    # --- the views that form the roof
    nv = sl.ok.shape[0]
    win = (sl.ls >= l_a - hp.window) & (sl.ls <= l_a + hp.window)
    tops, fits, active_votes = {}, {}, {}
    for v in range(nv):
        tv = sl.refine_top(v, np.nonzero(win)[0], hp.refine_iter)
        tops[v] = tv
    wcols = np.nonzero(win)[0]
    # label the columns by the view with the lowest boundary
    T = np.vstack([tops[v] for v in range(nv)])
    with np.errstate(all='ignore'):
        lowest = np.where(np.isfinite(T).any(0), np.nanargmin(np.where(np.isfinite(T), T, np.inf), axis=0), -1)
    left = [lowest[i] for i, c in enumerate(wcols) if sl.ls[c] < l_a - hp.top_margin and lowest[i] >= 0]
    right = [lowest[i] for i, c in enumerate(wcols) if sl.ls[c] > l_a + hp.top_margin and lowest[i] >= 0]
    maj = lambda x: int(np.bincount(x).argmax()) if len(x) else -1   # noqa: E731
    v_left, v_right = maj(left), maj(right)
    betas = {}
    for v in range(nv):
        ok = np.isfinite(tops[v])
        a, k, rms, n = fit_line(sl.ls[wcols][ok], tops[v][ok]) if ok.sum() >= hp.min_roof_points else (np.nan, np.nan, np.nan, int(ok.sum()))
        fits[v] = (a, k, rms, n)
        betas[v] = float(np.degrees(np.arctan(abs(k)))) if np.isfinite(k) else np.nan
    out['views'] = {v: dict(a=fits[v][0], k=fits[v][1], rms=fits[v][2], n=fits[v][3], beta_deg=betas[v]) for v in range(nv)}
    out['roof_views'] = dict(left=v_left, right=v_right)
    roof = [v for v in {v_left, v_right} if v >= 0 and np.isfinite(fits[v][1])]
    if any(betas[v] > hp.steep_deg for v in roof if np.isfinite(betas[v])):
        out['flags'].append('height_steep_view')
    # --- E1 and E2 need two roof lines of opposite slope
    pri = hp.priors[name]
    R_mean = pri['R']['mean'] if not overrides or 'R' not in overrides else overrides['R']
    two = v_left >= 0 and v_right >= 0 and v_left != v_right and np.isfinite(fits[v_left][1]) and np.isfinite(fits[v_right][1]) and fits[v_left][1] > 0 > fits[v_right][1]
    # width at the widest-point heights (needs H): first pass with the hull height
    def widths(H_w):
        rho_m = pri['rho_med']['mean'] if not overrides or 'rho_med' not in overrides else overrides['rho_med']
        rho_l = pri['rho_lat']['mean'] if not overrides or 'rho_lat' not in overrides else overrides['rho_lat']
        h_med, h_lat = max(rho_m * H_w, 0.3), max(rho_l * H_w, 0.3)
        lm, hm = row_extent(sl, h_med, l_a)
        ll, hl = row_extent(sl, h_lat, l_a)
        # medial extreme: larger l if medial_dir > 0
        med = hm if medial_dir > 0 else lm
        lat = ll if medial_dir > 0 else hl
        return med, lat, h_med, h_lat
    med0, lat0, _, _ = widths(w_hull)
    W0 = abs(med0 - lat0) if np.isfinite(med0) and np.isfinite(lat0) else out.get('W_hull', np.nan)
    if two:
        R = R_mean + pri['R']['slope'] * (W0 - pri['R']['w_mean']) if np.isfinite(W0) and (not overrides or 'R' not in overrides) else R_mean
        R = max(float(R), hp.r_min)
        L1 = (fits[v_left][0], fits[v_left][1])
        L2 = (fits[v_right][0], fits[v_right][1])
        Rc = R
        for _ in range(40):
            l0, w0 = arc_under_lines(L1, L2, Rc)
            if np.isfinite(w0) and _arc_fits(sl, l0, w0, Rc, L1, L2):
                break
            Rc *= 0.93
            if Rc < hp.r_min:
                break
        if np.isfinite(w0):
            H1 = float(w0 + Rc)
            clipped = Rc < R - 1e-6
            if H1 > w_hull:
                out['flags'].append('height_above_hull')
                H1 = w_hull
            if clipped:
                out['flags'].append('height_radius_clipped')
            out['E1'] = dict(H_w=H1, R=float(R), R_used=float(Rc), l_top=float(l0), gap_w=float(w_hull - H1), beta_left=betas[v_left], beta_right=betas[v_right])
        # E2: dual conic through the roof lines, the side lines and the floor
        out['E2'] = _conic_estimate(sl, fits, v_left, v_right, W0, w_hull, medial_dir, hp, pri, l_a)
    else:
        single = [v for v in (v_left, v_right) if v >= 0 and np.isfinite(fits[v][1])]
        if single:
            v = single[0]
            a, k = fits[v][0], fits[v][1]
            R = max(R_mean + pri['R']['slope'] * (W0 - pri['R']['w_mean']) if np.isfinite(W0) else R_mean, hp.r_min)
            # circle tangent to the one line, centred on the hull width at the widest heights
            lc = 0.5 * (med0 + lat0) if np.isfinite(med0) and np.isfinite(lat0) else l_a
            s = np.sqrt(1 + k * k)
            w0 = a + k * lc - R * s
            H1 = float(min(w0 + R, w_hull))
            out['E1'] = dict(H_w=H1, R=float(R), R_used=float(R), l_top=float(lc), gap_w=float(w_hull - H1), beta_left=betas.get(v_left, np.nan), beta_right=betas.get(v_right, np.nan))
            out['flags'].append('height_single_side')
        else:
            out['flags'].append('height_no_roof_line')
    # --- widths at the final heights
    H_use = out['E1']['H_w'] if 'E1' in out else w_hull
    med, lat, h_med, h_lat = widths(H_use)
    out['W'] = float(abs(med - lat)) if np.isfinite(med) and np.isfinite(lat) else np.nan
    out['h_w'] = dict(medial=float(h_med), lateral=float(h_lat))
    out['l_medial'], out['l_lateral'] = float(med), float(lat)
    return out


def _arc_fits(sl, l0, w0, R, L1, L2, n=40):
    """The arc of the circle between its two points of tangency (the part that stands for the dorsal surface) lies inside S (one grid cell of tolerance)."""
    ang = []
    for (a, k) in (L1, L2):
        nrm = np.array([-k, 1.0]) / np.sqrt(1 + k * k)                    # upward unit normal of the line w = a + k l
        ang.append(np.arctan2(nrm[1], nrm[0]))
    t = np.linspace(min(ang), max(ang), n)
    l = l0 + R * np.cos(t)
    w = w0 + R * np.sin(t)
    i = np.round((l - sl.ls[0]) / sl.step).astype(int)
    j = np.round(w / sl.step).astype(int)
    ok = (i >= 1) & (i < len(sl.ls) - 1) & (j >= 1) & (j < len(sl.ws) - 1)
    if not ok.all():
        return False
    near = ndimage.binary_dilation(sl.S[np.ix_(np.arange(i.min() - 1, i.max() + 2), np.arange(j.min() - 1, j.max() + 2))])
    return bool(near[i - i.min() + 1, j - j.min() + 1].mean() >= 0.95)


def _conic_estimate(sl, fits, v_left, v_right, W0, w_hull, medial_dir, hp, pri, l_a):
    """E2: dual conic through the two roof lines, the side boundary lines of S near the widest heights and the floor."""
    rho = 0.5 * (pri['rho_med']['mean'] + pri['rho_lat']['mean'])
    heights = np.clip(np.array([rho * w_hull - 6.0, rho * w_hull + 6.0]), 0.5, None)
    sides = []
    for sgn in (-1, +1):
        pts = []
        for w in np.linspace(heights[0], heights[1], 7):
            lo, hi = row_extent(sl, w, l_a, iters=9)
            val = lo if sgn < 0 else hi
            if np.isfinite(val):
                pts.append((val, w))
        if len(pts) < 4:
            return dict(flags=['conic_side_missing'])
        pts = np.array(pts)
        # line l = c + d w  ->  l - d w - c = 0  ->  (1, -d, -c)
        A = np.c_[np.ones(len(pts)), pts[:, 1]]
        (c, d), *_ = np.linalg.lstsq(A, pts[:, 0], rcond=None)
        sides.append((1.0, -d, -c))
    a1, k1 = fits[v_left][0], fits[v_left][1]
    a2, k2 = fits[v_right][0], fits[v_right][1]
    lines = [(-k1, 1.0, -a1), (-k2, 1.0, -a2), sides[0], sides[1], (0.0, 1.0, 0.0)]
    lines = [tuple(np.array(x) / np.linalg.norm(x[:2])) for x in lines]
    c = conic_top(lines)
    if not np.isfinite(c.get('top', np.nan)):
        return dict(flags=['height_conic_failed'])
    flags = []
    if not c['is_ellipse']:
        flags.append('height_conic_not_ellipse')
    H2 = c['top']
    if H2 > w_hull:
        H2 = w_hull
        flags.append('height_above_hull')
    return dict(H_w=float(H2), l_top=float(c.get('centre_l', np.nan)), is_ellipse=c['is_ellipse'], flags=flags, gap_w=float(w_hull - H2))


# ------------------------------------------------------------------ the four measuring planes

def _girth_of_slice(sl, hp):
    """Girth of S by the rule of the specification (convex hull of the section points plus the floor projection of the contact points)."""
    ii, jj = np.nonzero(sl.S)
    if len(ii) < 3:
        return np.nan
    c = sl.step / 2.0
    l = sl.ls[ii]
    w = sl.ws[jj]
    l4 = np.concatenate([l - c, l + c, l - c, l + c])
    w4 = np.maximum(np.concatenate([w - c, w - c, w + c, w + c]), 0.0)
    contact = w4 * sl.frame.ewz <= hp.z_foot
    q = np.vstack([np.c_[l4, w4], np.c_[l4[contact], np.zeros(int(contact.sum()))]])
    return float(ConvexHull(q).area)


def station_extreme(hull, a3, perp, s_station, l0, w_max, medial_sign, sign, margin, hp, step=0.5):
    """Most medial (sign=+1) or most lateral (sign=-1) point of the hull slice at the vertical station plane (M1s, M5s). Returns a 3D point or None."""
    fr = PlaneFrame(a3 * s_station, a3)
    sl = Slice(hull, fr, l0, w_max, margin, step, hp.l_half)
    if sl.empty:
        return None
    ii, jj = np.nonzero(sl.S)
    m = medial_sign * (sl.ls[ii] * float(fr.h @ np.array([perp[0], perp[1], 0.0])))
    k = int(np.argmax(sign * m))
    w = float(sl.ws[jj[k]])
    lo, hi = row_extent(sl, w, float(sl.ls[ii[k]]), iters=8)
    pick = hi if (sign * medial_sign * float(fr.h @ np.array([perp[0], perp[1], 0.0]))) > 0 else lo
    l = pick if np.isfinite(pick) else float(sl.ls[ii[k]])
    return fr.point(np.array([l]), np.array([w]))[0]


def _beta_table(sl_out):
    return {int(v): d['beta_deg'] for v, d in sl_out.get('views', {}).items()}


def _truncated_views(sl, out, cams, margin_px=4.0):
    """Roof views whose boundary points near the apex lie within `margin_px` of the image border (the mask is cut by the frame)."""
    flagged = []
    for side in ('left', 'right'):
        v = out.get('roof_views', {}).get(side, -1)
        if v < 0 or v in flagged:
            continue
        a, k = out['views'][v]['a'], out['views'][v]['k']
        if not np.isfinite(k):
            continue
        l = out['l_apex'] + np.linspace(-10, 10, 9)
        X = sl.frame.point(l, a + k * l)
        uv, _ = cams[v].project(X)
        W, H = cams[v].size
        if ((uv[:, 0] < margin_px) | (uv[:, 1] < margin_px) | (uv[:, 0] > W - margin_px) | (uv[:, 1] > H - margin_px)).any():
            flagged.append(v)
    return flagged


def measure_heights(cams, hull, res, medial_sign, hp=None, margin_px=0.0, overrides=None, upper_margin_px=None, planes=('IG', 'D', 'BG', 'IG_GB')):
    """Heights and section widths on the four planes of the specification from the B4 result `res` (axis, pternion, FL) and the hull.

    `margin_px`: dilation of the masks (scalar or per view; a Monte-Carlo draw passes the mask shift); `upper_margin_px`: dilation for the upper bound
    (default: none, the caller passes hull_margin_k * sigma_px). `overrides`: dict plane -> dict(R, rho_med, rho_lat) for the draws of the priors."""
    hp = hp or HeightParams()
    ax = np.asarray(res['axis'], float)
    a3 = np.array([ax[0], ax[1], 0.0])
    perp = np.array([-ax[1], ax[0]])
    pt = np.asarray(res['pternion'], float)
    s0 = float(pt[:2] @ ax)
    FL = float(res['FL'])
    w_cap = hp.z_cap_frac * FL
    l_ax = float(pt[:2] @ perp)                                   # lateral coordinate of the foot axis
    ov = overrides or {}
    out = dict(planes={}, flags=[])

    def vertical(u):
        return PlaneFrame(a3 * (s0 + u * FL), a3)

    def run(frame, name, l0, medial_dir, margin):
        sl = Slice(hull, frame, l0, w_cap / frame.ewz, margin, hp.step, hp.l_half)
        r = analyze_plane(sl, name, hp, medial_dir, overrides=ov.get(name))
        r['medial_dir'] = medial_dir
        return sl, r

    # medial direction in l for the vertical planes: h = z x a3 = perp
    mdir_v = 1 if medial_sign > 0 else -1
    # --- u = 0.553 plane: D
    fr_d = vertical(hp.u_d)
    sl_d, r_d = run(fr_d, 'D', l_ax, mdir_v, margin_px)
    res_planes = {}
    if 'D' in planes or 'IG_GB' in planes:
        res_planes['D'] = (fr_d, sl_d, r_d)
    # --- IG plane
    if 'IG' in planes:
        fr = vertical(hp.u_ig)
        res_planes['IG'] = (fr,) + run(fr, 'IG', l_ax, mdir_v, margin_px)
    # --- ball plane through M1s (u = 0.725 medial extreme) and M5s (u = 0.635 lateral extreme)
    if 'BG' in planes:
        m1 = station_extreme(hull, a3, perp, s0 + hp.u_m1 * FL, l_ax, w_cap, medial_sign, +1, margin_px, hp)
        m5 = station_extreme(hull, a3, perp, s0 + hp.u_m5 * FL, l_ax, w_cap, medial_sign, -1, margin_px, hp)
        if m1 is None or m5 is None:
            out['flags'].append('station_empty:BG')
        else:
            d = (m5 - m1)[:2]
            d = d / np.linalg.norm(d)
            n_ball = np.array([-d[1], d[0], 0.0])
            fr = PlaneFrame(m1, n_ball)
            l_m5 = float((m5 - fr.o0) @ fr.h)
            mdir = 1 if (medial_sign * float(fr.h @ np.array([perp[0], perp[1], 0.0]))) > 0 else -1
            res_planes['BG'] = (fr,) + run(fr, 'BG', 0.5 * l_m5, mdir, margin_px)
            out['M1s'], out['M5s'] = m1.tolist(), m5.tolist()
            out['oblique_deg'] = float(np.degrees(np.arccos(min(1.0, abs(d @ perp)))))
    # --- IG_GB plane through the floor line at u = 0.41 and the top D of the u = 0.553 section
    if 'IG_GB' in planes and 'l_top' in r_d.get('E1', {}):
        D = fr_d.point(np.array([r_d['E1']['l_top']]), np.array([r_d['E1']['H_w']]))[0]
        O = a3 * (s0 + hp.u_gb_bottom * FL)
        n_ig = np.cross(np.array([perp[0], perp[1], 0.0]), D - O)
        n_ig = n_ig / np.linalg.norm(n_ig)
        fr = PlaneFrame(O, n_ig)
        l_c = float((np.array([pt[0], pt[1], 0.0]) + (hp.u_gb_bottom * FL + s0 - s0) * a3 - fr.o0) @ fr.h)
        mdir = 1 if (medial_sign * float(fr.h @ np.array([perp[0], perp[1], 0.0]))) > 0 else -1
        res_planes['IG_GB'] = (fr,) + run(fr, 'IG_GB', l_c, mdir, margin_px)
        out['O'] = O.tolist()
        out['D'] = D.tolist()
        out['tilt_deg'] = float(np.degrees(np.arccos(fr.ewz)))
    elif 'IG_GB' in planes:
        out['flags'].append('station_empty:IG_GB')
    # --- assemble
    names = {'IG': 'IH', 'BG': 'BH', 'D': 'H_D', 'IG_GB': 'H_IGGB'}
    for name, tup in res_planes.items():
        if name == 'D' and 'D' not in planes:
            continue
        fr, sl, r = tup
        ez = fr.ewz
        rec = dict(plane=name, tilt_deg=float(np.degrees(np.arccos(ez))), flags=list(r.get('flags', [])), ewz=ez, medial_dir=r.get('medial_dir'))
        if 'H_hull_w' in r:
            rec['H_hull'] = r['H_hull_w'] * ez
            rec['hull_gap_note'] = 'E0: top of the slice of the hull (an upper bound only with margin >= the mask error)'
            rec['W_hull'] = r.get('W_hull', np.nan)
            rec['P_hull'] = _girth_of_slice(sl, hp)
        for key in ('E1', 'E2'):
            if key in r and 'H_w' in r[key]:
                rec[key] = dict(H=r[key]['H_w'] * ez, **{k: v for k, v in r[key].items() if k not in ('H_w',)})
                if key == 'E2':
                    rec[key]['flags'] = r[key].get('flags', [])
        if 'W' in r:
            rec['W'], rec['h_w'] = r['W'], r['h_w']
            rec['l_medial'], rec['l_lateral'] = r['l_medial'], r['l_lateral']
        rec['beta_deg'] = {int(v): d['beta_deg'] for v, d in r.get('views', {}).items()}
        rec['roof_views'] = r.get('roof_views')
        rec['line_fits'] = r.get('views')
        tr = _truncated_views(sl, r, cams) if 'views' in r else []
        if tr:
            rec['flags'].append('height_contour_truncated')
            rec['truncated_views'] = tr
        rec['hull_empty'] = bool(sl.empty)
        out['planes'][name] = rec
    out['heights'] = {names[n]: out['planes'][n] for n in out['planes'] if n in names and (n != 'D' or 'D' in planes)}
    return out


def camera_features(cams, res):
    """Elevation, azimuth (0 = toe side of the foot axis, +90 = the +perp side, perp = (-a_y, a_x)) and distance of every camera as seen from the middle of the
    foot (pternion + FL / 2 along the axis) at 30 mm height; the same convention as the synthetic G tier (`scripts/b4_height_synth.py`)."""
    ax = np.asarray(res['axis'], float)
    pt = np.asarray(res['pternion'], float)
    mid = np.array([pt[0] + 0.5 * res['FL'] * ax[0], pt[1] + 0.5 * res['FL'] * ax[1], 30.0])
    out = []
    for c in cams:
        d = np.asarray(c.centre, float) - mid
        out.append(dict(elevation_deg=float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))),
                        azimuth_deg=float(np.degrees(np.arctan2(d[:2] @ np.array([-ax[1], ax[0]]), d[:2] @ ax))), distance=float(np.linalg.norm(d))))
    return out


# ------------------------------------------------------------------ uncertainty (Monte Carlo, spec section 4)

HEIGHT_PARTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'edge', 'R', 'rho')
SHARED_PARTS = ('plane',)                       # + the block scale (analytic); the focal length belongs to the non-shared part (MVP rule of 2026-10-17)


def _quantities(H):
    """Flat dict of the numbers the Monte Carlo summarises: name -> value."""
    out = {}
    for n, r in H['planes'].items():
        out[f'{n}.hull'] = r.get('H_hull', np.nan)
        out[f'{n}.E1'] = r['E1']['H'] if r.get('E1') else np.nan
        out[f'{n}.E2'] = r['E2']['H'] if r.get('E2') and 'H' in r['E2'] else np.nan
        out[f'{n}.W'] = r.get('W', np.nan)
        out[f'{n}.W_hull'] = r.get('W_hull', np.nan)
    return out


def _prior_draw(hp, rng, planes, W_by_plane):
    """Draws of R (absolute radius from the width-conditioned regression with its residual sd) and of the two rho (relative heights of the widest points)."""
    ov = {}
    for n in planes:
        pr = hp.priors[n]
        W0 = W_by_plane.get(n, pr['R']['w_mean'])
        Rm = pr['R']['mean'] + pr['R']['slope'] * (W0 - pr['R']['w_mean'])
        ov[n] = dict(R=max(rng.normal(Rm, pr['R']['sd_resid']), hp.r_min),
                     rho_med=float(np.clip(rng.normal(pr['rho_med']['mean'], pr['rho_med']['sd']), 0.05, 0.95)),
                     rho_lat=float(np.clip(rng.normal(pr['rho_lat']['mean'], pr['rho_lat']['sd']), 0.05, 0.95)))
    return ov


def monte_carlo_heights(cams, hull, contours, medial_sign, nominal_res, params, hp, cfg, board=None, parts=HEIGHT_PARTS, edge_max_mm=1.0, planes=('IG', 'D', 'BG', 'IG_GB'),
                        nominal_heights=None, step=None, hw=None, heights=True):
    """Repeat B4 and the height measurement under the perturbations in `parts`: the camera draws (`focal`, `pose`, `plane`), the correlated contour noise,
    the mask threshold (+-shift_px), the uncalibrated edge bias (every mask boundary too far out by b ~ U(0, edge_max_mm); the draw erodes it) and the priors R and rho.
    `hw`: a `heel_width.HeelParams` adds the heel width HW / HW_hull to every draw (the prior draw of its widest-point heights belongs to the part `rho`);
    `heights=False` skips the four planes (a heel-width-only run).
    Returns a dict quantity -> array of draws (n,) and the number of failed draws."""
    from .measure import measure_direct
    from .uncertainty import draw_inputs
    rng = np.random.default_rng(cfg.seed)
    normals = [s.outward_normals(uv) for s, uv in zip(hull.sil, contours)]
    hp2 = replace(hp, step=step) if step else hp
    cam_parts = tuple(p for p in parts if p in ('focal', 'pose', 'plane', 'contour', 'mask'))
    if heights:
        nominal_heights = nominal_heights or measure_heights(cams, hull, nominal_res, medial_sign, hp2)
        W_nom = {n: r.get('W_hull', np.nan) for n, r in nominal_heights['planes'].items()}
    else:
        W_nom = {}
    centre = 0.5 * (np.asarray(nominal_res['pternion']) + np.asarray(nominal_res['acropodion']))
    f_over_d = np.array([c.f / np.linalg.norm(centre - c.centre) for c in cams])
    names = None
    draws = {}
    n_failed = 0
    only_priors = not cam_parts and 'edge' not in parts
    for i in range(cfg.n):
        ov = _prior_draw(hp, rng, planes, W_nom) if (heights and ('R' in parts or 'rho' in parts)) else None
        ov_hw = None
        if hw is not None and 'rho' in parts:
            from .heel_width import draw_hw_priors
            ov_hw = draw_hw_priors(hw, rng)
        if ov is not None:
            for n in ov:
                if 'R' not in parts:
                    ov[n].pop('R')
                if 'rho' not in parts:
                    ov[n].pop('rho_med')
                    ov[n].pop('rho_lat')
        if only_priors:
            c2, ct2, sh, r = list(cams), contours, np.zeros(len(cams)), nominal_res
            marg = np.zeros(len(cams))
            h2 = hull
        else:
            c2, ct2, sh = draw_inputs(cams, board, contours, normals, cfg, rng, cam_parts) if cam_parts else (list(cams), contours, np.zeros(len(cams)))
            shift = np.array(sh, float)
            if 'edge' in parts:
                b = rng.uniform(0.0, edge_max_mm) * f_over_d                  # px, per view
                ct2 = [uv - nrm * bb for uv, nrm, bb in zip(ct2, normals, b)]
                marg = shift - b
            else:
                marg = shift if 'mask' in cam_parts else np.zeros(len(cams))
            h2 = hull.with_cameras(c2, margin_px=marg)
            try:
                r = measure_direct(c2, None, ct2, medial_sign, params, hull=h2, init=nominal_res['init'], bounds=False)
            except Exception:                                                    # noqa: BLE001
                n_failed += 1
                continue
        try:
            q = _quantities(measure_heights(c2, h2, r, medial_sign, hp2, margin_px=marg, overrides=ov, planes=planes)) if heights else {}
            if hw is not None:
                from .heel_width import measure_heel_width
                Hw = measure_heel_width(c2, h2, r, medial_sign, hw, margin_px=marg, overrides=ov_hw)
                q['HW'], q['HW_hull'] = Hw['HW'], Hw['HW_hull']
        except Exception:                                                        # noqa: BLE001
            n_failed += 1
            continue
        q['FL'], q['FW'] = r['FL'], r['FW']
        for k, v in q.items():
            draws.setdefault(k, []).append(v)
    out = {k: np.array(v, float) for k, v in draws.items()}
    out['_n_failed'] = n_failed
    return out


def summarize_draws(draws, nominal=None):
    """Mean, sd and 2.5 / 97.5 % quantiles per quantity (NaN left out) and the failed-draw count."""
    res = {'n_failed': int(draws.get('_n_failed', 0))}
    for k, x in draws.items():
        if k.startswith('_'):
            continue
        y = x[np.isfinite(x)]
        res[k] = dict(mean=float(y.mean()), sd=float(y.std(ddof=1)), q025=float(np.quantile(y, 0.025)), q975=float(np.quantile(y, 0.975)), n=int(len(y))) if len(y) >= 3 \
            else dict(mean=np.nan, sd=np.nan, q025=np.nan, q975=np.nan, n=int(len(y)))
    return res
