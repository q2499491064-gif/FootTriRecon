"""Reference prototype of `尺寸算法规格书.md` (spec-v2.5). Learning thread, 2026-10-16.

Purpose: check that the specification is self-consistent and stable on real meshes. Not
production code; the execution thread re-implements it inside the project code root.

spec-v2 changes, driven by the C3 formal run on the 14 Foot3D GT scans (spec section 13):
- sizes are measured on the mesh as given, heights against the scene floor z = 0 (decision thread); every
  classification band (near-floor band, footprint, footedness, heel / toe / leg search heights) is taken relative
  to the mesh's plantar contact height z_c (0.5 % height quantile), so FL and FW do not depend on the mesh's
  absolute height (GT scans float 1-4 mm, published fits sink up to 20 mm);
- every mesh is resampled to the same measurement point set (spacing <= 1 mm, geometry-preserving),
  and all toe thresholds are fixed in mm (no resolution scaling), so GT and fits follow one rule;
- pternion = rearmost point of the heel prominence (first minimum of the posterior profile);
- second toe: anterior profile, then the front-view toe skyline, then a ball-anchored fallback;
- footedness check by the toe-line slope as well as the arch gap;
- FW = caliper breadth between interior extremes of the medial and lateral outlines;
- BG plane through the GB/T 3293 first / fifth metatarsophalangeal stations (0.725 / 0.635 FL);
- HW below a fixed height; AL / AHI are diagnostic only unless skin markers are given.
spec-v2.1 (decision thread, same day): girths project only plantar-contact points onto the floor (a taut tape
bridges the arch); oblique planes use in-plane coordinates; new outputs IG_GB (oblique instep girth through the
waist station 0.41 FL and the anterior tarsal station 0.553 FL), TH (height at 0.90 FL), BH (ball-section height),
HPH (heel point height, middle of the 2 mm band of the heel prominence); every plane is returned in `planes` so
the same plane can be applied to a co-registered last (allowance checks at identical positions).
spec-v2.1-r1 / v2.2 (after the cloud's v2.1 C3 run, decision thread): second-toe fallback ratio 0.45; initial
orientation by the higher (ankle) end; empty section when entirely below the floor; no toe height cap (toe searches
use z_cap); disconnected fragments dropped from the point set; toe skyline from the distal 15 mm of each column;
floor projection by zone kept as a comparison option only (default None: the cloud found the ball section's widest
points 8-19 mm above the contact band, so the v2.1 taut tape is the right model); BG_allproj diagnostic.
spec-v2.3 (after the cloud's v2.2 C3 run, decision thread): the toe skyline is evaluated over a grid of toe windows
and depths and the median candidate is taken (15 of 21 skyline meshes were unstable with a single window); the
section leg cap is referenced to max(z_c, 0) so sunk fits keep their dorsum; HPH is null when its band is open.
spec-v2.4 (decision thread, after the v2.3 C3 run: the multi-window skyline still flipped toes): the second toe has two
levels only, the anterior profile and then the anatomical window m(M1) - (0.44 +- 0.05) FW (frontmost point), which
depends on M1 and FW only; the skyline is a diagnostic; toe2_split marks a window holding two near-equal tips.
spec-v2.5 (decision thread, 2026-10-16/17): window shift test (toe2_shift, toe2_window_unstable); a level-1 second toe farther
than toe2_profile_r_tol from the anatomical r is rejected (toe2_profile_rejected); the pternion lies at or below
heel_cap_frac * FL (heel_capped); girth of bottom-open meshes (6.2a, `open_section.py`, `ink_section.py`; opt-in through measure_foot(footprint=, open_bottom=)).
Output addendum (2026-10-20, decision thread, extra acceptance items): `W50` = width of the 0.50 FL section that gives IG and IH (spec section `width`, points >= width_z_min);
it was computed before and not returned; every other output is unchanged.

Conventions: vertices in millimetres, scene floor is z = 0, z points up. numpy + scipy only.
"""
import numpy as np
from scipy.spatial import ConvexHull

SPEC_VERSION = 'spec-v2.5'

DEFAULTS = dict(
    # ---- definition constants: part of the measurement definition; fixed, not tuned, and not in the
    #      +-20 % stability set (their effect is reported separately, CONSTANT_SENSITIVITY)
    resample_h=1.0,             # mm, spacing of the measurement point set (spec 1.5)
    contact_q=0.5,              # %, plantar contact height z_c = this quantile of measurement-point heights (spec 1.3)
    toe_bin=1.0,                # mm, bin width of the anterior profile and the toe skyline
    toe_smooth_bins=1,          # moving average over +-1 bin (3 mm)
    peak_halfwidth_bins=2,      # a peak is the maximum within +-2 bins
    toe_valley=1.5,             # mm, valley depth separating two toe tips on the anterior profile
    sky_dip=2.0,                # mm, dip depth separating two toes on the front-view skyline
    sky_u_offsets=(-0.04, 0.0, 0.04),   # v2.3 multi-window skyline: toe windows toe_u_min + these offsets ...
    sky_depth_factors=(0.8, 1.0, 1.2),  # ... times skyline depths sky_depth * these factors (9 runs, median taken)
    sky_agree_mm=3.0,           # runs whose second toe lies within this of the median count as agreeing
    toe2_r=0.44,                # v2.4 anatomical window centre: second toe tip at m(M1) - r * FW. r measured on the Foot3D
    toe2_halfwidth=0.05,        # meshes whose second toe the anterior profile finds (GT median 0.440, p10-p90 of all
                                # 0.42-0.48), without any size-error information; these meshes overlap the evaluation data
    toe2_edge_mm=0.5,           # frontmost window point this close to a window bound -> toe2_window_edge
    toe2_split_mm=1.0,          # two separate tips in the window whose fronts differ by less than this -> toe2_split
    toe2_shift=0.02,            # v2.5: window shift test, the window centre moved by +-this x FW (another toe -> toe2_window_unstable)
    toe2_profile_r_tol=0.10,    # v2.5: a level-1 second toe with |r - toe2_r| > this is a false peak -> level 2 (toe2_profile_rejected)
    orient_dz=3.0,             # mm, initial heel/toe orientation by mean height of the end thirds (spec 2.1)
    heel_bin=1.0,               # mm, height bin of the posterior profile
    heel_rise=1.0,              # mm, forward rise above the running minimum that ends the heel prominence
    heel_persist_bins=3,        # ... sustained over this many consecutive height bins
    heel_cap_frac=0.20,         # v2.5: the pternion (and the minimum behind HPH) lies at or below this height x FL; industry calcaneus-top
                                # point height is 21.66 % FL (S1). Below the lowest heel_zmax_frac variant (0.24) by design.
    ball_u_m1=0.725,            # GB/T 3293 first metatarsophalangeal station (fraction of FL)
    ball_u_m5=0.635,            # GB/T 3293 fifth metatarsophalangeal station
    ig_gb_u_bottom=0.41,        # IG_GB: waist station (GB/T 3293 腰窝部位, back-calculated) on the floor
    ig_gb_u_top=0.553,          # IG_GB: anterior tarsal prominence station (industry source S1, not a standard)
    th_at=0.90,                 # TH station (GB 拇趾外突点部位 90 %)
    hph_band=2.0,               # mm, HPH = middle of the heights where the posterior profile is within this of its rearmost value
    heel_width_at=0.16,         # HW station (reference workbook: 16 % FL)
    heel_width_zmax=25.0,       # mm, HW uses section points with width_z_min <= z <= heel_width_zmax
    width_z_min=1.0,            # mm
    rtop_halfwidth=10.0,        # mm
    sections=(0.02, 0.20, 0.40, 0.60, 0.80, 0.98),
    ball_oblique_deg=35.0,
    window_edge_tol=0.01,       # an extreme closer than this (x FL) to its window edge is flagged
    coarse_edge=3.0,            # mm, median edge length above which the mesh is flagged coarse_mesh
    fragment_area_frac=0.01,    # mesh components below this share of the area are fragments (dropped from searches)
    # ---- search parameters: they only exclude other parts of the mesh; results must not depend on them (spec 8.5)
    # (every height below is measured from the plantar contact height z_c, not from the scene floor)
    z_footprint=4.0,            # mm, near-floor band for the initial axis and the arch check
    z_cap_frac=0.40,            # sections and the M1/M5 search ignore heights > z_cap_frac * FL
    heel_zmax_frac=0.30,        # posterior profile searched for heights <= heel_zmax_frac * FL
    toe_u_min=0.80,             # anterior profile uses u >= toe_u_min
    sky_depth=15.0,             # mm, toe skyline uses points within this distance behind the local anterior profile
    floor_zones=None,           # default None = v2.1 taut-tape rule (contact points only). Comparison option only:
                                # (0.25, 0.60) projects every section point with u <= 0.25 or u >= 0.60 onto the floor.
                                # The cloud's check refuted the blind-band reason for it (spec 6.2), so it is not used.
    m1_window=(0.55, 0.95),     # medial outline extreme searched for u in this window
    m5_window=(0.50, 0.90),     # lateral outline extreme
    fbmax_window=(0.40, 1.00),
    leg_component_zmin_frac=0.30,
    axis_tol_deg=0.01,
    axis_max_iter=10,
)

# spec 8.5: each search parameter moved by about +-20 % (windows shifted by 0.03 FL); FL and FW must move <= 0.3 mm
STABILITY_VARIANTS = [dict()] + [
    dict(z_cap_frac=0.32), dict(z_cap_frac=0.48),
    dict(heel_zmax_frac=0.24), dict(heel_zmax_frac=0.36),
    dict(toe_u_min=0.76), dict(toe_u_min=0.84),
    dict(sky_depth=12.0), dict(sky_depth=18.0),
    dict(m1_window=(0.52, 0.92), m5_window=(0.47, 0.87)), dict(m1_window=(0.58, 0.98), m5_window=(0.53, 0.93)),
    dict(leg_component_zmin_frac=0.24), dict(leg_component_zmin_frac=0.36),
]

# information only: effect of the fixed definition constants (reported, not an acceptance line).
# Variants that change resample_h must be measured with points=None (the point set is rebuilt).
CONSTANT_SENSITIVITY = [
    dict(toe_valley=1.2), dict(toe_valley=1.8), dict(sky_dip=1.6), dict(sky_dip=2.4),
    dict(heel_rise=0.8), dict(heel_rise=1.2), dict(resample_h=0.8), dict(resample_h=1.2),
    dict(ball_u_m1=0.715, ball_u_m5=0.625), dict(ball_u_m1=0.735, ball_u_m5=0.645),
    dict(heel_width_zmax=20.0), dict(heel_width_zmax=30.0), dict(toe2_r=0.42), dict(toe2_r=0.46), dict(toe2_halfwidth=0.04), dict(toe2_halfwidth=0.06),
    dict(heel_cap_frac=0.18), dict(heel_cap_frac=0.22),     # v2.5
]


# ---------------------------------------------------------------- measurement point set (spec 1.5)

def resample_points(V, F, h=1.0, z_max=None, return_src=False):
    """Mesh vertices plus points on every edge and inside every triangle at spacing <= h.

    The points lie exactly on the piecewise-linear surface (no smoothing), the set does not depend on
    vertex order within a face (mirror-safe), and every surface point is within about h/2 of a sample.
    Only triangles with a vertex at z <= z_max are used when z_max is given. return_src: also return, per point,
    one vertex of the element it came from (for mesh-component labels).
    """
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    if z_max is not None:
        F = F[V[F][:, :, 2].min(1) <= z_max]
    used = np.unique(F)
    pts, src = [V[used]], [used]
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    a, b = V[E[:, 0]], V[E[:, 1]]
    k = np.ceil(np.linalg.norm(b - a, axis=1) / h - 1e-9).astype(int)   # - 1e-9: an edge of exactly n*h gets n parts
    for kk in np.unique(k[k >= 2]):
        sel = k == kk
        w = (np.arange(1, kk) / kk)[None, :, None]
        pts.append((a[sel][:, None, :] * (1 - w) + b[sel][:, None, :] * w).reshape(-1, 3))
        src.append(np.repeat(E[sel, 0], kk - 1))
    tri = V[F]
    emax = np.max([np.linalg.norm(tri[:, i] - tri[:, j], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)
    kf = np.ceil(emax / h - 1e-9).astype(int)
    for kk in np.unique(kf[kf >= 3]):
        sel = kf == kk
        W = np.array([(i, j, kk - i - j) for i in range(1, kk) for j in range(1, kk - i)], float) / kk
        pts.append(np.einsum('nk,fkd->fnd', W, tri[sel]).reshape(-1, 3))
        src.append(np.repeat(F[sel, 0], len(W)))
    P = np.vstack(pts)
    return (P, np.concatenate(src)) if return_src else P


def _component_keep(V, F, z_c, L, p):
    """Per-vertex keep mask (spec 1.7): mesh components that are fragments (area share < fragment_area_frac) or that
    float above the foot (lowest point more than leg_component_zmin_frac * L above the contact) are dropped."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    ncomp, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    if ncomp == 1:
        return np.ones(n, bool), 0
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    comp_area = np.bincount(lab[F[:, 0]], weights=area, minlength=ncomp)
    zmin = np.full(ncomp, np.inf)
    np.minimum.at(zmin, lab, V[:, 2])
    keep = (comp_area >= p['fragment_area_frac'] * area.sum()) & (zmin - z_c <= p['leg_component_zmin_frac'] * L)
    return keep[lab], int((~keep & (comp_area > 0)).sum())


def contact_height(P, q=0.5):
    """Plantar contact height z_c: the q-percent quantile of the measurement-point heights. A quantile of the
    (near-uniform) point set is robust to stray points below the sole and does not depend on mesh resolution."""
    return float(np.percentile(P[:, 2], q))


def measurement_points(V, F, h=1.0, q=0.5, params=None):
    """Measurement point set, contact height and the section mesh.

    Returns (Vc, P, z_c, max_penetration, n_fragments): Vc = V with z < 0 set to 0 (sections: the scene floor z = 0 bounds
    the foot, so a fit that sinks below it is measured as cut by the floor); P = resampled points in the scene
    frame, NOT clipped (all searches use heights P_z - z_c); z_c > 0: the mesh floats above the floor (GT scan
    missing its contact layer), < 0: it sinks into the floor (a fitting error). Fragment components are removed from
    P (spec 1.7); sections keep their own component rule. Reusable across parameter variants.
    """
    p = dict(DEFAULTS, **(params or {}))
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    ext = np.ptp(V[:, :2], axis=0).max()
    P, src = resample_points(V, F, h, z_max=V[:, 2].min() + 0.6 * ext, return_src=True)
    keep_v, n_frag = _component_keep(V, F, contact_height(P, q), ext, p)
    P = P[keep_v[src]]
    z_c = contact_height(P, q)
    pen = max(0.0, -float(V[:, 2].min()))
    Vc = V.copy()
    Vc[:, 2] = np.clip(Vc[:, 2], 0.0, None)
    return Vc, P, z_c, pen, n_frag


# ---------------------------------------------------------------- 1-D profile helpers

def _perp(ax):
    return np.array([-ax[1], ax[0]])


def _bin_max(bins, val):
    """Per integer bin: max of val and the index of the arg max. Returns (prof, arg, b0); prof is -inf in empty bins."""
    b0 = int(bins.min())
    b = bins - b0
    order = np.lexsort((val, b))
    bs = b[order]
    last = order[np.r_[bs[1:] != bs[:-1], True]]
    prof = np.full(int(b.max()) + 1, -np.inf)
    arg = np.full(len(prof), -1, dtype=int)
    prof[b[last]] = val[last]
    arg[b[last]] = last
    return prof, arg, b0


def _smooth(prof, k):
    """Moving average over +-k bins, using valid (finite) bins only; -inf stays -inf."""
    valid = np.isfinite(prof)
    n = len(prof)
    cs = np.r_[0.0, np.cumsum(np.where(valid, prof, 0.0))]
    cc = np.r_[0, np.cumsum(valid)]
    lo = np.clip(np.arange(n) - k, 0, n)
    hi = np.clip(np.arange(n) + k + 1, 0, n)
    out = np.full(n, -np.inf)
    out[valid] = (cs[hi] - cs[lo])[valid] / (cc[hi] - cc[lo])[valid]
    return out


def _peaks(sm, w):
    valid = np.isfinite(sm)
    res = []
    for b in np.flatnonzero(valid):
        lo, hi = max(0, b - w), min(len(sm), b + w + 1)
        if sm[b] >= sm[lo:hi][valid[lo:hi]].max():
            res.append(int(b))
    return res


def _merge_peaks(peaks, sm, depth):
    """Merge neighbouring peaks whose separating valley is shallower than depth (the higher one is kept)."""
    valid = np.isfinite(sm)
    merged = []
    for b in peaks:
        if merged:
            a = merged[-1]
            seg = sm[a:b + 1][valid[a:b + 1]]
            if min(sm[a], sm[b]) - seg.min() < depth:
                if sm[b] > sm[a]:
                    merged[-1] = b
                continue
        merged.append(b)
    return merged


def _basins(key, val, p, depth, min_level=-np.inf):
    """Peaks of the binned upper envelope val(key), as key intervals (lo, hi] split at the deepest bin between
    neighbouring peaks. Ordered by increasing key."""
    kb = np.floor(key / p['toe_bin']).astype(int)
    prof, _, b0 = _bin_max(kb, val)
    sm = _smooth(prof, p['toe_smooth_bins'])
    valid = np.isfinite(sm)
    pk = [b for b in _peaks(sm, p['peak_halfwidth_bins']) if sm[b] >= min_level]
    merged = _merge_peaks(pk, sm, depth)
    bounds = [-np.inf]
    for a, b in zip(merged[:-1], merged[1:]):
        seg = np.arange(a, b + 1)
        seg = seg[valid[seg]]
        bounds.append((seg[np.argmin(sm[seg])] + b0 + 0.5) * p['toe_bin'])
    bounds.append(np.inf)
    return [(bounds[i], bounds[i + 1]) for i in range(len(merged))]


# ---------------------------------------------------------------- landmarks

def _initial_axis(P, hz, p):
    fp = P[hz <= p['z_footprint']][:, :2]
    if len(fp) < 30:
        fp = P[hz <= np.percentile(hz, 3)][:, :2]
    c = fp.mean(0)
    _, E = np.linalg.eigh(np.cov((fp - c).T))
    ax, side = E[:, 1], E[:, 0]
    s = (fp - c) @ ax
    # orientation (v2.1-r1): the ankle / leg end is higher. Compare the mean height of all measurement points over the
    # rear and front thirds of the footprint; only when they differ by < orient_dz fall back to "the forefoot is wider"
    # (the width rule alone was wrong on 10 of 70 Foot3D meshes, the height rule right on 70 of 70)
    a, b = s.min(), s.max()
    sP = (P[:, :2] - c) @ ax
    lo_end, hi_end = sP <= a + (b - a) / 3, sP >= b - (b - a) / 3
    if lo_end.any() and hi_end.any() and abs(hz[lo_end].mean() - hz[hi_end].mean()) >= p['orient_dz']:
        return ax if hz[lo_end].mean() > hz[hi_end].mean() else -ax
    t = (fp - c) @ side
    front, back = s > np.percentile(s, 66), s < np.percentile(s, 33)
    if np.ptp(t[front]) < np.ptp(t[back]):
        ax = -ax
    return ax


def _arch_side(P, hz, ax, s0, L, p):
    """Arch-gap check: +1 if +perp is medial, -1 otherwise, 0 if undecidable."""
    perp = _perp(ax)
    u = (P[:, :2] @ ax - s0) / L
    band = (u > 0.35) & (u < 0.60)
    allp = P[band][:, :2] @ perp
    fp = P[band & (hz <= p['z_footprint'])][:, :2] @ perp
    if len(fp) < 10 or len(allp) < 10:
        return 0
    gap_pos, gap_neg = allp.max() - fp.max(), fp.min() - allp.min()
    if abs(gap_pos - gap_neg) < 2.0:
        return 0
    return 1 if gap_pos > gap_neg else -1


def _toe_line_side(s, t, z, s0, L, p):
    """Toe-line check: the toe tips recede from the hallux towards the fifth toe, so the anterior profile
    rises towards the medial side. +1 if +perp is medial, -1 otherwise, 0 if undecidable."""
    sel = (s >= s0 + 0.75 * L) & (z <= p['z_cap_frac'] * L)
    if sel.sum() < 20:
        return 0
    prof, _, b0 = _bin_max(np.floor(t[sel] / p['toe_bin']).astype(int), s[sel])
    ok = np.isfinite(prof)
    if ok.sum() < 10:
        return 0
    tc = (np.flatnonzero(ok) + b0 + 0.5) * p['toe_bin']
    slope = np.polyfit(tc, prof[ok], 1)[0]
    if abs(slope) < 0.1:
        return 0
    return 1 if slope > 0 else -1


def _pternion(s, z, L, p):
    """Index of the pternion and an optional flag (spec 2.2).

    Posterior profile b(z) = min s per height bin for z <= heel_zmax_frac * FL. Walking up from the floor, the
    heel prominence ends where the smoothed profile has stayed heel_rise mm in front of its running minimum for
    heel_persist_bins bins (the Achilles concavity); the pternion is the rearmost point at or below that bin. Without such a
    rise inside the window the rearmost point of the whole window is used and flagged heel_no_concavity.
    v2.5: the candidates are also limited to heights <= heel_cap_frac * FL (the pternion lies on the calcaneus, not on a calf bulge or a
    backward-leaning fit); info['capped'] says the rearmost point without that limit would have been higher, info['cap_bin'] is the
    highest height bin that may hold the minimum of the profile (for HPH).
    """
    sel = np.flatnonzero(z <= p['heel_zmax_frac'] * L)
    zb = np.floor(z[sel] / p['heel_bin']).astype(int)
    prof, _, b0 = _bin_max(zb, -s[sel])
    back = -_smooth(prof, 1)          # smoothed min-s profile, +inf in empty bins
    run, stop, streak = np.inf, None, 0
    for k in np.flatnonzero(np.isfinite(back)):
        if back[k] - run >= p['heel_rise']:
            streak += 1               # the rise must persist (noise on an open scan's rim does not)
            if streak >= p['heel_persist_bins']:
                stop = k
                break
        else:
            streak = 0
            run = min(run, back[k])
    cand = sel if stop is None else sel[zb - b0 <= stop]
    cap = p['heel_cap_frac'] * L
    i_free = int(cand[np.argmin(s[cand])])
    below = cand[z[cand] <= cap]
    capped = bool(z[i_free] > cap and len(below))
    i_pt = int(below[np.argmin(s[below])]) if capped else i_free
    info = dict(back=back, b0=b0, stop=stop, capped=capped, cap_bin=int(np.floor(cap / p['heel_bin'])) - b0)
    return i_pt, (None if stop is not None else 'heel_no_concavity'), info


def _heel_point_height(info, p):
    """HPH in heights above the plantar contact (spec 2.8): the middle of the contiguous run of height bins around the
    heel prominence in which the smoothed posterior profile lies within hph_band of its rearmost value. The height of
    the rearmost point itself is ill-conditioned (the profile is flat there). Returns (height, band_open)."""
    back, b0, stop = info['back'], info['b0'], info['stop']
    valid = np.isfinite(back)
    lim = len(back) - 1 if stop is None else stop
    lim = min(lim, info.get('cap_bin', lim))        # v2.5: the rearmost bin is searched at or below heel_cap_frac * FL
    ks = np.flatnonzero(valid[:lim + 1])
    if len(ks) == 0:
        return np.nan, True
    k0 = ks[np.argmin(back[ks])]
    thr = back[k0] + p['hph_band']
    lo = k0
    while lo - 1 >= 0 and valid[lo - 1] and back[lo - 1] <= thr:
        lo -= 1
    hi = k0
    while hi + 1 < len(back) and valid[hi + 1] and back[hi + 1] <= thr:
        hi += 1
    band_open = hi + 1 >= len(back) or not valid[hi + 1]   # ran into the window top or a gap before leaving the band
    return ((lo + hi) / 2 + b0 + 0.5) * p['heel_bin'], bool(band_open)


def _toe_tips(s, m, s_edge, p):
    """Toe tips on the anterior profile s_front(m) = max s per m bin, as indices into s, medial first.

    Peaks must protrude toe_valley beyond the search edge and be separated by valleys >= toe_valley; each tip is
    the frontmost point between the valleys around its peak (an interior extreme, so it is a mesh vertex)."""
    if len(s) < 5:
        return []
    tips = []
    for lo, hi in _basins(m, s, p, p['toe_valley'], s_edge + p['toe_valley']):
        w = np.flatnonzero((m > lo) & (m <= hi))
        if len(w):
            tips.append(int(w[np.argmax(s[w])]))
    return sorted(tips, key=lambda i: -m[i])


def _toe2_skyline(m_sky, z_sky, m_toe, s_toe, p):
    """Second toe from the front-view skyline (max z per m bin of the distal toes): toes are separated by dorsal
    dips even when their tips touch. Returns an index into s_toe or None."""
    if len(m_sky) < 5:
        return None
    bas = _basins(m_sky, z_sky, p, p['sky_dip'])
    if len(bas) < 2:
        return None
    lo, hi = bas[-2]                   # increasing m: [-1] is the most medial toe (hallux), [-2] the second toe
    w = np.flatnonzero((m_toe > lo) & (m_toe <= hi))
    return int(w[np.argmax(s_toe[w])]) if len(w) else None


def _toe2_skyline_multi(s, m, z, s0, L, p):
    """Second toe from the skyline over a grid of toe windows and depths (spec 2.4, v2.3).

    Each run uses the toe window u >= toe_u_min + du and the skyline points within sky_depth * f behind the local
    anterior profile, restricted to toe columns whose front protrudes toe_valley beyond the window edge (so the
    forefoot behind the window edge cannot form a skyline peak). The second toe is the run candidate whose m is the
    (lower) median over the successful runs, an actual tip point. Returns (index into s or None, runs, agreement)."""
    zcap = p['z_cap_frac'] * L
    cands = []
    for du in p['sky_u_offsets']:
        s_edge = s0 + (p['toe_u_min'] + du) * L
        ti = np.flatnonzero((s >= s_edge) & (z <= zcap))
        if len(ti) < 5:
            continue
        mb = np.floor(m[ti] / p['toe_bin']).astype(int)
        prof, _, b0 = _bin_max(mb, s[ti])
        front = prof[mb - b0]
        col = front >= s_edge + p['toe_valley']
        for f in p['sky_depth_factors']:
            ki = ti[col & (s[ti] >= front - f * p['sky_depth'])]
            j = _toe2_skyline(m[ki], z[ki], m[ti], s[ti], p)
            if j is not None:
                cands.append(int(ti[j]))
    if not cands:
        return None, 0, 0.0
    ms = np.array([m[i] for i in cands])
    med = cands[int(np.argsort(ms, kind='stable')[(len(cands) - 1) // 2])]
    return med, len(cands), float(np.mean(np.abs(ms - m[med]) <= p['sky_agree_mm']))


def _toe2_window(s, m, base, m1, fw, p):
    """Second toe from the anatomical window (spec 2.4, v2.4): the frontmost point among base points with
    m(M1) - (r + h) FW <= m <= m(M1) - (r - h) FW. The window depends on M1 and FW only (interior extremes, not on the toe
    search window or the skyline depth), and the tip is an interior extreme of the window, so small shifts of the window
    leave it unchanged. Returns (index or None, on_window_edge, split): split = the window holds two separate tips
    (valley >= toe_valley) whose fronts differ by less than toe2_split_mm."""
    lo = m1 - (p['toe2_r'] + p['toe2_halfwidth']) * fw
    hi = m1 - (p['toe2_r'] - p['toe2_halfwidth']) * fw
    w = np.flatnonzero(base & (m >= lo) & (m <= hi))
    if len(w) == 0:
        return None, True, False
    i = int(w[np.argmax(s[w])])
    edge = bool(m[i] - lo < p['toe2_edge_mm'] or hi - m[i] < p['toe2_edge_mm'])
    tops = []
    for b_lo, b_hi in _basins(m[w], s[w], p, p['toe_valley']):
        sel = (m[w] > b_lo) & (m[w] <= b_hi)
        if sel.any():
            tops.append(float(s[w][sel].max()))
    tops.sort(reverse=True)
    split = len(tops) >= 2 and tops[0] - tops[1] < p['toe2_split_mm']
    return i, edge, bool(split)


def _window_extreme(u, m, base, window, sign, p):
    """Index of the extreme of sign*m over base points with u in window, and whether it sits on a window edge."""
    lo, hi = window
    sel = np.flatnonzero(base & (u >= lo) & (u <= hi))
    if len(sel) == 0:
        return None, True
    i = int(sel[np.argmax(sign * m[sel])])
    return i, bool(u[i] - lo < p['window_edge_tol'] or hi - u[i] < p['window_edge_tol'])


def _axis_pass(P, hz, ax, L, medial_sign, footedness, p, flags):
    """One pass of spec section 2 on a given axis: pternion, acropodion, FL, medial side, second toe.
    hz = point heights above the plantar contact height (all bands use it)."""
    perp = _perp(ax)
    s, z = P[:, :2] @ ax, hz
    i_pt, heel_flag, heel_info = _pternion(s, z, L, p)
    s0 = s[i_pt]
    t = (P[:, :2] - P[i_pt, :2]) @ perp   # profile bins are anchored at the pternion (rigid invariance)
    low = np.flatnonzero(z <= p['z_cap_frac'] * L)   # v2.2: no toe height cap; nothing but toes reaches the front
    i_ac = int(low[np.argmax(s[low])])
    L = float(s[i_ac] - s0)
    if medial_sign is None:
        toe_side = _toe_line_side(s, t, z, s0, L, p)
        cap = z <= p['z_cap_frac'] * L
        arch = _arch_side(P[cap], z[cap], ax, s0, L, p)
        if footedness in ('left', 'right'):
            medial_sign = -1 if footedness == 'left' else 1
            if (toe_side and toe_side != medial_sign) or (arch and arch != medial_sign):
                flags.append('medial_check_conflict')
        else:
            medial_sign = toe_side or arch or 1
            flags.append('footedness_inferred')
            if toe_side and arch and toe_side != arch:
                flags.append('medial_check_conflict')
    m = medial_sign * t
    u = (s - s0) / L
    s_edge = s0 + p['toe_u_min'] * L
    ti = np.flatnonzero((s >= s_edge) & (z <= p['z_cap_frac'] * L))
    tips = _toe_tips(s[ti], m[ti], s_edge, p)
    n_tips = len(tips)
    # M1 and FW in the current axis frame: they position the anatomical window and the r diagnostic (spec 2.4)
    base = z <= p['z_cap_frac'] * L
    i1, _ = _window_extreme(u, m, base, p['m1_window'], +1, p)
    i5, _ = _window_extreme(u, m, base, p['m5_window'], -1, p)
    fw = m[i1] - m[i5] if i1 is not None and i5 is not None else np.nan
    w_edge = w_split = w_unstable = rejected = False
    sky_runs, sky_agree, sky_m = 0, np.nan, np.nan
    if len(tips) >= 2:
        i2, how = int(ti[tips[1]]), 'profile'          # level 1: anterior-profile peaks
        if np.isfinite(fw) and fw > 0 and abs((m[i1] - m[i2]) / fw - p['toe2_r']) > p['toe2_profile_r_tol']:
            tips, rejected = [], True                   # v2.5: a peak this far from the anatomical position is not the second toe
    if len(tips) < 2:
        i2 = None
        if np.isfinite(fw) and fw > 0:                  # level 2 (v2.4): anatomical window
            i2, w_edge, w_split = _toe2_window(s, m, base, m[i1], fw, p)
        how = 'window' if i2 is not None else 'none'
        if i2 is None:
            i2 = i_ac
        else:                                           # v2.5 shift test: does moving the window centre by +-toe2_shift pick another toe?
            for d in (-p['toe2_shift'], p['toe2_shift']):
                j = _toe2_window(s, m, base, m[i1], fw, dict(p, toe2_r=p['toe2_r'] + d))[0]
                if j is None or np.sqrt((s[j] - s[i2]) ** 2 + (m[j] - m[i2]) ** 2 + (z[j] - z[i2]) ** 2) > 0.5:
                    w_unstable = True
        # diagnostic only: the multi-window skyline (v2.3) and whether it agrees with the chosen toe
        j, sky_runs, sky_agree = _toe2_skyline_multi(s, m, z, s0, L, p)
        if j is not None:
            sky_m = float(m[j])
    r = float((m[i1] - m[i2]) / fw) if np.isfinite(fw) and fw > 0 else np.nan
    return dict(i_pt=i_pt, i_ac=i_ac, i2=i2, s0=float(s0), L=L, how=how, heel_flag=heel_flag, heel_info=heel_info,
                medial_sign=medial_sign, n_tips=n_tips, sky_runs=sky_runs, sky_agree=sky_agree,
                sky_dm=float(sky_m - m[i2]) if np.isfinite(sky_m) else np.nan, r=r, w_edge=w_edge, w_split=w_split,
                w_unstable=w_unstable, rejected=rejected)


# ---------------------------------------------------------------- sections

def _components(segs):
    """Group unordered segments into connected components via quantized endpoints."""
    key = {}
    parent = []

    def node(pt):
        k = tuple(np.round(pt, 6))
        if k not in key:
            key[k] = len(parent)
            parent.append(len(parent))
        return key[k]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ends = []
    for a, b in segs:
        i, j = node(a), node(b)
        ends.append(i)
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in ends])


def plane_section(V, F, origin, normal):
    d = (V - origin) @ normal
    if np.any(np.abs(d) < 1e-9):
        origin = origin + 1e-6 * normal
        d = (V - origin) @ normal
    df = d[F]
    cross = (df.max(1) > 0) & (df.min(1) < 0)
    segs = []
    for tri, dd in zip(F[cross], df[cross]):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (dd[i] > 0) != (dd[j] > 0):
                tt = dd[i] / (dd[i] - dd[j])
                pts.append(V[tri[i]] + tt * (V[tri[j]] - V[tri[i]]))
        if len(pts) == 2:
            segs.append(pts)
    return np.array(segs) if segs else np.zeros((0, 2, 3))


def section_metrics(V, F, origin, normal, L, p, flags, tag, width_zmax=None, z_ref=0.0, load_zone=None,
                    project_all=False):
    """Section quantities in the scene frame (floor z = 0). z_ref = plantar contact height: the leg cap and the
    leg-component test are classification bands and are measured from it; the reported heights are not.
    load_zone = (axis_xy, s0, FL, u_lo, u_hi): section points with u <= u_lo or u >= u_hi lie in a load-bearing zone
    and are all projected onto the floor (spec 6.2, v2.2; comparison option); None projects contact points only.
    project_all: the v2 rule (every point projected), used only for the BG_allproj diagnostic."""
    segs = plane_section(V, F, origin, normal)
    z_cap = z_ref + p['z_cap_frac'] * L
    if len(segs):
        segs = segs[segs[:, :, 2].min(1) <= z_cap]
    if len(segs) == 0:
        flags.append(f'section_empty:{tag}')
        return dict(width=np.nan, height=np.nan, girth=np.nan, girth_true=np.nan, R_top=np.nan, shape_index=np.nan)
    lab = _components(segs)
    keep = np.ones(len(segs), bool)
    for c in np.unique(lab):
        sel = lab == c
        if segs[sel][:, :, 2].min() > z_ref + p['leg_component_zmin_frac'] * L:
            keep[sel] = False
            flags.append(f'leg_component_removed:{tag}')
    segs = segs[keep]
    h = np.cross([0.0, 0.0, 1.0], normal)
    h /= np.linalg.norm(h)
    ew = np.cross(normal, h)                 # in-plane "up" direction (spec 6.2: oblique planes use in-plane coordinates)
    ew /= np.linalg.norm(ew)
    if ew[2] < 0:
        ew = -ew
    ewz = ew[2]                              # 1 for a vertical plane, cos(tilt) for an oblique one
    pts = segs.reshape(-1, 3)
    pts = pts[pts[:, 2] <= z_cap]
    if len(pts) == 0 or pts[:, 2].max() <= 0.0:     # v2.1-r1: a section entirely below the floor is empty
        flags.append(f'section_empty:{tag}')
        return dict(width=np.nan, height=np.nan, girth=np.nan, girth_true=np.nan, R_top=np.nan, shape_index=np.nan)
    l = (pts - origin) @ h
    zs = np.clip(pts[:, 2], 0.0, None)      # scene heights, floor at z = 0
    w = zs / ewz                             # in-plane distance from the line where the plane meets the floor
    # floor rule (spec 6.2, v2.1): only plantar-contact points (within z_footprint of the contact height, and never
    # counting a sunk mesh as floating) are projected onto the floor line; elsewhere a taut tape bridges, e.g. the arch
    contact = zs <= max(z_ref, 0.0) + p['z_footprint']
    project = np.ones_like(contact) if project_all else contact.copy()
    if load_zone is not None:
        zax, zs0, zL, u_lo, u_hi = load_zone
        uu = (pts[:, :2] @ np.asarray(zax, float)[:2] - zs0) / zL
        project |= (uu <= u_lo) | (uu >= u_hi)
    q = np.vstack([np.c_[l, w], np.c_[l[project], np.zeros(int(project.sum()))]])
    girth = ConvexHull(q).area if len(np.unique(q, axis=0)) >= 3 else np.nan
    # girth_true (diagnostic): polyline length in the plane + floor chord between the outermost contact points
    sl = np.c_[(segs[:, 0] - origin) @ h, np.clip(segs[:, 0, 2], 0, None) / ewz]
    el = np.c_[(segs[:, 1] - origin) @ h, np.clip(segs[:, 1, 2], 0, None) / ewz]
    true_len = np.linalg.norm(el - sl, axis=1).sum()
    chord = np.ptp(l[contact]) if contact.sum() >= 2 else 0.0
    up = zs >= p['width_z_min']
    if width_zmax is not None:
        up &= zs <= width_zmax
    width = np.ptp(l[up]) if up.any() else np.nan
    height = zs.max()
    top_l = l[np.argmax(zs)]
    near = np.abs(l - top_l) <= p['rtop_halfwidth']
    R = np.nan
    if near.sum() >= 8:
        A = np.c_[2 * l[near], 2 * w[near], np.ones(near.sum())]
        b = l[near] ** 2 + w[near] ** 2
        (cx, cw, c0), *_ = np.linalg.lstsq(A, b, rcond=None)
        R = float(np.sqrt(max(c0 + cx ** 2 + cw ** 2, 0)))
    si = girth / (2 * (width + height / ewz)) if np.isfinite(width) else np.nan
    return dict(width=float(width), height=float(height), girth=float(girth),
                girth_true=float(true_len + chord), R_top=R, shape_index=float(si))


# ---------------------------------------------------------------- the same planes on another mesh (spec 4.5)

def section_on_plane(V, F, plane, L, params=None, z_ref=0.0, width_zmax=None, load_zone=None):
    """Section quantities of another mesh (e.g. a last co-registered with the foot) on a plane taken from the foot's
    `planes` output, so last - foot is an allowance at the identical position. L = the foot's FL."""
    p = dict(DEFAULTS, **(params or {}))
    return section_metrics(np.asarray(V, float), np.asarray(F, int), np.asarray(plane['origin'], float),
                           np.asarray(plane['normal'], float), L, p, [], 'other', width_zmax=width_zmax, z_ref=z_ref,
                           load_zone=load_zone)


def heel_point_height_on(V, F, axis_dir, L, z_floor=0.0, params=None):
    """HPH of another mesh with the foot's rule: posterior profile along the foot's axis direction, heights from
    z_floor (for a last: its heel-seat bottom). Returns (HPH above z_floor, band_open)."""
    p = dict(DEFAULTS, **(params or {}))
    V = np.asarray(V, float)
    P = resample_points(V, np.asarray(F, int), p['resample_h'], z_max=z_floor + 0.6 * L)
    _, _, info = _pternion(P[:, :2] @ np.asarray(axis_dir, float)[:2], P[:, 2] - z_floor, L, p)
    h, band_open = _heel_point_height(info, p)
    return float(h), band_open


# ---------------------------------------------------------------- main entry

def measure_foot(V, F, footedness=None, params=None, markers=None, points=None, footprint=None, open_bottom=None, open_params=None):
    """Measure a foot mesh (mm, scene floor z = 0, z up). markers: optional dict with 'M1', 'M5' 3D skin-marker
    points (same frame as V). points: optional precomputed `measurement_points(V, F, h, q)` tuple to reuse across
    parameter variants (it must have been built from the same V, F, resample_h and contact_q).
    footprint / open_bottom / open_params (spec v2.5, 6.2a, opt-in; nothing changes without them): a bottom-open mesh (`open_section.detect_open_bottom`) gets BG, IG and IG_GB from the open rule and
    the result carries `open_bottom` (info dict, the v2.4 values as `girth_rim`).  footprint: an `ink_section.Footprint` (ink print, scene frame) -> branch `footprint_source = 'ink'`;
    open_bottom='auto' without footprint -> the z_arch fallback; open_params overrides `open_section.OPEN_DEFAULTS`.  A closed mesh is untouched."""
    p = dict(DEFAULTS, **(params or {}))
    flags = []
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    ext = np.ptp(V[:, :2], axis=0).max()
    if not 150 <= ext <= 450:
        raise ValueError(f'Implausible footprint extent {ext:.1f} mm: check units')
    Vc, P, z_c, pen, n_frag = (points if points is not None
                               else measurement_points(V, F, p['resample_h'], p['contact_q'], params))
    if n_frag:
        flags.append('fragment_removed')
    hz = P[:, 2] - z_c            # heights above the plantar contact: every classification band uses these
    if abs(z_c) > 2.0:
        flags.append('floor_offset_gt_2mm')
    if pen > 2.0:
        flags.append('penetration_gt_2mm')
    e = np.concatenate([np.linalg.norm(V[F[:, i]] - V[F[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])
    if np.median(e) > p['coarse_edge']:
        flags.append('coarse_mesh')

    # ---- axis iteration (spec 2.4)
    ax = _initial_axis(P, hz, p)
    L = ext
    medial_sign = None
    converged = False
    history = []  # (axis, FL) per iteration, for oscillation detection
    for it in range(p['axis_max_iter']):
        lm = _axis_pass(P, hz, ax, L, medial_sign, footedness, p, flags)
        medial_sign, L = lm['medial_sign'], lm['L']
        new_ax = P[lm['i2'], :2] - P[lm['i_pt'], :2]
        new_ax /= np.linalg.norm(new_ax)
        ang = np.degrees(np.arccos(np.clip(new_ax @ ax, -1.0, 1.0)))
        history.append((ax.copy(), float(L)))
        if ang < p['axis_tol_deg'] or (len(history) >= 2 and abs(history[-1][1] - history[-2][1]) < 0.01):
            ax = new_ax
            converged = True
            break
        if len(history) >= 3 and np.degrees(np.arccos(np.clip(new_ax @ history[-2][0], -1.0, 1.0))) < p['axis_tol_deg']:
            # two-state oscillation: take the bisector and finish
            bis = history[-1][0] + new_ax
            ax = bis / np.linalg.norm(bis)
            flags.append('axis_oscillation')
            if abs(history[-1][1] - history[-2][1]) >= 0.05:
                flags.append('axis_not_converged')
            converged = True
            break
        ax = new_ax
    if not converged:
        flags.append('axis_not_converged')

    # ---- final landmarks on the final axis (same rules as inside the loop)
    lm = _axis_pass(P, hz, ax, L, medial_sign, footedness, p, flags)
    if lm['heel_flag']:
        flags.append(lm['heel_flag'])
    if lm['heel_info']['capped']:
        flags.append('heel_capped')               # v2.5, information: the rearmost point above heel_cap_frac * FL was not used
    if lm['rejected']:
        flags.append('toe2_profile_rejected')     # v2.5, information: the level-1 peak lies outside toe2_r +- toe2_profile_r_tol
    if lm['how'] == 'window':
        flags.append('toe2_window')
        if lm['w_unstable']:
            flags.append('toe2_window_unstable')  # v2.5, warning: moving the window centre by +-toe2_shift picks another toe
        if lm['w_split']:
            flags.append('toe2_split')            # two near-equal tips in the window: second toe ambiguous (spec 2.4)
        if lm['w_edge']:
            flags.append('toe2_window_edge')      # frontmost point on a window bound: the tip may lie outside it
        if np.isfinite(lm['sky_dm']) and abs(lm['sky_dm']) > p['sky_agree_mm']:
            flags.append('toe2_skyline_disagrees')  # diagnostic only
    elif lm['how'] == 'none':
        flags.append('toe2_undefined')
    elif np.isfinite(lm['r']) and abs(lm['r'] - p['toe2_r']) > p['toe2_halfwidth']:
        flags.append('toe2_profile_outside_window')   # diagnostic: level-1 toe lies outside the anatomical window
    perp = _perp(ax)
    s, t = P[:, :2] @ ax, P[:, :2] @ perp
    m = medial_sign * t
    s0, L = lm['s0'], lm['L']
    u = (s - s0) / L
    z_cap = p['z_cap_frac'] * L   # above the plantar contact
    base = hz <= z_cap
    zone = (ax, s0, L, *p['floor_zones']) if p['floor_zones'] else None   # girth floor rule by zone (spec 6.2)
    z_sec = max(z_c, 0.0)   # v2.3: sections reference their leg cap to max(z_c, 0) (a sunk fit keeps its dorsum);
                            # searches above keep z_c, so FL and FW stay exactly invariant to vertical translation

    # ---- widths (spec 5): caliper extremes of the medial and lateral outlines
    out = dict(version=SPEC_VERSION, medial_sign=int(medial_sign), FL=float(L))
    i1, e1 = _window_extreme(u, m, base, p['m1_window'], +1, p)
    i5, e5 = _window_extreme(u, m, base, p['m5_window'], -1, p)
    if e1:
        flags.append('m1_window_edge')
    if e5:
        flags.append('m5_window_edge')
    M1 = P[i1] if i1 is not None else np.full(3, np.nan)
    M5 = P[i5] if i5 is not None else np.full(3, np.nan)
    out['FW'] = float(m[i1] - m[i5]) if i1 is not None and i5 is not None else np.nan
    out['FWd'] = float(np.linalg.norm(M1[:2] - M5[:2]))
    fb = base & (u >= p['fbmax_window'][0]) & (u <= p['fbmax_window'][1])
    out['FBmax'] = float(np.ptp(m[fb])) if fb.any() else np.nan
    out['AL'] = float(s[i1] - s0) if i1 is not None else np.nan   # diagnostic only (spec 5)

    # ---- ball girth through the GB/T 3293 stations (spec 6.3)
    nax = np.array([*ax, 0.0])
    planes = {}   # every measuring plane, so the same plane can be applied to a co-registered last (spec 4.5)

    def keep_plane(tag, o, n):
        planes[tag] = dict(origin=np.asarray(o, float).tolist(), normal=np.asarray(n, float).tolist())

    def station_point(u_st, sign, tag):
        o = np.array([*(ax * (s0 + u_st * L)), 0.0])
        segs = plane_section(Vc, F, o, nax)
        q = segs.reshape(-1, 3)
        q = q[q[:, 2] <= z_sec + z_cap]
        if len(q) == 0:
            flags.append(f'ball_station_empty:{tag}')
            return None
        mq = medial_sign * (q[:, :2] @ perp)
        return q[np.argmax(sign * mq)]

    M1s = station_point(p['ball_u_m1'], +1, 'm1')
    M5s = station_point(p['ball_u_m5'], -1, 'm5')
    oblique = np.nan
    if M1s is not None and M5s is not None:
        d = M5s[:2] - M1s[:2]
        d /= np.linalg.norm(d)
        oblique = float(np.degrees(np.arccos(min(1.0, abs(d @ perp)))))
        if oblique > p['ball_oblique_deg']:
            flags.append('ball_plane_oblique')
        n_ball = np.array([-d[1], d[0], 0.0])
        ball = section_metrics(Vc, F, M1s, n_ball, L, p, flags, 'ball', z_ref=z_sec, load_zone=zone)
        keep_plane('ball', M1s, n_ball)
        # diagnostic: the v2 rule (widest points dropped vertically to the floor), an upper bound reached only if the
        # tissue below the widest points spread onto the floor under load (spec 6.2, 14)
        out['BG_allproj'] = section_metrics(Vc, F, M1s, n_ball, L, p, [], 'ball', z_ref=z_sec, project_all=True)['girth']
        out['BG'], out['ball_height'] = ball['girth'], ball['height']
        out['BW'] = float(abs((M1s[:2] - M5s[:2]) @ perp))
    else:
        out['BG'] = out['ball_height'] = out['BW'] = out['BG_allproj'] = np.nan
    out['BH'] = out['ball_height']   # v2.1: ball height = highest point of the BG section

    # ---- axial sections (spec 6.3)
    def axial(frac, tag, **kw):
        o = np.array([*(ax * (s0 + frac * L)), 0.0])
        keep_plane(tag, o, nax)
        return section_metrics(Vc, F, o, nax, L, p, flags, tag, z_ref=z_sec, load_zone=zone, **kw)

    mid = axial(0.50, '50')
    out['IG'] = mid['girth']
    out['IH'] = mid['height']
    out['W50'] = mid['width']   # 2026-10-20 output addendum: the width of the same 0.50 FL section (extra acceptance item, report W02 analogue); no value above changes
    out['AHI'] = out['IH'] / out['AL'] if out['AL'] > 0 else np.nan   # diagnostic only
    out['HW'] = axial(p['heel_width_at'], 'heel', width_zmax=p['heel_width_zmax'])['width']
    out['TH'] = axial(p['th_at'], 'th')['height']   # v2.1: height of the section at 0.90 FL
    names = {0.02: '0', 0.20: '20', 0.40: '40', 0.60: '60', 0.80: '80', 0.98: '100'}
    out['sections'] = {names.get(fr, str(fr)): axial(fr, names.get(fr, str(fr))) for fr in p['sections']}

    # ---- GB instep girth IG_GB (spec 6.3, v2.1): oblique plane containing the floor line across the waist station
    # (0.41 FL) and the dorsal point of the anterior tarsal station (0.553 FL; this station comes from the industry
    # source S1, not from a standard). The tape crosses the sole at the waist and the dorsum at the tarsal prominence.
    O = np.array([*(ax * (s0 + p['ig_gb_u_bottom'] * L)), 0.0])
    segs = plane_section(Vc, F, np.array([*(ax * (s0 + p['ig_gb_u_top'] * L)), 0.0]), nax)
    q = segs.reshape(-1, 3)
    q = q[q[:, 2] <= z_sec + z_cap]
    D = None
    if len(q):
        D = q[np.argmax(q[:, 2])]
        n_ig = np.cross(np.array([*perp, 0.0]), D - O)
        n_ig /= np.linalg.norm(n_ig)
        keep_plane('ig_gb', O, n_ig)
        out['IG_GB'] = section_metrics(Vc, F, O, n_ig, L, p, flags, 'ig_gb', z_ref=z_sec, load_zone=zone)['girth']
    else:
        flags.append('section_empty:ig_gb_top')
        out['IG_GB'] = np.nan

    # ---- bottom-open meshes (spec v2.5, 6.2a), opt-in: BG, IG, IG_GB by the open rule; closed meshes and the default call are untouched
    if footprint is not None or open_bottom == 'auto':
        from .open_section import apply_open_bottom
        out['open_bottom'], ob_flags = apply_open_bottom(out, Vc, F, planes, L, z_sec, ax, medial_sign, footprint=footprint, params=open_params, z_footprint=p['z_footprint'])
        flags.extend(ob_flags)

    # ---- heel point height HPH (spec 2.8, v2.1), measured from the scene floor like every height
    hph, band_open = _heel_point_height(lm['heel_info'], p)
    out['HPH'] = float(z_c + hph) if not band_open else np.nan   # v2.3: no heel prominence -> HPH undefined
    if band_open:
        flags.append('hph_band_open')

    # ---- skin markers (lab scans): validation of the geometric proxies, never mixed into acceptance values
    qc_marker = {}
    if markers:
        K1, K5 = np.asarray(markers['M1'], float), np.asarray(markers['M5'], float)
        dk = K5[:2] - K1[:2]
        dk /= np.linalg.norm(dk)
        mk = section_metrics(Vc, F, K1, np.array([-dk[1], dk[0], 0.0]), L, p, [], 'ball_marker', z_ref=z_sec, load_zone=zone)
        qc_marker = dict(FW_marker=float(abs((K1[:2] - K5[:2]) @ perp)), BG_marker=mk['girth'],
                         AL_marker=float(K1[:2] @ ax - s0),
                         M1_caliper_mm=float(np.linalg.norm(K1 - M1)), M5_caliper_mm=float(np.linalg.norm(K5 - M5)),
                         M1_station_mm=float(np.linalg.norm(K1 - M1s)) if M1s is not None else np.nan,
                         M5_station_mm=float(np.linalg.norm(K5 - M5s)) if M5s is not None else np.nan)

    nan3 = [np.nan] * 3
    out['landmarks'] = dict(pternion=P[lm['i_pt']].tolist(), acropodion=P[lm['i_ac']].tolist(),
                            toe2=P[lm['i2']].tolist(), M1=M1.tolist(), M5=M5.tolist(),
                            M1_station=M1s.tolist() if M1s is not None else nan3,
                            M5_station=M5s.tolist() if M5s is not None else nan3,
                            tarsal_top=D.tolist() if D is not None else nan3)
    out['axis'] = dict(direction=ax.tolist())
    out['planes'] = planes
    out['floor_zone'] = (dict(axis=ax.tolist(), s0=float(s0), FL=float(L), u_lo=p['floor_zones'][0],
                              u_hi=p['floor_zones'][1]) if zone else None)   # pass as load_zone on a co-registered last
    out['qc'] = dict(floor_offset=float(z_c), max_penetration=float(pen), m1m5_axis_angle=oblique,
                     toe2_method=lm['how'], n_toe_tips=lm['n_tips'], n_points=int(len(P)),
                     HPH_argmax=float(P[lm['i_pt'], 2]), toe2_r=lm['r'], toe2_sky_runs=int(lm['sky_runs']),
                     toe2_sky_agree=float(lm['sky_agree']), toe2_skyline_dm=lm['sky_dm'],
                     marker=qc_marker, flags=sorted(set(flags)))
    out['params'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}
    return out
