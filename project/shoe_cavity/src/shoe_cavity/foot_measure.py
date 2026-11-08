"""Foot measurement per the part-1 size-algorithm specification **v2.4** (independent implementation).

Part 1 specifies the definitions (``尺寸算法规格书`` v2.4, 2026-10-16); this module implements them from the text
without importing any part-1 code. Definition version of every number produced here: ``SPEC_VERSION``.

Scene frame: floor z = 0, z up, millimetres. Sizes are measured on the mesh as given (z < 0 is clipped to the floor);
every classification band (near-floor band, heel / toe search heights, shin cut-off, left/right test) is taken from the
**plantar contact height** ``z_c`` (0.5 % quantile of the point heights), so that FL and FW do not depend on the absolute
height of the mesh (spec 1.3). All extremes and profiles are evaluated on a unified measurement point set of spacing
≤ 1 mm that lies exactly on the surface (spec 1.5); sections are cut exactly from the triangles.

Pipeline (``measure_foot``): axis iteration in the scene frame (pternion, longest toe, second toe, medial side) →
canonical frame (``FootFrame``: pternion at x = 0, toe towards +x, left-foot orientation: medial = −y, lateral = +y) →
widths (M1/M5 caliper points), GB/T 3293 station points → ball plane, sections (0.50, 0.16, 0.90, 5 % grid), the GB
instep plane (IG_GB), heel point height (HPH). Every measuring plane is returned in ``Measurement.planes`` (canonical
frame) so that the *same* plane can be applied to a co-registered last (spec 4.5, ``last_metrics``).

v2.2 over v2.1: second-toe fallback 0.45·FW; initial orientation by the higher (ankle) end; empty section when entirely
below the floor; no toe height cap (toe searches use z_cap); disconnected fragments dropped from the point set (1.7); toe
skyline from the distal 15 mm of each column; the diagnostic ``BG_allproj`` (the ball girth under the v2 rule: every point
projected, the upper bound when the tissue below the widest points spreads onto the floor under load). A zone rule for the
girth floor (heel u ≤ 0.25 / forefoot u ≥ 0.60 projected entirely) was proposed and withdrawn: it is only a comparison
option here (``MeasureParams.floor_zones``, default None = the v2.1 taut-tape rule: only plantar-contact points).

v2.4 over v2.2 (v2.3 and v2.4 of the specification): the second toe has two levels — the peaks of the anterior profile, else the
*anatomical window* (the frontmost point whose medial coordinate lies (0.44 ± 0.05)·FW lateral of the medial caliper point M1;
it depends on M1 and FW only, not on the toe-search window); the front-view skyline (nine windows, median candidate) is a
diagnostic only (``qc.toe2_skyline_dm``) and no longer enters any value. New flags ``toe2_window``, ``toe2_split``,
``toe2_window_edge``, ``toe2_undefined``, ``toe2_profile_outside_window``, ``toe2_skyline_disagrees``; ``toe2_fallback`` and
``toe2_from_skyline`` are no longer produced. The sections' shin cut-off and leg-component test refer to max(z_c, 0) (a fit sunk
into the floor keeps its dorsum; the searches keep z_c, so FL and FW stay exactly invariant to a vertical shift) and the section
segments are capped before they are chained into components. HPH is undefined (NaN) when the heel band is open (``hph_band_open``).
Spec v2.5 (window shift test ``toe2_window_unstable``, level-1 rejection ``toe2_profile_rejected``, heel cap ``heel_capped``) is not
implemented yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import plane_section
from .sections import SectionMetrics, foot_plane_metrics

SPEC_VERSION = "spec-v2.4"


@dataclass(frozen=True)
class MeasureParams:
    # ---- definition constants (part of the definition; fixed, not tuned)
    resample_h: float = 1.0  # mm, spacing of the measurement point set
    contact_q: float = 0.5  # %, quantile of the point heights that defines the plantar contact height z_c
    bin_mm: float = 1.0  # bin width of the anterior profile, the toe skyline and the heel profile
    toe_smooth: int = 1  # moving average over ±1 bin
    peak_half: int = 2  # a peak is the maximum within ±2 bins
    toe_valley: float = 1.5  # valley depth that separates two toe tips on the anterior profile
    sky_dip: float = 2.0  # dip depth that separates two toes on the front-view skyline
    toe2_r: float = 0.44  # v2.4 anatomical window: the second toe tip lies r·FW lateral of M1 (Foot3D: ground-truth median 0.440, p10–p90 0.42–0.48)
    toe2_halfwidth: float = 0.05  # ... within ± this (× FW)
    toe2_edge_mm: float = 0.5  # the frontmost window point this close to a window bound → ``toe2_window_edge``
    toe2_split_mm: float = 1.0  # two separate tips in the window whose fronts differ by less → ``toe2_split``
    sky_u_offsets: tuple = (-0.04, 0.0, 0.04)  # skyline diagnostic: toe-window starts toe_u_min + du ...
    sky_depth_factors: tuple = (0.8, 1.0, 1.2)  # ... × depths sky_depth·f (nine runs)
    sky_agree_mm: float = 3.0  # skyline vs the chosen second toe: |Δm| above this → ``toe2_skyline_disagrees`` (diagnostic)
    orient_dz: float = 3.0  # mm: initial heel/toe orientation by the mean height of the two end thirds when they differ by this much (v2.2)
    fragment_area_frac: float = 0.01  # mesh components below this share of the area are fragments (dropped from the searches, v2.2)
    heel_rise: float = 1.0  # forward rise above the running minimum that ends the heel prominence
    heel_persist: int = 3  # ... sustained over this many consecutive height bins
    u_m1: float = 0.725  # GB/T 3293 first metatarsophalangeal station
    u_m5: float = 0.635  # GB/T 3293 fifth metatarsophalangeal station
    u_waist: float = 0.41  # IG_GB: waist station (on the floor)
    u_tarsal: float = 0.553  # IG_GB: anterior tarsal station (industry source S1, not a standard)
    u_toe: float = 0.90  # TH station
    u_heel: float = 0.16  # HW station
    u_instep: float = 0.50  # IG / IH station (hand-measure proxy)
    hph_band: float = 2.0  # HPH = middle of the heights where the posterior profile is within this of its rearmost value
    hw_zmax: float = 25.0  # HW uses section points with width_zmin ≤ z ≤ hw_zmax
    width_zmin: float = 1.0
    contact_band: float = 4.0  # plantar-contact points (projected onto the floor in the girth) lie within this of z_c
    rtop_half: float = 10.0
    ball_oblique_deg: float = 35.0
    window_edge_tol: float = 0.01  # an extreme closer than this (× FL) to its window edge is flagged
    coarse_edge: float = 3.0  # mm, median edge length above which the mesh is flagged ``coarse_mesh``
    # ---- search parameters (only exclude other parts of the mesh; results must not depend on them)
    z_footprint: float = 4.0  # near-floor band for the initial axis and the arch check
    z_cap_frac: float = 0.40  # sections and the M1/M5 search ignore heights > z_cap_frac·FL above the contact
    heel_zmax_frac: float = 0.30  # posterior profile searched up to this height (× FL)
    toe_u_min: float = 0.80  # anterior profile uses u ≥ toe_u_min (toe searches use heights ≤ z_cap_frac·FL: no toe height cap in v2.2)
    sky_depth: float = 15.0  # mm: the (diagnostic) toe skyline uses points within this distance behind the local anterior profile
    floor_zones: tuple | None = None  # girth floor rule: None = v2.1 (only the plantar-contact points are projected; the default).
    # Comparison option (v2.2 withdrew it: the cloud found the widest points of the ball section 8–19 mm above the contact band):
    # (0.25, 0.60) projects every section point with u ≤ 0.25 or u ≥ 0.60 onto the floor
    m1_window: tuple = (0.55, 0.95)  # medial outline extreme searched for u in this window
    m5_window: tuple = (0.50, 0.90)  # lateral outline extreme
    fbmax_window: tuple = (0.40, 1.00)
    leg_frac: float = 0.30  # a section component whose lowest point is above this (× FL) is removed
    axis_tol_deg: float = 0.01
    axis_max_iter: int = 10


DEFAULT_PARAMS = MeasureParams()
GRID_STATIONS_PCT = tuple(range(0, 101, 5))
END_PROXY = {0: 0.02, 100: 0.98}  # the true end sections have zero area → evaluated at u = 0.02 / 0.98


def station_u(pct: float) -> float:
    """Section position u (fraction of FL) of a station given in percent."""
    return END_PROXY[int(pct)] if pct in END_PROXY else pct / 100.0


# --------------------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------------------


@dataclass
class FootFrame:
    """World → canonical:  p_c = R (p − origin), then y → −y when ``mirrored`` (right foot)."""

    R: np.ndarray
    origin: np.ndarray
    mirrored: bool = False

    def apply(self, V: np.ndarray) -> np.ndarray:
        W = (np.asarray(V, float) - self.origin) @ self.R.T
        if self.mirrored:
            W = W * np.array([1.0, -1.0, 1.0])
        return W

    def invert(self, W: np.ndarray) -> np.ndarray:
        W = np.asarray(W, float)
        if self.mirrored:
            W = W * np.array([1.0, -1.0, 1.0])
        return W @ self.R + self.origin


# --------------------------------------------------------------------------------------
# measurement point set (spec 1.5)
# --------------------------------------------------------------------------------------


def resample_points(V: np.ndarray, F: np.ndarray, h: float = 1.0, z_max: float | None = None, return_src: bool = False):
    """All vertices plus points on every edge and inside every triangle with spacing ≤ ``h``.

    The points lie exactly on the piecewise-linear surface (nothing is smoothed or moved), the set does not depend on the
    vertex order of a face (mirror-safe) and every surface point is within h of a sample. With ``z_max`` only triangles
    with a vertex at z ≤ ``z_max`` are used. The number of parts of an edge is ⌈length / h − 10⁻⁹⌉ (an edge of exactly n·h gets n
    parts). ``return_src``: also return, per point, one vertex of the element it came from (for mesh-component labels).
    """
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    if z_max is not None:
        F = F[V[F][:, :, 2].min(axis=1) <= z_max]
    used = np.unique(F)
    out, src = [V[used]], [used]
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    a, b = V[E[:, 0]], V[E[:, 1]]
    k = np.ceil(np.linalg.norm(b - a, axis=1) / h - 1e-9).astype(int)
    for kk in np.unique(k[k >= 2]):
        sel = k == kk
        w = (np.arange(1, kk) / kk)[None, :, None]
        out.append((a[sel][:, None, :] * (1.0 - w) + b[sel][:, None, :] * w).reshape(-1, 3))
        src.append(np.repeat(E[sel, 0], kk - 1))
    tri = V[F]
    emax = np.max([np.linalg.norm(tri[:, i] - tri[:, j], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)
    kf = np.ceil(emax / h - 1e-9).astype(int)
    for kk in np.unique(kf[kf >= 3]):
        sel = kf == kk
        W = np.array([(i, j, kk - i - j) for i in range(1, kk) for j in range(1, kk - i)], float) / kk
        out.append(np.einsum("nk,fkd->fnd", W, tri[sel]).reshape(-1, 3))
        src.append(np.repeat(F[sel, 0], len(W)))
    P = np.vstack(out)
    return (P, np.concatenate(src)) if return_src else P


def _component_keep(V: np.ndarray, F: np.ndarray, z_c: float, L: float, p: MeasureParams):
    """Per-vertex keep mask (spec 1.7): the mesh is split into face-connected components; a component is dropped when its area
    is below ``fragment_area_frac`` of the total (scan noise, fragments) or when its lowest point is more than ``leg_frac``·L
    above the contact (trouser leg, shin stump, not connected to the foot). Returns (mask over vertices, n dropped)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(V)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    ncomp, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    used = np.unique(F)
    if len(np.unique(lab[used])) == 1:
        return np.ones(n, bool), 0
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    comp_area = np.bincount(lab[F[:, 0]], weights=area, minlength=ncomp)
    zmin = np.full(ncomp, np.inf)
    np.minimum.at(zmin, lab, V[:, 2])
    keep = (comp_area >= p.fragment_area_frac * area.sum()) & (zmin - z_c <= p.leg_frac * L)
    return keep[lab], int((~keep & (comp_area > 0)).sum())


def measurement_points(V: np.ndarray, F: np.ndarray, p: MeasureParams = DEFAULT_PARAMS):
    """(V_clipped, P, z_c, penetration, n_fragments): the mesh with z < 0 clipped to the floor (for the sections), the
    measurement point set in the scene frame (not clipped; classification uses heights P_z − z_c; fragment components are
    removed, spec 1.7), the plantar contact height (> 0: the mesh floats above the floor, < 0: it sinks into it), the maximum
    penetration depth and the number of dropped components. The sections keep their own component rule."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    Vu = V[np.unique(F)]  # vertices that belong to a face (an unreferenced vertex is not the foot)
    ext = float(np.ptp(Vu[:, :2], axis=0).max())
    zmin = float(Vu[:, 2].min())
    P, src = resample_points(V, F, p.resample_h, z_max=zmin + 0.6 * ext, return_src=True)
    keep_v, n_frag = _component_keep(V, F, float(np.percentile(P[:, 2], p.contact_q)), ext, p)
    P = P[keep_v[src]]
    z_c = float(np.percentile(P[:, 2], p.contact_q))
    Vc = V.copy()
    Vc[:, 2] = np.clip(Vc[:, 2], 0.0, None)
    return Vc, P, z_c, max(0.0, -zmin), n_frag


# --------------------------------------------------------------------------------------
# one-dimensional profile helpers
# --------------------------------------------------------------------------------------


def _profile_max(key: np.ndarray, val: np.ndarray, width: float):
    """Per bin of ``key`` (width ``width``) the maximum of ``val``; −inf in empty bins. Returns (profile, first bin)."""
    kb = np.floor(key / width).astype(np.int64)
    b0 = int(kb.min())
    prof = np.full(int(kb.max()) - b0 + 1, -np.inf)
    np.maximum.at(prof, kb - b0, val)
    return prof, b0


def _smooth(prof: np.ndarray, k: int) -> np.ndarray:
    """Moving average over ±k bins that uses the valid (finite) bins only; invalid bins stay −inf."""
    valid = np.isfinite(prof)
    n = len(prof)
    cs = np.r_[0.0, np.cumsum(np.where(valid, prof, 0.0))]
    cc = np.r_[0, np.cumsum(valid)]
    idx = np.arange(n)
    lo, hi = np.clip(idx - k, 0, n), np.clip(idx + k + 1, 0, n)
    out = np.full(n, -np.inf)
    out[valid] = (cs[hi] - cs[lo])[valid] / (cc[hi] - cc[lo])[valid]
    return out


def _peaks(sm: np.ndarray, w: int) -> list[int]:
    valid = np.isfinite(sm)
    res = []
    for b in np.flatnonzero(valid):
        lo, hi = max(0, b - w), min(len(sm), b + w + 1)
        if sm[b] >= sm[lo:hi][valid[lo:hi]].max():
            res.append(int(b))
    return res


def _merge_peaks(peaks: list[int], sm: np.ndarray, depth: float) -> list[int]:
    """Merge neighbouring peaks separated by a valley shallower than ``depth`` (the higher peak survives)."""
    valid = np.isfinite(sm)
    merged: list[int] = []
    for b in peaks:
        if merged:
            a = merged[-1]
            seg = sm[a : b + 1][valid[a : b + 1]]
            if min(sm[a], sm[b]) - seg.min() < depth:
                if sm[b] > sm[a]:
                    merged[-1] = b
                continue
        merged.append(b)
    return merged


def _basins(key: np.ndarray, val: np.ndarray, p: MeasureParams, depth: float, min_level: float = -np.inf):
    """Peaks of the binned upper envelope val(key) as intervals (lo, hi] of ``key``, split at the deepest bin between
    neighbouring peaks, by increasing key."""
    prof, b0 = _profile_max(key, val, p.bin_mm)
    sm = _smooth(prof, p.toe_smooth)
    valid = np.isfinite(sm)
    pk = [b for b in _peaks(sm, p.peak_half) if sm[b] >= min_level]
    merged = _merge_peaks(pk, sm, depth)
    bounds = [-np.inf]
    for a, b in zip(merged[:-1], merged[1:]):
        seg = np.arange(a, b + 1)
        seg = seg[valid[seg]]
        bounds.append((seg[np.argmin(sm[seg])] + b0 + 0.5) * p.bin_mm)
    bounds.append(np.inf)
    return [(bounds[i], bounds[i + 1]) for i in range(len(merged))]


# --------------------------------------------------------------------------------------
# landmarks in the scene frame (axis iteration)
# --------------------------------------------------------------------------------------


def _perp(ax: np.ndarray) -> np.ndarray:
    return np.array([-ax[1], ax[0]])


def _initial_axis(P: np.ndarray, hz: np.ndarray, p: MeasureParams) -> np.ndarray:
    """Principal axis of the near-floor points. Orientation (v2.2): the ankle / leg end is the higher one — the mean height of all
    measurement points over the rear and the front third of the footprint decides when they differ by ``orient_dz``; only
    otherwise the end with the larger transverse extent (near-floor points) is the forefoot."""
    fp = P[hz <= p.z_footprint][:, :2]
    if len(fp) < 30:
        fp = P[hz <= np.percentile(hz, 3)][:, :2]
    c = fp.mean(axis=0)
    _, E = np.linalg.eigh(np.cov((fp - c).T))
    ax = E[:, 1]
    s, t = (fp - c) @ ax, (fp - c) @ E[:, 0]
    a, b = s.min(), s.max()
    sP = (P[:, :2] - c) @ ax
    lo_end, hi_end = sP <= a + (b - a) / 3, sP >= b - (b - a) / 3
    if lo_end.any() and hi_end.any() and abs(hz[lo_end].mean() - hz[hi_end].mean()) >= p.orient_dz:
        return ax if hz[lo_end].mean() > hz[hi_end].mean() else -ax
    if np.ptp(t[s > np.percentile(s, 66)]) < np.ptp(t[s < np.percentile(s, 33)]):
        ax = -ax
    return ax


def _arch_side(P: np.ndarray, hz: np.ndarray, ax: np.ndarray, s0: float, L: float, p: MeasureParams) -> int:
    """Arch-gap test: +1 if +perp is medial, −1 if −perp is, 0 if undecidable (flat foot)."""
    perp = _perp(ax)
    u = (P[:, :2] @ ax - s0) / L
    band = (u > 0.35) & (u < 0.60)
    allp = P[band][:, :2] @ perp
    fp = P[band & (hz <= p.z_footprint)][:, :2] @ perp
    if len(fp) < 10 or len(allp) < 10:
        return 0
    gap_pos, gap_neg = allp.max() - fp.max(), fp.min() - allp.min()
    if abs(gap_pos - gap_neg) < 2.0:
        return 0
    return 1 if gap_pos > gap_neg else -1


def _toe_line_side(s: np.ndarray, t: np.ndarray, hz: np.ndarray, s0: float, L: float, p: MeasureParams) -> int:
    """Toe-line test: the toe tips recede from the hallux to the fifth toe, so the anterior profile rises towards the
    medial side. +1 if +perp is medial, −1 otherwise, 0 if the slope is below 0.1."""
    sel = (s >= s0 + 0.75 * L) & (hz <= p.z_cap_frac * L)
    if sel.sum() < 20:
        return 0
    prof, b0 = _profile_max(t[sel], s[sel], p.bin_mm)
    ok = np.isfinite(prof)
    if ok.sum() < 10:
        return 0
    tc = (np.flatnonzero(ok) + b0 + 0.5) * p.bin_mm
    slope = np.polyfit(tc, prof[ok], 1)[0]
    if abs(slope) < 0.1:
        return 0
    return 1 if slope > 0 else -1


def _pternion(s: np.ndarray, hz: np.ndarray, L: float, p: MeasureParams):
    """Index of the pternion, an optional flag and the posterior-profile info (spec 2.2).

    Posterior profile b(z) = rearmost s per 1 mm height bin for z ≤ ``heel_zmax_frac``·FL above the contact (bins below the
    contact height are kept, as in the part-1 prototype), smoothed over ±1 bin.
    Walking up from the floor the heel prominence ends where b has stayed ``heel_rise`` in front of its running minimum
    for ``heel_persist`` bins (the Achilles concavity); the pternion is the rearmost point at or below that bin. Without
    such a rise the rearmost point of the whole window is taken (flag ``heel_no_concavity``).
    """
    sel = np.flatnonzero(hz <= p.heel_zmax_frac * L)
    zb = np.floor(hz[sel] / p.bin_mm).astype(np.int64)
    prof, b0 = _profile_max(zb, -s[sel], p.bin_mm)
    back = -_smooth(prof, 1)  # smoothed rearmost-s profile, +inf in empty bins
    run, stop, streak = np.inf, None, 0
    for k in np.flatnonzero(np.isfinite(back)):
        if back[k] - run >= p.heel_rise:
            streak += 1
            if streak >= p.heel_persist:
                stop = int(k)
                break
        else:
            streak = 0
            run = min(run, back[k])
    cand = sel if stop is None else sel[zb - b0 <= stop]
    info = {"back": back, "b0": b0, "stop": stop}
    return int(cand[np.argmin(s[cand])]), (None if stop is not None else "heel_no_concavity"), info


def _heel_point_height(info: dict, p: MeasureParams) -> tuple[float, bool]:
    """HPH above the plantar contact (spec 2.8): the middle of the contiguous run of height bins around the heel
    prominence in which the smoothed posterior profile lies within ``hph_band`` of its rearmost value. The height of the
    rearmost point itself is ill-conditioned (the profile is flat there; δ = 0.3 mm moves it by ≈ √(2Rδ) ≈ 4 mm).
    Returns (height, band_open)."""
    back, b0, stop = info["back"], info["b0"], info["stop"]
    valid = np.isfinite(back)
    lim = len(back) - 1 if stop is None else stop
    ks = np.flatnonzero(valid[: lim + 1])
    if len(ks) == 0:
        return float("nan"), True
    k0 = ks[np.argmin(back[ks])]
    thr = back[k0] + p.hph_band
    lo = k0
    while lo - 1 >= 0 and valid[lo - 1] and back[lo - 1] <= thr:
        lo -= 1
    hi = k0
    while hi + 1 < len(back) and valid[hi + 1] and back[hi + 1] <= thr:
        hi += 1
    band_open = hi + 1 >= len(back) or not valid[hi + 1]
    return float(((lo + hi) / 2.0 + b0 + 0.5) * p.bin_mm), bool(band_open)


def _toe_tips(s: np.ndarray, m: np.ndarray, s_edge: float, p: MeasureParams) -> list[int]:
    """Toe tips on the anterior profile s_front(m) (max s per m bin): indices into ``s``, medial first. A peak must
    protrude ``toe_valley`` beyond the search edge and valleys between tips must be ≥ ``toe_valley`` deep; each tip is
    the frontmost point between the valleys around its peak (an interior extreme → a mesh vertex)."""
    if len(s) < 5:
        return []
    tips = []
    for lo, hi in _basins(m, s, p, p.toe_valley, s_edge + p.toe_valley):
        w = np.flatnonzero((m > lo) & (m <= hi))
        if len(w):
            tips.append(int(w[np.argmax(s[w])]))
    return sorted(tips, key=lambda i: -m[i])


def _toe2_skyline(m_sky: np.ndarray, z_sky: np.ndarray, m_toe: np.ndarray, s_toe: np.ndarray, p: MeasureParams):
    """Second toe from the front-view skyline (max z per m bin of the distal toes): toes are separated by dorsal dips even
    when their tips touch. Index into ``s_toe`` or None. Diagnostic only since spec v2.4."""
    if len(m_sky) < 5:
        return None
    bas = _basins(m_sky, z_sky, p, p.sky_dip)
    if len(bas) < 2:
        return None
    lo, hi = bas[-2]  # increasing m: [-1] is the most medial toe (hallux), [-2] the second toe
    w = np.flatnonzero((m_toe > lo) & (m_toe <= hi))
    return int(w[np.argmax(s_toe[w])]) if len(w) else None


def _toe2_skyline_multi(s: np.ndarray, m: np.ndarray, hz: np.ndarray, s0: float, L: float, p: MeasureParams):
    """The toe skyline over a grid of toe windows and depths (spec 2.4, the v2.3 diagnostic): toe_u_min + {−0.04, 0, +0.04}
    × sky_depth·{0.8, 1.0, 1.2}, nine runs. A run uses only the toe columns whose front protrudes ``toe_valley`` beyond its window
    edge (so the forefoot behind the edge cannot form a skyline peak). The candidate is the run result whose medial coordinate is
    the (lower) median over the successful runs — an actual tip point. Returns (index into ``s`` or None, runs, agreement share
    within ``sky_agree_mm`` of the candidate)."""
    z_lim = p.z_cap_frac * L
    cands: list[int] = []
    for du in p.sky_u_offsets:
        s_edge = s0 + (p.toe_u_min + du) * L
        ti = np.flatnonzero((s >= s_edge) & (hz <= z_lim))
        if len(ti) < 5:
            continue
        prof, b0 = _profile_max(m[ti], s[ti], p.bin_mm)
        front = prof[np.floor(m[ti] / p.bin_mm).astype(np.int64) - b0]
        col = front >= s_edge + p.toe_valley
        for f in p.sky_depth_factors:
            ki = ti[col & (s[ti] >= front - f * p.sky_depth)]
            j = _toe2_skyline(m[ki], hz[ki], m[ti], s[ti], p)
            if j is not None:
                cands.append(int(ti[j]))
    if not cands:
        return None, 0, 0.0
    mc = np.array([m[i] for i in cands])
    med = cands[int(np.argsort(mc, kind="stable")[(len(cands) - 1) // 2])]
    return med, len(cands), float(np.mean(np.abs(mc - m[med]) <= p.sky_agree_mm))


def _toe2_window(s: np.ndarray, m: np.ndarray, base: np.ndarray, m1: float, fw: float, p: MeasureParams):
    """Second toe from the anatomical window (spec 2.4, level 2): the frontmost of the points ``base`` with
    m(M1) − (r + h)·FW ≤ m ≤ m(M1) − (r − h)·FW. The window depends on M1 and FW only; the tip is an interior extreme of the
    window, so small shifts of the window leave it unchanged. Returns (index into ``s`` or None, on a window edge, split):
    ``split`` — the front profile of the window points (1 mm bins, 3 mm smoothing, valleys ≥ ``toe_valley``) has two or more
    tips and the fronts of the two foremost differ by less than ``toe2_split_mm``."""
    lo = m1 - (p.toe2_r + p.toe2_halfwidth) * fw
    hi = m1 - (p.toe2_r - p.toe2_halfwidth) * fw
    w = np.flatnonzero(base & (m >= lo) & (m <= hi))
    if len(w) == 0:
        return None, True, False
    i = int(w[np.argmax(s[w])])
    edge = bool(m[i] - lo < p.toe2_edge_mm or hi - m[i] < p.toe2_edge_mm)
    fronts = []
    for b_lo, b_hi in _basins(m[w], s[w], p, p.toe_valley):
        sel = (m[w] > b_lo) & (m[w] <= b_hi)
        if sel.any():
            fronts.append(float(s[w][sel].max()))
    fronts.sort(reverse=True)
    return i, edge, bool(len(fronts) >= 2 and fronts[0] - fronts[1] < p.toe2_split_mm)


def _window_extreme(u: np.ndarray, m: np.ndarray, base: np.ndarray, window: tuple, sign: float, p: MeasureParams):
    """Index of the extreme of sign·m over the base points with u in ``window``, and whether it sits on a window edge."""
    lo, hi = window
    sel = np.flatnonzero(base & (u >= lo) & (u <= hi))
    if len(sel) == 0:
        return None, True
    i = int(sel[np.argmax(sign * m[sel])])
    return i, bool(u[i] - lo < p.window_edge_tol or hi - u[i] < p.window_edge_tol)


@dataclass
class _Pass:
    i_pt: int
    i_ac: int
    i2: int
    s0: float
    L: float
    how: str  # second toe from: "profile" (level 1), "window" (level 2), "none" (undefined: the longest toe stands in)
    heel_flag: str | None
    heel_info: dict
    medial_sign: int
    n_tips: int
    r: float = float("nan")  # (m(M1) − m(second toe)) / FW in the current axis frame
    window_edge: bool = False
    window_split: bool = False
    sky_runs: int = 0
    sky_agree: float = float("nan")
    sky_dm: float = float("nan")  # m(skyline candidate) − m(chosen second toe): diagnostic


def _axis_pass(P, hz, ax, L, medial_sign, footedness, p: MeasureParams, flags: list) -> _Pass:
    """One pass of the landmark rules on a given axis: pternion, longest toe, FL, medial side, second toe (two levels)."""
    perp = _perp(ax)
    s = P[:, :2] @ ax
    i_pt, heel_flag, heel_info = _pternion(s, hz, L, p)
    s0 = float(s[i_pt])
    t = (P[:, :2] - P[i_pt, :2]) @ perp  # profile bins are anchored at the pternion (rigid-motion invariant)
    low = np.flatnonzero(hz <= p.z_cap_frac * L)  # no toe height cap, nothing but toes reaches the front
    i_ac = int(low[np.argmax(s[low])])
    L = float(s[i_ac] - s0)
    if medial_sign is None:
        toe_side = _toe_line_side(s, t, hz, s0, L, p)
        cap = hz <= p.z_cap_frac * L
        arch = _arch_side(P[cap], hz[cap], ax, s0, L, p)
        if footedness in ("left", "right"):
            medial_sign = -1 if footedness == "left" else 1
            if (toe_side and toe_side != medial_sign) or (arch and arch != medial_sign):
                flags.append("medial_check_conflict")
        else:
            medial_sign = toe_side or arch or 1
            flags.append("footedness_inferred")
            if toe_side and arch and toe_side != arch:
                flags.append("medial_check_conflict")
    m = medial_sign * t
    u = (s - s0) / L
    s_edge = s0 + p.toe_u_min * L
    ti = np.flatnonzero((s >= s_edge) & (hz <= p.z_cap_frac * L))
    tips = _toe_tips(s[ti], m[ti], s_edge, p)
    # M1 and FW in the current axis frame position the anatomical window and the r diagnostic (spec 2.4)
    base = hz <= p.z_cap_frac * L
    i1, _ = _window_extreme(u, m, base, p.m1_window, +1.0, p)
    i5, _ = _window_extreme(u, m, base, p.m5_window, -1.0, p)
    fw = float(m[i1] - m[i5]) if i1 is not None and i5 is not None else float("nan")
    edge = split = False
    runs, agree, sky_m = 0, float("nan"), float("nan")
    if len(tips) >= 2:
        i2, how = int(ti[tips[1]]), "profile"  # level 1: the second peak of the anterior profile
    else:
        i2 = None
        if np.isfinite(fw) and fw > 0:  # level 2: the anatomical window
            i2, edge, split = _toe2_window(s, m, base, float(m[i1]), fw, p)
        how = "window" if i2 is not None else "none"
        if i2 is None:
            i2 = i_ac
        j, runs, agree = _toe2_skyline_multi(s, m, hz, s0, L, p)  # diagnostic only
        if j is not None:
            sky_m = float(m[j])
    r = float((m[i1] - m[i2]) / fw) if np.isfinite(fw) and fw > 0 else float("nan")
    return _Pass(
        i_pt, i_ac, int(i2), s0, L, how, heel_flag, heel_info, int(medial_sign), len(tips), r, edge, split, runs, agree,
        float(sky_m - m[i2]) if np.isfinite(sky_m) else float("nan"),
    )


def second_toe_flags(lm: _Pass, p: MeasureParams = DEFAULT_PARAMS) -> list[str]:
    """Flags of the second-toe rule of one landmark pass (spec 7)."""
    if lm.how == "window":
        out = ["toe2_window"]  # level 2, the anatomical window (toe tips together or level)
        if lm.window_split:
            out.append("toe2_split")  # two near-equal tips in the window: the second toe is not unique
        if lm.window_edge:
            out.append("toe2_window_edge")  # the frontmost point sits on a window bound: the tip may lie outside it
        if np.isfinite(lm.sky_dm) and abs(lm.sky_dm) > p.sky_agree_mm:
            out.append("toe2_skyline_disagrees")  # diagnostic only
        return out
    if lm.how == "none":
        return ["toe2_undefined"]  # the longest toe stands in; FL, FW and the axis are not defined
    if np.isfinite(lm.r) and abs(lm.r - p.toe2_r) > p.toe2_halfwidth:
        return ["toe2_profile_outside_window"]  # diagnostic: the level-1 toe lies outside the anatomical window
    return []


@dataclass
class AxisFit:
    """Result of the axis iteration in the scene frame."""

    ax: np.ndarray  # unit vector pternion → second toe (xy)
    pass_: _Pass
    medial_sign: int
    flags: list
    iterations: int
    converged: bool


def fit_axis(P: np.ndarray, hz: np.ndarray, footedness: str | None, p: MeasureParams, ext: float) -> AxisFit:
    """Iterate pternion → second toe until the axis moves < ``axis_tol_deg`` (or FL < 0.01 mm), spec 2.5."""
    flags: list[str] = []
    ax = _initial_axis(P, hz, p)
    L, ms = ext, None
    history: list[tuple[np.ndarray, float]] = []
    converged = False
    for it in range(p.axis_max_iter):
        lm = _axis_pass(P, hz, ax, L, ms, footedness, p, flags)
        ms, L = lm.medial_sign, lm.L
        new = P[lm.i2, :2] - P[lm.i_pt, :2]
        new = new / np.linalg.norm(new)
        ang = np.degrees(np.arccos(np.clip(new @ ax, -1.0, 1.0)))
        history.append((ax.copy(), float(L)))
        if ang < p.axis_tol_deg or (len(history) >= 2 and abs(history[-1][1] - history[-2][1]) < 0.01):
            ax, converged = new, True
            break
        if len(history) >= 3 and np.degrees(np.arccos(np.clip(new @ history[-2][0], -1.0, 1.0))) < p.axis_tol_deg:
            bis = history[-1][0] + new  # two-state oscillation: the bisector ends it
            ax = bis / np.linalg.norm(bis)
            flags.append("axis_oscillation")
            if abs(history[-1][1] - history[-2][1]) >= 0.05:
                flags.append("axis_not_converged")
            converged = True
            break
        ax = new
    if not converged:
        flags.append("axis_not_converged")
    lm = _axis_pass(P, hz, ax, L, ms, footedness, p, flags)  # final landmarks on the final axis
    return AxisFit(ax, lm, int(lm.medial_sign), flags, it + 1, converged)


def given_axis(P: np.ndarray, hz: np.ndarray, footedness: str | None, p: MeasureParams, ext: float, ax=(1.0, 0.0)) -> AxisFit:
    """One landmark pass on a prescribed axis (a mesh that is already in its canonical frame, or whose axis is known from
    part 1): the pternion, toes and medial side are found by the rules, the axis is *not* updated from the second toe."""
    flags: list[str] = []
    ax = np.asarray(ax, float)
    lm = _axis_pass(P, hz, ax / np.linalg.norm(ax), ext, None, footedness, p, flags)
    return AxisFit(ax / np.linalg.norm(ax), lm, int(lm.medial_sign), flags, 1, True)


def frame_from_fit(P: np.ndarray, fit: AxisFit) -> FootFrame:
    ax = fit.ax
    R = np.array([[ax[0], ax[1], 0.0], [-ax[1], ax[0], 0.0], [0.0, 0.0, 1.0]])
    origin = np.array([P[fit.pass_.i_pt, 0], P[fit.pass_.i_pt, 1], 0.0])
    return FootFrame(R=R, origin=origin, mirrored=fit.medial_sign > 0)


# --------------------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------------------


@dataclass
class Measurement:
    values: dict  # FL FW FWd FBmax BG BG_allproj BW BH IG IG_GB IH TH HPH HW AL AHI (mm; NaN if not measurable)
    frame: FootFrame
    V: np.ndarray  # canonical mesh (z < 0 clipped to the floor)
    F: np.ndarray  # canonical faces (winding reversed for a right foot)
    sections: dict  # percent → SectionMetrics (5 % grid)
    ball_section: SectionMetrics | None
    landmarks: dict  # canonical coordinates
    planes: dict  # name → {"origin": [x, y, z], "normal": [nx, ny, nz]} in the canonical frame
    floor_zone: dict | None  # comparison-option zone rule of the girth {"u_lo", "u_hi"}; None = v2.1 rule (default). Not applied to a last
    qc: dict
    flags: list
    iterations: int = 0
    axis_deg: float = 0.0
    version: str = SPEC_VERSION


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def measure_foot(
    V: np.ndarray,
    F: np.ndarray,
    footedness: str | None = None,
    params: MeasureParams | None = None,
    stations_pct=GRID_STATIONS_PCT,
    points=None,
    axis: str = "fit",
) -> Measurement:
    """Measure a foot mesh (mm, scene floor z = 0, z up; any yaw/position/handedness). ``footedness`` ``"left"`` /
    ``"right"`` (``None``: inferred from the toe line / arch gap, flag ``footedness_inferred``). ``points``: optional
    precomputed ``measurement_points`` tuple (reuse across parameter variants). ``axis="fit"``: iterate the axis from
    the second toe (the specification); ``axis="given"``: the mesh's +x axis is the foot axis (canonical meshes, synthetic
    development feet, axes supplied by part 1)."""
    p = params or DEFAULT_PARAMS
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    ext = float(np.ptp(V[np.unique(F.ravel()), :2], axis=0).max())  # footprint extent of the whole mesh (start value of FL)
    Vcl, P, z_c, pen, n_frag = points if points is not None else measurement_points(V, F, p)
    ext_kept = float(np.ptp(P[:, :2], axis=0).max())  # ... of the foot (fragments dropped): the unit check
    if not 150.0 <= ext_kept <= 450.0:
        raise ValueError(f"implausible footprint extent {ext_kept:.1f} mm: check the units (mm expected)")
    hz = P[:, 2] - z_c
    flags: list[str] = []
    if n_frag:
        flags.append("fragment_removed")
    if abs(z_c) > 2.0:
        flags.append("floor_offset_gt_2mm")
    if pen > 2.0:
        flags.append("penetration_gt_2mm")
    edges = np.concatenate([np.linalg.norm(V[F[:, i]] - V[F[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])
    if np.median(edges) > p.coarse_edge:
        flags.append("coarse_mesh")

    if axis == "given":
        fit = given_axis(P, hz, footedness, p, ext)
    elif axis == "fit":
        fit = fit_axis(P, hz, footedness, p, ext)
    else:
        raise ValueError(f"axis must be 'fit' or 'given', got {axis!r}")
    flags += fit.flags
    lm = fit.pass_
    if lm.heel_flag:
        flags.append(lm.heel_flag)
    flags += second_toe_flags(lm, p)
    frame = frame_from_fit(P, fit)

    # ---- canonical frame: pternion at x = 0, axis +x, medial = −y
    Pc = frame.apply(P)
    Vc = frame.apply(Vcl)
    Fc = F[:, ::-1].copy() if frame.mirrored else F.copy()
    FL = float(lm.L)
    x, y, z = Pc[:, 0], Pc[:, 1], Pc[:, 2]
    m = -y  # medial coordinate
    u = x / FL
    z_cap = p.z_cap_frac * FL
    base = hz <= z_cap
    z_sec = max(z_c, 0.0)  # sections refer their shin cut-off to max(z_c, 0) (a sunk fit keeps its dorsum); the searches above keep z_c
    ex = np.array([1.0, 0.0, 0.0])

    def at(xv: float) -> np.ndarray:
        return np.array([xv, 0.0, 0.0])

    def fplane(origin, normal, tag, xs=float("nan"), **kw):
        sm = foot_plane_metrics(
            Vc, Fc, origin, normal, FL, z_c, x=xs, z_cap_frac=p.z_cap_frac, leg_frac=p.leg_frac,
            contact_band=p.contact_band, width_zmin=p.width_zmin, rtop_half=p.rtop_half, zone=p.floor_zones, **kw,
        )
        if sm is None:
            flags.append(f"section_empty:{tag}")
        else:
            flags.extend(f"{f}:{tag}" for f in sm.flags)
        return sm

    nan = float("nan")
    vals = {"FL": FL}
    planes: dict = {}

    def keep_plane(tag, o, n):
        planes[tag] = {"origin": [float(c) for c in o], "normal": [float(c) for c in _unit(n)]}

    # ---- widths: caliper extremes of the medial / lateral outline (spec 4.1)
    i1, e1 = _window_extreme(u, m, base, p.m1_window, +1.0, p)
    i5, e5 = _window_extreme(u, m, base, p.m5_window, -1.0, p)
    if e1:
        flags.append("m1_window_edge")
    if e5:
        flags.append("m5_window_edge")
    M1 = Pc[i1] if i1 is not None else np.full(3, nan)
    M5 = Pc[i5] if i5 is not None else np.full(3, nan)
    vals["FW"] = float(m[i1] - m[i5]) if i1 is not None and i5 is not None else nan
    vals["FWd"] = float(np.linalg.norm(M1[:2] - M5[:2]))
    fb = base & (u >= p.fbmax_window[0]) & (u <= p.fbmax_window[1])
    vals["FBmax"] = float(np.ptp(m[fb])) if fb.any() else nan
    vals["AL"] = float(M1[0]) if i1 is not None else nan  # diagnostic only

    # ---- GB/T 3293 station points → ball plane (spec 4.2, 6.3)
    def station_point(uu: float, sign: float, tag: str):
        o = at(uu * FL)
        keep_plane(tag, o, ex)
        pts = np.vstack([L.points for L in plane_section(Vc, Fc, o, ex)] or [np.zeros((0, 3))])
        pts = pts[pts[:, 2] <= z_sec + z_cap]
        if len(pts) == 0:
            flags.append(f"ball_station_empty:{tag.split('_')[0]}")
            return None
        return pts[np.argmax(sign * (-pts[:, 1]))]

    M1s = station_point(p.u_m1, +1.0, "m1_station")
    M5s = station_point(p.u_m5, -1.0, "m5_station")
    oblique = nan
    ball = None
    if M1s is not None and M5s is not None:
        d = _unit((M5s - M1s)[:2])
        oblique = float(np.degrees(np.arccos(min(1.0, abs(d @ np.array([0.0, 1.0]))))))
        if oblique > p.ball_oblique_deg:
            flags.append("ball_plane_oblique")
        n_ball = np.array([-d[1], d[0], 0.0])
        keep_plane("ball", M1s, n_ball)
        ball = fplane(M1s, n_ball, "ball", xs=float(M1s[0]))
        vals["BG"] = ball.girth if ball else nan
        vals["BH"] = ball.height if ball else nan
        allp = foot_plane_metrics(
            Vc, Fc, M1s, n_ball, FL, z_c, x=float(M1s[0]), z_cap_frac=p.z_cap_frac, leg_frac=p.leg_frac,
            contact_band=p.contact_band, width_zmin=p.width_zmin, rtop_half=p.rtop_half, project_all=True,
        )
        vals["BG_allproj"] = allp.girth if allp else nan  # diagnostic: v2 rule, every point projected
        vals["BW"] = float(abs(M1s[1] - M5s[1]))
    else:
        vals["BG"] = vals["BH"] = vals["BW"] = vals["BG_allproj"] = nan

    # ---- axial sections (spec 6.3)
    def axial(frac: float, tag: str, **kw):
        o = at(frac * FL)
        keep_plane(tag, o, ex)
        return fplane(o, ex, tag, xs=float(o[0]), **kw)

    mid = axial(p.u_instep, "50")
    vals["IG"] = mid.girth if mid else nan
    vals["IH"] = mid.height if mid else nan
    vals["AHI"] = vals["IH"] / vals["AL"] if np.isfinite(vals["AL"]) and vals["AL"] > 0 else nan  # diagnostic only
    hw = axial(p.u_heel, "heel", width_zmax=p.hw_zmax)
    vals["HW"] = hw.width if hw else nan
    th = axial(p.u_toe, "th")
    vals["TH"] = th.height if th else nan

    # ---- GB instep girth IG_GB: oblique plane through the floor line at the waist (0.41 FL) and the dorsal point of the
    # anterior tarsal station (0.553 FL) (spec 6.3)
    O = at(p.u_waist * FL)
    keep_plane("tarsal", at(p.u_tarsal * FL), ex)
    q = np.vstack([L.points for L in plane_section(Vc, Fc, at(p.u_tarsal * FL), ex)] or [np.zeros((0, 3))])
    q = q[q[:, 2] <= z_sec + z_cap]
    D = None
    ig_gb = None
    if len(q):
        D = q[np.argmax(q[:, 2])]
        n_ig = _unit(np.cross([0.0, 1.0, 0.0], D - O))
        keep_plane("ig_gb", O, n_ig)
        ig_gb = fplane(O, n_ig, "ig_gb", xs=float(O[0]))
    else:
        flags.append("section_empty:ig_gb_top")
    vals["IG_GB"] = ig_gb.girth if ig_gb else nan

    # ---- heel point height (spec 2.8): measured from the scene floor like every height
    hph, band_open = _heel_point_height(lm.heel_info, p)
    vals["HPH"] = float(z_c + hph) if np.isfinite(hph) and not band_open else nan  # v2.3: undefined when the band is open
    if band_open:
        flags.append("hph_band_open")

    sections: dict = {}
    for pct in stations_pct:
        sm = axial(station_u(pct), str(int(pct)) if float(pct).is_integer() else str(pct))
        if sm is not None:
            sections[float(pct)] = sm

    nan3 = [nan] * 3
    landmarks = {
        "pternion": [0.0, 0.0, float(Pc[lm.i_pt, 2])],
        "acropodion": Pc[lm.i_ac].tolist(),
        "toe2": Pc[lm.i2].tolist(),
        "M1": M1.tolist(),
        "M5": M5.tolist(),
        "M1_station": M1s.tolist() if M1s is not None else nan3,
        "M5_station": M5s.tolist() if M5s is not None else nan3,
        "tarsal_top": D.tolist() if D is not None else nan3,
    }
    qc = {
        "floor_offset": float(z_c),
        "max_penetration": float(pen),
        "m1m5_axis_angle": oblique,
        "toe2_method": lm.how,
        "n_toe_tips": lm.n_tips,
        "n_points": int(len(P)),
        "HPH_argmax": float(Pc[lm.i_pt, 2]),
        "toe2_r": lm.r,
        "toe2_sky_runs": int(lm.sky_runs),
        "toe2_sky_agree": lm.sky_agree,
        "toe2_skyline_dm": lm.sky_dm,
    }
    zone = {"u_lo": float(p.floor_zones[0]), "u_hi": float(p.floor_zones[1])} if p.floor_zones else None
    qc["n_fragments"] = int(n_frag)
    return Measurement(
        values=vals, frame=frame, V=Vc, F=Fc, sections=sections, ball_section=ball, landmarks=landmarks, planes=planes, floor_zone=zone,
        qc=qc, flags=sorted(set(flags)), iterations=fit.iterations, axis_deg=float(np.degrees(np.arctan2(fit.ax[1], fit.ax[0]))),
    )


def with_params(**kw) -> MeasureParams:
    """``DEFAULT_PARAMS`` with some fields replaced (stability variants)."""
    return replace(DEFAULT_PARAMS, **kw)
