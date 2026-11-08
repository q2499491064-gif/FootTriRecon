"""Forefoot items from a top-view outline (analysis plan `reports/俯视前掌指标_分析方案.md`): hallux angle HVa (against the foot axis), HVm (against the medial tangent, footprint
convention), little-toe angle QVa, toe-type difference D12 (hallux tip - second toe tip along the axis), the forefoot outline (s >= 0.70 FL) and the widths W80, W90.

The same code measures the photo and the references, so that definitions, perspective and the projection height cancel in the comparison:
  photo       the top-view mask -> outline pixels -> camera rays cut with the horizontal plane z = z0 (`rectify`);
  reference   the scan rendered through the same calibrated top camera, the same steps (main reference), or the scan projected orthographically onto the floor (side reference).
Coordinates: s along the foot axis from the pternion (the deployed B4 axis and FL for a photo group; the same frame for its references), t across, medial positive.  Only the outline at
s >= 0.50 FL is used: the heel is hidden under the leg in the top view.  None of these is the radiographic hallux valgus angle (decision thread 2026-10-23); they are not to be read
against the 15 deg grading lines of the literature.
"""
import cv2
import numpy as np
from scipy.spatial import ConvexHull

DEFAULTS = dict(
    z0=15.0,                     # mm, height of the horizontal plane the photo outline is projected to
    s_min=0.50,                  # fraction of FL: outline used from here to the front
    hv_window=(0.60, 0.85),      # fraction of FL: where the deepest point of the first MTP notch must lie
    qv_window=(0.55, 0.85),      # the same for the fifth MTP notch
    notch_min=0.5,               # mm, a shallower notch counts as none (hv_no_notch / qv_no_notch); its edge still gives the angle
    mth1_window=(0.60, 0.80),    # fraction of FL: where the first metatarsal head bulge (most medial point) is looked for
    mth5_window=(0.55, 0.75),    # the same for the fifth (most lateral point); the little toe lies in front of it
    edge_angle_max=45.0,         # deg, a notch edge must run within this of the foot axis (edges across the toe front are not toe lines)
    hvm_window=(0.50, 0.65),     # fraction of FL: the part of the medial chain the medial tangent touches (the heel is hidden)
    heel_window=(0.0, 0.35),     # reference only: the medial heel part for the HVm of the original definition
    toe_s_min=0.75,              # fraction of FL: anterior profile from here
    toe_bin=1.0,                 # mm, bin width across the foot of the anterior profile
    toe_valley=1.5,              # mm, valley depth that separates two toe tips (spec v2.5)
    outline_s_min=0.70,          # fraction of FL: start of the outline that is compared
    outline_step=1.0,            # mm, resampling step of the outline
    resample=0.25,               # mm, resampling step of the outline before any measurement
    apex_t_max=0.12,             # fraction of FL: the toe apex (start of both chains) is the foremost outline point within this of the axis (the axis runs to the second toe tip)
    s_max=1.06,                  # fraction of FL: no foot outline lies farther forward (a chain that gets there has run onto the leg)
    leg_check_s_max=0.75,        # fraction of FL: behind this a chain must keep running backward and not turn outward steeper than leg_angle
    leg_angle=60.0,              # deg against -s
    leg_base=2.0,                # mm, arc length over which the direction of a chain is taken
    t_max=0.30,                  # fraction of FL: no foot outline lies farther from the axis
    leg_rise_back=1.5,           # mm, behind leg_check_s_max FL a chain may run forward again by at most this much (in the toe region it may: toe tips out of clefts)
    bulge_clear=3.0,             # mm, a bulge point (MTH1 / MTH5) this close to a chain end cut by the leg is not trusted (item occluded)
)


# -------------------------------------------------------------------------------------------------------------- outlines

def mask_outline(mask):
    """Largest outer contour of a binary mask, pixel coordinates (n, 2) of the pixel centres."""
    cs, _ = cv2.findContours((np.asarray(mask) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    return max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)


def _cut(uv, cam, z0):
    d = cam.rays(uv)
    c = cam.centre
    with np.errstate(divide='ignore', invalid='ignore'):
        lam = (z0 - c[2]) / d[:, 2]
    return c[None, :] + lam[:, None] * d, d, lam


def rectify_mask(uv, cam, z0, reach=1000.0):
    """Which pixels `rectify` keeps."""
    X, d, lam = _cut(uv, cam, z0)
    with np.errstate(invalid='ignore'):
        return (d[:, 2] < -1e-6) & (lam > 0) & (np.linalg.norm(X[:, :2] - cam.centre[None, :2], axis=1) <= reach)


def rectify(uv, cam, z0, reach=1000.0):
    """Pixels -> points (x, y) where their camera rays cut the plane z = z0 (`direct_measure.geometry.Camera`).  Rays that do not reach the plane in front of the camera, or
    reach it farther than `reach` mm from the camera footprint (the leg near the camera height), are dropped: the outline keeps the order of the remaining points."""
    X = _cut(uv, cam, z0)[0]
    return X[rectify_mask(uv, cam, z0, reach), :2]


def used_points(xy, pternion, axis, medial_sign, items, tol=0.5):
    """Which outline points (x, y) lie on the forefoot chains that `forefoot_items` used (`items['_arc']`, within tol mm)."""
    from scipy.spatial import cKDTree
    arc = items.get('_arc')
    if arc is None or not len(arc):
        return np.zeros(len(xy), bool)
    return cKDTree(np.asarray(arc)).query(to_frame(xy, pternion, axis, medial_sign))[0] <= tol


def ortho_outline(V, F, px=0.2, z_max=None):
    """Outline of the orthographic projection of a mesh onto the floor (mm, (n, 2)): every triangle rasterised at `px` mm."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    if z_max is not None:
        F = F[(V[F][:, :, 2] <= z_max).all(1)]
    lo = V[:, :2].min(0) - 5.0
    hi = V[:, :2].max(0) + 5.0
    size = np.ceil((hi - lo) / px).astype(int) + 1
    img = np.zeros((size[1], size[0]), np.uint8)
    shift = 4
    P = np.round((V[:, :2] - lo) / px * (1 << shift)).astype(np.int32)
    for f in F:
        cv2.fillConvexPoly(img, P[f], 255, lineType=cv2.LINE_8, shift=shift)
    return mask_outline(img) * px + lo


def to_frame(xy, pternion, axis, medial_sign):
    a = np.asarray(axis, float)[:2]
    a = a / np.linalg.norm(a)
    perp = np.array([-a[1], a[0]])
    d = np.asarray(xy, float) - np.asarray(pternion, float)[:2]
    return np.c_[d @ a, medial_sign * (d @ perp)]


def resample_closed(P, step):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] <= 0:
        return P
    u = np.arange(0.0, cum[-1], step)
    return np.c_[np.interp(u, cum, Q[:, 0]), np.interp(u, cum, Q[:, 1])]


def _walk(P, apex, step, L, p):
    """Indices of one chain of the closed outline P (s, t) from the toe apex in direction `step` back to s_min FL, and whether the leg cut it (see `forefoot_chains`)."""
    n = len(P)
    k = max(1, int(round(p['leg_base'] / p['resample'])))
    tan = np.tan(np.radians(p['leg_angle']))
    idx = [apex]
    i_min, s_run = apex, P[apex, 0]
    for m in range(1, n):
        i = (apex + step * m) % n
        s_i = P[i, 0]
        if s_i < p['s_min'] * L:
            return idx, False
        if s_i < s_run:
            s_run, i_min = s_i, len(idx)
        if s_i > p['s_max'] * L or abs(P[i, 1]) > p['t_max'] * L:
            return idx[:max(1, i_min - k)], True                   # back to where the chain last turned forward: the junction
        if s_run < p['leg_check_s_max'] * L and s_i - s_run > p['leg_rise_back']:
            return idx[:max(1, i_min - k)], True
        if s_i < p['leg_check_s_max'] * L and len(idx) > k:
            j = idx[-k]
            ds, dt = s_i - P[j, 0], P[i, 1] - P[j, 1]
            out_dt = dt if np.mean(P[idx, 1]) > P[apex, 1] else -dt
            if ds < 0 and out_dt > tan * (-ds):
                return idx[:max(1, len(idx) - 2 * k)], True
        idx.append(i)
    return idx, False


def forefoot_chains(P, L, p):
    """The forefoot part of the closed outline P (s, t): (arc, info).  Both chains start at the toe apex (the foremost point within apex_t_max FL of the axis) and run back to s_min FL,
    the medial one first; `arc` = the medial chain reversed + the lateral chain, i.e. ordered from the medial end round the front to the lateral end.  A chain stops early where the
    silhouette of the leg joins it (rays through the leg cut at z0 land far out on the floor): when it runs forward of s_max FL or farther than t_max FL from the axis (cut where it
    last turned forward), or, behind leg_check_s_max FL, when it runs forward again by more than leg_rise_back or turns outward steeper than leg_angle.  info: apex index in arc, how far back each chain reaches
    (fraction of FL) and whether the leg cut it."""
    near = (np.abs(P[:, 1]) <= p['apex_t_max'] * L) & (P[:, 0] <= p['s_max'] * L)
    if not near.any():
        return None, {}
    apex = int(np.flatnonzero(near)[np.argmax(P[near, 0])])
    a, a_cut = _walk(P, apex, +1, L, p)
    b, b_cut = _walk(P, apex, -1, L, p)
    look = max(1, int(round(10.0 / p['resample'])))
    ta = P[a[min(look, len(a) - 1)], 1]
    tb = P[b[min(look, len(b) - 1)], 1]
    (med, med_cut), (lat, lat_cut) = ((a, a_cut), (b, b_cut)) if ta >= tb else ((b, b_cut), (a, a_cut))
    arc = np.vstack([P[med[::-1]], P[lat[1:]]])
    return arc, dict(apex=len(med) - 1, med_reach=float(P[med[-1], 0] / L), lat_reach=float(P[lat[-1], 0] / L), med_cut=med_cut, lat_cut=lat_cut)


# -------------------------------------------------------------------------------------------------------------- items

def _notch_edge(arc, idx_range, window, L, angle_max=45.0, from_hi=False, min_len=12.0, max_lead=8.0):
    """The MTP notch edge: the convex hull of arc[lo:hi + 1] (`idx_range`: the part of one chain between its MTH bulge and the toe apex), walked from the bulge end towards the apex
    (`from_hi`: the bulge is at hi, the lateral chain); the first hull edge at least min_len mm long is the one that leaves the bulge for the toe (shorter edges run along the bulge).
    It counts when it runs within angle_max of the axis and its deepest outline point lies in `window` (fraction of FL).  Returns (i, j, depth, k_deep) with arc indices i < j, or None.
    The depth decides notch / no notch at the caller; toe clefts farther on are never reached."""
    lo, hi = idx_range
    if hi - lo < 3:
        return None
    hv = np.sort(ConvexHull(arc[lo:hi + 1]).vertices) + lo
    edges = list(zip(hv[:-1], hv[1:]))
    b = arc[hi] if from_hi else arc[lo]
    for i, j in (edges[::-1] if from_hi else edges):
        if np.linalg.norm(arc[j] - arc[i]) < min_len:
            continue
        back = arc[j] if from_hi else arc[i]
        if j - i < 2 or abs(back[0] - b[0]) > max_lead:                # the edge must leave from the bulge; a convex stretch in between = no notch
            return None
        a, b = arc[i], arc[j]
        e = (b - a) / np.linalg.norm(b - a)
        if abs(e[0]) < np.cos(np.radians(angle_max)):
            return None
        n = np.array([-e[1], e[0]])
        dist = np.abs((arc[i + 1:j] - a) @ n)
        k = int(np.argmax(dist))
        if not (window[0] * L <= arc[i + 1 + k, 0] <= window[1] * L):
            return None
        return (int(i), int(j), float(dist[k]), int(i + 1 + k))
    return None


def _chord_from_bulge(arc, idx_range, from_hi=False, length=15.0):
    """Without a notch: (bulge point, toe-side point) of the chord from the MTH bulge to the first convex-hull vertex of the chain towards the apex at least `length` mm away, i.e.
    the direction in which the convex outline leaves the bulge (it tends to the notch edge as a notch fades).  None if the chain is too short."""
    lo, hi = idx_range
    if hi - lo < 3:
        return None
    hv = np.sort(ConvexHull(arc[lo:hi + 1]).vertices) + lo
    b = hi if from_hi else lo
    for v in (hv[::-1] if from_hi else hv):
        if np.linalg.norm(arc[v] - arc[b]) >= length:
            return arc[b], arc[v]
    return None


def _angle(p_back, p_front, sign):
    """Angle (deg) of the line p_back -> p_front against the +s axis; `sign` +1: positive when it turns medially going forward, -1: laterally."""
    d = np.asarray(p_front, float) - np.asarray(p_back, float)
    return float(np.degrees(np.arctan2(sign * d[1], d[0])))


def _medial_tangent(arc, apex, B, window, L):
    """phi (deg): direction of the supporting line from the medial chain points in `window` to the bulge point B, against +s, positive turning medially going forward."""
    seg = arc[:apex + 1]
    seg = seg[(seg[:, 0] >= window[0] * L) & (seg[:, 0] <= window[1] * L) & (seg[:, 0] < B[0] - 5.0)]
    if len(seg) < 3:
        return float('nan')
    phi = np.degrees(np.arctan2(B[1] - seg[:, 1], B[0] - seg[:, 0]))
    return float(phi.min())


def toe_peaks(arc, L, p):
    """Toe tips on the anterior profile: (t, s) of the peaks kept after merging those separated by a valley shallower than `toe_valley`, ordered from medial to lateral."""
    A = arc[arc[:, 0] >= p['toe_s_min'] * L]
    if len(A) < 10:
        return []
    b = np.floor(A[:, 1] / p['toe_bin']).astype(int)
    bins = np.arange(b.min(), b.max() + 1)
    prof = np.full(len(bins), np.nan)
    for i, v in enumerate(bins):
        sel = b == v
        if sel.any():
            prof[i] = A[sel, 0].max()
    ok = np.isfinite(prof)
    prof = np.interp(np.arange(len(bins)), np.flatnonzero(ok), prof[ok])
    sm = np.convolve(np.r_[prof[0], prof, prof[-1]], np.ones(3) / 3.0, mode='valid')
    peaks = [i for i in range(len(sm)) if (i == 0 or sm[i] >= sm[i - 1]) and (i == len(sm) - 1 or sm[i] > sm[i + 1])]
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for k in range(len(peaks) - 1):
            i, j = peaks[k], peaks[k + 1]
            valley = sm[i:j + 1].min()
            if min(sm[i], sm[j]) - valley < p['toe_valley']:
                peaks.pop(k + 1 if sm[j] < sm[i] else k)
                changed = True
                break
    t = (bins + 0.5) * p['toe_bin']
    out = [(float(t[i]), float(sm[i])) for i in peaks]
    return sorted(out, key=lambda x: -x[0])


def chain_widths(arc, s_values):
    """Width of the arc at each s: the span between the outermost crossings of the line s = const (toe clefts give inner crossings that are ignored)."""
    out = []
    for s in s_values:
        ts = _crossings(arc, s)
        out.append(float(max(ts) - min(ts)) if len(ts) >= 2 else float('nan'))
    return out


def _crossings(chain, s):
    a, b = chain[:-1], chain[1:]
    sel = ((a[:, 0] - s) * (b[:, 0] - s) <= 0) & (a[:, 0] != b[:, 0])
    a, b = a[sel], b[sel]
    return list(a[:, 1] + (s - a[:, 0]) / (b[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def outline_polyline(arc, L, p):
    A = arc[arc[:, 0] >= p['outline_s_min'] * L]
    if len(A) < 2:
        return np.zeros((0, 2))
    seg = np.linalg.norm(np.diff(A, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    u = np.arange(0.0, cum[-1] + 1e-9, p['outline_step'])
    return np.c_[np.interp(u, cum, A[:, 0]), np.interp(u, cum, A[:, 1])]


def forefoot_items(outline_xy, pternion, axis, FL, medial_sign, params=None, heel_outline=False):
    """All items of one outline (closed, (n, 2) in mm on the floor plane).  heel_outline: the outline includes a visible heel (orthographic scan reference): HVm is also given with the
    medial tangent of the original definition (heel window), `HVm_heel`."""
    p = dict(DEFAULTS, **(params or {}))
    L = float(FL)
    flags = []
    P = resample_closed(to_frame(outline_xy, pternion, axis, medial_sign), p['resample'])
    arc, info = forefoot_chains(P, L, p)
    nan = float('nan')
    out = dict(HVa=nan, HVm=nan, QVa=nan, D12=nan, W80=nan, W90=nan, flags=flags, outline=[])
    if arc is None or len(arc) < 50:
        flags.append('forefoot_outline_missing')
        return out
    apex = info['apex']
    out['_arc'] = arc
    med_reach, lat_reach = info['med_reach'], info['lat_reach']
    out['chain_reach'] = dict(medial=med_reach, lateral=lat_reach)
    if info['med_cut']:
        flags.append('leg_joins_medial')
    if info['lat_cut']:
        flags.append('leg_joins_lateral')
    clear = int(round(p['bulge_clear'] / p['resample']))
    occluded = set()

    def bulge(lo, hi, window, sign, cut_end):
        """Arc index of the MTH bulge: the most medial (sign +1) / lateral (-1) point of arc[lo:hi + 1] within `window`; None if there is none or it sits at a chain end the leg cut."""
        k = np.arange(lo, hi + 1)
        k = k[(arc[k, 0] >= window[0] * L) & (arc[k, 0] <= window[1] * L)]
        if not len(k):
            return None, True
        t = np.convolve(sign * arc[k, 1], np.ones(9) / 9.0, mode='same')        # 2 mm smoothing at 0.25 mm steps
        peaks = [m for m in range(4, len(k) - 4) if t[m] >= t[m - 1] and t[m] >= t[m + 1]]
        b = int(k[max(peaks, key=lambda m: t[m])]) if peaks else int(k[np.argmax(sign * arc[k, 1])])      # an interior bulge; the window end only without one (the arch can stand out more)
        return b, abs(b - cut_end) <= clear and cut_end in (0, len(arc) - 1)

    # hallux: medial chain arc[0 .. apex]; the notch edge lies between the MTH1 bulge and the apex
    b1, bad = bulge(0, apex, p['mth1_window'], +1, 0 if info['med_cut'] else -1)
    B = None
    e = _notch_edge(arc, (b1, apex), p['hv_window'], L, p['edge_angle_max']) if b1 is not None else None
    if e is not None:
        B, T = arc[e[0]], arc[e[1]]
        out['HVa'] = _angle(B, T, -1)
        out['hv_notch'] = dict(depth=e[2], s_mth=float(B[0] / L), s_toe=float(T[0] / L))
        if e[2] < p['notch_min']:
            flags.append('hv_no_notch')
    else:
        flags.append('hv_no_notch')
        ch = _chord_from_bulge(arc, (b1, apex)) if b1 is not None else None
        if ch is not None:
            B = ch[0]
            out['HVa'] = _angle(ch[0], ch[1], -1)
    if bad:
        occluded.update(('HVa', 'HVm'))
    if B is not None:
        phi = _medial_tangent(arc, apex, B, p['hvm_window'], L)
        out['HVm'] = out['HVa'] + phi
        out['medial_tangent_deg'] = phi
        if heel_outline:
            Pm = P[(P[:, 1] > 0)]
            heel = Pm[(Pm[:, 0] >= p['heel_window'][0] * L) & (Pm[:, 0] <= p['heel_window'][1] * L)]
            if len(heel) >= 3:
                phi_h = float(np.degrees(np.arctan2(B[1] - heel[:, 1], B[0] - heel[:, 0])).min())
                out['HVm_heel'] = out['HVa'] + phi_h
    if med_reach > p['hvm_window'][0] + 0.05 + 1e-9:
        occluded.add('HVm')
    # little toe: lateral chain arc[apex ..]; the notch edge lies between the apex and the MTH5 bulge
    b5, bad = bulge(apex, len(arc) - 1, p['mth5_window'], -1, len(arc) - 1 if info['lat_cut'] else -1)
    e = _notch_edge(arc, (apex, b5), p['qv_window'], L, p['edge_angle_max'], from_hi=True) if b5 is not None else None
    if e is not None:
        out['QVa'] = _angle(arc[e[1]], arc[e[0]], +1)          # the lateral chain runs front -> back: arc[e[1]] is the MTH end, arc[e[0]] the toe end
        out['qv_notch'] = dict(depth=e[2], s_mth=float(arc[e[1], 0] / L), s_toe=float(arc[e[0], 0] / L))
        if e[2] < p['notch_min']:
            flags.append('qv_no_notch')
    else:
        flags.append('qv_no_notch')
        ch = _chord_from_bulge(arc, (apex, b5), from_hi=True) if b5 is not None else None
        if ch is not None:
            out['QVa'] = _angle(ch[0], ch[1], +1)
    if bad:
        occluded.add('QVa')
    # toe type
    pk = toe_peaks(arc, L, p)
    out['toe_peaks'] = [dict(t=t, s=s) for t, s in pk]
    if len(pk) >= 2:
        out['D12'] = pk[0][1] - pk[1][1]
    else:
        flags.append('toe_peaks_missing')
    out['toe_type'] = None if not np.isfinite(out['D12']) else ('egyptian' if out['D12'] > 2.0 else ('greek' if out['D12'] < -2.0 else 'square'))
    out['W80'], out['W90'] = chain_widths(arc, (0.80 * L, 0.90 * L))
    # items whose part of the outline the leg hides: a bulge at a cut chain end, the medial tangent window, a width station behind a cut
    for k, s_need in (('W80', 0.80), ('W90', 0.90), ('D12', p['toe_s_min'])):
        if max(med_reach, lat_reach) > s_need + 1e-9:
            occluded.add(k)
    for k in ('HVa', 'HVm', 'QVa', 'D12', 'W80', 'W90'):
        if k in occluded:
            out[k] = nan
            flags.append(f'{k}_leg_occluded')
    if 'D12' in occluded:
        out['toe_type'] = None
    out['outline'] = np.round(outline_polyline(arc, L, p), 3).tolist()
    if max(med_reach, lat_reach) > p['outline_s_min'] + 1e-9:
        flags.append('outline_leg_occluded')
    return out


def outline_distance(A, B):
    """Symmetric RMS of the point-to-polyline distances between two outline polylines (s, t), mm."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if len(A) < 2 or len(B) < 2:
        return float('nan')

    def d(P, Q):
        a, b = Q[:-1], Q[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        out = np.empty(len(P))
        for i, x in enumerate(P):
            u = np.clip(((x - a) * ab).sum(1) / L2, 0.0, 1.0)
            out[i] = np.sqrt((((a + u[:, None] * ab) - x) ** 2).sum(1)).min()
        return out
    e = np.r_[d(A, B), d(B, A)]
    return float(np.sqrt(np.mean(e ** 2)))
