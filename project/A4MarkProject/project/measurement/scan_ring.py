"""A7 without registration to S1 (the relaxed scan rules of 2026-10-18): the blue-light scans of the trial carry no colour and no markers, and the paper bows by about +-2 mm, so the global largest
plane is not the ground under the foot and the S1 blocks cannot be found.  What the sizes need (`measure_foot`) is the ground at z = 0 under the foot, millimetres, and a cleaned piece that is one foot;
the foot axis, the heel and the medial side it finds by itself.

    ground_frame(V, F)               the ground plane fitted only in a ring 3 to 5 cm round the foot (the bowed paper far from the foot does not count) -> scan in a frame with z = 0 there
    clean_scan_ring(V, F)            ground faces out, then the largest piece that stands on the ground (no strip of S1 is needed); two feet merged by remnants of the ground are split by a larger band
    align_footprint(fp, Vc, Fc, m0)  the ink print (S1 coordinates, from the footprint photo) put on the foot by a 2D rigid fit of the print to the low rim of the open scan, both end-for-end tried; None
                                     (-> the z_arch fallback of 6.2a) when the fit is poor or ambiguous
    paper_check(V, F)                the flat ground against A4: its outer frame (a guard against unit errors) and the paper rectangle from four robust line fits (side lengths, corner angles, sides found, residual)
    process_scan_ring(path, side, ...)   one scan -> dict like `scan_reference.process_scan`

The S1 route (colour / markers) stays as it was in `scan_reference.process_scan` and is selected with mode = 's1'.  Everything here works in the frame of the scan with the ground at z = 0; the frame is
turned about the vertical axis by an arbitrary angle (nothing in the measurement depends on it).  `process_scan_ring` also returns the 2D rigid motion that takes the scan frame to the S1 frame of the ink
print (`s1_from_ink`), the frame the photo cameras live in; its accuracy is that of the print (the foot stepped on the paper once more), see the report on the registration of the edge-bias scan.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from .foot_measure import measure_foot
from .ink_section import INK_DEFAULTS, contact_zone_points, register_footprint, remove_ground, rim_points
from .open_section import hull_area
from .scan_floor import rotation_to_z
from .scan_io import read_textured_obj
from .scan_register import face_geometry, fit_ground_plane, to_plane_frame

RING_MM = (30.0, 50.0)                     # distance of the ground faces used for the plane from the foot (convex hull of the foot below FOOT_Z), 3 to 5 cm
RING_WIDE_MM = (20.0, 70.0)                # second try when the first ring holds too few faces
FOOT_Z = 30.0                              # the foot part below this height gives the outline the ring is measured from
TALL_MM = 40.0                             # a piece that reaches this height stands on the ground (foot with the leg)
MIN_EXTENT_MM = 120.0
TOL_FIRST = 4.0                            # mm round the first plane: up-facing faces within it are ground (the paper bows by about 2 mm)
GROUND_TOLS = (1.5, 2.5, 3.5, 5.0)         # bands of the ground removal after the ring plane; a larger one when two feet are still joined
TWO_FEET_MM = 380.0                        # span of a piece between 5 and 60 mm height above which it is taken for two feet
A4_MM = (210.0, 297.0)
SHEET = dict(cell_min_mm=1.0, inlier_mm=1.5, bin_mm=0.5, tangent_deg=15.0, tangent_step=6, min_support_mm=80.0, gap_mm=6.0, band_mm=15.0, min_width_mm=100.0, max_turn_deg=10.0, iters=8, a4_tol_mm=3.0, max_resid_mm=1.0, min_edges=3, corner_tol_deg=1.0)      # the paper rectangle
SCENE_MM = (150.0, 3000.0)                 # extent of the scan (largest side of its bounding box) that can be millimetres
ALIGN = dict(accept_rms_mm=1.5, accept_c_mm=3.0, flip_margin_mm=0.5, flip_ratio=1.5, end_width_ratio=1.12, end_frac=0.3, flip_tol_mm=0.3, cond_shift_mm=4.0, cond_deg=3.0, cond_rise_mm=0.05, min_rim_span=0.5, box_mm=40.0, box_deg=25.0, iters=100, rim_zmax=4.0, search_mm=40.0, search_step_mm=4.0, search_deg=10.0, search_step_deg=5.0, n_starts=3)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- pieces

def _pieces(V, F):
    """Connected pieces of the faces F: (used vertices, label per used vertex, number, per-piece stats).  Stats: n_vertices, zmax, n_low (vertices below TALL_MM), extent (largest side of the xy box)."""
    used = np.unique(F)
    idx = -np.ones(len(V), int)
    idx[used] = np.arange(len(used))
    a, b, c = idx[F[:, 0]], idx[F[:, 1]], idx[F[:, 2]]
    n, lab = connected_components(coo_matrix((np.ones(3 * len(F)), (np.r_[a, b, c], np.r_[b, c, a])), shape=(len(used), len(used))), directed=False)
    P = V[used]
    zmax = np.full(n, -np.inf)
    np.maximum.at(zmax, lab, P[:, 2])
    lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    np.minimum.at(lo, lab, P[:, :2])
    np.maximum.at(hi, lab, P[:, :2])
    stats = dict(n_vertices=np.bincount(lab, minlength=n), zmax=zmax, n_low=np.bincount(lab[P[:, 2] < TALL_MM], minlength=n), extent=(hi - lo).max(1))
    return used, lab, n, stats


def _tall(stats, n):
    return [k for k in range(n) if stats['zmax'][k] >= TALL_MM and stats['extent'][k] >= MIN_EXTENT_MM]


def _dist_to_hull(points_xy, hull_xy, cell=1.0, reach=150.0):
    """Distance (mm) of points to the convex hull of hull_xy (0 inside), by a distance transform on a grid of `cell` mm; `reach` where the point is off the grid."""
    hull = hull_xy[ConvexHull(hull_xy).vertices]
    lo = hull.min(0) - reach
    hi = hull.max(0) + reach
    W, H = int(np.ceil((hi[0] - lo[0]) / cell)) + 1, int(np.ceil((hi[1] - lo[1]) / cell)) + 1
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round((hull - lo) / cell).astype(np.int32)], 1)
    d = ndi.distance_transform_edt(m == 0) * cell
    ij = np.round((np.asarray(points_xy, float) - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
    out = np.full(len(ij), reach)
    out[ok] = d[ij[ok, 1], ij[ok, 0]]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------- ground plane in a ring round the foot

def _fit_plane_trimmed(c, w, iters=6, k=3.0, floor=0.15):
    """z = a x + b y + c0 through the points c (n, 3) with weights w: least squares, then trimmed at k robust SD (at least `floor` mm) a few times.  Returns (a, b, c0, centre xy, residuals, keep)."""
    cen = np.average(c[:, :2], axis=0, weights=w)
    A = np.c_[c[:, 0] - cen[0], c[:, 1] - cen[1], np.ones(len(c))]
    keep = np.ones(len(c), bool)
    sol = np.zeros(3)
    for _ in range(iters):
        sw = np.sqrt(w[keep])[:, None]
        sol = np.linalg.lstsq(A[keep] * sw, c[keep, 2] * sw[:, 0], rcond=None)[0]
        res = c[:, 2] - A @ sol
        s = max(1.4826 * float(np.median(np.abs(res[keep]))), floor)
        new = np.abs(res) <= k * s
        if (new == keep).all():
            break
        keep = new
    return sol[0], sol[1], sol[2], cen, res, keep


def ground_frame(V, F, ring=RING_MM, tol0=TOL_FIRST, min_faces=200, seed=0):
    """The scan in a frame whose z = 0 is the ground plane fitted in the ring `ring` (mm from the foot) only.

    1. the largest plane of the scan gives a first frame (good to the bow of the paper); up-facing faces within tol0 of it are ground; the rest falls apart into pieces, the tallest one with the most
       vertices below 40 mm is the measured foot (the other foot is a second piece);
    2. the ground faces whose distance from the convex hull of the foot (below FOOT_Z) is within `ring`, and more than 25 mm from any other tall piece, are the ring; a plane z = a x + b y + c is fitted
       to their centroids (area weights, trimmed);
    3. the frame is turned and moved so that this plane is z = 0, z up.
    Returns dict(ok, V (the scan in the new frame), info).  info: ring (mm), ring_faces, ring_area_mm2, ring_rms_mm, tilt_deg (ring plane against the first plane), offset_at_foot_mm (the first plane
    against the ring plane at the foot: what the bow would have cost), first_plane (rms), n_pieces, foot_vertices_low, other_tall (number of other tall pieces), flags."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    flags = []
    plane0 = fit_ground_plane(V, F, seed=seed)
    Vp, R0 = to_plane_frame(V, plane0)
    c, n, a = face_geometry(Vp, F)
    g0 = (n[:, 2] >= 0.9) & (np.abs(c[:, 2]) <= tol0)
    used, lab, npc, st = _pieces(Vp, F[~g0])
    tall = _tall(st, npc)
    info = dict(first_plane=dict(rms_mm=plane0['rms'], n_faces=plane0['n_faces']), n_pieces=int(npc), flags=flags)
    if not tall:
        return dict(ok=False, V=None, info=dict(info, reason='no piece of the scan stands on the ground (no foot found)'))
    k = max(tall, key=lambda j: st['n_low'][j])
    P = Vp[used]

    def hull_of(j):
        q = P[(lab == j) & (P[:, 2] <= FOOT_Z)][:, :2]
        return q if len(q) >= 10 else P[lab == j][:, :2]
    foot_xy = hull_of(k)
    others = [hull_of(j) for j in tall if j != k and st['n_vertices'][j] >= 1000]
    info.update(foot_vertices_low=int(st['n_low'][k]), other_tall=len(others))
    cg, ag = c[g0], a[g0]
    d_foot = _dist_to_hull(cg[:, :2], foot_xy)
    d_other = np.min([_dist_to_hull(cg[:, :2], o) for o in others], axis=0) if others else np.full(len(cg), np.inf)
    use_ring = None
    for rg in (ring, RING_WIDE_MM):
        sel = (d_foot >= rg[0]) & (d_foot <= rg[1]) & (d_other > 25.0)
        if sel.sum() >= min_faces:
            use_ring = (rg, sel)
            break
        flags.append(f'ring_{rg[0]:.0f}_{rg[1]:.0f}_too_few_faces')
    foot_c = foot_xy.mean(0)
    if use_ring is None:
        flags.append('ring_plane_unavailable_first_plane_used')
        Vn = Vp
        info.update(ring=None, ring_faces=0, tilt_deg=0.0, offset_at_foot_mm=0.0)
    else:
        rg, sel = use_ring
        aa, bb, cc, cen, res, keep = _fit_plane_trimmed(cg[sel], ag[sel])
        nn = np.array([-aa, -bb, 1.0])
        nn /= np.linalg.norm(nn)
        z_at = aa * (foot_c[0] - cen[0]) + bb * (foot_c[1] - cen[1]) + cc
        R1 = rotation_to_z(nn)
        Vn = (Vp - np.array([foot_c[0], foot_c[1], z_at])) @ R1.T
        info.update(ring=list(rg), ring_faces=int(keep.sum()), ring_faces_selected=int(sel.sum()), ring_area_mm2=float(ag[sel][keep].sum()), ring_rms_mm=float(np.sqrt(np.mean(res[keep] ** 2))),
                    tilt_deg=float(np.degrees(np.arccos(np.clip(nn[2], -1, 1)))), offset_at_foot_mm=float(z_at))
        if info['ring_rms_mm'] > 0.8:
            flags.append('ring_plane_rms_gt_0.8mm')
        if abs(z_at) > 2.0:
            flags.append('first_plane_off_by_gt_2mm_at_foot')
    return dict(ok=True, V=Vn, info=info)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- cleaning

def clean_scan_ring(V, F, tols=GROUND_TOLS, up_cos=0.9):
    """Ground faces out (up-facing, every vertex below the band), then the largest piece that stands on the ground: reaches 40 mm, spans at least 120 mm, most vertices below 40 mm.  The band grows from
    `tols[0]` while that piece spans more than TWO_FEET_MM between 5 and 60 mm height (the two feet joined by a remnant of the bowed paper).  Returns (Vc, Fc, info); info flags
    `foot_choice_ambiguous` (the next piece has more than 60 % of the vertices), `two_feet_merged` (no band split them)."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    for ti, tol in enumerate(tols):
        F1 = remove_ground(V, F, 0.0, tol, up_cos)
        used, lab, n, st = _pieces(V, F1)
        cand = _tall(st, n)
        if not cand:
            continue
        cand.sort(key=lambda j: -st['n_low'][j])
        k = cand[0]
        P = V[used]
        mid = P[(lab == k) & (P[:, 2] >= 5.0) & (P[:, 2] <= 60.0)][:, :2]
        span = float(np.ptp(mid, axis=0).max()) if len(mid) else 0.0
        two = span > TWO_FEET_MM
        if two and ti < len(tols) - 1:
            continue
        keep = lab[np.searchsorted(used, F1[:, 0])] == k
        Fk = F1[keep]
        used_k = np.unique(Fk)
        remap = -np.ones(len(V), int)
        remap[used_k] = np.arange(len(used_k))
        Vc, Fc = V[used_k], remap[Fk]
        low = (np.abs(Vc[Fc][:, :, 2]).max(1) < 1.0) & (face_geometry(Vc, Fc)[1][:, 2] >= 0.5)        # flat-ish faces lying on the ground that the band did not take
        flags = []
        second = st['n_low'][cand[1]] / st['n_low'][k] if len(cand) > 1 else 0.0
        if second > 0.6:
            flags.append('foot_choice_ambiguous')
        if two:
            flags.append('two_feet_merged')
        return Vc, Fc, dict(ok=True, ground_band_mm=float(tol), n_pieces=int(n), n_vertices=int(len(Vc)), span_mm=span, second_piece_ratio=float(second), floor_remnant_faces=int(low.sum()),
                            faces_removed_ground=int(len(F) - len(F1)), flags=flags)
    return None, None, dict(ok=False, reason='no piece of the scan stands on the ground (no piece reaches 40 mm and spans 120 mm)')


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the ink print on the foot

def _ink_axis(fp):
    r, c = np.nonzero(fp.mask)
    P = np.c_[fp.x0 + c * fp.res, fp.y0 + r * fp.res]
    cen = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - cen).T))
    return cen, v[:, 1]


def _rot(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def print_wide_end(fp, frac=ALIGN['end_frac']):
    """Which end of the print is the forefoot: the end third that is wider.  Returns (direction of the principal axis pointing to the wider end, width ratio wide / narrow).  The ratio is near 1 for a print that
    does not tell the ends apart (then the fit has to)."""
    r, c = np.nonzero(fp.mask)
    P = np.c_[fp.x0 + c * fp.res, fp.y0 + r * fp.res]
    cen, a = _ink_axis(fp)
    along = (P - cen) @ a
    across = (P - cen) @ np.array([-a[1], a[0]])
    lo, hi = along.min(), along.max()
    L = hi - lo

    def width(sel):
        # mean extent across the axis per slice of 2 mm (several islands in one slice: the extent of all, toes of a print are separate marks)
        k = np.floor((along[sel] - lo) / 2.0).astype(int)
        w = []
        for j in np.unique(k):
            q = across[sel][k == j]
            w.append(q.max() - q.min())
        return float(np.mean(w)) if w else 0.0
    w_hi = width(along >= hi - frac * L)
    w_lo = width(along <= lo + frac * L)
    if w_hi <= 0 or w_lo <= 0:
        return a, 1.0
    return (a, w_hi / w_lo) if w_hi >= w_lo else (-a, w_lo / w_hi)


def _grid_starts(fp, pts, c_scan, c_ink, ang, p):
    """Coarse search for the start of the fit: the motion p -> R(phi)(p - c_scan) + c_ink + d, phi = ang + dphi, on a grid of shifts d (search_mm, search_step_mm) and turns dphi (search_deg,
    search_step_deg); the cost is the trimmed rms of the signed distances of the contact-zone rim points `pts` to the print grown by the robust offset c (as `register_footprint` has it).  The ink
    centroid is not the centroid of the rim (the print may lack the toes or the arch), so the centroids alone give a start that can be 30 mm off.  Returns up to `n_starts` (R, t, cost) that
    do not lie close to each other, best first."""
    s_mm, g = p['search_mm'], p['search_step_mm']
    d = np.arange(-s_mm, s_mm + 0.5 * g, g)
    gx, gy = np.meshgrid(d, d)
    shifts = np.c_[gx.ravel(), gy.ravel()]
    dphis = np.radians(np.arange(-p['search_deg'], p['search_deg'] + 0.5 * p['search_step_deg'], p['search_step_deg']))
    c_max = INK_DEFAULTS['icp_c_max']
    cand = []
    for dphi in dphis:
        R = _rot(ang + dphi)
        t0 = c_ink - R @ c_scan
        for dsh in shifts:
            sd = np.minimum(fp.with_transform(R, t0 + dsh).signed_distance(pts), 60.0)
            e = sd - np.clip(np.median(sd), 0.0, c_max)
            a = np.sort(np.abs(e))[: int(0.8 * len(e))]
            cand.append((float(np.sqrt(np.mean(a ** 2))), ang + dphi, dsh))
    cand.sort(key=lambda x: x[0])
    out = []
    for cost, ph, dsh in cand:
        if all(np.linalg.norm(dsh - o[2]) > 1.5 * g or abs(ph - o[1]) > np.radians(1.5 * p['search_step_deg']) for o in out):
            R = _rot(ph)
            out.append((cost, ph, dsh, R, c_ink - R @ c_scan + dsh))
        if len(out) >= p['n_starts']:
            break
    return [(o[3], o[4], o[0]) for o in out]


def _trimmed_cost(fp, pts):
    sd = np.minimum(fp.signed_distance(pts), 60.0)
    e = sd - np.clip(np.median(sd), 0.0, INK_DEFAULTS['icp_c_max'])
    a = np.sort(np.abs(e))[: int(0.8 * len(e))]
    return float(np.sqrt(np.mean(a ** 2)))


def alignment_conditioning(fp, pts, axis, p):
    """Is the fit a minimum: the rise of the trimmed rms of the contact-zone rim points `pts` against the print `fp` (carrying the fitted motion) when the print is moved by `cond_shift_mm` along and across the
    foot axis and turned by `cond_deg` about the centroid of `pts`; for each of the three the smaller rise of the two signs.  A negative rise means the fit stopped short of a better one.  The rise is a
    check, not a precision: the position along the foot is determined to a few mm at best (the outline is flat there), see the report.  Returns dict(along, across, turn) (mm)."""
    ax = np.asarray(axis, float)
    perp = np.array([-ax[1], ax[0]])
    cen = pts.mean(0)
    R0, t0 = fp.R, fp.t
    base = _trimmed_cost(fp, pts)
    out = {}
    for name, kind, v in (('along', 'shift', ax), ('across', 'shift', perp), ('turn', 'turn', None)):
        rises = []
        for sg in (-1.0, 1.0):
            if kind == 'shift':
                R, t = R0, t0 + sg * p['cond_shift_mm'] * (R0 @ v)
            else:
                Rz = _rot(sg * np.radians(p['cond_deg']))
                R = Rz @ R0
                t = (R0 @ cen + t0) - R @ cen                                           # the turn is about the image of `cen`
            rises.append(_trimmed_cost(fp.with_transform(R, t), pts) - base)
        out[name] = float(min(rises))
    return out


def align_footprint(fp, Vc, Fc, m0, params=None):
    """The ink print `fp` (a `Footprint` in its own frame, e.g. S1) on the cleaned open scan: the 2D rigid motion scan -> print frame.  Start: the principal axis of the print against the foot axis of the
    first measurement `m0` (`measure_scan` result without print), the wider end of the print taken as the forefoot (`print_wide_end`; the reverse is fitted too, as a check), then a coarse grid search of shift and turn on the contact-zone
    rim points (`_grid_starts`); the best few starts of each way round are refined by `register_footprint` (signed distance of the rim in the contact zones to the print grown by a free offset, trimmed
    Huber), the trust box wide open.  The shape-given way round is taken when its rms is at most `accept_rms_mm`, its offset at most `accept_c_mm`, and the reverse is not better by more than `flip_tol_mm`; a print whose ends are not told apart
    by width (ratio < `end_width_ratio`) has to be told by the fit: the better way round when the other is worse by `flip_margin_mm` and by the factor `flip_ratio`.
    Returns (footprint with the motion, info); the footprint is None when the fit is not accepted (the caller falls back to the z_arch rule).  info: accepted, reason, rms_mm, c_mm, n, n_all, flip_rms_mm,
    flipped, theta_deg, shift_mm (of the fitted motion against the centroid start)."""
    p = dict(ALIGN, **(params or {}))
    raw = m0['raw']
    ax = np.asarray(raw['axis']['direction'], float)
    s0 = float(np.asarray(raw['landmarks']['pternion'], float)[:2] @ ax)
    FL, ms = float(raw['FL']), int(raw['medial_sign'])
    rim = rim_points(Vc, Fc, zmax=p['rim_zmax'])
    info = dict(accepted=False, rim_points=int(len(rim)), params=p)
    if len(rim) < 50 or hull_area(rim) < 400.0:
        info['reason'] = f'the scan has no low rim to fit the print to ({len(rim)} points)'
        return None, info
    hull = rim[ConvexHull(rim).vertices]
    c_scan = hull.mean(0)
    c_ink, a_ink = _ink_axis(fp)
    a_wide, ratio = print_wide_end(fp, p['end_frac'])
    th = float(np.arctan2(a_wide[1], a_wide[0]) - np.arctan2(ax[1], ax[0]))                    # the foot axis points heel -> toe; the print's wide end is its forefoot
    info['end_width_ratio'] = float(ratio)
    ip = dict(icp_box_mm=p['box_mm'], icp_box_deg=p['box_deg'], icp_iters=p['iters'])
    zone = contact_zone_points(rim, ax, s0, FL, ms, ip)
    if len(zone) < 10:
        info['reason'] = 'the rim has too few points in the contact zones'
        return None, info
    u_zone = (zone @ ax - s0) / FL
    info['rim_span'] = float(np.ptp(u_zone))
    if info['rim_span'] < p['min_rim_span']:
        info['reason'] = f"the low rim covers only {info['rim_span']:.2f} of the foot length (limit {p['min_rim_span']}): the print would slide along the foot"
        return None, info
    cands = []
    for flip, ang in ((0, th), (1, th + np.pi)):
        best = None
        for R, t, _ in _grid_starts(fp, zone, c_scan, c_ink, ang, p):
            f1, r = register_footprint(fp.with_transform(R, t), rim, ax, s0, FL, ms, ip)
            if np.isfinite(r['rms']) and (best is None or r['rms'] < best['rms']):
                best = dict(flip=flip, fp=f1, rms=r['rms'], c=r['c'], n=r['n'], n_all=r['n_all'])
        if best is not None:
            cands.append(best)
    if not cands:
        info['reason'] = 'the rim has too few points in the contact zones'
        return None, info
    by_flip = {c['flip']: c for c in cands}
    shaped = ratio >= p['end_width_ratio'] and 0 in by_flip                                    # the print itself says which end is the forefoot: that way round is the one to take
    if shaped:
        best = by_flip[0]
        alt = by_flip[1]['rms'] if 1 in by_flip else float('inf')
    else:
        cands.sort(key=lambda c: c['rms'])
        best = cands[0]
        alt = cands[1]['rms'] if len(cands) > 1 else float('inf')
    R, t = best['fp'].R, best['fp'].t
    info.update(rms_mm=float(best['rms']), c_mm=float(best['c']), n=int(best['n']), n_all=int(best['n_all']), flip_rms_mm=float(alt), flipped=bool(best['flip']), orientation='print_shape' if shaped else 'fit',
                theta_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), shift_mm=float(np.linalg.norm(R @ c_scan + t - c_ink)))
    if best['rms'] > p['accept_rms_mm']:
        info['reason'] = f"the print does not fit the rim: rms {best['rms']:.2f} mm above {p['accept_rms_mm']} mm"
    elif best['c'] > p['accept_c_mm']:
        info['reason'] = f"the rim lies {best['c']:.1f} mm outside the print (limit {p['accept_c_mm']} mm)"
    elif shaped and alt < best['rms'] - p['flip_tol_mm']:
        info['reason'] = f"the fit prefers the print the other way round (rms {alt:.2f} against {best['rms']:.2f} mm) although its wide end is the forefoot"
    elif not shaped and (alt - best['rms'] < p['flip_margin_mm'] or alt < p['flip_ratio'] * best['rms']):
        info['reason'] = f"the print fits both ways round (rms {best['rms']:.2f} and {alt:.2f} mm): heel and toe cannot be told apart"
    if 'reason' not in info:
        info['conditioning'] = alignment_conditioning(best['fp'], zone, ax, p)
        weak = {k: v for k, v in info['conditioning'].items() if v < p['cond_rise_mm']}
        if weak:
            info['reason'] = 'the fit stopped short of a minimum (the rms rises by only ' + ', '.join(f'{v:.2f} mm {k}' for k, v in weak.items()) + f' under a move of {p["cond_shift_mm"]:g} mm / {p["cond_deg"]:g} deg; limit {p["cond_rise_mm"]} mm)'
    if 'reason' in info:
        return None, info
    info['accepted'] = True
    return best['fp'], info


def footprint_inside_check(fp, Vc, tol=3.0):
    """The aligned print must lie inside the convex hull of the foot seen from above (`scan_reference.footprint_scan_check`, with the scan taken to the print's raster frame through the fitted motion)."""
    from .scan_reference import footprint_scan_check
    q = np.asarray(Vc, float).copy()
    q[:, :2] = q[:, :2] @ fp.R.T + fp.t
    return footprint_scan_check(fp, q, tol)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- outer frame of the paper

def _flat_ground_contour(V, F, tol, cell_min):
    """Outline of the flat ground (up-facing faces within `tol` of z = 0): the faces are rasterised on a grid of max(cell_min, 2 x median edge) mm, closed, the holes (the feet) filled, and the outline of the
    largest piece returned in mm with the cell and the smallest enclosing rectangle (short, long).  None when there is too little flat ground."""
    c, n, a = face_geometry(V, F)
    g = (n[:, 2] >= 0.95) & (np.abs(c[:, 2]) <= tol)
    if g.sum() < 100:
        return None, 'too few flat ground faces'
    xy = V[np.unique(F[g])][:, :2]                                                         # vertices, not face centres: those sit inside the border of the mesh by a third of an edge
    edge = float(np.median(np.linalg.norm(V[F[g][:, 1]] - V[F[g][:, 0]], axis=1)))
    cell = float(max(cell_min, 2.0 * edge))
    lo = xy.min(0) - 2 * cell
    ij = np.floor((xy - lo) / cell).astype(int)
    m = np.zeros((ij[:, 1].max() + 3, ij[:, 0].max() + 3), bool)
    m[ij[:, 1], ij[:, 0]] = True
    m = ndi.binary_fill_holes(ndi.binary_closing(m, structure=np.ones((3, 3), bool), iterations=2))
    lab, nl = ndi.label(m)
    if nl == 0:
        return None, 'no ground region'
    big = 1 + int(np.argmax(ndi.sum(m, lab, np.arange(1, nl + 1))))
    cnt = max(cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
    return dict(points=lo + (cnt[:, 0, :].astype(float) + 0.5) * cell, cell=cell, outer=tuple(sorted((float(w) * cell, float(h) * cell)))), None


def _covered(t, gap):
    """Length (mm) covered by sorted positions t where neighbours are no further apart than `gap`."""
    t = np.sort(t)
    d = np.diff(t)
    return float(d[d <= gap].sum())


def _side_line(pts, tang, phi, cell, P):
    """One side of the sheet: the outermost straight run of the outline in direction phi (outward normal).  A histogram of the offsets of the outline points that run along the side finds the outermost offset
    with enough points, a line is then fitted to the points within `inlier_mm` of it (orthogonal regression, repeated), so burrs and ragged stretches outside the paper edge do not count.  -> dict(found, n, d,
    rms_mm, covered_mm, n_inliers, turn_deg)."""
    n0 = np.array([np.cos(phi), np.sin(phi)])
    s = pts @ n0
    sa = s[np.abs(tang @ n0) <= np.sin(np.radians(P['tangent_deg']))]
    dead = dict(found=False, n=n0, d=float('nan'), rms_mm=None, covered_mm=0.0, n_inliers=0, turn_deg=None, centroid=None)
    if len(sa) < 3:
        return dead
    bw = P['bin_mm']
    edges = np.arange(sa.min() - bw, sa.max() + 2 * bw, bw)
    h, _ = np.histogram(sa, edges)
    w = max(int(round(2 * P['inlier_mm'] / bw)), 1)
    sm = np.convolve(h, np.ones(w), mode='same')
    need = 0.7 * P['min_support_mm'] / cell                                   # a run along a pixel diagonal has 0.7 of the points per mm
    ok = np.nonzero((sm >= need) & (edges[:-1] + bw / 2 >= s.max() - P['band_mm']))[0]            # the paper edge is within `band_mm` of the outermost point of the outline, never the far side
    if not len(ok):
        return dead
    j = int(ok[-1])
    while j > 0 and sm[j - 1] > sm[j]:
        j -= 1
    n, d = n0, float(edges[j] + bw / 2)
    inl = np.abs(s - d) <= P['inlier_mm']
    for _ in range(P['iters']):
        if inl.sum() < 3:
            return dead
        Q = pts[inl]
        c0 = Q.mean(0)
        direction = np.linalg.svd(Q - c0, full_matrices=False)[2][0]
        n = np.array([-direction[1], direction[0]])
        if n @ n0 < 0:
            n = -n
        d = float(n @ c0)
        new = np.abs(pts @ n - d) <= P['inlier_mm']
        if (new == inl).all():
            break
        inl = new
    Q = pts[inl]
    direction = np.array([n[1], -n[0]])
    r = Q @ n - d
    covered = _covered(Q @ direction, P['gap_mm'])
    turn = float(np.degrees(np.arccos(np.clip(n @ n0, -1.0, 1.0))))
    return dict(found=bool(covered >= P['min_support_mm'] and turn <= P['max_turn_deg']), n=n, d=d, rms_mm=float(np.sqrt(np.mean(r ** 2))), covered_mm=covered,
                n_inliers=int(inl.sum()), turn_deg=turn, centroid=Q.mean(0))


def sheet_rectangle(points, cell, a4=A4_MM, params=None):
    """The paper rectangle from the outline of the flat ground by four straight lines (a robust fit per side) and their intersections.  Returns dict(rect_mm (short, long; None where a length cannot be
    measured), dev_mm (from A4), sides_mm (the four sides, corner to corner; None where a corner is missing), corner_deg, n_edges, edges (per side: found, covered_mm, n_inliers, rms_mm, turn_deg),
    residual_mm (RMS of the points of the found sides about their lines), gate, lines (n, d, centroid, covered_mm of the found sides), yaw_deg).  A side counts as found when a straight run of at least `min_support_mm` is on it.
    `gate` is the plan's (acceptance analysis plan, section 5 item 4): `edges_ok` (at least 3 sides), `sides_ok` (every length that can be measured within `a4_tol_mm` of A4), `residual_ok`, and with only three
    sides also `corners_ok` (both corners between them within `corner_tol_deg` of 90 degrees; `complete` = false then); `passed` = all that apply.  With three sides the position and yaw are fixed and only one
    length is missing: the registration (`sheet_registration`) completes the fourth side at the length of the sheet measured in the photos (nominal A4 where the photos give none); the gate itself judges by A4 as printed."""
    P = dict(SHEET, **(params or {}))
    pts = np.asarray(points, float)
    k = P['tangent_step']
    tang = np.roll(pts, -k, axis=0) - np.roll(pts, k, axis=0)
    nn = np.linalg.norm(tang, axis=1)
    tang[nn > 0] /= nn[nn > 0, None]
    ang = np.arctan2(tang[:, 1], tang[:, 0])
    theta0 = float(np.angle(np.sum(np.exp(4j * ang[nn > 0])))) / 4.0                          # the common direction of the sides, mod 90 degrees
    L = [_side_line(pts, tang, theta0 + q * np.pi / 2, cell, P) for q in range(4)]
    for q in (0, 1):                                                                       # opposite sides at least `min_width_mm` apart: the same run cannot be two sides
        a, b = L[q], L[q + 2]
        if a['found'] and b['found'] and a['d'] + b['d'] < P['min_width_mm']:
            (a if a['covered_mm'] < b['covered_mm'] else b)['found'] = False
    corners = [np.linalg.solve(np.array([L[q]['n'], L[(q + 1) % 4]['n']]), [L[q]['d'], L[(q + 1) % 4]['d']]) if L[q]['found'] and L[(q + 1) % 4]['found'] else None for q in range(4)]
    angles = [float(180.0 - np.degrees(np.arccos(np.clip(L[q]['n'] @ L[(q + 1) % 4]['n'], -1.0, 1.0)))) if corners[q] is not None else None for q in range(4)]
    sides = [float(np.linalg.norm(corners[q] - corners[q - 1])) if corners[q] is not None and corners[q - 1] is not None else None for q in range(4)]
    dims = []
    for a, b in ((1, 3), (0, 2)):                                                          # sides 1 and 3 run along the direction theta0, sides 0 and 2 across it
        v = [sides[q] for q in (a, b) if sides[q] is not None]
        if v:
            dims.append(float(np.mean(v)))
    short, long = min(a4), max(a4)
    rect = [None, None]
    if len(dims) == 2:
        rect = sorted(dims)
    elif len(dims) == 1:
        rect[0 if abs(dims[0] - short) <= abs(dims[0] - long) else 1] = dims[0]
    dev = [None if x is None else float(x - ref) for x, ref in zip(rect, (short, long))]
    found = [q for q in range(4) if L[q]['found']]
    nin = sum(L[q]['n_inliers'] for q in found)
    resid = float(np.sqrt(sum(L[q]['rms_mm'] ** 2 * L[q]['n_inliers'] for q in found) / nin)) if nin else None
    known = [a for a in angles if a is not None]
    gate = dict(edges_ok=bool(len(found) >= P['min_edges']), sides_ok=bool(any(x is not None for x in dev) and all(abs(x) <= P['a4_tol_mm'] for x in dev if x is not None)),
                residual_ok=bool(resid is not None and resid <= P['max_resid_mm']), corners_ok=bool(known and all(abs(a - 90.0) <= P['corner_tol_deg'] for a in known)), complete=bool(len(found) == 4),
                tolerances=dict(a4_mm=P['a4_tol_mm'], residual_mm=P['max_resid_mm'], min_edges=P['min_edges'], corner_deg=P['corner_tol_deg']))
    gate['passed'] = bool(gate['edges_ok'] and gate['sides_ok'] and gate['residual_ok'] and (gate['complete'] or gate['corners_ok']))              # three sides: the corners between them must be square (decision thread, 2026-10-18)
    yaw = float(np.degrees(np.arctan2(*(corners[1] - corners[0])[::-1]))) if corners[1] is not None and corners[0] is not None else None
    return dict(rect_mm=[None if x is None else float(x) for x in rect], dev_mm=dev, sides_mm=sides, corner_deg=angles, n_edges=len(found), residual_mm=resid, gate=gate, yaw_deg=yaw,
                edges=[{f: (None if L[q][f] is None else float(L[q][f]) if isinstance(L[q][f], (float, np.floating)) else L[q][f]) for f in ('found', 'covered_mm', 'n_inliers', 'rms_mm', 'turn_deg')} for q in range(4)],
                lines=[dict(n=[float(x) for x in L[q]['n']], d=float(L[q]['d']), centroid=[float(x) for x in L[q]['centroid']], covered_mm=float(L[q]['covered_mm'])) if L[q]['found'] else None for q in range(4)])


def paper_check(V, F, tol=3.0, a4=A4_MM, params=None):
    """The flat ground against the paper (A4), two ways: `outer_rect_mm`, the smallest rectangle round the whole flat region (burrs and the table count; a guard against unit errors, not a scale), and `rect_mm`
    etc., the paper rectangle from four robust line fits (`sheet_rectangle`) that the registration of the edge-bias scan can use when its gate passes (both lengths within 3 mm of 210 and 297, at least three
    sides found, residual at most 1 mm).  Returns dict(ok, outer_rect_mm, a4_mm, ratio, unit_suspect, covers_a4, + the entries of `sheet_rectangle`).  A side far from A4 (below half, above three times) is a unit error."""
    P = dict(SHEET, **(params or {}))
    reg, why = _flat_ground_contour(np.asarray(V, float), np.asarray(F, int), tol, P['cell_min_mm'])
    if reg is None:
        return dict(ok=False, reason=why)
    outer = reg['outer']
    ratio = (outer[0] / a4[0], outer[1] / a4[1])
    out = dict(ok=True, outer_rect_mm=outer, a4_mm=tuple(a4), ratio=ratio, cell_mm=reg['cell'], unit_suspect=bool(min(ratio) < 0.5 or max(ratio) > 3.0), covers_a4=bool(min(ratio) >= 0.97))
    out.update(sheet_rectangle(reg['points'], reg['cell'], a4=a4, params=params))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------- one scan

def process_scan_ring(path, side, footprint=None, params=None, mesh=None, ring=RING_MM, align_params=None):
    """One scan file -> dict(ok, sizes, flags, ...) like `scan_reference.process_scan`, without S1: ground frame from the ring, cleaning, the sizes of spec-v2.5 (with the aligned ink print when `footprint`
    (an S1-frame `Footprint` from the photo) is given and fits, else the z_arch rule), outer-frame check.  `mesh` takes an already read scan (tests; needs V, F); `align_params` overrides entries of `ALIGN`."""
    from .scan_reference import measure_scan
    mesh = mesh or read_textured_obj(path, load_textures=False)
    V, F = np.asarray(mesh['V'], float), np.asarray(mesh['F'], int)
    out = dict(path=str(path), side=side, ok=False, mode='ring', registration=dict(tier='ring', ok=True))
    ext = float(np.ptp(V, axis=0).max())
    out['scene_extent_mm'] = ext
    if not SCENE_MM[0] <= ext <= SCENE_MM[1]:
        out['reason'] = f'the scan spans {ext:.3g} units: not millimetres (a foot with its sheet spans 300 to 600 mm); check the export unit'
        out['flags'] = ['scale_unit_suspect']
        return out
    g = ground_frame(V, F, ring=ring)
    out['ground'] = g['info']
    if not g['ok']:
        out['reason'] = g['info']['reason']
        return out
    Vn = g['V']
    out['paper_check'] = paper_check(Vn, F)
    Vc, Fc, cinfo = clean_scan_ring(Vn, F)
    out['clean'] = cinfo
    if not cinfo['ok']:
        out['reason'] = cinfo['reason']
        return out
    try:
        m0 = measure_scan(Vc, Fc, side, footprint=None, params=params)
    except ValueError as e:
        out['reason'] = str(e)
        return out
    fp_used, flags = None, list(m0['flags'])
    m = m0
    if footprint is not None:
        fp_a, ainfo = align_footprint(footprint, Vc, Fc, m0, align_params)
        out['footprint_alignment'] = ainfo
        if fp_a is not None:
            chk = footprint_inside_check(fp_a, Vc)
            out['footprint_check'] = chk
            if chk['flag']:
                ainfo['accepted'] = False
                ainfo['reason'] = f"the aligned print lies {chk['outside_p99_mm']:.1f} mm outside the foot seen from above"
                fp_a = None
        if fp_a is not None:
            fp_used = fp_a
            out['s1_from_ink'] = dict(R=fp_a.R.tolist(), t=fp_a.t.tolist())
            m = measure_scan(Vc, Fc, side, footprint=fp_a, params=params)
            flags = list(m['flags'])
        else:
            flags.append('footprint_alignment_failed')
    cf = list(cinfo['flags']) + list(g['info']['flags'])
    if out['paper_check'].get('unit_suspect'):
        cf.append('scale_unit_suspect')
    out.update(ok=True, sizes=m['sizes'], flags=flags + cf, floor_offset=m['floor_offset'], open_bottom=m['open_bottom'], sigma=m['sigma'], mesh=(Vc, Fc), footprint_used=fp_used is not None)
    return out
