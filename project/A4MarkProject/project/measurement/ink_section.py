"""Girth of a section of a bottom-open mesh with a plantar footprint (spec v2.5, 6.2a, branch `footprint_source = ink`; learning thread's plan `墨印足迹方案.md`).

The footprint F is a 2D region on the floor (an ink print on a liner paper registered to the scan frame; in the validation: the part of a closed UQ scan that lies within eps of the floor).  For every
section plane the rule is:
  1. the contact segment is F x (floor line of the plane), projected to (l, 0);
  2. section points within `z_footprint` of the contact height and within `d_adj` (default 15 mm) of F are projected onto the floor line as in v2.4 (they are the ring of low points just outside
     the contact edge that the v2.4 rule of a closed mesh projects);
  3. section points within `z_footprint` of the contact height but farther than `d_adj` from F are deleted (ground ring remnants, bridging surface, fill);
  4. all other points stay; the convex hull of 6.2 is taken in (l, w);
  5. z_arch is not used.  `arch_fill_suspected` marks sections of IG, D, IG_GB that lost low points on the medial half.
Scan preprocessing before the sections: `remove_ground` drops the up-facing triangles that lie on the floor plane (the ground ring of a raw hand-held export).
`register_footprint` refines the registration of F to the scan from the low rim of the open mesh (heel, lateral edge, forefoot; not the medial arch, not the toes) by a signed-distance fit with a free offset.  In the UQ
validation it did not recover a 1 mm / 1 deg re-step (see the validation report): the rim is the foot wall at a few mm height, its distance to the contact contour differs between heel, lateral edge and forefoot, so the
fit drifts by several mm.  It is therefore a check (`footprint_icp_large`), gated by 3 mm / 2 deg, not a correction.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

from .foot_measure import DEFAULTS, _components, plane_section

INK_DEFAULTS = dict(d_adj=15.0, res=0.25, margin=60.0, icp_iters=40, icp_trim=0.8, arch_zone=(0.25, 0.65), icp_u_max=0.90, icp_zmax=4.0, min_island_mm2=30.0, icp_c_max=3.0, icp_box_mm=4.0, icp_box_deg=3.0,
                    wall_run_mm=20.0, wall_rise_mm=1.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- footprint

class Footprint:
    """Raster footprint with a signed distance field S (mm, > 0 outside, < 0 inside).  `T = (R, t)` maps scan-frame points into the raster frame (p -> R p + t); identity by default."""

    def __init__(self, mask, x0, y0, res, R=None, t=None):
        self.mask, self.x0, self.y0, self.res = np.asarray(mask, bool), float(x0), float(y0), float(res)
        d_out = ndi.distance_transform_edt(~self.mask) * self.res
        d_in = ndi.distance_transform_edt(self.mask) * self.res
        self.S = np.where(self.mask, -(d_in - 0.5 * self.res), d_out - 0.5 * self.res)
        self.R = np.eye(2) if R is None else np.asarray(R, float)
        self.t = np.zeros(2) if t is None else np.asarray(t, float)

    @classmethod
    def from_polygons(cls, polys, res=0.25, margin=60.0, bounds=None):
        """Footprint from a list of (n, 2) polygons (mm)."""
        from skimage.draw import polygon as _poly
        allp = np.vstack(polys)
        lo = (allp.min(0) if bounds is None else np.asarray(bounds[0])) - margin
        hi = (allp.max(0) if bounds is None else np.asarray(bounds[1])) + margin
        nx, ny = int(np.ceil((hi[0] - lo[0]) / res)) + 1, int(np.ceil((hi[1] - lo[1]) / res)) + 1
        mask = np.zeros((ny, nx), bool)
        for p in polys:
            rr, cc = _poly((p[:, 1] - lo[1]) / res, (p[:, 0] - lo[0]) / res, mask.shape)
            mask[rr, cc] = True
        return cls(mask, lo[0], lo[1], res)

    @classmethod
    def from_mesh_contact(cls, V, F, eps, res=0.25, margin=60.0, min_island_mm2=30.0):
        """The part of the surface of (V, F) that lies at z <= eps, projected onto the floor (the contact patch of a closed scan)."""
        V = np.asarray(V, float)
        F = np.asarray(F, int)
        tri = V[F]
        low = tri[:, :, 2].min(1) <= eps
        polys = []
        for T in tri[low]:
            poly = _clip_below(T, eps)
            if len(poly) >= 3:
                polys.append(poly[:, :2])
        if not polys:
            raise ValueError('no surface within eps of the floor')
        fp = cls.from_polygons(polys, res, margin, bounds=(V[:, :2].min(0), V[:, :2].max(0)))
        mask = ndi.binary_closing(fp.mask, structure=np.ones((3, 3), bool))       # seams between adjacent polygons
        lab, n = ndi.label(mask)
        if n:
            area = ndi.sum(mask, lab, np.arange(1, n + 1)) * res * res
            mask = np.isin(lab, 1 + np.flatnonzero(area >= min_island_mm2))      # digitisation: specks of the print are dropped
        return cls(mask, fp.x0, fp.y0, fp.res)

    def with_transform(self, R, t):
        """The same raster with the query transform p -> R p + t (replaces the existing one)."""
        out = Footprint.__new__(Footprint)
        out.mask, out.x0, out.y0, out.res, out.S = self.mask, self.x0, self.y0, self.res, self.S
        out.R, out.t = np.asarray(R, float), np.asarray(t, float)
        return out

    def moved(self, R, t):
        """The same footprint seen through the transform p -> R p + t applied to the query points (R, t are composed with the existing transform)."""
        out = Footprint.__new__(Footprint)
        out.mask, out.x0, out.y0, out.res, out.S = self.mask, self.x0, self.y0, self.res, self.S
        R = np.asarray(R, float)
        out.R, out.t = R @ self.R, R @ self.t + np.asarray(t, float)
        return out

    def signed_distance(self, xy):
        q = np.asarray(xy, float) @ self.R.T + self.t
        c = (q[:, 0] - self.x0) / self.res
        r = (q[:, 1] - self.y0) / self.res
        s = ndi.map_coordinates(self.S, [r, c], order=1, mode='nearest')
        out = (c < 0) | (r < 0) | (c > self.S.shape[1] - 1) | (r > self.S.shape[0] - 1)
        return np.where(out, np.maximum(s, 1e3), s)           # beyond the raster nothing is near the footprint

    def contour(self, step=1):
        """Boundary points (raster frame, mm) of the footprint."""
        edge = self.mask & ~ndi.binary_erosion(self.mask)
        r, c = np.nonzero(edge)
        return np.c_[self.x0 + c[::step] * self.res, self.y0 + r[::step] * self.res]


def _clip_below(T, eps):
    """Polygon (n, 3) of the triangle T (3, 3) clipped to z <= eps."""
    out = []
    for i in range(3):
        a, b = T[i], T[(i + 1) % 3]
        ina, inb = a[2] <= eps, b[2] <= eps
        if ina:
            out.append(a)
        if ina != inb:
            t = (eps - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def rigid_perturbation(rng, shift_mm, rot_deg, about):
    """Random rigid 2D motion (R, t) with translation of length shift_mm in a random direction and rotation of +-rot_deg about the point `about`: p -> R (p - about) + about + shift."""
    a = np.radians(rot_deg) * rng.choice([-1.0, 1.0])
    d = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    about = np.asarray(about, float)
    return R, about - R @ about + shift_mm * np.array([np.cos(d), np.sin(d)])


# ---------------------------------------------------------------------------------------------------------------------------------------------------- scan preprocessing

def remove_ground(V, F, z_ground=0.0, tol=0.5, up_cos=0.9):
    """Raw export of a hand-held scan: drop the up-facing triangles on the floor plane (all vertices within `tol` of it), i.e. the ground ring.  Returns the face array."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    return F[~((tri[:, :, 2].max(1) <= z_ground + tol) & (nz >= up_cos))]


def rim_points(V, F, zmax=None):
    """xy of the vertices (at heights <= zmax if given) of the boundary ring of (V, F) that encloses the largest ground area (the low rim of an open-bottom scan), or an empty array."""
    from .open_section import boundary_components, hull_area
    V = np.asarray(V, float)
    comps = boundary_components(V, np.asarray(F, int))
    if not comps:
        return np.zeros((0, 2))
    best = max(comps, key=lambda c: hull_area(V[c, :2]))
    if zmax is not None:
        best = best[V[best, 2] <= zmax]
    return V[best, :2]


def contact_zone_points(rim_xy, axis, s0, FL, medial_sign, params=None):
    """The rim points of the contact zones `register_footprint` fits (heel, lateral edge, forefoot; the medial half of the arch zone and the toes are left out)."""
    p = dict(INK_DEFAULTS, **(params or {}))
    ax = np.asarray(axis, float)
    perp = np.array([-ax[1], ax[0]])
    pts0 = np.asarray(rim_xy, float)
    m_ref = float(np.median(medial_sign * (pts0 @ perp)))
    u = (pts0 @ ax - s0) / FL
    m = medial_sign * (pts0 @ perp)
    if p.get('icp_zone', 'std') == 'lateral':
        return pts0[(u <= p['icp_u_max']) & (m <= m_ref)]
    return pts0[(u <= p['icp_u_max']) & ~((u >= p['arch_zone'][0]) & (u <= p['arch_zone'][1]) & (m > m_ref))]


def register_footprint(fp, rim_xy, axis, s0, FL, medial_sign, params=None):
    """Registration of the footprint to the scan by the low rim of the open mesh (vertices within icp_zmax of the contact height) in the contact zones: heel, lateral edge and forefoot (u <= icp_u_max;
    the medial half of the arch zone is left out, and so are the toes).  The rim lies a little outside the contact outline (it is the foot wall at a few mm height), so the rim is not fitted onto
    the contour but to the contour grown by a free offset c (mm): minimise the trimmed, Huber-weighted sum of (S(T p) - c)^2 over the rigid 2D motion T = (R, t) and c, S = signed distance to the footprint,
    by Gauss-Newton from the transform that `fp` carries (the S1 coordinates); c is kept in [0, icp_c_max] and the motion in a trust box (icp_box_mm, icp_box_deg) about the start, so the fit cannot run away.  Returns the footprint with the fitted total transform (scan points -> raster frame) and
    dict(R, t, c, rms (of the kept residuals about c), n kept, n_all, dt (mm, shift of the rim centroid against the start), dth (deg, rotation against the start))."""
    p = dict(INK_DEFAULTS, **(params or {}))
    pts0 = np.asarray(rim_xy, float)
    if len(pts0) < 10:
        return fp, dict(R=fp.R.copy(), t=fp.t.copy(), c=float('nan'), rms=float('nan'), n=0, n_all=int(len(pts0)), dt=float('nan'), dth=float('nan'))
    pts = contact_zone_points(pts0, axis, s0, FL, medial_sign, p)
    if len(pts) < 10:
        return fp, dict(R=fp.R.copy(), t=fp.t.copy(), c=float('nan'), rms=float('nan'), n=0, n_all=int(len(pts)), dt=float('nan'), dth=float('nan'))
    cen = pts.mean(0)
    R0, t0 = fp.R.copy(), fp.t.copy()
    th, tx = 0.0, np.zeros(2)                # increment about the centroid, applied to the start transform in the scan frame
    huber = p.get('icp_huber', 3.0)
    h = 0.5                                   # finite-difference step (mm) of the Jacobian

    def moved(th_, tx_):
        c_, s_ = np.cos(th_), np.sin(th_)
        Rz = np.array([[c_, -s_], [s_, c_]])
        return (Rz @ R0), (Rz @ (R0 @ cen) - R0 @ cen + t0 + tx_)           # p -> Rz R0 (p - cen) + R0 cen + t0 + tx

    def res(th_, tx_):
        R_, t_ = moved(th_, tx_)
        probe = fp.with_transform(R_, t_)
        return probe.signed_distance(pts)

    for _ in range(p['icp_iters']):
        r0 = res(th, tx)
        J = np.zeros((len(pts), 3))
        dth = np.radians(0.1)
        J[:, 0] = (res(th + dth, tx) - r0) / dth
        J[:, 1] = (res(th, tx + np.array([h, 0.0])) - r0) / h
        J[:, 2] = (res(th, tx + np.array([0.0, h])) - r0) / h
        # Gauss-Newton step for (th, tx, ty) with the offset c held at its robust estimate (the median residual, kept in [0, icp_c_max]); the fit is confined to a trust box about the start
        cst = float(np.clip(np.median(r0), 0.0, p['icp_c_max']))
        e = r0 - cst
        keep = np.abs(e) <= np.quantile(np.abs(e), p['icp_trim'])
        w = np.where(np.abs(e) <= huber, 1.0, huber / np.maximum(np.abs(e), 1e-9)) * keep
        A = J.T @ (w[:, None] * J) + 1e-6 * np.eye(3)
        step = np.linalg.solve(A, -J.T @ (w * e))
        step[0] = np.clip(step[0], -np.radians(1.0), np.radians(1.0))
        step[1:] = np.clip(step[1:], -1.5, 1.5)
        th_new = float(np.clip(th + step[0], -np.radians(p['icp_box_deg']), np.radians(p['icp_box_deg'])))
        tx_new = np.clip(tx + step[1:], -p['icp_box_mm'], p['icp_box_mm'])
        done = np.linalg.norm(tx_new - tx) < 1e-3 and abs(th_new - th) < 1e-5
        th, tx = th_new, tx_new
        if done:
            break
    r0 = res(th, tx)
    cst = float(np.clip(np.median(r0), 0.0, p['icp_c_max']))
    e = r0 - cst
    keep = np.abs(e) <= np.quantile(np.abs(e), p['icp_trim'])
    R_, t_ = moved(th, tx)
    d0 = (R_ @ cen + t_) - (R0 @ cen + t0)
    return fp.with_transform(R_, t_), dict(R=R_, t=t_, c=cst, rms=float(np.sqrt(np.mean(e[keep] ** 2))), n=int(keep.sum()), n_all=int(len(pts)), dt=float(np.linalg.norm(d0)),
                                           dth=float(abs(np.degrees(th))))


# ---------------------------------------------------------------------------------------------------------------------------------------------------- section level

def open_section_points(V, F, plane, L, z_ref=0.0, params=None):
    """Section points (n, 3) of (V, F) on the plane as section_metrics of 6.2 takes them (cap at z_ref + z_cap_frac L, leg components dropped) and the plane frame."""
    q = dict(DEFAULTS, **(params or {}))
    origin = np.asarray(plane['origin'], float)
    n = np.asarray(plane['normal'], float)
    n = n / np.linalg.norm(n)
    segs = plane_section(V, F, origin, n)
    z_cap = z_ref + q['z_cap_frac'] * L
    if len(segs):
        segs = segs[segs[:, :, 2].min(1) <= z_cap]
    if len(segs) == 0:
        return None
    lab = _components(segs)
    keep = np.ones(len(segs), bool)
    for c in np.unique(lab):
        sel = lab == c
        if segs[sel][:, :, 2].min() > z_ref + q['leg_component_zmin_frac'] * L:
            keep[sel] = False
    segs = segs[keep]
    pts = segs.reshape(-1, 3)
    pts = pts[pts[:, 2] <= z_cap]
    if len(pts) == 0 or pts[:, 2].max() <= 0.0:
        return None
    h = np.cross([0.0, 0.0, 1.0], n)
    h /= np.linalg.norm(h)
    ew = np.cross(n, h)
    ew /= np.linalg.norm(ew)
    if ew[2] < 0:
        ew = -ew
    return dict(pts=pts, segs=segs, origin=origin, h=h, ew=ew, ewz=float(ew[2]), l=(pts - origin) @ h, zs=np.clip(pts[:, 2], 0.0, None))


def _far_crossings(sec, fp, zlim, da, dilate, tag, medial_dir, far_scope):
    """Points at z = zlim + 1e-6 where a section segment runs from a far low point (to be deleted) up above the contact band: the part of the segment inside the band goes, the rest stays
    (spec 6.2b, T14b: the fill above z_footprint is kept, the cut end is where the segment leaves the band)."""
    segs = sec['segs']
    A, B = segs[:, 0], segs[:, 1]
    h, origin = sec['h'], sec['origin']
    lmid = 0.5 * (sec['l'].min() + sec['l'].max())

    def far_low(P):
        l = (P - origin) @ h
        sc = np.ones(len(P), bool) if far_scope == 'all' else (np.full(len(P), tag in ('IG', 'D', 'IG_GB')) & (medial_dir * (l - lmid) > 0))
        return (P[:, 2] <= zlim) & (fp.signed_distance(P[:, :2]) - dilate > da) & sc

    fa, fb = far_low(A), far_low(B)
    up_a, up_b = A[:, 2] > zlim, B[:, 2] > zlim
    out = []
    for hi, lo, m in ((A, B, fb & up_a), (B, A, fa & up_b)):
        if m.any():
            t = (zlim + 1e-6 - hi[m, 2]) / (lo[m, 2] - hi[m, 2])
            out.append(hi[m] + t[:, None] * (lo[m] - hi[m]))
    return np.vstack(out) if out else np.zeros((0, 3))


def wall_suspect(feat, params=None):
    """`ink_wall_suspect` of one section: `wall_features` show at least `wall_run_mm` of section running along the floor away from the print, or a fill that rises at least `wall_rise_mm` above the
    contact band from there (thresholds from the dense UQ validation, report 墨印封口规则验证 section 7.7: no wall 0 / 450, wall openings 672 / 675 at IG and IG_GB)."""
    p = dict(INK_DEFAULTS, **(params or {}))
    return bool(feat['run_mm'] >= p['wall_run_mm'] or feat['wall_rise_mm'] >= p['wall_rise_mm'])


def wall_features(sec, fp, z_ref=0.0, z_footprint=None, d_adj=None, dilate=0.0, tag=None, medial_dir=1, steep_deg=45.0):
    """Features of a possible wall in a section (input of `wall_suspect`; evaluated in the report 墨印封口规则验证, section 7.7).  Looked at: the medial half of an IG, D or IG_GB
    section, where the rule deletes.  far-low point: z <= z_footprint above the contact height and farther than d_adj from the print.
    n_far_low / far_dist_max / run_mm: far-low segment ends, the largest distance of one to the print (mm), the length of the segments with both ends far-low.
    n_free_far / wall_rise_mm / wall_slope_deg: the section polylines (`open_section.chain_segments`) that END in a far-low point (the mesh stops on the floor away from the print: a fill) are walked from
    that end while their segments are steeper than `steep_deg`; rise = height reached above the band, slope = angle of the line from the end to the top point (both independent of the edge length of
    the mesh, unlike a per-segment rise)."""
    from .open_section import chain_segments
    zf = DEFAULTS['z_footprint'] if z_footprint is None else z_footprint
    da = INK_DEFAULTS['d_adj'] if d_adj is None else d_adj
    zlim = max(z_ref, 0.0) + zf
    out = dict(n_far_low=0, far_dist_max=0.0, run_mm=0.0, n_free_far=0, wall_rise_mm=0.0, wall_slope_deg=0.0)
    if tag not in ('IG', 'D', 'IG_GB') or 'segs' not in sec or len(sec['segs']) == 0:
        return out
    A, B = sec['segs'][:, 0], sec['segs'][:, 1]
    h, origin = sec['h'], sec['origin']
    lmid = 0.5 * (sec['l'].min() + sec['l'].max())

    def far(P):
        dd = fp.signed_distance(P[:, :2]) - dilate
        m = (P[:, 2] <= zlim) & (dd > da) & (medial_dir * ((P - origin) @ h - lmid) > 0)
        return m, np.where(m, dd, 0.0)

    fa, da_ = far(A)
    fb, db_ = far(B)
    out['n_far_low'] = int(fa.sum() + fb.sum())
    if not (fa.any() or fb.any()):
        return out
    out['far_dist_max'] = float(max(da_.max(), db_.max()))
    out['run_mm'] = float(np.linalg.norm(B[fa & fb] - A[fa & fb], axis=1).sum())
    tan_min = np.tan(np.radians(steep_deg))
    for c in chain_segments(sec['segs']):
        P = c['points']
        if c['closed'] or len(P) < 2:
            continue
        for Q in (P, P[::-1]):
            if not far(Q[:1])[0][0]:
                continue
            out['n_free_far'] += 1
            k = 0
            while k + 1 < len(Q):
                dz, hor = Q[k + 1, 2] - Q[k, 2], float(np.linalg.norm(Q[k + 1, :2] - Q[k, :2]))
                if dz < tan_min * hor or dz <= 0.0:
                    break
                k += 1
            rise = float(Q[k, 2] - zlim)
            if rise > out['wall_rise_mm']:
                out['wall_rise_mm'] = rise
                out['wall_slope_deg'] = float(np.degrees(np.arctan2(Q[k, 2] - Q[0, 2], max(float(np.linalg.norm(Q[k, :2] - Q[0, :2])), 1e-9))))
    return out


def girth_ink(sec, fp, z_ref=0.0, z_footprint=None, d_adj=None, dilate=0.0, tag=None, medial_dir=1, params=None, fill_walk=None, far_scope='all', close_mode='tangent'):
    """Girth of a precomputed section (`open_section_points`) by the rule of the module docstring.  dilate > 0 grows the footprint by that many mm (ink spread not corrected), < 0 erodes it.
    fill_walk (hybrid, not part of the plan): None, or True / dict tag -> z_arch: where the medial open end of an IG, D or IG_GB section starts far from the footprint (a fill) the polyline is walked
    up to z_arch as in the z_arch rule (walk limit 3 z_arch).
    far_scope: 'all' (the plan: low points farther than d_adj from the footprint are deleted on every plane) or 'arch_medial' (only on the medial half of IG, D and IG_GB; elsewhere every low point is
    projected as in v2.4).
    close_mode: 'tangent' (default, spec 6.2b of the 08:32 text, T14b = 310.08: where a segment runs from a far low point up out of the contact band the point at z = z_footprint + 1e-6 on it stays) or
    'delete' (ablation: the far low points are dropped and nothing replaces them; the walls of a dense mesh are not affected by the choice, validation report section 7).
    Returns dict(girth, n_deleted, n_projected, arch_fill_suspected, fill_walk, chord)."""
    p = dict(INK_DEFAULTS, **(params or {}))
    zf = DEFAULTS['z_footprint'] if z_footprint is None else z_footprint
    da = p['d_adj'] if d_adj is None else d_adj
    h, ew, origin, ewz = sec['h'], sec['ew'], sec['origin'], sec['ewz']
    z0 = max(z_ref, 0.0)
    pts = sec['pts']
    walked = False
    if fill_walk and tag in ('IG', 'D', 'IG_GB'):
        from .open_section import OPEN_DEFAULTS, arch_walk, chain_segments
        z_arch = (OPEN_DEFAULTS['arch_cut_mm'] if fill_walk is True else fill_walk).get(tag)
        lines = chain_segments(sec['segs'])
        l_all = (np.vstack([c['points'] for c in lines]) - origin) @ h
        lmid = 0.5 * (l_all.min() + l_all.max())
        for c in lines:
            if c['closed'] or len(c['points']) < 2:
                continue
            for end in (0, 1):
                P = c['points']
                if len(P) < 2:
                    break
                Q = P if end == 0 else P[::-1]
                if medial_dir * (float((Q[0] - origin) @ h) - lmid) <= 0 or Q[0, 2] > z0 + zf:
                    continue
                if fp.signed_distance(Q[:1, :2])[0] - dilate <= da:           # an end that belongs to the footprint is not a fill
                    continue
                Qn, dead, _, _ = arch_walk(Q, z_arch, 3.0 * z_arch, ewz, h, origin)
                if dead.any():
                    inside = fp.signed_distance(Q[:, :2]) - dilate <= 0.0       # dead points on the footprint stay
                    if (dead & inside).any():
                        Qn = np.vstack([Qn, Q[dead & inside]])
                    c['points'] = Qn if end == 0 else Qn[::-1]
                    walked = True
        pts = np.vstack([c['points'] for c in lines if len(c['points'])])
    zlim = z0 + zf
    if close_mode not in ('delete', 'tangent'):
        raise ValueError(f'close_mode must be delete or tangent, not {close_mode!r}')
    if close_mode == 'tangent' and not walked and 'segs' in sec:
        pts = np.vstack([pts, _far_crossings(sec, fp, zlim, da, dilate, tag, medial_dir, far_scope)])
    l = (pts - origin) @ h
    zs = np.clip(pts[:, 2], 0.0, None)
    low = zs <= zlim
    d = fp.signed_distance(pts[:, :2]) - dilate               # > 0: outside the (grown) footprint
    lmid = 0.5 * (sec['l'].min() + sec['l'].max())
    scope = np.ones(len(l), bool) if far_scope == 'all' else (np.full(len(l), tag in ('IG', 'D', 'IG_GB')) & (medial_dir * (l - lmid) > 0))
    far = low & (d > da) & scope
    near = low & ~far
    suspected = bool(tag in ('IG', 'D', 'IG_GB') and ((far & (medial_dir * (l - lmid) > 0)).any() or walked))
    keep = ~far
    # contact segment: footprint x floor line of the plane
    w0 = -origin[2] / ew[2]
    grid = np.arange(sec['l'].min() - 30.0, sec['l'].max() + 30.0, 0.25)
    xy = origin[:2][None] + grid[:, None] * h[:2][None] + w0 * ew[:2][None]
    cl = grid[fp.signed_distance(xy) - dilate <= 0.0]
    chord = np.array([[cl.min(), 0.0], [cl.max(), 0.0]]) if len(cl) else np.zeros((0, 2))
    qq = np.vstack([np.c_[l[keep], zs[keep] / ewz], np.c_[l[near], np.zeros(int(near.sum()))], chord])
    g = float(ConvexHull(qq).area) if len(np.unique(qq, axis=0)) >= 3 else np.nan
    return dict(girth=g, n_deleted=int(far.sum()), n_projected=int(near.sum()), arch_fill_suspected=suspected, fill_walk=walked, chord=(float(cl.max() - cl.min()) if len(cl) else 0.0))
