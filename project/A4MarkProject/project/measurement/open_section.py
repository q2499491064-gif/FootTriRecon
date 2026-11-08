"""Girth of a section of a bottom-open mesh (spec v2.5, section 6.2a, definitive version of 2026-10-17).

A closed scan has a plantar surface: the section shows where the sole touches the floor.  An open-bottom mesh (a multi-view reconstruction, the Foot3D Multiview GT meshes) has none.
Where such a reconstruction cannot see under the arch it fills the arch with a rounded flank that runs down to the floor; the v2.4 contact rule (points within `z_footprint` of the floor
are projected onto the floor line) then closes the hull along the floor and IG, D and IG_GB come out 4-6 mm too large (UQ validation, `reports/开口网格围度_v2.5验证.md`).
The first draft of 6.2a looked for a vertical 'curtain'; the Multiview flanks are rounded (38-58 deg from the vertical), the draft never triggered and was withdrawn (`_walk_curtain` stays as a
diagnostic).

Steps of `section_girth_v25` (closed meshes never enter: `section_metrics` of v2.4 is returned unchanged):
  1. `detect_open_bottom`: of all boundary components (edges that belong to one triangle) the one whose ground projection encloses the largest area; its median height must be <= max(z_c, 0)
     + 0.10 FL and the area at least half of the footprint outline (`component_pick='lowest'` is the withdrawn first draft: small holes under the toes defeat it).
  2. `footprint_source`: 'plantar' if plantar evidence is given (`footprint`, a function of ground points), else 'none'.
  3. arch rule on IG, D and IG_GB (`arch_cut_mm`: the median height of the arch rim of the closed standing UQ scans, 8.9 / 8.6 / 10.7 mm, constants of the definition): from every open end of the
     section polyline on the medial half walk up the polyline and delete the points below z_arch; at the first height >= z_arch an interpolated point is added and the walk stops.  The walk is
     at most 3 z_arch long (`arch_walk_capped`).  Points that fall inside the plantar footprint are kept.  `girth_open_arch_rule` marks a section where points were deleted.
  4. the convex hull of the section points (and, with plantar evidence, the footprint chord on the floor line, otherwise the remaining points within the contact band projected onto the floor line)
     as in section 6.2; the v2.4 value is always returned as `girth_rim`; width and height are those of the uncut section.
It is the fallback for the case without plantar evidence (the ink-footprint branch is `ink_section.py`), a rule for open meshes whose arch is filled down to the floor, not a general one; where the arch really
touches the floor it cuts too much (UQ fBW: 81-94 % of the feet touch within 4 mm).  It does not meet the criterion of the specification (median |d| <= 0.5, max <= 1.5 mm against the closed mesh) even with the
person's own z_arch: the hull from the cut point to the lateral floor end is shorter than the taut tape of the closed mesh.  `sigma_open` (IG 1.8, D 2.1, IG_GB 2.8 mm) is returned for the sections it handled.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

from .foot_measure import DEFAULTS, _components, plane_section, section_metrics

# arch_cut_mm: z_arch, the vertical height z (not the in-plane height, also for the oblique IG_GB plane) of the arch rim of the closed standing UQ scans (median);
# sigma_open_mm: added to the sigma of a girth taken by this fallback rule (UQ validation, O2 @ n_z < -0.95, RMS of open v2.5 - closed)
# sigma_ink_mm: the same for the ink-footprint branch (validation report 墨印封口规则验证 section 7, dense meshes, openings without a wall: largest RMS over eps 0.5-2.0 and re-steps up to 3 mm / 2 deg IG 0.92, D 1.23,
# IG_GB 0.88, floored at 1.0 by the decision thread 10-17; BG is v2.4 with the footprint chord; not valid for meshes with a wall above the contact band)
OPEN_DEFAULTS = dict(open_z_frac=0.10, open_area_frac=0.5, component_pick='largest', arch_cut_mm=dict(IG=8.9, D=8.6, IG_GB=10.7), walk_factor=3.0, walk_max_mm=None,
                     sigma_open_mm=dict(IG=1.8, D=2.1, IG_GB=2.8), sigma_ink_mm=dict(BG=0.2, IG=1.0, D=1.23, IG_GB=1.0), ink_close_mode='tangent')
FLAG_NOTES = dict(girth_open_arch_rule='fallback rule without plantar evidence (6.2a); too small on flat feet (the inner arch that really touches the floor is deleted)',
                  ink_wall_suspect='the scan closes the arch with a wall that stands away from the ink print: the ink rule cannot give the arch girths (IG, IG_GB withheld; BG is not affected)')

# first draft of 6.2a (vertical 'curtain' under the arch); kept as a diagnostic: the Multiview flanks are not curtains (walk length 0), see the validation report
CURTAIN_DIAG = dict(curtain_angle_deg=15.0, curtain_min_mm=3.0, walk_step_mm=0.5, walk_window_mm=2.0, walk_max_mm=60.0, curtain_max_mm=None)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- mesh level

def boundary_components(V, F):
    """Vertex-index arrays of the connected components of the boundary edges (edges that belong to one triangle only)."""
    nv = len(V)
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    _, inv, cnt = np.unique(e[:, 0].astype(np.int64) * nv + e[:, 1], return_inverse=True, return_counts=True)
    b = e[cnt[inv] == 1]
    if len(b) == 0:
        return []
    b = np.unique(b, axis=0)
    used = np.unique(b)
    idx = {int(v): i for i, v in enumerate(used)}
    r = np.array([idx[int(v)] for v in b[:, 0]])
    c = np.array([idx[int(v)] for v in b[:, 1]])
    n, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(used), len(used))), directed=False)
    return [used[lab == k] for k in range(n)]


def hull_area(xy):
    """Area of the convex hull of 2D points; 0.0 for fewer than 3 points or a degenerate set (collinear or repeated points, e.g. a tiny boundary loop of a 0.3 mm mesh), which Qhull refuses."""
    xy = np.asarray(xy, float)
    if len(xy) < 3:
        return 0.0
    try:
        return float(ConvexHull(xy).volume)
    except QhullError:
        return 0.0


def detect_open_bottom(V, F, L, z0=0.0, params=None):
    """Step 1: (open?, info).  The lowest boundary component must lie at z <= z0 + 0.10 L and its ground projection (convex hull) must cover at least half of the footprint
    area (the hull of the vertices within 0.10 L of the floor)."""
    p = dict(OPEN_DEFAULTS, **(params or {}))
    V = np.asarray(V, float)
    comps = boundary_components(V, np.asarray(F, int))
    info = dict(n_boundary_components=len(comps))
    if not comps:
        return False, info
    if p['component_pick'] == 'largest':          # alternative to the specification: the boundary component that encloses the most ground area
        low = max(comps, key=lambda c: hull_area(V[c, :2]))
    else:
        low = min(comps, key=lambda c: float(np.median(V[c, 2])))
    zmax = float(np.median(V[low, 2]))
    zlim = z0 + p['open_z_frac'] * L
    near = V[V[:, 2] <= zlim]
    ref = hull_area(near[:, :2]) if len(near) >= 3 else np.nan
    area = hull_area(V[low, :2])
    info.update(lowest_component_zmax=zmax, lowest_component_area=float(area), footprint_ref_area=float(ref), lowest_component_vertices=int(len(low)))
    return bool(zmax <= zlim and area >= p['open_area_frac'] * ref), info


# ---------------------------------------------------------------------------------------------------------------------------------------------------- section level

def chain_segments(segs, tol=1e-5):
    """Ordered polylines of the section segments (n, 2, 3): list of dict(points, closed)."""
    key = {}
    nodes = []

    def kid(p):
        k = tuple(np.round(p / tol).astype(np.int64))
        if k not in key:
            key[k] = len(nodes)
            nodes.append(p)
        return key[k]
    edges = [(kid(s[0]), kid(s[1])) for s in segs]
    adj = {}
    for i, (a, b) in enumerate(edges):
        if a == b:
            continue
        adj.setdefault(a, []).append((b, i))
        adj.setdefault(b, []).append((a, i))
    seen = set()
    out = []
    starts = [n for n, v in adj.items() if len(v) == 1] + [n for n in adj]
    for s in starts:
        if all(i in seen for _, i in adj[s]):
            continue
        path, cur, prev_e = [s], s, None
        closed = False
        while True:
            nxt = [(b, i) for b, i in adj[cur] if i not in seen]
            if not nxt:
                break
            b, i = nxt[0]
            seen.add(i)
            path.append(b)
            cur = b
            if b == s:
                closed = True
                break
        if len(path) >= 2:
            out.append(dict(points=np.array([nodes[k] for k in path]), closed=closed))
    return out


def _plane_axes(plane):
    n = np.asarray(plane['normal'], float)
    n = n / np.linalg.norm(n)
    h = np.cross([0.0, 0.0, 1.0], n)
    h /= np.linalg.norm(h)
    ew = np.cross(n, h)
    ew /= np.linalg.norm(ew)
    if ew[2] < 0:
        ew = -ew
    return n, h, ew, float(ew[2])


def _walk_curtain(P, h, ew, ewz, origin, p=None):
    """Diagnostic of the first draft of 6.2a: walk up the polyline P (ordered from the open end E) while it stays within `curtain_angle_deg` of the in-plane vertical.  Returns (length |ET|
    in mm, arc length of T, T); a vertical curtain gives its height, a rounded flank 0."""
    p = dict(CURTAIN_DIAG, **(p or {}))
    l = (P - origin) @ h
    w = np.clip(P[:, 2], 0.0, None) / ewz
    seg = np.hypot(np.diff(l), np.diff(w))
    s = np.r_[0.0, np.cumsum(seg)]
    smax = min(s[-1], p['walk_max_mm'])
    if smax < 2 * p['walk_step_mm']:
        return 0.0, 0.0, P[0]
    grid = np.arange(0.0, smax + 1e-9, p['walk_step_mm'])
    ql, qw = np.interp(grid, s, l), np.interp(grid, s, w)
    k = max(1, int(round(p['walk_window_mm'] / p['walk_step_mm'])))
    tan_max = np.tan(np.radians(p['curtain_angle_deg']))
    ok = lambda dl, dw: dw > 0 and abs(dl) <= tan_max * dw                # noqa: E731
    i = 0
    while i + k < len(grid) and ok(ql[i + k] - ql[i], qw[i + k] - qw[i]):
        i += 1
    j = i
    while j + 1 < len(grid) and ok(ql[j + 1] - ql[j], qw[j + 1] - qw[j]):    # the last single steps up to the corner
        j += 1
    length = float(np.hypot(ql[j] - ql[0], qw[j] - qw[0]))
    if p['curtain_max_mm'] is not None and length > p['curtain_max_mm']:
        j = int(round(p['curtain_max_mm'] / p['walk_step_mm']))
        length = float(np.hypot(ql[j] - ql[0], qw[j] - qw[0]))
    sT = float(grid[j])
    T = np.array([np.interp(sT, s, P[:, c]) for c in range(3)])
    return length, sT, T


def arch_walk(P, z_arch, walk_max, ewz, h, origin):
    """The walk of step 3 on the polyline P ordered from the open end E.  Returns (points kept, deleted vertex mask, capped, deleted length mm).  The length is measured in the plane (l, w = z / ewz)."""
    l = (P - origin) @ h
    w = np.clip(P[:, 2], 0.0, None) / ewz
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(l), np.diff(w)))]
    dead = np.zeros(len(P), bool)
    if P[0, 2] >= z_arch:
        return P, dead, False, 0.0
    for j in range(1, len(P)):
        reach = P[j, 2] >= z_arch
        if not reach and s[j] <= walk_max:
            continue
        seg = max(s[j] - s[j - 1], 1e-12)
        t_r = (z_arch - P[j - 1, 2]) / (P[j, 2] - P[j - 1, 2]) if reach else np.inf
        capped = (not reach) or (s[j - 1] + t_r * seg > walk_max)
        t = (walk_max - s[j - 1]) / seg if capped else t_r
        T = P[j - 1] + t * (P[j] - P[j - 1])
        dead[:j] = True
        return np.vstack([T[None], P[j:]]), dead, bool(capped), float(s[j - 1] + t * seg)
    dead[:] = True                                               # the whole polyline lies below z_arch within the walk limit
    return P[:0], dead, False, float(s[-1])


def section_girth_v25(V, F, plane, L, tag=None, params=None, z_ref=0.0, medial_dir=1, footprint=None, mesh_open=None, z_footprint=None):
    """Girth of the section of (V, F) on `plane` by the rule of 6.2a.  tag is the plane name ('IG', 'D', 'IG_GB': the planes with an arch height in `arch_cut_mm`; others are never cut).
    medial_dir = +1 / -1 is the sign of the in-plane horizontal direction h = z x n that points to the medial side.  footprint: function of the ground points (n, 2) -> bool (plantar evidence), or
    None.  Returns dict(girth, girth_rim, width, height, mesh_open_bottom, footprint_source, girth_open_arch_rule, arch_walk_capped, arch_removed_mm, sigma_open)."""
    p = dict(OPEN_DEFAULTS, **(params or {}))
    q = dict(DEFAULTS)
    fp = q['z_footprint'] if z_footprint is None else z_footprint
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    base = section_metrics(V, F, np.asarray(plane['origin'], float), np.asarray(plane['normal'], float), L, dict(q, z_footprint=fp), [], 'v24', z_ref=z_ref)
    if mesh_open is None:
        mesh_open, _ = detect_open_bottom(V, F, L, max(z_ref, 0.0), p)
    out = dict(girth=base['girth'], girth_rim=base['girth'], width=base['width'], height=base['height'], mesh_open_bottom=bool(mesh_open), footprint_source='plantar' if footprint is not None else 'none',
               girth_open_arch_rule=False, arch_walk_capped=False, arch_removed_mm=None, sigma_open=0.0)
    if not mesh_open or not np.isfinite(base['girth']):
        return out
    origin = np.asarray(plane['origin'], float)
    n, h, ew, ewz = _plane_axes(plane)
    segs = plane_section(V, F, origin, n)
    z_cap = z_ref + q['z_cap_frac'] * L
    segs = segs[segs[:, :, 2].min(1) <= z_cap]
    lab = _components(segs)
    keep = np.ones(len(segs), bool)
    for c in np.unique(lab):
        sel = lab == c
        if segs[sel][:, :, 2].min() > z_ref + q['leg_component_zmin_frac'] * L:
            keep[sel] = False
    segs = segs[keep]
    z0 = max(z_ref, 0.0)
    lines = chain_segments(segs)
    l_all = (np.vstack([c['points'] for c in lines]) - origin) @ h
    lmid = 0.5 * (l_all.min() + l_all.max())
    z_arch = p['arch_cut_mm'].get(tag) if tag is not None else None
    walk_max = p['walk_max_mm'] if p['walk_max_mm'] is not None else (p['walk_factor'] * z_arch if z_arch is not None else None)
    new_end = []
    removed = 0.0
    capped = False
    if z_arch is not None:
        for c in lines:
            if c['closed']:
                continue
            P = c['points']
            for end in (0, 1):
                if len(P) < 2:
                    break
                Q = P if end == 0 else P[::-1]
                if medial_dir * (float((Q[0] - origin) @ h) - lmid) <= 0:
                    continue
                Qn, dead, cp, wl = arch_walk(Q, z_arch, walk_max, ewz, h, origin)
                if not dead.any():
                    continue
                if footprint is not None and dead.any():                      # points inside the plantar footprint are kept
                    inside = np.asarray(footprint(Q[:, :2]), bool)
                    Qn = np.vstack([Qn, Q[dead & inside]]) if (dead & inside).any() else Qn
                    P = Qn if end == 0 else Qn[::-1]
                else:
                    P = Qn if end == 0 else Qn[::-1]
                if len(Qn) and not (Qn[0] == Q[0]).all():
                    new_end.append(Qn[0])
                c['points'] = P
                removed += wl
                capped |= cp
    out['girth_open_arch_rule'] = bool(removed > 0)
    out['arch_walk_capped'] = bool(capped)
    out['arch_removed_mm'] = float(removed) if removed > 0 else None
    out['sigma_open'] = float(p['sigma_open_mm'].get(tag, 0.0)) if (tag is not None and footprint is None) else 0.0
    pts = np.vstack([c['points'] for c in lines if len(c['points'])])
    l = (pts - origin) @ h
    zs = np.clip(pts[:, 2], 0.0, None)
    if footprint is not None:
        grid = np.linspace(l_all.min(), l_all.max(), int((l_all.max() - l_all.min()) / 0.25) + 2)
        w0 = -origin[2] / ew[2]
        xy = origin[:2][None] + grid[:, None] * h[:2][None] + w0 * ew[:2][None]
        cl = grid[np.asarray(footprint(xy), bool)]
        cpts = np.array([[cl.min(), 0.0], [cl.max(), 0.0]]) if len(cl) else np.zeros((0, 2))
    else:
        contact = zs <= z0 + fp
        for T in new_end:
            contact &= ~(np.linalg.norm(pts - T, axis=1) < 1e-9)
        cpts = np.c_[l[contact], np.zeros(int(contact.sum()))]
    qq = np.vstack([np.c_[l, zs / ewz], cpts])
    out['girth'] = float(ConvexHull(qq).area) if len(np.unique(qq, axis=0)) >= 3 else np.nan
    return out


def apply_open_bottom(out, V, F, planes, L, z_ref, ax, medial_sign, footprint=None, params=None, z_footprint=None):
    """6.2a inside `measure_foot` (opt-in, spec v2.5): if (V, F) has an open bottom (`detect_open_bottom`) replace out['BG'], out['IG'], out['IG_GB'] by the girth of the open rule and return
    (info, flags); a closed mesh is left exactly as v2.4 made it.  footprint: an `ink_section.Footprint` in the scene frame (the ink print registered with the S1 coordinates) -> branch
    `footprint_source = 'ink'` (far low points deleted on the medial half of IG / D / IG_GB, BG as v2.4 with the footprint chord, no z_arch); None -> the fallback of 6.2a (`z_arch` walk, `sigma_open`).
    info: mesh_open_bottom, footprint_source, rule, girth_rim (the v2.4 values), sigma (mm, per girth), n_far_deleted, arch_fill_suspected (ink; information only), ink_wall (ink; per plane the `wall_features` and `suspect`), withheld (ink; the girths that `ink_wall_suspect` took away: IG, IG_GB), arch_rule and
    arch_walk_capped (fallback), notes.  The planes are those of `measure_foot` ('ball', '50', 'ig_gb'); D is not an output of `measure_foot`."""
    p = dict(OPEN_DEFAULTS, **(params or {}))
    zf = DEFAULTS['z_footprint'] if z_footprint is None else z_footprint
    mesh_open, det = detect_open_bottom(V, F, L, max(z_ref, 0.0), p)
    info = dict(mesh_open_bottom=bool(mesh_open), footprint_source='ink' if footprint is not None else 'none', rule=None, girth_rim={}, sigma={}, n_far_deleted={}, arch_fill_suspected={},
                arch_rule={}, arch_walk_capped={}, notes={}, detect=det, ink_wall={}, withheld=[])
    flags = []
    if not mesh_open:
        if footprint is not None:
            flags.append('footprint_ignored_closed_mesh')
        return info, flags
    flags.append('mesh_open_bottom')
    info['rule'] = 'ink' if footprint is not None else 'z_arch'
    perp = np.array([-ax[1], ax[0]])
    if footprint is not None:
        from .ink_section import girth_ink, open_section_points, remove_ground, wall_features, wall_suspect
        Fg = remove_ground(V, F, 0.0, 0.5)
    for tag, key in (('BG', 'ball'), ('IG', '50'), ('IG_GB', 'ig_gb')):
        plane = planes.get(key)
        if plane is None or not np.isfinite(out.get(tag, np.nan)):
            continue
        n, h, ew, ewz = _plane_axes(plane)
        md = 1 if float(h[:2] @ (medial_sign * perp)) > 0 else -1
        if footprint is None:
            r = section_girth_v25(V, F, plane, L, tag=tag, params=p, z_ref=z_ref, medial_dir=md, mesh_open=True, z_footprint=zf)
            g, sigma = r['girth'], r['sigma_open']
            info['arch_rule'][tag], info['arch_walk_capped'][tag] = bool(r['girth_open_arch_rule']), bool(r['arch_walk_capped'])
            if r['girth_open_arch_rule']:
                flags.append(f'girth_open_arch_rule:{tag}')
                info['notes'][f'girth_open_arch_rule:{tag}'] = FLAG_NOTES['girth_open_arch_rule']
            if r['arch_walk_capped']:
                flags.append(f'arch_walk_capped:{tag}')
        else:
            sec = open_section_points(V, Fg, plane, L, z_ref)
            if sec is None:
                continue
            r = girth_ink(sec, footprint, z_ref=z_ref, z_footprint=zf, tag=tag, medial_dir=md, far_scope='arch_medial', close_mode=p['ink_close_mode'])
            g, sigma = r['girth'], p['sigma_ink_mm'].get(tag, 0.0)
            info['n_far_deleted'][tag], info['arch_fill_suspected'][tag] = int(r['n_deleted']), bool(r['arch_fill_suspected'])
            if r['arch_fill_suspected']:
                flags.append(f'arch_fill_suspected:{tag}')              # information only: also fires on closed low arches (28 % of the UQ feet at IG)
            wf = wall_features(sec, footprint, z_ref=z_ref, z_footprint=zf, tag=tag, medial_dir=md)
            info['ink_wall'][tag] = dict({k: float(v) for k, v in wf.items()}, suspect=wall_suspect(wf, p))
        if not np.isfinite(g):
            continue
        info['girth_rim'][tag] = float(out[tag])
        info['sigma'][tag] = float(sigma)
        out[tag] = float(g)
    if footprint is not None and any(w['suspect'] for w in info['ink_wall'].values()):
        # a wall breaks the ink rule on every arch plane of the scan: the girths are not given (the v2.4 values stay in info['girth_rim']), BG is not affected
        flags.append('ink_wall_suspect')
        info['notes']['ink_wall_suspect'] = FLAG_NOTES['ink_wall_suspect']
        for tag in ('IG', 'IG_GB'):
            if tag in info['girth_rim']:
                out[tag] = float('nan')
                info['sigma'][tag] = float('nan')
                info['withheld'].append(tag)
    return info, flags
