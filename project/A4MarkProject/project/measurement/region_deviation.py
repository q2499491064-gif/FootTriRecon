"""Regional signed surface deviation of a reconstructed foot mesh against its reference scan (closed-loop route, phase 1; plan in project-files
`deviation_map_acceptance/表面偏差色图_验收方案讨论_20261023.md`).  Reported only, no line: the per-zone numbers feed the shoe-cavity simulation (part 2) as
"mean bias + spread + P95 + far-point share", the scan-against-scan run of the same code gives the noise floor beside them.

    distance     exact point-to-triangle distance (`closest_on_surface`), signed by the reference normal at the reference point: + = the mesh lies outside the scan
                 (too fat), - = inside (too thin).  Normals are the area-weighted vertex normals interpolated at the point, oriented outward (`outward_normals`, away from the
                 centre of the cross-section; the share of agreeing vertices is in qc).
    directions   scan_to_mesh: area-uniform samples of the valid scan surface, distance to the mesh (primary: anchored on the foot, so zones and maps are the same
                 for every method, and missing mesh surface shows); mesh_to_scan: area-uniform samples of the mesh, distance to the scan surface, kept where the
                 closest scan point is valid.  Both are area-weighted by construction (uniform sampling, fixed seed).
    valid scan   heights above the plantar contact z_c of the scan in [z_lo, z_hi] (4 mm contact band, as the edge-bias contact rule; 85 mm, below the ankle cut),
                 not plantar-facing (n_z > sole_nz), farther than boundary_mm from an open edge of the scan (sole opening, ankle cut, holes).  Nothing is cut by
                 distance: points farther than far_mm are kept in every statistic and counted (`far_frac`).
    zones        on the scan, from its own spec-v2.5 frame (`foot_frame`: axis heel->toe, pternion s0, FL, medial side), u = (s - s0) / FL:
                 toe u > 0.80; heel u <= 0.20; dorsum 0.20 < u <= 0.80 with n_z >= 0.6; forefoot 0.62 < u <= 0.80 (sides); waist_medial / waist_lateral
                 0.20 < u <= 0.62 (sides, by the sign of the normal's medial component).  mth1 (first metatarsal head, hallux valgus, exploratory) overlaps the
                 others: 0.64 < u <= 0.80, side wall facing medial (n_med >= 0.5).
    registration r0: none (the inputs share a frame: the scan put into the photo world by the paper sheet, `scripts/e0_register_scan.py`; the shape plays no part);
                 planar: ICP over yaw and x, y only, z kept (both floors are z = 0), started from r0; rigid: ICP over all six. No scale ever.  The ICP moves a
                 dense sample of the valid scan onto a dense sample of the mesh and is then inverted (the mesh is complete, the scan has holes); pairs beyond
                 icp_reject_mm are dropped.
    corr length  `corr_length_mm` of the scan_to_mesh deviations, per zone and whole: the zone mean is taken off, the empirical correlogram
                 rho(h) = 1 - gamma(h) / var over 3D point distance h (semivariogram gamma, 2.5 mm bins, at most corr_n points per zone) and the distance where rho
                 first falls below 1/e (linear between bins; None if not within corr_hmax).  It describes the point scatter only (sd within one group); the zone bias
                 itself is constant over the zone.  Taking the zone mean off biases it low as it nears the zone size: on a known Gaussian field within 10 % up to
                 10 mm, about -20 % at 16 mm and -30 % at 24 mm (tests/test_region_deviation.py).

numpy + scipy only.
"""
import numpy as np
from scipy.spatial import cKDTree

from .chamfer import closest_point_on_triangles

VERSION = 'region_deviation-1'
ZONES = ('toe', 'forefoot', 'dorsum', 'waist_medial', 'waist_lateral', 'heel')
EXTRA_ZONES = ('mth1',)
DEFAULTS = dict(n=40000, seed=0, z_lo=4.0, z_hi=85.0, sole_nz=-0.7, boundary_mm=3.0, far_mm=10.0, taus=(1.0, 2.0, 3.0),
                u_heel=0.20, u_waist=0.62, u_toe=0.80, dorsum_nz=0.6, mth1_u=(0.64, 0.80), mth1_nmed=0.5,
                icp_iters=60, icp_reject_mm=10.0, icp_dense=3, corr_n=2500, corr_bin=2.5, corr_hmax=60.0)


# ---------------------------------------------------------------- geometry

def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(n, axis=1)
    return n / np.maximum(2 * area, 1e-12)[:, None], area


def vertex_normals(V, F):
    n, area = face_normals(V, F)
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], n * area[:, None])
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]


def outward_normals(V, F, z_band=(5.0, 60.0), bin_mm=10.0):
    """Vertex normals turned outward, with the share of vertices that agree.  Outward = away from the centre of the foot's cross-section: the vertices in
    a height band (the leg and the sole are left out) are binned along their principal horizontal axis, and each is compared with the centroid of its bin.
    The top of the mesh is no guide (a scan with its leg is mostly vertical there).  Returns (normals, flipped, agree_frac)."""
    vn = vertex_normals(V, F)
    z0 = V[:, 2].min()
    band = (V[:, 2] >= z0 + z_band[0]) & (V[:, 2] <= z0 + z_band[1])
    P = V[band] if band.sum() >= 50 else V
    N = vn[band] if band.sum() >= 50 else vn
    xy = P[:, :2] - P[:, :2].mean(0)
    w, U = np.linalg.eigh(xy.T @ xy)
    s = xy @ U[:, -1]
    b = np.floor((s - s.min()) / bin_mm).astype(int)
    cen = np.zeros((b.max() + 1, 3))
    cnt = np.bincount(b, minlength=len(cen)).astype(float)
    for k in range(3):
        cen[:, k] = np.bincount(b, weights=P[:, k], minlength=len(cen)) / np.maximum(cnt, 1)
    vote = np.sign(((P - cen[b]) * N).sum(1))
    flipped = bool(vote.mean() < 0)
    agree = float((vote == (-1 if flipped else 1)).mean())
    return (-vn if flipped else vn), flipped, agree


def barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-20, 1.0, d00 * d11 - d01 * d01)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    return np.clip(np.c_[1 - w1 - w2, w1, w2], 0.0, 1.0)


def interp_normal(V, F, vn, face, q):
    w = barycentric(q, V[F[face, 0]], V[F[face, 1]], V[F[face, 2]])
    n = (w[:, :, None] * vn[F[face]]).sum(1)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def sample_faces(V, F, faces, n, rng):
    """Area-uniform points on the given faces: (points, face index)."""
    tri = V[F[faces]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(faces), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    t = tri[pick]
    return t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0]), faces[pick]


def closest_on_surface(points, V, F, chunk=4000):
    """Exact closest point on the triangles (V, F) for each point: (distance, closest point, face).  Same search as `chamfer.point_to_surface`
    (upper bound from the nearest anchors, then every radius class of triangles that can beat it), keeping the winner."""
    tri = V[F]
    cen = tri.mean(1)
    rad = np.linalg.norm(tri - cen[:, None, :], axis=2).max(1)
    anchors = np.vstack([cen, tri[:, 0], tri[:, 1], tri[:, 2]])
    owner = np.tile(np.arange(len(F)), 4)
    anchor_tree = cKDTree(anchors)
    base = max(float(np.median(rad)), 1e-9)
    cls = np.clip(np.ceil(np.log2(np.maximum(rad, 1e-12) / base)), 0, None).astype(int)
    trees = [(base * 2.0 ** j, np.flatnonzero(cls == j), cKDTree(cen[cls == j])) for j in np.unique(cls)]
    dist, close, face = np.empty(len(points)), np.empty((len(points), 3)), np.empty(len(points), int)
    for s in range(0, len(points), chunk):
        pts = points[s:s + chunk]
        m = len(pts)
        _, nn = anchor_tree.query(pts, k=4)
        best, bq, bf = np.full(m, np.inf), np.zeros((m, 3)), np.zeros(m, int)
        for j in range(nn.shape[1]):
            f = owner[nn[:, j]]
            t = tri[f]
            q = closest_point_on_triangles(pts, t[:, 0], t[:, 1], t[:, 2])
            d = np.linalg.norm(pts - q, axis=1)
            w = d < best
            best[w], bq[w], bf[w] = d[w], q[w], f[w]
        ub = best.copy()
        for radius, ids, tree in trees:
            lists = tree.query_ball_point(pts, ub + radius + 1e-9)
            counts = np.fromiter((len(l) for l in lists), int, m)
            if not counts.any():
                continue
            pi = np.repeat(np.arange(m), counts)
            fi = ids[np.concatenate([np.asarray(l, int) for l in lists if len(l)])]
            t = tri[fi]
            q = closest_point_on_triangles(pts[pi], t[:, 0], t[:, 1], t[:, 2])
            d = np.linalg.norm(pts[pi] - q, axis=1)
            order = np.lexsort((d, pi))                       # per point, the nearest candidate first
            first = order[np.r_[True, pi[order][1:] != pi[order][:-1]]]
            p_id = pi[first]
            w = d[first] < best[p_id]
            best[p_id[w]], bq[p_id[w]], bf[p_id[w]] = d[first][w], q[first][w], fi[first][w]
        dist[s:s + m], close[s:s + m], face[s:s + m] = best, bq, bf
    return dist, close, face


def boundary_points(V, F, step=0.5):
    """Points every `step` mm along the open edges of the mesh (edges used by one face)."""
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    b = uniq[cnt == 1]
    if not len(b):
        return np.zeros((0, 3))
    a, c = V[b[:, 0]], V[b[:, 1]]
    k = np.maximum(np.ceil(np.linalg.norm(c - a, axis=1) / step).astype(int), 1)
    t = np.concatenate([np.arange(n) / n for n in k])
    i = np.repeat(np.arange(len(b)), k)
    return a[i] + t[:, None] * (c[i] - a[i])


# ---------------------------------------------------------------- foot frame and zones

def foot_frame(V, F, side, params=None):
    """The spec-v2.5 frame of the scan: dict(axis (2,), medial (2,), s0, FL, z_c, side).  side 'L' / 'R'."""
    from .foot_measure import measure_foot
    m = measure_foot(V, F, footedness='left' if side.upper().startswith('L') else 'right', params=params)
    ax = np.asarray(m['axis']['direction'], float)
    medial = m['medial_sign'] * np.array([-ax[1], ax[0]])
    s0 = float(np.asarray(m['landmarks']['pternion'])[:2] @ ax)
    return dict(axis=ax.tolist(), medial=medial.tolist(), s0=s0, FL=float(m['FL']), z_c=float(m['qc']['floor_offset']), side=side.upper()[0])


def zone_labels(points, normals, frame, p):
    """Zone name of each point (ZONES) and the mth1 mask."""
    ax, med = np.asarray(frame['axis']), np.asarray(frame['medial'])
    u = (points[:, :2] @ ax - frame['s0']) / frame['FL']
    nmed = normals[:, :2] @ med
    nz = normals[:, 2]
    lab = np.where(u > p['u_toe'], 'toe',
          np.where(u <= p['u_heel'], 'heel',
          np.where(nz >= p['dorsum_nz'], 'dorsum',
          np.where(u > p['u_waist'], 'forefoot',
          np.where(nmed >= 0, 'waist_medial', 'waist_lateral')))))
    mth1 = (u > p['mth1_u'][0]) & (u <= p['mth1_u'][1]) & (nz < p['dorsum_nz']) & (nmed >= p['mth1_nmed'])
    return lab, mth1, u


def valid_scan_points(points, normals, frame, btree, p):
    h = points[:, 2] - frame['z_c']
    ok = (h >= p['z_lo']) & (h <= p['z_hi']) & (normals[:, 2] > p['sole_nz'])
    if btree is not None:
        ok &= btree.query(points, distance_upper_bound=p['boundary_mm'])[0] > p['boundary_mm']
    return ok


# ---------------------------------------------------------------- registration

def _procrustes(a, b, planar):
    ca, cb = a.mean(0), b.mean(0)
    if planar:
        A, B = a[:, :2] - ca[:2], b[:, :2] - cb[:2]
        ang = np.arctan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
        R = np.eye(3)
        R[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
        t = np.r_[cb[:2] - R[:2, :2] @ ca[:2], 0.0]
        return R, t
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def trimmed_icp(src, dst, planar, iters=60, reject_mm=10.0, tol=1e-6):
    """Point-to-point ICP moving `src` onto `dst`; pairs farther than `reject_mm` are dropped each round.  A fixed distance, not a quantile: a quantile
    trim drifts on a uniform offset (every pair is equally far, the trim keeps those a shift brings closer).  Returns (R, t, rms, rounds)."""
    tree = cKDTree(dst)
    R, t = np.eye(3), np.zeros(3)
    prev, rms, k = np.inf, np.inf, 0
    for k in range(1, iters + 1):
        moved = src @ R.T + t
        d, j = tree.query(moved)
        cut = d <= reject_mm
        rms = float(np.sqrt((d[cut] ** 2).mean()))
        dR, dt = _procrustes(moved[cut], dst[j[cut]], planar)
        R, t = dR @ R, dR @ t + dt
        if prev - rms < tol:
            break
        prev = rms
    return R, t, rms, k


# ---------------------------------------------------------------- statistics

def stats(d, p):
    d = np.asarray(d, float)
    if not len(d):
        return dict(n=0)
    a = np.abs(d)
    out = dict(n=int(len(d)), mean=float(d.mean()), sd=float(d.std(ddof=1)) if len(d) > 1 else 0.0, rms=float(np.sqrt((d ** 2).mean())),
               p95_abs=float(np.quantile(a, 0.95)), median=float(np.median(d)), far_frac=float((a > p['far_mm']).mean()))
    out.update({f'within_{t:g}mm': float((a <= t).mean()) for t in p['taus']})
    return out


def corr_length(points, d, p, rng):
    """Distance (mm) where the correlation of the deviations (mean removed) first falls below 1/e; see the module docstring."""
    from scipy.spatial.distance import pdist
    if len(d) < 50:
        return None
    if len(d) > p['corr_n']:
        i = rng.choice(len(d), p['corr_n'], replace=False)
        points, d = points[i], d[i]
    r = d - d.mean()
    var = r.var()
    if var <= 0:
        return None
    h = pdist(points)
    g = 0.5 * pdist(r[:, None], 'sqeuclidean')
    edges = np.arange(0.0, p['corr_hmax'] + p['corr_bin'], p['corr_bin'])
    k = np.digitize(h, edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    cnt = np.bincount(k[ok], minlength=len(edges) - 1)
    gam = np.bincount(k[ok], weights=g[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    use = cnt >= 30
    mid, rho = np.r_[0.0, mid[use]], np.r_[1.0, 1.0 - gam[use] / var]
    below = np.flatnonzero(rho < np.exp(-1))
    if not len(below):
        return None
    j = below[0]
    return float(mid[j - 1] + (rho[j - 1] - np.exp(-1)) / (rho[j - 1] - rho[j]) * (mid[j] - mid[j - 1]))


def tolerance_curve(d, taus=np.arange(0.0, 5.01, 0.25)):
    a = np.abs(np.asarray(d, float))
    return [[float(t), float((a <= t).mean()) if len(a) else None] for t in taus]


# ---------------------------------------------------------------- main entry

def evaluate(Vs, Fs, Vm, Fm, side, modes=('r0', 'planar', 'rigid'), frame=None, params=None, keep_samples=False):
    """Deviation of the mesh (Vm, Fm) from the scan (Vs, Fs), both mm, same frame (floor z = 0).  Returns dict(version, params, frame, qc, modes={mode: ...})."""
    p = dict(DEFAULTS)
    p.update(params or {})
    Vs, Vm = np.asarray(Vs, float), np.asarray(Vm, float)
    Fs, Fm = np.asarray(Fs, int), np.asarray(Fm, int)
    frame = frame or foot_frame(Vs, Fs, side)
    vns, flip_s, agree_s = outward_normals(Vs, Fs)
    vnm, flip_m, agree_m = outward_normals(Vm, Fm)
    bp = boundary_points(Vs, Fs)
    btree = cKDTree(bp) if len(bp) else None
    rng = np.random.default_rng(p['seed'])

    # scan samples: area-uniform over faces whose centroid is in a loose height band, then the exact validity per point
    cen_h = Vs[Fs].mean(1)[:, 2] - frame['z_c']
    faces = np.flatnonzero((cen_h >= p['z_lo'] - 2) & (cen_h <= p['z_hi'] + 2))
    ps, fs = sample_faces(Vs, Fs, faces, int(p['n'] * 1.6), rng)
    ns = interp_normal(Vs, Fs, vns, fs, ps)
    ok = valid_scan_points(ps, ns, frame, btree, p)
    ps, fs, ns = ps[ok][:p['n']], fs[ok][:p['n']], ns[ok][:p['n']]
    zs, mth1_s, us = zone_labels(ps, ns, frame, p)
    dense, fd = sample_faces(Vs, Fs, faces, int(p['n'] * p['icp_dense']), rng)
    dense = dense[valid_scan_points(dense, interp_normal(Vs, Fs, vns, fd, dense), frame, btree, p)]
    pm0, _ = sample_faces(Vm, Fm, np.arange(len(Fm)), p['n'], rng)
    mesh_dense = None

    out = dict(version=VERSION, params={k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}, frame=frame,
               qc=dict(scan_normals_flipped=flip_s, mesh_normals_flipped=flip_m, scan_normals_agree=agree_s, mesh_normals_agree=agree_m, n_scan_samples=int(len(ps)), n_boundary_points=int(len(bp)),
                       scan_valid_frac_of_band=float(ok.mean())), modes={})
    for mode in modes:
        if mode == 'r0':
            R, t, reg = np.eye(3), np.zeros(3), dict(kind='r0')
        else:
            if mesh_dense is None:
                mesh_dense, _ = sample_faces(Vm, Fm, np.arange(len(Fm)), int(p['n'] * p['icp_dense']), rng)
            # the valid scan moved onto the mesh, then inverted: every valid scan point has its counterpart on a complete mesh, while mesh points
            # facing the scan's holes have none
            Ri, ti, rms, rounds = trimmed_icp(dense, mesh_dense, planar=(mode == 'planar'), iters=p['icp_iters'], reject_mm=p['icp_reject_mm'])
            R, t = Ri.T, -Ri.T @ ti
            ax = np.asarray(frame['axis'])
            reg = dict(kind=mode, R=R.tolist(), t=t.tolist(), rms=rms, rounds=rounds, yaw_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
                       shift_along_axis_mm=float(t[:2] @ ax), shift_across_mm=float(t[:2] @ np.asarray(frame['medial'])), shift_z_mm=float(t[2]))
        VmR = Vm @ R.T + t
        vnR = vnm @ R.T
        # scan -> mesh (primary)
        d1, q1, f1 = closest_on_surface(ps, VmR, Fm)
        s1 = np.sign(((q1 - ps) * ns).sum(1)) * d1
        # mesh -> scan
        pm = pm0 @ R.T + t
        d2, q2, f2 = closest_on_surface(pm, Vs, Fs)
        nq = interp_normal(Vs, Fs, vns, f2, q2)
        keep2 = valid_scan_points(q2, nq, frame, btree, p)
        s2 = (np.sign(((pm - q2) * nq).sum(1)) * d2)[keep2]
        z2, mth1_2, _ = zone_labels(q2[keep2], nq[keep2], frame, p)
        zones = {}
        crng = np.random.default_rng(p['seed'] + 1)
        resid = s1.copy()                                      # deviations about their zone mean, for the whole-foot correlation length
        for z in ZONES:
            m = zs == z
            zones[z] = dict(scan_to_mesh=stats(s1[m], p), mesh_to_scan=stats(s2[z2 == z], p))
            zones[z]['scan_to_mesh']['corr_length_mm'] = corr_length(ps[m], s1[m], p, crng)
            if m.any():
                resid[m] -= s1[m].mean()
        zones['mth1'] = dict(scan_to_mesh=stats(s1[mth1_s], p), mesh_to_scan=stats(s2[mth1_2], p))
        zones['mth1']['scan_to_mesh']['corr_length_mm'] = corr_length(ps[mth1_s], s1[mth1_s], p, crng)
        whole = dict(scan_to_mesh=dict(stats(s1, p), corr_length_mm=corr_length(ps, resid, p, crng)), mesh_to_scan=stats(s2, p), tolerance_curve_scan_to_mesh=tolerance_curve(s1),
                     mesh_compared_frac=float(keep2.mean()))
        for tau in p['taus']:
            prec, rec = float((np.abs(s2) <= tau).mean()), float((np.abs(s1) <= tau).mean())
            whole[f'fscore_{tau:g}mm'] = dict(precision=prec, recall=rec, f=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)
        whole['chamfer_p2s_mean'] = float(0.5 * (d1.mean() + np.abs(s2).mean()))
        res = dict(registration=reg, zones=zones, whole=whole)
        if keep_samples:
            res['samples'] = dict(scan_points=ps, scan_d=s1, scan_zone=zs, scan_u=us, mesh_points=pm[keep2], mesh_d=s2)
        out['modes'][mode] = res
    if 'r0' in out['modes'] and len(out['modes']) > 1:                    # what a shape fit would have absorbed
        base = out['modes']['r0']['zones']
        out['absorbed_by_registration'] = {m: {z: (base[z]['scan_to_mesh'].get('mean', np.nan) - out['modes'][m]['zones'][z]['scan_to_mesh'].get('mean', np.nan))
                                               for z in ZONES + EXTRA_ZONES} for m in out['modes'] if m != 'r0'}
    return out


def sigma_r_block(result, mode='r0', direction='scan_to_mesh'):
    """The per-zone input of the shoe-cavity simulation: dict(zone -> mean bias, SD, P95 |d|, far share, n) of one result."""
    z = result['modes'][mode]['zones']
    return {k: dict(bias=v[direction].get('mean'), sd=v[direction].get('sd'), p95_abs=v[direction].get('p95_abs'),
                    far_frac=v[direction].get('far_frac'), n=v[direction].get('n'),
                    corr_length_mm=v[direction].get('corr_length_mm')) for k, v in z.items()}
