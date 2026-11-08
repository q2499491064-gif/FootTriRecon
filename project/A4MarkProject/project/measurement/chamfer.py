"""Chamfer evaluation of a fitted foot mesh against its scan (spec-v1 section 10, FOCUS protocol).

Both meshes (mm) are cut at z = 100 mm, plantar (sole) faces are excluded, each side is sampled
uniformly by area (10,000 points), and the bidirectional nearest-neighbour distances are reported as
mean / median / RMSE. Optional rigid ICP (no scale) removes a residual pose offset first.

Two independent point samples of the same surface are not at distance zero (the point-to-point "noise floor"
is about half the sample spacing, ~1 mm at 10,000 points on a foot). `chamfer` therefore also returns the
point-to-surface distance (sampled points of one mesh to the exact triangles of the other), which has no
sampling floor, and `noise_floor` measures the point-to-point floor of one mesh against itself.
numpy + scipy only.
"""
import numpy as np
from scipy.spatial import cKDTree


def face_geometry(V, F):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    nz = n[:, 2] / np.maximum(2 * area, 1e-12)
    return tri.mean(1), nz, area


def evaluation_faces(V, F, z_cut=100.0, sole_z=5.0, sole_nz=-0.7):
    """Faces kept for Chamfer: centroid below z_cut, not plantar (low and facing down)."""
    cen, nz, area = face_geometry(V, F)
    keep = (cen[:, 2] <= z_cut) & ~((cen[:, 2] < sole_z) & (nz < sole_nz)) & (area > 0)
    return F[keep]


def sample_surface(V, F, n, rng):
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    idx = rng.choice(len(F), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    t = tri[idx]
    return t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0])


def rigid_icp(src, dst, iters=50, tol=1e-5):
    """Point-to-point ICP, rotation + translation only. Returns (R, t, rms) with src @ R.T + t ~ dst."""
    tree = cKDTree(dst)
    R, t = np.eye(3), np.zeros(3)
    prev = np.inf
    for _ in range(iters):
        moved = src @ R.T + t
        d, j = tree.query(moved)
        rms = float(np.sqrt((d ** 2).mean()))
        if prev - rms < tol:
            break
        prev = rms
        a, b = moved - moved.mean(0), dst[j] - dst[j].mean(0)
        U, _, Vt = np.linalg.svd(a.T @ b)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        dR = Vt.T @ D @ U.T
        dt = dst[j].mean(0) - dR @ moved.mean(0)
        R, t = dR @ R, dR @ t + dt
    return R, t, prev


def closest_point_on_triangles(p, a, b, c):
    """Closest points (m,3) on triangles (a, b, c) (each (m,3)) to points p (m,3); Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    q = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, value):
        nonlocal done
        m = mask & ~done
        q[m] = value[m]
        done |= m

    put((d1 <= 0) & (d2 <= 0), a)                                                   # vertex A
    put((d3 >= 0) & (d4 <= d3), b)                                                  # vertex B
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / np.where(d1 - d3 == 0, 1, d1 - d3))[:, None] * ab)   # edge AB
    put((d6 >= 0) & (d5 <= d6), c)                                                  # vertex C
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / np.where(d2 - d6 == 0, 1, d2 - d6))[:, None] * ac)   # edge AC
    den = (d4 - d3) + (d5 - d6)
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + ((d4 - d3) / np.where(den == 0, 1, den))[:, None] * (c - b))  # edge BC
    tot = va + vb + vc
    inv = 1.0 / np.where(tot == 0, 1, tot)
    put(~done, a + (vb * inv)[:, None] * ab + (vc * inv)[:, None] * ac)             # interior
    return q


def point_to_surface(points, V, F, chunk=5000):
    """Exact distance from each point to the triangles (V, F).

    An upper bound comes from the triangles owning the nearest centroid/vertex anchors. A triangle with bounding-sphere
    radius r whose true distance to p is below that bound has its centroid within bound + r of p, so querying, for every
    radius class (r <= base * 2^j), the centroids within bound + base * 2^j finds every triangle that can beat the bound.
    The result is exact for any mesh, however uneven its triangle sizes; for scan-like meshes it needs a few dozen
    triangle tests per point.
    """
    tri = V[F]
    cen = tri.mean(1)
    rad = np.linalg.norm(tri - cen[:, None, :], axis=2).max(1)
    anchors = np.vstack([cen, tri[:, 0], tri[:, 1], tri[:, 2]])
    owner = np.tile(np.arange(len(F)), 4)
    anchor_tree = cKDTree(anchors)
    base = max(float(np.median(rad)), 1e-9)
    cls = np.clip(np.ceil(np.log2(np.maximum(rad, 1e-12) / base)), 0, None).astype(int)
    trees = []
    for j in np.unique(cls):
        ids = np.flatnonzero(cls == j)
        trees.append((base * 2.0 ** j, ids, cKDTree(cen[ids])))
    out = np.empty(len(points))
    for s in range(0, len(points), chunk):
        pts = points[s:s + chunk]
        _, nn = anchor_tree.query(pts, k=4)
        best = np.full(len(pts), np.inf)
        for j in range(nn.shape[1]):
            t = tri[owner[nn[:, j]]]
            best = np.minimum(best, np.linalg.norm(pts - closest_point_on_triangles(pts, t[:, 0], t[:, 1], t[:, 2]), axis=1))
        ub = best.copy()
        for radius, ids, tree in trees:
            lists = tree.query_ball_point(pts, ub + radius + 1e-9)
            counts = np.fromiter((len(l) for l in lists), int, len(pts))
            nz = counts > 0
            if not nz.any():
                continue
            pi = np.repeat(np.arange(len(pts)), counts)
            t = tri[ids[np.concatenate([np.asarray(l, int) for l in lists if len(l)])]]
            d = np.linalg.norm(pts[pi] - closest_point_on_triangles(pts[pi], t[:, 0], t[:, 1], t[:, 2]), axis=1)
            starts = (np.cumsum(counts) - counts)[nz]
            best[nz] = np.minimum(best[nz], np.minimum.reduceat(d, starts))
        out[s:s + chunk] = best
    return out


def _stats(d):
    return dict(mean=float(d.mean()), median=float(np.median(d)), rmse=float(np.sqrt((d ** 2).mean())))


def noise_floor(V, F, n=10000, seed=0, z_cut=100.0):
    """Point-to-point Chamfer of a mesh against an independent resample of itself (the metric's sampling floor)."""
    return chamfer(V, F, V, F, n=n, seed=seed, z_cut=z_cut)


def chamfer(V_a, F_a, V_b, F_b, n=10000, seed=0, align=False, z_cut=100.0):
    """Symmetric Chamfer between two meshes in mm. Returns dict(mean, median, rmse, a_to_b, b_to_a, [icp_rms, icp_shift])."""
    rng = np.random.default_rng(seed)
    pa = sample_surface(V_a, evaluation_faces(V_a, F_a, z_cut), n, rng)
    pb = sample_surface(V_b, evaluation_faces(V_b, F_b, z_cut), n, rng)
    out = {}
    if align:
        # register against a denser sampling of the target: with equally sparse clouds the sampling noise floor
        # (about half the point spacing) stops ICP early
        dense = sample_surface(V_b, evaluation_faces(V_b, F_b, z_cut), 6 * n, rng)
        R, t, rms = rigid_icp(pa, dense, iters=100, tol=1e-6)
        pa = pa @ R.T + t
        out.update(icp_rms=rms, icp_shift=float(np.linalg.norm(t)))
    d_ab = cKDTree(pb).query(pa)[0]
    d_ba = cKDTree(pa).query(pb)[0]
    both = np.concatenate([d_ab, d_ba])
    out.update(_stats(both), a_to_b=float(d_ab.mean()), b_to_a=float(d_ba.mean()))
    # point-to-surface: sampled points to the exact evaluation triangles of the other mesh (no sampling floor)
    Fa_eval, Fb_eval = evaluation_faces(V_a, F_a, z_cut), evaluation_faces(V_b, F_b, z_cut)
    if align:
        V_a = V_a @ R.T + t
    p2s_ab = point_to_surface(pa, V_b, Fb_eval)
    p2s_ba = point_to_surface(pb, V_a, Fa_eval)
    out['p2s'] = dict(_stats(np.concatenate([p2s_ab, p2s_ba])), a_to_b=float(p2s_ab.mean()), b_to_a=float(p2s_ba.mean()))
    return out
