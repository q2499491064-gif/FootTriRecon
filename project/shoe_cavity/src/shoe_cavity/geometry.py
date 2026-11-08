"""Mesh/plane geometry used throughout the package (numpy + scipy only).

* ``plane_section``      mesh ∩ plane → closed/open polylines (exact, vertex-robust)
* ``hull_perimeter``     convex-hull perimeter in 2-D (tape-measure proxy for girths)
* ``MeshDistance``       exact point-to-triangle-mesh distances (KD-tree pre-selection)
* ``sample_surface``     area-weighted surface sampling

Everything is in millimetres; no global state.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .meshio import face_areas, mesh_volume

# --------------------------------------------------------------------------------------
# plane sections
# --------------------------------------------------------------------------------------


@dataclass
class Loop:
    """One connected component of a plane section."""

    points: np.ndarray  # (k, 3) ordered polyline (no repeated closing point)
    closed: bool

    def length(self) -> float:
        p = self.points
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        if self.closed:
            seg += np.linalg.norm(p[0] - p[-1])
        return float(seg)


def _chain(pairs: np.ndarray) -> list[tuple[list[int], bool]]:
    """Chain undirected segments (id, id) into polylines. Returns (ids, closed)."""
    adj: dict[int, list[int]] = {}
    for a, b in pairs:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    used_edges: set[tuple[int, int]] = set()
    out: list[tuple[list[int], bool]] = []

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    # open chains first: start from nodes of degree 1
    starts = [n for n, nb in adj.items() if len(nb) == 1] + list(adj.keys())
    for s in starts:
        if all(ekey(s, nb) in used_edges for nb in adj[s]):
            continue
        path = [s]
        cur = s
        closed = False
        while True:
            nxt = None
            for nb in adj[cur]:
                if ekey(cur, nb) not in used_edges:
                    nxt = nb
                    break
            if nxt is None:
                break
            used_edges.add(ekey(cur, nxt))
            if nxt == s:
                closed = True
                break
            path.append(nxt)
            cur = nxt
        out.append((path, closed))
    return out


def plane_section(V: np.ndarray, F: np.ndarray, origin, normal, eps: float = 1e-9, z_max: float | None = None) -> list[Loop]:
    """Intersect a triangle mesh with a plane; return connected polylines (3-D points).

    Vertices lying exactly on the plane are treated as being on the positive side (shift by
    ``eps``), which avoids degenerate zero-length segments. With ``z_max`` only the segments with an end point at z ≤ ``z_max``
    are kept (before chaining: a piece of the section that lies wholly above is not a component).
    """
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    d = (V - np.asarray(origin, float)) @ n
    d = np.where(np.abs(d) < eps, eps, d)
    pos = d > 0
    sf = pos[F]
    cnt = sf.sum(1)
    mixed = (cnt == 1) | (cnt == 2)
    if not mixed.any():
        return []
    Fm = F[mixed]
    sm = sf[mixed]
    # the three edges of every mixed triangle, crossing mask
    ea = Fm
    eb = np.roll(Fm, -1, axis=1)
    cross = sm != np.roll(sm, -1, axis=1)  # edge i joins corner i and i+1
    # exactly two crossing edges per mixed triangle
    ia, ib = ea[cross], eb[cross]
    lo, hi = np.minimum(ia, ib), np.maximum(ia, ib)
    key = lo.astype(np.int64) * len(V) + hi
    ukey, inv = np.unique(key, return_inverse=True)
    ulo, uhi = ukey // len(V), ukey % len(V)
    t = d[ulo] / (d[ulo] - d[uhi])
    pts = V[ulo] + t[:, None] * (V[uhi] - V[ulo])
    pairs = inv.reshape(-1, 2)
    if z_max is not None:
        pairs = pairs[np.minimum(pts[pairs[:, 0], 2], pts[pairs[:, 1], 2]) <= z_max]
        if len(pairs) == 0:
            return []
    loops = []
    for ids, closed in _chain(pairs):
        loops.append(Loop(pts[ids], closed))
    return loops


def plane_basis(normal) -> tuple[np.ndarray, np.ndarray]:
    """In-plane axes (e1, e2) with e1 × e2 = normal; e2 is the in-plane direction closest to +z."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0])
    if abs(n @ up) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


# --------------------------------------------------------------------------------------
# 2-D helpers
# --------------------------------------------------------------------------------------


def polygon_area(p: np.ndarray) -> float:
    """Signed area (counter-clockwise positive)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_perimeter(p: np.ndarray, closed: bool = True) -> float:
    d = np.diff(p, axis=0)
    s = np.linalg.norm(d, axis=1).sum()
    if closed:
        s += np.linalg.norm(p[0] - p[-1])
    return float(s)


def hull_perimeter(p: np.ndarray) -> float:
    """Perimeter of the 2-D convex hull of ``p`` (k, 2) — the tape-measure girth proxy."""
    h = ConvexHull(p)
    return polygon_perimeter(p[h.vertices], True)


def resample_closed(p: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polyline to ``n`` points equally spaced in arc length."""
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(u, s, q[:, i]) for i in range(q.shape[1])], axis=1)


# --------------------------------------------------------------------------------------
# point-to-mesh distance
# --------------------------------------------------------------------------------------


def closest_point_on_triangles(p, a, b, c):
    """Vectorised closest point on triangles (Ericson, Real-Time Collision Detection 5.1.5).

    All inputs (n, 3); returns (n, 3).
    """
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    out = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m]
        done[m] = True

    def safe(x):
        return np.where(x == 0, 1.0, x)

    put((d1 <= 0) & (d2 <= 0), a)  # vertex A
    put((d3 >= 0) & (d4 <= d3), b)  # vertex B
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / safe(d1 - d3))[:, None] * ab)  # edge AB
    put((d6 >= 0) & (d5 <= d6), c)  # vertex C
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / safe(d2 - d6))[:, None] * ac)  # edge AC
    w_bc = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w_bc[:, None] * (c - b))  # edge BC
    denom = safe(va + vb + vc)
    v, w = vb / denom, vc / denom
    put(np.ones(len(p), bool), a + v[:, None] * ab + w[:, None] * ac)  # interior
    return out


class _TriGroup:
    """Triangles of similar size with their own KD-tree (on centroids) and radius bound."""

    def __init__(self, V, F, ids, k0, max_k):
        self.V, self.F = V, F[ids]
        cen = V[self.F].mean(axis=1)
        self.tree = cKDTree(cen)
        self.rmax = float(np.linalg.norm(V[self.F] - cen[:, None, :], axis=2).max())
        self.n = len(self.F)
        self.k0 = min(k0, self.n)
        self.max_k = min(max_k, self.n)

    def knn_best(self, q: np.ndarray, k: int):
        dd, idx = self.tree.query(q, k=k)
        dd, idx = dd.reshape(len(q), -1), idx.reshape(len(q), -1)
        tri = self.F[idx]
        a, b, c = (self.V[tri[..., i]] for i in range(3))
        qq = np.repeat(q[:, None, :], idx.shape[1], axis=1).reshape(-1, 3)
        cp = closest_point_on_triangles(qq, a.reshape(-1, 3), b.reshape(-1, 3), c.reshape(-1, 3))
        best = np.linalg.norm(cp - qq, axis=1).reshape(len(q), -1).min(axis=1)
        return best, dd[:, -1]


class MeshDistance:
    """Distance from query points to a triangle mesh (exact for uniform meshes, see below).

    Triangles are grouped by size (centroid-to-vertex radius ≤ 1.5 mm, ≤ 3.5 mm, larger) and each
    group has its own KD-tree on centroids. For a query point, the ``k`` nearest centroids of a
    group are evaluated exactly; the group's contribution is accepted as *provably* exact when the
    k-th centroid is farther than ``best + r_max(group)`` (no triangle outside the candidate set
    can be closer); otherwise ``k`` is quadrupled for that point, up to ``max_k``. Beyond ``max_k``
    candidates the best found is returned — this only matters for query points much farther from
    the surface than the triangle size, where it overestimates by at most r_max.
    """

    def __init__(self, V: np.ndarray, F: np.ndarray, k: int = 24, max_k: int = 384, radii=(1.5, 3.5)):
        self.V, self.F = V, F
        cen = V[F].mean(axis=1)
        r = np.linalg.norm(V[F] - cen[:, None, :], axis=2).max(axis=1)
        edges = [0.0, *radii, np.inf]
        self.groups = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            ids = np.flatnonzero((r > lo) & (r <= hi)) if lo > 0 else np.flatnonzero(r <= hi)
            if len(ids):
                self.groups.append(_TriGroup(V, F, ids, k if hi == radii[0] else 8, max_k))

    def distance(self, P: np.ndarray, chunk: int = 20000) -> np.ndarray:
        P = np.asarray(P, float)
        out = np.full(len(P), np.inf)
        for s in range(0, len(P), chunk):
            sl = slice(s, min(s + chunk, len(P)))
            for g in self.groups:
                pending = np.arange(sl.start, sl.stop)
                k = g.k0
                while len(pending):
                    best, kth = g.knn_best(P[pending], k)
                    out[pending] = np.minimum(out[pending], best)
                    ok = (k >= g.max_k) | (kth >= out[pending] + g.rmax)
                    pending = pending[~ok]
                    k = min(4 * k, g.max_k)
        return out


def sample_surface(V: np.ndarray, F: np.ndarray, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Area-weighted random points on the surface."""
    rng = rng or np.random.default_rng(0)
    area = face_areas(V, F)
    idx = rng.choice(len(F), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    a, b, c = V[F[idx, 0]], V[F[idx, 1]], V[F[idx, 2]]
    return a + r1[:, None] * (b - a) + r2[:, None] * (c - a)


def bidirectional_distance(
    VA: np.ndarray, FA: np.ndarray, VB: np.ndarray, FB: np.ndarray, n: int = 60000, seed: int = 0
) -> dict:
    """Symmetric surface-to-surface distance statistics (points sampled on A and on B)."""
    rng = np.random.default_rng(seed)
    PA, PB = sample_surface(VA, FA, n, rng), sample_surface(VB, FB, n, rng)
    dA = MeshDistance(VB, FB).distance(PA)  # A → B
    dB = MeshDistance(VA, FA).distance(PB)  # B → A
    both = np.concatenate([dA, dB])
    return {
        "mean": float(both.mean()),
        "rms": float(np.sqrt((both**2).mean())),
        "p95": float(np.percentile(both, 95)),
        "p99": float(np.percentile(both, 99)),
        "max": float(both.max()),
        "a_to_b_mean": float(dA.mean()),
        "b_to_a_mean": float(dB.mean()),
        "a_to_b_max": float(dA.max()),
        "b_to_a_max": float(dB.max()),
        "dA": dA,
        "dB": dB,
        "PA": PA,
        "PB": PB,
    }


# --------------------------------------------------------------------------------------
# surface grids
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _grid_faces(n_tau: int, n_t: int) -> np.ndarray:
    """Triangle indices of a pole-capped grid (vertex 0 = pole 0, last = pole 1, rows 1…n_tau−2 interior)."""
    j = np.arange(n_t)
    jn = (j + 1) % n_t
    bot = 1 + (n_tau - 2) * n_t

    def idx(r, jj):
        return 1 + (r - 1) * n_t + jj

    r = np.arange(1, n_tau - 2)[:, None]
    a, b = idx(r, j[None, :]), idx(r, jn[None, :])
    c, d = idx(r + 1, j[None, :]), idx(r + 1, jn[None, :])
    cap0 = np.stack([np.zeros(n_t, int), idx(1, j), idx(1, jn)], 1)
    cap1 = np.stack([np.full(n_t, bot), idx(n_tau - 2, jn), idx(n_tau - 2, j)], 1)
    quad1 = np.stack([a, c, b], -1).reshape(-1, 3)
    quad2 = np.stack([b, c, d], -1).reshape(-1, 3)
    F = np.vstack([cap0, quad1, quad2, cap1]).astype(np.int64)
    F.setflags(write=False)
    return F


def grid_to_mesh(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate an (n_tau, n_t, 3) grid whose first/last rows are poles; periodic in t."""
    n_tau, n_t, _ = G.shape
    V = np.vstack([G[0, 0][None], G[1:-1].reshape(-1, 3), G[-1, 0][None]])
    F = _grid_faces(n_tau, n_t)
    if mesh_volume(V, F) < 0:
        F = F[:, ::-1]
    return V, np.array(F)
