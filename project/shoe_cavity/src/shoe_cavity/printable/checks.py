"""Printability checks of a triangle mesh (mm): closed manifold surface, no self-intersection, wall thickness, overhang."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from ..meshio import mesh_volume
from .voxel import components


# --------------------------------------------------------------------------------------------------------------------
# topology
# --------------------------------------------------------------------------------------------------------------------


def mesh_report(V: np.ndarray, F: np.ndarray) -> dict:
    """Closed / manifold / consistently oriented, Euler characteristic and genus per shell, volume, area, bounding box."""
    F = np.asarray(F)
    n = int(len(V))
    d = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]  # directed edges
    key = d[:, 0].astype(np.int64) * n + d[:, 1]
    und = np.sort(d, axis=1)
    ukey = und[:, 0].astype(np.int64) * n + und[:, 1]
    u, cnt = np.unique(ukey, return_counts=True)
    dk, dcnt = np.unique(key, return_counts=True)
    n_edges = len(u)
    boundary = int((cnt == 1).sum())
    nonmanifold = int((cnt > 2).sum())
    unoriented = int((dcnt > 1).sum())  # a directed edge used twice = inconsistent winding or non-manifold
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    lab = components(F)
    shells = []
    for l in np.unique(lab):
        m = lab == l
        used = np.unique(F[m])
        e = len(np.unique(ukey_of(F[m], n)))
        chi = len(used) - e + int(m.sum())
        shells.append({"faces": int(m.sum()), "euler": int(chi), "genus": (2 - chi) / 2.0, "volume": float(mesh_volume(V, F[m]))})
    return {
        "vertices": n, "faces": int(len(F)), "edges": int(n_edges),
        "closed": boundary == 0, "manifold": nonmanifold == 0, "oriented": unoriented == 0,
        "boundary_edges": boundary, "nonmanifold_edges": nonmanifold, "inconsistent_edges": unoriented,
        "degenerate_faces": int((area < 1e-9).sum()),
        "shells": len(shells), "shell_info": shells,
        "volume": float(mesh_volume(V, F)), "area": float(area.sum()),
        "bbox_min": V.min(0).tolist(), "bbox_max": V.max(0).tolist(),
        "edge_len_median": float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1))),
    }


def ukey_of(F: np.ndarray, n: int) -> np.ndarray:
    d = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    und = np.sort(d, axis=1)
    return und[:, 0].astype(np.int64) * n + und[:, 1]


# --------------------------------------------------------------------------------------------------------------------
# self-intersection
# --------------------------------------------------------------------------------------------------------------------


def _candidate_pairs(V: np.ndarray, F: np.ndarray, cell: float, max_pairs: int = 60_000_000) -> np.ndarray:
    """Pairs of faces whose bounding boxes overlap a common cell of a uniform grid (superset of the intersecting pairs)."""
    tri = V[F]
    lo, hi = tri.min(1), tri.max(1)
    origin = lo.min(0)
    i0 = np.floor((lo - origin) / cell).astype(np.int64)
    i1 = np.floor((hi - origin) / cell).astype(np.int64)
    span = i1 - i0 + 1
    nc = span.prod(1)
    tot = int(nc.sum())
    face = np.repeat(np.arange(len(F)), nc)
    off = np.arange(tot) - np.repeat(np.cumsum(nc) - nc, nc)
    sx, sy = np.repeat(span[:, 0], nc), np.repeat(span[:, 1], nc)
    kx = off % sx
    ky = (off // sx) % sy
    kz = off // (sx * sy)
    c = np.stack([np.repeat(i0[:, 0], nc) + kx, np.repeat(i0[:, 1], nc) + ky, np.repeat(i0[:, 2], nc) + kz], 1)
    dims = c.max(0) + 2
    cid = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    order = np.argsort(cid, kind="stable")
    cid, face = cid[order], face[order]
    starts = np.r_[0, np.nonzero(np.diff(cid))[0] + 1]
    counts = np.diff(np.r_[starts, len(cid)])
    out = []
    n_pairs = 0
    for k in np.unique(counts):
        if k < 2:
            continue
        sel = starts[counts == k]
        idx = sel[:, None] + np.arange(k)[None, :]
        f = face[idx]  # (m, k)
        ii, jj = np.triu_indices(k, 1)
        p = np.stack([f[:, ii].ravel(), f[:, jj].ravel()], 1)
        n_pairs += len(p)
        if n_pairs > max_pairs:
            raise MemoryError(f"too many candidate pairs ({n_pairs}); coarsen the mesh")
        out.append(p)
    if not out:
        return np.zeros((0, 2), np.int64)
    P = np.vstack(out)
    P = np.sort(P, axis=1)
    P = P[P[:, 0] != P[:, 1]]
    return np.unique(P[:, 0] * len(F) + P[:, 1]).astype(np.int64)


def _seg_tri(p0, p1, a, b, c, eps=1e-9):
    """Möller–Trumbore segment (p0, p1) against triangles (a, b, c); strict interior hit."""
    e1, e2 = b - a, c - a
    d = p1 - p0
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def self_intersections(V: np.ndarray, F: np.ndarray, cell: float | None = None, chunk: int = 2_000_000) -> dict:
    """Number of pairs of non-adjacent faces (no shared vertex) that cross each other. Broad phase: uniform grid of
    ``cell`` (default 2× the median edge length); narrow phase: edge-vs-triangle in both directions."""
    F = np.asarray(F, np.int64)
    if cell is None:
        cell = 2.0 * float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1)))
    pairs = _candidate_pairs(V, F, cell)
    nF = len(F)
    fi, fj = pairs // nF, pairs % nF
    hits = []
    n_tested = 0
    for s in range(0, len(pairs), chunk):
        a, b = fi[s: s + chunk], fj[s: s + chunk]
        Fa, Fb = F[a], F[b]
        share = (Fa[:, :, None] == Fb[:, None, :]).any(axis=(1, 2))
        keep = ~share
        a, b, Fa, Fb = a[keep], b[keep], Fa[keep], Fb[keep]
        n_tested += len(a)
        A, B = V[Fa], V[Fb]  # (m, 3, 3)
        hit = np.zeros(len(a), bool)
        for k in range(3):
            hit |= _seg_tri(A[:, k], A[:, (k + 1) % 3], B[:, 0], B[:, 1], B[:, 2])
            hit |= _seg_tri(B[:, k], B[:, (k + 1) % 3], A[:, 0], A[:, 1], A[:, 2])
        hits.append(np.stack([a[hit], b[hit]], 1))
    H = np.vstack(hits) if hits else np.zeros((0, 2), np.int64)
    return {"count": int(len(H)), "pairs_tested": int(n_tested), "candidate_pairs": int(len(pairs)), "cell": float(cell), "examples": H[:5].tolist()}


# --------------------------------------------------------------------------------------------------------------------
# overhang, bed contact, wall thickness, cavity deviation
# --------------------------------------------------------------------------------------------------------------------


def face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(ar[:, None], 1e-30)
    return n, 0.5 * ar


def overhang_stats(N: np.ndarray, A: np.ndarray, C: np.ndarray, R: np.ndarray, z_min: float, angles=(30.0, 45.0), bed_tol: float = 0.4, bed_cos: float = 0.8) -> dict:
    """Overhang under the build direction +z' of the rotation ``R`` (rows: new axes); ``C`` are the face centroids. A face needs
    support when its slope from the horizontal is below the threshold angle (normal within the angle of straight down) and it is
    not on the plate (a face is on the plate when its centroid is within ``bed_tol`` mm of the lowest point and its normal is within
    arccos(``bed_cos``) = 37° of straight down: marching-cubes faces of a flat cut are not exactly parallel to it). ``bed_hull_mm2`` is the area of the convex hull of the faces touching the plate (how widely the piece
    stands: a small contact patch far from the centre of the piece tips over)."""
    Cr = C @ R.T
    nz = (N @ R.T)[:, 2]
    on_bed = (nz < -bed_cos) & (Cr[:, 2] - z_min < bed_tol)
    out = {"bed_contact_mm2": float(A[on_bed].sum())}
    out["bed_hull_mm2"] = out["bed_contact_mm2"]  # lower bound (also the answer for one or two faces)
    if on_bed.sum() >= 3:
        try:
            out["bed_hull_mm2"] = max(out["bed_hull_mm2"], float(ConvexHull(Cr[on_bed, :2]).volume))
        except Exception:  # noqa: BLE001  (collinear contact)
            pass
    for a in angles:
        over = (nz < -np.cos(np.radians(a))) & ~on_bed
        out[f"overhang_{int(a)}_mm2"] = float(A[over].sum())
    out["area_mm2"] = float(A.sum())
    return out


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], cr)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)


def crease_vertices(V: np.ndarray, F: np.ndarray, angle_deg: float = 35.0) -> np.ndarray:
    """Vertices where an incident face deviates from the vertex normal by more than ``angle_deg`` (sharp edges/corners)."""
    VN = vertex_normals(V, F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    FN = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    cosmin = np.full(len(V), 1.0)
    for k in range(3):
        np.minimum.at(cosmin, F[:, k], np.einsum("ij,ij->i", FN, VN[F[:, k]]))
    return cosmin < np.cos(np.radians(angle_deg))


def wall_thickness(V: np.ndarray, F: np.ndarray, field: np.ndarray, grid, t_min: float, max_t: float = 8.0, step: float = 0.1, edge_zone: float = 2.0) -> dict:
    """Inward-ray thickness of the wall body: from every vertex the distance along −normal to the first node where the solid's
    field turns positive (sub-voxel, trilinear), capped at ``max_t``. Vertices at sharp edges (an incident face deviating
    by more than 35° from the vertex normal) and within ``edge_zone`` mm of an edge (a face meeting its neighbour at more than
    20°: rim, lasting edge, cut faces) are left out — an oblique cut leaves a taper there by construction, and a ray from
    the taper leaves through the neighbouring face. The count of vertices left out is reported."""
    N = vertex_normals(V, F)
    th = np.full(len(V), max_t)
    alive = np.ones(len(V), bool)
    for s in np.arange(0.2, max_t + step, step):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        val = ndimage.map_coordinates(field, grid.index(V[idx] - s * N[idx]).T, order=1, mode="nearest")
        out = val > 0
        th[idx[out]] = s
        alive[idx[out]] = False
    crease = crease_vertices(V, F)
    soft = crease_vertices(V, F, 20.0)
    near = np.zeros(len(V), bool)
    if soft.any() and edge_zone > 0:
        near = cKDTree(V[soft], balanced_tree=False, compact_nodes=False).query(V, workers=-1)[0] < edge_zone
    body = ~crease & ~near
    t = th[body]
    where = V[body][np.argmin(t)] if len(t) else np.zeros(3)
    return {
        "t_min": float(t_min), "n_vertices": int(len(t)), "n_crease_excluded": int(crease.sum()), "n_edge_zone_excluded": int((near & ~crease).sum()),
        "min": float(t.min()) if len(t) else None, "p1": float(np.percentile(t, 1)), "p5": float(np.percentile(t, 5)), "median": float(np.median(t)),
        "fraction_below": float((t < t_min).mean()), "n_below": int((t < t_min).sum()), "at_min": where.tolist(),
        "edge_fraction_below": float((th[near | crease] < t_min).mean()) if (near | crease).any() else 0.0,
    }


def cavity_deviation(V: np.ndarray, sd_last: np.ndarray, grid, last_samples: np.ndarray, max_sd: float = 0.75) -> dict:
    """Distance of the shell's inner-face vertices (|sd_last| < ``max_sd``, about 0.6 node spacings: vertices on the rim and cut faces
    farther from the last are not on the inner face) to a dense sample cloud of the optimised last."""
    idx = grid.index(V).T
    sd = ndimage.map_coordinates(sd_last, idx, order=1)
    sel = np.abs(sd) < max_sd
    pts = V[sel]
    tree = cKDTree(last_samples, balanced_tree=False, compact_nodes=False)
    d = tree.query(pts, workers=-1)[0]
    return {"n_vertices": int(sel.sum()), "mean": float(d.mean()), "p99": float(np.percentile(d, 99)), "max": float(d.max())}
