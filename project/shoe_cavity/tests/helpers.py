"""Analytic test bodies (feet in the canonical frame)."""
import numpy as np

from shoe_cavity.geometry import grid_to_mesh
from shoe_cavity.meshio import subdivide


def box(lx=250.0, ly=100.0, lz=60.0, max_edge=5.0):
    x, y, z = np.meshgrid([0, lx], [-ly / 2, ly / 2], [0, lz], indexing="ij")
    V = np.c_[x.ravel(), y.ravel(), z.ravel()]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = []
    for a, b, c, d in quads:
        F += [[a, b, c], [a, c, d]]
    F = np.asarray(F)
    # orient outward
    c0 = V.mean(0)
    for i, f in enumerate(F):
        n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        if n @ (V[f].mean(0) - c0) < 0:
            F[i] = f[::-1]
    return subdivide(V, F, max_edge)


def half_ellipsoid(a=130.0, b=50.0, c=60.0, n_alpha=121, n_beta=180, closed=True):
    """z >= 0 half of an ellipsoid; x in [0, 2a], floor z = 0."""
    al = np.linspace(0.0, np.pi, n_alpha)
    be = np.linspace(0.0, 2 * np.pi, n_beta, endpoint=False)
    G = np.zeros((n_alpha, n_beta, 3))
    G[..., 0] = a - a * np.cos(al)[:, None]
    G[..., 1] = b * np.sin(al)[:, None] * np.cos(be)[None]
    G[..., 2] = c * np.sin(al)[:, None] * np.sin(be)[None]
    G[0] = G[0, 0]
    G[-1] = G[-1, 0]
    V, F = grid_to_mesh(G)
    keep = (V[F][:, :, 2] >= -1e-9).all(axis=1)
    F = F[keep]
    if closed:
        ring = np.unique(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).ravel())
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        key = e[:, 0] * len(V) + e[:, 1]
        rkey = e[:, 1] * len(V) + e[:, 0]
        bnd = e[~np.isin(key, rkey)]
        V = np.vstack([V, [[a, 0.0, 0.0]]])
        ci = len(V) - 1
        F = np.vstack([F, [[q, p, ci] for p, q in bnd]])
    return V, F


def half_ellipse_girth(b=50.0, c=60.0):
    """Arc of the half ellipse (semi-axes b along y, c along z) + the 2b ground chord."""
    t = np.linspace(0, np.pi, 200001)
    arc = np.trapezoid(np.hypot(b * np.sin(t), c * np.cos(t)), t)
    return float(arc + 2 * b)


def prism(poly_yz, x0=0.0, x1=250.0):
    """Closed prism along x with a convex cross-section polygon (y, z), counter-clockwise seen from +x."""
    k = len(poly_yz)
    V = np.array([[x, y, z] for x in (x0, x1) for y, z in poly_yz], float)
    F = []
    for i in range(k):
        j = (i + 1) % k
        F += [[i, j, k + j], [i, k + j, k + i]]
    for i in range(1, k - 1):
        F += [[0, i + 1, i], [k, k + i, k + i + 1]]
    return V, np.asarray(F)
