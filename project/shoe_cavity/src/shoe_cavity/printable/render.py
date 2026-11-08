"""Small painter's-algorithm renderer for the figures (matplotlib only): shaded triangle meshes in any view."""
from __future__ import annotations

import numpy as np


def view_basis(azim: float, elev: float):
    """Camera looks at the origin from direction d (azimuth about z from +x, elevation above the xy plane)."""
    a, e = np.radians(azim), np.radians(elev)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = np.cross([0.0, 0.0, 1.0], d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    return d, r, u


def decimate_cluster(V: np.ndarray, F: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering on a grid of ``cell`` mm (display only)."""
    key = np.floor(V / cell).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Vn = np.zeros((len(first), 3))
    np.add.at(Vn, inv.reshape(-1), V)
    cnt = np.bincount(inv.reshape(-1), minlength=len(first))
    Vn /= cnt[:, None]
    Fn = inv.reshape(-1)[F]
    keep = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 2] != Fn[:, 0])
    return Vn, Fn[keep]


def shaded_polys(V: np.ndarray, F: np.ndarray, azim: float, elev: float, base_rgb, cull: bool = True, cell: float = 1.0, clip_z: float | None = None):
    """(polygons in view plane, colours, depth) of the visible faces."""
    if cell:
        V, F = decimate_cluster(V, F, cell)
    d, r, u = view_basis(azim, elev)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    vis = (n @ d) > 0 if cull else np.ones(len(F), bool)
    if clip_z is not None:
        vis &= V[F].mean(axis=1)[:, 2] < clip_z
    L = d + 0.6 * r + 0.7 * u
    L /= np.linalg.norm(L)
    inten = 0.38 + 0.62 * np.clip(n @ L, 0, 1)
    P = np.stack([V @ r, V @ u], axis=1)
    polys = P[F[vis]]
    col = np.clip(np.outer(inten[vis], np.asarray(base_rgb, float)), 0, 1)
    depth = (V[F[vis]].mean(axis=1) @ d)
    return polys, col, depth


def draw_meshes(ax, meshes: list, azim: float, elev: float, cell: float = 1.0) -> None:
    """``meshes`` = [(V, F, rgb), …] drawn together with one depth sort."""
    from matplotlib.collections import PolyCollection

    allp, allc, alld = [], [], []
    for V, F, rgb in meshes:
        p, c, d = shaded_polys(V, F, azim, elev, rgb, cell=cell)
        allp.append(p)
        allc.append(c)
        alld.append(d)
    P, C, D = np.concatenate(allp), np.concatenate(allc), np.concatenate(alld)
    order = np.argsort(D)
    ax.add_collection(PolyCollection(P[order], facecolors=C[order], edgecolors=C[order], linewidths=0.15))
    lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
    pad = 0.03 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_scalar_mesh(ax, V: np.ndarray, F: np.ndarray, scalar: np.ndarray, azim: float, elev: float, cmap="coolwarm", vmin: float = -1.0, vmax: float = 1.0, cell: float = 0.0):
    """One mesh coloured by a per-vertex scalar (mean over the face), shaded like ``draw_meshes``; returns the ScalarMappable
    (for a colour bar). ``cell`` > 0 clusters vertices first (the scalar is averaged with them)."""
    import matplotlib.cm as cm
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize

    if cell:
        key = np.floor(V / cell).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        cnt = np.bincount(inv, minlength=len(first))
        Vn = np.zeros((len(first), 3))
        np.add.at(Vn, inv, V)
        sn = np.zeros(len(first))
        np.add.at(sn, inv, scalar)
        V, scalar = Vn / cnt[:, None], sn / cnt
        F = inv[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    d, r, u = view_basis(azim, elev)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    vis = (n @ d) > 0
    L = d + 0.6 * r + 0.7 * u
    L /= np.linalg.norm(L)
    shade = 0.62 + 0.38 * np.clip(n @ L, 0, 1)
    mapper = cm.ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap)
    rgb = mapper.to_rgba(scalar[F].mean(axis=1))[:, :3] * shade[:, None]
    P = np.stack([V @ r, V @ u], axis=1)
    order = np.argsort(V[F].mean(axis=1) @ d)
    sel = order[vis[order]]
    ax.add_collection(PolyCollection(P[F[sel]], facecolors=np.clip(rgb[sel], 0, 1), edgecolors=np.clip(rgb[sel], 0, 1), linewidths=0.15, rasterized=True))
    lo, hi = P.min(0), P.max(0)
    pad = 0.03 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    return mapper
