"""Voxel signed-distance fields and marching cubes for the printable shoe.

The shoe is built as boolean combinations (max / min) of signed-distance fields on a regular grid (negative inside), and
meshed with marching cubes at level 0. Booleans, offsets, cuts and joints are then one-liners and the result is a closed,
non-self-intersecting surface by construction. The fields that carry the fit — the cavity, i.e. the optimised last — are
exact near the surface: sign from the exact slab polygons of the lattice skin, magnitude from the distance to a dense
sample cloud of the skin (error < 0.05 mm at 0.1 mm from the surface), instead of the ±h/2 of a binary-mask distance transform.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage
from scipy.spatial import cKDTree

from ..last_param import LastLattice, bspline_basis
from ..meshio import mesh_volume

BIG = 1.0e3  # "far outside" value used for padding and for masked regions


@dataclass
class Grid:
    origin: np.ndarray  # coordinates of node (0, 0, 0), mm
    h: float  # node spacing, mm
    shape: tuple

    @staticmethod
    def from_bounds(lo, hi, h: float) -> "Grid":
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        origin = np.floor(lo / h) * h
        shape = tuple(int(n) for n in np.ceil((hi - origin) / h) + 1)
        return Grid(origin, float(h), shape)

    @property
    def x(self) -> np.ndarray:
        return self.origin[0] + self.h * np.arange(self.shape[0])

    @property
    def y(self) -> np.ndarray:
        return self.origin[1] + self.h * np.arange(self.shape[1])

    @property
    def z(self) -> np.ndarray:
        return self.origin[2] + self.h * np.arange(self.shape[2])

    def X(self, dtype=np.float32):
        return self.x.astype(dtype)[:, None, None]

    def Y(self, dtype=np.float32):
        return self.y.astype(dtype)[None, :, None]

    def Z(self, dtype=np.float32):
        return self.z.astype(dtype)[None, None, :]

    def index(self, p) -> np.ndarray:
        """Fractional node index of points ``p`` (n, 3)."""
        return (np.asarray(p, float) - self.origin) / self.h


# --------------------------------------------------------------------------------------------------------------------
# last → mask → signed distance
# --------------------------------------------------------------------------------------------------------------------


def tau_of_x(lat: LastLattice, n: int = 20001) -> tuple[np.ndarray, np.ndarray]:
    """(τ, x) tables of the skin (x is strictly increasing in τ)."""
    tau = np.linspace(0.0, 1.0, n)
    x = lat.rows(tau)[:, 0, 0]
    if np.any(np.diff(x) <= 0):
        raise ValueError("lattice stations are not increasing in x")
    return tau, x


def rasterize_lattice(lat: LastLattice, grid: Grid, n_curve: int = 480) -> np.ndarray:
    """Boolean occupancy of the last on the grid nodes (exact polygon test of the skin section in every x slab)."""
    mask = np.zeros(grid.shape, bool)
    xs = grid.x
    sel = np.nonzero((xs > 1e-6) & (xs < lat.length - 1e-6))[0]
    if len(sel) == 0:
        return mask
    tau_t, x_t = tau_of_x(lat)
    tau = np.interp(xs[sel], x_t, tau_t)
    Q = lat.rows(tau)  # (ns, M, 3)
    B = bspline_basis(np.linspace(0, lat.n_ctrl, n_curve, endpoint=False), lat.n_ctrl)
    curves = np.einsum("tm,smk->stk", B, Q[:, :, 1:])  # (ns, n_curve, 2): (y, z)
    ys, zs = grid.y, grid.z
    YY, ZZ = np.meshgrid(ys, zs, indexing="ij")
    pts = np.c_[YY.ravel(), ZZ.ravel()]
    for k, i in enumerate(sel):
        poly = curves[k]
        lo, hi = poly.min(0), poly.max(0)
        j0, j1 = np.searchsorted(ys, lo[0]) - 1, np.searchsorted(ys, hi[0]) + 1
        l0, l1 = np.searchsorted(zs, lo[1]) - 1, np.searchsorted(zs, hi[1]) + 1
        j0, l0 = max(j0, 0), max(l0, 0)
        j1, l1 = min(j1, len(ys)), min(l1, len(zs))
        if j1 <= j0 or l1 <= l0:
            continue
        sub = np.c_[YY[j0:j1, l0:l1].ravel(), ZZ[j0:j1, l0:l1].ravel()]
        mask[i, j0:j1, l0:l1] = MplPath(poly, closed=True).contains_points(sub).reshape(j1 - j0, l1 - l0)
    return mask


def signed_distance_from_lattice(
    lat: LastLattice, grid: Grid, band_out: float = 10.0, band_in: float = 3.0, n_tau: int = 1400, n_t: int = 1800
) -> np.ndarray:
    """Signed distance to the last (negative inside, float32). Exact (to the sample spacing, error < 0.05 mm at 0.1 mm
    from the surface) within ``band_out`` outside and ``band_in`` inside of the surface, mask-distance-transform elsewhere."""
    h = grid.h
    mask = rasterize_lattice(lat, grid)
    d_in = ndimage.distance_transform_edt(mask, sampling=h)
    d_out = ndimage.distance_transform_edt(~mask, sampling=h)
    sd = np.where(mask, -(d_in - 0.5 * h), d_out - 0.5 * h).astype(np.float32)
    del d_in, d_out
    idx = np.nonzero((sd < band_out) & (sd > -band_in))
    pts = lat.surface_grid(n_tau, n_t).reshape(-1, 3)
    tree = cKDTree(pts, balanced_tree=False, compact_nodes=False)
    sign = np.where(mask[idx], -1.0, 1.0).astype(np.float32)
    step = 2_000_000
    out = np.empty(len(idx[0]), np.float32)
    ox, oy, oz = grid.origin
    for a in range(0, len(idx[0]), step):
        sl = slice(a, a + step)
        q = np.c_[ox + h * idx[0][sl], oy + h * idx[1][sl], oz + h * idx[2][sl]]
        out[sl] = tree.query(q, workers=-1)[0]
    sd[idx] = sign * out
    return sd


# --------------------------------------------------------------------------------------------------------------------
# marching cubes
# --------------------------------------------------------------------------------------------------------------------


def components(F: np.ndarray) -> np.ndarray:
    """Connected-component label of every face (faces sharing a vertex are connected)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = int(F.max()) + 1
    a = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    b = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab[F[:, 0]]


def clean_mesh(V: np.ndarray, F: np.ndarray, min_volume: float = 20.0, weld: float = 1e-4, min_rel_volume: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Weld vertices closer than ``weld`` (marching cubes puts vertices next to nodes where the field is nearly 0),
    drop the faces that collapse by that and the small closed shells (|volume| < ``min_volume`` mm³), compact the vertices.
    Collapsing an edge keeps the surface closed; deleting the sliver faces would open holes."""
    key = np.round(V / weld).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = V[first]
    F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    lab = components(F)
    labs = np.unique(lab)
    vols = {l: abs(mesh_volume(V, F[lab == l])) for l in labs}
    vmax = max(vols.values())
    keep = np.zeros(len(F), bool)
    for l in labs:
        if vols[l] >= max(min_volume, min_rel_volume * vmax):
            keep[lab == l] = True
    F = F[keep]
    used, inv = np.unique(F, return_inverse=True)
    return V[used], inv.reshape(-1, 3)


def march(field: np.ndarray, grid: Grid, level: float = 0.0, min_volume: float = 20.0, min_rel_volume: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented triangle mesh (mm) of the region ``field < level``; shells smaller than ``min_volume`` mm³ or
    than ``min_rel_volume`` of the largest shell are dropped."""
    from skimage.measure import marching_cubes

    pad = np.pad(field, 1, mode="constant", constant_values=BIG)
    h = grid.h
    V, F, _, _ = marching_cubes(pad, level, spacing=(h, h, h), gradient_direction="ascent", allow_degenerate=False)
    V = V.astype(np.float64) + grid.origin - h
    F = F.astype(np.int64)
    if mesh_volume(V, F) < 0:
        F = F[:, ::-1]
    return clean_mesh(V, F, min_volume, min_rel_volume=min_rel_volume)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
