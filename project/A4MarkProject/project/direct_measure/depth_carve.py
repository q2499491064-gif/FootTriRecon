"""Depth carving of the visual hull and the observability tools of the E0 experiment (frontier 2, upper bound; diagnostic only, nothing here enters the measurement chain).

The question of E0: if the depth of the visible surface were known exactly, how well could the two end points of FL (pternion, acropodion) be recovered from three views?  A visual hull is the largest shape
consistent with the silhouettes; a depth map adds the information that the space between the camera and the visible surface is empty.  `CarvedHull` is the visual hull with that space removed:

    X is dropped when, in some view, depth(X) < D(pixel of X) - tau          (X lies in front of the visible surface)

where D is the camera depth (z, mm) of the nearest surface at the pixel.  Two renderings of D are provided (`render_depth`): the depth at the pixel centre (`ss = 1`, what a depth predictor returns) and the
minimum over the footprint of the pixel (`ss > 1` then `block_min`), the conservative one: a point that projects anywhere inside the pixel can only be dropped when it is in front of the nearest surface
of the whole footprint, so the carved hull still contains the true object (the upper bound that depth can give at that resolution; the pixel-centre one can cut into the object at grazing pixels).

What no depth map can give is the part of the surface that no camera sees; `Occluder` (ray casting against the mesh, a screen-space cell grid keeps it cheap) tells which surface points are visible from a view,
`contour_generator` gives the points of the surface that make the silhouette edge (the edge-generating curve: normal perpendicular to the viewing ray), `sample_surface` a dense point set for the extents.
"""
import cv2
import numpy as np

from .hull import VisualHull


# ---------------------------------------------------------------- mesh helpers

def vertex_normals(V, F):
    """Area-weighted vertex normals (unit), outward oriented: the winding is flipped when the vertex with the largest z has a downward normal (a scan standing on the floor)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    if N[np.argmax(V[:, 2])][2] < 0:
        N = -N
    return N


def sample_surface(V, F, h, face_mask=None):
    """Points on the faces (vertices, edge points and interior lattice points) with spacing <= h mm.  face_mask: boolean over the faces (None: all)."""
    idx = np.arange(len(F)) if face_mask is None else np.flatnonzero(face_mask)
    A, B, C = (V[F[idx, k]] for k in range(3))
    emax = np.max([np.linalg.norm(P - Q, axis=1) for P, Q in ((A, B), (B, C), (C, A))], axis=0)
    k = np.maximum(np.ceil(emax / h).astype(int), 1)
    out = []
    for n in np.unique(k):
        sel = k == n
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij')
        m = (i + j) <= n
        wa, wb = (i[m] / n)[None, :, None], (j[m] / n)[None, :, None]
        out.append((A[sel][:, None, :] * (1 - wa - wb) + B[sel][:, None, :] * wa + C[sel][:, None, :] * wb).reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3))


# ---------------------------------------------------------------- depth rendering

def render_depth(V, F, cam, ss=1):
    """Camera depth (z, mm) of the nearest surface at every pixel of a (height*ss, width*ss) grid (np.inf where there is no surface); pixel (I, J) of the grid has its centre at the image coordinate
    ((J + 0.5) / ss - 0.5, (I + 0.5) / ss - 0.5).  z-buffer of the triangles with perspective-correct interpolation (1/z is linear in the image)."""
    w, h = cam.size
    W, H = w * ss, h * ss
    uv, z = cam.project(V)
    ok = (z[F] > 1.0).all(1)
    F = F[ok]
    X, Y, Z = (uv[F][:, :, 0] + 0.5) * ss - 0.5, (uv[F][:, :, 1] + 0.5) * ss - 0.5, z[F]
    D = np.full((H, W), np.inf, np.float32)
    x0, x1 = np.ceil(X.min(1)).astype(int), np.floor(X.max(1)).astype(int)
    y0, y1 = np.ceil(Y.min(1)).astype(int), np.floor(Y.max(1)).astype(int)
    x0, y0, x1, y1 = np.maximum(x0, 0), np.maximum(y0, 0), np.minimum(x1, W - 1), np.minimum(y1, H - 1)
    area2 = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    keep = (x1 >= x0) & (y1 >= y0) & (np.abs(area2) > 1e-12)
    idx = np.flatnonzero(keep)
    size = np.maximum(x1[idx] - x0[idx], y1[idx] - y0[idx]) + 1
    cls = np.ceil(np.log2(size)).astype(int)
    for c in np.unique(cls):
        S = 1 << int(c)
        members = idx[cls == c]
        step = max(int(4e6 // (S * S)), 1)
        ar = np.arange(S)
        for s0 in range(0, len(members), step):
            t = members[s0:s0 + step]
            gx = x0[t, None, None] + ar[None, None, :] + np.zeros((1, S, 1), int)
            gy = y0[t, None, None] + ar[None, :, None] + np.zeros((1, 1, S), int)
            ax_, ay_ = X[t, 0, None, None], Y[t, 0, None, None]
            e1x, e1y = (X[t, 1] - X[t, 0])[:, None, None], (Y[t, 1] - Y[t, 0])[:, None, None]
            e2x, e2y = (X[t, 2] - X[t, 0])[:, None, None], (Y[t, 2] - Y[t, 0])[:, None, None]
            a2 = area2[t][:, None, None]
            w1 = ((gx - ax_) * e2y - e2x * (gy - ay_)) / a2
            w2 = (e1x * (gy - ay_) - (gx - ax_) * e1y) / a2
            w0 = 1.0 - w1 - w2
            inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7) & (gx <= x1[t, None, None]) & (gy <= y1[t, None, None])
            inv = w0 / Z[t, 0, None, None] + w1 / Z[t, 1, None, None] + w2 / Z[t, 2, None, None]
            depth = (1.0 / np.where(inside, inv, 1.0)).astype(np.float32)
            np.minimum.at(D, (gy[inside], gx[inside]), depth[inside])
    return D


def block_min(D, ss):
    """Minimum of the depth over the ss x ss sub-pixels of every pixel."""
    H, W = D.shape
    return D.reshape(H // ss, ss, W // ss, ss).min(axis=(1, 3))


def correlated_noise(shape, corr_px, rng):
    """Unit-variance Gaussian noise field, spatially correlated (white noise smoothed with a Gaussian of standard deviation `corr_px` pixels, renormalised)."""
    n = rng.standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), corr_px, borderType=cv2.BORDER_REFLECT)
    return n / np.float32(n.std())


# ---------------------------------------------------------------- carved hull

class CarvedHull(VisualHull):
    """The visual hull minus the space in front of the visible surface of every view (module docstring).  depth: one (height, width) camera-depth map per view (np.inf = no value: no carving there)."""

    def __init__(self, cams, masks, depth, tau=1.0, margin_px=0.0):
        super().__init__(cams, masks, margin_px)
        self.depth = [np.asarray(d, np.float32) for d in depth]
        self.tau = float(tau)

    def with_cameras(self, cams, margin_px=None):
        raise NotImplementedError('a carved hull is defined for the cameras that rendered its depth')

    def carved(self, X):
        """Boolean mask of the points in front of the visible surface in at least one view."""
        X = np.asarray(X, float).reshape(-1, 3)
        out = np.zeros(len(X), bool)
        for v, cam in enumerate(self.cams):
            uv, z = cam.project(X)
            h, w = self.depth[v].shape
            j, i = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
            inb = (i >= 0) & (i < h) & (j >= 0) & (j < w)
            Dv = np.full(len(X), np.inf, np.float32)
            Dv[inb] = self.depth[v][i[inb], j[inb]]
            out |= z < Dv - self.tau
        return out

    def inside(self, X, margin_px=None):
        X = np.asarray(X, float).reshape(-1, 3)
        ok = super().inside(X, margin_px)
        idx = np.flatnonzero(ok)
        if len(idx):
            ok[idx[self.carved(X[idx])]] = False
        return ok


# ---------------------------------------------------------------- visibility by ray casting

class Occluder:
    """First-hit queries of the rays from the camera centre through given points against the mesh.  The triangles are binned by their image bounding boxes in cells of `cell` pixels, so a ray tests the few triangles
    of the cell its pixel falls in (exact: a triangle that the ray crosses has the ray's pixel inside its bounding box)."""

    def __init__(self, V, F, cam, cell=8):
        self.cam, self.cell = cam, cell
        w, h = cam.size
        self.nx, self.ny = -(-w // cell), -(-h // cell)
        uv, z = cam.project(V)
        U, Vv = uv[F][:, :, 0], uv[F][:, :, 1]
        front = (z[F] > 1.0).all(1)       # a triangle behind or crossing the camera plane cannot occlude a point in front of the object
        cx0 = np.clip(np.floor(U.min(1) / cell).astype(int), 0, self.nx - 1)
        cx1 = np.clip(np.floor(U.max(1) / cell).astype(int), 0, self.nx - 1)
        cy0 = np.clip(np.floor(Vv.min(1) / cell).astype(int), 0, self.ny - 1)
        cy1 = np.clip(np.floor(Vv.max(1) / cell).astype(int), 0, self.ny - 1)
        cells, tris = [], []
        ti = np.flatnonzero(front)
        for dy in range(int((cy1 - cy0)[ti].max()) + 1 if len(ti) else 0):
            for dx in range(int((cx1 - cx0)[ti].max()) + 1):
                m = ti[(cx0[ti] + dx <= cx1[ti]) & (cy0[ti] + dy <= cy1[ti])]
                cells.append((cy0[m] + dy) * self.nx + cx0[m] + dx)
                tris.append(m)
        cells, tris = np.concatenate(cells), np.concatenate(tris)
        o = np.argsort(cells, kind='stable')
        self.tris = tris[o]
        self.start = np.searchsorted(cells[o], np.arange(self.nx * self.ny + 1))
        A, E1, E2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        self.centre = cam.centre
        # Moller-Trumbore with the ray-independent parts precomputed: det = d . n, u = d . m1 / det, v = d . m2 / det, t = tnum / det   (tv = c - A)
        tv = self.centre - A
        self.n, self.m1, self.m2 = np.cross(E2, E1), np.cross(E2, tv), np.cross(tv, E1)
        self.tnum = np.einsum('ij,ij->i', E2, np.cross(tv, E1))

    def first_hit(self, P):
        """Distance (mm) from the camera centre to the first mesh surface along the ray through each point of P (np.inf: none) and the distance to the point itself -> (t_first (n,), t_point (n,))."""
        P = np.asarray(P, float).reshape(-1, 3)
        d = P - self.centre
        tp = np.linalg.norm(d, axis=1)
        d /= tp[:, None]
        uv, _ = self.cam.project(P)
        cell = (np.clip((uv[:, 1] // self.cell).astype(int), 0, self.ny - 1)) * self.nx + np.clip((uv[:, 0] // self.cell).astype(int), 0, self.nx - 1)
        tf = np.full(len(P), np.inf)
        order = np.argsort(cell, kind='stable')
        cs = cell[order]
        edges = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
        for a, b in zip(edges[:-1], edges[1:]):
            c = cs[a]
            cand = self.tris[self.start[c]:self.start[c + 1]]
            if len(cand) == 0:
                continue
            n, m1, m2, tn = self.n[cand], self.m1[cand], self.m2[cand], self.tnum[cand]
            step = max(int(3e6 // len(cand)), 1)
            for q0 in range(a, b, step):
                q = order[q0:min(q0 + step, b)]
                dq = d[q]
                det = dq @ n.T
                ok = np.abs(det) > 1e-12
                inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
                u = (dq @ m1.T) * inv
                v = (dq @ m2.T) * inv
                t = tn[None, :] * inv
                hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6)
                tf[q] = np.where(hit, t, np.inf).min(axis=1)
        return tf, tp

    def visible(self, P, tol=0.5):
        """Boolean: the first surface hit lies within `tol` mm (along the ray) of the point, i.e. the point is seen from this camera."""
        tf, tp = self.first_hit(P)
        return tf >= tp - tol


def view_cosine(P, N, cam):
    """cos of the angle between the outward normal N (n,3) at the points P and the direction from P to the camera centre."""
    d = cam.centre - P
    return np.einsum('ij,ij->i', N, d) / np.linalg.norm(d, axis=1)


def contour_generator(V, F, N, cam):
    """Points of the surface where the (vertex-normal) smooth surface is tangent to the viewing ray (n . (c - x) = 0), found on the mesh edges whose end vertices lie on different sides.  Returns (n,3);
    no visibility test (the caller keeps the points seen from the camera and on the silhouette boundary)."""
    c = cam.centre
    d = c - V
    g = np.einsum('ij,ij->i', N, d) / np.linalg.norm(d, axis=1)
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    ga, gb = g[E[:, 0]], g[E[:, 1]]
    m = ga * gb < 0
    lam = ga[m] / (ga[m] - gb[m])
    return V[E[m, 0]] + lam[:, None] * (V[E[m, 1]] - V[E[m, 0]])
