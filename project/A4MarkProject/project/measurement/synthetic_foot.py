"""Synthetic meshes for testing the size-algorithm spec without scans (analytic shapes and a foot-like model).

A left foot (toes toward +x, floor z = 0, units mm) built as the smooth union of simple
primitives, meshed with marching cubes. It has a heel, an instep, a forefoot, five distinct
toes, a medial arch cut-out and an optional leg, so the toe/M1/M5/arch rules all get
exercised. It is NOT an anatomical model: it only provides meshes with known construction
parameters for invariance and stability tests. numpy (+ scikit-image for `make_foot`).
"""
import numpy as np

# toe table: (y of toe axis, x of tip, radius). Left foot, medial side is -y.
TOES = [(-36.0, 250.0, 9.0), (-17.0, 248.0, 7.5), (-2.0, 237.0, 7.0), (11.0, 226.0, 6.5), (22.0, 213.0, 6.0)]
TOES_TOUCHING = [(-34.0, 250.0, 9.5), (-17.0, 247.0, 7.5), (-2.0, 237.0, 7.0), (11.0, 226.0, 6.5), (22.0, 213.0, 6.0)]  # no gap between toes 1-2
FL_NOMINAL = 250.0  # heel back is at x = 0, longest toe tip at x = 250


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _ellipsoid(x, y, z, c, r):
    qx, qy, qz = (x - c[0]) / r[0], (y - c[1]) / r[1], (z - c[2]) / r[2]
    k0 = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
    k1 = np.sqrt((qx / r[0]) ** 2 + (qy / r[1]) ** 2 + (qz / r[2]) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def _capsule(x, y, z, a, b, rad):
    px, py, pz = x - a[0], y - a[1], z - a[2]
    ab = np.asarray(b, float) - np.asarray(a, float)
    t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / (ab @ ab), 0.0, 1.0)
    return np.sqrt((px - t * ab[0]) ** 2 + (py - t * ab[1]) ** 2 + (pz - t * ab[2]) ** 2) - rad


def _sdf(x, y, z, leg, arch, achilles, toe_smooth, toes):
    d = _ellipsoid(x, y, z, (42, 0, 40), (42, 31, 40))                     # heel
    d = _smin(d, _ellipsoid(x, y, z, (110, 0, 40), (60, 40, 40)), 8.0)       # instep
    d = _smin(d, _ellipsoid(x, y, z, (165, 0, 18), (55, 47, 18)), 6.0)       # forefoot
    for ty, tx, tr in toes:
        d = _smin(d, _capsule(x, y, z, (190.0, ty, tr), (tx - tr, ty, tr), tr), toe_smooth)
    if leg:
        d = _smin(d, _capsule(x, y, z, (45, 0, 60), (45, 0, 130), 33.0), 10.0)
    if achilles:  # tendon / calf bulge protruding ~11 mm behind the heel at z >= 55 mm
        d = _smin(d, _capsule(x, y, z, (4, 0, 70), (4, 0, 130), 15.0), 6.0)
    if arch:
        d = np.maximum(d, -_ellipsoid(x, y, z, (105, -30, 0), (50, 32, 22)))  # medial arch void
    return np.maximum(d, -z)  # floor


def make_foot(spacing=1.0, closed=True, leg=True, arch=True, achilles=False, toe_smooth=1.0, toes=None):
    """Return (V, F): left foot, mm, floor z = 0, toes toward +x.

    closed=False removes the faces lying on the floor (open scan, no sole). toe_smooth is the smooth-union radius (mm)
    between toes and `toes` the (y, tip x, radius) table; TOES_TOUCHING with toe_smooth=3 gives a marginal big-toe / second-toe valley.
    """
    from skimage.measure import marching_cubes  # scikit-image: only the foot-like model needs it

    xs = np.arange(-30.0, 270.0 + spacing, spacing)
    ys = np.arange(-70.0, 70.0 + spacing, spacing)
    zs = np.arange(-1.0, 165.0 + spacing, spacing)
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    for k, zv in enumerate(zs):  # slab by slab keeps memory small
        vol[:, :, k] = _sdf(X, Y, zv, leg, arch, achilles, toe_smooth, TOES if toes is None else toes)
    vol[:, :, 0] = 1.0  # strictly outside below the floor
    V, F, _, _ = marching_cubes(vol, level=0.0, spacing=(spacing,) * 3)
    V = V + np.array([xs[0], ys[0], zs[0]])
    V[:, 2] = np.clip(V[:, 2], 0.0, None)
    F = F[:, ::-1] if _signed_volume(V, F) < 0 else F
    if not closed:
        F = F[V[F][:, :, 2].max(1) > 0.01]
    return V, F


def _signed_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)


def subdivide(V, F):
    """Flat 1-to-4 midpoint subdivision (geometry unchanged, more vertices)."""
    edges = {}
    V = list(map(tuple, V))
    out = []

    def mid(i, j):
        key = (min(i, j), max(i, j))
        if key not in edges:
            V.append(tuple((np.array(V[i]) + np.array(V[j])) / 2))
            edges[key] = len(V) - 1
        return edges[key]

    for a, b, c in F:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return np.array(V), np.array(out)


def rigid(V, angle_deg, shift):
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return V @ R.T + np.asarray(shift, float)


def mirror_y(V, F):
    """Mirror across the xz plane; flips face order so normals stay outward."""
    return V * np.array([1.0, -1.0, 1.0]), F[:, ::-1]


def write_obj(path, V, F):
    with open(path, 'w') as fh:
        np.savetxt(fh, V, fmt='v %.6f %.6f %.6f')
        np.savetxt(fh, F + 1, fmt='f %d %d %d')


# ---------------------------------------------------------------- analytic shapes (spec section 9)

def box(lx, ly, lz):
    x, y = lx / 2, ly / 2
    V = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0],
                  [-x, -y, lz], [x, -y, lz], [x, y, lz], [-x, y, lz]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, F


def prism(poly_yz, x0=-125.0, x1=125.0):
    """Closed prism along x whose cross-section is the convex polygon poly_yz = [(y, z), ...] (counter-clockwise)."""
    k = len(poly_yz)
    V = np.array([[x, y, z] for x in (x0, x1) for y, z in poly_yz], float)
    F = []
    for i in range(k):
        j = (i + 1) % k
        F += [[i, j, k + j], [i, k + j, k + i]]
    for i in range(1, k - 1):
        F += [[0, i + 1, i], [k, k + i, k + i + 1]]
    return V, np.array(F)


def half_ellipsoid(a, b, c, n_u=120, n_v=60, closed=True):
    us = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    vs = np.linspace(0, np.pi / 2, n_v)  # 0 = equator (z=0), pi/2 = top
    V = [[a * np.cos(v) * np.cos(u), b * np.cos(v) * np.sin(u), c * np.sin(v)] for v in vs[:-1] for u in us]
    V.append([0, 0, c])
    V = np.array(V)
    F = []
    for i in range(n_v - 2):
        for j in range(n_u):
            a0, a1 = i * n_u + j, i * n_u + (j + 1) % n_u
            b0, b1 = (i + 1) * n_u + j, (i + 1) * n_u + (j + 1) % n_u
            F += [[a0, a1, b1], [a0, b1, b0]]
    top = len(V) - 1
    for j in range(n_u):
        F.append([(n_v - 2) * n_u + j, (n_v - 2) * n_u + (j + 1) % n_u, top])
    if closed:
        V = np.vstack([V, [0, 0, 0]])
        ctr = len(V) - 1
        for j in range(n_u):
            F.append([ctr, (j + 1) % n_u, j])
    return V, np.array(F)


def ellipse_arc_half(b, c, n=200000):
    t = np.linspace(0, np.pi, n)
    pts = np.c_[b * np.cos(t), c * np.sin(t)]
    return np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()


def cylinder(radius, z0, z1, center, n=64):
    """Closed vertical cylinder (two caps), e.g. a leg proxy."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[center[0] + radius * np.cos(th), center[1] + radius * np.sin(th)]
    V = np.vstack([np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z1)], [[*center, z0]], [[*center, z1]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.array(F)
