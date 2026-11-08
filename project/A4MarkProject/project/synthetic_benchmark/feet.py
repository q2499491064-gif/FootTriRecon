"""Foot sources and placement on the virtual A4 sheet.

Sources
- foot3d_mv : Foot3D Multiview GT scans (standing, load-bearing, metres, floor z=0, open bottom,
              leg cut at ~0.2 m). Preferred: the plantar contact shape matches standing capture.
- foot3d_meshes : Foot3D Meshes (mostly suspended, unloaded). Sole is curved; optional flattening.
- FIND samples : not implemented here (needs the FIND network); interface left in `load_foot`.
"""
import numpy as np

from measurement.objio import load_obj


def load_foot(path, unit_scale=1000.0):
    V, F = load_obj(path)
    return V * unit_scale, F


def footprint_axis(V, z_band=4.0):
    """Heel->toe unit axis in XY from the near-floor points (wider end = forefoot)."""
    fp = V[V[:, 2] <= V[:, 2].min() + z_band][:, :2]
    c = fp.mean(0)
    _, E = np.linalg.eigh(np.cov((fp - c).T))
    ax, side = E[:, 1], E[:, 0]
    s, t = (fp - c) @ ax, (fp - c) @ side
    if np.ptp(t[s > np.percentile(s, 66)]) < np.ptp(t[s < np.percentile(s, 33)]):
        ax = -ax
    return ax, c


def flatten_sole(V, depth=2.0):
    """Optional for unloaded scans: press the lowest `depth` mm onto the floor."""
    V = V.copy()
    V[:, 2] -= V[:, 2].min()
    V[:, 2] = np.where(V[:, 2] < depth, 0.0, V[:, 2] - depth)
    return V


def mirror(V, F):
    """Left <-> right: reflect y and flip face winding."""
    return V * np.array([1.0, -1.0, 1.0]), F[:, ::-1].copy()


def leg_geometry(V, z_top=None):
    """Axis of the cut shin: (start point, unit axis, radius), or None if the scan has no usable cut ring."""
    if z_top is None:
        z_top = V[:, 2].max()
    ring = V[V[:, 2] >= z_top - 3.0]
    lower = V[(V[:, 2] >= z_top - 45.0) & (V[:, 2] <= z_top - 35.0)]
    if len(ring) < 10 or len(lower) < 10:
        return None
    c_top, c_low = ring.mean(0), lower.mean(0)
    axis = c_top - c_low
    axis /= np.linalg.norm(axis)
    r = 0.97 * np.median(np.linalg.norm((ring - c_top) - ((ring - c_top) @ axis)[:, None] * axis, axis=1))
    return c_top - 15.0 * axis, axis, r


def leg_extension(V, z_top=None, height=600.0, n_seg=48):
    """A closed cylinder continuing the cut shin up to `height` mm (silhouette-only proxy).

    Real photos show the leg leaving the frame and covering the heel in the top view; the
    Foot3D cut at ~200 mm would otherwise leave an unrealistic stub."""
    geo = leg_geometry(V, z_top)
    if geo is None:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    start, axis, r = geo
    length = (height - start[2]) / max(axis[2], 0.3)
    a = np.cross(axis, [1.0, 0, 0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    circ = np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b
    # rings every <= 20 mm: very long triangles would be drawn with straight edges and mis-render radial distortion
    n_ring = max(2, int(np.ceil(length / 20.0)) + 1)
    rings = [start + length * k / (n_ring - 1) * axis + r * circ for k in range(n_ring)]
    Vc = np.vstack(rings + [start[None], (start + length * axis)[None]])
    c0, c1 = n_ring * n_seg, n_ring * n_seg + 1
    Fc = []
    for k in range(n_ring - 1):
        for i in range(n_seg):
            j = (i + 1) % n_seg
            p, q = k * n_seg, (k + 1) * n_seg
            Fc += [[p + i, p + j, q + j], [p + i, q + j, q + i]]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        Fc += [[c0, j, i], [c1, (n_ring - 1) * n_seg + i, (n_ring - 1) * n_seg + j]]
    return Vc, np.array(Fc)


def place_on_paper(V, rng, cfg, paper=(210.0, 297.0)):
    """Rotate/translate the foot so its axis runs along +Y (heel low Y), with random yaw and offset.

    Returns placed vertices and the 4x4 transform (source -> world)."""
    ax, c = footprint_axis(V)
    yaw = np.radians(rng.uniform(-1, 1) * cfg.get('yaw_deg', 10.0))
    target = np.array([np.sin(yaw), np.cos(yaw)])
    ang = np.arctan2(target[1], target[0]) - np.arctan2(ax[1], ax[0])
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]])
    W = (V - np.array([c[0], c[1], 0.0])) @ R.T
    W[:, 2] -= W[:, 2].min()
    low = W[W[:, 2] <= 80.0]
    s = low[:, :2] @ target
    L = np.ptp(s)
    centre_x = paper[0] / 2 + rng.uniform(-1, 1) * cfg.get('x_offset_mm', 10.0)
    heel_y = (paper[1] - L) / 2 + rng.uniform(-1, 1) * cfg.get('y_offset_mm', 8.0)
    shift = np.array([centre_x - low[:, 0].mean(), heel_y - (low[:, :2] @ np.array([0, 1.0])).min(), 0.0])
    W = W + shift
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = shift - R @ np.array([c[0], c[1], 0.0])
    T[2, 3] -= (V @ R.T)[:, 2].min() - 0.0
    return W, T
