"""Put a free-standing foot scan (Foot3D Meshes, metres, arbitrary file frame, flat cut across the lower leg) on a floor.

The scans of the Meshes set carry no floor: the file frame is the scanner's, the cut plane of the leg is at the maximal z, and the sole
is tilted by 9-21 degrees from the file z axis. The floor is taken from the scan alone: the supporting plane of the sole is the face
cluster of the convex hull with the largest area among the faces that look downwards (the heel, the ball and the toes lie on it; the
arch is bridged by the hull). The scan is rotated (proper rotation, so the chirality is kept) such that this plane normal becomes the
z axis (up = away from the foot) and the plane z = 0, millimetres; the yaw is left as it is (the measurement finds its own axis).
"""
import numpy as np
from scipy.spatial import ConvexHull


def sole_plane(V, up_hint=np.array([0.0, 0.0, 1.0]), max_tilt_deg=45.0, cluster_deg=6.0):
    """Supporting plane of the sole: (unit normal pointing out of the sole (downwards), offset d) with n . x + d <= 0 for every vertex
    (d = -max n . x). The faces of the convex hull whose normal is within `max_tilt_deg` of -up_hint are grouped by normal (within `cluster_deg` of
    the largest face of the group) and the group with the largest area wins; the normal of the group is its area-weighted mean."""
    h = ConvexHull(V)
    tri = V[h.simplices]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = h.equations[:, :3]
    down = -np.asarray(up_hint, float) / np.linalg.norm(up_hint)
    cand = np.nonzero(n @ down >= np.cos(np.radians(max_tilt_deg)))[0]
    if len(cand) == 0:
        raise ValueError('no downward face on the convex hull of the scan')
    best, best_area = None, -1.0
    cos_c = np.cos(np.radians(cluster_deg))
    for i in cand[np.argsort(-area[cand])][:40]:         # seeds: the 40 largest downward faces
        grp = cand[(n[cand] @ n[i]) >= cos_c]
        a = area[grp].sum()
        if a > best_area:
            best, best_area = grp, a
    nm = (n[best] * area[best, None]).sum(0)
    nm /= np.linalg.norm(nm)
    d = -float((V @ nm).max())
    return nm, d, float(best_area), int(len(best))


def rotation_to_z(n_up):
    """Proper rotation R with R @ n_up = e_z."""
    z = np.array([0.0, 0.0, 1.0])
    n_up = n_up / np.linalg.norm(n_up)
    v = np.cross(n_up, z)
    s, c = np.linalg.norm(v), float(n_up @ z)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def put_on_floor(V_m, unit_scale=1000.0, up_hint=np.array([0.0, 0.0, 1.0])):
    """Vertices in metres (or `unit_scale`-times units) -> millimetres, sole plane at z = 0, leg upwards. Returns (V_mm, info)."""
    V = np.asarray(V_m, float) * unit_scale
    n_down, d, area, nface = sole_plane(V, up_hint)
    R = rotation_to_z(-n_down)
    W = V @ R.T
    z0 = float(W[:, 2].min())
    W[:, 2] -= z0
    tilt = float(np.degrees(np.arccos(np.clip(-n_down @ np.asarray(up_hint, float) / np.linalg.norm(up_hint), -1, 1))))
    return W, dict(tilt_deg=tilt, sole_area_mm2=area, sole_faces=nface, R=R.tolist(), shift_z=-z0)
