"""Minimal mesh I/O (numpy only): OBJ and STL (binary or ASCII) readers, OBJ writer.

Meshes are returned as ``(V, F)`` with ``V`` float64 (n, 3) and ``F`` int64 (m, 3).
STL vertices are welded so the result is an indexed mesh.
"""
from __future__ import annotations

import numpy as np


def read_obj(path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, float).reshape(-1, 3), np.asarray(faces, np.int64).reshape(-1, 3)


def write_obj(path, V: np.ndarray, F: np.ndarray) -> None:
    with open(path, "w") as fh:
        for v in V:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in F:
            fh.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")


def weld(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld an (m, 3, 3) triangle soup into an indexed mesh (exact coordinate match)."""
    flat = tri.reshape(-1, 3)
    V, inv = np.unique(flat, axis=0, return_inverse=True)
    return V.astype(float), inv.reshape(-1, 3).astype(np.int64)


def read_stl(path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        if 84 + 50 * n == len(data):  # binary STL
            rec = np.frombuffer(
                data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84
            )
            return weld(rec["v"].astype(np.float64))
    text = data.decode("ascii", errors="ignore").split()
    # ASCII STL: every "vertex" keyword is followed by x y z
    coords = [
        [float(text[i + 1]), float(text[i + 2]), float(text[i + 3])]
        for i, t in enumerate(text)
        if t == "vertex"
    ]
    return weld(np.asarray(coords).reshape(-1, 3, 3))


def read_mesh(path) -> tuple[np.ndarray, np.ndarray]:
    p = str(path).lower()
    if p.endswith(".obj"):
        return read_obj(path)
    if p.endswith(".stl"):
        return read_stl(path)
    raise ValueError(f"unsupported mesh format: {path}")


def face_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def is_watertight(F: np.ndarray) -> bool:
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cnt == 2))


def mirror_mesh(V: np.ndarray, F: np.ndarray, axis: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Reflect along ``axis`` and flip winding so face normals stay outward."""
    V2 = V.copy()
    V2[:, axis] *= -1.0
    return V2, F[:, ::-1].copy()


def subdivide(V: np.ndarray, F: np.ndarray, max_edge: float, max_rounds: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint (1→4) subdivision until every edge is ≤ ``max_edge`` (used to refine coarse test meshes)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    for _ in range(max_rounds):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        if np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).max() <= max_edge:
            break
        es = np.sort(e, axis=1)
        uniq, inv = np.unique(es, axis=0, return_inverse=True)
        mid = 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])
        nv = len(V)
        V = np.vstack([V, mid])
        inv = inv.reshape(-1)
        m = len(F)
        m01, m12, m20 = nv + inv[:m], nv + inv[m : 2 * m], nv + inv[2 * m :]
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        F = np.concatenate(
            [np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1), np.stack([m01, m12, m20], 1)]
        )
    return V, F
