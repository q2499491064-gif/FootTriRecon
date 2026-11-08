"""Development foot inputs for part 2: a parametric synthetic foot and the Foot3D loader.

The synthetic foot is a closed loft of flat-soled super-ellipse sections along the foot axis,
in the canonical left-foot frame (pternion at x = 0, toe tip at x = FL, lateral +y, floor z = 0).
It has a smooth tip (no separate toes) and no shank, so its second toe comes from the anatomical
window of the spec (``toe2_window``, ``toe2_window_edge``); its purpose is (i) tests with known geometry and (ii) populations for pipeline demos.
It is **not** a substitute for real scans when numbers go into a report — use the Foot3D
Multiview scans for that (``load_foot3d_multiview``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .geometry import grid_to_mesh
from .meshio import read_obj

# anchor profiles as fractions of FW (extents from the axis) and absolute heights (mm)
_U = np.array([0.0, 0.03, 0.08, 0.16, 0.30, 0.45, 0.50, 0.55, 0.60, 0.65, 0.72, 0.76, 0.82, 0.90, 0.96, 1.0])
_MED = np.array([0.0, 0.22, 0.30, 0.33, 0.30, 0.36, 0.40, 0.45, 0.49, 0.52, 0.55, 0.54, 0.49, 0.38, 0.22, 0.0])
_LAT = np.array([0.0, 0.22, 0.31, 0.33, 0.31, 0.36, 0.39, 0.43, 0.45, 0.45, 0.44, 0.43, 0.40, 0.31, 0.17, 0.0])
_H = np.array([30.0, 62.0, 80.0, 88.0, 84.0, 74.0, 71.0, 62.0, 52.0, 45.0, 39.0, 36.0, 31.0, 25.0, 18.0, 11.0])


@dataclass
class SyntheticFootParams:
    FL: float = 265.0
    FW: float = 100.0  # ball width (M1–M5), nominal
    IH: float = 72.0  # instep height at u = 0.5 (nominal)
    height_scale: float = 1.0  # extra vertical scale (changes girths, not IH nominal)
    n_u: int = 140
    n_theta: int = 96
    n_lower: float = 3.0  # super-ellipse exponent of the lower arc (rounded, nearly flat sole)
    n_upper: float = 2.1  # exponent of the dorsal dome
    kappa: float = 0.25  # widest point at z = kappa · section height


def synthetic_foot(p: SyntheticFootParams | None = None, **kw) -> tuple[np.ndarray, np.ndarray]:
    """Closed synthetic foot mesh (mm) in the canonical frame; returns (V, F)."""
    p = p or SyntheticFootParams(**kw)
    h_raw = PchipInterpolator(_U, _H)
    hs = p.height_scale * p.IH / float(h_raw(0.5))  # instep height at u = 0.5 equals IH (× height_scale)
    med = PchipInterpolator(_U, _MED * p.FW)
    lat = PchipInterpolator(_U, _LAT * p.FW)
    hh = PchipInterpolator(_U, _H * hs)
    tau = np.linspace(0, 1, p.n_u)
    u = (1 - np.cos(np.pi * tau)) / 2  # cosine clustering at heel/toe
    th = np.linspace(-np.pi / 2, 3 * np.pi / 2, p.n_theta, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    expo = np.where(s < 0, p.n_lower, p.n_upper)
    cy = np.sign(c) * np.abs(c) ** (2.0 / expo)
    sz = np.abs(s) ** (2.0 / expo)  # unit-height profile of each arc
    rows = []
    for ui in u[1:-1]:
        m, l, h = float(med(ui)), float(lat(ui)), float(hh(ui))
        hw, yc = (m + l) / 2.0, (l - m) / 2.0
        zc = p.kappa * h
        z = np.where(s < 0, zc * (1.0 - sz), zc + (h - zc) * sz)
        rows.append(np.c_[np.full(p.n_theta, ui * p.FL), yc + hw * cy, z])
    G = np.stack(rows)  # (n_u-2, n_theta, 3)
    heel = np.array([0.0, 0.0, p.kappa * float(hh(0.0))])
    toe = np.array([p.FL, 0.0, p.kappa * float(hh(1.0))])
    top = np.broadcast_to(heel, (1, p.n_theta, 3))
    bot = np.broadcast_to(toe, (1, p.n_theta, 3))
    V, F = grid_to_mesh(np.concatenate([top, G, bot]))
    return V, F


def add_shank(V: np.ndarray, F: np.ndarray, radius: float = 25.0, z_top: float = 200.0, x_c: float | None = None, n: int = 48):
    """Union-by-concatenation of a vertical cylinder (shank stand-in) above the heel/ankle.

    The cylinder is a separate closed shell starting at z = 0.55·height of the heel; sections of
    the combined mesh therefore contain an extra loop above the foot (as in a real scan where the
    shank continues upward), which exercises the 'leg component' handling. Not watertight as one
    shell, only used for feature tests.
    """
    x_c = float(0.16 * V[:, 0].max()) if x_c is None else x_c
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    z0 = 0.45 * z_top
    ring = np.c_[x_c + radius * np.cos(ang), radius * np.sin(ang)]
    bot = np.c_[ring, np.full(n, z0)]
    top = np.c_[ring, np.full(n, z_top)]
    Vc = np.vstack([bot, top, [[x_c, 0, z0]], [[x_c, 0, z_top]]])
    Fc = []
    for i in range(n):
        j = (i + 1) % n
        Fc += [[i, n + j, j], [i, n + i, n + j], [2 * n, i, j], [2 * n + 1, n + j, n + i]]
    return np.vstack([V, Vc]), np.vstack([F, np.asarray(Fc, np.int64) + len(V)])


def random_pose(V: np.ndarray, F: np.ndarray, rng: np.random.Generator, mirror: bool = False):
    """Rigid world pose: random yaw, random xy offset, optional left↔right mirror. Floor stays z = 0."""
    ang = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    W = V @ R.T + np.array([rng.uniform(-200, 200), rng.uniform(-200, 200), 0.0])
    G = F
    if mirror:
        W = W * np.array([1.0, -1.0, 1.0])
        G = F[:, ::-1].copy()
    return W, G


def synthetic_population(n: int, rng: np.random.Generator | None = None, FL_mean: float = 265.0):
    """Parameter sets for ``n`` feet with realistic correlations (ball width and instep scale with length)."""
    rng = rng or np.random.default_rng(0)
    out = []
    for _ in range(n):
        z = rng.standard_normal(3)
        FL = FL_mean + 12.0 * z[0]
        FW = 0.375 * FL + 3.5 * (0.6 * z[0] + 0.8 * z[1]) + 0.0
        IH = 0.27 * FL + 3.0 * (0.5 * z[0] + 0.85 * z[2])
        out.append(SyntheticFootParams(FL=FL, FW=FW, IH=IH))
    return out


# --------------------------------------------------------------------------------------
# Foot3D
# --------------------------------------------------------------------------------------


def load_foot3d_multiview(root, sid: str, subdir: str = "foot3d_mv"):
    """Load a Foot3D Multiview ground-truth scan: ``<root>/<subdir>/<sid>/mesh.obj`` (metres, floor z = 0,
    open sole, shank cut). Returns (V_mm, F) in the scanner/world frame — pass through ``canonicalize``."""
    path = Path(root) / subdir / sid / "mesh.obj"
    V, F = read_obj(path)
    return V * 1000.0, F


def infer_footedness(Vc_left_assumed: np.ndarray) -> tuple[str, float]:
    """Guess left/right from the arch gap (medial side has the larger gap between the floor-contact
    footprint and the overall outline in the mid-foot). Input: mesh aligned *assuming a left foot*
    (``canonicalize(..., "left")``). Returns ("left"|"right", confidence in [0, 1]); a flat foot
    gives low confidence — prefer the recorded footedness when available."""
    V = Vc_left_assumed
    FL = float(V[V[:, 2] <= 35, 0].max() - V[:, 0].min())
    u = (V[:, 0]) / FL
    band = (u > 0.35) & (u < 0.60) & (V[:, 2] <= 0.12 * FL)
    allp, lowp = V[band], V[band & (V[:, 2] <= 4.0)]
    if len(lowp) < 10:
        return "left", 0.0
    gap_neg = lowp[:, 1].min() - allp[:, 1].min()  # gap on −y (medial for a left foot)
    gap_pos = allp[:, 1].max() - lowp[:, 1].max()
    conf = float(min(1.0, abs(gap_neg - gap_pos) / 10.0))
    return ("left" if gap_neg >= gap_pos else "right"), conf
