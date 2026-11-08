"""Surface-level wrap of the cavity: where the foot surface lies relative to the last, point by point.

The scalar design (``chance.py``) constrains 7 numbers (ball width, girths, heel width, …) of the last. Two surfaces that
agree in those numbers can still be far apart where the numbers say nothing (a medial instep bulge, a lateral forefoot
that is too loose): the scalars measure sizes, not whether the foot sits inside the cavity. This module measures that
directly, and the design of ``wrap_design.py`` constrains it.

Pieces
------
``sample_foot``      points, outward normals, area weights and zone labels of the covered part of a foot surface
``register``         foot → last frame (the project's "absolute" pairing: x − heel clearance, sole on the section's own
                     bottom, lateral axis from the sole's contact midline)
``Projector``        signed room  c = (last surface − foot point) along the last's outward normal  at the foot samples
                     (c > 0: the foot lies inside the last, c < 0: the foot presses on the cavity wall), the
                     parameters (τ, t) of the nearest lattice surface point and the linear weights  S(τ, t) = W·P
``wrap_metrics``     zone-wise statistics of c against a target ease

Frames: last frame  x heel → toe, y left, z up;  foot canonical frame  x pternion → toe, left foot lateral = +y,
floor z = 0 (``foot_dev``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .last_metrics import LatticeGeometry, station_refs
from .last_param import LastLattice, bspline_basis

ZONES = ("heel", "midfoot", "forefoot", "toes")
SIDES = ("dorsal", "lateral", "medial", "front", "back")
U_EDGES = (0.0, 0.22, 0.52, 0.80, 1.0)  # zone borders as fractions of FL


# --------------------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------------------


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (outward for outward-oriented faces)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fa = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    A = np.zeros(len(V))
    for k in range(3):
        np.add.at(A, F[:, k], fa / 3.0)
    return A


# --------------------------------------------------------------------------------------
# foot samples
# --------------------------------------------------------------------------------------


@dataclass
class FootSamples:
    """Covered part of a foot surface, sampled (foot canonical frame, mm)."""

    X: np.ndarray  # (K, 3) points
    N: np.ndarray  # (K, 3) outward unit normals
    area: np.ndarray  # (K,) surface area each sample stands for (mm²)
    u: np.ndarray  # (K,) x / FL
    side: np.ndarray  # (K,) index into SIDES
    zone: np.ndarray  # (K,) index into ZONES
    FL: float
    idx: np.ndarray | None = None  # (K,) mesh vertex of each sample (to read the same points off a perturbed copy of the mesh)

    def __len__(self) -> int:
        return len(self.X)

    def subset(self, m: np.ndarray) -> "FootSamples":
        return FootSamples(self.X[m], self.N[m], self.area[m], self.u[m], self.side[m], self.zone[m], self.FL, None if self.idx is None else self.idx[m])

    def resample(self, V: np.ndarray, F: np.ndarray) -> "FootSamples":
        """The same mesh vertices on another mesh with the same connectivity (an observed / perturbed foot); the classification
        (zone, side) stays that of the original."""
        return FootSamples(V[self.idx], vertex_normals(V, F)[self.idx], self.area, self.u, self.side, self.zone, self.FL, self.idx)


def classify(X: np.ndarray, N: np.ndarray, FL: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = X[:, 0] / FL
    zone = np.clip(np.searchsorted(U_EDGES, u, side="right") - 1, 0, len(ZONES) - 1)
    side = np.full(len(X), SIDES.index("dorsal"))
    side[N[:, 1] > 0.45] = SIDES.index("lateral")  # left foot: lateral = +y
    side[N[:, 1] < -0.45] = SIDES.index("medial")
    side[N[:, 0] > 0.7] = SIDES.index("front")
    side[N[:, 0] < -0.7] = SIDES.index("back")
    return u, side, zone


def sample_foot(
    V: np.ndarray, F: np.ndarray, FL: float, spacing: float = 3.5, z_max: float = 110.0, plantar_z: float = 12.0, seed: int = 0
) -> FootSamples:
    """Poisson-disc-like thinning (``spacing`` mm) of the mesh vertices that lie on the shoe-covered part of the foot: above
    the sole (plantar faces below ``plantar_z`` are dropped: no data and no wall there), below ``z_max`` (the shank), within
    the foot's length. Area weights = the vertex areas summed over the thinned neighbourhood (so that statistics are
    area-weighted, not density-weighted). ``V`` is a foot in its canonical frame (pternion at x = 0, floor z = 0)."""
    N = vertex_normals(V, F)
    A = vertex_areas(V, F)
    ok = (V[:, 0] > 2.0) & (V[:, 0] < FL - 1.0) & (V[:, 2] < z_max) & ~((N[:, 2] < -0.3) & (V[:, 2] < plantar_z))
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    order = rng.permutation(idx)
    tree = cKDTree(V[idx])
    taken = np.zeros(len(V), bool)
    keep = []
    pos = {int(i): k for k, i in enumerate(idx)}
    blocked = np.zeros(len(idx), bool)
    for i in order:
        k = pos[int(i)]
        if blocked[k]:
            continue
        keep.append(int(i))
        blocked[tree.query_ball_point(V[i], spacing)] = True
        taken[i] = True
    keep = np.array(keep)
    # area: every candidate vertex hands its area to the nearest kept vertex
    d, j = cKDTree(V[keep]).query(V[idx])
    area = np.bincount(j, weights=A[idx], minlength=len(keep))
    u, side, zone = classify(V[keep], N[keep], FL)
    return FootSamples(V[keep], N[keep], area, u, side, zone, FL, keep)


# --------------------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------------------


@dataclass
class Placement:
    """Foot → last frame:  turn about the vertical axis through (``px``, 0) by ``yaw`` (rad), then
    x' = x − heel_clearance,  y' = y + dy,  z' = z + z_b(x')  (the sole rests on the last's own bottom
    at the same station: toe spring and heel rise carry the foot, as in the project's height comparison)."""

    heel_clearance: float
    dy: float
    zb_x: np.ndarray  # last frame x grid
    zb: np.ndarray  # bottom height of the last at x
    yaw: float = 0.0
    px: float = 0.0  # pivot of the yaw in the foot frame (x)

    def apply(self, X: np.ndarray) -> np.ndarray:
        xf, yf = X[:, 0], X[:, 1]
        if self.yaw != 0.0:
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            xf, yf = self.px + c * (X[:, 0] - self.px) - s * X[:, 1], s * (X[:, 0] - self.px) + c * X[:, 1]
        x = xf - self.heel_clearance
        return np.c_[x, yf + self.dy, X[:, 2] + np.interp(x, self.zb_x, self.zb)]


def heel_point_x(lat: LastLattice, slope: float = 1.0, x_max: float = 40.0, step: float = 0.25) -> float:
    """x of the last's rear bottom endpoint (the 楦底后端点 of GB/T 3293-2017): the lattice origin x = 0 is the rear pole, the extreme heel
    point of the cap, which lies behind the bottom. The bottom curve z_b(x) climbs into the cap there; the endpoint is where it
    climbs no faster than ``slope`` (1 = 45°) going forward. 4.75 mm for the GB-aligned base last (the named parameter
    ``AllowanceBands.heel_point_x``; slope 0.5 / 2.0 give 7.0 / 2.75 mm). The definition of GB/T 2703 is not checked."""
    geom = LatticeGeometry(lat)
    x = np.arange(step, x_max, step)
    zb = geom.curves(x)[:, :, 2].min(axis=1)
    climb = -np.gradient(zb, x)
    ok = climb <= slope
    return float(x[int(np.argmax(ok))]) if ok.any() else float(x_max)


def seat_range(bands, tol: float = 1.5) -> tuple[float, float]:
    """Placement range dx (x' = x + dx) of the GB seating of ``AllowanceBands``: the pternion lies ``heel_clearance`` behind the bottom
    endpoint, i.e. at dx = −frame_offset; ± ``tol`` is the room the placement search has (the table values of GB/T 3293-2017
    round to about 1 mm)."""
    return -bands.frame_offset - tol, -bands.frame_offset + tol


def make_placement(V_foot: np.ndarray, FL: float, lat: LastLattice, heel_clearance: float, dy: float | None = None) -> Placement:
    """Placement of a foot on a last. ``dy`` None: the lateral offset that puts the contact midline of the sole on the last's
    bottom midline, averaged over the heel (u 0.05–0.18) and the forefoot (u 0.60–0.78), the two places where the sole
    really touches the ground."""
    geom = LatticeGeometry(lat)
    xg = np.linspace(0.5, lat.length - 0.5, 400)
    zb_g = geom.curves(xg)[:, :, 2].min(axis=1)
    if dy is None:
        zb, ym = station_refs(lat, geom)
        x_st = lat.P[:, 0, 0]
        off = []
        for lo, hi in ((0.05, 0.18), (0.60, 0.78)):
            m = (V_foot[:, 0] > lo * FL) & (V_foot[:, 0] < hi * FL) & (V_foot[:, 2] < 3.0)
            if m.sum() > 20:
                xl = 0.5 * (lo + hi) * FL - heel_clearance
                off.append(float(np.interp(xl, x_st, ym)) - float(V_foot[m, 1].mean()))
        dy = float(np.mean(off)) if off else 0.0
    return Placement(heel_clearance, float(dy), xg, zb_g)


# --------------------------------------------------------------------------------------
# projection onto the lattice skin
# --------------------------------------------------------------------------------------


class Projector:
    """Signed room of points to the skin of a ``LastLattice`` and the linear maps that go with it.

    A dense grid of the skin (n_tau × n_t) serves as the closest-point set; the room is measured along the outward normal of
    the nearest grid point,  c = −(p − v)·n  (positive when p lies inside the last).  The nearest point's parameters (τ, t)
    give the weights of the control points:  S(τ, t) = Σ_ij N_i(τ) B_j(t) P_ij  (natural cubic spline through the stations,
    periodic cubic B-spline in the section angle),  so a control point displacement ΔP changes the room by  n · Σ W ΔP.
    """

    def __init__(self, lat: LastLattice, n_tau: int = 280, n_t: int = 480):
        self.lat = lat
        S, M = lat.n_stations, lat.n_ctrl
        tau = np.linspace(0.0, 1.0, n_tau)
        t = np.linspace(0.0, M, n_t, endpoint=False)
        G = lat.surface_grid(n_tau, n_t)
        dG_dtau = np.gradient(G, axis=0)
        dG_dt = (np.roll(G, -1, axis=1) - np.roll(G, 1, axis=1)) * 0.5  # periodic in t
        n = np.cross(dG_dtau, dG_dt)
        norm = np.linalg.norm(n, axis=2, keepdims=True)
        n = n / np.maximum(norm, 1e-30)
        cen = G.reshape(-1, 3).mean(axis=0)
        sgn = np.sign(np.mean(np.einsum("ijk,ijk->ij", n[5:-5], G[5:-5] - cen)))
        n = n * (sgn if sgn != 0 else 1.0)
        # rows 0 and n_tau−1 are the poles (all points coincide): use the axis direction
        n[0], n[-1] = np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
        self.G, self.n = G.reshape(-1, 3), n.reshape(-1, 3)
        self.tau_g, self.t_g = np.repeat(tau, n_t), np.tile(t, n_tau)
        self.tree = cKDTree(self.G)
        self._spl = CubicSpline(lat.tau, np.eye(S), bc_type="natural")
        self.S, self.M = S, M

    def query(self, X: np.ndarray):
        """(room c, normals n at the nearest skin points, τ, t, nearest skin point) for the points X (K, 3)."""
        d, j = self.tree.query(X)
        n = self.n[j]
        c = -np.einsum("ij,ij->i", X - self.G[j], n)
        return c, n, self.tau_g[j], self.t_g[j], self.G[j]

    def weights(self, tau: np.ndarray, t: np.ndarray) -> np.ndarray:
        """(K, S·M) weights W with  S(τ_k, t_k) = Σ_p W[k, p] P_p  (p = i·M + j)."""
        Ns = self._spl(np.clip(tau, 0.0, 1.0))  # (K, S)
        Bt = bspline_basis(t, self.M)  # (K, M)
        return np.einsum("ki,kj->kij", Ns, Bt).reshape(len(tau), self.S * self.M)


def room_to_last(lat: LastLattice, X_last: np.ndarray, proj: Projector | None = None) -> np.ndarray:
    return (proj or Projector(lat)).query(X_last)[0]


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------


def wrap_metrics(c: np.ndarray, samples: FootSamples, target: np.ndarray | None = None, press: float = 2.0, loose: float = 8.0) -> dict:
    """Area-weighted statistics of the room ``c`` (mm) over the foot samples, overall and per zone / side.

    ``press``: a point counts as pressed when c < −press … the share with c < 0 (foot beyond the wall) is also given.
    ``loose``: share with c > loose. ``target`` (per point): RMS and mean of c − target (the tracking error of the design).
    ``pressure_mm``: area-weighted RMS of the penetration max(−c, 0) — the depth the wall would have to give way to."""
    w = samples.area / samples.area.sum()

    def stats(m: np.ndarray) -> dict:
        if not m.any():
            return {"share": 0.0}
        ww = w[m] / w[m].sum()
        cc = c[m]
        out = {
            "share": float(w[m].sum()),
            "n": int(m.sum()),
            "beyond": float((ww * (cc < 0.0)).sum()),
            "pressed": float((ww * (cc < -press)).sum()),
            "loose": float((ww * (cc > loose)).sum()),
            "excess": float((ww * (cc - (0.0 if target is None else target[m]) > 4.0)).sum()),  # looser than the zone's target by more than 4 mm
            "pressure_mm": float(np.sqrt((ww * np.minimum(cc, 0.0) ** 2).sum())),
            "mean": float((ww * cc).sum()),
            "p5": float(np.quantile(cc, 0.05)),
            "p50": float(np.quantile(cc, 0.5)),
            "p95": float(np.quantile(cc, 0.95)),
        }
        if target is not None:
            e = cc - target[m]
            out["track_rms"] = float(np.sqrt((ww * e**2).sum()))
            out["track_mean"] = float((ww * e).sum())
        return out

    out = {"all": stats(np.ones(len(c), bool))}
    for k, z in enumerate(ZONES):
        out["zone_" + z] = stats(samples.zone == k)
    for k, s in enumerate(SIDES):
        out["side_" + s] = stats(samples.side == k)
    return out
