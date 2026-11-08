"""Parametric last: a lattice of section control points  P[i, j]  (station i, control point j).

Model
-----
* S station planes ⟂ the last's length axis x, at positions x_i = x(τ_i), τ_i = i/(S−1).
  ``spacing="cosine"`` clusters stations towards heel and toe, x(τ) = L (1 − cos πτ)/2, because
  the section size of a rounded end grows like √x: the loft is then ~linear in τ at the caps
  (``"uniform"`` is the plain 0, 5, …, 100 % layout and is kept for comparison).
* Each interior station holds a closed, periodic, uniform cubic B-spline with M control points
  P[i, :, 1:3] = (y, z); control point 0 sits at the bottom (angle −90° about the section's
  centroid) and the index grows counter-clockwise in the (y, z) plane. Station 0 and S−1 are
  poles (all M control points equal = the extreme heel / toe point).
* The surface is the *skin*  S(τ, t) = Σ_j N_j(t) Q_j(τ),  where Q_j(τ) is the natural cubic
  spline (C²) through the 3-D points P[:, j]. It is linear in P, interpolates every fitted
  section exactly and is G2 away from the poles — so scaling, grading and the FFD of later
  steps are plain linear maps on P.

Fit quality is measured against the original mesh by a symmetric (sampled) surface distance;
``body_mask`` excludes the tooling "chimney" of the Open Run last (leg above the heel, z > 55 mm
for x < 0.45 L) that is irrelevant for foot fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .geometry import bidirectional_distance, grid_to_mesh, polygon_area, resample_closed
from .meshio import is_watertight, mesh_volume
from .sections import outer_loop_yz


# --------------------------------------------------------------------------------------
# B-spline helpers
# --------------------------------------------------------------------------------------


def bspline_basis(t: np.ndarray, M: int) -> np.ndarray:
    """Periodic uniform cubic B-spline basis. ``t`` in [0, M) → (len(t), M) matrix."""
    t = np.asarray(t, float) % M
    k = np.floor(t).astype(int)
    u = t - k
    w = np.stack(
        [(1 - u) ** 3 / 6, (3 * u**3 - 6 * u**2 + 4) / 6, (-3 * u**3 + 3 * u**2 + 3 * u + 1) / 6, u**3 / 6],
        axis=1,
    )
    B = np.zeros((len(t), M))
    rows = np.arange(len(t))
    for c, off in enumerate((-1, 0, 1, 2)):
        np.add.at(B, (rows, (k + off) % M), w[:, c])
    return B


def station_positions(n_stations: int, length: float, spacing: str = "cosine") -> tuple[np.ndarray, np.ndarray]:
    """(τ_i, x_i) for the station planes."""
    tau = np.linspace(0.0, 1.0, n_stations)
    if spacing == "uniform":
        x = length * tau
    elif spacing == "cosine":
        x = length * (1.0 - np.cos(np.pi * tau)) / 2.0
    else:
        raise ValueError(f"unknown station spacing {spacing!r}")
    return tau, x


def fit_section(
    yz: np.ndarray, n_ctrl: int = 32, orth_iters: int = 3, smooth: float = 1e-5, theta0: float = -np.pi / 2
) -> tuple[np.ndarray, dict]:
    """Fit a closed periodic cubic B-spline with ``n_ctrl`` control points to a closed 2-D polyline.

    Parameters are first assigned by polar angle about the area centroid (so control point j sits
    near angle θ0 + 2πj/M); ``orth_iters`` rounds of foot-point reprojection then make the fit
    approach the orthogonal-distance optimum. Returns control points (M, 2) and diagnostics.
    """
    M = n_ctrl
    p = yz if polygon_area(yz) > 0 else yz[::-1]  # counter-clockwise
    q = resample_closed(p, 1000)
    cen = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - cen[1], q[:, 0] - cen[0])
    # star-shapedness: the polar angle must wind exactly once along the polyline
    dang = np.diff(np.r_[ang, ang[0]])
    dang = (dang + np.pi) % (2 * np.pi) - np.pi
    winding_neg = float((dang < -1e-9).sum())
    t = ((ang - theta0) % (2 * np.pi)) / (2 * np.pi) * M
    D2 = np.roll(np.eye(M), 1, 0) - 2 * np.eye(M) + np.roll(np.eye(M), -1, 0)
    reg = smooth * len(q) * D2.T @ D2
    tt = np.linspace(0, M, 3000, endpoint=False)
    Btt = bspline_basis(tt, M)
    P = None
    for it in range(orth_iters + 1):
        B = bspline_basis(t, M)
        P = np.linalg.solve(B.T @ B + reg, B.T @ q)
        if it < orth_iters:
            _, j = cKDTree(Btt @ P).query(q)
            t = tt[j]
    C = Btt @ P
    d1, _ = cKDTree(C).query(q)
    d2, _ = cKDTree(q).query(C)
    return P, {"max_err": float(max(d1.max(), d2.max())), "rms_err": float(np.sqrt((d1**2).mean())), "nonstar": winding_neg}


# --------------------------------------------------------------------------------------
# lattice
# --------------------------------------------------------------------------------------


@dataclass
class LastLattice:
    """Control-point lattice P (S, M, 3) of a last in the *last frame* (x forward, y left, z up)."""

    P: np.ndarray
    tau: np.ndarray
    length: float
    spacing: str = "cosine"
    meta: dict = field(default_factory=dict)

    @property
    def n_stations(self) -> int:
        return self.P.shape[0]

    @property
    def n_ctrl(self) -> int:
        return self.P.shape[1]

    def copy(self, P: np.ndarray | None = None) -> "LastLattice":
        return LastLattice(
            P=(self.P if P is None else P).copy(),
            tau=self.tau.copy(),
            length=self.length,
            spacing=self.spacing,
            meta=dict(self.meta),
        )

    # -- evaluation ---------------------------------------------------------------
    def rows(self, tau_eval: np.ndarray) -> np.ndarray:
        """Control curves Q_j(τ): (n_tau, M, 3) via natural cubic splines through the stations."""
        S, M, _ = self.P.shape
        spl = CubicSpline(self.tau, self.P.reshape(S, -1), bc_type="natural")
        return spl(tau_eval).reshape(len(tau_eval), M, 3)

    def surface_grid(self, n_tau: int = 240, n_t: int = 360) -> np.ndarray:
        """Surface points on a (n_tau × n_t) grid in (τ, t); rows 0 and n_tau−1 are the poles."""
        tau_eval = np.linspace(0.0, 1.0, n_tau)
        Q = self.rows(tau_eval)
        B = bspline_basis(np.linspace(0, self.n_ctrl, n_t, endpoint=False), self.n_ctrl)
        G = np.einsum("tm,rmk->rtk", B, Q)
        G[0] = self.P[0].mean(axis=0)
        G[-1] = self.P[-1].mean(axis=0)
        return G

    def to_mesh(self, n_tau: int = 240, n_t: int = 360) -> tuple[np.ndarray, np.ndarray]:
        """Closed triangle mesh of the skin surface (outward-oriented, poles as single vertices)."""
        return grid_to_mesh(self.surface_grid(n_tau, n_t))

    def station_curve(self, i: int, n: int = 400) -> np.ndarray:
        """3-D points of the fitted section curve at station i."""
        B = bspline_basis(np.linspace(0, self.n_ctrl, n, endpoint=False), self.n_ctrl)
        return B @ self.P[i]

    # -- I/O ----------------------------------------------------------------------
    def save(self, path) -> None:
        np.savez_compressed(path, P=self.P, tau=self.tau, length=self.length, spacing=self.spacing)

    @staticmethod
    def load(path) -> "LastLattice":
        z = np.load(path, allow_pickle=False)
        return LastLattice(P=z["P"], tau=z["tau"], length=float(z["length"]), spacing=str(z["spacing"]))


def fit_lattice(
    V: np.ndarray,
    F: np.ndarray,
    n_stations: int = 21,
    n_ctrl: int = 32,
    spacing: str = "cosine",
    orth_iters: int = 3,
) -> LastLattice:
    """Fit the lattice to a closed last mesh given in the last frame (x ∈ [0, L], heel at 0)."""
    L = float(V[:, 0].max())
    if abs(float(V[:, 0].min())) > 1e-6:
        raise ValueError("last must be in the last frame: heel-back at x = 0")
    tau, xs = station_positions(n_stations, L, spacing)
    P = np.zeros((n_stations, n_ctrl, 3))
    P[0] = V[V[:, 0].argmin()]
    P[-1] = V[V[:, 0].argmax()]
    diag = []
    for i in range(1, n_stations - 1):
        yz = outer_loop_yz(V, F, xs[i])
        if yz is None:
            raise RuntimeError(f"empty section at x = {xs[i]:.2f}")
        ctrl, d = fit_section(yz, n_ctrl, orth_iters)
        P[i, :, 0] = xs[i]
        P[i, :, 1:] = ctrl
        diag.append({"station": i, "x": float(xs[i]), **d})
    lat = LastLattice(P=P, tau=tau, length=L, spacing=spacing)
    lat.meta["section_fit"] = diag
    return lat


# --------------------------------------------------------------------------------------
# error evaluation
# --------------------------------------------------------------------------------------


def body_mask(P: np.ndarray, length: float, z_neck: float = 55.0, x_front: float = 0.45) -> np.ndarray:
    """True for surface points that matter for foot fit: everything except the leg "chimney"
    (z > z_neck for x < x_front·L) of the Open Run last, which is a tooling stub."""
    return (P[:, 2] <= z_neck) | (P[:, 0] >= x_front * length)


def reconstruction_error(
    lat: LastLattice, V: np.ndarray, F: np.ndarray, n_samples: int = 60000, n_tau: int = 240, n_t: int = 360
) -> dict:
    """Symmetric surface distance between lattice skin and the original mesh (sampled)."""
    Vr, Fr = lat.to_mesh(n_tau, n_t)
    r = bidirectional_distance(V, F, Vr, Fr, n=n_samples)
    out = {"n_vertices_recon": len(Vr), "recon_watertight": is_watertight(Fr), "recon_volume": mesh_volume(Vr, Fr)}
    for name, pts, d in (("a2b", r["PA"], r["dA"]), ("b2a", r["PB"], r["dB"])):
        m = body_mask(pts, lat.length)
        out[f"{name}_body_mean"] = float(d[m].mean())
        out[f"{name}_body_p99"] = float(np.percentile(d[m], 99))
        out[f"{name}_body_max"] = float(d[m].max())
        out[f"{name}_all_mean"] = float(d.mean())
        out[f"{name}_all_p99"] = float(np.percentile(d, 99))
        out[f"{name}_all_max"] = float(d.max())
    mb = np.concatenate([r["dA"][body_mask(r["PA"], lat.length)], r["dB"][body_mask(r["PB"], lat.length)]])
    out["body_mean"] = float(mb.mean())
    out["body_rms"] = float(np.sqrt((mb**2).mean()))
    out["body_p99"] = float(np.percentile(mb, 99))
    out["body_max"] = float(mb.max())
    out["all_mean"], out["all_rms"], out["all_p99"], out["all_max"] = r["mean"], r["rms"], r["p99"], r["max"]
    return out
