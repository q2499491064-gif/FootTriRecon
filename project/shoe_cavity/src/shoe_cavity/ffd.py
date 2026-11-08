"""Zonal free-form deformation of the section control-point lattice (design §4).

An FFD with an ``n_length`` × 4 × 4 control lattice is placed on the *graded* last. Along the width and in height
the basis is Bernstein (degree 3, a handful of smooth modes); along the length it is either

* ``length_basis = "bspline"`` (default): a clamped uniform B-spline of degree ``bspline_degree`` (cubic) with
  ``n_length`` control planes. Every plane influences only its neighbourhood (support ≈ (degree+1)/(n_length−degree)
  of the length), so a change at the instep does not drag the ball section along, or
* ``length_basis = "bernstein"``: the global Sederberg basis of degree n_length − 1 (the first version, 6 planes at
  0, 20 … 100 % L), where every plane influences the whole length.

Both bases form a partition of unity (a uniform mode is exactly "scale about the midline / about the sole"). The
parameter coordinates are

    s = x / L                      length, control planes at the Greville abscissae of the basis
    t = ½ + (y − y_m,i) / B        across the width, relative to the bottom midline y_m,i of station i
    u = (z − z_b,i) / H            height above the station's lowest point z_b,i

so the lattice follows the sole: the bottom layer of control points (u = 0) is the sole surface, and
locking its vertical displacement keeps the whole bottom profile (heel rise, toe spring, pitch, ball
contact) fixed. The FFD acts on the 21 × 32 section control points of the lattice; since the skin
surface is linear in those points, the deformation is exactly linear in the design variables ``d``:

    P'(d) = P + ΔP(d),     ΔP = A d      (``SectionFFD.A``, dense, (S·M·3, n_var))

Design variables (7·n_length − 2; 40 for the six-plane Bernstein layout): only lateral (y) and vertical (z)
displacements, x is locked.

    w[a, c]   a = 0…n−1, c = 0…3   lateral *stretch* of lattice node (a, ·, c): Δy = w·ω_b,  ω_b = 2b/3 − 1
                                  (the section width at that plane/height grows by ≈ 2w, midline fixed)       4n
    sh[a]     a = 1…n−2            lateral *shift* of a whole plane (all b, c)                                  n−2
    hu[a]     a = 0…n−1            vertical *lift* Δz = (c/3)·hu  (0 at the sole, full at the top)              n
    hd[a]     a = 0…n−1            vertical *dome* Δz = (c/3)·ρ_b·hd, ρ_b = 1 − ω_b² (centre up, edges fixed)   n

Every mode is zero at the heel/toe poles and at the sole, and both bases reproduce constants, so the modes are
exactly "scale the width about the midline" and "scale the height above the sole" for sections away from the ends.

Smoothness energy  E(d) = ½ dᵀ H d  with H = w2·H_2nd + w_arap·H_arap + diag(toe weight, ridge):

* H_2nd   second differences of the node displacement field along a, b and c;
* H_arap  linearised as-rigid-as-possible energy on the section control net: for every control point
          the residual of its edge-difference displacements after the best local infinitesimal
          rotation (rotations and translations cost nothing, stretching and shearing do);
* toe weight on the planes at s ≥ 0.9 (the toe box), so the toe shape of the style stays.
"""
from __future__ import annotations

from math import comb

import numpy as np
import scipy.sparse as sp

from .config import FFDConfig
from .last_metrics import LatticeGeometry, station_refs
from .last_param import LastLattice


def bernstein(n: int, x: np.ndarray) -> np.ndarray:
    """(len(x), n+1) Bernstein basis of degree n."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)[:, None]
    k = np.arange(n + 1)[None, :]
    return np.array([comb(n, i) for i in range(n + 1)])[None, :] * x**k * (1.0 - x) ** (n - k)


def bspline_knots(n: int, degree: int) -> np.ndarray:
    """Clamped uniform knot vector on [0, 1] for ``n`` control points."""
    if n < degree + 1:
        raise ValueError(f"a degree-{degree} B-spline needs at least {degree + 1} control planes, got {n}")
    inner = np.linspace(0.0, 1.0, n - degree + 1)[1:-1]
    return np.r_[np.zeros(degree + 1), inner, np.ones(degree + 1)]


def bspline_basis(n: int, degree: int, x: np.ndarray) -> np.ndarray:
    """(len(x), n) clamped uniform B-spline basis (Cox–de Boor); partition of unity, local support."""
    t = bspline_knots(n, degree)
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    B = np.zeros((len(x), len(t) - 1))
    for i in range(len(t) - 1):
        B[:, i] = (x >= t[i]) & (x < t[i + 1])
    B[x >= 1.0, n - 1] = 1.0  # right end: the last non-empty span
    for k in range(1, degree + 1):
        Bk = np.zeros((len(x), len(t) - 1 - k))
        for i in range(len(t) - 1 - k):
            a = t[i + k] - t[i]
            b = t[i + k + 1] - t[i + 1]
            if a > 0:
                Bk[:, i] += (x - t[i]) / a * B[:, i]
            if b > 0:
                Bk[:, i] += (t[i + k + 1] - x) / b * B[:, i + 1]
        B = Bk
    return B


def greville(n: int, degree: int) -> np.ndarray:
    """Greville abscissae of the clamped uniform B-spline: the parameter where control plane a sits."""
    t = bspline_knots(n, degree)
    return np.array([t[i + 1 : i + degree + 1].mean() for i in range(n)])


class SectionFFD:
    """FFD of a lattice ``lat`` (the graded base last); see the module docstring."""

    TOE_S = 0.9  # planes at s ≥ TOE_S carry the toe weight

    def __init__(self, lat: LastLattice, cfg: FFDConfig | None = None):
        cfg = cfg or FFDConfig()
        if (cfg.n_width, cfg.n_height) != (4, 4):
            raise NotImplementedError("the variable layout is defined for 4 control nodes across the width and in height")
        n = int(cfg.n_length)
        if cfg.length_basis not in ("bspline", "bernstein"):
            raise ValueError(f"length_basis must be 'bspline' or 'bernstein', got {cfg.length_basis!r}")
        if n < 4:
            raise ValueError("at least 4 control planes along the length are needed")
        self.cfg = cfg
        self.n_len = n
        self.node_s = greville(n, cfg.bspline_degree) if cfg.length_basis == "bspline" else np.arange(n) / (n - 1.0)
        self.lat = lat
        S, M, _ = lat.P.shape
        zb, ym = station_refs(lat, LatticeGeometry(lat))
        P = lat.P
        self.zb, self.ym = zb, ym
        self.box_width = 2.0 * np.abs(P[:, :, 1] - ym[:, None]).max() + 2 * cfg.pad  # width of the lattice box
        self.box_height = float((P[:, :, 2] - zb[:, None]).max()) + cfg.pad
        s = (P[:, :, 0] / lat.length).reshape(-1)
        t = (0.5 + (P[:, :, 1] - ym[:, None]) / self.box_width).reshape(-1)
        u = ((P[:, :, 2] - zb[:, None]) / self.box_height).reshape(-1)
        self.coords = np.c_[s, t, u]
        Bs = bspline_basis(n, cfg.bspline_degree, s) if cfg.length_basis == "bspline" else bernstein(n - 1, s)  # (SM, n)
        Bt, Bu = bernstein(3, t), bernstein(3, u)  # (SM, 4), (SM, 4)

        # ---- variables -> node displacement field N[v, a, b, c, (x, y, z)] --------------------
        omega = 2.0 * np.arange(4) / 3.0 - 1.0
        rho = 1.0 - omega**2
        cz = np.arange(4) / 3.0
        names, groups, planes = [], [], []
        nodes = []

        def add(name, group, a, fy=None, fz=None):
            N = np.zeros((n, 4, 4, 3))
            if fy is not None:
                N[a, :, :, 1] = fy
            if fz is not None:
                N[a, :, :, 2] = fz
            names.append(name)
            groups.append(group)
            planes.append(a)
            nodes.append(N)

        for a in range(n):
            for c in range(4):
                add(f"w_a{a}_c{c}", "stretch", a, fy=omega[:, None] * np.ones((1, 4)) * (np.arange(4) == c)[None, :])
        for a in range(1, n - 1):
            add(f"sh_a{a}", "shift", a, fy=np.ones((4, 4)))
        for a in range(n):
            add(f"hu_a{a}", "lift", a, fz=np.ones((4, 1)) * cz[None, :])
        for a in range(n):
            add(f"hd_a{a}", "dome", a, fz=rho[:, None] * cz[None, :])
        self.names = names
        self.groups = groups
        self.planes = np.array(planes)
        self.nodes = np.array(nodes)  # (n_var, n, 4, 4, 3)
        self.n_var = len(names)

        # ---- A: control point displacement as a linear map of the variables ---------------------
        dP = np.einsum("ma,mb,mc,vabck->vmk", Bs, Bt, Bu, self.nodes)  # (n_var, SM, 3)
        self.A = dP.reshape(self.n_var, S * M * 3).T.copy()  # (S·M·3, n_var)
        self.S, self.M = S, M
        self.bounds = np.full(self.n_var, cfg.d_max)  # cumulative bound |d| ≤ d_max
        self.step = np.full(self.n_var, min(cfg.d_step, cfg.d_max))  # per linearisation round |d − d_lin| ≤ d_step

        # ---- smoothness Hessian -------------------------------------------------------------
        self.H_2nd = self._second_difference_hessian()
        self.H_arap = self._arap_hessian()
        base = (
            cfg.w_second_diff * self.H_2nd + cfg.w_arap * self.H_arap + cfg.w_ridge * np.eye(self.n_var)
        )
        weights = np.ones(self.n_var)
        weights[self.node_s[self.planes] >= self.TOE_S - 1e-9] = cfg.toe_weight  # toe planes: stiffer, the toe shape is a style item
        self.H = base + np.diag((weights - 1.0) * np.diag(base))
        self.H = 0.5 * (self.H + self.H.T)

    # ---- helpers ------------------------------------------------------------------------
    def node_displacement(self, d: np.ndarray) -> np.ndarray:
        """(n_length, 4, 4, 3) displacement of the FFD control nodes."""
        return np.tensordot(np.asarray(d, float), self.nodes, axes=(0, 0))

    def delta_P(self, d: np.ndarray) -> np.ndarray:
        return (self.A @ np.asarray(d, float)).reshape(self.S, self.M, 3)

    def apply(self, d: np.ndarray) -> LastLattice:
        return self.lat.copy(self.lat.P + self.delta_P(d))

    def energy(self, d: np.ndarray) -> float:
        d = np.asarray(d, float)
        return 0.5 * float(d @ self.H @ d)

    def zone_of_variable(self, v: int) -> str:
        s = self.node_s[self.planes[v]]
        for hi, name in ((0.3, "heel"), (0.55, "waist/instep"), (0.8, "forefoot"), (0.95, "forefoot/toe")):
            if s < hi - 1e-9:
                return name
        return "toe"

    # ---- energies -------------------------------------------------------------------------
    def _second_difference_hessian(self) -> np.ndarray:
        N = self.nodes  # (n_var, n, 4, 4, 3)
        rows = [
            N[:, :-2] - 2 * N[:, 1:-1] + N[:, 2:],  # along the length
            N[:, :, :-2] - 2 * N[:, :, 1:-1] + N[:, :, 2:],  # across the width
            N[:, :, :, :-2] - 2 * N[:, :, :, 1:-1] + N[:, :, :, 2:],  # in height
        ]
        R = np.concatenate([r.reshape(self.n_var, -1) for r in rows], axis=1).T
        return R.T @ R

    def _arap_hessian(self) -> np.ndarray:
        S, M = self.S, self.M
        P = self.lat.P.reshape(S * M, 3)

        def vid(i, j):
            return i * M + (j % M)

        blocks_r, blocks_c, blocks_v = [], [], []
        row = 0
        for i in range(1, S - 1):  # the poles are single points (no vertex of their own)
            for j in range(M):
                v = vid(i, j)
                nb = [vid(i, j - 1), vid(i, j + 1), vid(i - 1, j), vid(i + 1, j)]
                e = P[v] - P[nb]  # (4, 3)
                K = np.concatenate([_skew(x) for x in e], axis=0)  # (12, 3)
                Pi = np.eye(12) - K @ np.linalg.pinv(K)  # removes the best local rotation
                D = np.zeros((12, 3 * (S * M)))
                for k, n in enumerate(nb):
                    D[3 * k : 3 * k + 3, 3 * v : 3 * v + 3] = np.eye(3)
                    D[3 * k : 3 * k + 3, 3 * n : 3 * n + 3] = -np.eye(3)
                R = Pi @ D
                nz = np.nonzero(np.abs(R) > 1e-14)
                blocks_r.append(nz[0] + row)
                blocks_c.append(nz[1])
                blocks_v.append(R[nz])
                row += 12
        R = sp.csr_matrix(
            (np.concatenate(blocks_v), (np.concatenate(blocks_r), np.concatenate(blocks_c))), shape=(row, 3 * S * M)
        )
        self._R = R
        RA = R @ self.A
        return np.asarray(RA.T @ RA)

    def arap_energy_of_displacement(self, dP: np.ndarray) -> float:
        """‖R ΔP‖² for an arbitrary displacement field (S, M, 3) of the control points: zero for translations
        and infinitesimal rotations (diagnostic for the ARAP term)."""
        r = self._R @ np.asarray(dP, float).reshape(-1)
        return float(r @ r)


def _skew(e: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])
