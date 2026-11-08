"""Wrap-constrained cavity design: a chance constraint on the room at every covered foot point.

What is new relative to ``chance.py``: the constraints are on the surface, not on seven scalars. Let c_k(P) be the room at
foot sample k (``wrap.Projector``: c > 0 the foot lies inside the wall, c < 0 it presses on it). With the foot surface known
to ± σ_k along its normal, the design asks

    tight   P( c_k ≥ −κ_k ) ≥ 1 − ε          →   c_k(P) ≥ −κ_k + z_ε σ_k             (second-order cone, Gaussian)
    target  c_k(P) ≈ t_k                     (least squares, area weighted: the wrap the zone is meant to have)

κ_k is how far the wall may be *inside* the foot without the foot feeling a pressure above p_max: the printed wall is an
elastic shell that stretches when the foot is bigger than the cavity. A circular shell of thickness h and modulus E whose radius
is too small by δ is stretched by δ/R and presses with  p = E h δ / R² ,  so

    κ = p_max R² / (E h) + κ_tissue          R = (section girth)/2π                    (``compliance``)

A stiff wall (large E h) allows little, a soft lattice more; the limit is per station and per material instead of a band that
has no material in it. (Plain compliance model — the modulus of a lattice has to be measured on a printed coupon.)

Variables: the 75 FFD modes of the project (large, smooth, style preserving) plus a residual normal offset r_ij of every
control point of the 21 × 32 lattice (local); x is locked (stations stay planar) and so are the sole contact points and
the two poles. The linear model of the room is rebuilt after every solve (re-projection of the foot points onto the new
skin) with a trust region. The tight rows are relaxed by a penalised slack, never dropped, and the relaxation is reported.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from .chance import _solve_robust
from .ffd import SectionFFD
from .last_metrics import LatticeGeometry, station_refs
from .last_param import LastLattice
from .wrap import FootSamples, Placement, Projector, SIDES, ZONES, make_placement, vertex_normals


# --------------------------------------------------------------------------------------
# what the wall is meant to do, per zone
# --------------------------------------------------------------------------------------


def _profile(u, knots):
    k = np.asarray(knots, float)
    return np.interp(u, k[:, 0], k[:, 1])


@dataclass
class WrapSpec:
    """Targets, tolerances and uncertainty of the room, all in mm. Numbers are the project's own bands translated to the surface
    where there is one (ball width +0…4 → +0…2 per side, ball girth −3…+4 → ±0.6 mean normal, instep girth 0…7 → 0…1.1, heel
    width ±2 → ±1 per side, toe thickness +7), the rest are estimates marked as such."""

    # target room t(u): sides / dorsal / back, as (u, mm) knots
    t_side: tuple = ((0.0, 0.5), (0.22, 0.5), (0.5, 1.0), (0.72, 1.5), (0.85, 3.5), (1.0, 5.0))
    t_dorsal: tuple = ((0.0, 2.0), (0.3, 1.5), (0.5, 1.5), (0.7, 3.0), (0.85, 6.5), (1.0, 7.0))
    t_back: float = 1.0
    # wall (the tight side): shell of thickness h and modulus E (MPa), pressure limit (kPa), soft tissue allowance (mm)
    E_mpa: float = 1.0
    h_mm: float = 2.0
    p_max_kpa: float = 4.0
    # the shoe's own stiffening along the foot (heel counter, toe cap are solid skins in the styles): multiplier of E over u = x/FL
    stiff_u: tuple = ((0.0, 2.0), (0.17, 2.0), (0.25, 1.0), (0.85, 1.0), (0.9, 2.0), (1.0, 2.0))
    kappa_tissue: float = 0.5
    kappa_min: float = 0.5
    kappa_max: float = 5.0
    # uncertainty of the foot surface along its normal (mm, 1σ): sides, dorsal, heel/back, toe box (estimates, assumed like the
    # contract's ASSUMED_SIGMA: FW 1.5, IH 2.0, HW 1.5); ``sigma_scale`` multiplies all of them
    sigma_side: float = 1.0
    sigma_dorsal: float = 1.5
    sigma_back: float = 1.2
    sigma_toe: float = 1.5
    sigma_scale: float = 1.0
    # heel cup guard (decision thread 2026-10-23: the fitted heel of the MVP meshes is too narrow and too far forward, so the wall there is not to be trusted):
    # the heel cup is the part of the foot with x/FL < ``heel_guard_u`` and height above the sole < ``heel_guard_h`` (mm). ``sigma_heel_extra`` (mm, added
    # in quadrature to the σ of the samples there; 0 = off) asks for more room in the cup; ``design_wrap(heel_fallback=True)`` gives the cup back to the graded base last.
    sigma_heel_extra: float = 0.0
    heel_guard_u: float = 0.20
    heel_guard_h: float = 25.0
    # where the pternion may sit (mm in front of the lattice origin = the rear pole of the cavity, x' = x + dx; the toe room is then
    # L − FL − dx). GB/T 3293-2017 seats it heel_clearance behind the bottom endpoint, which lies heel_point_x in front of the origin:
    # nominal dx = heel_point_x − heel_clearance = −bands.frame_offset, ± a tolerance. The defaults are that range for the default
    # bands (5.5 mm, 4.75 mm, ±1.5 mm; ``wrap.seat_range``); pass the range of the case at hand.
    dx_min: float = -2.25
    dx_max: float = 0.75
    sigma_place: float = 0.0  # where the foot settles in the shoe (mm, 1σ in x and y): seen by a surface of normal n as σ_place·|n_xy|
    eps_tight: float = 0.01
    weight_tight_slack: float = 40.0  # penalty per mm of relaxed tight constraint (area share weighted)
    w_dorsal_fit: float = 0.5  # the dorsal tracking weight relative to the sides (the throat region is covered by the tongue / laces)
    # extra room at chosen parts of the foot (mm, ≥ 0), added to the target t: ``relief(S)`` → (len(S),). None = off; the forefoot rules (``forefoot_rules``,
    # bunion / fifth-toe relief) use it; with None the design is the same as without this field.
    relief: Callable[[FootSamples], np.ndarray] | None = None

    def target(self, S: FootSamples) -> np.ndarray:
        t = np.where(S.side == SIDES.index("dorsal"), _profile(S.u, self.t_dorsal), _profile(S.u, self.t_side))
        t = np.where(S.side == SIDES.index("back"), self.t_back, t)
        if self.relief is not None:
            extra = np.asarray(self.relief(S), float)
            if extra.shape != (len(S),) or not np.isfinite(extra).all() or (extra < 0).any():
                raise ValueError("WrapSpec.relief must return a finite, non-negative extra room (mm) for every sample")
            t = t + extra
        return t

    def sigma(self, S: FootSamples) -> np.ndarray:
        s = np.full(len(S), self.sigma_side)
        s[S.side == SIDES.index("dorsal")] = self.sigma_dorsal
        s[S.side == SIDES.index("back")] = self.sigma_back
        s[S.zone == ZONES.index("toes")] = self.sigma_toe
        s = s * self.sigma_scale
        s2 = s**2 + (self.sigma_place * np.linalg.norm(S.N[:, :2], axis=1)) ** 2
        if self.sigma_heel_extra:
            s2 = s2 + np.where(self.in_heel_cup(S), self.sigma_heel_extra**2, 0.0)
        return np.sqrt(s2)

    def in_heel_cup(self, S: FootSamples) -> np.ndarray:
        """Samples of the heel cup: x/FL below ``heel_guard_u`` and height above the sole below ``heel_guard_h``."""
        return (S.u < self.heel_guard_u) & (S.X[:, 2] < self.heel_guard_h)

    def kappa(self, S: FootSamples, girth_x: np.ndarray, girth: np.ndarray) -> np.ndarray:
        """Allowed compression (mm) at each sample from the local section girth (``girth`` at ``girth_x``, last frame)."""
        R = np.interp(S.X[:, 0], girth_x, girth) / (2.0 * np.pi)
        E = self.E_mpa * _profile(S.u, self.stiff_u)
        k = (self.p_max_kpa * 1e-3) * R**2 / (E * self.h_mm) + self.kappa_tissue  # kPa → MPa
        return np.clip(k, self.kappa_min, self.kappa_max)


def section_girth(lat: LastLattice, xs: np.ndarray) -> np.ndarray:
    C = LatticeGeometry(lat).curves(np.clip(xs, 0.5, lat.length - 0.5))
    seg = np.linalg.norm(np.roll(C[:, :, 1:], -1, axis=1) - C[:, :, 1:], axis=2)
    return seg.sum(axis=1)


# --------------------------------------------------------------------------------------
# placement of the foot in the cavity
# --------------------------------------------------------------------------------------


def best_placement(S: FootSamples, V_foot: np.ndarray, lat: LastLattice, mask_fn=None, dx_range=(-3.0, 10.0), dy_range=(-4.0, 4.0), step=2.0, yaw_max_deg=6.0, proj: Projector | None = None) -> Placement:
    """Rigid placement (x shift, y shift, small yaw about the heel; the sole stays on the section bottom) of the foot in the
    cavity that minimises the area-weighted RMS penetration of the covered samples — the way a foot settles into a shoe.
    Starting point: contact midlines (y) and the heel flush with the cavity back (x); a coarse grid over (x, y) is followed by a
    pattern search that adds the yaw and refines to 0.5 mm / 0.5°."""
    proj = proj or Projector(lat)
    base = make_placement(V_foot, S.FL, lat, 0.0)
    px = 0.12 * S.FL
    w = S.area / S.area.sum()
    cache: dict = {}

    def cost(dx, dy, yaw):
        key = (round(dx, 3), round(dy, 3), round(yaw, 4))
        if key in cache:
            return cache[key]
        pl = Placement(-dx, base.dy + dy, base.zb_x, base.zb, yaw, px)  # x' = x + dx
        X = pl.apply(S.X)
        c = proj.query(X)[0]
        m = np.ones(len(c), bool) if mask_fn is None else mask_fn(X, S)
        if not m.any():
            cache[key] = np.inf
            return np.inf
        ww = w[m] / w[m].sum()
        v = float(np.sqrt((ww * np.minimum(c[m], 0.0) ** 2).sum())) + 1e-3 * (abs(dx - 2.0) + abs(dy) + 2.0 * abs(np.degrees(yaw)))
        cache[key] = v
        return v

    best, arg = np.inf, (0.0, 0.0, 0.0)
    for dx in np.arange(dx_range[0], dx_range[1] + 1e-9, step):
        for dy in np.arange(dy_range[0], dy_range[1] + 1e-9, step):
            v = cost(dx, dy, 0.0)
            if v < best:
                best, arg = v, (float(dx), float(dy), 0.0)
    ymax = np.radians(yaw_max_deg)
    h = [1.0, 1.0, np.radians(2.0)]
    while h[0] >= 0.5 - 1e-9:
        improved = True
        while improved:
            improved = False
            for k in range(3):
                for sgn in (1.0, -1.0):
                    cand = list(arg)
                    cand[k] += sgn * h[k]
                    if not (dx_range[0] - 1e-9 <= cand[0] <= dx_range[1] + 1e-9 and dy_range[0] - 1e-9 <= cand[1] <= dy_range[1] + 1e-9 and abs(cand[2]) <= ymax + 1e-9):
                        continue
                    v = cost(*cand)
                    if v < best - 1e-9:
                        best, arg, improved = v, tuple(cand), True
        h = [h[0] / 2, h[1] / 2, h[2] / 2]
    return Placement(-arg[0], base.dy + arg[1], base.zb_x, base.zb, arg[2], px)


def covered_mask(lat: LastLattice, up) -> "callable":
    """Samples that the upper covers: not in the foot opening above the topline (``lattice_shoe.UpperParams``)."""
    L = lat.length
    geom = LatticeGeometry(lat)
    xg = np.linspace(0, L, 400)
    C = geom.curves(np.clip(xg, 0.5, L - 0.5))
    yc_med = float(np.median(0.5 * (C[:, :, 1].min(1) + C[:, :, 1].max(1))))

    def fn(Xr: np.ndarray, S: FootSamples, margin: float = 2.0) -> np.ndarray:
        zc = np.interp(Xr[:, 0], up.topline_x, up.topline_z)
        xT = up.throat_x * L
        xf = xT - up.throat_curve * L * np.clip(np.abs(Xr[:, 1] - yc_med) / 30.0, 0, 1.6) ** 2
        opening = (Xr[:, 0] < xf + margin) & (S.X[:, 2] > zc - margin)
        return ~opening

    return fn


# --------------------------------------------------------------------------------------
# the design
# --------------------------------------------------------------------------------------


@dataclass
class WrapDesign:
    lattice: LastLattice
    d: np.ndarray
    r: np.ndarray  # (S, M) residual normal offsets
    room: np.ndarray  # room at the design samples (last round, nonlinear)
    relax: np.ndarray  # tight-side relaxation actually used (mm) per design sample
    log: list = field(default_factory=list)


def control_normals(P: np.ndarray) -> np.ndarray:
    """(S, M, 3) outward unit normal of the section polygon at each control point (in the yz plane; 0 at the poles)."""
    S, M, _ = P.shape
    N = np.zeros_like(P)
    for i in range(1, S - 1):
        yz = P[i, :, 1:]
        t = np.roll(yz, -1, axis=0) - np.roll(yz, 1, axis=0)
        n = np.c_[t[:, 1], -t[:, 0]]  # counter-clockwise polygon: outward = (t_z, −t_y)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        c = yz.mean(axis=0)
        flip = np.sign(((yz - c) * n).sum(axis=1).mean())
        N[i, :, 1:] = n * (flip if flip != 0 else 1.0)
    return N


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def heel_cup_keep(base: LastLattice, zb_st: np.ndarray, FL: float, heel_clearance: float, u_end: float, h_end: float, taper_u: float = 0.04, taper_h: float = 5.0) -> np.ndarray:
    """(S, M) weight of the designed wall at each control point: 0 in the heel cup (x_foot/FL < ``u_end`` — x_foot = x_last + ``heel_clearance`` — and the
    height above the station's bottom below ``h_end``), 1 outside, a smooth step over the last ``taper_u`` (fraction of FL) / ``taper_h`` (mm) inside the cup,
    so the changed region never reaches beyond the cup."""
    u = (base.P[:, :, 0] + heel_clearance) / FL
    h = base.P[:, :, 2] - zb_st[:, None]
    g_u = 1.0 - _smoothstep((u - (u_end - taper_u)) / taper_u)
    g_h = 1.0 - _smoothstep((h - (h_end - taper_h)) / taper_h)
    return 1.0 - g_u * g_h


def _second_diff_ops(S: int, M: int):
    """Sparse second-difference operators on the (S, M) control grid: along the section (periodic) and along the length."""
    I_S, I_M = sp.identity(S, format="csr"), sp.identity(M, format="csr")
    Dm = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(M, M), format="lil")
    Dm[0, M - 1] = 1
    Dm[M - 1, 0] = 1
    Ds = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(S, S), format="csr")[1:-1]  # interior rows only (natural ends)
    return sp.kron(I_S, Dm.tocsr(), format="csr"), sp.kron(Ds, I_M, format="csr")


def design_wrap(
    base: LastLattice,
    ffd: SectionFFD,
    S: FootSamples,
    V_foot: np.ndarray,
    spec: WrapSpec,
    covered,
    n_rounds: int = 4,
    r_max: float = 8.0,
    step: float = 4.0,
    lam_d: float = 2e-3,
    lam_r: float = 0.5,
    lam_r0: float = 2e-3,
    lock_bottom: float = 5.0,
    upper=None,
    lock_margin: float = 20.0,
    use_ffd: bool = True,
    placement: Placement | None = None,
    verbose: bool = False,
    heel_fallback: bool = False,
) -> WrapDesign:
    """Design the lattice ``base`` (the graded last of the chosen size; ``ffd`` built on it) for the foot samples ``S`` (canonical
    frame) of the foot ``V_foot``. The foot is placed by ``best_placement`` (re-evaluated after every round).
    ``heel_fallback``: after the last round the control points of the heel cup (``WrapSpec.heel_guard_u`` / ``heel_guard_h``, see ``heel_cup_keep``) are
    returned to the graded base last; ``d`` and ``r`` of the result are those of the design before it."""
    Sn, M = base.n_stations, base.n_ctrl
    nd, nr = ffd.n_var, Sn * M
    A3 = ffd.A.reshape(Sn * M, 3, nd)
    Nc = control_normals(base.P)  # directions of the residual offsets (fixed at the base)
    zb_st, _ = station_refs(base)
    free = np.ones((Sn, M), bool)
    free[0] = free[-1] = False
    free &= (base.P[:, :, 2] - zb_st[:, None]) > lock_bottom  # the sole contact belongs to the style
    if upper is not None:  # above the topline (the foot opening) nothing is observed and the wall is cut away: no residual there
        zc = np.interp(base.P[:, :, 0], upper.topline_x, upper.topline_z)
        free &= ~((base.P[:, :, 2] > zc + lock_margin) & (base.P[:, :, 0] < upper.throat_x * base.length))
    free_f = free.reshape(-1)
    Dm, Ds = _second_diff_ops(Sn, M)
    d_cur, r_cur = np.zeros(nd), np.zeros(nr)
    log = []
    z_t = norm.ppf(1.0 - spec.eps_tight)
    pl = placement
    last_proj_lat = base
    for rnd in range(n_rounds + 1):
        lat = base.copy(base.P + (ffd.A @ d_cur).reshape(Sn, M, 3) + (r_cur.reshape(Sn, M)[:, :, None] * Nc))
        proj = Projector(lat)
        if placement is None or rnd == 0:
            pl = best_placement(S, V_foot, lat, mask_fn=lambda X, S_: covered(X, S_), proj=proj, dx_range=(spec.dx_min, spec.dx_max))
        X = pl.apply(S.X)
        c, n, tau, t, _ = proj.query(X)
        cov = covered(X, S)
        rows = cov & (np.abs(n[:, 0]) < 0.7)  # x is locked: tip and back faces cannot be moved by the design
        w_area = S.area / S.area[rows].sum()
        tgt = spec.target(S)
        sig = spec.sigma(S)
        kap = spec.kappa(S, base.P[:, 0, 0], section_girth(lat, base.P[:, 0, 0]))
        lo = -kap + z_t * sig
        met = {"round": rnd, "placement": (-pl.heel_clearance, pl.dy, float(np.degrees(pl.yaw))), "pressed": float(np.sum(w_area[rows] * (c[rows] < -2.0))), "beyond": float(np.sum(w_area[rows] * (c[rows] < 0.0))), "tight_viol": float(np.sum(w_area[rows] * (c[rows] < lo[rows])))}
        log.append(met)
        if verbose:
            print(met, flush=True)
        if rnd == n_rounds:
            break
        # linear model of the room at the current skin
        W = proj.weights(tau, t)  # (K, S·M)
        Jd = np.einsum("kc,kcv->kv", n, np.einsum("kp,pcv->kcv", W, A3))
        nr_dot = np.einsum("kc,pc->kp", n, Nc.reshape(-1, 3))  # n_k · direction of control point p
        Jr = W * nr_dot
        idx = np.flatnonzero(rows)
        Jd, Jr, c0, lo_r, tg, wk = Jd[idx], Jr[idx][:, free_f], c[idx], lo[idx], tgt[idx], w_area[idx]
        wk = wk * np.where(S.side[idx] == SIDES.index("dorsal"), spec.w_dorsal_fit, 1.0)
        ddv = cp.Variable(nd)
        drv = cp.Variable(int(free_f.sum()))
        sl = cp.Variable(len(idx), nonneg=True)
        r_new_full = r_cur.copy()
        gk = c0 + Jd @ ddv + Jr @ drv
        r_vec = cp.Constant(r_cur[free_f]) + drv
        d_vec = cp.Constant(d_cur) + ddv
        Dm_f = Dm[:, np.flatnonzero(free_f)]
        Ds_f = Ds[:, np.flatnonzero(free_f)]
        r_full_const = r_cur.copy()
        r_full_const[free_f] = 0.0
        smooth = (
            cp.sum_squares(Dm_f @ r_vec + Dm @ r_full_const) + cp.sum_squares(Ds_f @ r_vec + Ds @ r_full_const)
        )
        obj = cp.sum(cp.multiply(wk, cp.square(gk - tg))) + spec.weight_tight_slack * cp.sum(cp.multiply(wk, sl))
        obj = obj + lam_d * 0.5 * cp.quad_form(d_vec, cp.psd_wrap(ffd.H)) + lam_r * smooth / nr + lam_r0 * cp.sum_squares(r_vec) / nr
        cons = [
            gk + sl >= lo_r,
            cp.abs(d_vec) <= ffd.bounds, cp.abs(ddv) <= step,
            cp.abs(r_vec) <= r_max, cp.abs(drv) <= step,
        ]
        if not use_ffd:
            cons.append(ddv == 0)
        prob = cp.Problem(cp.Minimize(obj), cons)
        status = _solve_robust(prob)
        d_cur = d_cur + np.asarray(ddv.value)
        r_cur[free_f] = r_cur[free_f] + np.asarray(drv.value)
        met["qp_status"] = status
        met["slack_mean"] = float(np.sum(wk * sl.value) / wk.sum())
    P_final = base.P + (ffd.A @ d_cur).reshape(Sn, M, 3) + (r_cur.reshape(Sn, M)[:, :, None] * Nc)
    if heel_fallback:
        keep = heel_cup_keep(base, zb_st, S.FL, pl.heel_clearance, spec.heel_guard_u, spec.heel_guard_h)
        P_final = base.P + keep[:, :, None] * (P_final - base.P)
        log.append({"heel_fallback": True, "cup_points": int((keep < 0.999).sum())})
    lat = base.copy(P_final)
    proj = Projector(lat)
    X = pl.apply(S.X)
    c = proj.query(X)[0]
    return WrapDesign(lat, d_cur, r_cur.reshape(Sn, M), c, np.maximum(lo - c, 0.0), log)
