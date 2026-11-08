"""The plantar side of the cavity when the sole of the foot has not been seen.

Photographs show the dorsum, the sides and the heel; the sole is hidden by the floor. What the three views do pin down:
the plan outline of the foot, the places where it stands on the ground (heel and ball: height 0), and the lower
envelope of the side silhouette. The arch between them is a guess. This module treats the plantar surface of the
reconstructed foot as a *random field* and designs the footbed — support height and lattice stiffness — so that the
pressure under the foot stays low for *every plausible* arch, not only for the mean one.

Pieces
------
``PlantarPrior``      the assumptions: where the field is anchored, how far its uncertainty grows, how it is correlated
``plantar_height``    plantar height of a placed foot mesh on the cavity's footprint grid
``Footprint``         grid, cavity floor and plantar mean / σ / samples
``Winkler``           rigid foot on an elastic bed (settle in height and tilt, force and centre of pressure fixed)
``design_footbed``    support height b(x, y) ≥ 0 and bed stiffness E(x, y) that minimise the peak pressure over samples
``lattice_density``   relative density of a lattice that has the stiffness (Gibson–Ashby power law, exponent to be measured)

Every number of ``PlantarPrior`` and ``Winkler`` is an assumption until a printed coupon and a standing plantar-pressure
measurement exist (marked 【待验证】 in the report). The pressure is a model quantity, not a measured one.
Frames: last frame, x heel → toe, y left; heights are measured above the last's lowest line at the same x (``Placement``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from .wrap import Placement


@dataclass
class PlantarPrior:
    sigma_free: float = 3.0  # mm, 1σ of the plantar height where nothing constrains it (the arch interior)
    sigma_anchor: float = 0.6  # mm, at the ground contact patches and at the observed outline
    ell_anchor: float = 18.0  # mm, distance from an anchor over which σ grows to ``sigma_free``
    ell_corr: float = 22.0  # mm, correlation length of the deviation from the mean
    arch_standing: float = 0.8  # standing / reconstructed arch height where unobserved (Tsung 2003: −20 % under body weight)
    contact_z: float = 1.0  # plantar below this height counts as standing on the ground (an anchor)
    anchor_band: float = 6.0  # width of the observed plan outline (mm)
    z_sole_max: float = 30.0  # lowest surface above this height is not a sole (heel overhang, ankle)


# --------------------------------------------------------------------------------------
# footprint
# --------------------------------------------------------------------------------------


def plantar_height(V: np.ndarray, F: np.ndarray, pl: Placement, x: np.ndarray, y: np.ndarray, density: float = 1.5, n_z_max: float = -0.1, seed: int = 0) -> np.ndarray:
    """(nx, ny) lowest foot height (foot frame z, i.e. above the last's lowest line once placed) of the plantar-facing surface in
    each cell of the last-frame grid; nan where the foot has no plantar surface."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(fn, axis=1)
    nz = fn[:, 2] / np.maximum(2 * area, 1e-30)
    f = np.flatnonzero(nz < n_z_max)
    rng = np.random.default_rng(seed)
    k = np.maximum(np.ceil(area[f] * density).astype(int), 1)
    rep = np.repeat(f, k)
    u, v = rng.random(len(rep)), rng.random(len(rep))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    pts = a[rep] + u[:, None] * (b[rep] - a[rep]) + v[:, None] * (c[rep] - a[rep])
    pts = np.vstack([pts, V[np.unique(F[f])]])
    xy = pl.apply(pts)[:, :2]
    hx, hy = x[1] - x[0], y[1] - y[0]
    ix = np.round((xy[:, 0] - x[0]) / hx).astype(int)
    iy = np.round((xy[:, 1] - y[0]) / hy).astype(int)
    ok = (ix >= 0) & (ix < len(x)) & (iy >= 0) & (iy < len(y))
    p = np.full((len(x), len(y)), np.inf)
    np.minimum.at(p, (ix[ok], iy[ok]), pts[ok, 2])
    p[~np.isfinite(p)] = np.nan
    return p


def cavity_floor(lat, pl: Placement, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(nx, ny) height of the cavity's own floor above the last's lowest line (nan where the cavity has no floor cell)."""
    G = lat.surface_grid(320, 480).reshape(-1, 3)
    zb = np.interp(G[:, 0], pl.zb_x, pl.zb)
    ix = np.round((G[:, 0] - x[0]) / (x[1] - x[0])).astype(int)
    iy = np.round((G[:, 1] - y[0]) / (y[1] - y[0])).astype(int)
    ok = (ix >= 0) & (ix < len(x)) & (iy >= 0) & (iy < len(y))
    fl = np.full((len(x), len(y)), np.inf)
    np.minimum.at(fl, (ix[ok], iy[ok]), (G[:, 2] - zb)[ok])
    fl[~np.isfinite(fl)] = np.nan
    return fl


def _fill_nearest(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return a[tuple(idx)]


@dataclass
class Footprint:
    """Cells of the sole of the placed foot with the plantar prior. ``cells`` are the flat indices of the footprint."""

    x: np.ndarray
    y: np.ndarray
    h: float
    mask: np.ndarray  # (nx, ny) footprint
    floor: np.ndarray  # (nx, ny) cavity floor height (0 outside)
    p_fit: np.ndarray  # (nx, ny) plantar height of the reconstructed foot
    prior: PlantarPrior
    anchor_dist: np.ndarray = field(default=None)  # (nx, ny) mm to the nearest anchor
    mu: np.ndarray = field(default=None)
    sigma: np.ndarray = field(default=None)

    def __post_init__(self):
        pr = self.prior
        inside = self.mask
        contact = inside & (self.p_fit <= pr.contact_z)
        edge = inside & ~ndimage.binary_erosion(inside, iterations=max(int(round(pr.anchor_band / self.h)), 1), border_value=0)
        anchor = contact | edge
        d = ndimage.distance_transform_edt(~anchor, sampling=self.h) if anchor.any() else np.full(inside.shape, 1e3)
        self.anchor_dist = d
        psi = np.clip(d / pr.ell_anchor, 0.0, 1.0)
        psi = psi * psi * (3 - 2 * psi)
        self.sigma = np.where(inside, pr.sigma_anchor + (pr.sigma_free - pr.sigma_anchor) * psi, 0.0)
        p0 = np.where(inside, self.p_fit, 0.0)
        self.mu = np.where(inside, p0 * (1.0 - (1.0 - pr.arch_standing) * psi), 0.0)

    @property
    def cells(self) -> np.ndarray:
        return np.flatnonzero(self.mask.reshape(-1))

    def xy(self) -> tuple[np.ndarray, np.ndarray]:
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        c = self.cells
        return X.reshape(-1)[c], Y.reshape(-1)[c]

    def flat(self, a: np.ndarray) -> np.ndarray:
        return a.reshape(-1)[self.cells]

    def samples(self, n: int, seed: int = 0) -> np.ndarray:
        """(n, ncells) plantar heights drawn from the prior field  μ + σ(x)σ(x′) R(|x − x′|) ^½ ξ, clipped at the ground."""
        X, Y = self.xy()
        D2 = (X[:, None] - X[None, :]) ** 2 + (Y[:, None] - Y[None, :]) ** 2
        R = np.exp(-0.5 * D2 / self.prior.ell_corr**2)
        s = self.flat(self.sigma)
        K = s[:, None] * R * s[None, :] + 1e-6 * np.eye(len(s))
        Lc = np.linalg.cholesky(K)
        xi = np.random.default_rng(seed).standard_normal((len(s), n))
        return np.maximum(self.flat(self.mu)[None, :] + (Lc @ xi).T, 0.0)


def build_footprint(lat, V_foot: np.ndarray, F_foot: np.ndarray, pl: Placement, prior: PlantarPrior | None = None, h: float = 5.0) -> Footprint:
    prior = prior or PlantarPrior()
    G = lat.surface_grid(60, 120).reshape(-1, 3)
    x = np.arange(np.floor(G[:, 0].min() / h) * h, G[:, 0].max() + h, h)
    y = np.arange(np.floor(G[:, 1].min() / h) * h, G[:, 1].max() + h, h)
    p = plantar_height(V_foot, F_foot, pl, x, y)
    fl = cavity_floor(lat, pl, x, y)
    have = np.isfinite(p)
    have = ndimage.binary_closing(have, iterations=2)
    p = np.where(np.isfinite(p), p, _fill_nearest(np.nan_to_num(p, nan=0.0), np.isfinite(p)))
    mask = have & np.isfinite(fl) & (np.nan_to_num(p, nan=1e9) <= prior.z_sole_max)
    mask = ndimage.binary_opening(mask, iterations=1)
    floor = np.where(np.isfinite(fl), fl, _fill_nearest(np.nan_to_num(fl, nan=0.0), np.isfinite(fl)))
    return Footprint(x, y, h, mask, np.where(mask, floor, 0.0), np.where(mask, p, 0.0), prior)


# --------------------------------------------------------------------------------------
# the elastic bed
# --------------------------------------------------------------------------------------


@dataclass
class Winkler:
    """Rigid foot on a bed of independent springs (Winkler foundation): pressure q = k δ (1 + (δ/δ_d)³), k = E / T per area,
    δ the penetration of the settled foot into the support surface (smoothed contact). The foot settles in height ``w`` and tilt
    (θx, θy) so that the force is F and the centre of pressure is at (xc, yc): the load of one foot standing."""

    load_n: float = 350.0  # N, one foot standing (about half of 70 kg)
    T_mm: float = 20.0  # lattice stack under the foot (footbed layer + midsole)
    d_dens: float = 0.5  # densification starts at this share of T
    beta: float = 0.3  # mm, contact smoothing

    def settle(self, g: np.ndarray, k: np.ndarray, area: float, x: np.ndarray, y: np.ndarray, cop: tuple[float, float], iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """g (S, n): gap foot-above-support (mm, negative = already inside); k (n,) or (S, n) bed stiffness (N/mm³). Returns the
        pressure (S, n) in kPa and the penetration (S, n) in mm."""
        S, n = g.shape
        xt = (x - cop[0]) / 100.0
        yt = (y - cop[1]) / 100.0
        B = np.stack([np.ones(n), xt, yt])  # (3, n)
        dd = self.d_dens * self.T_mm
        k = np.broadcast_to(k, g.shape)
        z = np.zeros((S, 3))
        z[:, 0] = np.percentile(g, 25, axis=1) + 0.5
        tgt = np.array([self.load_n, 0.0, 0.0])
        for it in range(iters):
            a = z @ B  # (S, n) foot displacement field
            arg = (a - g) / self.beta
            delta = self.beta * np.logaddexp(0.0, arg)
            sig = 1.0 / (1.0 + np.exp(-arg))
            q = k * delta * (1.0 + (delta / dd) ** 3)  # N/mm²
            dq = k * (1.0 + 4.0 * (delta / dd) ** 3) * sig
            R = np.einsum("sn,cn->sc", q, B) * area - tgt
            J = np.einsum("sn,cn,dn->scd", dq, B, B) * area + 1e-9 * np.eye(3)
            step = np.linalg.solve(J, R[:, :, None])[:, :, 0]
            # damp: never move the height by more than 2 mm per iteration
            sc = np.minimum(1.0, 2.0 / np.maximum(np.abs(step).max(axis=1), 1e-12))
            z = z - sc[:, None] * step
            if np.abs(R).max() < 1e-9 * self.load_n:
                break
        a = z @ B
        delta = self.beta * np.logaddexp(0.0, (a - g) / self.beta)
        q = k * delta * (1.0 + (delta / dd) ** 3)
        return 1000.0 * q, delta

    def stats(self, q_kpa: np.ndarray, delta: np.ndarray, area: float, high_kpa: float = 150.0) -> dict:
        """Per sample: peak pressure (mean of the highest 10 % of the loaded area), mean pressure over the loaded cells, contact share,
        share of the area above ``high_kpa``."""
        S, n = q_kpa.shape
        out = {"peak": np.zeros(S), "mean": np.zeros(S), "contact": np.zeros(S), "high": np.zeros(S), "sink": np.zeros(S)}
        for s in range(S):
            q = q_kpa[s]
            loaded = q > 2.0
            out["contact"][s] = np.mean(np.tanh(q / 6.0))  # smooth share of the footprint that carries load
            out["mean"][s] = q[loaded].mean() if loaded.any() else 0.0
            o = np.sort(q)[::-1]
            m = max(int(0.1 * n), 1)
            out["peak"][s] = o[:m].mean()
            out["high"][s] = (q > high_kpa).mean()
            out["sink"][s] = np.percentile(delta[s], 95)  # how deep the foot sits into the bed at its deepest 5 % (stability, bottoming out)
        return out


# --------------------------------------------------------------------------------------
# the footbed design
# --------------------------------------------------------------------------------------


def _bilinear(fp: Footprint, nu: int, nv: int) -> np.ndarray:
    """(ncells, nu·nv) bilinear weights of a coefficient grid spread over the bounding box of the footprint."""
    X, Y = fp.xy()
    u = (X - X.min()) / max(np.ptp(X), 1e-9) * (nu - 1)
    v = (Y - Y.min()) / max(np.ptp(Y), 1e-9) * (nv - 1)
    i0, j0 = np.clip(np.floor(u).astype(int), 0, nu - 2), np.clip(np.floor(v).astype(int), 0, nv - 2)
    fu, fv = u - i0, v - j0
    W = np.zeros((len(X), nu * nv))
    r = np.arange(len(X))
    for di, dj, w in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        W[r, (i0 + di) * nv + (j0 + dj)] += w
    return W


@dataclass
class Footbed:
    b: np.ndarray  # (ncells) support surface height above the cavity floor (mm), ≥ 0
    # coef_b: the quantile grid z, coef_E: the modulus grid (MPa) of ``design_footbed``
    E: np.ndarray  # (ncells) bed modulus (MPa)
    name: str = ""
    coef_b: np.ndarray | None = None
    coef_E: np.ndarray | None = None
    info: dict = field(default_factory=dict)


@dataclass
class FootbedSpec:
    """The footbed family: the support surface sits at the plantar posterior quantile  μ − z(x, y)·σ(x, y)  (z large: well under the
    foot, z negative: above the mean) with a coarse grid of z and of the bed modulus E; the design chooses both grids."""

    nu_z: int = 3  # grid along the foot / across it
    nv_z: int = 2
    nu_E: int = 3
    nv_E: int = 2
    z_lo: float = -1.0
    z_hi: float = 3.5
    z_ref: float = 2.33  # the baseline "lower bound": ε = 1 %
    b_max: float = 14.0
    E_lo: float = 0.25
    E_hi: float = 1.5
    E_ref: float = 0.5  # uniform bed of the baselines
    lam_E: float = 0.3  # kPa per unit of the squared log-modulus step between neighbouring grid nodes
    sink_lim: float = 4.0  # mm: the foot may sit this deep into the bed (95th percentile of the cells) before it feels unstable
    w_sink: float = 25.0  # kPa per mm² beyond the limit
    n_samples: int = 24
    cvar_w: float = 0.5  # weight of the worst fifth of the samples in the objective
    maxfev: int = 5000
    seed: int = 11


def _gap(fp: Footprint, P: np.ndarray, b: np.ndarray) -> np.ndarray:
    """gap (S, n) = foot plantar height − support surface height (floor + b)."""
    return P - (fp.flat(fp.floor)[None, :] + b[None, :])


def evaluate(fp: Footprint, wk: Winkler, fb: Footbed, P: np.ndarray, cop: tuple[float, float]) -> dict:
    X, Y = fp.xy()
    q, d = wk.settle(_gap(fp, P, fb.b), fb.E / wk.T_mm, fp.h**2, X, Y, cop)
    return wk.stats(q, d, fp.h**2)


def centre_of_pressure(fp: Footprint) -> tuple[float, float]:
    """Where the standing foot's load acts: the area centroid of its ground-contact patches (heel and ball)."""
    m = fp.mask & (fp.p_fit <= fp.prior.contact_z)
    X, Y = np.meshgrid(fp.x, fp.y, indexing="ij")
    if not m.any():
        m = fp.mask
    return float(X[m].mean()), float(Y[m].mean())


def baseline_footbed(fp: Footprint, kind: str, spec: FootbedSpec | None = None) -> Footbed:
    spec = spec or FootbedSpec()
    n = len(fp.cells)
    E = np.full(n, spec.E_ref)
    fl, mu, sg = fp.flat(fp.floor), fp.flat(fp.mu), fp.flat(fp.sigma)
    if kind == "flat":  # the template floor as it is
        b = np.zeros(n)
    elif kind == "conformal":  # support copies the mean plantar surface (the usual "fit the insole to the scan")
        b = np.clip(mu - fl, 0.0, spec.b_max)
    elif kind == "lower_bound":  # support under the (1 − ε) lower bound of the plantar surface: never above it, w.h.p.
        b = np.clip(mu - spec.z_ref * sg - fl, 0.0, spec.b_max)
    else:
        raise ValueError(kind)
    return Footbed(b, E, kind)


def footbed_cost(fp: Footprint, wk: Winkler, spec: FootbedSpec, b: np.ndarray, E: np.ndarray, P: np.ndarray, cop: tuple[float, float]) -> float:
    """The design objective of one footbed on plantar samples ``P``: peak pressure (mean and worst fifth of the samples) plus the penalties."""
    X, Y = fp.xy()
    q, d = wk.settle(_gap(fp, P, b), E / wk.T_mm, fp.h**2, X, Y, cop)
    st = wk.stats(q, d, fp.h**2)
    pk = st["peak"] + 40.0 * (1.0 - st["contact"]) + spec.w_sink * np.maximum(st["sink"] - spec.sink_lim, 0.0) ** 2
    w = np.sort(pk)
    return float((1 - spec.cvar_w) * pk.mean() + spec.cvar_w * w[int(0.8 * len(w)) :].mean())


def tune_uniform_modulus(fp: Footprint, wk: Winkler, spec: FootbedSpec, fb: Footbed) -> Footbed:
    """Give a baseline its best *uniform* bed modulus (same objective, same samples, same sink limit): the fair comparison."""
    P = fp.samples(spec.n_samples, spec.seed)
    cop = centre_of_pressure(fp)
    grid = np.exp(np.linspace(np.log(spec.E_lo), np.log(spec.E_hi), 25))
    J = [footbed_cost(fp, wk, spec, fb.b, np.full_like(fb.b, e), P, cop) for e in grid]
    e = float(grid[int(np.argmin(J))])
    return Footbed(fb.b, np.full_like(fb.b, e), fb.name + "+E", info={"E": e, "J": float(min(J))})


def design_footbed(fp: Footprint, wk: Winkler | None = None, spec: FootbedSpec | None = None, verbose: bool = False) -> Footbed:
    """Quantile grid z and modulus grid E that minimise the peak pressure over plantar samples drawn from the prior field (common
    random numbers; mean and worst fifth), with a penalty on a bed that lets the foot sink and on a footprint that carries no load."""
    wk = wk or Winkler()
    spec = spec or FootbedSpec()
    P = fp.samples(spec.n_samples, spec.seed)
    X, Y = fp.xy()
    area = fp.h**2
    cop = centre_of_pressure(fp)
    fl, mu, sg = fp.flat(fp.floor), fp.flat(fp.mu), fp.flat(fp.sigma)
    Wz = _bilinear(fp, spec.nu_z, spec.nv_z)
    WE = _bilinear(fp, spec.nu_E, spec.nv_E)
    nz = spec.nu_z * spec.nv_z

    def steps(nu, nv):
        rows = []
        for i in range(nu):
            for j in range(nv):
                for di, dj in ((1, 0), (0, 1)):
                    if i + di < nu and j + dj < nv:
                        r = np.zeros(nu * nv)
                        r[i * nv + j], r[(i + di) * nv + (j + dj)] = -1, 1
                        rows.append(r)
        return np.array(rows)

    DE = steps(spec.nu_E, spec.nv_E)

    def fields(th):
        zc, lE = th[:nz], th[nz:]
        b = np.clip(mu - (Wz @ zc) * sg - fl, 0.0, spec.b_max)
        E = np.clip(np.exp(WE @ lE), spec.E_lo, spec.E_hi)
        return b, E

    def obj(th):
        b, E = fields(th)
        return footbed_cost(fp, wk, spec, b, E, P, cop) + spec.lam_E * float(np.sum((DE @ th[nz:]) ** 2))

    th0 = np.r_[np.full(nz, spec.z_ref), np.full(spec.nu_E * spec.nv_E, np.log(spec.E_ref))]
    bounds = [(spec.z_lo, spec.z_hi)] * nz + [(np.log(spec.E_lo), np.log(spec.E_hi))] * (len(th0) - nz)
    res = minimize(obj, th0, method="Powell", bounds=bounds, options={"maxfev": spec.maxfev, "xtol": 1e-2, "ftol": 1e-5})
    b, E = fields(res.x)
    if verbose:
        print("footbed design: %s  J0 %.1f → %.1f  (%d evaluations)" % (res.message, obj(th0), res.fun, res.nfev), flush=True)
    zc = res.x[:nz].reshape(spec.nu_z, spec.nv_z)
    Ec = np.exp(res.x[nz:]).reshape(spec.nu_E, spec.nv_E)
    return Footbed(b, E, "robust", zc, Ec, {"J0": obj(th0), "J": float(res.fun), "nfev": int(res.nfev)})


def lattice_density(E_mpa: np.ndarray, E_solid: float = 8.0, exponent: float = 2.0) -> np.ndarray:
    """Relative density of a bending-dominated lattice with modulus E (E = E_s ρⁿ, Gibson–Ashby; E_s and n come from a coupon)."""
    return np.clip((np.asarray(E_mpa) / E_solid) ** (1.0 / exponent), 0.02, 0.6)
