"""Chance-constrained cavity design: three tiers and the baselines C1–C3 (design §5).

The foot quantities that the last has to fit are uncertain: Q ~ (m, Σ) (``Posterior``, built from the part-1
``UncertaintyModel``). For each banded quantity k the last value g_k(d) must satisfy, with the allowance band
[lo_k, hi_k] of ``last − foot``::

    tight side   P( g_k − Q_k ≥ lo_k ) ≥ 1 − ε_tight      (ε_tight = 1 %, the foot is pressed otherwise)
    loose side   P( g_k − Q_k ≤ hi_k ) ≥ 1 − ε_loose      (ε_loose = 10 %; absent for a one-sided band)

Constrained quantities (``QuantityTable``, spec-v2.2 definitions): ball width, ball girth, instep girth (oblique
plane, IG_GB), heel width and the heel protrusion (tight side only: its loose side is reported, not constrained),
plus the length through the choice of the size (``choose_size``). Toe thickness has no band (report-only). The uncertainty set combines the foot measurement uncertainty Q ~ (m, Σ) with the
manufacturing tolerance of the last of GB/T 3293-2017 4.7 as bounded uniform errors (last length ±0.5 mm, ball girth
±1.0 mm; ``ChanceConfig.tolerance``): Gaussian and distribution-free tiers use the variance of the sum, the
scenario tier and the Monte-Carlo evaluation draw the uniform errors.

Because g_k(d) does not depend on the scenario, every tier reduces to *interval limits on g_k(d)*
(``tier_limits``), linear after the linearisation of ``linearize``:

    gauss      g_k ≥ m_k + lo_k + z(ε_t) σ_k,       g_k ≤ m_k + hi_k − z(ε_l) σ_k          (Gaussian Φ⁻¹)
    dr         the same with κ(ε) = √((1−ε)/ε)      (Cantelli: only mean and variance known)
    scenario   g_k ≥ max_i Q_k^(i) + lo_k,          g_k ≤ min_i Q_k^(i) + hi_k             (all N scenarios at once,
               N from the Campi–Garatti bound; the joint guarantee holds for the *whole* band set)
    c1         g_k ≥ m_k + lo_k only, no uncertainty (push outward until the measured foot is wrapped)
    c2         g_k = m_k + c_k, c_k = band centre (fixed allowance offset; soft equality, no uncertainty)
    c3         g_k ≥ m_k + 2σ_k + lo_k and g_k ≤ m_k − 2σ_k + hi_k (dilated / eroded foot, worst case)

Infeasible limit sets are relaxed *tight side first* (``solve_stages``): (A) the smallest uniform relaxation
δ_t (in σ_k units) of the tight limits that makes them feasible within the variable bounds, (B) with those,
the smallest uniform relaxation δ_l of the loose limits, (C) the design of least energy ½dᵀHd + centring
term inside the relaxed limits. The probability levels actually reached are reported with the result.

The nonlinear quantities are tracked by defect correction: the linear model about d₀ is shifted by the
difference between the nonlinear and the linear value at the current iterate until it stops changing.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from math import sqrt
from typing import Callable

import cvxpy as cp
import numpy as np
from scipy.stats import binom, norm

from .config import ShoeConfig
from .contract import UncertaintyModel
from .ffd import SectionFFD
from .last_param import LastLattice
from .linearize import Linearization, QuantityTable, linearize

METHODS = ("c1", "c2", "c3", "gauss", "dr", "scenario")


# --------------------------------------------------------------------------------------
# configuration and posterior
# --------------------------------------------------------------------------------------


@dataclass
class ChanceConfig:
    eps_tight: float = 0.01
    eps_loose: float = 0.10
    eps_tight_rows: dict = field(default_factory=dict)  # per-row tight ε (band row name → ε), e.g. {"heel_width": 0.10}; empty (the default): every row uses eps_tight; the scenario tier has one joint ε (eps_scenario) and ignores it
    eps_scenario: float = 0.05  # joint violation probability of the scenario program
    beta: float = 1e-3  # scenario confidence is 1 − beta
    n_design_dim: int = 75  # Campi–Garatti dimension = number of design variables (``FFDConfig.n_var``: 75 for the default FFD; CavityCase uses its own)
    n_scenarios: int | None = None  # None → Campi–Garatti bound
    n_mc: int = 10000  # Monte-Carlo samples of the true foot
    lam_centre: float = 2000.0  # weight of the centring term ((g − m − c)/w)²
    lam_c2: float = 1e4  # same for the fixed-offset baseline C2
    # manufacturing tolerance of the last, half-width (mm) of a uniform error added to the last's value [GB/T 3293-2017 4.7]:
    # last bottom length ±0.5, ball girth ±1.0; the other quantities are not toleranced in the standard
    tolerance: dict = field(default_factory=lambda: {"toe_allowance": 0.5, "ball_girth": 1.0})
    bonferroni: bool = False  # split ε over the K quantities (joint guarantee for the Gaussian tiers)
    c3_k: float = 2.0  # dilation / erosion in σ units
    seed: int = 0
    compromise: bool = False  # an infeasible two-sided row (gauss / dr tiers): least P(tight) + P(loose) instead of tight-first (``solve_stages``); False keeps the tight-first relaxation
    max_relinearize: int = 6  # extra outer rounds: re-linearise the Jacobian at the solution while the defect is large
    defect_tol: float = 0.3  # mm: nonlinear − linear value at the solution above which the Jacobian is renewed
    jac_step: float = 0.5  # central-difference step of the Jacobian (mm of design variable)


    def eps_t(self, names) -> np.ndarray:
        """Tight-side ε per quantity name: the row's own value (``eps_tight_rows``) else ``eps_tight``."""
        return np.array([self.eps_tight_rows.get(n, self.eps_tight) for n in names], float)

    def tol_sd(self, names) -> np.ndarray:
        """Standard deviation of the uniform manufacturing error (half-width/√3) per quantity name."""
        return np.array([self.tolerance.get(n, 0.0) / sqrt(3.0) for n in names])

    def tol_halfwidth(self, names) -> np.ndarray:
        return np.array([self.tolerance.get(n, 0.0) for n in names])


def z_gauss(eps: float) -> float:
    return float(norm.ppf(1.0 - eps))


def kappa_dr(eps: float) -> float:
    """One-sided Chebyshev (Cantelli) factor: P(X ≥ m + κσ) ≤ 1/(1+κ²) = ε."""
    return sqrt((1.0 - eps) / eps)


def scenario_sample_size(d: int, eps: float, beta: float) -> int:
    """Smallest N with  Σ_{i<d} C(N,i) ε^i (1−ε)^{N−i} ≤ β  (Campi & Garatti 2008, convex scenario program)."""
    hi = d
    while binom.cdf(d - 1, hi, eps) > beta:
        hi *= 2
    lo = d
    while lo < hi:
        mid = (lo + hi) // 2
        if binom.cdf(d - 1, mid, eps) <= beta:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass
class Posterior:
    """Distribution of the TRUE foot quantities FL, FW, BG, IG, IH, HW (mean, covariance, optional samples)."""

    names: tuple
    mean: np.ndarray
    cov: np.ndarray
    samples: np.ndarray | None = None
    source: str = ""

    @staticmethod
    def from_uncertainty(unc: UncertaintyModel, measured: dict) -> "Posterior":
        return Posterior(unc.names, unc.true_mean(measured), unc.cov_total.copy(), unc.samples, unc.source)

    def scaled(self, s: float) -> "Posterior":
        """σ → s·σ about the same mean (posterior samples are scaled about the mean too)."""
        smp = None if self.samples is None else self.mean + s * (self.samples - self.mean)
        return Posterior(self.names, self.mean, self.cov * s * s, smp, self.source)

    def idx(self, foot_names: list[str]) -> np.ndarray:
        return np.array([self.names.index(n) for n in foot_names])

    def std(self, foot_names: list[str], extra=0.0) -> np.ndarray:
        """Standard deviations of the named foot quantities; ``extra``: independent additional sd (scalar or per name)."""
        return np.sqrt(np.diag(self.cov)[self.idx(foot_names)] + np.asarray(extra, float) ** 2)

    def sample(self, n: int, rng: np.random.Generator, kind: str = "gauss", nu: float = 5.0) -> np.ndarray:
        """(n, K) samples. ``gauss``: N(m, Σ) (or resampled posterior samples if available);
        ``t``: multivariate Student-t with ν degrees of freedom and the same covariance."""
        if kind == "gauss" and self.samples is not None:
            return self.samples[rng.integers(0, len(self.samples), size=n)]
        L = np.linalg.cholesky(self.cov + 1e-12 * np.eye(len(self.mean)))
        z = rng.standard_normal((n, len(self.mean))) @ L.T
        if kind == "gauss":
            return self.mean + z
        if kind == "t":
            w = rng.chisquare(nu, size=n) / nu
            return self.mean + z * sqrt((nu - 2.0) / nu) / np.sqrt(w)[:, None]
        raise ValueError(f"unknown sample kind {kind!r}")


# --------------------------------------------------------------------------------------
# limits of the tiers
# --------------------------------------------------------------------------------------


@dataclass
class Limits:
    g_lo: np.ndarray  # lower limit of g_k (−inf: none)
    g_hi: np.ndarray  # upper limit (+inf: none)
    sigma: np.ndarray  # σ_k used for the relaxation units
    target: np.ndarray  # centring target m_k + c_k (NaN: none)
    lam: float  # centring weight
    scenarios: int | None = None
    z_tight: np.ndarray | None = None  # margin factors of the tight / loose limits (gauss: Φ⁻¹, dr: κ) per row; set only with ``ChanceConfig.compromise``
    z_loose: np.ndarray | None = None


def tier_limits(
    method: str,
    table: QuantityTable,
    post: Posterior,
    ch: ChanceConfig,
    rng: np.random.Generator | None = None,
) -> Limits:
    foot_names = list(table.keys)
    m = post.mean[post.idx(foot_names)]
    sd_meas = post.std(foot_names)
    sd_tol = ch.tol_sd(table.names)
    sig = np.hypot(sd_meas, sd_tol)  # measurement + manufacturing (uniform) variance
    K = len(table.names)
    et = ch.eps_t(table.names) / (max(int(table.constrained.sum()), 1) if ch.bonferroni else 1)  # per row
    el = ch.eps_loose / (max(int(table.loose_constrained.sum()), 1) if ch.bonferroni else 1)
    inf = np.inf
    target = m + table.centre  # NaN where the band has no centre
    lam = ch.lam_centre
    n_scen = None
    zt = zl = None
    if method == "gauss":
        zt, zl = norm.ppf(1.0 - et), np.full(K, z_gauss(el))
        g_lo, g_hi = m + table.lo + zt * sig, m + table.hi - zl * sig
    elif method == "dr":
        zt, zl = np.sqrt((1.0 - et) / et), np.full(K, kappa_dr(el))
        g_lo, g_hi = m + table.lo + zt * sig, m + table.hi - zl * sig
    elif method == "scenario":
        n_scen = ch.n_scenarios or scenario_sample_size(ch.n_design_dim, ch.eps_scenario, ch.beta)
        rng = rng or np.random.default_rng(ch.seed + 1)
        S = post.sample(n_scen, rng)[:, post.idx(foot_names)]
        S = S - ch.tol_halfwidth(table.names) * rng.uniform(-1.0, 1.0, S.shape)  # last error e: g + e − Q ≡ g − (Q − e)
        g_lo, g_hi = S.max(axis=0) + table.lo, S.min(axis=0) + table.hi
    elif method == "c1":
        g_lo, g_hi, lam = m + table.lo, np.full(K, inf), 0.0
    elif method == "c3":  # foot surface dilated / eroded by ±2σ of the measurement (the baseline knows no tolerance)
        g_lo, g_hi = m + ch.c3_k * sd_meas + table.lo, m - ch.c3_k * sd_meas + table.hi
    elif method == "c2":
        g_lo, g_hi, lam = np.full(K, -inf), np.full(K, inf), ch.lam_c2
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    # sides without a chance constraint (report-only loose side, one-sided bands) carry no limit; the centring
    # term acts only on rows constrained on both sides
    g_lo = np.where(table.constrained, g_lo, -inf)
    g_hi = np.where(table.loose_constrained & np.isfinite(table.hi), g_hi, inf)
    target = np.where(table.constrained & table.loose_constrained, target, np.nan)
    if method == "c2":  # a constrained row without a centring target (one-sided: the instep-height floor) keeps C1's deterministic floor
        g_lo = np.where(table.constrained & np.isnan(target), m + table.lo, g_lo)
    return Limits(g_lo, g_hi, sig, target, lam, n_scen, zt if ch.compromise else None, zl if ch.compromise else None)


def required_sigma(table: QuantityTable, ch: ChanceConfig, dr: bool = False) -> dict:
    """Measurement σ at which a two-sided band can just hold with both chance constraints:
    σ_req = (hi − lo) / (z_t + z_l)  (κ instead of z for the distribution-free version), reduced by the manufacturing
    tolerance: σ_meas,req = √(σ_req² − (tol/√3)²) (0 if the tolerance alone uses the band up). Only quantities
    constrained on both sides appear; the others need no σ."""
    f = kappa_dr if dr else z_gauss
    out = {}
    for n, lo, hi, c, cl in zip(table.names, table.lo, table.hi, table.constrained, table.loose_constrained):
        if not (c and cl):
            continue
        tot = (hi - lo) / (f(float(ch.eps_t([n])[0])) + f(ch.eps_loose))
        out[n] = float(sqrt(max(tot**2 - float(ch.tol_sd([n])[0]) ** 2, 0.0)))
    return out


@dataclass
class SizeDecision:
    n_size: float  # size steps relative to the template
    L_last: float
    allowance: float  # nominal toe allowance L − m_FL + a_heel at the chosen size
    L_lo: float  # limits on the last length implied by the tier (−inf / inf: none)
    L_hi: float
    status: str  # "nearest" | "feasible" (both sides hold) | "tight_first" (loose side given up) | "capped" (tight side not reachable)
    levels: dict  # Gaussian / distribution-free levels both sides at the chosen size
    candidates: list  # [(n_size, allowance)]


def size_levels(allowance: float, sigma: float, lo: float, hi: float) -> dict:
    zt, zl = (allowance - lo) / sigma, (hi - allowance) / sigma
    return {
        "allowance": float(allowance), "sigma": float(sigma), "tight_margin_sigma": float(zt), "loose_margin_sigma": float(zl),
        "P_tight_gauss": float(norm.cdf(zt)), "P_loose_gauss": float(norm.cdf(zl)),
        "P_tight_dr": float(zt**2 / (1 + zt**2)) if zt > 0 else 0.0, "P_loose_dr": float(zl**2 / (1 + zl**2)) if zl > 0 else 0.0,
    }


def choose_size(
    method: str,
    post: Posterior,
    ch: ChanceConfig,
    band: tuple[float, float, float],
    frame_offset: float,
    L_tmpl: float,
    step_len: float,
    quantum: float,
    n_tight_rows: int = 0,
    n_loose_rows: int = 0,
    k_range: tuple[int, int] = (-2, 3),
) -> SizeDecision:
    """Size (whole sizes of ``quantum`` mm) for a tier. The toe allowance a = L − FL + a_heel (+ the last length error)
    has to satisfy P(a ≥ lo) ≥ 1 − ε_t and P(a ≤ hi) ≥ 1 − ε_l; with a discrete size this is a limit on L:

        gauss / dr    L ≥ m_FL + lo − a_heel + z σ_t,   L ≤ m_FL + hi − a_heel − z σ_l       (σ with the length tolerance)
        scenario      L ≥ max_i (FL_i − e_i) + lo − a_heel,   L ≤ min_i (FL_i − e_i) + hi − a_heel
        c1            smallest size with L ≥ m_FL + lo − a_heel
        c3            L ≥ m_FL + 2σ + lo − a_heel,  L ≤ m_FL − 2σ + hi − a_heel
        c2            the size nearest to the band centre (what ``grade`` does)

    Among the sizes (nearest ± a few) that satisfy both limits the one nearest to the band centre is taken; if none
    does, the smallest that satisfies the tight side (tight side first); if even the largest does not, the largest.
    """
    lo, hi, centre = band
    i = post.names.index("FL")
    m, sd = float(post.mean[i]), float(np.sqrt(post.cov[i, i]))
    tol = ch.tolerance.get("toe_allowance", 0.0)
    sig = float(np.hypot(sd, tol / sqrt(3.0)))
    et = ch.eps_tight_rows.get("toe_allowance", ch.eps_tight) / (n_tight_rows + 1 if ch.bonferroni else 1)
    el = ch.eps_loose / (n_loose_rows + 1 if ch.bonferroni else 1)
    L_target = m + centre - frame_offset
    n_per_q = quantum / step_len if quantum > 0 else 1.0
    n_near = round((L_target - L_tmpl) / quantum) * n_per_q if quantum > 0 else (L_target - L_tmpl) / step_len
    L_lo, L_hi = -np.inf, np.inf
    if method == "gauss":
        L_lo, L_hi = m + lo - frame_offset + z_gauss(et) * sig, m + hi - frame_offset - z_gauss(el) * sig
    elif method == "dr":
        L_lo, L_hi = m + lo - frame_offset + kappa_dr(et) * sig, m + hi - frame_offset - kappa_dr(el) * sig
    elif method == "scenario":
        N = ch.n_scenarios or scenario_sample_size(ch.n_design_dim, ch.eps_scenario, ch.beta)
        rng = np.random.default_rng(ch.seed + 2)
        S = post.sample(N, rng)[:, i] - tol * rng.uniform(-1.0, 1.0, N)
        L_lo, L_hi = S.max() + lo - frame_offset, S.min() + hi - frame_offset
    elif method == "c1":
        L_lo = m + lo - frame_offset
    elif method == "c3":
        L_lo, L_hi = m + ch.c3_k * sd + lo - frame_offset, m - ch.c3_k * sd + hi - frame_offset
    elif method != "c2":
        raise ValueError(f"unknown method {method!r}")
    ns = [n_near + k * n_per_q for k in range(k_range[0], k_range[1] + 1)]
    Ls = [L_tmpl + n * step_len for n in ns]
    cands = [(float(n), float(L - m + frame_offset)) for n, L in zip(ns, Ls)]
    if method == "c2":
        pick, status = ns.index(n_near), "nearest"
    else:
        feas = [j for j, L in enumerate(Ls) if L_lo <= L + 1e-9 and L <= L_hi + 1e-9]
        tight_ok = [j for j, L in enumerate(Ls) if L >= L_lo - 1e-9]
        if feas:
            pick = feas[0] if method == "c1" else min(feas, key=lambda j: abs(Ls[j] - L_target))
            status = "feasible"
        elif tight_ok:
            pick, status = tight_ok[0], "tight_first"
        else:
            pick, status = len(Ls) - 1, "capped"
    a = Ls[pick] - m + frame_offset
    return SizeDecision(float(ns[pick]), float(Ls[pick]), float(a), float(L_lo), float(L_hi), status, size_levels(a, sig, lo, hi), cands)


# --------------------------------------------------------------------------------------
# staged quadratic programs on the linear model
# --------------------------------------------------------------------------------------


# solver attempts in order: the default interior-point solve, a looser interior-point solve (the feasible set can be
# nearly empty in the interior), then first-order / simplex-type fall-backs; anything but the first is "inaccurate"
_SOLVER_ATTEMPTS = (
    {"solver": "CLARABEL"},
    {"solver": "CLARABEL", "tol_gap_abs": 1e-6, "tol_gap_rel": 1e-6, "tol_feas": 1e-6, "max_iter": 400},
    {"solver": "SCS", "eps": 1e-6, "max_iters": 100000},
    {"solver": "OSQP", "eps_abs": 1e-7, "eps_rel": 1e-7, "max_iter": 200000},
)


def _solve_robust(prob: cp.Problem) -> str:
    """Solve ``prob`` with the first attempt of ``_SOLVER_ATTEMPTS`` that returns a solution; returns "optimal" or
    "optimal_inaccurate" (an almost-solved problem, or a fall-back solver)."""
    for i, kw in enumerate(_SOLVER_ATTEMPTS):
        kw = dict(kw)
        kw["solver"] = getattr(cp, kw["solver"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prob.solve(**kw)
        except (cp.error.SolverError, ValueError):
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and all(v.value is not None for v in prob.variables()):
            return "optimal" if (prob.status == "optimal" and i == 0) else "optimal_inaccurate"
    raise RuntimeError(f"no solver returned a solution (last status {prob.status})")


@dataclass
class StageResult:
    d: np.ndarray
    delta_tight: float  # smallest uniform relaxation of the tight limits (σ units)
    delta_loose: float  # smallest uniform relaxation of the loose limits, given the tight ones
    t_tight: np.ndarray  # per-quantity relaxation actually used on the tight side (σ units)
    t_loose: np.ndarray
    status: str


def solve_stages(
    a: np.ndarray,
    G: np.ndarray,
    lim: Limits,
    H: np.ndarray,
    bounds: np.ndarray | tuple,
    width: np.ndarray,
    tau: float = 2e-3,
) -> StageResult:
    """Tight-first relaxation and energy minimisation for the linear model  g(d) = a + G d.

    If the limit set is infeasible within the variable bounds, it is relaxed in σ units, the tight side first:

    A   smallest *uniform* relaxation δ_t of all tight limits (loose side ignored);
    A'  with δ_t as the cap, the per-quantity relaxations t_k ≤ δ_t of least sum (a quantity that does not
        need relaxing keeps its full limit);
    B, B'   the same for the loose limits, with the tight limits relaxed by t_k + τ;
    C   the design of least energy ½dᵀHd (+ centring) inside both relaxed limit sets; relaxed limits get a
        further margin τ (in σ units) so that the feasible set has an interior (interior-point solvers need one).

    With ``ChanceConfig.compromise`` (``lim.z_tight`` / ``lim.z_loose`` set) the rows whose band cannot hold both chance constraints
    even alone (g_lo > g_hi) are not relaxed tight-first but to one common margin z in σ units: z_tight − z and z_loose − z are given up
    on the two sides, the smallest relaxation for which the whole limit set is feasible (stage B*, instead of B and B'). For a Gaussian row
    alone this is the band centre, the position of least P(pressed) + P(loose); the other rows keep their full limits, except the tight limits that the
    bounds do not allow (stage A and A' relax them first, as above, and the compromise starts from those relaxations: whether the tight side alone
    holds does not decide whether a conflicted row is relaxed tight-first or to the common margin). The reported δ_t is the largest tight relaxation,
    δ_l the loose one.
    """
    n, K = G.shape[1], G.shape[0]
    lb, ub = bounds if isinstance(bounds, tuple) else (-np.asarray(bounds, float), np.asarray(bounds, float))  # box of d
    lo_idx = np.flatnonzero(np.isfinite(lim.g_lo))
    hi_idx = np.flatnonzero(np.isfinite(lim.g_hi))
    sig = lim.sigma
    # rows in σ units: (g_k − limit_k)/σ_k, so that the relaxation variables have unit coefficients
    Gs, a_lo, a_hi = G / sig[:, None], (a - lim.g_lo) / sig, (a - lim.g_hi) / sig
    status_log: list[str] = []

    def solve(t_lo, t_hi, cap=None, side=None, uniform=False, qp=False):
        """LP/QP on (d, relaxation variables); ``t_lo`` / ``t_hi``: fixed relaxations (σ units, length K) of
        the side that is not being minimised."""
        d = cp.Variable(n)
        cons = [d >= lb, d <= ub]
        var = None
        if side == "tight":
            var = cp.Variable(1 if uniform else len(lo_idx), nonneg=True)
            rel = var if not uniform else cp.hstack([var] * len(lo_idx))
            cons.append(a_lo[lo_idx] + Gs[lo_idx] @ d >= -rel)
            if cap is not None:
                cons.append(var <= cap)
        elif len(lo_idx):
            cons.append(a_lo[lo_idx] + Gs[lo_idx] @ d >= -t_lo[lo_idx])
        if side == "loose":
            var = cp.Variable(1 if uniform else len(hi_idx), nonneg=True)
            rel = var if not uniform else cp.hstack([var] * len(hi_idx))
            cons.append(a_hi[hi_idx] + Gs[hi_idx] @ d <= rel)
            if cap is not None:
                cons.append(var <= cap)
        elif side != "tight" and len(hi_idx):  # stage A looks at the tight side alone
            cons.append(a_hi[hi_idx] + Gs[hi_idx] @ d <= t_hi[hi_idx])
        if qp:
            g = a + G @ d
            obj = 0.5 * cp.quad_form(d, cp.psd_wrap(H))
            k = np.flatnonzero(np.isfinite(lim.target))
            if lim.lam > 0 and len(k):
                obj = obj + lim.lam * cp.sum_squares(cp.multiply(1.0 / width[k], g[k] - lim.target[k]))
        else:
            obj = cp.sum(var)
        prob = cp.Problem(cp.Minimize(obj), cons)
        status = _solve_robust(prob)
        if d.value is None:
            raise RuntimeError(f"QP failed: {prob.status}")
        status_log.append(status)
        return np.asarray(d.value), (None if var is None else np.asarray(var.value).ravel()), status

    def compromise(conf, t_a):
        """Stage B*: smallest s ≥ 0 such that the tight limits of the conflicted rows relaxed by s + c_t and their loose limits by s + c_l (c_t, c_l ≥ 0: the difference of the two margin
        factors goes to the side with the larger one, so that both sides end at one margin), all other limits as they are, can hold within the bounds; None if they cannot.
        ``t_a``: the relaxations of the tight limits that stage A' found necessary (σ units, length K); they come on top."""
        d, s = cp.Variable(n), cp.Variable(nonneg=True)
        c_t, c_l = np.where(conf, np.maximum(lim.z_tight - lim.z_loose, 0.0), 0.0), np.where(conf, np.maximum(lim.z_loose - lim.z_tight, 0.0), 0.0)
        cons = [d >= lb, d <= ub]
        if len(lo_idx):
            cons.append(a_lo[lo_idx] + Gs[lo_idx] @ d >= -(t_a[lo_idx] + c_t[lo_idx] + conf[lo_idx].astype(float) * s))
        if len(hi_idx):
            cons.append(a_hi[hi_idx] + Gs[hi_idx] @ d <= c_l[hi_idx] + conf[hi_idx].astype(float) * s)
        prob = cp.Problem(cp.Minimize(s), cons)
        try:
            status_log.append(_solve_robust(prob))
        except RuntimeError:
            return None
        return max(float(s.value), 0.0), c_t, c_l

    zeros = np.zeros(K)
    t_lo, t_hi = zeros.copy(), zeros.copy()
    dt = dl = 0.0
    if len(lo_idx):
        _, v, _ = solve(zeros, zeros, side="tight", uniform=True)
        dt = float(v[0]) if v[0] > 1e-7 else 0.0
        if dt > 0:
            _, v, _ = solve(zeros, zeros, cap=dt + tau, side="tight")
            t_lo[lo_idx] = np.where(v > 1e-7, v, 0.0)
        t_lo[lo_idx] += np.where(t_lo[lo_idx] > 0, tau, 0.0)  # margin only where a limit was relaxed
    conf = np.zeros(K, bool)
    if lim.z_tight is not None and lim.z_loose is not None:  # rows whose own band cannot hold both
        conf = np.isfinite(lim.g_lo) & np.isfinite(lim.g_hi) & (lim.g_lo > lim.g_hi + 1e-9)
    comp = compromise(conf, t_lo.copy()) if conf.any() else None
    if comp is not None:
        s0, c_t, c_l = comp
        t_lo, t_hi = np.where(conf, s0 + c_t + t_lo + tau, t_lo), np.where(conf, s0 + c_l + tau, 0.0)
        dt, dl = max(dt, float(np.max(np.where(conf, s0 + c_t, 0.0)))), float(np.max(np.where(conf, s0 + c_l, 0.0)))
    elif len(hi_idx):
        _, v, _ = solve(t_lo, zeros, side="loose", uniform=True)
        dl = float(v[0]) if v[0] > 1e-7 else 0.0
        if dl > 0:
            _, v, _ = solve(t_lo, zeros, cap=dl + tau, side="loose")
            t_hi[hi_idx] = np.where(v > 1e-7, v, 0.0)
        t_hi[hi_idx] += np.where(t_hi[hi_idx] > 0, tau, 0.0)
    d, _, _ = solve(t_lo, t_hi, qp=True)
    status = "optimal" if all(x == "optimal" for x in status_log) else "optimal_inaccurate"
    t_lo = np.maximum(t_lo - np.where(t_lo > 0, tau, 0.0), 0.0)
    t_hi = np.maximum(t_hi - np.where(t_hi > 0, tau, 0.0), 0.0)
    return StageResult(d, dt, dl, t_lo, t_hi, status)


# --------------------------------------------------------------------------------------
# design with defect-corrected linear model
# --------------------------------------------------------------------------------------


@dataclass
class LinearModel:
    """g(d) ≈ g0 + G (d − d0) + b for the table quantities (b: defect-correction offset).

    ``active`` marks the rows whose Jacobian was measured (the chance-constrained ones); the others (report-only quantities)
    have G = 0 and take no part in the defect correction or the convergence test."""

    names: list[str]
    d0: np.ndarray
    g0: np.ndarray
    G: np.ndarray
    active: np.ndarray = None

    def __post_init__(self):
        if self.active is None:
            self.active = np.ones(len(self.names), bool)

    @staticmethod
    def from_linearization(lin: Linearization, names: list[str]) -> "LinearModel":
        """Model of the table rows ``names``; a name that ``lin`` does not hold stays inactive."""
        have = [n in lin.names for n in names]
        g0, G = np.zeros(len(names)), np.zeros((len(names), len(lin.d0)))
        for k, (n, h) in enumerate(zip(names, have)):
            if h:
                g0[k], G[k] = lin.g0[lin.names.index(n)], lin.G[lin.names.index(n)]
        return LinearModel(list(names), lin.d0.copy(), g0, G, np.array(have, bool))

    def affine(self, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.g0 - self.G @ self.d0 + b, self.G


def jacobian_model(ffd: SectionFFD, evaluate: Callable[[LastLattice], dict], d0: np.ndarray | None, step: float, table: QuantityTable) -> LinearModel:
    """Linear model of the table rows at ``d0``. The Jacobian is measured for the chance-constrained rows only (the report-only
    quantities, e.g. the heel protrusion, are evaluated at the designs alone), with the cheaper ``evaluate.subset`` if it has one."""
    rows = tuple(n for n, c, cl in zip(table.names, table.constrained, table.loose_constrained) if c or cl)
    sub = getattr(evaluate, "subset", None)
    lin = linearize(ffd, sub(rows) if sub else evaluate, d0, step=step, names=rows)
    return LinearModel.from_linearization(lin, table.names)


@dataclass
class DesignResult:
    method: str
    d: np.ndarray
    lattice: LastLattice
    g: dict  # nonlinear last quantities at d (all keys of the evaluator)
    limits: Limits
    delta_tight: float
    delta_loose: float
    t_tight: np.ndarray  # per-quantity relaxation of the tight / loose limits that the solve used (σ units)
    t_loose: np.ndarray
    iterations: int
    n_relinearizations: int
    solver_status: str  # "optimal", or "optimal_inaccurate" if any solve of the last round was only almost solved
    model: "LinearModel"  # the linear model of the last round (warm start for neighbouring problems)
    defect: float  # max |nonlinear − linear| at the solution (mm)
    reached: dict  # per quantity: Gaussian / distribution-free probability levels
    deformation: dict
    mc: dict = field(default_factory=dict)
    residual_mm: float = 0.0  # max distance of the nonlinear values outside the relaxed limits the solve aimed at
    converged: bool = True  # defect ≤ defect_tol and no variable held back by the trust-region step bound
    n_step_limited: int = 0  # variables at the step-box edge (cumulative bound free) in the last round


def design(
    method: str,
    ffd: SectionFFD,
    model: LinearModel,
    evaluate: Callable[[LastLattice], dict],
    table: QuantityTable,
    post: Posterior,
    ch: ChanceConfig,
    max_iter: int = 4,
    d_start: np.ndarray | None = None,
    base_lattice: LastLattice | None = None,
) -> DesignResult:
    """Solve one tier by sequential linearisation with a trust region and verify it on the deformed lattice.

    Each round linearises the last's quantities at ``model.d0`` and solves for a design inside the box
    ``|d − d0| ≤ d_step`` (one linearisation round moves every variable by at most ``d_step``) and
    ``|d| ≤ d_max`` (cumulative). Inner loop: defect correction (the linear model is shifted by the nonlinear − linear
    difference at the iterate). While the defect (nonlinear − linear value at the solution) is above
    ``ch.defect_tol``, or a variable is held back by the step box, the Jacobian is renewed at the solution and the
    next round starts there (at most
    ``ch.max_relinearize`` times, each ≈ 80 evaluations of the last). The reported quantities ``g`` and the
    Monte-Carlo rates always come from the nonlinear evaluation of the deformed lattice, never from the linear
    prediction; ``residual_mm`` is how far those values lie outside the (relaxed) limits the solve aimed at.
    """
    lim = tier_limits(method, table, post, ch)
    width = np.where(np.isfinite(table.width), table.width, 1.0)
    d = model.d0.copy() if d_start is None else np.asarray(d_start, float).copy()
    st, it, n_lin, b = None, 0, 0, np.zeros(len(model.names))
    for rnd in range(ch.max_relinearize + 1):
        b = np.zeros(len(model.names))
        box = (np.maximum(-ffd.bounds, model.d0 - ffd.step), np.minimum(ffd.bounds, model.d0 + ffd.step))
        for i in range(max_iter):
            it += 1
            a, G = model.affine(b)
            st = solve_stages(a, G, lim, ffd.H, box, width)
            d = st.d
            g_nl = evaluate(ffd.apply(d))
            b_new = np.where(model.active, np.array([g_nl[n] for n in model.names]) - (model.g0 + model.G @ (d - model.d0)), 0.0)
            done = np.abs(b_new - b).max() < 0.01
            b = b_new
            if done:
                break
        # a variable that stopped at the edge of the step box while the cumulative bound is still free was held back by the
        # trust region, not by the problem: the solution is not final, the next round starts from here
        held = (np.abs(d - model.d0) >= ffd.step - 1e-6) & (np.abs(d) < ffd.bounds - 1e-6)
        converged = bool(np.abs(b).max() <= ch.defect_tol and not held.any())
        if converged or rnd == ch.max_relinearize:
            break
        model = jacobian_model(ffd, evaluate, d, ch.jac_step, table)
        n_lin += 1
    g_nl = evaluate(ffd.apply(d))
    gk = np.array([g_nl[n] for n in table.names])
    # limit residual of the true (nonlinear) values against the limits the solve aimed at: the tight limits relaxed by
    # t_tight·σ, the loose ones by t_loose·σ (the optimiser's relaxations, in σ units of the rows)
    g_lo_eff = lim.g_lo - st.t_tight * lim.sigma
    g_hi_eff = lim.g_hi + st.t_loose * lim.sigma
    resid = np.maximum.reduce([np.where(np.isfinite(g_lo_eff), g_lo_eff - gk, 0.0), np.where(np.isfinite(g_hi_eff), gk - g_hi_eff, 0.0), np.zeros_like(gk)])
    return DesignResult(
        method=method,
        d=d,
        lattice=ffd.apply(d),
        g=g_nl,
        limits=lim,
        delta_tight=st.delta_tight,
        delta_loose=st.delta_loose,
        t_tight=st.t_tight,
        t_loose=st.t_loose,
        iterations=it,
        n_relinearizations=n_lin,
        solver_status=st.status,
        model=model,
        defect=float(np.abs(b).max()),
        reached=reached_levels(gk, table, post, ch),
        deformation=deformation_stats(ffd, d, base_lattice),
        residual_mm=float(resid.max()),
        converged=converged,
        n_step_limited=int(held.sum()),
    )


def reached_levels(gk: np.ndarray, table: QuantityTable, post: Posterior, ch: ChanceConfig) -> dict:
    """Probability levels the design actually reaches per quantity: Gaussian (Φ) and distribution-free
    (Cantelli lower bound κ²/(1+κ²) for κ > 0) for the tight and the loose side."""
    foot_names = list(table.keys)
    m = post.mean[post.idx(foot_names)]
    sig = post.std(foot_names, ch.tol_sd(table.names))
    out = {}
    for k, n in enumerate(table.names):
        zt = (gk[k] - table.lo[k] - m[k]) / sig[k]  # tight margin in σ
        e = {"constrained": bool(table.constrained[k]), "loose_constrained": bool(table.loose_constrained[k]), "tight_margin_sigma": float(zt), "P_tight_gauss": float(norm.cdf(zt)), "P_tight_dr": float(zt**2 / (1 + zt**2)) if zt > 0 else 0.0}
        if np.isfinite(table.hi[k]):
            zl = (m[k] + table.hi[k] - gk[k]) / sig[k]
            e.update({"loose_margin_sigma": float(zl), "P_loose_gauss": float(norm.cdf(zl)), "P_loose_dr": float(zl**2 / (1 + zl**2)) if zl > 0 else 0.0})
        out[n] = e
    return out


def deformation_stats(ffd: SectionFFD, d: np.ndarray, base: LastLattice | None = None) -> dict:
    base = base or ffd.lat
    dP = ffd.delta_P(d)
    nrm = np.linalg.norm(dP, axis=-1)
    Gb, Gn = base.surface_grid(80, 160), ffd.apply(d).surface_grid(80, 160)
    sd = np.linalg.norm(Gn - Gb, axis=-1)
    return {
        "d_max_abs": float(np.abs(d).max()),
        "n_at_bound": int((np.abs(d) > 0.999 * ffd.bounds).sum()),
        "ctrl_point_rms_mm": float(np.sqrt((nrm**2).mean())),
        "ctrl_point_max_mm": float(nrm.max()),
        "surface_max_mm": float(sd.max()),
        "surface_rms_mm": float(np.sqrt((sd**2).mean())),
        "energy": ffd.energy(d),
    }


# --------------------------------------------------------------------------------------
# Monte-Carlo evaluation
# --------------------------------------------------------------------------------------


def monte_carlo(
    g: dict,
    table: QuantityTable,
    post: Posterior,
    L_last: float,
    frame_offset: float,
    toe_band: tuple[float, float],
    ch: ChanceConfig,
    n: int | None = None,
    kind: str = "gauss",
    seed: int = 12345,
) -> dict:
    """Violation rates of a design against ``n`` sampled TRUE feet (independent of the design samples) and of the
    manufactured last: the last's value is g + e with e uniform in ± ``ch.tolerance`` (GB/T 3293-2017 4.7).

    Per quantity: tight (last − foot < lo) and loose (> hi) rates; ``any_tight`` / ``any_loose`` / ``any`` are joint
    rates over the chance-constrained sides; the toe allowance L + e − FL + a_heel (a function of the size, not of d)
    is reported separately and in ``any_with_toe``; ``any_all_rows`` also counts the report-only loose side.
    """
    n = n or ch.n_mc
    rng = np.random.default_rng(seed)
    S = post.sample(n, rng, kind)
    foot_names = list(table.keys)
    Q = S[:, post.idx(foot_names)]
    e = ch.tol_halfwidth(table.names) * rng.uniform(-1.0, 1.0, Q.shape)
    gk = np.array([g[q] for q in table.names])
    allow = gk[None, :] + e - Q
    vt = allow < table.lo[None, :]
    vl = allow > table.hi[None, :]
    e_toe = ch.tolerance.get("toe_allowance", 0.0) * rng.uniform(-1.0, 1.0, n)
    toe = L_last + e_toe + frame_offset - S[:, post.names.index("FL")]
    vtoe_t, vtoe_l = toe < toe_band[0], toe > toe_band[1]
    out = {"kind": kind, "n": n, "per_quantity": {}}
    p10, p50, p90 = np.quantile(allow, (0.1, 0.5, 0.9), axis=0)
    for k, q in enumerate(table.names):
        out["per_quantity"][q] = {
            "constrained": bool(table.constrained[k]),
            "loose_constrained": bool(table.loose_constrained[k]),
            "tight": float(vt[:, k].mean()),
            "loose": float(vl[:, k].mean()) if np.isfinite(table.hi[k]) else None,
            "mean_allowance": float(allow[:, k].mean()),
            "std_allowance": float(allow[:, k].std()),
            "allowance_p10": float(p10[k]), "allowance_p50": float(p50[k]), "allowance_p90": float(p90[k]),  # last − foot over the sampled true feet
        }
    out["toe"] = {"tight": float(vtoe_t.mean()), "loose": float(vtoe_l.mean()), "mean_allowance": float(toe.mean())}
    anyt, anyl = vt[:, table.constrained].any(axis=1), vl[:, table.loose_constrained].any(axis=1)
    out["any_tight"], out["any_loose"], out["any"] = float(anyt.mean()), float(anyl.mean()), float((anyt | anyl).mean())
    out["any_tight_with_toe"] = float((anyt | vtoe_t).mean())
    out["any_loose_with_toe"] = float((anyl | vtoe_l).mean())
    out["any_with_toe"] = float((anyt | anyl | vtoe_t | vtoe_l).mean())
    out["any_all_rows"] = float((vt.any(axis=1) | vl.any(axis=1) | vtoe_t | vtoe_l).mean())
    return out
