from math import sqrt

import numpy as np
import pytest
from scipy.stats import binom, norm

from shoe_cavity.cavity import CavityCase
from shoe_cavity.chance import (
    ChanceConfig,
    Limits,
    Posterior,
    choose_size,
    kappa_dr,
    monte_carlo,
    reached_levels,
    required_sigma,
    scenario_sample_size,
    solve_stages,
    tier_limits,
    z_gauss,
)
from shoe_cavity.last_metrics import FootTargets
from shoe_cavity.linearize import QuantityTable

# toy table: ball width, ball girth (manufacturing tolerance ±1), toe thickness, heel protrusion (tight side only)
NAMES = ["ball_width", "ball_girth", "toe_thickness", "heel_protrusion"]
FOOT_NAMES = ["FW", "BG", "TH", "HPH"]
SD = np.array([1.5, 2.5, 2.0, 2.0])  # measurement sd
TOL = np.array([0.0, 1.0, 0.0, 0.0])  # half-width of the uniform manufacturing error
SIG = np.hypot(SD, TOL / sqrt(3.0))  # total sd of the chance constraint
M = np.array([100.0, 260.0, 25.0, 22.0])


def toy_table():
    return QuantityTable(
        names=NAMES,
        foot=M.copy(),
        lo=np.array([0.0, -3.0, 3.0, 3.0]),
        hi=np.array([4.0, 4.0, 9.0, 5.5]),
        centre=np.array([2.0, 0.5, 6.0, 4.25]),
        constrained=np.ones(4, bool),
        loose_constrained=np.array([True, True, True, False]),
        keys=FOOT_NAMES,
    )


def toy_post(rho=0.5):
    names = ("FL", "FW", "BG", "IG", "TH", "HW", "HPH")
    mean = np.array([258.0, M[0], M[1], 255.0, M[2], 65.0, M[3]])
    s = np.array([1.2, SD[0], SD[1], 2.5, SD[2], 1.5, SD[3]])
    C = np.full((7, 7), rho)
    np.fill_diagonal(C, 1.0)
    return Posterior(names, mean, C * np.outer(s, s))


def test_quantile_factors_and_campi_garatti():
    assert z_gauss(0.01) == pytest.approx(2.3263, abs=1e-4) and z_gauss(0.10) == pytest.approx(1.2816, abs=1e-4)
    assert kappa_dr(0.01) == pytest.approx(9.9499, abs=1e-3) and kappa_dr(0.10) == pytest.approx(3.0)
    N = scenario_sample_size(40, 0.05, 1e-3)
    assert N == 1237  # the design document quotes "about 1500"
    assert binom.cdf(39, N, 0.05) <= 1e-3 < binom.cdf(39, N - 1, 0.05)  # smallest N that satisfies the bound


def test_posterior_scaling_and_sampling():
    p = toy_post()
    rng = np.random.default_rng(0)
    S = p.sample(200000, rng, "gauss")
    assert np.allclose(np.cov(S.T), p.cov, atol=0.06) and np.allclose(S.mean(0), p.mean, atol=0.02)
    T = p.sample(400000, rng, "t")  # Student-t(5), same covariance, heavier tails
    assert np.allclose(np.cov(T.T), p.cov, atol=0.15)
    z = (T[:, 1] - p.mean[1]) / np.sqrt(p.cov[1, 1])
    assert (np.abs(z) > 3.0).mean() > 2 * (np.abs(norm.rvs(size=400000, random_state=1)) > 3.0).mean()
    q = p.scaled(0.5)
    assert np.allclose(q.cov, 0.25 * p.cov) and np.allclose(q.mean, p.mean)


def test_tier_limits_formulas():
    t, p, ch = toy_table(), toy_post(), ChanceConfig()
    g = tier_limits("gauss", t, p, ch)
    assert np.allclose(g.sigma, SIG)  # the manufacturing error enters the variance (uniform: tol²/3)
    assert np.allclose(g.g_lo, M + t.lo + z_gauss(0.01) * SIG)
    assert np.allclose(g.g_hi[:3], M[:3] + t.hi[:3] - z_gauss(0.10) * SIG[:3]) and np.isinf(g.g_hi[3])  # loose side of the heel is report-only
    assert np.allclose(g.target[:3], M[:3] + t.centre[:3]) and np.isnan(g.target[3])
    d = tier_limits("dr", t, p, ch)
    assert np.allclose(d.g_lo, M + t.lo + kappa_dr(0.01) * SIG)
    assert np.all(d.g_lo > g.g_lo) and np.all(d.g_hi[:3] < g.g_hi[:3])  # distribution-free is more conservative
    c3 = tier_limits("c3", t, p, ch)  # the baseline knows the measurement σ only
    assert np.allclose(c3.g_lo, M + 2 * SD + t.lo) and np.allclose(c3.g_hi[:3], M[:3] - 2 * SD[:3] + t.hi[:3])
    c1 = tier_limits("c1", t, p, ch)
    assert np.allclose(c1.g_lo, M + t.lo) and np.all(np.isinf(c1.g_hi)) and c1.lam == 0
    c2 = tier_limits("c2", t, p, ch)
    assert np.all(np.isinf(c2.g_lo[:3])) and np.allclose(c2.target[:3], M[:3] + t.centre[:3]) and c2.lam == ch.lam_c2
    assert c2.g_lo[3] == pytest.approx(M[3] + t.lo[3])  # the one-sided row has no centring target: C2 keeps C1's deterministic floor
    with pytest.raises(ValueError):
        tier_limits("nonsense", t, p, ch)


def test_per_row_tight_epsilon_moves_only_the_named_row():
    t, p = toy_table(), toy_post()
    plain = ChanceConfig()
    assert np.all(plain.eps_t(NAMES) == 0.01) and plain.eps_tight_rows == {}  # the default: one global ε
    ch = ChanceConfig(eps_tight_rows={"ball_width": 0.10, "heel_protrusion": 0.05})
    assert np.allclose(ch.eps_t(NAMES), [0.10, 0.01, 0.01, 0.05])
    g0, g = tier_limits("gauss", t, p, plain), tier_limits("gauss", t, p, ch)
    assert g.g_lo[0] == pytest.approx(M[0] + t.lo[0] + z_gauss(0.10) * SIG[0]) and g.g_lo[3] == pytest.approx(M[3] + t.lo[3] + z_gauss(0.05) * SIG[3])
    assert np.allclose(g.g_lo[1:3], g0.g_lo[1:3]) and np.allclose(g.g_hi, g0.g_hi)  # the other tight limits and every loose limit stay
    d = tier_limits("dr", t, p, ch)
    assert d.g_lo[0] == pytest.approx(M[0] + t.lo[0] + kappa_dr(0.10) * SIG[0])
    r0, r = required_sigma(t, plain), required_sigma(t, ch)
    assert r["ball_width"] == pytest.approx(4.0 / (z_gauss(0.10) + z_gauss(0.10))) and r["ball_girth"] == pytest.approx(r0["ball_girth"])
    # the toe allowance row of the size choice takes its own ε as well
    band = (10.0, 20.0, 15.0)
    s0 = choose_size("gauss", p, plain, band, 0.0, 250.0, 6.0, 6.0)
    s1 = choose_size("gauss", p, ChanceConfig(eps_tight_rows={"toe_allowance": 0.10}), band, 0.0, 250.0, 6.0, 6.0)
    assert s1.L_lo < s0.L_lo


def test_scenario_limits_are_the_sample_extremes_including_the_tolerance():
    t, p, ch = toy_table(), toy_post(), ChanceConfig(n_scenarios=500)
    lim = tier_limits("scenario", t, p, ch, rng=np.random.default_rng(3))
    rng = np.random.default_rng(3)
    S = p.sample(500, rng)[:, p.idx(FOOT_NAMES)]
    S = S - TOL * rng.uniform(-1.0, 1.0, S.shape)
    assert lim.scenarios == 500
    assert np.allclose(lim.g_lo, S.max(0) + t.lo) and np.allclose(lim.g_hi[:3], S.min(0)[:3] + t.hi[:3]) and np.isinf(lim.g_hi[3])
    assert tier_limits("scenario", t, p, ChanceConfig(n_design_dim=40)).scenarios == 1237  # first-version FFD (40 variables)
    assert tier_limits("scenario", t, p, ChanceConfig()).scenarios == 2078  # default FFD: 75 variables


def test_bonferroni_splits_epsilon_over_the_constrained_sides():
    t, p = toy_table(), toy_post()
    plain, bonf = tier_limits("gauss", t, p, ChanceConfig()), tier_limits("gauss", t, p, ChanceConfig(bonferroni=True))
    assert np.all(bonf.g_lo > plain.g_lo) and np.all(bonf.g_hi[:3] < plain.g_hi[:3])
    assert bonf.g_lo[0] == pytest.approx(100.0 + 0.0 + z_gauss(0.01 / 4) * 1.5)  # 4 tight sides
    assert bonf.g_hi[0] == pytest.approx(100.0 + 4.0 - z_gauss(0.10 / 3) * 1.5)  # 3 loose sides


def test_required_sigma_is_band_over_sum_of_quantiles_less_the_tolerance():
    t, ch = toy_table(), ChanceConfig()
    r = required_sigma(t, ch)
    assert set(r) == {"ball_width", "ball_girth", "toe_thickness"}  # the heel protrusion is one-sided: no σ needed
    zs = z_gauss(0.01) + z_gauss(0.10)
    assert r["ball_width"] == pytest.approx(4.0 / zs) and r["toe_thickness"] == pytest.approx(6.0 / zs)
    assert r["ball_girth"] == pytest.approx(sqrt((7.0 / zs) ** 2 - 1.0 / 3.0))  # ±1 mm tolerance uses part of the band
    assert required_sigma(t, ch, dr=True)["ball_width"] == pytest.approx(4.0 / (9.9499 + 3.0), abs=1e-3)
    assert required_sigma(t, ChanceConfig(tolerance={}))["ball_girth"] == pytest.approx(7.0 / zs)


def test_choose_size_is_a_limit_on_the_discrete_last_length():
    p, ch = toy_post(), ChanceConfig()
    sd = sqrt(1.2**2 + 0.5**2 / 3.0)  # length error: measurement + ±0.5 mm tolerance
    band, a_h = (10.0, 20.0, 15.0), 5.5
    args = (p, ch, band, a_h, 270.0, 5.0, 5.0)  # template length 270, step 5, quantum 5
    near = choose_size("c2", *args)  # nearest to FL + 15 − 5.5 = 267.5 → 270 or 265
    assert near.status == "nearest" and near.L_last in (265.0, 270.0) and abs(near.allowance - 15.0) <= 2.5 + 1e-9
    g = choose_size("gauss", *args)
    assert g.L_lo == pytest.approx(258.0 + 10.0 - a_h + z_gauss(0.01) * sd)
    assert g.L_hi == pytest.approx(258.0 + 20.0 - a_h - z_gauss(0.10) * sd)
    assert g.L_lo - 1e-9 <= g.L_last <= g.L_hi + 1e-9 and g.status == "feasible"
    assert g.levels["P_tight_gauss"] >= 0.99 - 1e-9 and g.levels["P_loose_gauss"] >= 0.90 - 1e-9
    assert len(g.candidates) == 6
    d = choose_size("dr", *args)  # κ = 9.95 cannot be met on the loose side: tight side first
    assert d.status in ("tight_first", "capped") and d.L_last >= g.L_last
    c1 = choose_size("c1", *args)  # smallest size that wraps the measured foot with the lower limit
    assert c1.L_last >= 258.0 + 10.0 - a_h - 1e-9 and c1.L_last - 5.0 < 258.0 + 10.0 - a_h
    s = choose_size("scenario", *args)
    assert s.L_lo >= g.L_lo - 1e-9  # ~3σ extremes of 1237 samples against 2.33σ
    with pytest.raises(ValueError):
        choose_size("nonsense", *args)


# ---------------------------------------------------------------------------------------------
# staged solve on a toy linear model g = a + G d
# ---------------------------------------------------------------------------------------------

G_TOY = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 1.0], [0.5, 0.0, 1.0]])
H_TOY = np.eye(3)


def toy_limits(g_lo, g_hi):
    k = len(g_lo)
    return Limits(np.array(g_lo, float), np.array(g_hi, float), np.ones(k), np.full(k, np.nan), 0.0)


def test_stage_solution_inside_feasible_limits_needs_no_relaxation():
    lim = toy_limits([1.0, 0.5, -np.inf], [3.0, 2.0, np.inf])
    st = solve_stages(np.zeros(3), G_TOY, lim, H_TOY, np.full(3, 4.0), np.ones(3))
    g = G_TOY @ st.d
    assert st.status == "optimal" and st.delta_tight == 0 and st.delta_loose == 0
    assert g[0] >= 1.0 - 1e-6 and g[1] >= 0.5 - 1e-6 and g[0] <= 3.0 + 1e-6 and g[1] <= 2.0 + 1e-6
    assert np.all(st.t_tight == 0) and np.all(st.t_loose == 0)


def test_tight_first_relaxation_gives_up_the_loose_side_only():
    # row 0: tight 2.0 / loose 1.0 can never hold together (g ≥ 2 and g ≤ 1) → the loose limit is relaxed
    lim = toy_limits([2.0, 0.0, -np.inf], [1.0, 5.0, np.inf])
    st = solve_stages(np.zeros(3), G_TOY, lim, H_TOY, np.full(3, 4.0), np.ones(3))
    g = G_TOY @ st.d
    assert st.delta_tight == 0 and st.delta_loose == pytest.approx(1.0, abs=5e-3)  # σ = 1, gap 1
    assert g[0] >= 2.0 - 1e-3  # the tight side is kept
    assert st.t_loose[0] == pytest.approx(1.0, abs=5e-3) and st.t_loose[1] == 0 and st.t_tight[0] == 0


def compromise_limits(g_lo, g_hi, target, zt=2.326, zl=1.282):
    k = len(g_lo)
    return Limits(np.array(g_lo, float), np.array(g_hi, float), np.ones(k), np.array(target, float), 2000.0, None, np.full(k, zt), np.full(k, zl))


def test_compromise_puts_a_conflicted_row_at_the_band_centre():
    # row 0: band [0, 2] with σ = 1 and the margins 2.326 / 1.282: g ≥ 2.326 and g ≤ 0.718 never hold together. Tight-first would sit at 2.326;
    # the compromise gives both sides one margin z = 1 (half the band): the position of least P(pressed) + P(loose), the band centre 1.0. Row 1 is not in conflict and keeps its limits.
    lim = compromise_limits([2.326, 0.5, -np.inf], [0.718, 2.0, np.inf], [1.0, np.nan, np.nan])
    st = solve_stages(np.zeros(3), G_TOY, lim, H_TOY, np.full(3, 4.0), np.ones(3))
    g = G_TOY @ st.d
    assert g[0] == pytest.approx(1.0, abs=0.05) and 0.5 - 1e-6 <= g[1] <= 2.0 + 1e-6
    assert st.t_loose[0] == pytest.approx(1.282 - 1.0, abs=5e-3) and st.t_tight[0] == pytest.approx(2.326 - 1.0, abs=5e-3)  # both sides end at the margin 1
    assert st.t_tight[1] == 0 and st.t_loose[1] == 0 and st.delta_tight == pytest.approx(1.326, abs=5e-3)
    tf = solve_stages(np.zeros(3), G_TOY, toy_limits([2.326, 0.5, -np.inf], [0.718, 2.0, np.inf]), H_TOY, np.full(3, 4.0), np.ones(3))  # no margin factors: tight-first as before
    assert (G_TOY @ tf.d)[0] >= 2.326 - 1e-3 and tf.t_tight[0] == 0


def test_compromise_leaves_a_row_that_can_hold_alone():
    # the band [0, 6] holds both sides with σ = 1 (g in [2.326, 4.718]): the compromise flag changes nothing
    a = compromise_limits([2.326, 0.5, -np.inf], [4.718, 2.0, np.inf], [3.0, np.nan, np.nan])
    b = toy_limits([2.326, 0.5, -np.inf], [4.718, 2.0, np.inf])
    sa = solve_stages(np.zeros(3), G_TOY, a, H_TOY, np.full(3, 4.0), np.ones(3))
    sb = solve_stages(np.zeros(3), G_TOY, b, H_TOY, np.full(3, 4.0), np.ones(3))
    assert sa.delta_tight == 0 and sa.delta_loose == 0 and np.all(sa.t_tight == 0) and np.all(sa.t_loose == 0)
    assert (G_TOY @ sa.d)[0] >= 2.326 - 1e-6 and (G_TOY @ sa.d)[0] <= 4.718 + 1e-6 and sb.delta_loose == 0


def test_compromise_holds_when_the_tight_side_alone_does_not():
    # row 0 asks g ≥ 20 (reach 6 inside |d| ≤ 4) and g ≤ 0.5: in conflict and unreachable. Row 1 is a conflicted band [0, 2] that could sit at its centre; the old order
    # (tight side alone first) relaxes row 0 and keeps row 1 at its tight limit, the compromise gives row 1 the common margin and lets it go to the band centre 1.0
    lo, hi, tg = [20.0, 2.326, -np.inf], [0.5, 0.718, np.inf], [np.nan, 1.0, np.nan]
    st = solve_stages(np.zeros(3), G_TOY, compromise_limits(lo, hi, tg), H_TOY, np.full(3, 4.0), np.ones(3))
    old = solve_stages(np.zeros(3), G_TOY, toy_limits(lo, hi), H_TOY, np.full(3, 4.0), np.ones(3))
    assert (G_TOY @ st.d)[1] == pytest.approx(1.0, abs=0.1)
    assert (G_TOY @ old.d)[1] >= 2.3
    assert st.delta_tight > 5.0 and st.delta_loose > 1.0  # row 0's tight limit is relaxed to what the bounds allow (stage A') and the compromise comes on top


def test_compromise_relaxes_another_row_that_cannot_hold_within_the_bounds():
    # row 1 asks g ≥ 50 alone (reach 8): its full limit cannot hold, so it is relaxed by the least amount; the conflicted row 0 still goes to the band centre
    lo, hi, tg = [2.326, 50.0, -np.inf], [0.718, np.inf, np.inf], [1.0, np.nan, np.nan]
    st = solve_stages(np.zeros(3), G_TOY, compromise_limits(lo, hi, tg), H_TOY, np.full(3, 4.0), np.ones(3))
    old = solve_stages(np.zeros(3), G_TOY, toy_limits(lo, hi), H_TOY, np.full(3, 4.0), np.ones(3))
    assert (G_TOY @ st.d)[0] == pytest.approx(1.0, abs=0.1)
    assert (G_TOY @ old.d)[0] >= 2.3
    assert st.t_tight[1] == pytest.approx(42.0, abs=0.1) and st.t_tight[0] == pytest.approx(1.326 - 0.0, abs=0.2)


def test_compromise_without_a_conflicted_row_changes_nothing_even_when_stage_a_relaxes():
    # row 1 asks g ≥ 50 (unreachable: relaxed by stage A'), no row is in conflict: the margin factors change nothing, bit for bit
    lo, hi = [2.326, 50.0, -np.inf], [4.718, np.inf, np.inf]
    a = solve_stages(np.zeros(3), G_TOY, compromise_limits(lo, hi, [3.0, np.nan, np.nan]), H_TOY, np.full(3, 4.0), np.ones(3))
    b = solve_stages(np.zeros(3), G_TOY, Limits(np.array(lo, float), np.array(hi, float), np.ones(3), np.array([3.0, np.nan, np.nan]), 2000.0), H_TOY, np.full(3, 4.0), np.ones(3))
    assert np.array_equal(a.d, b.d) and np.array_equal(a.t_tight, b.t_tight) and np.array_equal(a.t_loose, b.t_loose) and a.delta_tight == b.delta_tight and a.delta_loose == b.delta_loose
    assert a.t_tight[1] == pytest.approx(42.0, abs=0.1)


def test_relaxation_is_per_quantity_beyond_the_uniform_minimum():
    # row 0 needs g ≥ 20 (unreachable: |d| ≤ 1 → g ≤ 1.5), row 1 needs g ≥ 0.5 (easy): only row 0 is relaxed
    lim = toy_limits([20.0, 0.5, -np.inf], [np.inf, np.inf, np.inf])
    st = solve_stages(np.zeros(3), G_TOY, lim, H_TOY, np.full(3, 1.0), np.ones(3))
    assert st.delta_tight == pytest.approx(18.5, abs=0.05)
    assert st.t_tight[0] == pytest.approx(18.5, abs=0.05) and st.t_tight[1] == pytest.approx(0.0, abs=1e-6)
    assert (G_TOY @ st.d)[1] >= 0.5 - 1e-3


def test_stage_box_bounds_limit_the_step_around_the_linearisation_point():
    # row 0 asks g ≥ 5 (g0 = d0 + 0.5 d1 ≤ 1.5 inside |d| ≤ 1); a box |d − 0| ≤ 1 cannot reach it,
    # while the box [3, 5] around d_lin = 4 can
    lim = toy_limits([5.0, -np.inf, -np.inf], [np.inf, np.inf, np.inf])
    far = solve_stages(np.zeros(3), G_TOY, lim, H_TOY, (np.full(3, -1.0), np.full(3, 1.0)), np.ones(3))
    assert far.delta_tight > 3.0 and np.abs(far.d).max() <= 1.0 + 1e-6
    lb, ub = np.array([3.0, -1.0, -1.0]), np.array([5.0, 1.0, 1.0])
    near = solve_stages(np.zeros(3), G_TOY, lim, H_TOY, (lb, ub), np.ones(3))
    assert near.delta_tight == 0 and (G_TOY @ near.d)[0] >= 5.0 - 1e-6 and near.d[0] >= 3.0 - 1e-6


# ---------------------------------------------------------------------------------------------
# reached levels and Monte-Carlo
# ---------------------------------------------------------------------------------------------


def test_reached_levels_at_the_gaussian_limit():
    t, p, ch = toy_table(), toy_post(), ChanceConfig()
    lim = tier_limits("gauss", t, p, ch)
    r = reached_levels(lim.g_lo.copy(), t, p, ch)
    assert r["ball_width"]["P_tight_gauss"] == pytest.approx(0.99, abs=1e-6) and r["ball_width"]["constrained"]
    assert r["ball_girth"]["P_tight_gauss"] == pytest.approx(0.99, abs=1e-6)  # σ_total with the tolerance
    assert r["ball_width"]["tight_margin_sigma"] == pytest.approx(z_gauss(0.01))
    assert r["ball_width"]["P_tight_dr"] == pytest.approx(z_gauss(0.01) ** 2 / (1 + z_gauss(0.01) ** 2))
    assert r["heel_protrusion"]["loose_constrained"] is False and "loose_margin_sigma" in r["heel_protrusion"]  # reported


def test_monte_carlo_rates_match_the_analytic_levels():
    t, p = toy_table(), toy_post()
    ch0 = ChanceConfig(tolerance={})
    allow = np.array([3.0, 0.0, 6.0, 4.0])  # last − foot at the design
    g = dict(zip(NAMES, M + allow))
    mc = monte_carlo(g, t, p, 270.0, 5.5, (10.0, 20.0), ch0, n=200000, seed=5)
    pq = mc["per_quantity"]
    assert pq["ball_width"]["tight"] == pytest.approx(1 - norm.cdf((3.0 - 0.0) / 1.5), abs=0.004)  # P(g − Q < lo)
    assert pq["ball_width"]["loose"] == pytest.approx(norm.cdf((3.0 - 4.0) / 1.5), abs=0.004)
    assert pq["ball_girth"]["tight"] == pytest.approx(1 - norm.cdf(3.0 / 2.5), abs=0.004)
    assert pq["heel_protrusion"]["loose"] == pytest.approx(1 - norm.cdf((5.5 - 4.0) / 2.0), abs=0.004) and not pq["heel_protrusion"]["loose_constrained"]
    # joint loose rate counts the constrained loose sides only; the report-only side enters `any_all_rows`
    assert mc["any_loose"] < mc["any_all_rows"] and mc["any_all_rows"] >= mc["any_with_toe"] >= mc["any"]
    assert mc["toe"]["tight"] == pytest.approx(norm.cdf((10.0 - (270.0 - 258.0 + 5.5)) / 1.2), abs=0.004)
    # the manufacturing error widens the allowance distribution: var = σ² + tol²/3
    mct = monte_carlo(g, t, p, 270.0, 5.5, (10.0, 20.0), ChanceConfig(), n=200000, seed=5)
    assert mct["per_quantity"]["ball_girth"]["std_allowance"] == pytest.approx(sqrt(2.5**2 + 1.0 / 3.0), abs=0.02)
    assert mct["per_quantity"]["ball_width"]["std_allowance"] == pytest.approx(1.5, abs=0.02)  # not toleranced
    # Student-t true feet: same covariance, heavier tails → more violations far from the limit
    far = dict(zip(NAMES, M + np.array([5.0, 5.5, 9.0, 4.0])))
    a = monte_carlo(far, t, p, 270.0, 5.5, (10.0, 20.0), ch0, n=200000, kind="gauss", seed=5)["per_quantity"]["ball_width"]["tight"]
    b = monte_carlo(far, t, p, 270.0, 5.5, (10.0, 20.0), ch0, n=200000, kind="t", seed=5)["per_quantity"]["ball_width"]["tight"]
    assert b > a


def test_monte_carlo_reports_the_allowance_quantiles():
    """``allowance_p10 / p50 / p90``: quantiles of last − foot over the sampled true feet (the looseness of a design is such a quantile − the band limit)."""
    t, p = toy_table(), toy_post()
    allow = np.array([3.0, 0.0, 6.0, 4.0])
    g = dict(zip(NAMES, M + allow))
    pq = monte_carlo(g, t, p, 270.0, 5.5, (10.0, 20.0), ChanceConfig(tolerance={}), n=200000, seed=5)["per_quantity"]
    for k, q in enumerate(t.names):
        sd = float(np.sqrt(np.diag(p.cov))[p.idx([t.keys[k]])][0])
        assert pq[q]["allowance_p50"] == pytest.approx(allow[k] - 0.0, abs=0.02)
        assert pq[q]["allowance_p10"] == pytest.approx(allow[k] - 1.2816 * sd, abs=0.03) and pq[q]["allowance_p90"] == pytest.approx(allow[k] + 1.2816 * sd, abs=0.03)
    # consistent with the loose rate against a limit that is its own 90th percentile
    assert pq["ball_width"]["loose"] == pytest.approx(norm.cdf((3.0 - 4.0) / 1.5), abs=0.004)


# ---------------------------------------------------------------------------------------------
# a foot on the real lattice
# ---------------------------------------------------------------------------------------------

FOOT = FootTargets(FL=258.0, FW=98.0, BG=259.0, IG=258.0, HW=64.0, IH=70.0, TH=28.0, BH=43.5, HPH=21.3, BW=96.0, IG_GB=257.0)
NAMES_CASE = ("FL", "FW", "BW", "BG", "IG", "IG_GB", "IH", "HW", "TH", "BH", "HPH")
SD_CASE = np.array([1.2, 1.5, 1.5, 2.5, 2.5, 2.5, 2.0, 1.5, 2.0, 2.0, 2.0])


def case_post():
    mean = np.array([getattr(FOOT, n) for n in NAMES_CASE])
    C = np.full((len(mean), len(mean)), 0.5)
    np.fill_diagonal(C, 1.0)
    return Posterior(NAMES_CASE, mean, C * np.outer(SD_CASE, SD_CASE))


@pytest.fixture(scope="module")
def gb_lattice():
    from shoe_cavity.base_last import load_base_last

    return load_base_last("gb")


@pytest.fixture(scope="module")
def case(gb_lattice, cfg):
    return CavityCase(FOOT, case_post(), gb_lattice, cfg, ChanceConfig(n_mc=4000))


def test_c1_pushes_only_until_the_measured_foot_is_wrapped(case):
    r1, r3 = case.run("c1"), case.run("c3")
    t, a = r1.prepared.table, r1.allowances()
    for k, n in enumerate(t.names):
        if t.constrained[k]:  # the report-only rows (instep girth, heel protrusion) are not pushed
            assert a[n] >= t.lo[k] - 0.05, n  # measured foot wrapped on the tight side
    # no uncertainty margin, no loose side: it deforms less than the ±2σ erode/dilate baseline
    assert r1.design.deformation["energy"] < r3.design.deformation["energy"] or r1.size.L_last < r3.size.L_last
    assert r1.design.delta_tight == 0.0 and r1.design.delta_loose == 0.0
    assert r1.size.L_last <= case.run("c2", evaluate=False).size.L_last  # c1 takes the smallest sufficient size


def test_gauss_design_meets_its_tight_limits_in_the_nonlinear_model(case):
    r = case.run("gauss")
    d = r.design
    assert d.defect < 0.2 and np.abs(d.d).max() <= r.prepared.ffd.bounds.max() + 1e-6
    for q, lev in d.reached.items():
        if lev["constrained"]:
            assert lev["P_tight_gauss"] > 0.985 or d.t_tight[r.prepared.table.index(q)] > 0, (q, lev)
    # style invariants (soles, spring, pitch) survive the deformation
    leak = r.diagnostics["style_leakage"]
    assert abs(leak["heel_rise"]) < 0.05 and abs(leak["toe_spring"]) < 0.05 and abs(leak["pitch_deg"]) < 0.05
    # the chosen size satisfies the toe-allowance chance constraint on the tight side
    assert r.size.levels["P_tight_gauss"] >= 0.99 - 1e-6 or r.size.status == "capped"
    # Monte-Carlo (Gaussian feet) confirms: tight-side violation of the unrelaxed quantities near or below 1 %
    for q, v in r.mc["gauss"]["per_quantity"].items():
        if v["constrained"] and d.t_tight[r.prepared.table.index(q)] == 0:
            assert v["tight"] < 0.03, (q, v)
    # the unbanded diagnostics are reported
    assert all(k + "_allowance" in r.diagnostics for k in ("instep_height", "ball_height", "toe_thickness"))
    # spec v2.1 rows: BW for the width band, the GB instep girth, no TH band, heel protrusion, and the instep-height floor;
    # the heel protrusion is report-only (decision thread 2026-10-16), no Jacobian is measured for it; the floor is a
    # tight-side-only row
    t = r.prepared.table
    assert t.names == ["ball_width", "ball_girth", "instep_girth", "heel_width", "heel_protrusion", "instep_height"]
    assert t.keys == ["BW", "BG", "IG_GB", "HW", "HPH", "IH"]
    assert list(t.constrained) == [True, True, True, True, False, True]
    assert list(t.loose_constrained) == [True, True, True, True, False, False]
    assert list(r.design.model.active) == [True, True, True, True, False, True]
    assert r.allowances()["instep_height"] >= t.lo[t.index("instep_height")] - 0.05  # the floor holds in the nonlinear model


def test_small_sigma_makes_both_sides_feasible(case):
    r = case.run("gauss", post=case.post.scaled(0.15), evaluate=False)
    assert r.design.delta_tight == 0.0 and r.design.delta_loose == pytest.approx(0.0, abs=1e-6)
    a, t = r.allowances(), r.prepared.table
    for k, n in enumerate(t.names):
        if t.loose_constrained[k]:
            assert t.lo[k] - 0.05 <= a[n] <= t.hi[k] + 0.05, (n, a[n])
        elif t.constrained[k]:
            assert a[n] >= t.lo[k] - 0.05, n


def test_trust_region_rounds_reach_a_large_deformation_and_are_verified(base_lattice, cfg):
    """One linearisation round moves at most d_step; a request beyond it needs several rounds (new Jacobians), the
    cumulative bound d_max stays, and the reported values are the nonlinear ones of the deformed lattice."""
    import copy

    c2 = copy.deepcopy(cfg)
    c2.ffd.d_step, c2.ffd.d_max = 1.0, 6.0
    cs = CavityCase(FOOT, case_post(), base_lattice, c2, ChanceConfig(n_mc=2000))
    r = cs.run("c3", evaluate=False)  # ±2σ erode/dilate asks for a deformation of several mm
    d = r.design
    assert r.prepared.ffd.step.max() == 1.0 and r.prepared.ffd.bounds.max() == 6.0
    assert np.abs(d.d).max() <= 6.0 + 1e-6
    assert np.abs(d.d).max() > 1.0 and d.n_relinearizations >= 1  # several 1 mm rounds were needed
    assert d.defect <= 0.3 + 1e-6 or d.n_relinearizations == cs.ch.max_relinearize
    # verification on the deformed lattice: the reported g IS the nonlinear evaluation of d.lattice
    g = r.prepared.ev(d.lattice)
    assert all(abs(g[n] - d.g[n]) < 1e-9 for n in r.prepared.table.names)
    assert d.residual_mm < 0.5  # nonlinear values sit within 0.5 mm of the (relaxed) limits the solve aimed at


def test_scenario_dimension_follows_the_ffd_size(base_lattice, cfg):
    """The Campi–Garatti dimension is the number of design variables: a case built without a ChanceConfig takes the FFD's."""
    import copy

    c6 = copy.deepcopy(cfg)
    c6.ffd.length_basis, c6.ffd.n_length = "bernstein", 6
    assert CavityCase(FOOT, case_post(), base_lattice, c6).ch.n_design_dim == 40
    assert CavityCase(FOOT, case_post(), base_lattice, cfg).ch.n_design_dim == 75


def test_instep_height_floor_can_be_dropped(base_lattice, cfg):
    """``bands.instep_height = None``: the instep height is a diagnostic only (no row), as before the floor."""
    import copy

    c2 = copy.deepcopy(cfg)
    c2.bands.instep_height = None
    cs = CavityCase(FOOT, case_post(), base_lattice, c2, ChanceConfig(n_mc=2000))
    r = cs.run("gauss")
    assert "instep_height" not in r.prepared.table.names
    assert "instep_height_allowance" in r.diagnostics and "graded_instep_height_allowance" in r.diagnostics
