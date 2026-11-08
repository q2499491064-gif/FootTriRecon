"""Closed-loop route: zone error input, fit-risk proxy, groups A / B / C / D, calibration and τ rule (``zone_error``, ``fit_risk``, ``closed_loop``)."""
import numpy as np
import pytest

from shoe_cavity import closed_loop as CL
from shoe_cavity import fit_risk as FR
from shoe_cavity import zone_error as ZE
from shoe_cavity.base_last import load_base_last
from shoe_cavity.contract import dev_foot_input
from shoe_cavity.foot_dev import SyntheticFootParams, synthetic_foot


@pytest.fixture(scope="module")
def foot():
    V, F = synthetic_foot(SyntheticFootParams(FL=258.0, FW=98.0, IH=70.0))
    return dev_foot_input(V, F, "left", axis="given")


# ---------------------------------------------------------------------------- zone error


def test_zone_weights_partition_the_foot(foot):
    FL = float(foot.targets().FL)
    W = ZE.zone_weights(foot.V, foot.F, FL)
    assert np.allclose(W.sum(axis=1), 1.0)
    u = foot.V[:, 0] / FL
    k = {z: i for i, z in enumerate(ZE.ZONES)}
    assert W[u < 0.10, k["heel"]].min() > 0.95
    assert W[u > 0.90, k["toe"]].min() > 0.95
    top = (u > 0.30) & (u < 0.55) & (foot.V[:, 2] > 0.8 * foot.V[:, 2].max())
    assert W[top, k["dorsum"]].mean() > 0.8


def test_error_draw_is_scaled_not_redrawn(foot):
    tg = foot.targets()
    spec = ZE.ZoneErrorSpec.placeholder(1.5, bias=0.4)
    dr = ZE.draw_error(spec, foot.V, foot.F, float(tg.FL), float(tg.FW), np.random.default_rng(3))
    assert np.array_equal(dr.apply(0.0), foot.V)
    assert np.allclose(dr.displacement(2.0), 2.0 * dr.displacement(1.0))
    dr2 = ZE.draw_error(spec, foot.V, foot.F, float(tg.FL), float(tg.FW), np.random.default_rng(3))
    assert np.array_equal(dr.apply(1.0), dr2.apply(1.0))
    # the zone statistics put in come out (loose: a smooth random field over one foot)
    st = ZE.zone_error_of(dr.apply(1.0), foot.V, foot.F, float(tg.FL))
    assert 0.3 < st["forefoot"]["sd"] < 3.5 and abs(st["heel"]["bias"] - 0.4) < 1.5


def test_nearest_point_correspondence_measures_the_gap_along_the_normal(foot):
    """The true surface displaced 1.5 mm along its normals and renumbered (no shared vertices) reads e ≈ 1.5 in every zone through ``match_nearest``."""
    from shoe_cavity.wrap import vertex_normals

    N = vertex_normals(foot.V, foot.F)
    perm = np.random.default_rng(0).permutation(len(foot.V))
    inv = np.argsort(perm)
    V_obs, F_obs = (foot.V + 1.5 * N)[perm], inv[foot.F]  # same surface, other vertex numbering, so the vertex-wise formula cannot be used
    FL = float(foot.targets().FL)
    st = ZE.zone_error_of(V_obs, foot.V, foot.F, FL, F_obs=F_obs)
    assert set(st) >= {"toe", "forefoot", "heel"}
    assert all(abs(v["bias"] - 1.5) < 0.6 for z, v in st.items() if z != "dorsum" or v["weight_sum"] > 50)


def test_far_points_are_mixed_in_at_the_measured_share(foot):
    """A zone error file with a far-point share (``far_frac``, ``p95_abs``) adds a large-error component of that area share and size; the Gaussian core keeps the rest of the zone's variance;
    without a share nothing is added and the draw is the one it always was."""
    tg = foot.targets()
    FL, FW = float(tg.FL), float(tg.FW)
    W = ZE.zone_weights(foot.V, foot.F, FL)
    zones = {z: ZE.ZoneError(0.0, 4.0, 18.0, 0.03) for z in ZE.ZONES}  # 0.03 · 18² = 9.7 of the 16 mm² variance sits in the far points
    spec = ZE.ZoneErrorSpec(zones=zones)
    fr, top = [], []
    for k in range(30):
        dr = ZE.draw_error(spec, foot.V, foot.F, FL, FW, np.random.default_rng(k), weights=W)
        fr.append(float(np.mean(np.abs(dr.far) > 1.0)))
        top.append(float(np.abs(dr.far).max()))
    assert 0.02 < np.mean(fr) < 0.045 and max(top) == pytest.approx(18.0)
    assert np.allclose(dr.displacement(2.0), 2.0 * dr.displacement(1.0)) and np.abs(dr.far).max() > 0  # one field, scaled
    plain = ZE.ZoneErrorSpec(zones={z: ZE.ZoneError(0.0, 4.0) for z in ZE.ZONES})
    d0 = ZE.draw_error(plain, foot.V, foot.F, FL, FW, np.random.default_rng(1), weights=W)
    assert not d0.far.any()


def test_region_sigma_file_is_read():
    sr = {z: {"bias": 0.3, "sd_total": 1.8, "p95_abs": 3.5, "far_frac": 0.01} for z in (*ZE.ZONES, "mth1")}
    spec = ZE.ZoneErrorSpec.from_region_sigma({"sigma_r": sr, "noise_floor": {"toe": {"sd_total": 0.4}}, "mode": "r0", "direction": "scan_to_mesh", "n_runs": 4}, white=0.5)
    assert spec.zone("toe").bias == pytest.approx(0.3) and spec.zone("toe").sd == pytest.approx(np.sqrt(1.8**2 - 0.5**2))
    assert spec.rms("mth1") > 0 and spec.noise_floor == {"toe": 0.4} and spec.sd_FL == 0.0 and spec.ell == 25.0
    assert spec.far_mm == 10.0  # no params in the file: the colour-map thread's limit
    assert ZE.ZoneErrorSpec.from_region_sigma({"sigma_r": sr, "params": {"far_mm": 12.0}}).far_mm == 12.0 and ZE.ZoneErrorSpec.from_dict(spec.to_dict()).far_mm == 10.0
    sr2 = {**sr, "whole": {"corr_length_mm": 18.0}}
    assert ZE.ZoneErrorSpec.from_region_sigma({"sigma_r": sr2}).ell == 18.0
    assert ZE.ZoneErrorSpec.from_dict(spec.to_dict()).zone("heel").sd == spec.zone("heel").sd


# ---------------------------------------------------------------------------- criterion, calibration, tau


def test_flags_follow_the_thresholds():
    crit = FR.FitCriterion()
    d = {"toe_allowance": 15.0, "ball_girth": 2.0, "ball_width": 1.0, "instep_girth": -3.6, "heel_width": 7.0, "mth_width": -1.3}
    f = FR.flags_from_deltas(d, crit)
    assert f["toes:any"] == 0 and f["forefoot:any"] == 0
    assert f["waist_instep:tight"] == 1 and f["waist_instep:loose"] == 0  # -3.6 < -3.5
    assert f["heel:loose"] == 1 and f["heel:tight"] == 0  # 7.0 > 6.4
    assert f["first_mth:tight"] == 1  # -1.3 < -1.25
    assert f["all:tight"] == 1 and f["all:loose"] == 1
    f2 = FR.flags_from_deltas({**d, "toe_allowance": 9.0, "ball_girth": 12.2}, crit)
    assert f2["toes:tight"] == 1 and f2["forefoot:loose"] == 1


def test_designed_union_leaves_out_the_heel():
    """Decision thread 2026-10-26: the heel width is only reported in the v2 preset, so the whole-foot measure that the main comparison uses is the union over the zones the design acts on."""
    crit = FR.FitCriterion()
    d = {"toe_allowance": 15.0, "ball_girth": 2.0, "ball_width": 1.0, "instep_girth": 1.0, "heel_width": -7.0, "mth_width": 1.0}
    f = FR.flags_from_deltas(d, crit)
    assert f["heel:tight"] == 1 and f["all:any"] == 1 and f["designed:any"] == 0
    f2 = FR.flags_from_deltas({**d, "ball_width": -2.0}, crit)
    assert f2["designed:tight"] == 1 and f2["designed:loose"] == 0 and f2["designed:any"] == 1
    assert set(FR.DESIGNED_ZONES) == {"toes", "forefoot", "waist_instep", "first_mth"}


def test_brier_and_reliability():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    assert FR.brier_score(y, y) == 0.0
    c = FR.calibration_summary(np.full(8, 0.5), y)
    assert c["brier"] == pytest.approx(0.25) and c["brier_skill"] == pytest.approx(1.0 - 0.25 / 0.25)
    assert sum(r["n"] for r in FR.reliability(np.linspace(0, 1, 50), np.zeros(50))) == 50


def test_cluster_ci_covers_the_mean():
    v = np.random.default_rng(0).normal(0.3, 0.1, 40)
    m, lo, hi = FR.cluster_ci(v, 500)
    assert lo < m < hi and abs(m - v.mean()) < 1e-12


def test_tau_rule_cases():
    m = [0.0, 0.5, 1.0, 2.0, 3.0]
    # never worse than A: tau >= e_max
    t = FR.tau_rule(m, [-0.2] * 5, [-0.3] * 5, [-0.1] * 5, rms=1.5)
    assert t["status"] == "tau_ge_emax" and t["tau_mm"] == pytest.approx(4.5)
    # worse already at zero error: no feasible threshold
    assert FR.tau_rule(m, [0.1, 0.2, 0.2, 0.3, 0.3], [0.05] * 5, [0.2] * 5, 1.5)["status"] == "no_feasible_threshold"
    # crosses between 1 and 2, interval above 0 at the first failure: determined, linear interpolation (d: -0.1 at 1, +0.1 at 2 -> m* = 1.5)
    d = [-0.2, -0.15, -0.1, 0.1, 0.2]
    t = FR.tau_rule(m, d, [x - 0.05 for x in d], [x + 0.05 for x in d], rms=2.0)
    assert t["status"] == "determined" and t["tau_mult"] == pytest.approx(1.5) and t["tau_mm"] == pytest.approx(3.0)
    # interval at the first failure contains 0: not reliable, the range is returned
    t = FR.tau_rule(m, d, [x - 0.2 for x in d], [x + 0.2 for x in d], rms=2.0)
    assert t["status"] == "not_reliable" and t["range_mm"] == [2.0, 4.0]


# ---------------------------------------------------------------------------- groups


def test_standard_cavity_uses_whole_types(foot):
    base = load_base_last("gb")
    cfg = CL.scalar_config()
    cfg_std = CL.standard_config(cfg)
    lat, info = CL.standard_lattice(foot, base, cfg_std)
    assert abs(info["type_shift_girth"] / CL.TYPE_QUANTUM - round(info["type_shift_girth"] / CL.TYPE_QUANTUM)) < 1e-9
    d = FR.deltas(lat, foot, cfg)
    assert 5.0 < d["toe_allowance"] < 20.0 and abs(d["ball_girth"]) < 5.0  # a graded last is within a half type of the foot's ball girth
    # a forced neighbour size is one half size longer
    lat2, info2 = CL.standard_lattice(foot, base, cfg_std, n_size=info["n_size"] + 1, type_shift=info["type_shift_girth"])
    assert info2["L_last"] == pytest.approx(info["L_last"] + 5.0)


def test_systematic_bias_is_the_zone_biases_alone(foot):
    """The bias that C subtracts is what the zone biases produce with the fluctuation switched off (decision thread 2026-10-26)."""
    spec = ZE.ZoneErrorSpec.placeholder(1.5, bias=1.0)
    bo = CL.bias_only_spec(spec)
    assert all(e.sd == 0.0 and e.far_ratio is None for e in bo.zones.values()) and bo.white == 0.0 and spec.white == 0.5  # the original is untouched
    b = CL.systematic_bias([foot], spec, 1.0, names=("FL", "FW"))
    E = CL.propagation_errors(foot, 0, bo, 1, 0, 1.0, names=("FL", "FW"))
    assert np.allclose(b, E.mean(axis=0)) and b[1] > 1.0  # 1 mm outward on both sides widens the foot by about 2 mm


def test_fluctuation_scale_leaves_the_bias(foot):
    names = list(CL.PROP_NAMES)
    K = len(names)
    one = {"names": names, "bias": [1.0] * K, "cov": (np.eye(K) * 16.0).tolist(), "sd": [4.0] * K, "n": 10}
    prop = {**one, "by_mult": {"2": {**one, "bias": [2.5] * K, "cov": (np.eye(K) * 64.0).tolist(), "sd": [8.0] * K}}}
    sc = CL.scale_fluctuation(prop, 0.25)
    assert sc["bias"] == prop["bias"] and sc["by_mult"]["2"]["bias"] == [2.5] * K and sc["sd"][0] == pytest.approx(1.0) and sc["by_mult"]["2"]["sd"][0] == pytest.approx(2.0)
    assert np.allclose(sc["cov"], np.eye(K)) and sc["sd_scale"] == 0.25 and prop["cov"][0][0] == 16.0  # the original is untouched
    post = CL.compensated_posterior(foot, sc, 2.0)
    i = list(post.names).index("FW")
    assert post.cov[i, i] == pytest.approx(4.0 + CL.SD_FLOOR**2) and post.mean[i] == pytest.approx(foot.measured()["FW"] - 2.5)


def test_measured_bias_table_replaces_bias_and_adds_the_person_spread(foot):
    names = list(CL.PROP_NAMES)
    K = len(names)
    one = {"names": names, "bias": [1.0] * K, "cov": (np.eye(K) * 16.0).tolist(), "sd": [4.0] * K, "n": 10, "mult": 1.0}
    prop = {**one, "by_mult": {"2": {**one, "bias": [2.5] * K, "cov": (np.eye(K) * 64.0).tolist(), "sd": [8.0] * K, "mult": 2.0}}}
    t = CL.measured_bias_table(prop, {"FW": -0.5, "HPH": 9.0}, {"FW": 0.5, "HPH": 2.0}, 0.25)
    i, j, o = names.index("FW"), names.index("HPH"), names.index("FL")
    assert t["bias"][i] == -0.5 and t["bias"][j] == 9.0 and t["bias"][o] == 1.0  # the other quantities keep the propagated bias
    assert t["sd"][o] == pytest.approx(1.0) and t["sd"][i] == pytest.approx(np.hypot(1.0, 0.5)) and t["sd"][j] == pytest.approx(np.hypot(1.0, 2.0))
    m2 = t["by_mult"]["2"]  # amplitude 2: the measured bias and its spread double, the fluctuation is the calibrated one of that amplitude
    assert m2["bias"][i] == -1.0 and m2["bias"][o] == 2.5 and m2["sd"][i] == pytest.approx(np.hypot(2.0, 1.0)) and t["sd_scale"] == 0.25
    assert prop["bias"][i] == 1.0 and prop["cov"][i][i] == 16.0  # the original is untouched
    post = CL.compensated_posterior(foot, t, 1.0)
    assert post.mean[names.index("FW")] == pytest.approx(foot.measured()["FW"] + 0.5)


def test_world_shift_puts_the_measured_error_world_on_the_generator(foot):
    """The design quantities of a simulated reconstruction get  f·b + f·s·z + k·(e − f·b̃): measured bias, person offset, fluctuation × k around the generator's own mean."""
    import dataclasses

    names = list(CL.PROP_NAMES)
    K = len(names)
    one = {"names": names, "bias": [0.5] * K, "bias_total": [1.0] * K, "cov": (np.eye(K) * 16.0).tolist(), "sd": [4.0] * K, "n": 10, "mult": 1.0}
    t = CL.measured_bias_table({**one, "by_mult": {"1": one, "2": {**one, "mult": 2.0, "bias_total": [3.0] * K}}}, {"FW": -0.5, "FL": 2.0}, {"FW": 0.5, "FL": 1.0}, 0.25, girth_sd={"BG": 2.0, "IG_GB": 3.0})
    assert t["by_mult"]["1"]["sd_offset"] == {"FW": 0.5, "FL": 1.0} and t["by_mult"]["2"]["sd_offset"] == {"FW": 1.0, "FL": 2.0}
    j = names.index("BG")  # the girth estimates keep their own rows: bias 0, that σ, no cross terms
    assert t["bias"][j] == 0.0 and t["sd"][j] == pytest.approx(2.0) and np.allclose(np.array(t["cov"])[j, np.arange(K) != j], 0.0)
    tm = CL.measured_ext(foot)
    z = np.zeros(K)
    z[names.index("FL")] = 1.0
    R, mth, filled = CL.world_shift(foot, foot, t, 1.0, z)  # R = the foot: the generator's error is 0, i.e. −b̃ below its mean
    mr = R.measured()
    assert mr["FW"] == pytest.approx(tm["FW"] - 0.5 - 0.25) and mr["FL"] == pytest.approx(tm["FL"] + 2.0 + 1.0 - 0.25)
    assert mth == pytest.approx(tm["MTH_W"] + 0.5 - 0.25) and foot.measured()["FW"] == tm["FW"]  # the original is untouched
    R2, _, _ = CL.world_shift(foot, foot, t, 2.0, np.zeros(K))  # amplitude 2: its own entry (bias, spread and b̃ of that amplitude)
    assert R2.measured()["FW"] == pytest.approx(tm["FW"] - 1.0 - 0.25 * 3.0) and filled == []
    # a quantity the sheared mesh could not be measured for is drawn from the table (bias + person offset + the fluctuation part of the table's sd), not lost
    hw = names.index("HW")
    torn = dataclasses.replace(foot, measure={k: v for k, v in foot.measure.items() if k != "HW"})
    zz, zeta = np.zeros(K), np.zeros(K)
    Rf, _, filled = CL.world_shift(torn, foot, CL.measured_bias_table({**one, "by_mult": {"1": one}}, {"HW": -6.0}, {"HW": 1.0}, 0.25), 1.0, zz, zeta)
    assert filled == ["HW"] and Rf.measure["HW"] == pytest.approx(foot.measure["HW"] - 6.0)
    zz[hw], zeta[hw] = 1.0, 2.0  # offset 1 × s = 1.0, then 2 × √(sd² − s²) = 2 × k·σ_prop = 2 × 1.0
    Rf, _, _ = CL.world_shift(torn, foot, CL.measured_bias_table({**one, "by_mult": {"1": one}}, {"HW": -6.0}, {"HW": 1.0}, 0.25), 1.0, zz, zeta)
    assert Rf.measure["HW"] == pytest.approx(foot.measure["HW"] - 6.0 + 1.0 + 2.0 * 1.0)


def test_simulate_draw_in_the_measured_world(foot):
    base = load_base_last("gb")
    cfg, crit = CL.scalar_config(), FR.FitCriterion()
    fg = CL.foot_groups(foot, base, cfg, crit)
    spec = ZE.ZoneErrorSpec.placeholder(1.5)
    names = list(CL.PROP_NAMES)
    prop = CL.propagation_from_errors(CL.propagation_errors(foot, 0, spec, 3, 5, 1.0), names, spec, 1.0, 5, 1, 3)
    t = CL.measured_bias_table(prop, {"FL": -1.0, "FW": 0.1}, {"FL": 1.5, "FW": 0.7}, 0.25, girth_sd=CL.GIRTH_SD_DECISION)
    recs = CL.simulate_draw(foot, fg, base, cfg, crit, spec, t, (1.0,), [5, 0, 0], n_pred=300, girth_sd=CL.GIRTH_SD_DECISION, world=True)
    r = recs[0]
    assert set(r["groups"]) == set(CL.GROUPS) and abs(r["measured_error"]["FW"]) < 6.0 and r["measured_error"]["FL"] != 0.0


def test_compensated_posterior_removes_the_bias(foot):
    names = list(CL.PROP_NAMES)
    K = len(names)
    bias = np.zeros(K)
    bias[names.index("BG")] = 3.0
    cov = np.eye(K) * 4.0
    prop = {"names": names, "bias": bias.tolist(), "cov": cov.tolist(), "n": 10}
    post = CL.compensated_posterior(foot, prop, 1.0)
    i = list(post.names).index("BG")
    assert post.mean[i] == pytest.approx(foot.measured()["BG"] - 3.0)
    assert post.cov[i, i] == pytest.approx(4.0 + CL.SD_FLOOR**2)
    post2 = CL.compensated_posterior(foot, prop, 2.0)  # amplitude 2: bias 2x, covariance 4x
    assert post2.mean[i] == pytest.approx(foot.measured()["BG"] - 6.0) and post2.cov[i, i] == pytest.approx(16.0 + CL.SD_FLOOR**2)
    nv = CL.naive_posterior(foot)
    assert nv.mean[i] == pytest.approx(foot.measured()["BG"])


def test_girth_calibration_of_part_one_is_kept_by_the_posteriors(foot):
    """Decision thread 2026-10-26: Ĝ′ = Ĝ + 6.41 (BG), Ĝ − 1.86 (IG_GB) with σ = √(σ_within² + σ_offset²). B takes Ĝ′ as exact, C takes Ĝ′ with that σ and does not let the propagation
    of the mesh girths overwrite the two rows."""
    fc = CL.apply_girth_calibration(foot)
    names = list(fc.uncertainty.names)
    iB, iG = names.index("BG"), names.index("IG_GB")
    nv = CL.naive_posterior(fc)
    assert nv.mean[iB] == pytest.approx(foot.measured()["BG"] + 6.41) and nv.mean[iG] == pytest.approx(foot.measured()["IG_GB"] - 1.86)
    P = list(CL.PROP_NAMES)
    prop = {"names": P, "bias": [3.0] * len(P), "cov": (np.eye(len(P)) * 25.0).tolist(), "n": 10}
    post = CL.compensated_posterior(fc, prop, 1.0)
    assert post.mean[iB] == pytest.approx(foot.measured()["BG"] + 6.41)
    assert np.sqrt(post.cov[iB, iB] - CL.SD_FLOOR**2) == pytest.approx(np.hypot(1.88, 0.86)) and np.sqrt(post.cov[iG, iG] - CL.SD_FLOOR**2) == pytest.approx(np.hypot(2.40, 2.76))
    i = names.index("FW")  # the other quantities still take the propagation
    assert post.mean[i] == pytest.approx(foot.measured()["FW"] - 3.0)


def test_girth_estimate_channel_scales_with_the_amplitude(foot):
    """The girths as calibrated part-1 estimates: Ĝ′ = true + m·σ·z, the posterior of C keeps Ĝ′ (no bias) and σ·m, B takes Ĝ′ as exact; the other rows follow the propagation."""
    z = [1.0, -0.5]
    sd = CL.GIRTH_SD_DECISION
    R = CL.girth_estimate_input(foot, foot, z, sd, 2.0)
    names = list(R.uncertainty.names)
    iB, iG = names.index("BG"), names.index("IG_GB")
    assert R.measured()["BG"] == pytest.approx(foot.measured()["BG"] + 2.0 * sd["BG"] * 1.0) and R.measured()["IG_GB"] == pytest.approx(foot.measured()["IG_GB"] - 2.0 * sd["IG_GB"] * 0.5)
    P = list(CL.PROP_NAMES)
    prop = {"names": P, "bias": [1.0] * len(P), "cov": (np.eye(len(P)) * 9.0).tolist(), "n": 5, "by_mult": {"2": {"names": P, "bias": [2.0] * len(P), "cov": (np.eye(len(P)) * 16.0).tolist(), "n": 5}}}
    post = CL.compensated_posterior(R, prop, 2.0)
    assert post.mean[iB] == pytest.approx(R.measured()["BG"]) and post.mean[names.index("FW")] == pytest.approx(R.measured()["FW"] - 2.0)
    assert np.sqrt(post.cov[iB, iB] - CL.SD_FLOOR**2) == pytest.approx(2.0 * sd["BG"]) and np.sqrt(post.cov[names.index("FW"), names.index("FW")] - CL.SD_FLOOR**2) == pytest.approx(4.0)
    assert CL.naive_posterior(R).mean[iB] == pytest.approx(R.measured()["BG"])
    assert np.linalg.eigvalsh(post.cov).min() > 0


def test_girth_draws_follow_the_correlations():
    """Errors of the girth estimates: BG–IG_GB 0.53 and, with the standardised width error, BG–FW 0.56 and IG_GB–FW 0.52 (measurement/girth_estimate_table.json); without the width
    correlations it is the plain pair with correlation ρ."""
    rng = np.random.default_rng(0)
    N = rng.standard_normal((40000, 3))
    out = np.array([[x, *CL.girth_draw(N[i, 1:], x, 0.53)] for i, x in enumerate(N[:, 0])])
    C = np.corrcoef(out.T)
    assert C[0, 1] == pytest.approx(0.56, abs=0.02) and C[0, 2] == pytest.approx(0.52, abs=0.02) and C[1, 2] == pytest.approx(0.53, abs=0.02) and out.std(axis=0)[1:] == pytest.approx([1, 1], abs=0.02)
    r = N[7, 1:]
    assert CL.girth_draw(r, 1.3, 0.53, {}) == pytest.approx([r[0], 0.53 * r[0] + np.sqrt(1 - 0.53**2) * r[1]])  # width correlations off: the old pair, whatever the width error
    for rho in (0.0, 0.8):  # the sensitivity values stay valid draws
        o = np.array([CL.girth_draw(N[i, 1:], N[i, 0], rho) for i in range(20000)])
        assert np.corrcoef(o.T)[0, 1] == pytest.approx(rho, abs=0.05)


def test_posterior_correlates_girth_estimates_with_the_width(foot):
    """C: the cross term of a calibrated girth estimate with the propagated foot width is  r·σ_girth·σ_FW  (rows scale with the amplitude); a pair that would make the matrix indefinite is scaled down."""
    fc = CL.apply_girth_calibration(foot)
    names = list(fc.uncertainty.names)
    iB, iG, iW = names.index("BG"), names.index("IG_GB"), names.index("FW")
    P = list(CL.PROP_NAMES)
    prop = {"names": P, "bias": [0.0] * len(P), "cov": (np.eye(len(P)) * 16.0).tolist(), "n": 10}  # σ_FW 4 mm
    post = CL.compensated_posterior(fc, prop, 1.0)
    sB, sG = np.hypot(1.88, 0.86), np.hypot(2.40, 2.76)
    assert post.cov[iB, iW] == pytest.approx(0.56 * sB * 4.0) and post.cov[iG, iW] == pytest.approx(0.52 * sG * 4.0)
    assert post.cov[iB, iG] == pytest.approx(0.53 * sB * sG)
    post2 = CL.compensated_posterior(fc, prop, 2.0)  # the propagated block × 4 (σ 8), the girth rows × 2 (σ 2·σ): the cross term × 4
    assert post2.cov[iB, iW] == pytest.approx(4.0 * post.cov[iB, iW])
    assert np.linalg.eigvalsh(post.cov).min() > 0
    off = CL.compensated_posterior(fc, prop, 1.0, fw_corr={})
    assert off.cov[iB, iW] == 0.0
    big = CL.compensated_posterior(fc, prop, 1.0, fw_corr={"BG": 0.99, "IG_GB": 0.99})  # not positive semi-definite with ρ(BG, IG_GB) = 0.53: scaled down, still a covariance
    assert 0.0 < big.cov[iB, iW] < 0.99 * sB * 4.0 and np.linalg.eigvalsh(big.cov).min() > 0


def test_predicted_probability_follows_the_posterior_width(foot):
    base = load_base_last("gb")
    cfg = CL.scalar_config()
    lat, _ = CL.standard_lattice(foot, base, CL.standard_config(cfg))
    tg = foot.targets()
    crit = FR.FitCriterion()
    d = FR.deltas(lat, foot, cfg)
    sharp = FR.predicted_probabilities(lat, tg, CL.naive_posterior(foot), cfg, crit, n=500, seed=1)
    flags = FR.flags_from_deltas(d, crit)
    # a posterior that is the foot itself reproduces the realised events (up to the manufacturing tolerance that is not given here)
    assert all(abs(sharp[k] - flags[k]) < 0.15 for k in ("forefoot:any", "waist_instep:any", "heel:any", "toes:any"))
    names = list(CL.PROP_NAMES)
    wide = {"names": names, "bias": [0.0] * len(names), "cov": (np.eye(len(names)) * 25.0).tolist(), "n": 10}
    p_wide = FR.predicted_probabilities(lat, tg, CL.compensated_posterior(foot, wide, 1.0), cfg, crit, n=2000, seed=1)
    zs = [f"{z}:any" for z in FR.RISK_ZONES if z != "first_mth"]
    assert all(sharp[k] in (0.0, 1.0) or abs(sharp[k] - flags[k]) < 0.15 for k in zs)
    assert any(0.02 < p_wide[k] < 0.98 for k in zs)  # a wide posterior leaves some zone uncertain


def test_groups_end_to_end(foot):
    """A, A_best and D of the foot, B and C of a reconstruction with a 1.5 mm zone error: every record has the same keys, D is within the criterion where the foot is exactly known,
    the zero-error record is B = C = D."""
    base = load_base_last("gb")
    cfg, crit = CL.scalar_config(), FR.FitCriterion()
    fg = CL.foot_groups(foot, base, cfg, crit)
    assert set(fg.lattices) == {"A", "A_best", "D"}
    spec = ZE.ZoneErrorSpec.placeholder(1.5)
    names = list(CL.PROP_NAMES)
    prop = CL.propagation_from_errors(CL.propagation_errors(foot, 0, spec, 3, 5, 1.0), names, spec, 1.0, 5, 1, 3)
    recs = CL.simulate_draw(foot, fg, base, cfg, crit, spec, prop, (0.0, 1.0), [5, 0, 0], n_pred=300)
    r0, r1 = recs
    assert set(r1["groups"]) == set(CL.GROUPS)
    assert r0["groups"]["B"]["deltas"] == r0["groups"]["D"]["deltas"] == r0["groups"]["C"]["deltas"]
    assert all(0.0 <= g["pred"]["all:any"] <= 1.0 and 0.0 <= g["pred"]["first_mth:tight"] <= 1.0 for g in r1["groups"].values())  # the first-MTP zone has a pre-print probability too
    assert r1["groups"]["D"]["flags"]["forefoot:any"] == 0 and r1["groups"]["D"]["flags"]["waist_instep:any"] == 0
    assert r1["measured_error"]["FL"] != 0.0


def test_two_sided_design_flags_the_compromise(foot):
    """The scalar design of B, C and D keeps both limits of every band (``ShoeConfig()``, no slack); when a wide posterior makes the two toe limits impossible together, the size is the
    candidate with the least total toe risk, the status says so and ``feasible`` is False. Exact measures stay feasible."""
    base = load_base_last("gb")
    cfg = CL.scalar_config()
    assert cfg.bands.report_only == ("heel_protrusion", "heel_width") and not cfg.bands.tight_only_quantities()  # every band keeps both limits
    assert CL.scalar_config(alternative=True).bands.tight_only_quantities() >= {"BG", "IG_GB"}  # the earlier preset (sensitivity run)
    names = list(CL.PROP_NAMES)
    cov = np.eye(len(names))
    cov[names.index("FL"), names.index("FL")] = 2.7**2
    prop = {"names": names, "bias": [0.0] * len(names), "cov": cov.tolist(), "n": 10}
    des = CL.scalar_designs(foot, {"B": CL.naive_posterior(foot), "C": CL.compensated_posterior(foot, prop, 1.0)}, base, cfg)
    assert des["B"][1]["feasible"] and des["B"][1]["status"] == "feasible"
    assert des["C"][1]["status"] == "compromise" and not des["C"][1]["feasible"]
    assert {"delta_tight", "delta_loose"} <= set(des["C"][1])


def test_size_quantum_option_changes_b_c_d_only():
    base = CL.scalar_config()
    cont = CL.scalar_config(size_quantum=0.0)
    assert base.steps.size_quantum == 5.0 and cont.steps.size_quantum == 0.0
    assert CL.standard_config(cont).steps.size_quantum == CL.STD_SIZE_QUANTUM == 5.0  # A keeps whole half sizes
    assert CL.standard_config(base) == CL.standard_config(CL.scalar_config(size_quantum=None))

