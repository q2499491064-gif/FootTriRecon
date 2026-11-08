import numpy as np
import pytest

from shoe_cavity.config import ShoeConfig
from shoe_cavity.foot_dev import SyntheticFootParams, synthetic_foot
from shoe_cavity.last_metrics import FootTargets
from shoe_cavity.ffd import SectionFFD
from shoe_cavity.geometry import grid_to_mesh
from shoe_cavity.grading import grade
from shoe_cavity.wrap import SIDES, FootSamples, Placement, Projector, heel_point_x, make_placement, sample_foot, seat_range, vertex_normals, wrap_metrics
from shoe_cavity.wrap_design import WrapSpec, best_placement, control_normals, covered_mask, design_wrap, section_girth


def test_vertex_normals_point_outwards():
    th, ph = np.meshgrid(np.linspace(0.05, np.pi - 0.05, 30), np.linspace(0, 2 * np.pi, 60, endpoint=False), indexing="ij")
    G = 40.0 * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
    V, F = grid_to_mesh(np.concatenate([np.full((1, 60, 3), [0, 0, 40.0]), G, np.full((1, 60, 3), [0, 0, -40.0])]))
    N = vertex_normals(V, F)
    assert np.all(np.einsum("ij,ij->i", N, V) > 0.9 * 40.0)


def test_projector_room_signs(base_lattice):
    pr = Projector(base_lattice)
    L = base_lattice.length
    x = 0.55 * L
    sec = base_lattice.station_curve(int(round(0.55 * (base_lattice.n_stations - 1))))
    cen = sec[:, 1:].mean(axis=0)
    inside = np.array([[base_lattice.P[int(round(0.55 * (base_lattice.n_stations - 1))), 0, 0], cen[0], cen[1]]])
    c_in = pr.query(inside)[0][0]
    assert c_in > 10.0  # well inside a 100 mm wide section
    top = sec[np.argmax(sec[:, 2])]
    for dz, sign in ((6.0, -1.0), (-4.0, 1.0)):  # above the dorsum: outside; below: inside; the distance is measured along the normal
        p = np.array([[top[0], top[1], top[2] + dz]])
        c, n = pr.query(p)[:2]
        assert np.sign(c[0]) == sign
        assert abs(c[0]) == pytest.approx(abs(dz) * abs(n[0, 2]), abs=0.7)


def test_room_jacobian_matches_reprojection(base_lattice):
    """The linear model  Δc = n · Σ W ΔP  of a control-point offset along the section normal agrees with re-projecting the points."""
    lat = base_lattice
    pr = Projector(lat)
    rng = np.random.default_rng(3)
    S, M = lat.n_stations, lat.n_ctrl
    G = lat.surface_grid(120, 200)
    pts = G[rng.integers(12, 108, 80), rng.integers(0, 200, 80)]
    n0 = pr.query(pts)[1]
    X = pts - 3.0 * n0  # 3 mm inside the skin
    c0, n, tau, t, _ = pr.query(X)
    W = pr.weights(tau, t)
    Nc = control_normals(lat.P)
    r = np.zeros((S, M))
    r[4:-4] = 0.8 * np.sin(np.linspace(0, 6 * np.pi, M, endpoint=False))[None, :] * np.cos(np.linspace(0, 3, S - 8))[:, None] ** 2
    pred = (W * np.einsum("kc,pc->kp", n, Nc.reshape(-1, 3))) @ r.reshape(-1)
    lat2 = lat.copy(lat.P + r[:, :, None] * Nc)
    c1 = Projector(lat2).query(X)[0]
    keep = np.abs(c1 - c0 - pred) < 5.0  # drop points whose nearest skin point jumped
    assert keep.mean() > 0.9
    assert np.median(np.abs(c1 - c0 - pred)[keep]) < 0.15


def test_kappa_is_inverse_to_wall_stiffness():
    S = FootSamples(np.array([[100.0, 0, 30]]), np.array([[0, 1.0, 0]]), np.array([10.0]), np.array([0.4]), np.array([1]), np.array([1]), 250.0)
    xs, g = np.array([0.0, 300.0]), np.array([250.0, 250.0])
    soft = WrapSpec(E_mpa=1.0, h_mm=2.0, kappa_tissue=0.0, kappa_min=0.0, kappa_max=50.0).kappa(S, xs, g)[0]
    stiff = WrapSpec(E_mpa=4.0, h_mm=2.0, kappa_tissue=0.0, kappa_min=0.0, kappa_max=50.0).kappa(S, xs, g)[0]
    assert soft == pytest.approx(4.0 * stiff, rel=1e-9)
    R = 250.0 / (2 * np.pi)
    assert soft == pytest.approx(4e-3 * R**2 / 2.0, rel=1e-9)  # p R² / (E h) with p = 4 kPa = 0.004 MPa


def test_section_girth_of_base_last(base_lattice):
    g = section_girth(base_lattice, np.array([0.55 * base_lattice.length]))
    assert 200.0 < g[0] < 330.0


@pytest.fixture(scope="module")
def synthetic_setup(base_lattice):
    V, F = synthetic_foot(SyntheticFootParams(FL=258.0, FW=104.0, IH=72.0))
    cfg = ShoeConfig()
    foot = FootTargets(FL=258.0, FW=104.0, BG=255.0, IG=250.0, HW=64.0)
    g = grade(foot, base_lattice, cfg)
    ffd = SectionFFD(g.lattice, cfg.ffd)
    S = sample_foot(V, F, 258.0, spacing=9.0)
    return V, F, g.lattice, ffd, S


def test_sample_foot_covers_dorsum_and_sides(synthetic_setup):
    V, F, lat, ffd, S = synthetic_setup
    assert len(S) > 150
    assert np.all(S.X[:, 0] > 2) and np.all(S.X[:, 0] < 258.0 - 1)
    assert not np.any((S.N[:, 2] < -0.3) & (S.X[:, 2] < 12))
    assert S.area.sum() > 0.5 * 258.0 * 100.0


def test_placement_puts_sole_on_section_bottom(synthetic_setup):
    V, F, lat, ffd, S = synthetic_setup
    pl = make_placement(V, 258.0, lat, 5.5)
    assert isinstance(pl, Placement)
    X = pl.apply(V[V[:, 2] < 1.0])
    zb = np.interp(X[:, 0], pl.zb_x, pl.zb)
    assert np.allclose(X[:, 2] - zb, V[V[:, 2] < 1.0][:, 2], atol=1e-6)


def test_wrap_design_removes_pressure(synthetic_setup):
    V, F, lat, ffd, S = synthetic_setup
    from shoe_cavity.printable.lattice_shoe import UpperParams

    up = UpperParams()
    cover = covered_mask(lat, up)
    spec = WrapSpec()
    wd = design_wrap(lat, ffd, S, V, spec, cover, upper=up, n_rounds=2)

    def stats(l):
        pr = Projector(l)
        pl = best_placement(S, V, l, mask_fn=lambda X, S_: cover(X, S_), proj=pr)
        X = pl.apply(S.X)
        c = pr.query(X)[0]
        m = cover(X, S)
        return wrap_metrics(c[m], S.subset(m))["all"]

    a, b = stats(lat), stats(wd.lattice)
    assert b["pressure_mm"] < a["pressure_mm"]
    assert b["pressed"] <= a["pressed"] + 1e-9
    # the sole contact and the poles stay where the style puts them
    assert np.allclose(wd.lattice.P[0], lat.P[0]) and np.allclose(wd.lattice.P[-1], lat.P[-1])
    assert np.allclose(wd.lattice.P[:, :, 0], lat.P[:, :, 0])  # stations stay planar and where they were


def test_heel_point_lies_between_rear_pole_and_heel_seat(base_lattice):
    """The bottom's rear endpoint is a few mm in front of the rear pole (x = 0) and moves back with a flatter slope criterion."""
    xh = heel_point_x(base_lattice)
    assert 1.0 < xh < 15.0
    assert heel_point_x(base_lattice, slope=0.5) >= xh >= heel_point_x(base_lattice, slope=2.0)


def test_named_heel_point_agrees_with_the_base_last_geometry(base_lattice):
    """AllowanceBands.heel_point_x (4.75 mm) is the 45° endpoint of the GB-aligned base last, measured by wrap.heel_point_x."""
    cfg = ShoeConfig()
    assert abs(heel_point_x(base_lattice) - cfg.bands.heel_point_x) < 0.6


def test_seat_range_is_centred_on_the_nominal_seat():
    """frame_offset = heel_clearance − heel_point_x, nominal dx = −frame_offset, the range ± tol; heel_point_x = 0 is frame version 1."""
    b = ShoeConfig().bands
    assert b.frame_offset == pytest.approx(5.5 - 4.75) and b.frame_version == 2
    lo, hi = seat_range(b, 1.5)
    assert (lo + hi) / 2 == pytest.approx(-b.frame_offset) and hi - lo == pytest.approx(3.0)
    b.heel_point_x = 0.0
    assert b.frame_version == 1 and b.frame_offset == pytest.approx(5.5)


def test_heel_shape_bias_moves_only_the_rear_and_is_zero_at_zero(synthetic_setup):
    from shoe_cavity.foot_noise import heel_shape_bias

    V, F, *_ = synthetic_setup
    FL = 258.0
    assert np.array_equal(heel_shape_bias(V, FL), V)
    W = heel_shape_bias(V, FL, low_mm=4.0, mid_mm=-3.0)
    d = W - V
    assert np.all(d[:, 1:] == 0.0)  # along x only
    low = (V[:, 2] < 20.0) & (V[:, 0] < 3.0)
    mid = (V[:, 2] > 30.0) & (V[:, 2] < 70.0) & (V[:, 0] < 3.0)
    if low.any():
        assert d[low, 0].min() > 3.0
    if mid.any():
        assert d[mid, 0].max() < -2.0
    assert np.all(d[V[:, 0] > 0.31 * FL, 0] == 0.0)  # nothing beyond the rear window
    assert np.all(d[V[:, 2] > 111.0, 0] == 0.0)


def test_heel_shape_bias_narrows_the_heel_section_by_the_asked_width(synthetic_setup):
    from shoe_cavity.foot_noise import heel_shape_bias

    V, F, *_ = synthetic_setup
    FL = 258.0

    def hw(P):
        s = (np.abs(P[:, 0] - 0.16 * FL) < 2.0) & (P[:, 2] >= 1.0) & (P[:, 2] <= 25.0)
        return P[s, 1].max() - P[s, 1].min()

    for want in (3.0, 7.0):
        W = heel_shape_bias(V, FL, hw_mm=want)
        assert hw(V) - hw(W) == pytest.approx(want, abs=0.3)
    far = V[:, 0] > 0.40 * FL
    assert np.array_equal(heel_shape_bias(V, FL, hw_mm=5.0)[far], V[far])
    short = V[:, 0] > 0.26 * FL  # the narrowing can be asked to fade out earlier (hw_fade), the section itself keeps its width loss
    W = heel_shape_bias(V, FL, hw_mm=5.0, hw_fade=(0.19, 0.26))
    assert np.array_equal(W[short], V[short]) and hw(V) - hw(W) == pytest.approx(5.0, abs=0.3)


def test_heel_cup_guard_gives_the_cup_back_to_the_base_last_and_leaves_the_rest(synthetic_setup):
    from shoe_cavity.printable.lattice_shoe import UpperParams

    V, F, lat, ffd, S = synthetic_setup
    up = UpperParams()
    cover = covered_mask(lat, up)
    spec = WrapSpec()
    free = design_wrap(lat, ffd, S, V, spec, cover, upper=up, n_rounds=2)
    guarded = design_wrap(lat, ffd, S, V, spec, cover, upper=up, n_rounds=2, heel_fallback=True)
    assert guarded.log[-1]["heel_fallback"] and guarded.log[-1]["cup_points"] > 20
    # outside the cup the designs are the same, inside it the guarded wall is the base last
    from shoe_cavity.last_metrics import station_refs
    from shoe_cavity.wrap_design import heel_cup_keep

    zb = station_refs(lat)[0]
    hc = guarded.log[-2]["placement"][0]  # (dx, dy, yaw) of the last round: dx = −heel clearance
    keep = heel_cup_keep(lat, zb, 258.0, -hc, spec.heel_guard_u, spec.heel_guard_h)
    assert keep.min() == 0.0 and keep.max() == 1.0 and np.all((keep >= 0) & (keep <= 1))
    inner = keep == 0.0
    assert inner.sum() > 20
    assert np.allclose(guarded.lattice.P[inner], lat.P[inner])
    outer = keep == 1.0
    assert np.allclose(guarded.lattice.P[outer], free.lattice.P[outer], atol=1e-6)  # the design itself is the same (the placement of the last round is too)
    cup_u = (lat.P[:, :, 0] + (-hc)) / 258.0
    far = cup_u > spec.heel_guard_u + 1e-9
    assert np.all(keep[far] == 1.0)


def test_extra_heel_sigma_acts_inside_the_heel_cup_only(synthetic_setup):
    V, F, lat, ffd, S = synthetic_setup
    base = WrapSpec().sigma(S)
    extra = WrapSpec(sigma_heel_extra=2.0).sigma(S)
    cup = WrapSpec().in_heel_cup(S)
    assert cup.any() and (~cup).any()
    assert np.allclose(extra[~cup], base[~cup])
    assert np.allclose(extra[cup] ** 2, base[cup] ** 2 + 4.0)
    assert np.array_equal(WrapSpec(sigma_heel_extra=0.0).sigma(S), base)


@pytest.fixture(scope="module")
def foot_samples_for_relief():
    V, F = synthetic_foot()
    return sample_foot(V, F, float(V[:, 0].max()))


def test_relief_hook_is_off_by_default_and_adds_non_negative_room_to_the_target(foot_samples_for_relief):
    S = foot_samples_for_relief
    base = WrapSpec().target(S)
    assert np.array_equal(WrapSpec(relief=None).target(S), base)
    extra = np.where(S.side == SIDES.index("medial"), 1.5, 0.0)
    assert np.allclose(WrapSpec(relief=lambda S_: extra).target(S), base + extra)
    with pytest.raises(ValueError):
        WrapSpec(relief=lambda S_: -extra - 0.1).target(S)
    with pytest.raises(ValueError):
        WrapSpec(relief=lambda S_: np.zeros(3)).target(S)
