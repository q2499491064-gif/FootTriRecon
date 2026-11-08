import copy

import numpy as np
import pytest

from shoe_cavity.config import ShoeConfig
from shoe_cavity.ffd import SectionFFD, bernstein, bspline_basis, greville
from shoe_cavity.grading import grade
from shoe_cavity.last_metrics import FootTargets, LatticeGeometry, lattice_style, station_refs, style_vector


@pytest.fixture(scope="module", params=[("bspline", 11), ("bernstein", 6)], ids=["bspline11", "bernstein6"])
def ffd(request, base_lattice, cfg):
    """Both length bases: the local-support cubic B-spline with 11 planes (default) and the first-version Bernstein."""
    basis, n = request.param
    c = copy.deepcopy(cfg)
    c.ffd.length_basis, c.ffd.n_length = basis, n
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0)
    return SectionFFD(grade(f, base_lattice, c).lattice, c.ffd)


def test_bernstein_partition_and_linear_precision():
    x = np.linspace(0, 1, 11)
    for n in (3, 5):
        B = bernstein(n, x)
        assert np.allclose(B.sum(1), 1.0)
        assert np.allclose(B @ (np.arange(n + 1) / n), x)  # reproduces linear functions


def test_bspline_basis_partition_of_unity_linear_precision_and_support():
    x = np.linspace(0, 1, 201)
    for n, deg in ((6, 3), (11, 3), (11, 2), (11, 1)):
        B = bspline_basis(n, deg, x)
        assert np.allclose(B.sum(1), 1.0) and B.min() > -1e-12
        assert np.allclose(B @ greville(n, deg), x)  # control planes at the Greville abscissae reproduce linear functions
        assert B[0, 0] == 1.0 and B[-1, -1] == 1.0  # clamped: the poles are control planes
    B = bspline_basis(11, 3, x)
    k = 5  # middle plane: nonzero only inside (degree + 1) knot spans of 1/8 L
    nz = x[B[:, k] > 1e-12]
    assert nz.max() - nz.min() <= 0.5 + 1e-9
    assert bspline_basis(11, 3, np.array([0.05]))[0, 6:].max() == 0.0  # near the heel the far planes do not act


def test_layout_and_x_is_locked(ffd):
    n = ffd.n_len
    assert ffd.n_var == 7 * n - 2 == ffd.cfg.n_var  # 4n stretch + (n − 2) shift + n lift + n dome (40 for six planes)
    assert len(set(ffd.names)) == ffd.n_var
    assert ffd.nodes[..., 0].max() == 0.0 and ffd.nodes[..., 0].min() == 0.0  # x locked
    dP = ffd.delta_P(np.random.default_rng(0).uniform(-4, 4, ffd.n_var))
    assert np.abs(dP[:, :, 0]).max() == 0.0
    # sole: the bottom lattice layer (c = 0) has no vertical displacement in any variable
    assert np.abs(ffd.nodes[:, :, :, 0, 2]).max() == 0.0
    assert ffd.zone_of_variable(0) == "heel" and ffd.zone_of_variable(ffd.n_var - 1) == "toe"


def test_local_support_of_the_bspline_planes(ffd):
    """With the B-spline basis a plane moves only the sections inside its support; the Bernstein basis moves all."""
    if ffd.cfg.length_basis != "bspline":
        pytest.skip("Bernstein basis is global by construction")
    k = ffd.names.index("w_a2_c2")  # a plane near the heel/waist
    dP = ffd.delta_P(np.eye(ffd.n_var)[k] * 4.0)
    moved = np.where(np.abs(dP).max(axis=(1, 2)) > 1e-9)[0]
    x = ffd.lat.P[:, :, 0].mean(1)
    assert (x[moved].max() - x[moved].min()) / ffd.lat.length < 0.45
    far = np.where(x / ffd.lat.length > 0.5)[0]
    assert np.abs(dP[far]).max() < 1e-9


def test_poles_stay_put_and_x_is_locked_for_every_variable(ffd):
    for v in range(ffd.n_var):
        dP = ffd.delta_P(np.eye(ffd.n_var)[v] * 3.0)
        assert np.abs(dP[0]).max() < 1e-9 and np.abs(dP[-1]).max() < 1e-9 and np.abs(dP[:, :, 0]).max() == 0.0


def test_displacement_is_exactly_linear_in_the_variables(ffd):
    rng = np.random.default_rng(1)
    d1, d2 = rng.normal(size=(2, ffd.n_var))
    assert np.allclose(ffd.delta_P(2.0 * d1 - 0.5 * d2), 2.0 * ffd.delta_P(d1) - 0.5 * ffd.delta_P(d2))
    assert np.allclose(ffd.apply(d1).P, ffd.lat.P + ffd.delta_P(d1))
    assert np.allclose(ffd.delta_P(np.zeros(ffd.n_var)), 0.0)


def test_uniform_stretch_scales_every_section_about_its_midline(ffd):
    """All w equal ⇒ Δy = w(2t−1) = 2w (y − y_m)/B: y is scaled by 1 + 2w/B about the station midline."""
    d = np.zeros(ffd.n_var)
    w = 1.5
    d[[i for i, n in enumerate(ffd.names) if n.startswith("w_")]] = w
    P, P0 = ffd.apply(d).P, ffd.lat.P
    k = 1.0 + 2.0 * w / ffd.box_width
    expect = ffd.ym[:, None] + k * (P0[:, :, 1] - ffd.ym[:, None])
    assert np.abs(P[:, :, 1] - expect).max() < 1e-9
    assert np.abs(P[:, :, 2] - P0[:, :, 2]).max() == 0.0


def test_uniform_lift_scales_every_height_above_the_sole(ffd):
    d = np.zeros(ffd.n_var)
    h = 2.0
    d[[i for i, n in enumerate(ffd.names) if n.startswith("hu_")]] = h
    P, P0 = ffd.apply(d).P, ffd.lat.P
    u = np.clip((P0[:, :, 2] - ffd.zb[:, None]) / ffd.box_height, 0, 1)
    assert np.abs(P[:, :, 2] - (P0[:, :, 2] + h * u)).max() < 1e-9


def test_sole_and_style_invariants_do_not_change(ffd):
    """Extreme designs (all variables at ±d_max): the bottom profile stays put."""
    rng = np.random.default_rng(3)
    s0 = style_vector(lattice_style(ffd.lat))
    for _ in range(3):
        d = rng.choice([-1.0, 1.0], ffd.n_var) * ffd.bounds
        lat = ffd.apply(d)
        zb, _ = station_refs(lat)
        assert np.abs(zb - ffd.zb).max() < 0.02  # per-station lowest point
        s = style_vector(lattice_style(lat))
        for k, v in s0.items():
            assert s[k] == pytest.approx(v, abs=0.03), k


def test_hessian_is_symmetric_positive_definite(ffd):
    assert np.allclose(ffd.H, ffd.H.T)
    assert np.linalg.eigvalsh(ffd.H).min() > 0
    d = np.random.default_rng(4).normal(size=ffd.n_var)
    assert ffd.energy(d) == pytest.approx(0.5 * d @ ffd.H @ d)
    assert ffd.energy(2 * d) == pytest.approx(4 * ffd.energy(d))


def test_arap_term_is_blind_to_rigid_motion_but_not_to_stretching(ffd):
    P = ffd.lat.P
    shift = np.broadcast_to([0.0, 3.0, -2.0], P.shape)
    omega = np.array([0.001, -0.002, 0.003])  # infinitesimal rotation u = ω × p
    rot = np.cross(omega, P)
    assert ffd.arap_energy_of_displacement(shift) < 1e-18
    assert ffd.arap_energy_of_displacement(rot) < 1e-12
    stretch = 0.01 * P
    assert ffd.arap_energy_of_displacement(stretch) > 1e-3


def test_toe_plane_variables_are_stiffer(base_lattice):
    soft, stiff = ShoeConfig(), ShoeConfig()
    soft.ffd.toe_weight = 1.0
    stiff.ffd.toe_weight = 20.0
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0)
    lat = grade(f, base_lattice, soft).lattice
    Hs, Ht = SectionFFD(lat, soft.ffd).H, SectionFFD(lat, stiff.ffd).H
    f0 = SectionFFD(lat, soft.ffd)
    toe = f0.node_s[f0.planes] >= 0.9 - 1e-9
    assert np.all(np.diag(Ht)[toe] > np.diag(Hs)[toe] * 10)
    assert np.allclose(np.diag(Ht)[~toe], np.diag(Hs)[~toe])
