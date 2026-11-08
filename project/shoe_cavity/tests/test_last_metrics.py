import numpy as np
import pytest

from shoe_cavity.config import ShoeConfig
from shoe_cavity.ffd import SectionFFD
from shoe_cavity.last_features import last_key_quantities, last_style
from shoe_cavity.geometry import plane_section
from shoe_cavity.last_metrics import (
    REQUIRED_PLANES,
    FootPlanes,
    LatticeGeometry,
    ball_quantities,
    ball_quantities_at,
    evaluate_last,
    heel_point_height,
    lattice_style,
    paired_x,
    rear_contour,
    register_plane,
    section_metrics_at,
    style_vector,
    width_in_height_band,
)
from shoe_cavity.sections import closed_plane_metrics, largest_closed_loop, outer_loop_yz


@pytest.fixture(scope="module")
def mesh(base_lattice):
    return base_lattice.to_mesh()


def test_section_curve_has_the_requested_x_and_matches_the_mesh_section(base_lattice, mesh):
    from scipy.spatial import cKDTree

    g = LatticeGeometry(base_lattice, n_t=4000)  # dense, so the nearest-sample distance is ≈ the curve distance
    for x in (40.0, 140.0, 200.0, 260.0):
        c = g.curves([x])[0]
        assert np.allclose(c[:, 0], x, atol=1e-9)
        # every point of the mesh section (made from the same skin) lies on the curve
        assert cKDTree(c[:, 1:]).query(outer_loop_yz(*mesh, x))[0].max() < 0.1


def test_tau_of_x_round_trip(base_lattice):
    g = LatticeGeometry(base_lattice)
    xs = np.array([1.0, 30.0, 140.0, 250.0, 279.0])
    assert np.allclose(g._xspl(g.tau_of_x(xs)), xs, atol=1e-6)


def test_lattice_style_matches_mesh_style(base_lattice, mesh):
    a, b = lattice_style(base_lattice), last_style(*mesh)
    assert a.heel_rise == pytest.approx(b.heel_rise, abs=0.05)
    assert a.toe_spring == pytest.approx(b.toe_spring, abs=0.05)
    assert a.pitch_deg == pytest.approx(b.pitch_deg, abs=0.02)
    assert a.max_width == pytest.approx(b.max_width, abs=0.1)
    v = style_vector(a)
    assert 0.65 < v["ball_contact_x"] / base_lattice.length < 0.76


def test_ball_quantities_agree_with_mesh_definition(base_lattice, mesh):
    q, m = ball_quantities(base_lattice), last_key_quantities(*mesh)
    # the lattice uses continuous extremes (parabolic refinement), the mesh the extreme vertex
    assert q["ball_width"] == pytest.approx(m["ball_width"], abs=0.3)
    assert q["ball_girth"] == pytest.approx(m["ball_girth"], abs=0.3)
    assert q["ball_height"] == pytest.approx(m["ball_height"], abs=0.5)
    assert q["M5"][1] > 0 > q["M1"][1]  # left-foot last: lateral +y, medial −y


def test_section_metrics_at_matches_mesh_metrics(base_lattice, mesh):
    from shoe_cavity.sections import closed_section_metrics

    g = LatticeGeometry(base_lattice)
    x = 0.5 * base_lattice.length
    a = section_metrics_at(g, x)
    b = closed_section_metrics(outer_loop_yz(*mesh, x), x)
    assert a.girth == pytest.approx(b.girth, abs=0.2) and a.width == pytest.approx(b.width, abs=0.2)
    assert a.height == pytest.approx(b.height, abs=0.2)


def test_paired_x_modes(base_lattice):
    c = ShoeConfig()
    L = 280.0
    assert c.section_pairing == "absolute"  # spec v2.1 4.5: same position, x_last = x_foot − frame_offset (heel clearance − heel point x)
    assert paired_x(0.5, 260.0, L, c) == 0.5 * 260.0 - (5.5 - 4.75)
    c.bands.heel_point_x = 0.0  # frame version 1: the lattice origin taken as the heel point
    assert paired_x(0.5, 260.0, L, c) == 0.5 * 260.0 - 5.5
    c.bands.heel_point_x = 4.75
    c.section_pairing = "fraction"  # legacy: the same fraction of the own length
    assert paired_x(0.5, 260.0, L, c) == 0.5 * L


def test_evaluate_last_keys_and_toe_allowance(base_lattice, cfg):
    q = evaluate_last(base_lattice, 265.0, cfg)
    assert q["toe_allowance"] == pytest.approx(base_lattice.length - 265.0 + cfg.bands.frame_offset)
    assert q["toe_allowance_legacy"] == pytest.approx(base_lattice.length - 265.0 + 5.5)  # frame version 1, transition diagnostic
    assert q["toe_allowance_legacy"] - q["toe_allowance"] == pytest.approx(cfg.bands.heel_point_x)
    for k in ("ball_width", "ball_girth", "instep_girth", "heel_width"):
        assert 40 < q[k] < 300


def test_ball_quantities_are_smooth_along_a_deformation_path(base_lattice, cfg):
    """The plain extreme *vertex* jumps by a grid step on flat plateaus; the refined extreme must not."""
    ffd = SectionFFD(base_lattice, cfg.ffd)
    v = np.random.default_rng(0).uniform(-1, 1, ffd.n_var)
    vals = np.array([[ball_quantities(ffd.apply(l * v))[k] for k in ("ball_width", "ball_girth", "ball_height")] for l in np.linspace(0, 2, 21)])
    assert np.abs(np.diff(vals, 2, axis=0)).max() < 0.02


# ---- measurement in the foot's planes (part-1 spec v2.1) ---------------------------------------------------------------


def test_default_planes_and_merge_with_measured_ones():
    fp = FootPlanes.default(265.0)
    assert set(fp.planes) == set(REQUIRED_PLANES)
    assert fp.origin("ball")[0] == pytest.approx(0.725 * 265.0) and fp.origin("ig_gb")[0] == pytest.approx(0.41 * 265.0)
    n = fp.normal("ig_gb")
    assert n[1] == 0.0 and 25.0 < np.degrees(np.arcsin(abs(n[2]))) < 35.0  # plane tilted ≈ 30° from the vertical
    assert fp.normal("ball")[2] == 0.0  # the ball plane is vertical
    # a measured set lacking the vertical station planes is completed from FL, and says so; the shape-dependent planes are not
    ball = {"origin": [190.0, -50.0, 0.0], "normal": [0.1, 1.0, 0.0]}
    part = FootPlanes.from_planes(265.0, {"ball": ball, "ig_gb": fp.planes["ig_gb"]}, 100.0)
    assert part.origin("ball")[1] == -50.0 and np.isclose(np.linalg.norm(part.normal("ball")), 1.0)
    assert "vertical station planes from FL for" in part.source and set(part.planes) == set(REQUIRED_PLANES)
    with pytest.raises(ValueError, match="ig_gb"):
        FootPlanes.from_planes(265.0, {"ball": ball}, 100.0)
    assert FootPlanes.from_planes(265.0, {"ball": ball}, 100.0, require=("ball",)).planes["ig_gb"] == fp.planes["ig_gb"]
    assert FootPlanes.from_planes(265.0, fp.planes).source == "measured"


def test_register_plane_modes(cfg):
    import copy

    o, n = register_plane([100.0, -3.0, 0.0], [2.0, 0.0, 0.0], 260.0, 280.0, cfg)
    assert o[0] == pytest.approx(100.0 - cfg.bands.frame_offset) and np.allclose(n, [1.0, 0.0, 0.0])  # absolute (default)
    c2 = copy.deepcopy(cfg)
    c2.section_pairing = "fraction"
    assert register_plane([100.0, -3.0, 0.0], [1.0, 0.0, 0.0], 260.0, 280.0, c2)[0][0] == pytest.approx(100.0 * 280.0 / 260.0)


def test_width_in_height_band_is_exact_for_polygons():
    rect = np.array([[-30.0, 0.0], [30.0, 0.0], [30.0, 60.0], [-30.0, 60.0]])
    assert width_in_height_band(rect, 1.0, 25.0) == pytest.approx(60.0)
    tri = np.array([[-30.0, 0.0], [30.0, 0.0], [0.0, 60.0]])  # width at height z: 60 (1 − z/60)
    assert width_in_height_band(tri, 10.0, 20.0) == pytest.approx(50.0)
    assert width_in_height_band(tri, 1.0, 25.0) == pytest.approx(60.0 * (1 - 1 / 60.0))
    assert np.isnan(width_in_height_band(tri, 70.0, 80.0))


def test_rear_contour_and_heel_point_height(base_lattice, cfg):
    geom = LatticeGeometry(base_lattice)
    zb = float(profile_bottom(geom))
    zg, b = rear_contour(geom, zb, zb + 80.0)
    fin = np.isfinite(b)
    assert fin.mean() > 0.9 and b[fin].min() >= 0.0 and b[fin].max() <= 0.22 * base_lattice.length  # the seat lies forward of the heel curve
    assert np.all(np.diff(b[fin][:20]) < 0.0)  # the contour recedes up from the seat: the heel cup rounds backwards
    h, open_ = heel_point_height(geom, zb, 265.0)
    assert 8.0 < h < 50.0 and not open_
    # shifting the whole z axis does not move it (height above the seat)
    from shoe_cavity.last_metrics import LatticeGeometry as G

    lat2 = base_lattice.copy(base_lattice.P + np.array([0.0, 0.0, 7.0]))
    h2, _ = heel_point_height(G(lat2), zb + 7.0, 265.0)
    assert h2 == pytest.approx(h, abs=1e-6)


def profile_bottom(geom):
    from shoe_cavity.last_metrics import profile

    return profile(geom, np.linspace(0.03, 0.22, 9))[0].min()


def test_evaluate_last_in_the_foot_planes(base_lattice, mesh, cfg):
    import copy

    FL = 265.0
    fp = FootPlanes.default(FL)
    q = evaluate_last(base_lattice, fp, cfg)
    assert evaluate_last(base_lattice, FL, cfg) == q  # a float is FL → nominal planes
    b = ball_quantities_at(base_lattice, fp, cfg)
    assert b["ball_width"] == q["ball_width"] and b["ball_girth"] == q["ball_girth"] and b["ball_height"] == q["ball_height"]
    # the oblique instep girth against an independent section of the (finer) mesh in the same registered plane
    o, n = register_plane(fp.origin("ig_gb"), fp.normal("ig_gb"), FL, base_lattice.length, cfg)
    o[2] = float(LatticeGeometry(base_lattice).section(o[0])[:, 1].min())
    ref = closed_plane_metrics(largest_closed_loop(plane_section(*mesh, o, n), o, n), o, n)
    assert q["instep_girth"] == pytest.approx(ref.girth, abs=0.3)
    # in-plane (l, w) coordinates: the girth is longer than the same polygon measured with scene z in the sloping direction
    assert ref.tilt_cos < 0.95
    # insole thickness is subtracted from all heights and from the heel protrusion height
    c2 = copy.deepcopy(cfg)
    c2.insole_thickness = 3.0
    q2 = evaluate_last(base_lattice, fp, c2)
    for k in ("instep_height", "toe_thickness", "ball_height", "heel_protrusion"):
        assert q2[k] == pytest.approx(q[k] - 3.0, abs=1e-9), k
    for k in ("ball_width", "ball_girth", "instep_girth", "heel_width"):
        assert q2[k] == q[k]
    # absolute registration: a foot of different length uses the same last planes in the same absolute positions (x_foot − 5.5)
    q3 = evaluate_last(base_lattice, FootPlanes.default(FL + 10.0), cfg)
    assert q3["toe_allowance"] == pytest.approx(q["toe_allowance"] - 10.0)
    assert q3["heel_width"] != q["heel_width"]  # u = 0.16 is at a different absolute x
