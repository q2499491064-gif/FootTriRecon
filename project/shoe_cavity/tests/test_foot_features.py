import numpy as np
import pytest

from helpers import box, half_ellipse_girth, half_ellipsoid, prism
from shoe_cavity.foot_dev import SyntheticFootParams, add_shank, infer_footedness, random_pose, synthetic_foot
from shoe_cavity.foot_features import GRID_STATIONS_PCT, SPEC_STATIONS_PCT, canonicalize, extract_features, station_u
from shoe_cavity.foot_measure import (
    DEFAULT_PARAMS,
    SPEC_VERSION,
    _initial_axis,
    measure_foot,
    measurement_points,
    resample_points,
    with_params,
)
from shoe_cavity.meshio import subdivide
from shoe_cavity.sections import foot_plane_metrics


@pytest.fixture(scope="module")
def foot():
    return synthetic_foot()


def given(V, F, **kw):
    return extract_features(V, F, axis="given", **kw)


def test_spec_version_is_v24():
    assert SPEC_VERSION == "spec-v2.4" and extract_features(*synthetic_foot()).version == "spec-v2.4"


def test_T1_box():
    V, F = box(250, 100, 60)
    f = given(V, F)
    assert f.FL == pytest.approx(250)
    assert f.FBmax == pytest.approx(100)
    assert f.IG == pytest.approx(320, abs=1e-6)
    assert f.IH == pytest.approx(60)
    s = f.sections[50.0]
    assert (s.width, s.height, s.girth) == pytest.approx((100, 60, 320))
    assert f.TH == pytest.approx(60) and f.BH == pytest.approx(60)


@pytest.mark.parametrize("closed", [True, False])
def test_T2_T3_half_ellipsoid_closed_and_open(closed):
    V, F = half_ellipsoid(closed=closed)
    f = given(V, F)
    assert f.FL == pytest.approx(260, abs=1e-6)
    assert f.FBmax == pytest.approx(100, abs=1e-6)
    ref = half_ellipse_girth(50.0, 60.0)
    assert f.IG == pytest.approx(ref, abs=0.3)  # open and closed bodies give the same girth
    assert f.IH == pytest.approx(60.0, abs=1e-6)
    # top curvature radius of the semi-ellipse (b=50 along y, c=60): b²/c
    assert f.sections[50.0].R_top == pytest.approx(50.0**2 / 60.0, rel=0.1)


def test_toeless_shape_takes_the_second_toe_from_the_window_and_fl_along_the_reported_axis():
    """Spec T2 (v2.4): without toes the second toe comes from the anatomical window; FL is the ellipsoid's extent along the
    reported axis."""
    V, F = half_ellipsoid()
    ms = measure_foot(V, F, "left")
    assert "toe2_window" in ms.flags and not {"toe2_fallback", "toe2_from_skyline"} & set(ms.flags)
    d = np.array([np.cos(np.radians(ms.axis_deg)), np.sin(np.radians(ms.axis_deg))])
    assert ms.values["FL"] == pytest.approx(2 * np.sqrt(130**2 * d[0] ** 2 + 50**2 * d[1] ** 2), abs=0.3)


def test_synthetic_foot_matches_its_parameters(foot):
    V, F = foot
    f = given(V, F)
    assert f.FL == pytest.approx(265.0, abs=1e-6)
    assert f.FW == pytest.approx(100.0, abs=0.3)
    assert f.BW == pytest.approx(f.FW - 1.0, abs=1.5) and f.BW <= f.FW  # station points lie inside the caliper extremes
    assert f.IH == pytest.approx(72.0, abs=0.1)
    assert f.HW == pytest.approx(66.0, abs=0.3)
    assert 0.65 < f.AL / f.FL < 0.78  # caliper M1 near 72 % FL
    assert f.landmarks["M1"][1] < 0 < f.landmarks["M5"][1]  # medial −y, lateral +y (left foot)
    assert set(f.flags) <= {"toe2_window", "toe2_window_edge", "heel_no_concavity", "hph_band_open"}  # no toes (window rule), no Achilles dent
    assert f.landmarks["M1"][0] > f.landmarks["M5"][0]
    # the GB instep girth is the oblique section: shorter than the vertical u = 0.5 hull, longer than the ball girth by little
    assert 0.9 * f.IG < f.IG_GB < 1.01 * f.IG and abs(f.BG - f.IG_GB) < 25
    assert 15.0 < f.TH < f.BH < 60.0 and 10.0 < f.HPH < 35.0


def test_planes_are_returned_for_the_last(foot):
    f = given(*foot)
    for name in ("m1_station", "m5_station", "ball", "ig_gb", "50", "heel", "th", "tarsal"):
        assert name in f.planes, name
    n = np.array(f.planes["ig_gb"]["normal"])
    assert np.linalg.norm(n) == pytest.approx(1.0) and n[1] == pytest.approx(0.0, abs=1e-12)
    tilt = np.degrees(np.arcsin(abs(n[2])))  # tilt of the plane from the vertical ≈ 30° (dx = 0.143 FL over a height ≈ 0.23 FL)
    assert 20.0 < tilt < 40.0
    d = np.array(f.landmarks["tarsal_top"]) - np.array(f.planes["ig_gb"]["origin"])
    assert tilt == pytest.approx(np.degrees(np.arctan2(d[0], d[2])), abs=1e-6)  # plane runs through the tarsal point
    o = np.array(f.planes["ig_gb"]["origin"])
    assert o[0] == pytest.approx(0.41 * f.FL) and o[2] == 0.0
    assert np.array(f.planes["ball"]["normal"])[2] == 0.0  # vertical plane through the two station points
    assert f.landmarks["tarsal_top"][0] == pytest.approx(0.553 * f.FL)


def test_station_definitions():
    assert station_u(0) == 0.02 and station_u(100) == 0.98 and station_u(20) == 0.20 and station_u(65) == 0.65
    assert set(SPEC_STATIONS_PCT) <= set(GRID_STATIONS_PCT)


def test_sections_are_sane(foot):
    f = given(*foot)
    a = f.section_arrays()
    assert len(a["pct"]) == 21 and np.all(np.diff(a["x"]) > 0)
    assert np.all(a["width"] > 0) and np.all(a["girth"] > a["width"])
    assert np.all(a["girth"] >= a["width"] + a["height"])


@pytest.mark.parametrize("mirror", [False, True])
def test_pose_and_mirror_invariance(foot, mirror):
    V, F = foot
    rng = np.random.default_rng(3)
    ref = extract_features(*canonicalize(V, F, "left")[:2]).key_dict()
    W, G = random_pose(V, F, rng, mirror=mirror)
    Vc, Fc, frame, info = canonicalize(W, G, "right" if mirror else "left")
    got = extract_features(Vc, Fc).key_dict()
    for k in ref:
        assert got[k] == pytest.approx(ref[k], abs=0.05), k
    direct = extract_features(W, G, footedness="right" if mirror else "left").key_dict()  # any pose works
    for k in ref:
        assert direct[k] == pytest.approx(ref[k], abs=0.01), k
    assert np.allclose(frame.invert(frame.apply(W)), W)
    assert frame.mirrored == mirror


def test_shank_is_excluded(foot):
    V, F = foot
    ref = given(V, F)
    Vs, Fs = add_shank(V, F)
    f = given(Vs, Fs)
    for k, v in ref.key_dict().items():
        assert f.key_dict()[k] == pytest.approx(v, abs=1e-6), k
    assert any("leg_component_removed" in s for s in f.flags) or any("leg_component_removed" in s.flags for s in f.sections.values())


def test_subdivision_stability(foot):
    V, F = foot
    f0 = given(V, F)
    V2, F2 = subdivide(V, F, 3.0)
    f1 = given(V2, F2)
    assert abs(f1.FL - f0.FL) < 0.05 and abs(f1.FW - f0.FW) < 0.05
    # the 1 mm point set is re-sampled on the finer mesh: girths through the station points move by a few tenths of a mm
    # (the part-1 prototype shows 0.2–0.4 mm for the same change); heights and the width do not
    for k in ("BG", "BW", "IG", "IG_GB"):
        assert abs(f1.key_dict()[k] - f0.key_dict()[k]) < 0.8, k
    for k in ("IH", "HW"):
        assert abs(f1.key_dict()[k] - f0.key_dict()[k]) < 0.3, k
    for k in ("TH", "BH"):
        assert abs(getattr(f1, k) - getattr(f0, k)) < 0.3, k
    assert abs(f1.HPH - f0.HPH) < 0.6


def test_band_parameters_stability(foot):
    """Section positions moved by ±1 % of FL change the girths smoothly (no jumps)."""
    g = given(*foot).section_arrays()["girth"]
    assert np.abs(np.diff(g)[2:-2]).max() < 40.0


def test_infer_footedness_returns_valid_label(foot):
    Vc, _, _, _ = canonicalize(*foot, "left")
    lab, conf = infer_footedness(Vc)
    assert lab in ("left", "right") and 0.0 <= conf <= 1.0


# ---- part-1 spec cases T6, T9-T11 and the vertical-translation rule (8.2) ------------------------------------------


def test_T6_sunk_mesh_floor_offset_and_sizes(foot):
    V, F = half_ellipsoid()
    base = measure_foot(V, F, "left")
    low = measure_foot(V - [0, 0, 5.0], F, "left")
    assert low.qc["floor_offset"] == pytest.approx(-5.0, abs=0.05) and low.qc["max_penetration"] == pytest.approx(5.0)
    assert abs(low.values["FL"] - base.values["FL"]) < 0.01 and abs(low.values["FW"] - base.values["FW"]) < 0.01
    assert base.values["IH"] - low.values["IH"] == pytest.approx(5.0, abs=0.05)  # the sunk part is cut off by the floor
    up = measure_foot(V + [0, 0, 2.0], F, "left")  # lifting moves neither FL nor FW (spec 8.2)
    assert abs(up.values["FL"] - base.values["FL"]) < 0.01 and abs(up.values["FW"] - base.values["FW"]) < 0.01


def test_T9_resampling_keeps_vertices_and_has_no_gap_larger_than_h():
    V, F = box(250, 100, 60, max_edge=60.0)
    P = resample_points(V, F, 1.0)
    assert all((np.abs(P - v).sum(axis=1) < 1e-9).any() for v in V)
    rng = np.random.default_rng(0)
    tri = V[F[rng.integers(0, len(F), 300)]]
    q = np.einsum("nk,nkd->nd", rng.dirichlet(np.ones(3), 300), tri)
    gap = max(np.linalg.norm(P - qq, axis=1).min() for qq in q)
    assert gap <= 1.0


def test_T10_oblique_box_girth_uses_in_plane_coordinates():
    V, F = box(250, 100, 60)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    sec = foot_plane_metrics(V, F, np.zeros(3), np.array([c, 0.0, -s]), 250.0)
    assert sec.girth == pytest.approx(2 * (100 + 60 / c), abs=0.01) and sec.height == pytest.approx(60.0)
    assert sec.tilt_cos == pytest.approx(c)


def test_T11_taut_tape_bridges_a_raised_arch():
    V, F = prism([(-50, 0), (0, 0), (50, 15), (50, 60), (-50, 60)])
    sec = foot_plane_metrics(V, F, np.array([125.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 250.0)
    assert sec.girth == pytest.approx(50 + np.hypot(50, 15) + 45 + 100 + 60, abs=0.01)  # the all-points projection rule would give 320


def test_heel_point_height_is_the_middle_of_the_two_millimetre_band():
    V, F = half_ellipsoid()  # rear contour x(z) = a (1 − √(1 − z²/c²)): within 2 mm of x = 0 up to z ≈ 10.5 mm
    ms = measure_foot(V, F, "left", axis="given")
    assert ms.values["HPH"] == pytest.approx(5.5, abs=0.8)
    assert ms.qc["HPH_argmax"] < 1.0  # the extreme point itself sits at the floor (ill-conditioned height, diagnostic only)


def test_mirror_invariance_of_all_values(foot):
    V, F = foot
    a = measure_foot(V, F, "left")
    b = measure_foot(V * [1.0, -1.0, 1.0], F[:, ::-1], "right")
    for k, v in a.values.items():
        assert b.values[k] == pytest.approx(v, abs=0.01), k


def test_translation_along_z_changes_heights_and_girths_not_lengths(foot):
    V, F = foot
    V = V + [0, 0, 3.0]  # floating 3 mm: the measurement point set loses nothing, sizes follow the part-1 transfer rule
    f0, f1 = extract_features(*foot), extract_features(V, F)
    assert abs(f1.FL - f0.FL) < 0.01 and abs(f1.FW - f0.FW) < 0.01 and abs(f1.BW - f0.BW) < 0.01
    assert f1.IH - f0.IH == pytest.approx(3.0, abs=0.05)
    assert f1.qc["floor_offset"] == pytest.approx(3.0, abs=0.3)


def test_parameter_variants_keep_fl_and_fw():
    """Spec 8.6 style: search parameters moved by ±20 % leave FL and FW within 0.3 mm (synthetic foot, given axis)."""
    V, F = synthetic_foot()
    ref = given(V, F)
    for kw in (dict(z_cap_frac=0.32), dict(z_cap_frac=0.48), dict(heel_zmax_frac=0.24), dict(heel_zmax_frac=0.36), dict(sky_depth=12.0), dict(sky_depth=18.0)):
        f = extract_features(V, F, axis="given", params=with_params(**kw))
        assert abs(f.FL - ref.FL) <= 0.3 and abs(f.FW - ref.FW) <= 0.3, kw


# ---- spec v2.2 additions ----------------------------------------------------------------------------------------------


def test_T12_zone_rule_is_a_comparison_option_only():
    """Prism of T11 with the zone option: forefoot sections (u ≥ 0.60) project every point, mid-foot bridges the arch."""
    V, F = prism([(-50, 0), (0, 0), (50, 15), (50, 60), (-50, 60)])
    o, n, FL = np.array([125.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 250.0
    zone = (0.25, 0.60)
    assert foot_plane_metrics(V, F, o, n, FL, zone=zone).girth == pytest.approx(307.20, abs=0.01)  # u = 0.5: mid-foot
    fore = foot_plane_metrics(V, F, np.array([200.0, 0.0, 0.0]), n, FL, zone=zone)  # u = 0.8: load-bearing
    assert fore.girth == pytest.approx(320.0, abs=0.01)
    # off by default: the forefoot section bridges too; project_all (BG_allproj) is the v2 rule
    assert foot_plane_metrics(V, F, np.array([200.0, 0.0, 0.0]), n, FL).girth == pytest.approx(307.20, abs=0.01)
    assert foot_plane_metrics(V, F, o, n, FL, project_all=True).girth == pytest.approx(320.0, abs=0.01)
    assert DEFAULT_PARAMS.floor_zones is None


def test_bg_allproj_is_the_upper_bound_of_bg(foot):
    f = given(*foot)
    assert np.isfinite(f.BG_allproj) and f.BG_allproj >= f.BG - 1e-9
    assert f.diagnostics() == {"BG_allproj": f.BG_allproj}
    zoned = given(*foot, params=with_params(floor_zones=(0.25, 0.60)))  # comparison option: BG with the zone rule = all projected
    assert zoned.BG == pytest.approx(zoned.BG_allproj, abs=1e-6) and zoned.floor_zone == {"u_lo": 0.25, "u_hi": 0.60}
    assert f.floor_zone is None and zoned.IG == pytest.approx(f.IG, abs=1e-6)  # mid-foot sections are not affected


def test_section_entirely_below_the_floor_is_empty():
    V, F = box(250, 100, 60)
    sunk = V.copy()
    sunk[:, 2] -= 80.0
    sunk[:, 2] = np.clip(sunk[:, 2], 0.0, None)  # what measure_foot passes on: z < 0 clipped to the floor
    assert foot_plane_metrics(sunk, F, np.array([125.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 250.0) is None


def test_initial_orientation_follows_the_height_not_the_width():
    """A foot whose rear is wider than its front: the width rule alone would call the rear the forefoot, the ankle end
    (higher) decides (spec 2.1, v2.2)."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 250.0, 6000)
    half_w = 40.0 - 10.0 * x / 250.0  # wider at the rear
    y = rng.uniform(-1.0, 1.0, x.size) * half_w
    z = 3.0 + 35.0 * (1.0 - x / 250.0) * rng.uniform(0.2, 1.0, x.size)  # high at the rear
    P = np.c_[x, y, z]
    hz = P[:, 2] - np.percentile(P[:, 2], 0.5)
    for rot in (0.0, np.pi, 1.1):  # any pose of the same foot gives the same toe direction in its own frame
        R = np.array([[np.cos(rot), -np.sin(rot), 0.0], [np.sin(rot), np.cos(rot), 0.0], [0.0, 0.0, 1.0]])
        ax = _initial_axis(P @ R.T, hz, DEFAULT_PARAMS)
        assert ax @ (R[:2, :2] @ np.array([1.0, 0.0])) > 0.99, rot


def _join(*meshes):
    V = np.vstack([m[0] for m in meshes])
    off = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
    return V, np.vstack([m[1] + o for m, o in zip(meshes, off)])


def test_fragments_and_floating_components_are_dropped(foot):
    V, F = foot
    ref = measure_foot(V, F, "left", axis="given")
    stray = box(8, 8, 8, max_edge=4.0)  # scan noise in front of the toes (area ≈ 0.5 % of the foot)
    stray = (stray[0] + [330.0, 0.0, 0.0], stray[1])
    leg = box(90, 90, 120)  # a trouser leg: big enough, but it floats far above the foot
    leg = (leg[0] + [-150.0, -45.0, 150.0], leg[1])
    W, G = _join((V, F), stray, leg)
    ms = measure_foot(W, G, "left", axis="given")
    assert "fragment_removed" in ms.flags and ms.qc["n_fragments"] == 2
    for k in ("FL", "FW", "BW", "BG", "IG_GB", "IH", "HW"):
        assert ms.values[k] == pytest.approx(ref.values[k], abs=1e-6), k
    assert "fragment_removed" not in ref.flags and ref.qc["n_fragments"] == 0


def test_second_toe_window_lies_044_fw_lateral_of_the_medial_caliper_point(foot):
    ms = measure_foot(*foot, "left", axis="given")  # the synthetic foot has no toes → level 2, the anatomical window
    assert "toe2_window" in ms.flags and ms.qc["toe2_method"] == "window"
    assert (DEFAULT_PARAMS.toe2_r, DEFAULT_PARAMS.toe2_halfwidth) == (0.44, 0.05)
    m1_m, toe2_m = -ms.landmarks["M1"][1], -ms.landmarks["toe2"][1]  # medial coordinate
    r = (m1_m - toe2_m) / ms.values["FW"]
    assert 0.39 - 1e-9 <= r <= 0.49 + 1e-9 and r == pytest.approx(ms.qc["toe2_r"], abs=1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# spec v2.4: second toe in two levels, the skyline as a diagnostic, HPH undefined for an open band, sections' cap from max(z_c, 0)
# ---------------------------------------------------------------------------------------------------------------------


def _front(m, tips, base=200.0, slope=2.0):
    """Anterior profile s(m): ``base`` with a tent (apex h, flanks ``slope`` mm per mm) at every (m0, h)."""
    s = np.full_like(m, base)
    for m0, h in tips:
        s = np.maximum(s, h - slope * np.abs(m - m0))
    return s


def test_toe2_window_picks_the_frontmost_point_and_flags_split_and_edge():
    from shoe_cavity.foot_measure import _toe2_window

    p = DEFAULT_PARAMS
    m = np.arange(-40.0, 60.0, 0.25)
    base = np.ones(len(m), bool)
    # M1 at m = 50, FW = 100 → the window is m ∈ [1, 11] (0.44 ± 0.05 of FW lateral of M1)
    s = _front(m, [(50.0, 260.0), (3.0, 250.0), (9.0, 250.4)], slope=3.0)
    i, edge, split = _toe2_window(s, m, base, 50.0, 100.0, p)
    assert m[i] == pytest.approx(9.0) and not edge and split  # two tips whose fronts differ by 0.4 mm < 1 mm: not unique
    s = _front(m, [(50.0, 260.0), (3.0, 250.0), (9.0, 253.0)], slope=3.0)
    i, edge, split = _toe2_window(s, m, base, 50.0, 100.0, p)
    assert m[i] == pytest.approx(9.0) and not split  # 3 mm apart: the foremost is unambiguous
    i, edge, split = _toe2_window(_front(m, [(50.0, 260.0), (1.25, 251.0)], slope=3.0), m, base, 50.0, 100.0, p)
    assert edge and m[i] < 1.5  # the frontmost point sits on the window bound (|m − 1| < 0.5 mm): the tip may lie outside
    # the hallux (m > 11) and the third toe (m < 1) are outside: they cannot be taken for the second toe
    i, *_ = _toe2_window(_front(m, [(50.0, 280.0), (-10.0, 280.0), (6.0, 240.0), (13.0, 280.0)], slope=20.0), m, base, 50.0, 100.0, p)
    assert m[i] == pytest.approx(6.0)
    assert _toe2_window(_front(m, []), m, base, 500.0, 100.0, p) == (None, True, False)  # empty window: undefined


def test_toe2_skyline_is_the_second_toe_from_the_medial_side():
    from shoe_cavity.foot_measure import _toe2_skyline

    p = DEFAULT_PARAMS
    m = np.arange(-30.0, 50.0, 0.5)
    z = np.full_like(m, 10.0)
    for m0, h in ((-20.0, 20.0), (0.0, 26.0), (20.0, 30.0), (40.0, 33.0)):  # four toes, dorsal dips ≥ 2 mm between them
        z = np.maximum(z, h - 0.8 * np.abs(m - m0))
    s_toe = 240.0 + np.max([10.0 - 0.5 * np.abs(m - c) for c in (-20.0, 0.0, 20.0, 40.0)], axis=0)  # one front point per column, tip per toe
    j = _toe2_skyline(m, z, m, s_toe, p)
    assert j is not None and m[j] == pytest.approx(20.0)  # the second from the medial (+m) end: the toe at 40 is the hallux
    assert _toe2_skyline(m[:4], z[:4], m, s_toe, p) is None  # too few points


def test_open_heel_band_makes_hph_undefined_but_reports_the_extreme_height():
    V, F = box(250, 100, 60)  # a straight rear wall: no identifiable heel prominence
    f = given(V, F)
    assert "hph_band_open" in f.flags and np.isnan(f.HPH) and "HPH" not in f.height_dict()
    assert np.isfinite(f.qc["HPH_argmax"])  # the extreme point's height stays as a diagnostic


def test_section_cap_refers_to_max_zc_0_so_a_sunk_foot_keeps_its_dorsum():
    V, F = box(250, 100, 90)  # 90 mm high, cap 0.4·250 = 100 mm above max(z_c, 0)
    o, n = np.array([125.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    sunk = foot_plane_metrics(V, F, o, n, 250.0, z_c=-30.0)  # a fit sunk 30 mm: z_c − cap would cut the section at 70 mm
    assert sunk.height == pytest.approx(90.0, abs=1e-6)
    floating = foot_plane_metrics(V, F, o, n, 250.0, z_c=5.0)  # a floating mesh keeps the contact reference: cut at 105 mm
    assert floating.height == pytest.approx(90.0, abs=1e-6)
    tall = foot_plane_metrics(box(250, 100, 160)[0], box(250, 100, 160)[1], o, n, 250.0, z_c=-30.0)
    assert tall.height == pytest.approx(100.0, abs=1e-6)  # ... and the cap itself is max(z_c, 0) + 0.4·FL


def test_plane_section_drops_segments_above_the_cap_before_chaining():
    from shoe_cavity.geometry import plane_section

    V, F = _join(box(250, 100, 60), (box(90, 90, 40)[0] + [80.0, -45.0, 150.0], box(90, 90, 40)[1]))  # a floating stump above the box
    o, n = np.array([125.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    assert len(plane_section(V, F, o, n)) == 2  # box section + stump section
    assert len(plane_section(V, F, o, n, z_max=100.0)) == 1  # the stump lies wholly above the cap: it is not a component
    assert plane_section(V, F, o, n, z_max=-1.0) == []


def test_skyline_is_a_diagnostic_only(foot):
    ms = measure_foot(*foot, "left", axis="given")
    assert ms.qc["toe2_sky_runs"] == 0 and np.isnan(ms.qc["toe2_skyline_dm"])  # the smooth tip has no toe dips
    assert "toe2_skyline_disagrees" not in ms.flags
    far = with_params(sky_depth=40.0, sky_agree_mm=0.0)  # the diagnostic's own constants cannot move any value
    ref, alt = measure_foot(*foot, "left", axis="given"), measure_foot(*foot, "left", far, axis="given")
    assert all(alt.values[k] == pytest.approx(ref.values[k], abs=1e-9) for k in ("FL", "FW", "BG", "IG_GB", "HW"))
