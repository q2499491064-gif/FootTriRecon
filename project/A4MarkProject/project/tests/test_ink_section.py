"""Girth of bottom-open meshes with a plantar footprint (spec v2.5, 6.2a, `footprint_source = ink`; `measurement.ink_section`).

Section plane x = 0 of a prism along x (FL 250); h = z x n = +y, the footprint F is the sole contact strip -50 <= y <= 0 of the T13 prism (the arch rises from (0,0) to (50,20))."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from measurement.ink_section import (Footprint, girth_ink, open_section_points, register_footprint, remove_ground, rigid_perturbation, rim_points, wall_features)
from measurement.synthetic_foot import prism

PLANE = dict(origin=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
T13 = [(-50, 0), (0, 0), (50, 20), (50, 60), (-50, 60)]
FILL = [(-50, 0), (-50, 60), (50, 60), (50, 20), (40, 0)]


def strip(poly_yz, x0=-125.0, x1=125.0):
    k = len(poly_yz)
    V = np.array([[x, y, z] for x in (x0, x1) for y, z in poly_yz], float)
    F = []
    for i in range(k - 1):
        F += [[i, i + 1, k + i + 1], [i, k + i + 1, k + i]]
    return V, np.array(F)


def rect_footprint(y0=-50.0, y1=0.0, x0=-125.0, x1=125.0):
    return Footprint.from_polygons([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])], res=0.25, margin=60.0)


def girth(V, F, fp, tag='IG', **kw):
    sec = open_section_points(V, F, PLANE, 250.0)
    kw.setdefault('far_scope', 'arch_medial')                            # spec 6.2b: far low points go only on the medial half of IG, D, IG_GB
    return girth_ink(sec, fp, tag=tag, medial_dir=1, **kw)


def hull_per(pts):
    return float(ConvexHull(np.asarray(pts, float)).area)


def test_signed_distance_dilation_and_move():
    fp = rect_footprint()
    xy = np.array([[0.0, -25.0], [0.0, 0.0 + 4.0], [0.0, -50.0 - 10.0], [200.0, 0.0]])
    s = fp.signed_distance(xy)
    assert s[0] == pytest.approx(-25.0, abs=0.3) and s[1] == pytest.approx(4.0, abs=0.3) and s[2] == pytest.approx(10.0, abs=0.3) and s[3] > 70.0
    mv = fp.moved(np.eye(2), np.array([0.0, 3.0]))                          # query p -> p + (0, 3): the footprint appears shifted by -3 in y
    assert mv.signed_distance(np.array([[0.0, 4.0], [0.0, -4.0]]))[0] == pytest.approx(7.0, abs=0.3)
    assert mv.signed_distance(np.array([[0.0, -4.0]]))[0] == pytest.approx(-1.0, abs=0.3)


def test_t14d_closed_prism_with_its_own_footprint_is_unchanged():
    V, F = prism(T13)
    r = girth(V, F, rect_footprint())
    assert r['girth'] == pytest.approx(50 + np.hypot(50, 20) + 40 + 100 + 60, abs=0.01)             # 303.85, as the closed prism by v2.4
    assert r['n_deleted'] == 0 and not r['arch_fill_suspected']


def test_t14a_open_prism_with_footprint_equals_the_closed_one():
    """T13a (open, arch not filled; no ground segment, no arch underside) plus F_ink = {-50 <= y <= 0}: the contact segment is added, 303.85 like the closed prism."""
    V, F = prism(T13)
    r = girth(V, F[4:], rect_footprint())
    assert r['girth'] == pytest.approx(50 + np.hypot(50, 20) + 40 + 100 + 60, abs=0.01) and r['chord'] == pytest.approx(50.0, abs=0.3)


PLANE_X100 = dict(origin=np.array([100.0, 0.0, 0.0]), normal=np.array([1.0, 0.0, 0.0]))


def girth_at(V, F, fp, plane, tag='IG', **kw):
    sec = open_section_points(V, F, plane, 250.0)
    kw.setdefault('far_scope', 'arch_medial')
    return girth_ink(sec, fp, tag=tag, medial_dir=1, **kw)


def test_t14b_filled_arch_far_from_the_footprint():
    """T13b (arch filled to the floor at (40, 0), fill segment (40,0)-(50,20)) plus F_ink, as IG: the part of the fill within z_footprint = 4 mm of the floor and farther than D_adj = 15 mm from F is
    deleted, the cut end is where the segment leaves the band, (42, 4); the fill above 4 mm stays (known limit of the ink branch): 50 + |(0,0)-(42,4)| + |(42,4)-(50,20)| + 200 = 310.08
    (default `ink_close_mode = tangent`)."""
    V, F = strip(FILL)
    r = girth(V, F, rect_footprint())
    assert r['girth'] == pytest.approx(50 + np.hypot(42, 4) + np.hypot(8, 16) + 40 + 100 + 60, abs=0.01) and r['girth'] == pytest.approx(310.08, abs=0.01)
    assert r['n_deleted'] >= 1 and r['arch_fill_suspected']
    # the hybrid walk (not part of the specification) takes the rest of the fill away as well
    h = girth(V, F, rect_footprint(), fill_walk=dict(IG=20.0))
    assert h['girth'] == pytest.approx(303.85, abs=0.01) and h['fill_walk']
    with pytest.raises(ValueError):
        girth(V, F, rect_footprint(), close_mode='nearest')


def test_t14b_delete_form_drops_the_low_end_and_keeps_only_the_vertices_above_the_band():
    """Ablation `close_mode = delete`: nothing replaces the deleted low points.  The section of the strip at x = 0 has a vertex at (45, 10) (the quad's diagonal), above the band and so kept:
    50 + |(0,0)-(45,10)| + |(45,10)-(50,20)| + 200 = 307.28; the plane x = 100 meets the diagonal at (41, 2), a low point that goes as well, and what is left is the closed prism's 303.85 (the tangent
    form gives 310.08 on both planes).  A scan mesh is dense, so the vertex above the band is a few tenths of a mm from the cut end; the long edges of a simplified mesh are not."""
    V, F = strip(FILL)
    assert girth(V, F, rect_footprint(), close_mode='delete')['girth'] == pytest.approx(50 + np.hypot(45, 10) + np.hypot(5, 10) + 40 + 100 + 60, abs=0.01)
    rd = girth_at(V, F, rect_footprint(), PLANE_X100, close_mode='delete')
    assert rd['girth'] == pytest.approx(303.85, abs=0.01) and rd['n_deleted'] >= 1
    assert girth_at(V, F, rect_footprint(), PLANE_X100)['girth'] == pytest.approx(310.08, abs=0.01)


def test_t14c_the_same_section_as_bg_deletes_nothing():
    """With D_adj larger the fill is near enough to be projected (v2.4 behaviour); as BG no far low point is deleted at all: the hull closes along the floor to y = 40, 312.36."""
    V, F = strip(FILL)
    bg = girth(V, F, rect_footprint(), tag='BG')
    assert bg['girth'] == pytest.approx(60 + 100 + 40 + np.hypot(10, 20) + 90, abs=0.01) and bg['girth'] == pytest.approx(312.36, abs=0.01)
    assert bg['n_deleted'] == 0 and not bg['arch_fill_suspected']
    near = girth(V, F, rect_footprint(), d_adj=50.0)
    assert near['girth'] == pytest.approx(312.36, abs=0.01) and not near['arch_fill_suspected']


def test_low_points_next_to_the_footprint_are_projected_like_v24():
    """A flank point (y, z) = (-54, 3) is 4 mm outside F and 3 mm high: projected to (-54, 0) (D_adj = 15); with D_adj = 3 it is deleted."""
    poly = [(-50, 0), (-54, 3), (-50, 60), (50, 60), (50, 20), (0, 0)]
    V, F = strip(poly)
    r = girth(V, F, rect_footprint(), far_scope='all')
    pts = [(-54, 0), (-54, 3), (-50, 60), (50, 60), (50, 20), (0, 0)]
    assert r['girth'] == pytest.approx(hull_per(pts), abs=0.02) and r['n_projected'] >= 2
    r1 = girth(V, F, rect_footprint(), d_adj=1.0, far_scope='all')                # the plan's scope; on the lateral half 6.2b projects every low point
    assert girth(V, F, rect_footprint(), d_adj=1.0)['n_deleted'] == 0
    yc = -54 + 4.0 / 57.0                                                          # the segment (-54,3)-(-50,60) leaves the contact band at z = 4
    assert r1['n_deleted'] >= 2 and r1['girth'] == pytest.approx(hull_per([(-50, 0), (yc, 4.0), (-50, 60), (50, 60), (50, 20), (0, 0)]), abs=0.02)


def test_dilation_moves_the_contact_segment():
    V, F = prism(T13)
    g0 = girth(V, F, rect_footprint())['girth']
    g1 = girth(V, F, rect_footprint(), dilate=2.0)
    assert g1['chord'] == pytest.approx(50 + 2 * 2.0, abs=0.6) and g1['girth'] > g0 + 1.5


def test_remove_ground_drops_only_the_up_facing_floor_triangles():
    V, F = strip(FILL)
    k = len(V)
    ring = np.array([[-125, 40, 0], [125, 40, 0], [-125, 80, 0], [125, 80, 0]], float)
    Vr = np.vstack([V, ring])
    Fr = np.vstack([F, [[k, k + 1, k + 3], [k, k + 3, k + 2]]])             # up-facing ring
    assert len(remove_ground(Vr, Fr)) == len(F)
    Fd = np.vstack([F, [[k, k + 3, k + 1], [k, k + 2, k + 3]]])             # the same ring facing down (a plantar surface at the floor): kept
    assert len(remove_ground(Vr, Fd)) == len(Fd)


def test_icp_recovers_a_restep_of_1mm_and_1deg():
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ell = np.c_[110.0 * np.cos(th), 45.0 * np.sin(th) + 0.04 * 110 * np.cos(th) ** 2]
    fp0 = Footprint.from_polygons([ell])
    rng = np.random.default_rng(3)
    R, t = rigid_perturbation(rng, 1.0, 1.0, ell.mean(0))
    fp = fp0.with_transform(R, t)                                          # what the ink paper says, 1 mm / 1 deg away from the scan
    ax = np.array([1.0, 0.0])
    rim = ell + 0.0
    reg, info = register_footprint(fp, rim, ax, ell[:, 0].min(), np.ptp(ell[:, 0]), 1)
    # after the fit, the scan points should lie on the footprint boundary
    s = reg.signed_distance(ell)
    assert np.abs(s).max() < 0.35 and info['rms'] < 0.25
    assert np.abs(fp.signed_distance(ell)).max() > 0.5            # and before the fit they did not


def test_registration_allows_a_rim_that_lies_outside_the_contour():
    """The scan rim is the foot wall a little above the floor: outside the contact contour by a few mm.  The fit has a free offset c, so the rim is matched to the grown contour, not onto it."""
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ell = np.c_[110.0 * np.cos(th), 45.0 * np.sin(th) + 0.04 * 110 * np.cos(th) ** 2]
    fp0 = Footprint.from_polygons([ell])
    rim = ell * np.array([1 + 2.0 / 110, 1 + 2.0 / 45])
    rng = np.random.default_rng(5)
    cen = ell.mean(0)
    for _ in range(3):
        R, t = rigid_perturbation(rng, 1.0, 1.0, cen)
        fp = fp0.with_transform(R, t)
        reg, info = register_footprint(fp, rim, np.array([1.0, 0.0]), ell[:, 0].min(), np.ptp(ell[:, 0]), 1)
        assert np.linalg.norm(reg.R @ cen + reg.t - cen) < 0.3 and 1.0 < info['c'] < 3.0 and info['dt'] > 0.3 and info['dth'] > 0.5


def test_rim_points_of_an_open_mesh():
    V, F = strip(FILL)
    assert len(rim_points(V, F)) >= 4


def test_wall_features_see_a_fill_that_ends_on_the_floor_away_from_the_print_and_nothing_else():
    """T13b: the arch is filled down to the floor at (40, 0), 40 mm from the print: a polyline that ends on the floor far from F and climbs steeply.  T13a (open, no fill) and the same fill with the print under
    it (rectangle up to y = 45) give nothing."""
    sec = lambda V, F: open_section_points(V, F, PLANE, 250.0)
    V, F = strip(FILL)
    w = wall_features(sec(V, F), rect_footprint(), tag='IG', medial_dir=1)
    assert w['n_free_far'] == 1 and w['far_dist_max'] == pytest.approx(39.9, abs=0.5) and w['wall_rise_mm'] > 14.0 and w['wall_slope_deg'] > 60.0
    V0, F0 = prism(T13)
    w0 = wall_features(sec(V0, F0[4:]), rect_footprint(), tag='IG', medial_dir=1)
    assert w0['n_far_low'] == 0 and w0['n_free_far'] == 0 and w0['wall_rise_mm'] == 0.0
    covered = wall_features(sec(V, F), rect_footprint(y1=45.0), tag='IG', medial_dir=1)
    assert covered['n_free_far'] == 0 and covered['wall_rise_mm'] == 0.0
    assert wall_features(sec(V, F), rect_footprint(), tag='BG', medial_dir=1)['n_free_far'] == 0               # only the arch planes are looked at
    assert wall_features(sec(V, F), rect_footprint(), tag='IG', medial_dir=-1)['n_free_far'] == 0              # and only the medial half


def test_wall_features_do_not_depend_on_the_edge_length():
    """A subdivided wall has many short segments; the rise is that of the polyline, not of one segment."""
    pts = [np.array(a, float) for a in FILL]
    dense = []
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(int(np.ceil(np.linalg.norm(b - a) / 2.0)), 1)
        dense += [tuple(a + (b - a) * i / k) for i in range(k)]
    dense.append(tuple(pts[-1]))
    Vf, Ff = strip(dense)
    sec = open_section_points(Vf, Ff, PLANE, 250.0)
    w = wall_features(sec, rect_footprint(), tag='IG', medial_dir=1)
    assert w['n_free_far'] == 1 and w['wall_rise_mm'] > 14.0 and w['wall_slope_deg'] > 60.0
