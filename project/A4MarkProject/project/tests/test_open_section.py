"""Spec v2.5, section 6.2a (girth of bottom-open meshes, definitive version of 2026-10-17): tests T13, T13a-T13f (`measurement.open_section`).

The section plane is x = 0 of a prism along x (FL 250); h = z x n = +y, the inner (raised) half is y > 0, medial_dir = +1.  T13 is the closed prism with the arch rim rising from (0,0) to
(50,20) (21.8 deg); the tests set `arch_cut_mm` to its 20 mm where the specification says 'z_arch = 20'.
"""
import numpy as np
import pytest

from measurement.foot_measure import DEFAULTS, plane_section, section_metrics
from measurement.open_section import (OPEN_DEFAULTS, boundary_components, chain_segments, detect_open_bottom, section_girth_v25)
from measurement.synthetic_foot import prism

PLANE = dict(origin=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
T13 = [(-50, 0), (0, 0), (50, 20), (50, 60), (-50, 60)]
ARCH20 = dict(arch_cut_mm=dict(IG=20.0))
FILL = [(-50, 0), (-50, 60), (50, 60), (50, 20), (40, 0)]      # T13a plus the fill of the arch from (50,20) down to the floor at (40,0)


def strip(poly_yz, x0=-125.0, x1=125.0):
    """Open surface: the polyline poly_yz = [(y, z), ...] extruded along x (no end caps, nothing at the bottom)."""
    k = len(poly_yz)
    V = np.array([[x, y, z] for x in (x0, x1) for y, z in poly_yz], float)
    F = []
    for i in range(k - 1):
        F += [[i, i + 1, k + i + 1], [i, k + i + 1, k + i]]
    return V, np.array(F)


def per(pts):
    pts = np.asarray(pts, float)
    return float(sum(np.hypot(*(pts[(i + 1) % len(pts)] - pts[i])) for i in range(len(pts))))


def girth(V, F, **kw):
    return section_girth_v25(V, F, PLANE, 250.0, tag='IG', medial_dir=1, **kw)


def t13a():
    V, F = prism(T13)
    return V, F[4:]                                        # the two edges (-50,0)-(0,0) and (0,0)-(50,20) are faces 0..3: no ground segment, no arch underside


def test_t13_closed_prism_is_untouched():
    V, F = prism(T13)
    r = girth(V, F, params=ARCH20)
    ref = section_metrics(V, F, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't13')
    assert ref['girth'] == pytest.approx(50 + np.hypot(50, 20) + 40 + 100 + 60, abs=0.01)          # 303.85
    assert not r['mesh_open_bottom'] and r['girth'] == ref['girth'] and r['girth_rim'] == ref['girth']
    assert r['width'] == ref['width'] and r['height'] == ref['height'] and not r['girth_open_arch_rule']


def test_t13a_open_arch_not_filled():
    """The inner open end is 20 mm high: no points below z_arch = 20, nothing is deleted; v2.4 and v2.5 give 301.98 (1.87 below the closed prism)."""
    V, F = t13a()
    is_open, info = detect_open_bottom(V, F, 250.0, 0.0)
    assert is_open and info['n_boundary_components'] == 1
    r = girth(V, F, params=ARCH20)
    assert r['mesh_open_bottom'] and r['footprint_source'] == 'none'
    assert r['girth'] == pytest.approx(60 + 100 + 40 + np.hypot(100, 20), abs=0.01)          # 301.98
    assert r['girth_rim'] == pytest.approx(r['girth'], abs=1e-9)
    assert not r['girth_open_arch_rule'] and not r['arch_walk_capped']


def test_t13b_arch_filled_to_the_floor():
    """v2.4 closes the hull along the floor (312.36, 8.51 too large); v2.5 with z_arch = 20 deletes the fill (301.98), with z_arch = 8.9 only up to (44.45, 8.9) (307.28)."""
    V, F = strip(FILL)
    v24 = section_metrics(V, F, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't13b')['girth']
    assert v24 == pytest.approx(60 + 100 + 40 + np.hypot(10, 20) + 90, abs=0.01)                  # 312.36
    r = girth(V, F, params=ARCH20, mesh_open=True)
    assert r['girth_rim'] == pytest.approx(v24, abs=1e-9)
    assert r['girth'] == pytest.approx(60 + 100 + 40 + np.hypot(100, 20), abs=0.01)
    assert r['girth_open_arch_rule'] and not r['arch_walk_capped'] and r['arch_removed_mm'] == pytest.approx(np.hypot(10, 20), abs=0.01)
    d = girth(V, F, mesh_open=True)                                      # the constants of the definition: IG 8.9
    assert OPEN_DEFAULTS['arch_cut_mm']['IG'] == 8.9
    assert d['girth'] == pytest.approx(307.28, abs=0.01)
    assert d['girth_open_arch_rule'] and not d['arch_walk_capped']


def test_t13c_plantar_evidence():
    """The fill (y = 40...50) is not inside F = {-50 <= y <= 0}: it is deleted, F closes the section: 303.85 like the closed prism; footprint_source = plantar."""
    V, F = strip(FILL)
    fp = lambda xy: (xy[:, 1] >= -50.0) & (xy[:, 1] <= 0.0)                       # noqa: E731
    r = girth(V, F, params=ARCH20, mesh_open=True, footprint=fp)
    assert r['footprint_source'] == 'plantar'
    assert r['girth'] == pytest.approx(50 + np.hypot(50, 20) + 40 + 100 + 60, abs=0.01)           # 303.85
    # points inside F are kept: with F covering the fill (y >= 38) nothing is deleted and the floor chord of F closes the section
    from scipy.spatial import ConvexHull
    kept = girth(V, F, params=ARCH20, mesh_open=True, footprint=lambda xy: xy[:, 1] >= 38.0)
    ref = ConvexHull(np.array([(-50, 0), (-50, 60), (50, 60), (50, 20), (40, 0), (38, 0), (50, 0)], float)).area
    assert kept['girth'] == pytest.approx(float(ref), abs=0.3)


def test_t13e_walk_limit():
    """The walk along the fill stops after L_max = 10 mm at (44.47, 8.94): 307.26, arch_walk_capped (with the default 3 z_arch = 60 mm it reaches z_arch)."""
    V, F = strip(FILL)
    r = girth(V, F, params=dict(arch_cut_mm=dict(IG=20.0), walk_max_mm=10.0), mesh_open=True)
    assert r['arch_walk_capped'] and r['girth_open_arch_rule']
    assert r['girth'] == pytest.approx(307.26, abs=0.02)
    assert r['arch_removed_mm'] == pytest.approx(10.0, abs=1e-6)
    assert not girth(V, F, params=ARCH20, mesh_open=True)['arch_walk_capped']


def test_t13f_small_hole_does_not_change_the_detection():
    """A 5 mm hole in the forefoot floor: the boundary component with the largest ground area decides (the first draft took the lowest component)."""
    V, F = t13a()
    Vs = np.vstack([V, [[60.0, -20.0, -0.5], [65.0, -20.0, -0.5], [60.0, -15.0, -0.5]]])
    Fs = np.vstack([F, [[len(V), len(V) + 1, len(V) + 2]]])
    assert not detect_open_bottom(Vs, Fs, 250.0, 0.0, dict(component_pick='lowest'))[0]
    assert OPEN_DEFAULTS['component_pick'] == 'largest'
    assert detect_open_bottom(Vs, Fs, 250.0, 0.0)[0]
    r, r0 = girth(Vs, Fs, params=ARCH20), girth(V, F, params=ARCH20)
    assert r['mesh_open_bottom'] and r['girth'] == pytest.approx(r0['girth'], abs=1e-9)


def test_sigma_open_and_flag_note():
    V, F = strip(FILL)
    assert OPEN_DEFAULTS['sigma_open_mm'] == dict(IG=1.8, D=2.1, IG_GB=2.8)
    assert girth(V, F, mesh_open=True)['sigma_open'] == 1.8
    assert section_girth_v25(V, F, PLANE, 250.0, tag='BG', mesh_open=True)['sigma_open'] == 0.0
    from measurement.open_section import FLAG_NOTES
    assert 'flat feet' in FLAG_NOTES['girth_open_arch_rule']


def test_rule_scope():
    """Only IG, D, IG_GB (tags with a height), only the medial half."""
    V, F = strip(FILL)
    assert not section_girth_v25(V, F, PLANE, 250.0, tag='BG', params=ARCH20, mesh_open=True)['girth_open_arch_rule']
    assert not section_girth_v25(V, F, PLANE, 250.0, params=ARCH20, mesh_open=True)['girth_open_arch_rule']
    d = section_girth_v25(V, F, PLANE, 250.0, tag='D', params=dict(arch_cut_mm=dict(D=20.0)), mesh_open=True)
    assert d['girth_open_arch_rule']
    # sides swapped: the open end at y = 40 is lateral now and is left alone; the end at y = -50 (a vertical wall of 60 mm) is medial
    s = section_girth_v25(V, F, PLANE, 250.0, tag='IG', params=ARCH20, mesh_open=True, medial_dir=-1)
    assert s['girth_open_arch_rule'] and s['arch_removed_mm'] == pytest.approx(20.0, abs=0.01)


def test_rounded_flank_to_the_floor_like_the_multiview_meshes():
    """A fillet (neither vertical nor short) is walked up to z_arch like any other flank; the lateral side is not touched."""
    flank = [(50, 60), (56, 30), (54, 12), (50, 3), (44, 0)]
    V, F = strip([(-50, 0), (-50, 60)] + flank)
    r = girth(V, F, mesh_open=True)
    t = (8.9 - 3) / (12 - 3)
    kept = np.array([(-50, 0), (-50, 60), (50, 60), (56, 30), (54, 12), (50 + 4 * t, 8.9)], float)
    from scipy.spatial import ConvexHull
    assert r['girth'] == pytest.approx(float(ConvexHull(kept).area), abs=0.05)
    assert r['girth_rim'] > r['girth'] + 3 and r['girth_open_arch_rule'] and not r['arch_walk_capped']


def test_boundary_components_and_chain():
    V, F = prism(T13)
    assert boundary_components(V, F) == []
    V, F = strip(T13)
    assert len(boundary_components(V, F)) == 1
    ch = chain_segments(plane_section(V, F, np.zeros(3), np.array([1.0, 0, 0])))
    assert len(ch) == 1 and not ch[0]['closed'] and len(ch[0]['points']) >= len(T13)      # the triangle diagonals add mid points
