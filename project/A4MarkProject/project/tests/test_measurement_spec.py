"""Size-algorithm spec-v2.5 checks that need no scan data (spec sections 8 and 9).

Analytic shapes (T1-T6, T9-T12) plus a synthetic foot with toes, arch and leg (`measurement.synthetic_foot`):
rigid / mirror / vertical-shift / open-vs-closed-sole / subdivision / re-mesh invariance, parameter stability, the leg
cylinder (T5), an Achilles bulge behind the heel, the axis-oscillation path and the foot shapes listed after T9 in the spec
(Greek foot, touching toes, floating open scan, stray points below the sole, hallux wider than the metatarsal head).
Real-scan stability and accuracy are measured by scripts/run_c3_eval.py, not here.
"""
import numpy as np
import pytest

pytest.importorskip('skimage')

from measurement import foot_measure  # noqa: E402
from measurement.evaluation import CONSTANT_SENSITIVITY, KEYS, STABILITY_VARIANTS, infer_footedness  # noqa: E402
from measurement.foot_measure import (DEFAULTS, contact_height, heel_point_height_on, measure_foot, measurement_points,  # noqa: E402
                                      resample_points, section_metrics, section_on_plane)
from measurement.synthetic_foot import (TOES, TOES_TOUCHING, box, cylinder, ellipse_arc_half, half_ellipsoid, make_foot,  # noqa: E402
                                        mirror_y, prism, rigid, subdivide)

SIZE_KEYS = [k for k in KEYS if k != 'AL']      # AL is diagnostic only (spec 5)


def maxdiff(a, b, keys=SIZE_KEYS):
    return max(abs(a[k] - b[k]) for k in keys)


@pytest.fixture(scope='module')
def foot():
    V, F = make_foot(1.0, closed=True)
    return V, F, measure_foot(V, F, footedness='left')


def with_spikes(V, F, depth=10.0, n=12):
    """Add tiny triangles `depth` mm below the sole: stray points that a lowest-vertex floor estimate would follow."""
    rng = np.random.default_rng(0)
    xy = rng.uniform([20, -25], [200, 25], (n, 2))
    Vs, Fs = [V], [F]
    k = len(V)
    for x, y in xy:
        Vs.append(np.array([[x, y, -depth], [x + 0.4, y, -depth], [x, y + 0.4, -depth]]))
        Fs.append(np.array([[k, k + 1, k + 2]]))
        k += 3
    return np.vstack(Vs), np.vstack(Fs)


# ---------------------------------------------------------------- analytic cases T1-T6, T9

def test_t1_box_section():
    V, F = box(250, 100, 60)
    sec = section_metrics(V, F, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't1')
    assert sec['girth'] == pytest.approx(320.0, abs=0.01)
    assert sec['height'] == pytest.approx(60.0, abs=0.01)


@pytest.mark.parametrize('closed', [True, False])
def test_t2_t3_half_ellipsoid_section_closed_and_open(closed):
    V, F = half_ellipsoid(130, 50, 60, closed=closed)
    sec = section_metrics(V, F, np.zeros(3), np.array([1.0, 0, 0]), 260, DEFAULTS, [], 't2')
    assert sec['girth'] == pytest.approx(ellipse_arc_half(50, 60) + 100, abs=1.0)


def test_t2_t4_t6_half_ellipsoid_measurement():
    """A toe-less shape has no second toe: the axis comes from the anatomical window (v2.4) and is arbitrary, so FL must equal the
    ellipsoid's extent along the axis the algorithm reports (spec 9, T2)."""
    V, F = half_ellipsoid(130, 50, 60)
    base = measure_foot(V, F, footedness='left')
    dx, dy = base['axis']['direction']
    assert base['FL'] == pytest.approx(2 * np.sqrt(130 ** 2 * dx ** 2 + 50 ** 2 * dy ** 2), abs=0.3)
    assert base['qc']['toe2_method'] == 'window' and 'toe2_window' in base['qc']['flags']
    assert maxdiff(base, measure_foot(rigid(V, 37.0, (50, -20, 0)), F, footedness='left')) < 0.01     # T4
    # T6: sunk 5 mm into the scene floor. Bands follow the plantar contact, so FL and FW do not move; heights are against z = 0
    low = measure_foot(V - np.array([0, 0, 5.0]), F, footedness='left')
    assert low['qc']['floor_offset'] == pytest.approx(-5.0, abs=0.05)
    assert low['qc']['max_penetration'] == pytest.approx(5.0, abs=1e-6)
    assert maxdiff(base, low, ['FL', 'FW']) < 0.01
    assert base['IH'] - low['IH'] == pytest.approx(5.0, abs=0.05)
    # spec 8.2: lifting the mesh moves neither FL nor FW
    for dz in (2.0, 20.0):
        assert maxdiff(base, measure_foot(V + np.array([0, 0, dz]), F, footedness='left'), ['FL', 'FW']) < 0.01


def test_t5_leg_cylinder_above_heel_is_ignored_and_flagged():
    Ve, Fe = half_ellipsoid(130, 50, 60)
    ref = measure_foot(Ve, Fe, footedness='left')
    Vc, Fc = cylinder(25.0, 80.0, 200.0, (-140.0, 0.0))
    leg = measure_foot(np.vstack([Ve, Vc]), np.vstack([Fe, Fc + len(Ve)]), footedness='left')
    assert abs(leg['FL'] - ref['FL']) < 0.1
    assert any(f.startswith('leg_component_removed') for f in leg['qc']['flags'])


def test_t10_oblique_section_uses_in_plane_coordinates():
    """Box 250 x 100 x 60 cut by the plane through the floor line x = 0, tilted 30 deg forward: girth 2 (100 + 60 / cos 30)."""
    V, F = box(250, 100, 60)
    c30, s30 = np.cos(np.radians(30)), np.sin(np.radians(30))
    sec = section_metrics(V, F, np.zeros(3), np.array([c30, 0.0, -s30]), 250, DEFAULTS, [], 't10')
    assert sec['girth'] == pytest.approx(2 * (100 + 60 / c30), abs=0.01)       # 338.56
    assert sec['height'] == pytest.approx(60.0, abs=0.01)


def test_t11_taut_tape_bridges_a_raised_arch():
    """Prism whose outer half rests on the floor and whose inner half is lifted to 15 mm: only contact points are projected
    onto the floor, so the tape runs from the outer contact edge diagonally to the arch rim (307.20; the v2 rule gave 320)."""
    V, F = prism([(-50, 0), (0, 0), (50, 15), (50, 60), (-50, 60)])
    sec = section_metrics(V, F, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't11')
    assert sec['girth'] == pytest.approx(50 + np.hypot(50, 15) + 45 + 100 + 60, abs=0.01)


def test_t12_girth_floor_rule_by_zone():
    """The section of T11 counted as midfoot bridges the raised inner half; counted as forefoot (load-bearing zone, spec draft
    v2.2) every point is projected onto the floor (320). floor_zones is off by default, i.e. every station follows the T11 rule."""
    V, F = prism([(-50, 0), (0, 0), (50, 15), (50, 60), (-50, 60)])
    n = np.array([1.0, 0, 0])
    mid = (np.array([1.0, 0.0]), -125.0, 250.0, 0.25, 0.60)      # (axis, s0, FL, u_lo, u_hi): the plane sits at u = 0.5
    fore = (np.array([1.0, 0.0]), -200.0, 250.0, 0.25, 0.60)     # ... at u = 0.8
    assert section_metrics(V, F, np.zeros(3), n, 250, DEFAULTS, [], 't12', load_zone=mid)['girth'] == pytest.approx(
        50 + np.hypot(50, 15) + 45 + 100 + 60, abs=0.01)
    assert section_metrics(V, F, np.zeros(3), n, 250, DEFAULTS, [], 't12', load_zone=fore)['girth'] == pytest.approx(320.0, abs=0.01)
    assert DEFAULTS['floor_zones'] is None


def test_bg_allproj_is_the_v2_rule_and_the_zone_option_is_a_comparison_only(foot):
    """BG_allproj = the same ball section with every point dropped to the floor (spec-v2 rule): never smaller than BG, equal to
    the T11 value of 320 on that prism. The zone option is off by default; when on it reports the zone for use on a last."""
    V, F, m = foot
    assert m['BG_allproj'] >= m['BG'] - 1e-9 and m['floor_zone'] is None
    Va, Fa = prism([(-50, 0), (0, 0), (50, 15), (50, 60), (-50, 60)])
    sec = section_metrics(Va, Fa, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 'bgall', project_all=True)
    assert sec['girth'] == pytest.approx(320.0, abs=0.01)
    z = measure_foot(V, F, footedness='left', params=dict(floor_zones=(0.25, 0.60)))
    assert set(z['floor_zone']) == {'axis', 's0', 'FL', 'u_lo', 'u_hi'}
    assert z['BG'] >= m['BG'] - 1e-9 and z['FL'] == m['FL']


def test_t9_resampling_keeps_vertices_and_leaves_no_gap_above_h():
    V, F = box(250, 100, 60)
    P = resample_points(V, F, 1.0)
    assert all((np.abs(P - v).sum(1) < 1e-9).any() for v in V)
    rng = np.random.default_rng(0)
    q = np.einsum('nk,nkd->nd', rng.dirichlet(np.ones(3), 300), V[F[rng.integers(0, len(F), 300)]])
    gap = max(np.linalg.norm(P - qq, axis=1).min() for qq in q)
    assert gap <= 1.0
    assert np.abs(P[:, 2] - 30.0).max() <= 30.0 + 1e-9      # all points lie on the surface (inside the box extent)
    # vertex order within a face must not change the point set (mirror safety)
    P2 = resample_points(V, F[:, ::-1], 1.0)
    assert len(P2) == len(P) and np.allclose(np.sort(P, axis=0), np.sort(P2, axis=0))


# ---------------------------------------------------------------- invariances on the synthetic foot (spec section 8)

def test_synthetic_foot_is_clean(foot):
    _, _, m = foot
    assert set(m['qc']['flags']) <= {'toe2_profile_outside_window'}      # diagnostic only: the fixture's second toe sits at r = 0.38 of FW
    assert m['qc']['toe2_method'] == 'profile' and m['qc']['n_toe_tips'] >= 2
    assert 249 <= m['FL'] <= 254  # nominal 250 along x; the axis runs heel -> second toe, so slightly longer
    assert infer_footedness(*foot[:2]) == 'left'


def test_rigid_invariance(foot):
    V, F, base = foot
    assert maxdiff(base, measure_foot(rigid(V, 37.0, (50, -20, 0)), F, footedness='left')) < 0.01


def test_mirror_invariance(foot):
    V, F, base = foot
    Vm, Fm = mirror_y(V, F)
    assert maxdiff(base, measure_foot(Vm, Fm, footedness='right')) < 0.01
    assert infer_footedness(Vm, Fm) == 'right'


@pytest.mark.parametrize('dz', [-20.0, -2.0, 2.0, 20.0])
def test_vertical_shift_leaves_fl_fw_unchanged_and_heights_follow_the_floor(foot, dz):
    """Spec 8.2 (acceptance) and 6.4: FL and FW do not depend on the height above the floor; heights move 1:1, BG about 2:1 and
    the instep girths 1:1 to 2.5:1 (only contact points are projected onto the floor, v2.1)."""
    V, F, base = foot
    up = measure_foot(V + np.array([0, 0, dz]), F, footedness='left')
    assert maxdiff(base, up, ['FL', 'FW']) < 0.01
    assert up['qc']['floor_offset'] == pytest.approx(base['qc']['floor_offset'] + dz, abs=0.05)
    if dz > 0:
        for k in ('IH', 'BH', 'TH', 'HPH'):
            assert up[k] - base[k] == pytest.approx(dz, abs=0.05), k
        assert 1.0 * dz <= up['BG'] - base['BG'] <= 2.5 * dz     # about 2:1 on real scans (both sides rest on the floor)
        for k in ('IG', 'IG_GB'):
            assert 0.9 * dz <= up[k] - base[k] <= 2.5 * dz, k


def test_v21_outputs_planes_and_reuse_on_another_mesh(foot):
    """Spec 4.5 / 6.3: IG_GB, TH, BH, HPH and `planes` exist; applying a foot's own plane to the foot reproduces its value."""
    V, F, m = foot
    assert all(np.isfinite(m[k]) for k in ('IG_GB', 'TH', 'BH', 'HPH'))
    assert set(m['planes']) >= {'ball', 'ig_gb', '50', 'heel', 'th', '0', '20', '40', '60', '80', '100'}
    assert all(set(pl) == {'origin', 'normal'} for pl in m['planes'].values())
    assert m['BH'] == m['ball_height']                                              # BH is the height of the BG section
    zc = m['qc']['floor_offset']
    for key, tag in (('BG', 'ball'), ('IG', '50'), ('IG_GB', 'ig_gb')):
        sec = section_on_plane(V, F, m['planes'][tag], m['FL'], z_ref=max(zc, 0.0))
        assert sec['girth'] == pytest.approx(m[key], abs=1e-6), key
    assert section_on_plane(V, F, m['planes']['th'], m['FL'], z_ref=max(zc, 0.0))['height'] == pytest.approx(m['TH'], abs=1e-6)
    assert section_on_plane(V, F, m['planes']['ball'], m['FL'], z_ref=max(zc, 0.0))['height'] == pytest.approx(m['BH'], abs=1e-6)
    hph, band_open = heel_point_height_on(V, F, m['axis']['direction'], m['FL'], z_floor=zc)
    assert zc + hph == pytest.approx(m['HPH'], abs=1e-6)
    assert m['qc']['HPH_argmax'] == pytest.approx(m['HPH'], abs=4.0)          # a band centre near the rearmost point, not the point itself
    # IG_GB plane: contains the floor line across the waist station (0.41 FL) and leans forward (normal tilted from horizontal)
    n = np.array(m['planes']['ig_gb']['normal'])
    assert 0.1 < abs(n[2]) < 0.99


def test_open_vs_closed_sole(foot):
    _, _, base = foot
    Vo, Fo = make_foot(1.0, closed=False)
    mo = measure_foot(Vo, Fo, footedness='left')
    assert maxdiff(base, mo, ['BG', 'IG']) < 0.5
    assert maxdiff(base, mo, ['FL', 'FW']) < 0.3


def test_subdivision_invariance(foot):
    V, F, base = foot
    ms = measure_foot(*subdivide(V, F), footedness='left')
    assert maxdiff(base, ms, ['FL', 'FW']) < 0.05
    assert maxdiff(base, ms, ['BG', 'IG']) < 0.3


def test_remesh_at_other_resolution(foot):
    _, _, base = foot
    Vf, Ff = make_foot(0.7, closed=True)
    assert maxdiff(base, measure_foot(Vf, Ff, footedness='left'), ['FL', 'FW']) < 0.5


def test_parameter_stability(foot):
    """Spec 8.6: 13 variants of the search parameters (the baseline plus twelve ±20 % moves; the floor-zone ones belong to the comparison option). A clean synthetic model satisfies this trivially; it does not
    replace the real-scan run."""
    V, F, _ = foot
    assert len(STABILITY_VARIANTS) == 13
    pts = measurement_points(V, F)
    vals = [measure_foot(V, F, footedness='left', params=p, points=pts) for p in STABILITY_VARIANTS]
    for k in ('FL', 'FW'):
        assert np.ptp([v[k] for v in vals]) <= 0.3
    assert np.ptp([v['BG'] for v in vals]) <= 2.0


def test_constant_sensitivity_runs_and_resample_variants_rebuild_the_point_set(foot):
    V, F, base = foot
    assert len(CONSTANT_SENSITIVITY) == 18
    pts = measurement_points(V, F)
    for prm in CONSTANT_SENSITIVITY:
        r = measure_foot(V, F, footedness='left', params=prm, points=None if 'resample_h' in prm else pts)
        assert abs(r['FL'] - base['FL']) < 1.0 and abs(r['FW'] - base['FW']) < 1.0


def test_reused_point_set_gives_the_same_result(foot):
    V, F, base = foot
    assert measure_foot(V, F, footedness='left', points=measurement_points(V, F))['FL'] == base['FL']


# ---------------------------------------------------------------- the foot shapes listed after T9 in the spec

def test_achilles_bulge_behind_heel(foot):
    """A bulge 11 mm behind the heel at z >= 55 mm must not move FL, also with a taller heel window (spec 2.2)."""
    V, F, base = foot
    Va, Fa = make_foot(1.0, closed=True, achilles=True)
    assert abs(measure_foot(Va, Fa, footedness='left')['FL'] - base['FL']) < 0.1
    for z in (0.24, 0.36):
        assert abs(measure_foot(Va, Fa, footedness='left', params=dict(heel_zmax_frac=z))['FL'] - base['FL']) < 0.1


def test_greek_foot_second_toe_is_still_the_second_toe(foot):
    """Second toe 3 mm longer than the hallux: the axis must not tilt towards it (spec 2.4)."""
    V, F, base = foot
    toes = [TOES[0][:1] + (248.0, TOES[0][2])] + [(TOES[1][0], 251.0, TOES[1][2])] + list(TOES[2:])
    Vg, Fg = make_foot(1.0, closed=True, toes=toes)
    g = measure_foot(Vg, Fg, footedness='left')
    assert g['qc']['toe2_method'] == 'profile' and 'toe2_window' not in g['qc']['flags']
    t2 = np.array(g['landmarks']['toe2'])
    assert t2[1] == pytest.approx(TOES[1][0], abs=4.0)      # the second toe's axis, not the hallux's (y = -36)
    ang = lambda m: np.degrees(np.arctan2(m['axis']['direction'][1], m['axis']['direction'][0]))  # noqa: E731
    assert abs(ang(g) - ang(base)) < 1.0                    # the axis does not tilt towards the (longer) second toe


def test_touching_toes_are_separated_by_the_profile_or_the_window():
    """Toe tips level and touching: the anterior profile has one or two peaks; with one, the anatomical window picks the second toe (spec 2.4.4, v2.4)."""
    toes = [(-34.0, 249.0, 9.5), (-17.0, 249.0, 7.5)] + list(TOES[2:])
    Vt, Ft = make_foot(1.0, closed=True, toe_smooth=3.0, toes=toes)
    r = measure_foot(Vt, Ft, footedness='left')
    assert r['qc']['toe2_method'] in ('window', 'profile')
    if r['qc']['toe2_method'] == 'window':
        assert 'toe2_window' in r['qc']['flags']
    assert np.array(r['landmarks']['toe2'])[1] == pytest.approx(-17.0, abs=6.0)
    # the decision does not depend on the vertex density
    s = measure_foot(*subdivide(Vt, Ft), footedness='left')
    assert abs(s['FL'] - r['FL']) < 0.05 and s['qc']['toe2_method'] == r['qc']['toe2_method']


def test_floating_open_scan_matches_the_grounded_one(foot):
    """A scan hovering 3 mm above the floor: same FL, FW and side as the grounded one, IH higher by 3 mm, IG by 3 to 6 mm
    (v2.1 projects only contact points, so the girth grows between 1:1 and 2:1 with the lift)."""
    Vo, Fo = make_foot(1.0, closed=False)
    grounded = measure_foot(Vo, Fo, footedness='left')
    hover = measure_foot(Vo + np.array([0, 0, 3.0]), Fo, footedness='left')
    assert maxdiff(grounded, hover, ['FL', 'FW']) < 0.05
    assert hover['IH'] - grounded['IH'] == pytest.approx(3.0, abs=0.3)
    assert 3.0 <= hover['IG'] - grounded['IG'] <= 6.5
    assert hover['qc']['flags'] == grounded['qc']['flags'] or set(hover['qc']['flags']) - set(grounded['qc']['flags']) <= {'floor_offset_gt_2mm'}
    assert infer_footedness(Vo + np.array([0, 0, 3.6]), Fo) == 'left'
    assert infer_footedness(*mirror_y(Vo + np.array([0, 0, 3.6]), Fo)) == 'right'


@pytest.mark.parametrize('angle', [90.0, 180.0, 270.0])
def test_initial_orientation_does_not_depend_on_which_way_the_foot_points(foot, angle):
    """Spec 2.1: the ankle end is the higher one, so the heel/toe orientation is found whatever the scan frame."""
    V, F, base = foot
    assert maxdiff(base, measure_foot(rigid(V, angle, (0, 0, 0)), F, footedness='left')) < 0.01


def test_a_fragment_in_front_of_the_toes_is_dropped_from_the_searches(foot):
    """Spec 1.7: a small separate component (scan debris) ahead of the toes must not become the longest toe."""
    V, F, base = foot
    Vb, Fb = box(6.0, 6.0, 8.0)
    Vb = Vb + np.array([base['landmarks']['acropodion'][0] + 25.0, base['landmarks']['acropodion'][1], 0.0])
    r = measure_foot(np.vstack([V, Vb]), np.vstack([F, Fb + len(V)]), footedness='left')
    assert 'fragment_removed' in r['qc']['flags']
    assert maxdiff(base, r, ['FL', 'FW']) < 0.05


def test_second_toe_window_of_a_toeless_shape_lies_in_the_calibrated_share_of_the_forefoot_width():
    """Spec 2.4.4 (v2.4): with no toes the second-toe tip is the frontmost point within (0.44 +- 0.05) FW lateral of the medial ball extreme;
    an ellipsoid is frontmost at its centre line, so the tip sits on the lateral bound of the window (toe2_window_edge)."""
    V, F = half_ellipsoid(130, 50, 60)
    m = measure_foot(V, F, footedness='left')
    assert m['qc']['toe2_method'] == 'window' and DEFAULTS['toe2_r'] == 0.44 and DEFAULTS['toe2_halfwidth'] == 0.05
    assert 'toe2_window_edge' in m['qc']['flags']
    ax = np.array(m['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    mc = lambda pt: m['medial_sign'] * (np.asarray(pt)[:2] @ perp)       # noqa: E731
    r = (mc(m['landmarks']['M1']) - mc(m['landmarks']['toe2'])) / m['FW']
    assert 0.44 - 0.05 - 0.01 <= r <= 0.44 + 0.05 + 0.01 and r == pytest.approx(m['qc']['toe2_r'], abs=1e-6)


def test_stray_points_below_the_sole_do_not_move_the_contact_height_or_the_side(foot):
    V, F, base = foot
    Vs, Fs = with_spikes(V, F)
    r = measure_foot(Vs, Fs, footedness='left')
    assert r['qc']['floor_offset'] == pytest.approx(base['qc']['floor_offset'], abs=0.3)
    assert maxdiff(base, r, ['FL', 'FW']) < 0.05          # also the heel walk starts at the real sole, not at the stray points
    assert infer_footedness(Vs, Fs) == 'left'
    assert infer_footedness(*mirror_y(Vs, Fs)) == 'right'


def test_hallux_wider_than_the_metatarsal_head_sets_fw_but_not_bg(foot):
    """Hallux edge sticking out medially: the caliper width follows it (as a caliper does), the ball girth does not (spec 4.1, 4.2)."""
    V, F, base = foot
    toes = [(-47.0, 250.0, 10.0)] + list(TOES[1:])
    Vh, Fh = make_foot(1.0, closed=True, toes=toes)
    h = measure_foot(Vh, Fh, footedness='left')
    assert h['FW'] > base['FW'] + 4.0
    # the caliper point moved onto the hallux (further medial); the ball station sits at 0.725 FL whatever the hallux does
    assert h['landmarks']['M1'][1] < base['landmarks']['M1'][1] - 4.0
    assert h['landmarks']['M1_station'][0] == pytest.approx(base['landmarks']['M1_station'][0], abs=1.5)
    assert h['qc']['m1m5_axis_angle'] < 35.0 and 'ball_plane_oblique' not in h['qc']['flags']
    assert abs(h['BG'] - base['BG']) < 8.0                  # the extra hallux material at the station moves BG by a few mm only (6.3 in v2.1)


def test_skin_markers_are_reported_but_never_mixed_into_the_sizes(foot):
    V, F, base = foot
    m = measure_foot(V, F, footedness='left', markers=dict(M1=[181.0, -40.0, 10.0], M5=[160.0, 38.0, 10.0]))
    assert set(m['qc']['marker']) >= {'FW_marker', 'BG_marker', 'AL_marker', 'M1_caliper_mm', 'M5_caliper_mm'}
    assert maxdiff(base, m) == 0.0


def test_axis_oscillation_finishes_on_bisector(foot, monkeypatch):
    V, F, base = foot
    real_tips, calls = foot_measure._toe_tips, [0]

    def alternating(*args, **kwargs):
        tips = real_tips(*args, **kwargs)
        calls[0] += 1
        return tips if calls[0] % 2 else [tips[0], tips[0]]  # even calls: "second toe" = the big toe

    monkeypatch.setattr(foot_measure, '_toe_tips', alternating)
    # v2.5: the big toe as 'second toe' (r far below 0.34) would be rejected as a false peak and the oscillation path never reached; switch the rule off
    osc = measure_foot(V, F, footedness='left', params=dict(toe2_profile_r_tol=1.0))

    def deg(v):
        return float(np.degrees(np.arctan2(v[1], v[0])))

    assert 'axis_oscillation' in osc['qc']['flags']
    a1 = deg(base['axis']['direction'])  # pternion -> second toe
    pt, ac = np.array(base['landmarks']['pternion']), np.array(base['landmarks']['acropodion'])
    a2 = deg((ac - pt)[:2])              # pternion -> longest toe
    assert deg(osc['axis']['direction']) == pytest.approx((a1 + a2) / 2, abs=0.7)


def test_contact_height_is_a_low_quantile_of_the_point_set():
    V, F = box(250, 100, 60)
    Vc, P, z_c, pen, n_frag = measurement_points(V + np.array([0, 0, 3.0]), F)
    assert z_c == pytest.approx(3.0, abs=0.01) and pen == 0.0
    assert contact_height(P, 0.5) == pytest.approx(3.0, abs=0.01)


# ---------------------------------------------------------------- spec v2.3 / v2.4

def _window_foot():
    """Level, equally wide first and second toes with a smooth anterior profile (one profile peak): the second toe comes from the anatomical
    window. The toes are placed so that the second toe sits inside the window (r about 0.41 of FW)."""
    toes = [(-25.0, 249.0, 9.5), (-8.0, 249.0, 9.5), (7.0, 237.0, 7.0), (20.0, 226.0, 6.5), (31.0, 213.0, 6.0)]
    return make_foot(1.0, closed=True, toe_smooth=8.0, toes=toes)


def test_v24_level_toes_use_the_anatomical_window_and_ignore_the_skyline_parameters():
    """Spec 2.4.4 (v2.4): with one profile peak the second toe is the frontmost point of the window m(M1) - (0.44 +- 0.05) FW. The window depends on
    M1 and FW only: toe_u_min and sky_depth do not move FL or FW, a small shift of the window centre leaves an interior tip unchanged."""
    V, F = _window_foot()
    r = measure_foot(V, F, footedness='left')
    q = r['qc']
    assert q['toe2_method'] == 'window' and 'toe2_window' in q['flags'] and q['n_toe_tips'] == 1
    assert 'toe2_split' not in q['flags'] and 'toe2_window_edge' not in q['flags'] and 'toe2_undefined' not in q['flags']
    assert 0.39 <= q['toe2_r'] <= 0.49
    assert np.array(r['landmarks']['toe2'])[1] == pytest.approx(-8.0, abs=5.0)      # the second toe, not the hallux (-25) or the third toe (7)
    for prm in (dict(toe_u_min=0.76), dict(toe_u_min=0.84), dict(sky_depth=12.0), dict(sky_depth=18.0)):
        s = measure_foot(V, F, footedness='left', params=prm)
        assert s['qc']['toe2_method'] == 'window' and maxdiff(r, s, ['FL', 'FW']) < 0.01
    for prm in (dict(toe2_r=0.42), dict(toe2_r=0.46), dict(toe2_halfwidth=0.04), dict(toe2_halfwidth=0.06)):
        s = measure_foot(V, F, footedness='left', params=prm)
        assert s['qc']['toe2_method'] == 'window' and maxdiff(r, s, ['FL', 'FW']) < 0.3
    # a vertical shift or a finer mesh does not change the decision
    for V2, F2 in ((V + np.array([0, 0, 3.0]), F), subdivide(V, F)):
        s = measure_foot(V2, F2, footedness='left')
        assert s['qc']['toe2_method'] == 'window' and maxdiff(r, s, ['FL', 'FW']) < 0.3


def test_v24_skyline_is_a_diagnostic_only():
    """The skyline still runs (9 windows) and reports its median toe against the chosen one, but never changes FL or FW."""
    V, F = _window_foot()
    r = measure_foot(V, F, footedness='left')
    q = r['qc']
    assert len(DEFAULTS['sky_u_offsets']) * len(DEFAULTS['sky_depth_factors']) == 9 and 1 <= q['toe2_sky_runs'] <= 9
    assert np.isfinite(q['toe2_skyline_dm']) or q['toe2_sky_runs'] == 0
    quiet = measure_foot(V, F, footedness='left', params=dict(sky_agree_mm=1000.0))
    assert 'toe2_skyline_disagrees' not in quiet['qc']['flags'] and maxdiff(r, quiet, ['FL', 'FW']) == 0.0


def _two_tip_columns(m_lo, m_hi, tops):
    """Dense points along m with the front edge s(m) made of Gaussian-like bumps of the given heights centred at the given m."""
    m = np.arange(m_lo, m_hi, 0.25)
    s = np.full_like(m, 250.0 - 12.0)
    for c, h in tops:
        s = np.maximum(s, h - 0.5 * ((m - c) / 1.0) ** 2)
    return m, s


def test_v24_window_reports_split_edge_and_empty_windows():
    """`_toe2_window`: split = two tips in the window (valley >= toe_valley) whose fronts differ by < toe2_split_mm; edge = frontmost point within
    toe2_edge_mm of a window bound; an empty window returns None (-> toe2_undefined)."""
    p = dict(DEFAULTS)
    m1, fw = 100.0, 130.0                                  # window m in [100 - 0.49*130, 100 - 0.39*130] = [36.3, 49.3]
    lo = m1 - 0.49 * fw
    base = lambda m: np.ones(len(m), bool)                  # noqa: E731
    # one clear tip in the middle of the window: no flags
    m, s = _two_tip_columns(30.0, 56.0, [(43.0, 250.0)])
    i, edge, split = foot_measure._toe2_window(s, m, base(m), m1, fw, p)
    assert m[i] == pytest.approx(43.0, abs=0.5) and not edge and not split
    # two tips 7.5 mm apart, fronts 0.4 mm apart, a deep valley between them: split
    m, s = _two_tip_columns(30.0, 56.0, [(39.5, 250.0), (47.0, 249.6)])
    i, edge, split = foot_measure._toe2_window(s, m, base(m), m1, fw, p)
    assert split and not edge
    # the same tips with a 3 mm front difference: not split
    m, s = _two_tip_columns(30.0, 56.0, [(39.5, 250.0), (47.0, 247.0)])
    assert not foot_measure._toe2_window(s, m, base(m), m1, fw, p)[2]
    # a tip 0.2 mm inside the window bound: edge
    m, s = _two_tip_columns(30.0, 56.0, [(lo + 0.2, 250.0)])
    i, edge, split = foot_measure._toe2_window(s, m, base(m), m1, fw, p)
    assert edge
    # nothing in the window
    m = np.arange(0.0, 20.0, 0.25)
    assert foot_measure._toe2_window(np.full_like(m, 200.0), m, base(m), m1, fw, p)[0] is None


def test_v24_split_and_undefined_window_reach_the_flags_and_keep_fl_and_fw(monkeypatch):
    """toe2_split is a warning, not a failure: FL and FW stay finite and equal to the unflagged ones. An empty window (toe2_r far outside the
    foot) gives toe2_undefined and the longest toe."""
    V, F = _window_foot()
    base = measure_foot(V, F, footedness='left')
    real = foot_measure._toe2_window

    def split_window(*a):
        i, edge, _ = real(*a)
        return i, edge, True
    monkeypatch.setattr(foot_measure, '_toe2_window', split_window)
    r = measure_foot(V, F, footedness='left')
    assert 'toe2_split' in r['qc']['flags'] and 'toe2_window' in r['qc']['flags'] and maxdiff(base, r, ['FL', 'FW']) == 0.0
    monkeypatch.setattr(foot_measure, '_toe2_window', real)
    u = measure_foot(V, F, footedness='left', params=dict(toe2_r=5.0))
    assert u['qc']['toe2_method'] == 'none' and 'toe2_undefined' in u['qc']['flags'] and 'toe2_window' not in u['qc']['flags']
    assert np.isfinite([u['FL'], u['FW']]).all()


def test_v23_section_leg_cap_is_referenced_to_the_floor_for_a_sunk_fit(foot):
    """Spec 4 (v2.3): the leg cap of the sections is max(z_c, 0) + z_cap_frac * FL. A fit sunk into the floor keeps the cap at the scene floor
    (not at its own lowered sole); a lifted mesh still carries it up with the plantar contact. FL and FW do not depend on it."""
    V, F, base = foot
    prm = dict(z_cap_frac=0.20)                       # a low cap so that it clips the instep of the synthetic foot
    cap = 0.20 * base['FL']
    flat = measure_foot(V, F, footedness='left', params=prm)
    sunk = measure_foot(V - np.array([0, 0, 10.0]), F, footedness='left', params=prm)
    lifted = measure_foot(V + np.array([0, 0, 6.0]), F, footedness='left', params=prm)
    assert flat['IH'] == pytest.approx(cap, abs=0.6)
    assert sunk['IH'] == pytest.approx(cap, abs=0.6)                      # v2.2 would give cap - 10
    assert lifted['IH'] == pytest.approx(cap + lifted['qc']['floor_offset'], abs=0.6)
    assert maxdiff(flat, sunk, ['FL', 'FW']) < 0.01 and maxdiff(flat, lifted, ['FL', 'FW']) < 0.01


def test_v23_hph_is_undefined_when_the_heel_band_is_open():
    """Spec 2.8 (v2.3): without a heel prominence (the posterior profile is still within the band at the top of the window) HPH is NaN;
    only qc.HPH_argmax (the height of the rearmost point) is reported."""
    V, F = box(250.0, 100.0, 60.0)
    m = measure_foot(V, F, footedness='left')
    assert 'hph_band_open' in m['qc']['flags'] and np.isnan(m['HPH']) and np.isfinite(m['qc']['HPH_argmax'])
    V, F = make_foot(1.0, closed=True)
    ok = measure_foot(V, F, footedness='left')
    assert 'hph_band_open' not in ok['qc']['flags'] and np.isfinite(ok['HPH'])
