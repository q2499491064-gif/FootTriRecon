"""A7 without S1 (`measurement.scan_ring`): ground plane in a ring round the foot, cleaning without the liner strip, the ink print aligned to the foot, outer frame of the paper.
Synthetic scans: a model foot on a flat sheet in an arbitrary scanner frame, no colour and no markers, the sheet bowed by about 2 mm, a thinned second foot beside it."""
import numpy as np
import pytest

from measurement import scan_reference as sref
from measurement import scan_ring as sring
from measurement import synthetic_scan as ss
from measurement.ink_section import Footprint
from measurement.scan_register import fit_rigid_2d
from measurement.synthetic_foot import make_foot

FOOT_XY = (105.0, -148.5)
A4 = (210.0, 297.0)


@pytest.fixture(scope='module')
def spec():
    from reconstruction.marked_a4_v2.board import load_board_spec
    return load_board_spec()


@pytest.fixture(scope='module')
def full_foot():
    return make_foot(2.0)


@pytest.fixture(scope='module')
def foot(full_foot):
    V, F = full_foot
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return V, F[n[:, 2] >= -0.7]


def bowed(spec, foot, seed=3, bow=2.0, tilt_deg=0.15, other_keep=0.12):
    """A scan without texture: the sheet and its margin bowed (saddle + dish + a slight tilt, `bow` mm at the edge of the margin, nothing under the foot), a second foot thinned to `other_keep` of its faces,
    scanner frame at random.  Returns the scan dict with `Vs1` (the S1 frame, bowed) and the rows."""
    s = ss.make_scan(*foot, spec, foot_xy=FOOT_XY, seed=seed, other_foot=True, spacing=2.0, ppm=2.0, texture=False, scanner_frame=False)
    V = s['V'].copy()
    g = np.arange(s['foot_rows'][0])
    x, y = V[g, 0] - FOOT_XY[0], V[g, 1] - FOOT_XY[1]
    R = 190.0
    V[g, 2] += bow * (0.6 * (x ** 2 - y ** 2) + 0.4 * (x ** 2 + y ** 2)) / R ** 2 + np.tan(np.radians(tilt_deg)) * x
    rng = np.random.default_rng(seed)
    F = s['F']
    nground = s['nground']
    nfoot = len(foot[1])
    keep = np.ones(len(F), bool)
    keep[nground + nfoot:] = rng.random(len(F) - nground - nfoot) < other_keep
    from scipy.spatial.transform import Rotation
    Rm = Rotation.random(random_state=seed).as_matrix()
    t = rng.uniform(-300, 300, 3)
    return dict(V=V @ Rm.T + t, F=F[keep], uv=None, mat=None, materials=[], textures=[None], Vs1=V, rows=s['foot_rows'], nground=nground, scanner=(Rm, t))


def rigid_xy(P, Q):
    R, t, _ = fit_rigid_2d(P[:, :2], Q[:, :2])
    return R, t


def test_ring_plane_puts_the_ground_under_the_foot_at_zero_although_the_paper_bows(spec, foot):
    s = bowed(spec, foot)
    g = sring.ground_frame(s['V'], s['F'])
    assert g['ok'] and g['info']['ring'] == list(sring.RING_MM) and g['info']['ring_faces'] > 500
    rows = slice(*s['rows'])
    low = g['V'][rows][s['Vs1'][rows][:, 2] < 0.01]                                    # the rim of the open sole, in the S1 floor
    assert abs(np.median(low[:, 2])) < 0.3 and np.ptp(low[:, 2]) < 1.0
    assert g['info']['ring_rms_mm'] < 0.5 and not g['info']['flags']
    assert g['info']['tilt_deg'] < 1.0


def test_ring_plane_is_not_the_largest_plane_of_a_bowed_sheet(spec, foot):
    """With a strong bow the first plane is off at the foot; the ring plane is not."""
    s = bowed(spec, foot, bow=6.0, tilt_deg=0.5)
    g = sring.ground_frame(s['V'], s['F'])
    rows = slice(*s['rows'])
    low = g['V'][rows][s['Vs1'][rows][:, 2] < 0.01]
    assert g['ok'] and abs(np.median(low[:, 2])) < 0.5 and abs(g['info']['offset_at_foot_mm']) > 0.3


def test_cleaning_keeps_one_foot_and_leaves_no_ground(spec, foot):
    s = bowed(spec, foot)
    g = sring.ground_frame(s['V'], s['F'])
    Vc, Fc, info = sring.clean_scan_ring(g['V'], s['F'])
    assert info['ok'] and info['floor_remnant_faces'] == 0 and info['flags'] == [] and info['second_piece_ratio'] < 0.6
    assert np.ptp(Vc[:, :2], axis=0).max() < 380.0 and Vc[:, 2].min() > -1.0
    used = len(np.unique(foot[1]))
    assert 0.95 * used < len(Vc) <= used                                                  # the foot, whole (the model foot has a few loose bits)


def test_two_equal_feet_are_flagged_as_an_ambiguous_choice(spec, foot):
    s = bowed(spec, foot, other_keep=1.0)
    g = sring.ground_frame(s['V'], s['F'])
    Vc, Fc, info = sring.clean_scan_ring(g['V'], s['F'])
    assert info['ok'] and 'foot_choice_ambiguous' in info['flags']


def test_sizes_without_s1_equal_the_direct_measurement_of_the_foot(spec, foot):
    s = bowed(spec, foot)
    r = sref.process_scan('memory', 'L', mesh=s, mode='ring')
    assert r['ok'] and r['mode'] == 'ring' and r['registration']['tier'] == 'ring' and not r['footprint_used']
    rows = slice(*s['rows'])
    Vr, Fr, cr = sref.clean_scan(s['Vs1'][rows], foot[1])                                # the S1 pipeline's own cleaning of the foot alone (the model foot has a few loose bits)
    assert cr['ok']
    ref = sref.measure_scan(Vr, Fr, 'L')['sizes']
    planar = ('FL', 'FW', 'FWd', 'FBmax', 'BW', 'HW', 'AL')                              # not moved by the height of the ground plane (the paper still bows by ~0.3 mm in the ring)
    for k, v in ref.items():
        assert r['sizes'][k] == pytest.approx(v, abs=0.1 if k in planar else 0.6), k
    assert r['open_bottom']['rule'] == 'z_arch' and r['paper_check']['ok'] and not r['paper_check']['unit_suspect']


def displaced_print(full_foot, rows, Vs1, shift=(3.0, -2.0), deg=2.0, F_full=None):
    """Footprint (S1 frame) of the sole of the foot, stepped on the paper again: moved by `shift` and turned by `deg` about its centre."""
    V, F = full_foot
    Vf = Vs1[rows[0]:rows[1]].copy()
    c = Vf[:, :2].mean(0)
    a = np.radians(deg)
    Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    Vf[:, :2] = (Vf[:, :2] - c) @ Rz.T + c + np.asarray(shift)
    fp = Footprint.from_mesh_contact(Vf, F, 0.5)
    return fp, Rz, c, np.asarray(shift)


WIDTH_PROFILE = np.array([[0.0, 0.0], [0.04, 38.0], [0.12, 54.0], [0.3, 62.0], [0.5, 56.0], [0.68, 80.0], [0.8, 96.0], [0.9, 82.0], [0.97, 50.0], [1.0, 0.0]])        # u (heel 0 .. toe 1) and full width, mm


def foot_outline(FL=250.0, n=90):
    """A foot-like outline (heel round, narrow waist, wide forefoot, toes taper) in a frame with the foot axis along +y, heel at y = 0, CCW; and the heel point."""
    u = np.linspace(0.0, 1.0, n)
    w = 0.5 * np.interp(u, WIDTH_PROFILE[:, 0], WIDTH_PROFILE[:, 1])
    w = np.convolve(np.pad(w, 3, mode='edge'), np.ones(7) / 7, mode='valid')
    w[0] = w[-1] = 0.0
    right = np.c_[w, u * FL]
    left = np.c_[-w[::-1], u[::-1] * FL]
    return np.r_[right[:-1], left[:-1]]


def ring_foot(outline, grow=1.5, z0=1.0, z1=8.0, flare=3.0, lid=40.0):
    """An open scan of a foot whose low rim follows `outline` grown by `grow` at z0 (the wall flares by `flare` by z1), closed by a lid: one boundary loop, round the whole foot, at the floor."""
    c = outline.mean(0)
    d = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
    nrm = np.c_[d[:, 1], -d[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    nrm *= np.sign(np.sum(nrm * (outline - c), axis=1, keepdims=True) + 1e-12)
    low = np.c_[outline + grow * nrm, np.full(len(outline), z0)]
    up = np.c_[outline + (grow + flare) * nrm, np.full(len(outline), z1)]
    n = len(outline)
    V = np.r_[low, up, [[c[0], c[1], lid]]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [n + i, n + j, 2 * n]]
    return V, np.array(F)


def posed(outline, deg, shift, FL=250.0, seed=0):
    """The ring foot in a scanner frame turned by `deg` and shifted by `shift` against the print frame (the print stays at the outline): returns fp, Vc, Fc, m0, truth (R, t scan -> print)."""
    V, F = ring_foot(outline)
    fp = Footprint.from_polygons([outline], res=0.25, margin=60.0)
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])                         # scan -> print
    t = np.asarray(shift, float)
    Vs = V.copy()
    Vs[:, :2] = (V[:, :2] - t) @ R                                                         # print -> scan
    ax = R.T @ np.array([0.0, 1.0])
    heel = R.T @ (np.array([0.0, 0.0]) - t)
    m0 = dict(raw=dict(axis=dict(direction=ax), landmarks=dict(pternion=np.r_[heel, 0.0]), FL=FL, medial_sign=1))
    return fp, Vs, F, m0, (R, t)


@pytest.mark.parametrize('deg,shift', [(0.0, (0.0, 0.0)), (35.0, (12.0, -9.0)), (180.0, (-20.0, 15.0)), (-110.0, (6.0, 30.0))])
def test_ink_print_is_put_on_the_foot_at_any_pose_and_either_way_round(deg, shift):
    outline = foot_outline()
    fp, Vs, F, m0, (Rt, tt) = posed(outline, deg, shift)
    fa, al = sring.align_footprint(fp, Vs, F, m0)
    assert fa is not None and al['accepted'] and al['orientation'] == 'print_shape' and al['rms_mm'] < 0.8 and al['c_mm'] <= 3.0
    P = Vs[:, :2]
    est = P @ fa.R.T + fa.t
    true = P @ Rt.T + tt
    assert np.linalg.norm(est - true, axis=1).max() < 1.5 and min(al['conditioning'].values()) >= sring.ALIGN['cond_rise_mm']


def test_a_print_with_the_wrong_end_is_not_taken_for_a_fit():
    """The print turned end for end against the foot (a heel where the scan has the forefoot): the shape says forefoot = wide end, the fit does not like it -> refused, not flipped silently."""
    outline = foot_outline()
    fp, Vs, F, m0, _ = posed(outline, 20.0, (5.0, 5.0))
    m0['raw']['axis']['direction'] = -np.asarray(m0['raw']['axis']['direction'])           # the scan's heel/toe axis says the other way
    m0['raw']['landmarks']['pternion'] = np.r_[Vs[:, :2][np.argmax(Vs[:, :2] @ np.asarray(m0['raw']['axis']['direction']))], 0.0]
    fa, al = sring.align_footprint(fp, Vs, F, m0)
    assert fa is None and not al['accepted'] and al['reason']


@pytest.fixture(scope='module')
def foot_wide_opening(full_foot):
    """The model foot opened where its sole faces down by more than 37 degrees (n_z < -0.8): a rim below 4 mm round the foot over about half its length (the heel part is higher up)."""
    V, F = full_foot
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return V, F[n[:, 2] >= -0.8]


def test_ink_branch_through_the_whole_scan_pipeline_with_the_print_stepped_again(spec, foot_wide_opening, full_foot):
    """The print is the sole of the foot moved by (3, -2) mm and 2 degrees (the foot stepped on the paper once more); the rim of this opening covers 0.49 of the foot, so the limit is lowered for the test."""
    s = bowed(spec, foot_wide_opening)
    fp, Rz, c, sh = displaced_print(full_foot, s['rows'], s['Vs1'])
    r = sring.process_scan_ring('memory', 'L', footprint=fp, mesh=s, align_params=dict(min_rim_span=0.4))
    al = r['footprint_alignment']
    assert r['ok'] and al['accepted'] and r['footprint_used'] and r['open_bottom']['footprint_source'] == 'ink' and 'footprint_alignment_failed' not in r['flags']
    assert al['orientation'] == 'print_shape' and al['rms_mm'] < 1.2 and al['flip_rms_mm'] > al['rms_mm'] + 0.2 and all(k in r['sizes'] for k in ('IG', 'IG_GB', 'BG'))
    g = sring.ground_frame(s['V'], s['F'])                                                  # truth: ring-frame scan -> S1 by the foot's own vertices, then the displacement of the print
    rows = slice(*s['rows'])
    G_R, G_t = rigid_xy(g['V'][rows], s['Vs1'][rows])
    P = g['V'][rows][s['Vs1'][rows][:, 2] < 4.0][:, :2]
    true = ((P @ G_R.T + G_t) - c) @ Rz.T + c + sh
    est = P @ np.asarray(r['s1_from_ink']['R']).T + np.asarray(r['s1_from_ink']['t'])
    err = np.linalg.norm(est - true, axis=1)
    assert err.mean() < 2.0 and err.max() < 4.0                                             # a few mm at the ends of a rim that is on half the foot; the full rim above gives 0.1 mm


def test_a_rim_on_the_forefoot_only_is_refused_and_the_scan_falls_back_to_the_z_arch_rule(spec, foot, full_foot):
    """The model foot of these tests is opened at its rounded sole, 8 mm high at the heel: only the forefoot has a rim below 4 mm, the fit would slide along the foot (it did, by 5 mm, at an unchanged rms)."""
    s = bowed(spec, foot)
    fp, Rz, c, sh = displaced_print(full_foot, s['rows'], s['Vs1'])
    r = sref.process_scan('memory', 'L', mesh=s, mode='ring', footprint=fp)
    al = r['footprint_alignment']
    assert r['ok'] and not r['footprint_used'] and not al['accepted'] and 'footprint_alignment_failed' in r['flags'] and al['rim_span'] < sring.ALIGN['min_rim_span'] and 'slide along' in al['reason']
    assert r['open_bottom']['footprint_source'] == 'none' and r['open_bottom']['rule'] == 'z_arch' and 's1_from_ink' not in r


def test_a_print_that_does_not_belong_to_the_foot_falls_back_to_the_z_arch_rule(spec, foot):
    s = bowed(spec, foot)
    blob = Footprint.from_polygons([np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 55.0], [0.0, 55.0]])], res=0.25, margin=60.0)
    r = sref.process_scan('memory', 'L', mesh=s, mode='ring', footprint=blob)
    assert r['ok'] and not r['footprint_used'] and not r['footprint_alignment']['accepted'] and 'footprint_alignment_failed' in r['flags']
    assert r['open_bottom']['footprint_source'] == 'none' and r['open_bottom']['rule'] == 'z_arch' and r['footprint_alignment']['reason']


def test_a_scan_in_metres_or_centimetres_is_refused_as_not_millimetres(spec, foot):
    s = bowed(spec, foot)
    for k in (0.001, 0.1):
        r = sref.process_scan('memory', 'L', mesh=dict(s, V=s['V'] * k), mode='ring')
        assert not r['ok'] and 'millimetres' in r['reason'] and 'scale_unit_suspect' in r['flags']


def test_paper_check_measures_the_flat_ground_and_flags_a_unit_error(spec, foot):
    s = bowed(spec, foot, bow=1.0)
    g = sring.ground_frame(s['V'], s['F'])
    c = sring.paper_check(g['V'], s['F'])
    assert c['ok'] and not c['unit_suspect'] and c['covers_a4']
    assert c['outer_rect_mm'][0] == pytest.approx(210.0 + 80.0, rel=0.08) and c['outer_rect_mm'][1] == pytest.approx(297.0 + 80.0, rel=0.08)      # the sheet and its 40 mm margin
    big = sring.paper_check(g['V'] * [10, 10, 1], s['F'])
    assert big['ok'] and big['unit_suspect']


def sheet_scene(rot_deg=17.0, h=0.7, burrs=True, ragged_side=None, size=A4, seed=0, hole=True, disc=None, shear_deg=0.0):
    """A flat sheet (default A4) in the scanner frame, turned by rot_deg, scanned at spacing h, with burrs (flat patches 3 to 9 mm out of the edges), a foot-shaped hole, and optionally one ragged side
    (columns cut 0 to 30 mm into the paper) or a disc instead of a sheet."""
    rng = np.random.default_rng(seed)
    a = np.radians(rot_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    W, L = size
    patches = [(rng.integers(4), rng.uniform(-0.45, 0.45), rng.uniform(3, 9), rng.uniform(6, 14)) for _ in range(14)] if burrs else []
    cuts = rng.uniform(0, 30, 200)

    def inside(p):
        q = (p - np.array([40.0, -20.0])) @ R
        q[:, 0] -= q[:, 1] * np.tan(np.radians(shear_deg))                                    # a parallelogram instead of a rectangle
        if disc:
            return np.linalg.norm(q, axis=1) <= disc
        m = (np.abs(q[:, 0]) <= W / 2) & (np.abs(q[:, 1]) <= L / 2)
        for side, along, out, wid in patches:
            if side == 0:
                m |= (q[:, 0] > W / 2 - 1) & (q[:, 0] <= W / 2 + out) & (np.abs(q[:, 1] - along * L) <= wid / 2)
            elif side == 1:
                m |= (q[:, 0] < -W / 2 + 1) & (q[:, 0] >= -W / 2 - out) & (np.abs(q[:, 1] - along * L) <= wid / 2)
            elif side == 2:
                m |= (q[:, 1] > L / 2 - 1) & (q[:, 1] <= L / 2 + out) & (np.abs(q[:, 0] - along * W) <= wid / 2)
            else:
                m |= (q[:, 1] < -L / 2 + 1) & (q[:, 1] >= -L / 2 - out) & (np.abs(q[:, 0] - along * W) <= wid / 2)
        if ragged_side == 'top':
            m &= q[:, 1] <= L / 2 - cuts[np.clip(((q[:, 0] + W / 2) // 3).astype(int), 0, 199)]
        if hole:
            m &= ((q[:, 0] + 10) / 45.0) ** 2 + ((q[:, 1] + 5) / 120.0) ** 2 > 1.0
        return m
    xs = np.arange(-210.0, 210.0 + h / 2, h) + 40.0
    ys = np.arange(-210.0, 210.0 + h / 2, h) - 20.0
    X, Y = np.meshgrid(xs, ys)
    V = np.c_[X.ravel(), Y.ravel(), rng.normal(0, 0.05, X.size)]
    idx = np.arange(X.size).reshape(X.shape)
    a_, b_, c_, d_ = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_]]
    return V, F[inside(V[F].mean(1)[:, :2])]


@pytest.mark.parametrize('rot', [17.0, -35.0, 0.0])
def test_sheet_rectangle_takes_the_paper_sides_out_of_burrs_and_passes_the_gate(rot):
    V, F = sheet_scene(rot_deg=rot)
    c = sring.paper_check(V, F)
    assert c['ok'] and c['outer_rect_mm'][0] > 218.0 and c['outer_rect_mm'][1] > 305.0                      # the outer frame is inflated by the burrs (as the first real scans were)
    assert c['rect_mm'][0] == pytest.approx(210.0, abs=1.5) and c['rect_mm'][1] == pytest.approx(297.0, abs=1.5)
    assert c['n_edges'] == 4 and all(a == pytest.approx(90.0, abs=0.5) for a in c['corner_deg']) and c['residual_mm'] < 0.8
    assert c['gate']['passed'] and c['gate']['complete'] and all(e['found'] for e in c['edges'])
    assert len(c['sides_mm']) == 4 and sorted(c['sides_mm'])[0] == pytest.approx(210.0, abs=1.5) and sorted(c['sides_mm'])[-1] == pytest.approx(297.0, abs=1.5)
    assert ((c['yaw_deg'] - rot + 45.0) % 90.0) - 45.0 == pytest.approx(0.0, abs=0.5)                         # the direction of the long side


def test_sheet_rectangle_with_a_ragged_side_has_three_sides_and_one_length():
    V, F = sheet_scene(ragged_side='top')
    c = sring.paper_check(V, F)
    assert c['n_edges'] == 3 and [e['found'] for e in c['edges']].count(False) == 1
    assert c['rect_mm'].count(None) == 1 and None in c['sides_mm'] and None in c['corner_deg']
    g = c['gate']
    assert g['edges_ok'] and g['sides_ok'] and g['residual_ok'] and g['corners_ok'] and g['passed'] and not g['complete']
    assert all(a is None or a == pytest.approx(90.0, abs=1.0) for a in c['corner_deg'])


def test_three_sides_pass_the_gate_only_with_square_corners():
    c = sring.paper_check(*sheet_scene(ragged_side='top', shear_deg=3.0))
    assert c['n_edges'] == 3 and not c['gate']['complete'] and c['gate']['edges_ok'] and c['gate']['sides_ok'] and c['gate']['residual_ok']
    assert not c['gate']['corners_ok'] and not c['gate']['passed']
    full = sring.paper_check(*sheet_scene(shear_deg=1.8))                                      # four sides: the lengths and the residual decide, the corners are only reported
    assert full['gate']['complete'] and not full['gate']['corners_ok'] and full['gate']['passed']


def test_sheet_rectangle_of_another_size_fails_the_gate_and_a_disc_has_no_sides():
    c = sring.paper_check(*sheet_scene(size=(235.0, 330.0), burrs=False))
    assert c['n_edges'] == 4 and c['gate']['edges_ok'] and not c['gate']['sides_ok'] and not c['gate']['passed']
    assert c['dev_mm'][0] == pytest.approx(25.0, abs=1.0) and c['dev_mm'][1] == pytest.approx(33.0, abs=1.0)
    d = sring.paper_check(*sheet_scene(disc=120.0, hole=False))
    assert d['ok'] and d['n_edges'] == 0 and d['residual_mm'] is None and not d['gate']['edges_ok'] and not d['gate']['passed'] and d['rect_mm'] == [None, None]
    assert d['unit_suspect'] is False


def test_reference_names_the_sizes_over_the_limit_without_values():
    def scan(fl, fw):
        return dict(ok=True, sizes=dict(FL=fl, FW=fw, BG=240.0))
    ok = sref.reference_from_scans([scan(260.0, 100.0), scan(260.3, 100.2), scan(260.1, 99.9)])
    assert ok['unstable_codes'] == [] and 'reference_unstable' not in ok['flags']
    one = sref.reference_from_scans([scan(260.0, 100.0), scan(260.9, 100.2), scan(260.1, 99.9)])
    assert one['unstable_codes'] == ['FL'] and 'reference_unstable' in one['flags']
    both = sref.reference_from_scans([scan(260.0, 100.0), scan(260.9, 101.0), scan(260.1, 99.9)])
    assert both['unstable_codes'] == ['FL', 'FW']
    assert sref.reference_from_scans([scan(260.0, 100.0)])['unstable_codes'] == []


def test_mode_switch_rejects_unknown_modes(spec, foot):
    with pytest.raises(ValueError):
        sref.process_scan('memory', 'L', mesh=bowed(spec, foot), mode='s2')


def test_degenerate_boundary_loops_do_not_stop_the_open_bottom_detection():
    from measurement.ink_section import rim_points
    from measurement.open_section import detect_open_bottom, hull_area
    assert hull_area(np.c_[np.arange(5.0), 2 * np.arange(5.0)]) == 0.0 and hull_area(np.zeros((2, 2))) == 0.0 and hull_area(np.array([[0.0, 0], [4, 0], [4, 3]])) == pytest.approx(6.0)
    sq = np.array([[0.0, 0], [60, 0], [60, 60], [0, 60]])
    V = np.r_[np.c_[sq, np.zeros(4)], np.c_[sq, np.full(4, 50.0)], [[500.0, 0, 0], [501, 0, 0], [502, 0, 0]]]            # a square tube open at both ends, and a zero-area triangle far away
    F = np.array([[i, (i + 1) % 4, 4 + (i + 1) % 4] for i in range(4)] + [[i, 4 + (i + 1) % 4, 4 + i] for i in range(4)] + [[8, 9, 10]])
    assert len(rim_points(V, F, zmax=4.0)) == 4                                                                           # the bottom ring, not an exception
    ok, info = detect_open_bottom(V, F, 100.0)
    assert info['n_boundary_components'] >= 3


# ---------------------------------------------------------------------------------------------------------------------------------------------------- command line

def _write_scans(tmp_path, spec, foot, n=3, name='trial_L_scan{}.obj'):
    paths = []
    for k in range(n):
        s = bowed(spec, foot, seed=20 + k)
        p = tmp_path / name.format(k + 1)
        ss.write_textured_obj(p, s['V'], s['F'])
        paths.append(p)
    return paths


def _all_keys(x, acc=None):
    acc = set() if acc is None else acc
    if isinstance(x, dict):
        for k, v in x.items():
            acc.add(k)
            _all_keys(v, acc)
    elif isinstance(x, list):
        for v in x:
            _all_keys(v, acc)
    return acc


def test_command_line_health_only_runs_the_ring_mode_on_scans_without_colour_and_prints_no_size(tmp_path, spec, foot, capsys):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import scan_reference as cli
    paths = _write_scans(tmp_path, spec, foot)
    assert not cli.obj_has_texture(paths[0]) and cli.pick_mode(paths[0], 'auto') == 'ring' and cli.pick_mode(paths[0], 's1') == 's1'
    cli.main(['--subject', 'trial', '--side', 'L', '--scans', *map(str, paths), '--out', str(tmp_path / 'out'), '--health-only'])
    printed = json.loads(capsys.readouterr().out)
    written = json.loads((tmp_path / 'out' / 'trial_L_health.json').read_text())
    assert printed == written
    assert printed['n_ok'] == 3 and printed['reference_unstable'] is False and [s['mode'] for s in printed['scans']] == ['ring'] * 3 and all(s['ok'] for s in printed['scans'])
    assert not (set(sref.SIZE_KEYS) | {'sizes', 'mean', 'sd', 'range', 'span_mm', 'FL', 'FW'}) & _all_keys(printed)                    # health only: no size anywhere
    sc = printed['scans'][0]
    assert sc['ground']['ring'] == [30.0, 50.0] and sc['sheet_check']['ok'] and sc['sheet_check']['unit_suspect'] is False and sc['print_alignment'] is None
    assert printed['reference_unstable_codes'] == [] and {'outer_rect_mm', 'rect_mm', 'sides_mm', 'corner_deg', 'n_edges', 'residual_mm', 'gate'} <= set(sc['sheet_check'])       # the gate of the plan can be read off the health
    assert not (tmp_path / 'out' / 'trial_L_reference.json').exists()


def test_command_line_ring_distances_and_a_foot_that_cannot_be_read_are_reported(tmp_path, spec, foot, capsys):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import scan_reference as cli
    paths = _write_scans(tmp_path, spec, foot, n=2)
    (tmp_path / 'junk.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    cli.main(['--subject', 'trial', '--side', 'L', '--scans', *map(str, paths), str(tmp_path / 'junk.obj'), '--out', str(tmp_path / 'out'), '--mode', 'ring', '--ring', '25', '60', '--health-only'])
    h = json.loads(capsys.readouterr().out)
    assert h['n_ok'] == 2 and 'fewer_than_3_scans' in h['reference_flags'] and h['scans'][0]['ground']['ring'] == [25.0, 60.0]
    bad = h['scans'][2]
    assert not bad['ok'] and 'millimetres' in bad['reason'] and 'scale_unit_suspect' in bad['flags']


def test_a_coloured_scan_that_cannot_be_registered_to_s1_falls_back_to_the_ring_mode_in_auto(tmp_path, spec, foot):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import scan_reference as cli
    p = _write_scans(tmp_path, spec, foot, n=1)[0]
    p.write_text('mtllib missing.mtl\nusemtl scan\n' + p.read_text())                      # looks coloured (a material library) but there is no colour to find the sheet by
    assert cli.obj_has_texture(p) and cli.pick_mode(p, 'auto') == 's1'
    res = cli.run_foot('trial', 'L', [p], None, None, ('color',), mode='auto', spec=spec)
    r = res['scans'][0]
    assert r['ok'] and r['mode'] == 'ring' and r['s1_attempt_failed'] and 'registration to S1 failed' in r['s1_attempt_failed']
    res_s1 = cli.run_foot('trial', 'L', [p], None, None, ('color',), mode='s1', spec=spec)
    assert not res_s1['scans'][0]['ok'] and res_s1['scans'][0]['mode'] == 's1'


def test_sealed_subject_prints_health_but_no_value(tmp_path, spec, foot, capsys):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import scan_reference as cli
    paths = _write_scans(tmp_path, spec, foot, n=3, name='P03_L_scan{}.obj')
    cli.main(['--subject', 'P03', '--side', 'L', '--scans', *map(str, paths), '--out', str(tmp_path / 'out'), '--mode', 'ring'])
    txt = capsys.readouterr().out
    head, body = txt.split('\n', 1)
    assert head.startswith('[sealed] P03 L: 3 / 3 scans registered') and 'values not printed' in head
    health = json.loads(body)
    assert not (set(sref.SIZE_KEYS) | {'sizes', 'mean', 'sd', 'range', 'span_mm'}) & _all_keys(health)
    assert (tmp_path / 'out' / 'sealed_phase2' / 'P03_L_reference.json').exists() and (tmp_path / 'out' / 'sealed_phase2' / '第二阶段前不开.md').exists() and not (tmp_path / 'out' / 'P03_L_reference.json').exists()


def test_penetration_flag_of_a_scan_is_judged_on_a_low_percentile_not_on_a_noise_point(spec, foot):
    s = bowed(spec, foot)
    rows = slice(*s['rows'])
    Vr, Fr, cr = sref.clean_scan(s['Vs1'][rows], foot[1])
    Vn = Vr.copy()
    low = np.argsort(Vn[:, 2])[:40]                                                        # a few dozen vertices of the open edge thrown 6 mm below the floor
    Vn[low, 2] = -6.0
    assert 'penetration_gt_2mm' in sref.measure_scan(Vn, Fr, 'L', penetration_q=None)['flags']
    m = sref.measure_scan(Vn, Fr, 'L')
    assert 'penetration_gt_2mm' not in m['flags'] and m['penetration_min'] == pytest.approx(6.0) and m['penetration_p'] < 2.0
    Vs = Vr.copy()
    sunk = np.argsort(Vs[:, 2])[:int(0.02 * len(Vs))]                                      # 2 % of the vertices 4 mm below the floor: a scan that really sinks in
    Vs[sunk, 2] = -4.0
    assert 'penetration_gt_2mm' in sref.measure_scan(Vs, Fr, 'L')['flags']
