"""Reference values from hand-held scans (A7): textured OBJ I/O, ground plane, registration to S1 (colour / marker holes / cones), cleaning, measurement, 3-scan reference, hand-table readers.
Synthetic scans: `measurement.synthetic_scan` (a model foot on a textured S1 in an arbitrary scanner frame)."""
import numpy as np
import pytest

from measurement import scan_reference as sref
from measurement import scan_register as sr
from measurement import synthetic_scan as ss
from measurement.foot_measure import measure_foot
from measurement.scan_io import read_textured_obj, write_textured_obj
from measurement.synthetic_foot import make_foot, mirror_y

MARKERS = [(9.0, -7.0), (201.0, -9.0), (7.0, -290.0), (203.0, -288.0)]          # S1 (X, Y): four marker positions near the corners of the page, not symmetric


@pytest.fixture(scope='module')
def spec():
    from reconstruction.marked_a4_v2.board import load_board_spec
    return load_board_spec()


@pytest.fixture(scope='module')
def foot():
    V, F = make_foot(2.0)
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return V, F[n[:, 2] >= -0.7]                                              # no sole: a scan never sees under the foot


@pytest.fixture(scope='module')
def scan(spec, foot):
    return ss.make_scan(*foot, spec, seed=3, other_foot=True, spacing=2.0, ppm=6.0)


def foot_rows(scan):
    return slice(*scan['foot_rows'])


def test_textured_obj_round_trip(tmp_path, spec, foot):
    s = ss.make_scan(*foot, spec, seed=1, spacing=4.0, ppm=2.0)
    p = tmp_path / 'a_scan1_raw.obj'
    write_textured_obj(p, s['V'], s['F'], s['uv'], s['textures'][0])
    m = read_textured_obj(p)
    assert np.allclose(m['V'], s['V'], atol=1e-4) and (m['F'] == s['F']).all()
    assert np.allclose(m['uv'], s['uv'], atol=1e-5) and m['textures'][0].shape == s['textures'][0].shape and (m['textures'][0] == s['textures'][0]).all()


def test_obj_without_texture_and_with_quads(tmp_path):
    p = tmp_path / 'q.obj'
    p.write_text('v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\nf -4 -3 -2\n')
    m = read_textured_obj(p)
    assert m['F'].shape == (3, 3) and m['uv'] is None and all(t is None for t in m['textures'])


def test_ground_plane_is_found_and_oriented_to_the_foot(scan):
    plane = sr.fit_ground_plane(scan['V'], scan['F'])
    up = scan['truth']['R'] @ np.array([0.0, 0.0, 1.0])
    assert plane['normal'] @ up > 1 - 1e-9 and plane['rms'] < 1e-6
    origin_scanner = scan['truth']['t']                                       # S1 origin lies in the ground
    assert abs((origin_scanner - plane['point']) @ plane['normal']) < 1e-6


def test_color_registration_recovers_the_pose(scan, spec):
    r = sr.register_scan(scan, spec, tiers=('color',), ppm=6.0)
    assert r['ok'] and r['registration']['tier'] == 'color'
    est = r['V'][foot_rows(scan)]
    assert np.abs(est - scan['foot_s1']).max() < 0.1                          # mm: the detector's accuracy on the rendered top view
    reg = r['registration']
    assert reg['n_points'] >= 60 and set(reg['blocks']) == {'TL', 'TR', 'BL', 'BR'} and reg['rms'] < 0.3 and abs(reg['scale'] - 1.0) < 1e-3
    chk = sref.scale_check(reg)
    assert chk['ok'] and not chk['flag'] and max(abs(d) for d in chk['dev_mm']) < 0.05


def test_scanner_scale_error_is_reported_not_applied(spec, foot):
    s = ss.make_scan(*foot, spec, seed=4, spacing=2.0, ppm=6.0, scale=1.003)
    r = sr.register_scan(s, spec, tiers=('color',), ppm=6.0)
    assert r['ok'] and abs(r['registration']['scale'] - 1.0 / 1.003) < 5e-4 or abs(r['registration']['scale'] - 1.003) < 5e-4
    chk = sref.scale_check(r['registration'])
    assert chk['flag'] and abs(chk['dev_mm'][0]) > 0.3                        # 150 mm * 0.3 % = 0.45 mm


def test_right_foot_keeps_its_chirality(spec, foot):
    Vr, Fr = mirror_y(*foot)
    s = ss.make_scan(Vr, Fr, spec, seed=5, spacing=2.0, ppm=6.0)
    r = sr.register_scan(s, spec, tiers=('color',), ppm=6.0)
    assert r['ok'] and np.abs(r['V'][foot_rows(s)] - s['foot_s1']).max() < 0.1       # a mirrored fit could not do this


@pytest.mark.parametrize('kind', ['holes', 'cones'])
def test_marker_tiers_without_texture(spec, foot, kind):
    s = ss.make_scan(*foot, spec, seed=6, spacing=2.0, ppm=2.0, markers=MARKERS, marker_kind=kind, texture=False, other_foot=True)
    r = sr.register_scan(dict(s, uv=None, textures=[None]), spec, tiers=(kind,), marker_xy_s1=MARKERS)
    assert r['ok'] and r['registration']['rms'] < 0.05 and not r['registration']['ambiguous']
    assert np.abs(r['V'][foot_rows(s)] - s['foot_s1']).max() < 0.05


def test_colour_tier_falls_through_to_holes_when_the_mesh_has_no_texture(spec, foot):
    s = ss.make_scan(*foot, spec, seed=7, spacing=2.0, ppm=2.0, markers=MARKERS, marker_kind='holes', texture=False)
    r = sr.register_scan(dict(s, uv=None, textures=[None]), spec, tiers=('color', 'holes', 'cones'), marker_xy_s1=MARKERS)
    assert r['ok'] and [a['tier'] for a in r['attempts']] == ['color', 'holes'] and r['registration']['tier'] == 'holes'


def test_no_registration_without_markers_or_texture(spec, foot):
    s = ss.make_scan(*foot, spec, seed=8, spacing=3.0, ppm=2.0, texture=False)
    r = sr.register_scan(dict(s, uv=None, textures=[None]), spec)
    assert not r['ok'] and r['V'] is None and len(r['attempts']) == 3


def test_symmetric_marker_arrangement_is_flagged_ambiguous():
    sq = np.array([[0.0, 0.0], [200.0, 0.0], [200.0, 280.0], [0.0, 280.0]])      # a rectangle fits itself turned by 180 degrees
    out = sr.register_points(sq + [3.0, 4.0], sq, tier='holes')
    assert out['ok'] and out['ambiguous']


def test_clean_scan_keeps_the_foot_on_the_liner_strip(scan, spec):
    r = sr.register_scan(scan, spec, tiers=('color',), ppm=6.0)
    Vc, Fc, info = sref.clean_scan(r['V'], scan['F'])
    assert info['ok'] and info['chosen']['on_strip'] > 1000 and info['floor_remnant_faces'] == 0
    assert Vc[:, 0].max() < 180.0 and np.ptp(Vc[:, :2], axis=0).max() > 200.0     # the second foot, 270 mm to the side, is gone
    assert Vc[:, 2].min() >= -0.01


def test_process_scan_sizes_equal_the_direct_measurement(scan, spec):
    r = sref.process_scan('memory', 'L', spec=spec, mesh=scan, tiers=('color',), ppm=6.0)
    assert r['ok'] and r['s1_complete']
    Vc, Fc = r['mesh']
    m = sref.measure_scan(Vc, Fc, 'L')
    assert r['sizes']['FL'] == m['sizes']['FL']
    assert r['floor_offset'] == pytest.approx(m['floor_offset'])
    assert {'FL', 'FW', 'BG', 'IG', 'IG_GB', 'IH', 'HW', 'AL'} <= set(r['sizes'])
    assert 'mesh_open_bottom' in r['flags'] and r['open_bottom']['rule'] == 'z_arch'


def test_pipeline_reproduces_the_sizes_of_the_foot_in_its_true_pose(scan, spec):
    """The scan is registered, cleaned and measured; the same cleaning and measurement on the scan put into the true S1 frame (the inverse of the generator's motion) gives the same sizes: lengths and
    heights to 0.05 mm, the girths of the open rules (sensitive to the height of the contact band) to 0.5 mm."""
    r = sref.process_scan('memory', 'L', spec=spec, mesh=scan, tiers=('color',), ppm=6.0)
    X = (scan['V'] / scan['truth']['scale'] - scan['truth']['t']) @ scan['truth']['R']
    Vc0, Fc0, _ = sref.clean_scan(X, scan['F'])
    ref = sref.measure_scan(Vc0, Fc0, 'L')['sizes']
    assert set(ref) == set(r['sizes'])
    for k, v in ref.items():
        assert r['sizes'][k] == pytest.approx(v, abs=0.5 if k in ('BG', 'BG_allproj', 'IG', 'IG_GB') else 0.05), k


def test_reference_from_scans_flags():
    mk = lambda fl, fw: dict(ok=True, sizes={'FL': fl, 'FW': fw, 'BG': 230.0})
    ok = sref.reference_from_scans([mk(250.0, 95.0), mk(250.2, 95.1), mk(250.1, 94.9)])
    assert ok['n'] == 3 and ok['flags'] == [] and ok['mean']['FL'] == pytest.approx(250.1) and ok['range']['FL'] == pytest.approx(0.2) and ok['sd']['FW'] == pytest.approx(0.1)
    unstable = sref.reference_from_scans([mk(250.0, 95.0), mk(250.7, 95.1), mk(250.1, 94.9)])
    assert 'reference_unstable' in unstable['flags']
    few = sref.reference_from_scans([mk(250.0, 95.0), dict(ok=False), mk(250.1, 94.9)])
    assert few['n'] == 2 and 'fewer_than_3_scans' in few['flags']


def test_hand_table_reader(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = '4_手测记录'
    ws.append(['受试者ID', '左右脚', '代码', '测量项', '第1次', '第2次', '第3次'])
    ws.append(['P01', 'L', 'FL', '足长', 250.0, 250.5, 250.0])
    ws.append(['P01', 'L', 'IG', '足背围', 240.0, 241.0, 240.5])
    ws.append(['P01', 'L', 'IG_GB', '跗围', 250.0, 255.0, 252.0])                  # range 5 mm: retake
    ws.append(['P01', 'L', 'BG', '跖围', None, None, None])                         # nothing entered: skipped
    ws.append(['P01', 'R', 'FW', '足宽', 95.0, 95.0, 98.0])                         # range 3 mm > 2: retake
    p = tmp_path / 't.xlsx'
    wb.save(p)
    t = sref.read_hand_table(p)
    assert set(t) == {('P01', 'L'), ('P01', 'R')} and 'BG' not in t[('P01', 'L')]
    fl, ig, gb = t[('P01', 'L')]['FL'], t[('P01', 'L')]['IG'], t[('P01', 'L')]['IG_GB']
    assert fl['mean'] == pytest.approx(250.1667, abs=1e-3) and not fl['retake'] and 'sigma_ref' not in fl
    assert ig['sd'] == pytest.approx(0.5) and ig['sigma_ref'] == 1.0 and not ig['retake']             # SD below 1 mm: the floor of the tape sigma
    assert gb['retake'] and gb['sigma_ref'] == pytest.approx(np.std([250.0, 255.0, 252.0], ddof=1))
    assert t[('P01', 'R')]['FW']['retake']


def test_caliper_sheet_reader_and_spacing(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = '7_标定纸核对'
    for _ in range(11):
        ws.append([])
    ws.append(['左上方块 外框边长（水平）', 30, 30.01, 30.0])
    ws.append(['（必填）左上方块左边缘 → 右上方块左边缘', 150, 149.8, 150.0])
    ws.append(['（必填）左上方块上边缘 → 左下方块上边缘', 237, 237.2, 237.0])
    p = tmp_path / 'c.xlsx'
    wb.save(p)
    sheet = sref.read_caliper_sheet(p)
    assert sheet['左上方块 外框边长（水平）']['mean'] == pytest.approx(30.005)
    assert sref.spacing_from_sheet(sheet) == (pytest.approx(149.9), pytest.approx(237.1))
    assert sref.spacing_from_sheet({}) == (150.0, 237.0)
