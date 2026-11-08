"""The scalar edge bias b taken off the masks of the B4 runs (v2 item 1): pixel scale of b per view, the gate and the file, the sub-pixel erosion of the silhouettes, the per-view mask draw and the effect on FL / FW.
The v2 candidate "ends only": b_end in the file, the offset field of the two end classes, the silhouette eroded by a field, and B4 with the ends moved and the sides left."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from direct_measure import edge_bias as eb  # noqa: E402
from direct_measure.contours import contour_from_mask  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.uncertainty import McConfig, draw_inputs  # noqa: E402
from test_direct_measure import look_at as scene_look_at, render, synthetic_foot  # noqa: E402
from test_edge_bias import look_at  # noqa: E402


# --------------------------------------------------------------------------------------------------------------------------------- pixel scale of b

def test_b_in_pixels_follows_the_distance_of_every_camera_to_the_foot():
    cams = [look_at(35, 20, dist=500.0), look_at(45, 140, dist=750.0), look_at(55, 260, dist=500.0)]          # target (0, 0, 30), f = 1500
    assert np.allclose(eb.foot_centre(cams), [0.0, 0.0, 30.0], atol=1e-6)
    assert np.allclose(eb.px_per_mm_views(cams), [3.0, 2.0, 3.0], atol=1e-6)
    assert np.allclose(eb.view_px(cams, 0.5), [1.5, 1.0, 1.5], atol=1e-6)
    assert np.allclose(eb.view_px(cams, -0.4), [-1.2, -0.8, -1.2], atol=1e-6)


# --------------------------------------------------------------------------------------------------------------------------------- the file and its gate

FOOT_OK = dict(schema=eb.FOOT_DECISION_SCHEMA, b_allowed=True, reasons=[])                                    # the verdict of the foot over its photo groups (scripts/b_foot_decision.py): b allowed


def test_the_gate_of_b_is_a_registration_sd_of_1_5_mm_for_a_sheet_registration():
    ok = eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.2, foot_decision=FOOT_OK)
    assert ok['schema'] == eb.EDGE_BIAS_SCHEMA and ok['b_mm'] == 0.6 and ok['sigma_edge_mm'] == 0.9 and ok['registration'] == 'sheet'
    eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.5, foot_decision=FOOT_OK)                                 # the limit itself is allowed
    for sd in (1.51, 3.0):
        with pytest.raises(ValueError, match='not allowed'):
            eb.edge_bias_record(0.6, 0.9, registration_sd_mm=sd, foot_decision=FOOT_OK)
    with pytest.raises(ValueError, match='registration SD'):
        eb.edge_bias_record(0.6, 0.9, foot_decision=FOOT_OK)                                                  # a sheet registration without its SD
    eb.edge_bias_record(0.53, 0.90, registration='dataset')                                               # Foot3D: co-registered by the dataset, no SD, no verdict of a foot


def test_a_sheet_registration_needs_the_verdict_of_its_foot_and_the_verdict_must_allow_b():
    with pytest.raises(ValueError, match='verdict of its foot'):
        eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.2)                                             # no verdict
    with pytest.raises(ValueError, match='verdict of its foot'):
        eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.2, foot_decision=dict(b_allowed=True))         # not the schema
    no = dict(FOOT_OK, b_allowed=False, reasons=['b4_hull_check_failed:1/blue2.obj', 'no_group_passed_the_b4_hull_check'])
    with pytest.raises(ValueError, match='the foot has no b: b4_hull_check_failed:1/blue2.obj'):
        eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.2, foot_decision=no)
    assert eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.2, foot_decision=FOOT_OK)['foot_decision'] == FOOT_OK


def test_a_file_that_was_edited_past_the_gate_is_refused_when_a_runner_reads_it(tmp_path):
    p = tmp_path / 'b.json'
    rec = eb.edge_bias_record(0.6, 0.9, registration_sd_mm=1.2, foot_decision=FOOT_OK)
    p.write_text(json.dumps(rec), encoding='utf-8')
    assert eb.load_edge_bias(str(p))['b_mm'] == 0.6
    for edit in (dict(registration_sd_mm=2.0), dict(registration_sd_mm=None), dict(schema='other/1'), dict(registration='scan'), dict(foot_decision=None), dict(foot_decision=dict(FOOT_OK, b_allowed=False))):
        p.write_text(json.dumps(dict(rec, **edit)), encoding='utf-8')
        with pytest.raises(ValueError):
            eb.load_edge_bias(str(p))


def test_the_offsets_of_the_runs_are_b_and_sigma_edge_in_pixels_per_view():
    cams = [look_at(35, 20, dist=500.0), look_at(45, 140, dist=750.0), look_at(55, 260, dist=500.0)]
    off, sig = eb.edge_offset_px(cams, eb.edge_bias_record(0.5, 0.8, registration_sd_mm=1.0, foot_decision=FOOT_OK))
    assert np.allclose(off, [1.5, 1.0, 1.5]) and np.allclose(sig, [2.4, 1.6, 2.4])


def test_make_edge_bias_file_writes_the_record_and_refuses_what_the_gate_refuses(tmp_path, monkeypatch, capsys):
    import make_edge_bias_file as mk
    out = tmp_path / 'edge_bias.json'

    def run(*argv):
        monkeypatch.setattr(sys, 'argv', ['make_edge_bias_file.py', *argv])
        mk.main()

    ok_file, no_file = tmp_path / 'foot_ok.json', tmp_path / 'foot_no.json'
    ok_file.write_text(json.dumps(FOOT_OK), encoding='utf-8')
    no_file.write_text(json.dumps(dict(FOOT_OK, b_allowed=False, reasons=['no_group_passed_the_b4_hull_check'])), encoding='utf-8')
    run('--b-mm', '0.62', '--sigma-edge-mm', '0.91', '--registration-sd-mm', '1.1', '--foot-decision', str(ok_file), '--source', 'P01 blue2', '--out', str(out))
    rec = json.loads(out.read_text(encoding='utf-8'))
    assert rec['foot_decision']['b_allowed'] is True and rec['b_mm'] == 0.62 and rec['sigma_edge_mm'] == 0.91 and rec['registration_sd_mm'] == 1.1 and rec['source']['text'] == 'P01 blue2'
    src = tmp_path / 'b_result.json'
    src.write_text(json.dumps(dict(b_mm=-0.3, sigma_edge_mm=0.7)), encoding='utf-8')
    run('--b-json', str(src), '--registration', 'dataset', '--out', str(out))
    assert json.loads(out.read_text(encoding='utf-8'))['registration'] == 'dataset' and json.loads(out.read_text(encoding='utf-8'))['source']['b_json'] == 'b_result.json'
    out.unlink()
    with pytest.raises(SystemExit, match='not allowed'):
        run('--b-mm', '0.6', '--sigma-edge-mm', '0.9', '--registration-sd-mm', '2.2', '--foot-decision', str(ok_file), '--out', str(out))
    with pytest.raises(SystemExit, match='the foot has no b'):
        run('--b-mm', '0.6', '--sigma-edge-mm', '0.9', '--registration-sd-mm', '1.1', '--foot-decision', str(no_file), '--out', str(out))      # the SD is fine, the foot is not
    with pytest.raises(SystemExit, match='verdict of its foot'):
        run('--b-mm', '0.6', '--sigma-edge-mm', '0.9', '--registration-sd-mm', '1.1', '--out', str(out))                                       # a sheet registration without the verdict
    with pytest.raises(SystemExit):
        run('--b-mm', '0.6', '--sigma-edge-mm', '0.9', '--out', str(out))                                 # neither an SD nor 'dataset'
    assert not out.exists()


# --------------------------------------------------------------------------------------------------------------------------------- silhouettes and draws

def disk_silhouette():
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (150, 100), 40, 255, -1)
    return Silhouette(m, pad=20)


def test_a_silhouette_is_eroded_by_a_fraction_of_a_pixel_and_the_original_is_kept():
    sil = disk_silhouette()
    pts = np.array([[190.0, 100.0], [189.0, 100.0]])                                                          # the edge lies at x = 190.5: these points are 1.0 and 1.41 px inside
    base = sil.signed_distance(pts)
    er = sil.eroded(1.2)
    assert np.allclose(base, [1.0, np.sqrt(2.0)], atol=0.05)
    assert np.allclose(er.signed_distance(pts), base - 1.2, atol=1e-5) and np.allclose(sil.signed_distance(pts), base)             # the original is not changed
    assert er.signed_distance(pts)[0] < 0 < er.signed_distance(pts)[1]                                       # 1.2 px: between the two points, not a whole pixel
    assert np.allclose(sil.eroded(-0.7).signed_distance(pts), base + 0.7, atol=1e-5)                         # negative: dilates
    uv = np.array([[190.0, 100.0], [150.0, 60.0]])
    assert np.allclose(er.outward_normals(uv), sil.outward_normals(uv), atol=1e-3)                          # the direction of the normals does not change
    cams = [look_at(35, 20), look_at(45, 140)]
    h = VisualHull(cams, [sil.eroded(0.3), sil.eroded(0.3)])
    assert np.allclose(h.sil[0].sd, sil.sd - 0.3)


def test_the_mask_draw_takes_one_sigma_per_view():
    cams = [look_at(35, 20), look_at(45, 140), look_at(55, 260)]
    contours = [np.zeros((4, 2)) for _ in cams]
    normals = [np.ones((4, 2)) / np.sqrt(2) for _ in cams]
    sig = np.array([2.4, 1.6, 2.4])
    _, _, sh = draw_inputs(cams, None, contours, normals, McConfig(seed=5, mask_sigma_px=tuple(sig)), np.random.default_rng(5), parts=('mask',))
    assert np.allclose(sh, sig * np.random.default_rng(5).normal(size=3))
    _, _, sh1 = draw_inputs(cams, None, contours, normals, McConfig(seed=5, mask_sigma_px=0.7), np.random.default_rng(5), parts=('mask',))
    assert np.allclose(sh1, 0.7 * np.random.default_rng(5).normal(size=3))                                   # a single number is still the same for all views


# --------------------------------------------------------------------------------------------------------------------------------- B4 on a synthetic foot

@pytest.fixture(scope='module')
def scene():
    parts, FL, FW = synthetic_foot(False)
    target = np.array([-6.0, 140.0, 25.0])
    size, f = (960, 540), 1100.0                                                                              # about 2.3-2.6 px/mm: a mm of b is only 2-3 px
    cams = [scene_look_at((40, 90, 440), target, size=size, f=f), scene_look_at((-420, 60, 260), target, size=size, f=f), scene_look_at((380, 100, 250), target, size=size, f=f)]
    masks = [render(parts, c) for c in cams]
    return cams, masks, [contour_from_mask(m) for m in masks]


def b4(scene, b_mm, mode='scalar'):
    import run_b4_direct as R
    cams, masks, contours = scene
    off = None if b_mm is None else eb.view_px(cams, b_mm)
    out = R.run(cams, masks, [c.copy() for c in contours], 1, ['top', 'medial', 'lateral'], None, 2, 0, None, components=False, edge_offset_px=off, edge_mode=mode)
    return out


def test_b_moves_both_fl_and_fw_by_about_twice_b_to_a_fraction_of_a_pixel(scene):
    base = b4(scene, None)
    zero = b4(scene, 0.0)
    assert zero['FL']['raw_estimate'] == base['FL']['raw_estimate'] and zero['FW']['raw_estimate'] == base['FW']['raw_estimate'] and zero['edge_bias']['offset_px'] == [0.0, 0.0, 0.0]
    assert 'edge_bias' not in base
    f0, w0 = base['FL']['raw_estimate'], base['FW']['raw_estimate']
    small = b4(scene, 0.2)                                                                                    # 0.5 px: a binary erosion would do nothing here (or a whole pixel)
    assert small['FL']['raw_estimate'] < f0 - 0.1 and small['FW']['raw_estimate'] < w0 - 0.1
    one = b4(scene, 1.0)
    dfl, dfw = one['FL']['raw_estimate'] - f0, one['FW']['raw_estimate'] - w0
    assert -2.4 < dfw < -1.4 and -2.4 < dfl < -1.0, (dfl, dfw)                                                # FL less than 2 b where the radius of an end sphere sits on its bound
    assert one['FL']['raw_estimate'] < small['FL']['raw_estimate'] and one['FW']['raw_estimate'] < small['FW']['raw_estimate']
    neg = b4(scene, -0.4)                                                                                     # b < 0: the mask was thin, it grows
    assert neg['FL']['raw_estimate'] > f0 + 0.2 and neg['FW']['raw_estimate'] > w0 + 0.2
    assert neg['edge_bias']['offset_px'] == pytest.approx(list(eb.view_px(scene[0], -0.4)))


# --------------------------------------------------------------------------------------------------------------------------------- v2 candidate "ends only"

def test_b_end_is_part_of_the_file_under_the_same_gate_and_needs_the_mode_ends():
    cams = [look_at(35, 20, dist=500.0), look_at(45, 140, dist=750.0), look_at(55, 260, dist=500.0)]          # 3.0, 2.0, 3.0 px/mm
    rec = eb.edge_bias_record(0.5, 0.8, registration_sd_mm=1.0, foot_decision=FOOT_OK, b_end_mm=-0.8)
    assert rec['b_end_mm'] == -0.8 and eb.check_edge_bias(rec) is rec
    off, sig = eb.edge_offset_px(cams, rec, 'ends')
    assert np.allclose(off, [-2.4, -1.6, -2.4]) and np.allclose(sig, [2.4, 1.6, 2.4])                           # b_end instead of b; the measured sigma_edge as before
    off_s, _ = eb.edge_offset_px(cams, rec)
    assert np.allclose(off_s, [1.5, 1.0, 1.5])                                                                   # the default reading is still the scalar b
    with pytest.raises(ValueError, match='b_end_mm'):
        eb.edge_offset_px(cams, eb.edge_bias_record(0.5, 0.8, registration_sd_mm=1.0, foot_decision=FOOT_OK), 'ends')
    with pytest.raises(ValueError, match='edge mode'):
        eb.edge_offset_px(cams, rec, 'sides')
    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match='finite'):
            eb.edge_bias_record(0.5, 0.8, registration_sd_mm=1.0, foot_decision=FOOT_OK, b_end_mm=bad)
    with pytest.raises(ValueError, match='not allowed'):
        eb.edge_bias_record(0.5, 0.8, registration_sd_mm=2.0, foot_decision=FOOT_OK, b_end_mm=-0.8)             # b_end has no b without the registration gate
    with pytest.raises(ValueError, match='verdict of its foot'):
        eb.edge_bias_record(0.5, 0.8, registration_sd_mm=1.0, b_end_mm=-0.8)
    assert eb.edge_bias_record(0.53, 0.9, registration='dataset', b_end_mm=-0.8)['registration'] == 'dataset'


def test_make_edge_bias_file_carries_b_end(tmp_path, monkeypatch):
    import make_edge_bias_file as mk
    out, ok_file, src = tmp_path / 'edge_bias.json', tmp_path / 'foot_ok.json', tmp_path / 'b_result.json'
    ok_file.write_text(json.dumps(FOOT_OK), encoding='utf-8')

    def run(*argv):
        monkeypatch.setattr(sys, 'argv', ['make_edge_bias_file.py', *argv])
        mk.main()
        return json.loads(out.read_text(encoding='utf-8'))

    rec = run('--b-mm', '0.18', '--sigma-edge-mm', '1.06', '--registration-sd-mm', '0.9', '--foot-decision', str(ok_file), '--b-end-mm', '-0.8', '--b-end-source', 'P01 half sums, 27 views', '--out', str(out))
    assert rec['b_mm'] == 0.18 and rec['b_end_mm'] == -0.8 and rec['source']['b_end'] == 'P01 half sums, 27 views'
    src.write_text(json.dumps(dict(b_mm=0.2, sigma_edge_mm=0.9, b_end_mm=-0.7)), encoding='utf-8')
    assert run('--b-json', str(src), '--registration-sd-mm', '0.9', '--foot-decision', str(ok_file), '--out', str(out))['b_end_mm'] == -0.7      # from the result file
    assert run('--b-json', str(src), '--registration-sd-mm', '0.9', '--foot-decision', str(ok_file), '--b-end-mm', '-0.9', '--out', str(out))['b_end_mm'] == -0.9   # the flag wins
    assert 'b_end_mm' not in run('--b-mm', '0.18', '--sigma-edge-mm', '1.06', '--registration-sd-mm', '0.9', '--foot-decision', str(ok_file), '--out', str(out))


def test_the_end_flags_pick_the_heel_and_the_toe_only():
    ids = np.array([eb.CLASS_ID[c] for c in ('heel', 'toe', 'medial', 'lateral', 'dorsal', 'contact')] + [0])
    assert eb.end_flags(ids).tolist() == [True, True, False, False, False, False, False]


def test_sample_field_is_bilinear_and_clamps_at_the_edge_of_the_image():
    f = np.arange(12, dtype=float).reshape(3, 4)                                                              # f(x, y) = 4 y + x
    got = eb.sample_field(f, np.array([[0.0, 0.0], [1.5, 0.5], [3.0, 2.0], [-5.0, -5.0], [10.0, 10.0]]))
    assert np.allclose(got, [0.0, 3.5, 11.0, 0.0, 11.0])


def test_the_end_offset_field_moves_the_flagged_points_and_blends_where_the_class_changes():
    xs = np.arange(20, 181)
    uv = np.stack([xs, np.full_like(xs, 50)], 1).astype(float)
    end = (xs < 60) | (xs > 140)
    sharp = eb.end_offset_field((100, 200), uv, end, 2.0, 0.0)
    assert sharp.shape == (100, 200) and sharp.dtype == np.float32
    assert np.allclose(sharp[50, [20, 30, 59, 141, 180]], 2.0) and np.allclose(sharp[50, [60, 100, 140]], 0.0)
    assert sharp[10, 30] == 2.0 and sharp[90, 100] == 0.0                                                      # a pixel takes the value of its nearest outline point
    soft = eb.end_offset_field((100, 200), uv, end, 2.0, 5.0)
    row = soft[50]
    assert np.allclose(row[[20, 30]], 2.0, atol=0.01) and np.allclose(row[[100]], 0.0, atol=0.01)              # far from the change: the sharp values
    assert 0.3 < row[60] < 1.7 and 0.3 < row[140] < 1.7                                                         # at the change: in between, no step
    assert np.all(np.diff(row[45:76]) <= 1e-6) and np.all(np.diff(row[125:156]) >= -1e-6)                      # and monotone across it
    assert np.allclose(eb.end_offset_field((100, 200), uv, end, -0.7, 0.0)[50, 30], -0.7)                       # b_end < 0 dilates
    assert eb.end_offset_field((10, 10), np.zeros((0, 2)), np.zeros(0, bool), 1.0, 2.0).max() == 0.0          # no outline: nothing moves
    assert eb.end_offset_field((100, 200), uv, np.zeros(len(uv), bool), 2.0, 5.0).max() == 0.0               # no end points: nothing moves


def test_a_silhouette_is_eroded_by_a_field_where_it_runs():
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (150, 100), 40, 255, -1)
    sil = Silhouette(m, pad=20)
    field = np.zeros(sil.shape, np.float32)
    field[:, 150:] = 1.2                                                                                       # the right half of the image only
    er = sil.eroded(field)
    pts = np.array([[190.0, 100.0], [110.0, 100.0]])                                                          # the right and the left edge of the disk
    base = sil.signed_distance(pts)
    assert np.allclose(er.signed_distance(pts), base - np.array([1.2, 0.0]), atol=1e-5)
    assert np.allclose(sil.signed_distance(pts), base)                                                        # the original is not changed
    assert np.allclose(sil.eroded(np.full(sil.shape, 0.4, np.float32)).sd, sil.sd - 0.4)                      # a constant field = the scalar
    with pytest.raises(ValueError, match='does not match'):
        sil.eroded(np.zeros((10, 10), np.float32))


def test_ends_only_moves_the_length_of_the_foot_and_leaves_the_width(scene):
    base = b4(scene, None)
    f0, w0 = base['FL']['raw_estimate'], base['FW']['raw_estimate']
    zero = b4(scene, 0.0, 'ends')
    assert zero['FL']['raw_estimate'] == pytest.approx(f0, abs=1e-6) and zero['FW']['raw_estimate'] == pytest.approx(w0, abs=1e-6)
    blk = zero['edge_bias']
    assert blk['mode'] == 'ends' and blk['offset_px'] == [0.0, 0.0, 0.0] and blk['ends']['taper_mm'] == eb.ENDS_TAPER_MM
    assert set(blk['ends']['views']) == {'top', 'medial', 'lateral'}
    for v in blk['ends']['views'].values():
        assert 0 < v['end_points'] < v['points']                                                              # the ends are a part of the outline, not all of it and not none
    assert not any(f.startswith('edge_ends_view_uncorrected') for f in zero['qc']['flags'])
    out = b4(scene, -0.8, 'ends')                                                                              # the mask is shorter than the scan by 0.8 mm at the ends: it grows there
    dfl, dfw = out['FL']['raw_estimate'] - f0, out['FW']['raw_estimate'] - w0
    sc = b4(scene, -0.8, 'scalar')
    sfl, sfw = sc['FL']['raw_estimate'] - f0, sc['FW']['raw_estimate'] - w0
    assert dfl > 0.4 and abs(dfw) < 0.3, (dfl, dfw)                                                           # FL grows by about b_end, FW stays
    assert dfl < sfl and abs(dfw) < 0.3 * abs(sfw), (dfl, dfw, sfl, sfw)                                       # less than the scalar reading in FL, and much less in FW
    pos = b4(scene, 0.6, 'ends')
    assert pos['FL']['raw_estimate'] < f0 - 0.2 and abs(pos['FW']['raw_estimate'] - w0) < 0.3                  # b_end > 0: the mask was fat at the ends: shorter, same width
    assert out['edge_bias']['offset_px'] == pytest.approx(list(eb.view_px(scene[0], -0.8)))
