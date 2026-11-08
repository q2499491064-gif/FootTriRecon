"""Scoring of the top-view forefoot items (scripts/acceptance_forefoot_items.py): a block foot with five toe lobes, its own render as the photo -> no error against the main reference;
merged toes of the scan leave the group out of the D12 line; the 80 % line; failed registration and missing photo values; the blind two-step toe check; the A2 registration
rule; undeterminable above 30 % left out; the two report columns all / without photo_length_implausible (no group left out by it)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import acceptance_forefoot_items as A  # noqa: E402
from test_direct_measure import look_at  # noqa: E402

FL = 250.0
TOES = ((-30.0, 0.0), (-8.0, 5.0), (8.0, 10.0), (22.0, 17.0), (34.0, 25.0))           # (x, set back from the front) of the toe lobes, right foot: medial = -x; hallux first


def block_foot(merged=False, height=20.0, cell=1.0, toes=True):
    """Right foot along +y (heel at y = 0), medial side towards -x: an ellipse body plus five toe discs, extruded to `height` (top faces and side walls on a `cell` mm grid)."""
    px = 0.25
    W, H = int(140 / px), int((FL + 20) / px)
    img = np.zeros((H, W), np.uint8)
    to = lambda x, y: (int(round((x + 70) / px)), int(round(y / px)))               # noqa: E731
    cv2.ellipse(img, to(0.0, 115.0), (int(48 / px), int(115 / px)), 0, 0, 360, 255, -1)
    centres = [(x, FL - back - (11.0 if k == 0 else 7.0)) for k, (x, back) in enumerate(TOES)] if toes else []
    if toes:
        cv2.fillPoly(img, [np.array([to(-46.0, 120.0), to(46.0, 120.0), to(TOES[-1][0], centres[-1][1]), *[to(x, y) for x, y in centres[::-1]], to(TOES[0][0] - 6.0, centres[0][1])], np.int32)], 255)
    for k, (x, y) in enumerate(centres):
        cv2.circle(img, to(x, y), int((11.0 if k == 0 else 7.0) / px), 255, -1)
    if merged:                                                                       # fill the cleft between hallux and second toe
        cv2.rectangle(img, to(TOES[0][0], FL - 40.0), to(TOES[1][0], FL - TOES[1][1] - 0.5), 255, -1)
    n = int(round(cell / px))
    grid = cv2.resize(img, (W // n, H // n), interpolation=cv2.INTER_AREA) > 127
    V, F = [], []
    idx = {}

    def v(i, j, z):
        k = (i, j, z)
        if k not in idx:
            idx[k] = len(V)
            V.append((i * cell - 70.0, j * cell, z))
        return idx[k]

    gh, gw = grid.shape
    for j in range(gh):
        for i in range(gw):
            if not grid[j, i]:
                continue
            a, b, c, d = v(i, j, height), v(i + 1, j, height), v(i + 1, j + 1, height), v(i, j + 1, height)
            F += [(a, b, c), (a, c, d)]
            for di, dj, e0, e1 in ((-1, 0, (i, j + 1), (i, j)), (1, 0, (i + 1, j), (i + 1, j + 1)), (0, -1, (i, j), (i + 1, j)), (0, 1, (i + 1, j + 1), (i, j + 1))):
                ii, jj = i + di, j + dj
                if 0 <= ii < gw and 0 <= jj < gh and grid[jj, ii]:
                    continue
                p, q, r_, s = v(*e0, 0.0), v(*e1, 0.0), v(*e1, height), v(*e0, height)
                F += [(p, q, r_), (p, r_, s)]
    return np.array(V, float), np.array(F, int)


def top_camera(tilt_deg=6.0):
    t = np.radians(tilt_deg)
    target = np.array([0.0, 140.0, 0.0])
    centre = target + 460.0 * np.array([0.0, -np.sin(t), np.cos(t)])
    cam = look_at(centre, target, size=(2400, 2400), f=2000.0, up=(0.0, 1.0, 0.0))
    return cam


def write_group(tmp, name, V, F, cam, photo_mask=None, **extra):
    obj = tmp / f'{name}.obj'
    with open(obj, 'w') as fh:
        fh.writelines(f'v {x} {y} {z}\n' for x, y, z in V)
        fh.writelines(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in F)
    mask = A.render_mask(V, F, cam) if photo_mask is None else photo_mask
    cv2.imwrite(str(tmp / f'{name}.png'), mask)
    g = dict(group=name, subject='PX', side='right', top_mask=f'{name}.png', scan_mesh=f'{name}.obj', scan_units='mm', registration=dict(rectangle_sd_mm=0.8, rectangle_vs_ink_mm=1.0, flags=[]),
             top_camera=dict(K=cam.K.tolist(), dist=None, R=cam.R.tolist(), t=cam.t.tolist(), width=cam.size[0], height=cam.size[1]),
             frame=dict(pternion=[0.0, 0.0], axis=[0.0, 1.0], FL=FL))
    g.update(extra)
    return g


@pytest.fixture(scope='module')
def foot():
    return block_foot()


def test_the_photo_that_is_the_render_of_the_scan_has_no_error_against_the_main_reference(tmp_path, foot):
    V, F = foot
    cam = top_camera()
    g = write_group(tmp_path, 'g1', V, F, cam)
    r = A.score_group(str(tmp_path), g, 15.0, False)
    assert np.isfinite(r['main']['D12']) and r['main']['D12'] > 2.0 and r['toe_type']['main'] == 'egyptian'
    assert abs(r['errors']['D12']) < 1e-9 and abs(r['errors']['HVa']) < 1e-9 and r['outline_rms_main'] < 1e-9
    assert not r['scan_toes_merged'] and r['silhouette_iou'] > 0.999 and abs(r['top_tilt_deg'] - 6.0) < 1e-6 and r['registration_ok']
    assert r['errors_ortho']['D12'] is not None                                                   # the perspective residual is reported beside it
    assert abs(r['ortho']['D12'] - (TOES[1][1] - TOES[0][1])) < 1.5                                # the toe geometry: hallux 5 mm ahead


def test_merged_toes_of_the_scan_leave_the_group_out_of_the_d12_line(tmp_path, foot):
    cam = top_camera()
    Vm, Fm = block_foot(merged=True)
    g = write_group(tmp_path, 'gm', Vm, Fm, cam)
    r = A.score_group(str(tmp_path), g, 15.0, False)
    assert not r['scan_toes_merged_auto'] and r['toe_spacing_wide'] and not r['scan_toes_merged']        # the third toe passes for the second: only a prompt for the visual check
    rv = A.score_group(str(tmp_path), dict(g, group='gv'), 15.0, True)                          # the blind visual check says merged: merged, and the disagreement is recorded
    assert rv['scan_toes_merged'] and not rv['scan_toes_merged_auto'] and rv['visual_disagrees']
    Vn, Fn = block_foot(toes=False)                                                              # no toe tips at all: the automatic rule
    rn = A.score_group(str(tmp_path), write_group(tmp_path, 'gn', Vn, Fn, cam), 15.0, False)
    assert rn['scan_toes_merged'] and rn['scan_toes_merged_auto'] and rn['visual_disagrees']
    V, F = foot
    r1 = A.score_group(str(tmp_path), write_group(tmp_path, 'g1', V, F, cam), 15.0, False)
    assert not r1['toe_spacing_wide']
    s = A.summarize([r, rv, rn, r1, dict(r1, group='g2')])
    d = s['D12']
    assert d['n'] == 3 and set(d['scan_toes_merged']) == {'gv', 'gn'} and d['toe_spacing_wide'] == ['gm', 'gv'] and set(d['visual_disagrees']) == {'gv', 'gn'}
    assert d['excluded'] == 2 and d['paired'] == 5 and d['verdict'] == 'undeterminable'                 # 2 of 5 left out > 30 %


def _row(name, e, reg=True):
    return dict(group=name, subject='PX', side='right', z0=15.0, registration_ok=reg, registration_flags=[] if reg else ['registration_sd_gt_1_5mm'], scan_toes_merged=False,
                reference_unavailable=False, visual_disagrees=None, errors={k: (e if k == 'D12' else 0.0) for k in A.ITEMS}, errors_ortho={k: 0.0 for k in A.ITEMS},
                photo={'D12': 1.0, 'HVm': 1.0}, ortho={'HVm_heel': 1.0}, outline_rms_main=0.5, outline_rms_ortho=0.6, toe_type=dict(photo='square', main='square', ortho='square'))


def test_the_d12_line_counts_failed_groups_and_skips_failed_registrations():
    rows = [_row(f'g{k}', 0.5) for k in range(8)] + [_row('g8', 2.5), _row('g9', None), _row('gx', 9.0, reg=False)]
    s = A.summarize(rows)
    d = s['D12']
    assert d['n'] == 10 and d['passed'] == 8 and d['verdict'] == 'passed' and d['no_photo_value'] == ['g9'] and list(d['registration_failed']) == ['gx']
    lo, hi = d['wilson95']
    assert 0.49 < lo < 0.50 and 0.94 < hi < 0.95                                                # Wilson 95 % of 8 / 10
    rows[0]['errors']['D12'] = -2.01
    assert A.summarize(rows)['D12']['verdict'] == 'not passed'                                  # 7 / 10 < 80 %
    assert s['report_only']['HVa']['development_set_not_passed'] and not s['report_only']['W80']['development_set_not_passed']
    rows = [_row(f'g{k}', 0.5) for k in range(7)] + [_row(f'x{k}', 0.5, reg=False) for k in range(3)]
    assert A.summarize(rows)['D12']['verdict'] == 'passed'                                      # 3 of 10 left out: not more than 30 %, judged on the 7
    rows.append(_row('x3', 0.5, reg=False))
    assert A.summarize(rows)['D12']['verdict'] == 'undeterminable'                              # 4 of 11 left out > 30 %


def test_the_a2_registration_rule():
    ok = lambda r: A.registration_status(dict(group='g', registration=r))                       # noqa: E731
    assert ok(dict(rectangle_sd_mm=1.5, rectangle_vs_ink_mm=3.0)) == (True, [])
    assert ok(dict(rectangle_sd_mm=1.51, rectangle_vs_ink_mm=1.0)) == (False, ['registration_sd_gt_1_5mm'])
    assert ok(dict(rectangle_sd_mm=0.9, rectangle_vs_ink_mm=3.2)) == (False, ['rectangle_vs_ink_gt_3mm'])
    assert ok(dict(rectangle_sd_mm=0.9, rectangle_vs_ink_mm=None)) == (True, ['registration_single_method'])
    assert ok(dict(rectangle_sd_mm=None, rectangle_vs_ink_mm=None, ink_only=True)) == (True, ['registration_single_method'])
    with pytest.raises(ValueError):
        ok(dict(rectangle_sd_mm=None, rectangle_vs_ink_mm=None))
    with pytest.raises(ValueError):
        A.registration_status(dict(group='g'))


def test_two_steps_the_toe_check_is_blind_to_the_photo(tmp_path, foot):
    V, F = foot
    cam = top_camera(3.0)
    g = write_group(tmp_path, 'g1', V, F, cam)
    (tmp_path / 'pairs.json').write_text(json.dumps(dict(groups=[g])))
    (tmp_path / 'g1.png').rename(tmp_path / 'g1_hidden.png')                                     # step 1 must run without any photo mask
    A.main(['--stage', 'toe-check', '--pairs', str(tmp_path / 'pairs.json'), '--out', str(tmp_path / 'out')])
    tc_path = tmp_path / 'out' / 'toe_check.json'
    tc = json.load(open(tc_path, encoding='utf-8'))
    assert tc['groups']['g1']['visual_toes_merged'] is None and not tc['groups']['g1']['scan_toes_merged_auto'] and (tmp_path / 'out' / 'toe_check_png' / 'g1.png').exists()
    (tmp_path / 'g1_hidden.png').rename(tmp_path / 'g1.png')
    with pytest.raises(SystemExit):                                                              # not filled in
        A.main(['--stage', 'score', '--toe-check', str(tc_path), '--pairs', str(tmp_path / 'pairs.json'), '--out', str(tmp_path / 'out')])
    tc['groups']['g1']['visual_toes_merged'] = False
    tc_path.write_text(json.dumps(tc))
    with pytest.raises(SystemExit):                                                              # another z0 than step 1
        A.main(['--stage', 'score', '--toe-check', str(tc_path), '--pairs', str(tmp_path / 'pairs.json'), '--out', str(tmp_path / 'out'), '--z0', '10'])
    A.main(['--stage', 'score', '--toe-check', str(tc_path), '--pairs', str(tmp_path / 'pairs.json'), '--out', str(tmp_path / 'out')])
    doc = json.load(open(tmp_path / 'out' / 'forefoot_items.json', encoding='utf-8'))
    assert doc['summary']['D12']['passed'] == 1 and doc['summary']['z0'] == 15.0 and doc['summary']['D12']['verdict'] == 'passed'
    assert 'D12 (judged)' in (tmp_path / 'out' / 'forefoot_items.md').read_text(encoding='utf-8')
    (tmp_path / 'pairs.json').write_text(json.dumps(dict(groups=[dict(g, visual_toes_merged=False)])))
    with pytest.raises(SystemExit):                                                              # the visual judgement may not sit in pairs.json
        A.main(['--stage', 'toe-check', '--pairs', str(tmp_path / 'pairs.json'), '--out', str(tmp_path / 'out2')])


def test_photo_length_implausible_splits_the_report_and_leaves_no_group_out(tmp_path, foot):
    V, F = foot
    cam = top_camera()
    g = write_group(tmp_path, 'g1', V, F, cam)
    r = A.score_group(str(tmp_path), g, 15.0, False)
    assert r['photo_length_implausible'] is False
    gf = dict(g, group='gf', registration=dict(g['registration'], flags=['photo_length_implausible', 'completion_nominal_fallback']))
    rf = A.score_group(str(tmp_path), gf, 15.0, False)
    assert rf['photo_length_implausible'] is True and rf['registration_ok']                     # a split, not a registration failure
    with pytest.raises(ValueError):
        A.score_group(str(tmp_path), dict(g, registration=dict(rectangle_sd_mm=0.8, rectangle_vs_ink_mm=1.0)), 15.0, False)
    rows = [_row(f'g{k}', 0.5) for k in range(7)] + [dict(_row('f1', 5.0), photo_length_implausible=True), dict(_row('f2', 6.0), photo_length_implausible=True)]
    s = A.summarize(rows)
    assert s['D12']['n'] == 9 and s['D12']['passed'] == 7 and s['D12']['verdict'] == 'not passed'                  # the verdict: all groups
    w = s['split']['without_flag']
    assert s['split']['flagged'] == ['f1', 'f2'] and w['D12']['n'] == 7 and w['D12']['verdict'] == 'passed'
    md = A.markdown([dict(r, top_tilt_deg=8.0, silhouette_iou=0.9) for r in rows], s, '')
    assert 'without `photo_length_implausible`' in md and '| D12 passed / judged (share), bias / SD | 7 / 9 (78%)' in md and md.index('Two columns') < md.index('## Report only') and md.count('photo_length_implausible |') == 2
