"""Ink footprint from the photo straight above the liner paper (A7): synthetic photo = S1 page texture + painted ink print (ellipse + toes in the liner strip) + painted markers, warped by a known
perspective homography with blur, noise and uneven light."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from measurement import footprint_photo as fph
from measurement import synthetic_scan as ss

PPM = 10.0
DOTS = {'dot': [(9.0, 7.0), (201.0, 9.0), (7.0, 290.0), (203.0, 288.0)],            # board (x, y down the page), mm: 6 mm dots near the corners, outside the blocks
        'cone': [(9.0, 9.0), (201.0, 9.0), (9.0, 288.0), (201.0, 288.0)]}          # 15 mm cone bases (they must stay clear of the block squares, which start at 15 mm)


@pytest.fixture(scope='module')
def spec():
    from reconstruction.marked_a4_v2.board import load_board_spec
    return load_board_spec()


def paint(spec, markers=None, marker_kind='dot', ink_level=40, shift=(0.0, 0.0)):
    """Page texture (grey, PPM px/mm) with the ink print.  Returns (texture, truth dict in board mm)."""
    from reconstruction.marked_a4_v2.synthetic import render_texture
    tex, ppm, _ = render_texture(spec, ppm=PPM)
    tex = tex.copy()
    c = (105.0 + shift[0], 150.0 + shift[1])
    # the main print (a rotated ellipse, 90 x 220 mm) and five toes (circles of radius 4-6 mm) beyond its front
    cv2.ellipse(tex, (int(round(c[0] * ppm)), int(round(c[1] * ppm))), (int(round(45 * ppm)), int(round(110 * ppm))), 0, 0, 360, ink_level, -1, lineType=cv2.LINE_AA)
    toes = [(c[0] - 28, c[1] - 120, 7), (c[0] - 14, c[1] - 126, 6), (c[0], c[1] - 127, 5.5), (c[0] + 13, c[1] - 124, 5), (c[0] + 26, c[1] - 118, 4.5)]
    for x, y, r in toes:
        cv2.circle(tex, (int(round(x * ppm)), int(round(y * ppm))), int(round(r * ppm)), ink_level, -1, lineType=cv2.LINE_AA)
    area = float((tex[int(0 * ppm):, int(46 * ppm):int(164 * ppm)] < 128).sum() / ppm ** 2)
    # the diamonds are outside x 46-164 (blocks at x 15-45 and 165-195), so everything below 128 inside the strip is ink
    if markers is not None:
        for x, y in markers:
            if marker_kind == 'dot':
                cv2.circle(tex, (int(round(x * ppm)), int(round(y * ppm))), int(round(3 * ppm)), 120, -1, lineType=cv2.LINE_AA)
            else:
                cv2.circle(tex, (int(round(x * ppm)), int(round(y * ppm))), int(round(7.5 * ppm)), 150, -1, lineType=cv2.LINE_AA)
    return tex, dict(area=area)


def photograph(tex, seed=0, size=(3200, 3800), noise=3.0, tilt=0.12, blur=1.1, light=0.18):
    """Perspective view of the page: homography board mm -> px, with a mild tilt and a lens-free pinhole; returns (image BGR, H)."""
    rng = np.random.default_rng(seed)
    W, Hh = size
    ppm = PPM
    page = np.array([[0, 0], [210, 0], [210, 297], [0, 297]], float)
    s = 11.5                                                                          # px per mm in the photo
    cx, cy = W / 2, Hh / 2
    quad = np.array([[cx - 105 * s * (1 + tilt), cy - 148.5 * s * (1 - tilt)], [cx + 105 * s * (1 - tilt), cy - 148.5 * s * (1 + tilt * 0.4)],
                     [cx + 105 * s * (1 + tilt * 0.3), cy + 148.5 * s * (1 - tilt * 0.5)], [cx - 105 * s * (1 - tilt * 0.6), cy + 148.5 * s * (1 + tilt * 0.2)]])
    quad += rng.normal(0, 0, quad.shape)
    H = cv2.getPerspectiveTransform(page.astype(np.float32), quad.astype(np.float32)).astype(float)
    Ttex = np.diag([ppm, ppm, 1.0])                                                   # texture px = board mm * ppm (pixel centre convention differs by 0.5 px: neglected)
    img = cv2.warpPerspective(tex, H @ np.linalg.inv(Ttex), (W, Hh), flags=cv2.INTER_AREA, borderValue=90)
    img = cv2.GaussianBlur(img, (0, 0), blur).astype(np.float32)
    yy, xx = np.mgrid[:Hh, :W]
    img *= 1.0 + light * ((xx / W) - 0.5) + 0.5 * light * ((yy / Hh) - 0.5)
    img += rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), H


def truth_centroid_s1(tex):
    m = tex[:, int(46 * PPM):int(164 * PPM)] < 128
    yy, xx = np.nonzero(m)
    return np.array([(xx.mean() + int(46 * PPM) + 0.5) / PPM, -(yy.mean() + 0.5) / PPM])


def test_footprint_area_and_centroid_from_a_tilted_photo(spec):
    tex, tr = paint(spec)
    img, _ = photograph(tex, seed=1)
    r = fph.footprint_from_photo(img, spec, ppm=8.0)
    assert r['ok'], r
    assert r['flags'] == [], r['flags']
    fp = r['footprint']
    area = float(fp.mask.sum() * fp.res ** 2)
    assert abs(area / tr['area'] - 1.0) < 0.006, (area, tr['area'])
    yy, xx = np.nonzero(fp.mask)
    cen = np.array([fp.x0 + xx.mean() * fp.res, fp.y0 + yy.mean() * fp.res])
    assert np.linalg.norm(cen - truth_centroid_s1(tex)) < 0.25, (cen, truth_centroid_s1(tex))
    assert len(r['stats']['islands_mm2']) == 6                                         # the print and five toes


def test_footprint_is_expressed_in_y_up_s1_coordinates(spec):
    tex, _ = paint(spec, shift=(0.0, 0.0))
    img, _ = photograph(tex, seed=2)
    fp = fph.footprint_from_photo(img, spec, ppm=8.0)['footprint']
    at = lambda X, Y: fp.S[int(round((Y - fp.y0) / fp.res)), int(round((X - fp.x0) / fp.res))]
    assert at(105, -90) < 0                                                              # inside the print (board y 90)
    assert at(105, -8) > 0 and at(105, -285) > 0                                         # outside, at the top and at the bottom of the page
    top = fp.y0 + np.nonzero(fp.mask.any(1))[0].max() * fp.res
    assert abs(top - (-17.5)) < 0.6                                                      # the toes (board y 17.5 at the highest) face up the page: S1 Y = -17.5


def test_shifted_print_moves_the_footprint_by_the_shift(spec):
    t0, _ = paint(spec)
    t1, _ = paint(spec, shift=(6.0, -9.0))
    f0 = fph.footprint_from_photo(photograph(t0, seed=3)[0], spec)['footprint']
    f1 = fph.footprint_from_photo(photograph(t1, seed=3)[0], spec)['footprint']
    c = lambda f: np.array([f.x0 + np.nonzero(f.mask)[1].mean() * f.res, f.y0 + np.nonzero(f.mask)[0].mean() * f.res])
    d = c(f1) - c(f0)
    assert np.linalg.norm(d - np.array([6.0, 9.0])) < 0.2, d                         # board y -9 mm is S1 Y +9 mm


def test_low_contrast_and_empty_photos_are_flagged(spec):
    tex, _ = paint(spec, ink_level=205)
    r = fph.footprint_from_photo(photograph(tex, seed=4)[0], spec)
    assert 'footprint_low_contrast' in r['flags']
    from reconstruction.marked_a4_v2.synthetic import render_texture
    blank, _, _ = render_texture(spec, ppm=PPM)
    r = fph.footprint_from_photo(photograph(blank, seed=5)[0], spec)
    assert not r['ok'] and 'footprint_no_ink' in r['flags']


def test_no_board_in_the_photo_is_reported(spec):
    img = np.full((800, 1000, 3), 120, np.uint8)
    r = fph.footprint_from_photo(img, spec)
    assert not r['ok'] and 'board not found' in r['reason']


@pytest.mark.parametrize('kind,diam', [('dot', 6.0), ('cone', 15.0)])
def test_photo_markers_are_found_at_their_centres(spec, kind, diam):
    tex, _ = paint(spec, markers=DOTS[kind], marker_kind=kind)
    img, _ = photograph(tex, seed=6)
    rect = fph.rectify_page(img, spec, ppm=8.0)
    assert rect['ok']
    m = fph.find_photo_markers(rect, kind=kind)
    assert len(m['centres']) == 4
    truth = np.array([[x, -y] for x, y in DOTS[kind]])
    for c in m['centres']:
        assert np.min(np.linalg.norm(truth - c, axis=1)) < 0.2, c
    assert np.all(np.abs(m['diameters'] - diam) < 0.8)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- photo -> footprint -> scan sizes

def foot_scan_and_truth(spec):
    from measurement import scan_register as sr
    from measurement.foot_measure import measure_foot
    from measurement.synthetic_foot import make_foot
    V, F = make_foot(2.0)
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    scan = ss.make_scan(V, F[n[:, 2] >= -0.7], spec, seed=3, other_foot=True, spacing=2.0, ppm=6.0)       # no sole: a scan never sees under the foot
    return scan, V, F, measure_foot(scan['foot_s1'], F, footedness='left')


def ink_texture_of(fp, spec, ink_level=40):
    """Page texture (PPM px/mm) with the footprint `fp` (S1 frame) printed on the liner strip."""
    from reconstruction.marked_a4_v2.synthetic import render_texture
    tex = render_texture(spec, ppm=PPM)[0].copy()
    ys, xs = np.mgrid[0:tex.shape[0], int(46 * PPM):int(164 * PPM)]
    X, Y = (xs + 0.5) / PPM, -(ys + 0.5) / PPM
    j, i = np.round((X - fp.x0) / fp.res).astype(int), np.round((Y - fp.y0) / fp.res).astype(int)
    ok = (j >= 0) & (j < fp.mask.shape[1]) & (i >= 0) & (i < fp.mask.shape[0])
    ink = np.zeros(X.shape, bool)
    ink[ok] = fp.mask[i[ok], j[ok]]
    sub = tex[:, int(46 * PPM):int(164 * PPM)]
    sub[ink] = ink_level
    return tex


def test_ink_wall_suspect_withholds_the_arch_girths_and_leaves_bg(spec):
    from measurement.foot_measure import measure_foot
    from measurement.ink_section import Footprint, wall_suspect
    scan, V, F, truth = foot_scan_and_truth(spec)
    fp = Footprint.from_mesh_contact(scan['foot_s1'], F, 4.0)
    t = V[F]
    nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nz = nz[:, 2] / (np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) + 1e-12)
    Fo = F[nz >= -0.7]                                                                  # the faces of the scan: no sole
    ok = measure_foot(scan['foot_s1'], Fo, footedness='left', footprint=fp, open_bottom='auto')
    assert 'ink_wall_suspect' not in ok['qc']['flags'] and not ok['open_bottom']['withheld']
    assert not any(w['suspect'] for w in ok['open_bottom']['ink_wall'].values()) and np.isfinite(ok['IG']) and np.isfinite(ok['IG_GB'])
    # the same scan with a wall criterion that every section meets: the arch girths are taken away, BG and the sizes are not
    w = measure_foot(scan['foot_s1'], Fo, footedness='left', footprint=fp, open_bottom='auto', open_params=dict(wall_run_mm=0.0))
    assert 'ink_wall_suspect' in w['qc']['flags'] and w['open_bottom']['withheld'] == ['IG', 'IG_GB']
    assert np.isnan(w['IG']) and np.isnan(w['IG_GB']) and w['BG'] == ok['BG'] and w['FL'] == ok['FL']
    assert w['open_bottom']['girth_rim']['IG'] == ok['open_bottom']['girth_rim']['IG']
    assert wall_suspect(dict(run_mm=25.0, wall_rise_mm=0.0)) and wall_suspect(dict(run_mm=0.0, wall_rise_mm=1.5)) and not wall_suspect(dict(run_mm=14.7, wall_rise_mm=0.0))


def test_ink_footprint_gives_the_girths_of_the_closed_foot_and_beats_the_fallback(spec):
    from measurement import scan_reference as sref
    from measurement.ink_section import Footprint
    scan, V, F, truth = foot_scan_and_truth(spec)
    fp = Footprint.from_mesh_contact(scan['foot_s1'], F, 4.0)                          # the contact patch within z_footprint of the floor
    ink = sref.process_scan('memory', 'L', spec=spec, mesh=scan, tiers=('color',), ppm=6.0, footprint=fp)
    arch = sref.process_scan('memory', 'L', spec=spec, mesh=scan, tiers=('color',), ppm=6.0)
    assert ink['ok'] and ink['open_bottom']['footprint_source'] == 'ink' and arch['open_bottom']['footprint_source'] == 'none'
    for k in ('BG', 'IG', 'IG_GB'):
        assert abs(ink['sizes'][k] - truth[k]) < 0.8, (k, ink['sizes'][k], truth[k])
        assert abs(arch['sizes'][k] - truth[k]) > 5.0                                  # the z_arch fallback is far off on this foot: the ink print is what brings the girth back
    for k in ('FL', 'FW'):
        assert ink['sizes'][k] == pytest.approx(truth[k], abs=0.05)


def test_footprint_from_a_photo_of_the_print_gives_the_same_girths(spec):
    from measurement import scan_reference as sref
    from measurement.ink_section import Footprint
    scan, V, F, truth = foot_scan_and_truth(spec)
    fp0 = Footprint.from_mesh_contact(scan['foot_s1'], F, 4.0)
    img, _ = photograph(ink_texture_of(fp0, spec), seed=7)
    r = fph.footprint_from_photo(img, spec, ppm=8.0)
    assert r['ok'], r
    assert abs(r['footprint'].mask.sum() / fp0.mask.sum() * (r['footprint'].res / fp0.res) ** 2 - 1.0) < 0.01
    res = sref.process_scan('memory', 'L', spec=spec, mesh=scan, tiers=('color',), ppm=6.0, footprint=r['footprint'])
    assert res['ok'] and res['open_bottom']['footprint_source'] == 'ink'
    for k in ('BG', 'IG', 'IG_GB'):
        assert abs(res['sizes'][k] - truth[k]) < 1.0, (k, res['sizes'][k], truth[k])


def test_footprint_scan_check_flags_a_misplaced_print(spec):
    from measurement import scan_reference as sref
    from measurement.ink_section import Footprint
    scan, V, F, truth = foot_scan_and_truth(spec)
    X = (scan['V'] / scan['truth']['scale'] - scan['truth']['t']) @ scan['truth']['R']
    Vc, Fc, _ = sref.clean_scan(X, scan['F'])
    fp = Footprint.from_mesh_contact(scan['foot_s1'], F, 4.0)
    ok = sref.footprint_scan_check(fp, Vc)
    assert not ok['flag'] and ok['outside_max_mm'] < 0.3
    moved = sref.footprint_scan_check(Footprint(fp.mask, fp.x0 + 20.0, fp.y0 + 5.0, fp.res), Vc)
    assert moved['flag'] and moved['outside_p99_mm'] > 10.0


def test_command_line_pipeline_end_to_end(tmp_path, spec, capsys):
    """Three scans (own scanner poses) of one foot + the photo of its print + a hand table: reference values, repeatability, scale check, tape cross-check; files written."""
    import json
    import sys
    import cv2
    import openpyxl
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import scan_reference as cli
    from measurement.ink_section import Footprint
    scan0, V, F, truth = foot_scan_and_truth(spec)
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    paths = []
    for k in range(3):
        s = ss.make_scan(V, F[n[:, 2] >= -0.7], spec, seed=10 + k, other_foot=True, spacing=2.0, ppm=6.0, noise=0.05)
        p = tmp_path / f'P01_L_scan{k + 1}_raw.obj'
        ss.write_textured_obj(p, s['V'], s['F'], s['uv'], s['textures'][0])
        paths.append(p)
    fp0 = Footprint.from_mesh_contact(scan0['foot_s1'], F, 4.0)
    photo = tmp_path / 'P01_L_footprint.jpg'
    cv2.imwrite(str(photo), photograph(ink_texture_of(fp0, spec), seed=8)[0], [cv2.IMWRITE_JPEG_QUALITY, 92])
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = '4_手测记录'
    ws.append(['受试者ID', '左右脚', '代码', '测量项', '第1次', '第2次', '第3次'])
    for code in ('FL', 'FW', 'IG', 'IG_GB'):
        ws.append(['P01', 'L', code, code, truth[code] + 0.4, truth[code] - 0.5, truth[code] + 0.1])
    ws2 = wb.create_sheet('7_标定纸核对')
    for _ in range(11):
        ws2.append([])
    ws2.append(['（必填）左上方块左边缘 → 右上方块左边缘', 150, 150.0, 150.0])
    ws2.append(['（必填）左上方块上边缘 → 左下方块上边缘', 237, 237.0, 237.0])
    table = tmp_path / 'table.xlsx'
    wb.save(table)

    res = cli.main(['--subject', 'P01', '--side', 'L', '--scans', *map(str, paths), '--footprint', str(photo), '--table', str(table), '--out', str(tmp_path / 'out'), '--tiers', 'color'])
    ref = res['reference']
    assert ref['n'] == 3 and ref['flags'] == [], ref['flags']
    assert all(r['open_bottom']['footprint_source'] == 'ink' for r in res['scans'])
    for k in ('BG', 'IG', 'IG_GB'):
        assert abs(ref['mean'][k] - truth[k]) < 1.0, k
    assert ref['range']['FL'] < 0.4 and ref['range']['FW'] < 0.4                       # vertex noise 0.05 mm
    assert all(abs(r['scale_check']['dev_mm'][0]) < 0.3 and abs(r['scale_check']['dev_mm'][1]) < 0.3 for r in res['scans'])
    cc = {r['code']: r for r in res['cross_check']}
    assert set(cc) >= {'FL', 'FW', 'IG', 'IG_GB'} and not any(r['flag'] for r in res['cross_check'])
    assert cc['IG']['tape_reference'] and cc['IG']['sigma'] >= 1.0
    saved = json.loads((tmp_path / 'out' / 'P01_L_reference.json').read_text())
    assert saved['reference']['n'] == 3 and 'mesh' not in saved['scans'][0] and (tmp_path / 'out' / 'P01_L_reference.md').read_text().startswith('# 扫描参考值')
    # the independent acceptance subject is sealed: own directory, notice file, no values on the terminal
    capsys.readouterr()
    sealed = cli.main(['--subject', 'P03', '--side', 'L', '--scans', *map(str, paths), '--footprint', str(photo), '--out', str(tmp_path / 'out3'), '--tiers', 'color'])
    printed = capsys.readouterr().out
    d3 = tmp_path / 'out3' / 'sealed_phase2'
    assert sealed['reference']['n'] == 3 and (d3 / 'P03_L_reference.json').exists() and (d3 / '第二阶段前不开.md').exists() and not (tmp_path / 'out3' / 'P03_L_reference.json').exists()
    assert printed.startswith('[sealed] P03 L: 3 / 3 scans registered') and 'FL' not in printed and 'mean' not in printed

