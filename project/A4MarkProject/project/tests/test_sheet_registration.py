"""Registration of a scan to the photo world by the paper sheet (`measurement.sheet_registration`).  Synthetic: rectangles from lines, photos rendered with pinhole cameras in the board frame (paper brighter than the
floor, antialiased edge, noise, a dark leg across one edge), a model foot on a sheet in the scan, the plan's rules (end of the sheet, ink alongside, more than 3 mm apart means no b)."""
import cv2
import numpy as np
import pytest

from measurement import scan_reference as sref
from measurement import scan_ring as sring
from measurement import sheet_registration as shr
from measurement.synthetic_foot import make_foot  # noqa: E402
from test_scan_ring import sheet_scene  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------------------------------------- rectangle from lines

def rect_lines(centre, theta_deg, dims, drop=(), tilt_deg=(0.0, 0.0, 0.0, 0.0), shrink=0.0, rms=0.4):
    """The four lines of a dims[0] x dims[1] rectangle (u along theta, length dims[0]), outward normals at theta + q x 90 degrees; `drop` sides missing, `tilt_deg` per-line angle error, `shrink` mm each side in, `rms` the residual of every line."""
    th = np.radians(theta_deg)
    u, v = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    half = [dims[0] / 2 - shrink, dims[1] / 2 - shrink, dims[0] / 2 - shrink, dims[1] / 2 - shrink]
    axes = [u, v, -u, -v]
    out = []
    for q in range(4):
        n = axes[q]
        if q in drop:
            out.append(None)
            continue
        c = np.asarray(centre, float) + half[q] * n
        e = np.radians(tilt_deg[q])
        n2 = np.array([np.cos(e) * n[0] - np.sin(e) * n[1], np.sin(e) * n[0] + np.cos(e) * n[1]])
        out.append(dict(n=n2, d=float(n2 @ c), centroid=c, covered_mm=150.0, rms_mm=rms))
    return out


def test_rectangle_pose_finds_centre_and_long_axis_and_completes_a_missing_side():
    for theta in (0.0, 23.0, -77.0, 140.0):
        full = shr.rectangle_pose(rect_lines((12.0, -7.0), theta, (210.0, 297.0)))
        assert full['ok'] and full['completed'] is None and np.allclose(full['centre'], (12.0, -7.0), atol=1e-6)
        lv = full['long_axis']
        assert abs(lv[0] * np.sin(np.radians(theta + 90.0)) - lv[1] * np.cos(np.radians(theta + 90.0))) < 1e-6                 # along the v axis: the 297 mm side
        for drop in range(4):
            r = shr.rectangle_pose(rect_lines((12.0, -7.0), theta, (210.0, 297.0), drop=(drop,)))
            assert r['ok'] and r['completed'] is not None and np.allclose(r['centre'], (12.0, -7.0), atol=1e-6), (theta, drop)
            assert abs(abs(r['long_axis'] @ full['long_axis']) - 1.0) < 1e-9
    assert not shr.rectangle_pose(rect_lines((0.0, 0.0), 0.0, (210.0, 297.0), drop=(0, 1)))['ok']


def test_rectangle_pose_centre_is_unmoved_by_a_symmetric_shrink_and_small_tilts():
    r = shr.rectangle_pose(rect_lines((5.0, 9.0), 31.0, (210.0, 297.0), shrink=2.0, tilt_deg=(0.4, -0.3, -0.4, 0.3)))
    assert np.allclose(r['centre'], (5.0, 9.0), atol=0.05) and r['lengths_mm']['u'] == pytest.approx(206.0, abs=0.1) and r['lengths_mm']['v'] == pytest.approx(293.0, abs=0.1)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- photos

def look_at(C, T, f, size):
    """B2-style camera (board frame: x right, y down, z away from the camera) at C looking at T: dict(K, dist, rvec, tvec, size)."""
    C, T = np.asarray(C, float), np.asarray(T, float)
    z = (T - C) / np.linalg.norm(T - C)
    d = np.array([0.0, 0.0, 1.0])
    y = d - (d @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.array([x, y, z])
    w, h = size
    return dict(K=np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), dist=np.zeros(4), rvec=cv2.Rodrigues(R)[0].ravel(), tvec=-R @ C, size=size)


def render_page(cam, page_dims=(210.0, 297.0), offset=(0.0, 0.0), yaw_deg=0.0, floor=140.0, paper=225.0, noise=1.5, leg=True, seed=0):
    """A grey floor with a white rectangle (board frame, shifted and turned about the page centre) seen by `cam`; the edge antialiased, texture and noise, a dark ellipse (a leg) over part of the left edge."""
    w, h = cam['size']
    uu, vv = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
    R = cv2.Rodrigues(cam['rvec'].reshape(3, 1))[0]
    C = -R.T @ cam['tvec']
    dirs = np.stack([(uu - cam['K'][0, 2]) / cam['K'][0, 0], (vv - cam['K'][1, 2]) / cam['K'][1, 1], np.ones_like(uu)], -1) @ R           # rows: R^T [x, y, 1]
    lam = -C[2] / dirs[..., 2]
    P = C[None, None, :2] + lam[..., None] * dirs[..., :2]
    cen = np.array([105.0, 148.5]) + np.asarray(offset, float)
    a = np.radians(yaw_deg)
    Rp = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])                                                                     # board -> page frame
    q = (P - cen) @ Rp.T
    sd = np.maximum(np.abs(q[..., 0]) - page_dims[0] / 2, np.abs(q[..., 1]) - page_dims[1] / 2)
    mpp = np.abs(lam) / cam['K'][0, 0]
    alpha = np.clip(0.5 - sd / np.maximum(mpp, 1e-6), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    img = floor + 6.0 * np.sin(P[..., 0] / 37.0) * np.cos(P[..., 1] / 29.0) + (paper - floor) * alpha
    if leg:
        img = np.where(((P[..., 0] + 5.0) / 60.0) ** 2 + ((P[..., 1] - 60.0) / 90.0) ** 2 < 1.0, 70.0, img)
    img = img + rng.normal(0, noise, img.shape)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.float32), (0, 0), 0.8).astype(np.uint8)


@pytest.fixture(scope='module')
def cams():
    size = (2000, 1125)
    return [look_at((105 + 30, 148.5 + 20, -640), (105, 148.5, 0), 3000.0, size),
            look_at((105 + 330, 148.5 + 120, -330), (105, 148.5, 0), 3000.0, size),
            look_at((105 - 300, 148.5 + 260, -300), (105, 148.5, 0), 3000.0, size)]


def test_pixel_board_round_trip_with_lens_distortion(cams):
    cam = dict(cams[1], dist=np.array([0.2, -0.6, 0.0, 0.0]))
    xy = np.array([[0.0, 0.0], [210.0, 0.0], [105.0, 297.0], [50.0, 120.0]])
    px = shr.board_to_pixel(xy, cam['K'], cam['dist'], cam['rvec'], cam['tvec'])
    assert np.allclose(shr.pixel_to_board(px, cam['K'], cam['dist'], cam['rvec'], cam['tvec']), xy, atol=0.01)


def deviation_from_truth(res, offset, yaw_deg):
    """Centre (S1) and yaw error of the detected sheet against the rendered one (the page shifted by `offset` in board mm and turned by yaw about its centre)."""
    c = res['pose']['centre']
    true = np.array([105.0 + offset[0], -(148.5 + offset[1])])
    # board yaw about +z (x right, y down) -> S1 (Y up) has the opposite sense
    yaw = ((res['pose']['theta_deg'] + 45.0) % 90.0) - 45.0
    return float(np.linalg.norm(c - true)), float(abs(yaw - (-yaw_deg)))


def test_the_paper_edges_are_found_in_three_views_at_a_sub_millimetre(cams):
    off, yaw = (0.7, -0.5), 0.2
    dims = (210.8, 297.6)
    views = [dict(c, image=render_page(c, page_dims=dims, offset=off, yaw_deg=yaw, seed=k)) for k, c in enumerate(cams)]
    res = shr.detect_photo_sheet(views)
    assert res['ok'] and res['n_edges'] == 4 and res['residual_mm'] < 0.6 and res['source'] == 'photos'
    dc, dyaw = deviation_from_truth(res, off, yaw)
    assert dc < 0.35 and dyaw < 0.15
    assert res['pose']['lengths_mm']['u'] == pytest.approx(dims[0], abs=0.6) and res['pose']['lengths_mm']['v'] == pytest.approx(dims[1], abs=0.6)
    top = shr.detect_photo_sheet(views[:1])                                                      # the near-top view alone is as good
    assert top['ok'] and deviation_from_truth(top, off, yaw)[0] < 0.35


def test_photo_sheet_without_a_visible_edge_is_not_ok_and_the_layout_is_used(cams):
    flat = [dict(c, image=np.full((c['size'][1], c['size'][0]), 150, np.uint8)) for c in cams]
    res = shr.detect_photo_sheet(flat)
    assert not res['ok'] and res['n_edges'] == 0
    pose = shr.pdf_page_pose()
    assert np.allclose(pose['centre'], (105.0, -148.5)) and np.allclose(pose['long_axis'], (0.0, 1.0))


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the scan, the foot and the plan's rules

def build_foot_on_sheet(h, size=sring.A4_MM):
    """A model foot (toes up the page, i.e. along +Y of S1) standing on a sheet (`size`, default A4) scanned at spacing h, the sheet turned by 17 degrees in the scanner frame.  Returns (V, F, rot, to_sheet) with to_sheet(P_scene) -> S1."""
    V0, F0 = make_foot(2.0)
    t = V0[F0]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    F0 = F0[n[:, 2] >= -0.7]
    rot = 17.0
    Vs, Fs = sheet_scene(rot_deg=rot, h=h, burrs=True, hole=False, size=size)
    a = np.radians(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    y0 = float(np.mean(V0[:, 1]))
    q = np.c_[-(V0[:, 1] - y0), V0[:, 0] - 125.0]                                                # foot x (toes) -> +q_y, a proper rotation
    Vf = np.c_[np.array([40.0, -20.0]) + q @ R.T, V0[:, 2]]

    def to_sheet(scene):
        qq = (np.asarray(scene, float) - np.array([40.0, -20.0])) @ R
        return np.c_[105.0 + qq[:, 0], -148.5 + qq[:, 1]]
    return np.r_[Vs, Vf], np.r_[Fs, F0 + len(Vs)], to_sheet


def scan_and_truth(size):
    """The ring-mode scan of `build_foot_on_sheet(0.8, size)` and the truth function ring frame -> S1."""
    from measurement.scan_register import fit_rigid_2d
    V, F, to_sheet = build_foot_on_sheet(0.8, size)
    scan = sref.process_scan('memory', 'L', mesh=dict(V=V, F=F), mode='ring')
    g = sring.ground_frame(V, F)
    Rr, tr, _ = fit_rigid_2d(V[:, :2], g['V'][:, :2])                                           # scene -> ring frame

    def truth(P_ring):
        return to_sheet((np.asarray(P_ring, float) - tr) @ Rr)
    return scan, truth


@pytest.fixture(scope='module')
def foot_on_sheet():
    return scan_and_truth(sring.A4_MM)


@pytest.fixture(scope='module')
def foot_on_big_sheet():
    """The paper of the development photos: 211.6 x 297.6 mm, the layout centre."""
    return scan_and_truth((211.6, 297.6))


def err_to_truth(scan, truth, R, t):
    V = np.asarray(scan['mesh'][0], float)
    P = V[V[:, 2] < 30.0][:, :2]
    est = P @ np.asarray(R).T + np.asarray(t)
    return np.linalg.norm(est - truth(P), axis=1)


def test_the_gate_of_the_scan_passes_and_the_sheet_registers_to_the_layout_with_the_foot_direction(foot_on_sheet):
    scan, truth = foot_on_sheet
    assert scan['ok'] and scan['paper_check']['gate']['passed'] and scan['paper_check']['n_edges'] == 4
    r = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    assert r['ok'] and r['method'] == 'sheet' and r['b_allowed'] and r['sheet']['end_chosen_by'] == 'foot_axis' and 'photo_sheet_from_pdf_layout' in r['flags'] and r['print_offset_mm'] == 1.0
    e = err_to_truth(scan, truth, r['R'], r['t'])
    assert e.mean() < 2.0 and e.max() < 3.5                                                    # the sheet of the scan is 0 to 1 mm off its nominal position at each side
    flipped = shr.register_scan(scan, foot_axis_s1=np.array([0.0, -1.0]))
    assert flipped['sheet']['end_chosen_by'] == 'foot_axis' and err_to_truth(scan, truth, flipped['R'], flipped['t']).mean() > 100.0       # the other end of the sheet: the foot sits at the other end of the page
    assert np.linalg.det(np.array(r['R'])) == pytest.approx(1.0)


def test_without_ink_or_foot_direction_the_end_of_the_sheet_is_ambiguous_and_there_is_no_b(foot_on_sheet):
    scan, truth = foot_on_sheet
    r = shr.register_scan(scan)
    assert not r['ok'] and not r['b_allowed'] and 'sheet_end_ambiguous' in r['reasons'] and r['method'] is None


def test_the_ink_chooses_the_end_and_the_disagreement_over_the_foot_decides_whether_there_is_b(foot_on_sheet):
    scan, truth = foot_on_sheet
    sheet = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    R0, t0 = np.array(sheet['R']), np.array(sheet['t'])
    for shift, ok in ((2.0, True), (6.0, False)):
        ink = dict(scan, s1_from_ink=dict(R=(shr.rot2(0.8) @ R0).tolist(), t=(t0 + np.array([shift, 0.0])).tolist()))
        r = shr.register_scan(ink)
        assert r['method'] == 'sheet' and r['sheet']['end_chosen_by'] == 'ink' and err_to_truth(scan, truth, r['R'], r['t']).mean() < 2.0
        assert r['disagreement']['mean_mm'] == pytest.approx(shift, abs=1.0) and r['b_allowed'] is ok
        assert ('sheet_ink_disagree_gt_3mm' in r['reasons']) is (not ok)


def test_the_foot_axis_decides_only_within_sixty_degrees_and_the_alongside_axis_never_decides_but_is_flagged(foot_on_sheet):
    scan, truth = foot_on_sheet
    prim = np.array([0.0, 1.0])
    ref = shr.register_scan(scan, foot_axis_s1=prim)
    near = shr.register_scan(scan, foot_axis_s1=np.array([np.sin(np.radians(50.0)), np.cos(np.radians(50.0))]))                          # 50 degrees off: still the same end
    assert near['ok'] and np.allclose(near['R'], ref['R']) and near['sheet']['foot_axis_check']['primary']['within_tol']
    far = shr.register_scan(scan, foot_axis_s1=np.array([np.sin(np.radians(70.0)), np.cos(np.radians(70.0))]))                          # 70 degrees: the axis does not say which end
    assert not far['ok'] and not far['b_allowed'] and 'sheet_end_ambiguous' in far['reasons'] and not far['sheet']['foot_axis_check']['primary']['within_tol']
    same = shr.register_scan(scan, foot_axis_s1=prim, foot_axis_alongside_s1=np.array([0.1, 1.0]))
    assert same['ok'] and same['b_allowed'] and 'foot_axis_alongside_disagrees' not in same['flags'] and same['sheet']['foot_axis_check']['alongside']['agrees_with_chosen_end']
    opposite = shr.register_scan(scan, foot_axis_s1=prim, foot_axis_alongside_s1=np.array([0.0, -1.0]))                                   # the B4 landmarks the other way round (set 3 of P01)
    assert np.allclose(opposite['R'], ref['R']) and np.allclose(opposite['t'], ref['t']) and opposite['b_allowed'] and opposite['sheet']['end_chosen_by'] == 'foot_axis'    # the primary decides
    assert 'foot_axis_alongside_disagrees' in opposite['flags'] and not opposite['sheet']['foot_axis_check']['alongside']['agrees_with_chosen_end']
    outside = shr.register_scan(scan, foot_axis_s1=prim, foot_axis_alongside_s1=np.array([1.0, 0.0]))                                       # 90 degrees from both ends: it does not support the chosen one
    assert 'foot_axis_alongside_disagrees' in outside['flags'] and outside['b_allowed']
    only_alongside = shr.register_scan(scan, foot_axis_alongside_s1=prim)                                                                    # the alongside axis alone cannot choose
    assert not only_alongside['ok'] and 'sheet_end_ambiguous' in only_alongside['reasons']


def test_the_ink_choice_is_checked_against_the_foot_direction(foot_on_sheet):
    scan, truth = foot_on_sheet
    sheet = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    ink = dict(scan, s1_from_ink=dict(R=sheet['R'], t=sheet['t']))
    agree = shr.register_scan(ink, foot_axis_s1=np.array([0.0, 1.0]))
    assert agree['sheet']['end_chosen_by'] == 'ink' and 'foot_axis_disagrees_with_ink' not in agree['flags']
    against = shr.register_scan(ink, foot_axis_s1=np.array([0.0, -1.0]))
    assert against['sheet']['end_chosen_by'] == 'ink' and np.allclose(against['R'], sheet['R']) and 'foot_axis_disagrees_with_ink' in against['flags']


def test_a_sheet_registration_with_an_sd_above_one_and_a_half_millimetres_allows_no_b(foot_on_sheet, monkeypatch):
    scan, truth = foot_on_sheet
    r = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    assert shr.B_SD_MAX_MM == 1.5 and r['registration_sd']['sd_mm'] <= 1.5 and r['b_allowed'] and 'registration_sd_gt_1_5mm' not in r['reasons']
    monkeypatch.setattr(shr, 'B_SD_MAX_MM', r['registration_sd']['sd_mm'] - 0.05)
    hi = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    assert hi['ok'] and hi['method'] == 'sheet' and not hi['b_allowed'] and 'registration_sd_gt_1_5mm' in hi['reasons'] and np.allclose(hi['R'], r['R'])           # the registration is still given
    ink_only = shr.register_scan(dict(scan, paper_check=dict(scan['paper_check'], gate=dict(scan['paper_check']['gate'], passed=False)), s1_from_ink=dict(R=r['R'], t=r['t'])))
    assert ink_only['method'] == 'ink' and ink_only['b_allowed'] and ink_only['registration_sd'] is None                                                                   # no SD for the ink: the 3 mm rule alone


def test_the_photo_sheet_replaces_the_layout_and_a_failed_scan_gate_falls_back_to_the_ink(foot_on_sheet, cams):
    scan, truth = foot_on_sheet
    off, yaw = (0.9, -0.6), 0.2
    views = [dict(c, image=render_page(c, page_dims=(210.8, 297.6), offset=off, yaw_deg=yaw, seed=k)) for k, c in enumerate(cams)]
    photo = shr.detect_photo_sheet(views)
    r = shr.register_scan(scan, photo_sheet=photo, foot_axis_s1=np.array([0.0, 1.0]))
    assert r['sheet']['page_source'] == 'photos' and 'photo_sheet_from_pdf_layout' not in r['flags'] and r['sheet']['photo_edges'] == 4 and 'print_offset_mm' not in r
    base = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    shift = np.linalg.norm(np.array(r['t']) - np.array(base['t']))
    assert 0.5 < shift < 2.5                                                                   # the page of the photos is where the detection says, not where the layout says
    bad = dict(scan, paper_check=dict(scan['paper_check'], gate=dict(scan['paper_check']['gate'], passed=False)), s1_from_ink=dict(R=base['R'], t=base['t']))
    f = shr.register_scan(bad)
    assert f['method'] == 'ink' and f['b_allowed'] and 'scan_sheet_gate_not_passed' in f['reasons'] and 'registration_by_ink_only' in f['flags']
    nothing = shr.register_scan(dict(bad, s1_from_ink=None))
    assert not nothing['ok'] and nothing['reasons'] == ['scan_sheet_gate_not_passed', 'no_registration'] or 'no_registration' in nothing['reasons']


def test_a_three_sided_scan_sheet_still_registers_at_the_nominal_length(foot_on_sheet):
    scan, truth = foot_on_sheet
    pc = dict(scan['paper_check'])
    pc['lines'] = list(pc['lines'])
    drop = [q for q in range(4) if pc['lines'][q] is not None][0]
    pc['lines'][drop] = None
    r = shr.register_scan(dict(scan, paper_check=dict(pc, gate=dict(pc['gate'], passed=True))), foot_axis_s1=np.array([0.0, 1.0]))
    assert r['ok'] and r['sheet']['completed_scan'] is not None
    e = err_to_truth(scan, truth, r['R'], r['t'])
    assert e.mean() < 3.0
    photo = dict(ok=True, n_edges=4, residual_mm=0.3, pose=dict(shr.pdf_page_pose(), lengths_mm=dict(u=211.6, v=297.6)))                      # the paper of the photos is 211.6 x 297.6: the missing side is completed at that length
    r2 = shr.register_scan(dict(scan, paper_check=dict(pc, gate=dict(pc['gate'], passed=True))), photo_sheet=photo, foot_axis_s1=np.array([0.0, 1.0]), complete_with='photo')
    assert r2['ok'] and r2['sheet']['scan_pose']['lengths_mm']


# ---------------------------------------------------------------------------------------------------------------------------------------------------- completing a side, the SD of the registration

def drop_side(scan, q):
    pc = dict(scan['paper_check'])
    pc['lines'] = list(pc['lines'])
    pc['lines'][q] = None
    return dict(scan, paper_check=dict(pc, gate=dict(pc['gate'], passed=True)))


def test_a_missing_side_is_completed_with_the_length_measured_in_the_photos_and_the_nominal_one_is_the_comparison(foot_on_big_sheet, cams):
    scan, truth = foot_on_big_sheet
    views = [dict(c, image=render_page(c, page_dims=(211.6, 297.6), seed=k)) for k, c in enumerate(cams)]
    photo = shr.detect_photo_sheet(views)
    assert photo['ok'] and photo['n_edges'] == 4
    diffs = []
    for q in range(4):
        three = drop_side(scan, q)
        r = shr.register_scan(three, photo_sheet=photo, foot_axis_s1=np.array([0.0, 1.0]))                    # the default: complete_with='photo'
        n = shr.register_scan(three, photo_sheet=photo, foot_axis_s1=np.array([0.0, 1.0]), complete_with='nominal')
        c = r['completion']
        assert c['requested'] == 'photo' and 'photo' in c['source'].values() and c['alternative']['kind'] == 'nominal' and 'completion_nominal_fallback' not in r['flags']
        assert n['completion']['requested'] == 'nominal' and n['completion']['alternative']['kind'] == 'photo' and set(n['completion']['source'].values()) == {'nominal'}
        ep, en = err_to_truth(scan, truth, r['R'], r['t']).mean(), err_to_truth(scan, truth, n['R'], n['t']).mean()
        assert ep <= en + 0.1 and ep < 1.0                                                                    # the photo length is the one of this paper, the nominal one is 1.6 mm short in the width
        assert c['alternative']['difference']['rms_mm'] == pytest.approx(np.linalg.norm(np.array(r['t']) - np.array(c['alternative']['t'])), abs=0.05)             # same axes, only the centre moves
        diffs.append(c['alternative']['difference']['rms_mm'])
        assert r['registration_sd']['completion_mm'] == pytest.approx(diffs[-1])
    assert max(diffs) > 0.5 and min(diffs) < 0.5                                                              # up to half of 1.6 mm along the width, 0.3 mm along the length
    whole = shr.register_scan(scan, photo_sheet=photo, foot_axis_s1=np.array([0.0, 1.0]))
    assert whole['completion']['alternative'] is None and whole['registration_sd']['completion_mm'] == 0.0


def test_where_the_photos_give_no_length_the_missing_side_is_completed_at_the_nominal_length(foot_on_sheet, cams):
    scan, truth = foot_on_sheet
    three = drop_side(scan, [q for q in range(4) if scan['paper_check']['lines'][q] is not None][0])
    r = shr.register_scan(three, foot_axis_s1=np.array([0.0, 1.0]))                                          # no photo sheet: the layout of the PDF
    assert r['ok'] and 'completion_nominal_fallback' in r['flags'] and set(r['completion']['source'].values()) == {'nominal'} and r['completion']['alternative'] is None
    flat = shr.detect_photo_sheet([dict(c, image=np.full((c['size'][1], c['size'][0]), 150, np.uint8)) for c in cams])                  # fewer than three sides in the photos
    r2 = shr.register_scan(three, photo_sheet=flat, foot_axis_s1=np.array([0.0, 1.0]))
    assert 'completion_nominal_fallback' in r2['flags'] and r2['registration_sd']['page_mm'] == shr.PDF_OFFSET_MM
    odd = dict(ok=True, n_edges=4, residual_mm=0.3, pose=dict(shr.pdf_page_pose(), lengths_mm=dict(u=216.0, v=297.6)))                    # 216 mm is not this paper: the length is not used
    r3 = shr.register_scan(three, photo_sheet=odd, foot_axis_s1=np.array([0.0, 1.0]))
    assert 'photo_length_implausible' in r3['flags'] and r3['completion']['source']['short'] == 'nominal'


def test_pose_sd_follows_the_residuals_of_the_sides_and_the_length_it_is_completed_with():
    pose = shr.rectangle_pose(rect_lines((0.0, 0.0), 0.0, (210.0, 297.0), rms=0.4))
    sd = shr.pose_sd(pose, r2_mean=100.0 ** 2)
    var_th = 2 * 4 * 0.4 ** 2 / (4 * 150.0) ** 2
    assert sd['centre_mm'] == pytest.approx(0.4) and np.radians(sd['yaw_deg']) == pytest.approx(np.sqrt(var_th)) and sd['foot_mm'] == pytest.approx(np.sqrt(0.4 ** 2 + 100.0 ** 2 * var_th))
    three = shr.rectangle_pose(rect_lines((0.0, 0.0), 0.0, (210.0, 297.0), drop=(0,), rms=0.4))
    without = shr.pose_sd(three, 0.0)
    with_len = shr.pose_sd(three, 0.0, len_sd={'u': 0.6})
    assert without['centre_mm'] ** 2 == pytest.approx(0.16 + 0.16 / 2) and with_len['centre_mm'] ** 2 == pytest.approx(without['centre_mm'] ** 2 + 0.6 ** 2 / 4)
    assert shr.pose_sd(shr.pdf_page_pose(), 0.0) is None


def test_the_registration_sd_adds_the_statistical_part_and_the_half_millimetre_floor_in_quadrature(foot_on_sheet, cams):
    scan, truth = foot_on_sheet
    r = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    sd = r['registration_sd']
    assert sd['floor_mm'] == 0.5 and sd['page_mm'] == shr.PDF_OFFSET_MM and sd['completion_mm'] == 0.0 and sd['scan']['centre_mm'] > 0
    assert sd['statistical_mm'] == pytest.approx(np.sqrt(sd['scan_mm'] ** 2 + sd['page_mm'] ** 2 + sd['completion_mm'] ** 2))
    assert sd['sd_mm'] == pytest.approx(np.sqrt(sd['statistical_mm'] ** 2 + 0.5 ** 2)) and sd['sd_mm'] > 1.0
    views = [dict(c, image=render_page(c, page_dims=(210.0, 297.0), seed=k)) for k, c in enumerate(cams)]
    photo = shr.detect_photo_sheet(views)
    p = shr.register_scan(scan, photo_sheet=photo, foot_axis_s1=np.array([0.0, 1.0]))['registration_sd']
    assert 0.0 < p['page_mm'] < 1.0 and p['page']['centre_mm'] > 0 and p['sd_mm'] >= 0.5 and p['sd_mm'] < sd['sd_mm']                           # the photos' own residuals instead of the 1 mm print offset
    ink_only = shr.register_scan(dict(scan, paper_check=dict(scan['paper_check'], gate=dict(scan['paper_check']['gate'], passed=False)), s1_from_ink=dict(R=r['R'], t=r['t'])))
    assert ink_only['method'] == 'ink' and ink_only['registration_sd'] is None


def test_command_line_writes_the_registration_and_no_size(tmp_path, capsys):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s1_from_sheet as cli
    from measurement import synthetic_scan as ss
    V, F, _ = build_foot_on_sheet(1.0)
    p = tmp_path / 'scan1.obj'
    ss.write_textured_obj(p, V, F)
    cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'out'), '--foot-axis', '0', '1'])
    printed = json.loads(capsys.readouterr().out)
    written = json.loads((tmp_path / 'out' / 'trial_L_registration.json').read_text())
    assert printed == written
    sc = printed['scans'][0]
    assert sc['ok'] and sc['registration']['method'] == 'sheet' and sc['registration']['b_allowed'] and sc['sheet_check']['gate']['passed']
    assert sc['registration']['sheet']['end_chosen_by'] == 'foot_axis' and len(sc['registration']['R']) == 2 and len(sc['registration']['t']) == 2
    assert not (set(sref.SIZE_KEYS) | {'sizes', 'mean', 'sd', 'range', 'span_mm'}) & _keys(printed)
    assert printed['foot_axis'] == dict(primary=[0.0, 1.0], alongside=None, frame='S1: X right, Y up')
    axes = tmp_path / 'foot_axis_s1.json'
    axes.write_text(json.dumps({'set1': {'heel_to_toe_S1': [-0.09, -0.996], 'heel_to_toe_S1_from_b4_landmarks': [0.103, 0.995]}, 'set2': {'heel_to_toe_S1': [-0.08, -0.997]}}))      # the board frame of the cameras: y down, the toes up the page = -y
    both = cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'out2'), '--axis-json', str(axes), '--axis-set', 'set1'])
    reg = both['scans'][0]['registration']
    assert both['foot_axis']['primary'] == pytest.approx([-0.09, 0.996], abs=1e-3) and both['foot_axis']['alongside'][1] < 0 and reg['ok'] and reg['sheet']['end_chosen_by'] == 'foot_axis'
    assert 'foot_axis_alongside_disagrees' in reg['flags'] and reg['b_allowed']
    only = cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'out3'), '--axis-json', str(axes), '--axis-set', 'set2', '--foot-axis-alongside', '0', '1'])
    assert only['foot_axis']['alongside'] == [0.0, 1.0] and 'foot_axis_alongside_disagrees' not in only['scans'][0]['registration']['flags']
    with pytest.raises(SystemExit):
        cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'out4'), '--axis-json', str(axes), '--axis-set', 'set9'])
    sealed = cli.main(['--subject', 'P03', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'out'), '--foot-axis', '0', '1'])
    assert (tmp_path / 'out' / 'sealed_phase2' / 'P03_L_registration.json').exists() and not (tmp_path / 'out' / 'P03_L_registration.json').exists() and sealed['scans'][0]['ok']


# ---------------------------------------------------------------------------------------------------------------------------------------------------- frames of the foot axis, plausibility against the chain mesh

def to_sheet_vec(x):
    return np.array([x[0], -x[1]])


def test_a_direction_of_the_board_frame_is_turned_into_s1_by_its_y_and_the_sheet_end_follows(foot_on_sheet, tmp_path):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s1_from_sheet as cli
    scan, truth = foot_on_sheet                                                      # the sheet is symmetric (a rectangle: no end), the foot is not: toes up the page
    assert np.allclose(shr.board_to_sheet_direction([0.3, 0.9]), [0.3, -0.9])
    # the foot_axis_s1.json of a photo comparison: board frame (x right, y down), the toes up the page = -y; an unturned vector (the bug of 2026-10-19) puts the foot on the other end of the page
    f = tmp_path / 'foot_axis_s1.json'
    f.write_text(json.dumps({'a': {'heel_to_toe_S1': [0.0, -1.0]}, 'b': {'heel_to_toe_S1': [0.0, 1.0]}, 'c': {'heel_to_toe_S1': [0.0, 1.0], 'frame': 'sheet'}}), encoding='utf-8')
    ends = {}
    for name in 'abc':
        prim, _ = cli.load_axes(str(f), name)
        r = shr.register_scan(scan, foot_axis_s1=prim)
        ends[name] = (r['sheet']['end_chosen_by'], float(err_to_truth(scan, truth, r['R'], r['t']).mean()))
    assert np.allclose(cli.load_axes(str(f), 'a')[0], [0.0, 1.0]) and np.allclose(cli.load_axes(str(f), 'b')[0], [0.0, -1.0]) and np.allclose(cli.load_axes(str(f), 'c')[0], [0.0, 1.0])
    assert ends['a'][0] == 'foot_axis' and ends['a'][1] < 2.0 and ends['c'][1] < 2.0                  # board frame, toes up the page = -y: the right end; the same direction declared in S1: the right end
    assert ends['b'][1] > 100.0                                                                        # +y of the board frame is the toes down the page: the other end of the sheet, the foot far from its place
    flipped = shr.register_scan(scan, foot_axis_s1=cli.to_sheet_axis([0.0, 1.0], 'sheet'))
    assert flipped['sheet']['end_chosen_by'] == 'foot_axis' and float(err_to_truth(scan, truth, flipped['R'], flipped['t']).mean()) < 2.0
    assert not np.allclose(shr.register_scan(scan, foot_axis_s1=to_sheet_vec([0.0, 1.0]))['R'], shr.register_scan(scan, foot_axis_s1=[0.0, 1.0])['R'])      # the end changes with the frame


def chain_foot_of(scan, truth, shift=(0.0, 0.0), turn_deg=0.0):
    """The cleaned foot of the scan at its true place on the page, as a chain mesh in the A4-centre world (x right, y up, origin at the centre of the page), optionally moved / turned about the page centre."""
    V, F = scan['mesh']
    V = np.asarray(V, float)
    xy = truth(V[:, :2]) - np.array([105.0, -148.5])
    a = np.radians(turn_deg)
    xy = xy @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + np.asarray(shift, float)
    return np.c_[xy, V[:, 2]], np.asarray(F)


def test_the_registered_foot_is_checked_against_the_chain_mesh_and_a_wrong_end_is_rejected(foot_on_sheet):
    scan, truth = foot_on_sheet
    Vc, Fc = chain_foot_of(scan, truth)
    ref = shr.reference_foot_from_mesh(Vc, Fc, 'L')
    assert np.allclose(ref['heel_to_toe'], [0.0, 1.0], atol=0.15)                                     # toes up the page in S1 (Y up)
    good = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=ref)
    assert good['ok'] and good['b_allowed'] and good['plausibility']['checked'] and good['plausibility']['ok'] and good['plausibility']['centroid_distance_mm'] < 5.0 and good['plausibility']['angle_deg'] < 5.0
    none = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]))
    assert none['plausibility'] is None and np.allclose(none['R'], good['R'])                          # without a reference nothing changes
    wrong = shr.register_scan(scan, foot_axis_s1=np.array([0.0, -1.0]), reference_foot_s1=ref)         # the other end of the sheet: the foot pointing the other way
    assert not wrong['ok'] and not wrong['b_allowed'] and wrong['R'] is None and wrong['method'] is None and 'registration_implausible_vs_reference' in wrong['reasons']
    assert wrong['plausibility']['checked'] and wrong['plausibility']['angle_deg'] > 150.0                 # the half turn about the middle of the sheet moves a foot near the middle only a little: the direction is what shows it
    assert wrong['rejected']['method'] == 'sheet' and len(wrong['rejected']['R']) == 2                  # kept for the diagnosis
    sheet = shr.register_scan(scan, foot_axis_s1=np.array([0.0, -1.0]))
    ink = dict(scan, s1_from_ink=dict(R=sheet['R'], t=sheet['t']))                                      # the ink alignment on the wrong end is caught as well
    by_ink = shr.register_scan(ink, reference_foot_s1=ref)
    assert not by_ink['ok'] and 'registration_implausible_vs_reference' in by_ink['reasons'] and by_ink['rejected']['method'] == 'sheet'
    no_axis = shr.register_scan(scan, reference_foot_s1=ref)
    assert not no_axis['ok'] and 'sheet_end_ambiguous' in no_axis['reasons'] and no_axis['plausibility'] is None


def test_the_chain_mesh_fallback_keeps_its_limits_of_twenty_millimetres_and_thirty_degrees(foot_on_sheet):
    scan, truth = foot_on_sheet
    assert shr.REF_CENTROID_MM == 20.0 and shr.REF_ANGLE_DEG == 30.0
    assert shr.plausibility_limits('chain_mesh') == dict(centroid_mm=20.0, angle_deg=30.0)
    for shift, turn, ok in (((0.0, 15.0), 0.0, True), ((0.0, 26.0), 0.0, False), ((0.0, 0.0), 22.0, True), ((0.0, 0.0), 38.0, False)):
        Vc, Fc = chain_foot_of(scan, truth, shift, turn)
        ref = shr.reference_foot_from_mesh(Vc, Fc, 'L')
        assert ref['kind'] == 'chain_mesh'
        r = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=ref)
        assert r['ok'] is ok and r['b_allowed'] is ok and ('registration_implausible_vs_reference' in r['reasons']) is (not ok), (shift, turn, r['plausibility'])
        assert r['plausibility']['kind'] == 'chain_mesh' and (r['plausibility']['failed'] == []) is ok and (ok or ('centroid' if shift[1] else 'angle') in r['plausibility']['failed'])
    unreadable = shr.check_plausibility(np.eye(2), np.zeros(2), None, None, 'L', dict(kind='chain_mesh', centroid=[0.0, 0.0], heel_to_toe=[0.0, 1.0]))
    assert not unreadable['ok'] and not unreadable['checked'] and unreadable['reason'] == 'scan_has_no_mesh'


B4_FRAME = np.array([105.0, 148.5])                                                                      # the working frame of B4 = the chain world + the half page


def hull_reference_of(scan, truth, shift=(0.0, 0.0), turn_deg=0.0, **info):
    """The B4 hull reference as `scripts/b4_reference_foot.py` would hand it over for the foot of the scan standing at (shift, turn) of its true place: footprint points and axis in the working frame of B4 (y up, origin at the
    bottom-left corner of the page)."""
    Vc, Fc = chain_foot_of(scan, truth, shift, turn_deg)
    axis = shr.reference_foot_from_mesh(Vc, Fc, 'L')['heel_to_toe']                                         # stands for the B4 axis: the end of the footprint axis (the direction in S1 is the direction in the working frame, both y up)
    foot = Vc[Vc[:, 2] < shr.FOOT_Z_MAX_MM][:, :2] + B4_FRAME
    return shr.reference_foot_from_hull(foot, axis, reliable=True, reasons=[], **info)


def test_the_b4_hull_reference_is_put_into_s1_and_its_limits_are_the_ones_measured_on_foot3d():
    strip = np.array([[100.0, 20.0], [110.0, 20.0], [110.0, 60.0], [100.0, 60.0], [105.0, 40.0]])         # the working frame of B4: the page is y 0..297, up; a strip 10 x 40 mm along y
    ref = shr.reference_foot_from_hull(strip, [0.1, -2.0], reliable=True, reasons=[])
    assert ref['kind'] == 'b4_hull' and np.allclose(ref['centroid'], [105.0, 40.0 - 297.0]) and ref['reliable'] is True      # S1: Y up, origin at the top-left corner
    assert np.allclose(ref['heel_to_toe'], [0.0, -1.0]) and np.allclose(ref['b4_axis'], np.array([0.1, -2.0]) / np.linalg.norm([0.1, -2.0]))      # the principal axis of the footprint; the B4 axis only says which end is the toes
    assert np.allclose(shr.reference_foot_from_hull(strip, [0.0, 3.0])['heel_to_toe'], [0.0, 1.0])
    th = np.radians(14.0)
    u, v = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    c, ax = shr.polygon_moments(np.array([5.0, 7.0]) + np.array([[0, 0], [40, 0], [40, 20], [0, 20], [20, 10]]) @ np.array([u, v]))          # a 40 x 20 rectangle turned by 14 degrees: centre and long axis
    assert np.allclose(c, np.array([5.0, 7.0]) + 20.0 * u + 10.0 * v, atol=1e-9) and abs(abs(ax @ u) - 1.0) < 1e-9
    assert (shr.HULL_LATERAL_MM, shr.HULL_ALONG_MM, shr.HULL_ANGLE_DEG) == (6.7, 20.9, 5.0)                                         # scripts/hull_centroid_offset.py on Foot3D, no offset taken off
    assert shr.plausibility_limits('b4_hull') == dict(lateral_mm=6.7, along_mm=20.9, angle_deg=5.0) and shr.plausibility_limits(None) is None


def test_scan_and_hull_are_compared_by_the_same_construction_so_the_b4_axis_decides_only_the_end(foot_on_sheet):
    scan, truth = foot_on_sheet
    Vc, Fc = chain_foot_of(scan, truth)
    foot = Vc[Vc[:, 2] < shr.FOOT_Z_MAX_MM][:, :2] + B4_FRAME
    spec = np.asarray(shr.reference_foot_from_mesh(Vc, Fc, 'L')['heel_to_toe'])
    rot = np.array([[np.cos(np.radians(8.0)), -np.sin(np.radians(8.0))], [np.sin(np.radians(8.0)), np.cos(np.radians(8.0))]])
    for hint in (spec, rot @ spec, -(rot @ spec)):                                                          # an axis 8 degrees off: same reference; the sign of the hint turns the reference axis
        ref = shr.reference_foot_from_hull(foot, hint, reliable=True, reasons=[])
        r = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=ref)
        flipped = float(np.asarray(ref['heel_to_toe']) @ spec) < 0.0
        assert flipped is bool(hint @ spec < 0.0)
        assert r['plausibility']['checked'] and (r['plausibility']['angle_deg'] < 0.5) is (not flipped), r['plausibility']
    ref = shr.reference_foot_from_hull(foot, rot @ spec, reliable=True, reasons=[])
    pl = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=ref)['plausibility']
    assert pl['ok'] and pl['failed'] == [] and pl['angle_deg'] < 0.5 and abs(pl['lateral_mm']) < 1.0 and abs(pl['along_mm']) < 1.0          # the principal axis of the same footprint, whatever the B4 axis was


def test_the_hull_check_splits_the_centroid_across_and_along_the_foot_axis_and_all_three_must_hold(foot_on_sheet):
    scan, truth = foot_on_sheet
    axis = np.array([0.0, 1.0])
    # the reference foot stands at `shift` of the scan: scan minus hull = -shift, along positive toward the toes (+y), across positive to the left (-x)
    cases = (((0.0, 0.0), 0.0, []),                                                                        # same stance
             ((6.0, 0.0), 0.0, []), ((7.4, 0.0), 0.0, ['lateral']), ((-7.4, 0.0), 0.0, ['lateral']),      # across: 6.7 mm, either side
             ((0.0, 19.2), 0.0, []), ((0.0, 22.6), 0.0, ['along']),                                       # along, the scan behind the hull centroid: 20.9 mm (the hull is not symmetric at the heel and the leg)
             ((0.0, -19.2), 0.0, []), ((0.0, -22.6), 0.0, ['along']),                                     # along, the scan ahead of it
             ((0.0, 0.0), 4.3, []), ((0.0, 0.0), 5.7, ['angle']),                                          # direction: 5 degrees
             ((7.4, 22.6), 5.7, ['lateral', 'along', 'angle']))
    for shift, turn, failed in cases:
        ref = hull_reference_of(scan, truth, shift, turn)
        r = shr.register_scan(scan, foot_axis_s1=axis, reference_foot_s1=ref)
        pl = r['plausibility']
        assert pl['kind'] == 'b4_hull' and pl['checked'] and pl['failed'] == failed and pl['ok'] is (not failed), (shift, turn, pl)
        assert r['ok'] is (not failed) and r['b_allowed'] is (not failed) and ('registration_implausible_vs_reference' in r['reasons']) is bool(failed)
    pl = shr.register_scan(scan, foot_axis_s1=axis, reference_foot_s1=hull_reference_of(scan, truth, (2.0, 4.0)))['plausibility']        # signs: across positive to the left of heel-to-toe, along positive toward the toes
    assert pl['lateral_mm'] == pytest.approx(2.0, abs=1.0) and pl['along_mm'] == pytest.approx(-4.0, abs=1.0) and pl['centroid_distance_mm'] == pytest.approx(np.hypot(2.0, 4.0), abs=1.5)


def test_a_wrong_end_of_the_sheet_fails_the_hull_check_too(foot_on_sheet):
    scan, truth = foot_on_sheet
    ref = hull_reference_of(scan, truth)
    wrong = shr.register_scan(scan, foot_axis_s1=np.array([0.0, -1.0]), reference_foot_s1=ref)
    assert not wrong['ok'] and 'angle' in wrong['plausibility']['failed'] and wrong['plausibility']['angle_deg'] > 150.0 and wrong['rejected']['method'] == 'sheet'


def test_the_b4_hull_is_not_used_where_it_is_not_reliable_and_the_chain_mesh_takes_over(foot_on_sheet):
    scan, truth = foot_on_sheet
    Vc, Fc = chain_foot_of(scan, truth)
    mesh = shr.reference_foot_from_mesh(Vc, Fc, 'L')
    good = hull_reference_of(scan, truth)
    assert shr.choose_reference(good, mesh) is good and shr.choose_reference(good, None) is good
    bad = dict(good, reliable=False, reasons=['axis_unstable'])
    ch = shr.choose_reference(bad, mesh)
    assert ch['kind'] == 'chain_mesh' and ch['passed_over'] == dict(b4_hull=['axis_unstable']) and shr.choose_reference(None, mesh)['kind'] == 'chain_mesh' and shr.choose_reference(None, mesh)['passed_over'] is None
    reversed_b4 = dict(good, heel_to_toe=[0.0, -1.0])                                                      # reliable by its flags, but its ends are swapped against the chain mesh (the `b4_axis_reversed` check)
    ch = shr.choose_reference(reversed_b4, mesh)
    assert ch['kind'] == 'chain_mesh' and ch['passed_over'] == dict(b4_hull=['b4_axis_reversed_vs_chain_mesh'])
    assert shr.choose_reference(dict(good, reliable=None, reasons=[]), mesh)['passed_over'] == dict(b4_hull=['b4_reference_not_marked_reliable'])
    with_limits = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=hull_reference_of(scan, truth, (8.0, 0.0), 0.0))
    fallback = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=shr.choose_reference(dict(hull_reference_of(scan, truth, (8.0, 0.0)), reliable=False, reasons=['mask_anomaly']), mesh))
    assert not with_limits['ok'] and with_limits['plausibility']['failed'] == ['lateral']                    # 8 mm off across against the hull: out (6.7 mm)
    assert fallback['ok'] and fallback['plausibility']['kind'] == 'chain_mesh'                              # the fallback is the old 20 mm / 30 degrees against the chain mesh at its place
    neither = shr.register_scan(scan, foot_axis_s1=np.array([0.0, 1.0]), reference_foot_s1=shr.choose_reference(bad, None))
    assert not neither['ok'] and not neither['b_allowed'] and neither['plausibility']['kind'] is None and not neither['plausibility']['checked'] and neither['plausibility']['reason'] == 'no_reference_foot'
    assert 'registration_implausible_vs_reference' in neither['reasons'] and neither['rejected']['method'] == 'sheet'


def test_the_reasons_the_b4_hull_is_not_reliable():
    r = shr.b4_reference_reasons
    assert r([], 'leg', 60000, 0.3) == [] and r(['uncalibrated', 'sam_low_score:medial', 'edge_contact_endpoint:FL'], 'leg', 60000, 3.0) == []             # flags that do not touch the hull or its axis
    assert r(['mask_anomaly'], 'leg', 60000, 0.3) == ['mask_anomaly'] and r(['axis_unstable', 'heel_underconstrained'], 'leg', 60000, 0.3) == ['axis_unstable']
    assert r([], 'none', 60000, 0.3) == ['hull_axis_not_oriented_by_leg'] and r([], 'leg', 19, 0.3) == ['hull_footprint_too_small']
    assert r([], 'leg', 60000, 179.0) == ['b4_axis_reversed_vs_hull_axis'] and r([], 'leg', 60000, 90.0) == [] and r([], 'leg', 60000, None) == []
    assert r(['mask_anomaly', 'axis_unstable'], 'none', 5, 120.0) == ['mask_anomaly', 'axis_unstable', 'hull_footprint_too_small', 'hull_axis_not_oriented_by_leg', 'b4_axis_reversed_vs_hull_axis']


def test_the_hull_reference_script_rebuilds_the_hull_of_the_masks_and_puts_it_into_s1():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import b4_reference_foot as brf
    from test_direct_measure import make_scene, synthetic_foot
    cams, masks, contours, FL, FW, ms = make_scene()                                                       # the synthetic foot of the B4 tests: heel at y = 0, toes toward +y, a leg above the heel half
    parts, _, _ = synthetic_foot()
    P = np.vstack(parts)
    truth = shr.polygon_centroid(P[P[:, 2] < shr.FOOT_Z_MAX_MM][:, :2]) - np.array([0.0, 297.0])
    box = ((-120.0, 120.0), (-40.0, 340.0))
    ref = brf.reference_from_masks(cams, masks, [0.0, 1.0], ['uncalibrated'], box=box, group='synthetic')
    assert ref['kind'] == 'b4_hull' and ref['reliable'] is True and ref['reasons'] == [] and ref['group'] == 'synthetic' and ref['axes_working_frame']['oriented_by'] == 'leg'
    assert np.allclose(ref['centroid'], truth, atol=10.0) and ref['centroid'][1] < -100.0                      # S1: the page is at Y -297..0 (a frame mistake would put it at +150)
    assert np.degrees(np.arccos(np.clip(np.asarray(ref['heel_to_toe']) @ [0.0, 1.0], -1.0, 1.0))) < 6.0 and np.allclose(ref['b4_axis'], [0.0, 1.0]) and ref['footprint']['n_points'] > 20 and ref['axes_working_frame']['b4_vs_hull_deg'] < 5.0
    flipped = brf.reference_from_masks(cams, masks, [0.0, -1.0], [], box=box)                                  # a B4 axis with the ends swapped
    assert flipped['reliable'] is False and flipped['reasons'] == ['b4_axis_reversed_vs_hull_axis']
    unstable = brf.reference_from_masks(cams, masks, [0.0, 1.0], ['axis_unstable', 'mask_anomaly'], box=box)
    assert unstable['reliable'] is False and unstable['reasons'] == ['mask_anomaly', 'axis_unstable']
    empty = brf.reference_from_masks(cams, [np.zeros_like(m) for m in masks], [0.0, 1.0], [], box=box)
    assert empty['kind'] is None and empty['reliable'] is False and empty['reasons'] == ['hull_empty']


def test_command_line_checks_against_the_chain_mesh_and_reads_the_board_frame_of_the_axis_file(tmp_path, capsys):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s1_from_sheet as cli
    from measurement import synthetic_scan as ss
    V, F, to_sheet = build_foot_on_sheet(1.0)
    p = tmp_path / 'scan1.obj'
    ss.write_textured_obj(p, V, F)
    n_foot = len(make_foot(2.0)[0])
    first = len(V) - n_foot
    Vf, Ff = V[first:], F[(F >= first).all(axis=1)] - first
    xy = to_sheet(Vf[:, :2]) - np.array([105.0, -148.5])                                                  # the foot at its true place, A4-centre world
    chain = tmp_path / 'chain.obj'
    with open(chain, 'w') as fh:
        for v in np.c_[xy, Vf[:, 2]]:
            fh.write('v %.4f %.4f %.4f\n' % tuple(v))
        for f in Ff:
            fh.write('f %d %d %d\n' % tuple(f + 1))
    axes = tmp_path / 'foot_axis_s1.json'
    axes.write_text(json.dumps({'set1': {'heel_to_toe_S1': [0.0, -1.0]}, 'set2': {'heel_to_toe_S1': [0.0, 1.0]}}), encoding='utf-8')      # board frame: set1 toes up the page (right), set2 down (wrong)
    ok = cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'ok'), '--axis-json', str(axes), '--axis-set', 'set1', '--reference-mesh', str(chain)])
    reg = ok['scans'][0]['registration']
    assert reg['ok'] and reg['b_allowed'] and reg['plausibility']['ok'] and reg['plausibility']['centroid_distance_mm'] < 5.0 and ok['foot_axis']['primary'] == pytest.approx([0.0, 1.0], abs=1e-6)
    assert ok['reference_foot']['heel_to_toe'][1] > 0.9 and ok['foot_axis']['frame'].startswith('S1')
    bad = cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'bad'), '--axis-json', str(axes), '--axis-set', 'set2', '--reference-mesh', str(chain)])
    rb = bad['scans'][0]['registration']
    assert not rb['ok'] and not rb['b_allowed'] and 'registration_implausible_vs_reference' in rb['reasons'] and rb['plausibility']['angle_deg'] > 150.0 and rb['R'] is None
    board = cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'board'), '--foot-axis', '0', '-1', '--axis-frame', 'board', '--reference-mesh', str(chain)])
    assert board['foot_axis']['primary'] == pytest.approx([0.0, 1.0], abs=1e-6) and board['scans'][0]['registration']['ok']
    unit_m = tmp_path / 'chain_m.obj'
    with open(unit_m, 'w') as fh:
        for v in np.c_[xy, Vf[:, 2]] / 1000.0:
            fh.write('v %.7f %.7f %.7f\n' % tuple(v))
        for f in Ff:
            fh.write('f %d %d %d\n' % tuple(f + 1))
    metres = cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / 'metres'), '--axis-json', str(axes), '--axis-set', 'set1', '--reference-mesh', str(unit_m), '--reference-mesh-units', 'm'])
    assert metres['scans'][0]['registration']['plausibility']['ok']


def test_command_line_uses_the_b4_hull_record_and_falls_back_on_the_chain_mesh(tmp_path):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s1_from_sheet as cli
    from measurement import synthetic_scan as ss
    V, F, to_sheet = build_foot_on_sheet(1.0)
    p = tmp_path / 'scan1.obj'
    ss.write_textured_obj(p, V, F)
    n_foot = len(make_foot(2.0)[0])
    first = len(V) - n_foot
    Vf, Ff = V[first:], F[(F >= first).all(axis=1)] - first
    xy = to_sheet(Vf[:, :2]) - np.array([105.0, -148.5])                                                  # the foot at its true place, A4-centre world
    chain = tmp_path / 'chain.obj'
    with open(chain, 'w') as fh:
        for v in np.c_[xy, Vf[:, 2]]:
            fh.write('v %.4f %.4f %.4f\n' % tuple(v))
        for f in Ff:
            fh.write('f %d %d %d\n' % tuple(f + 1))
    low = np.c_[xy, Vf[:, 2]]
    foot_b4 = low[low[:, 2] < shr.FOOT_Z_MAX_MM][:, :2] + B4_FRAME                                         # footprint of the hull in the working frame of B4

    def record(name, shift=(0.0, 0.0), axis=(0.0, 1.0), **kw):
        rec = dict(shr.reference_foot_from_hull(foot_b4 + np.asarray(shift, float), axis, reliable=True, reasons=[]), schema='b4_reference_foot/1', group='trial', **kw)
        f = tmp_path / name
        f.write_text(json.dumps(rec), encoding='utf-8')
        return str(f)

    def go(tag, *extra):
        return cli.main(['--subject', 'trial', '--side', 'L', '--scans', str(p), '--out', str(tmp_path / tag), '--foot-axis', '0', '1', *extra])

    good = go('good', '--reference-b4', record('good.json'))
    reg = good['scans'][0]['registration']
    assert reg['ok'] and reg['b_allowed'] and reg['plausibility']['kind'] == 'b4_hull' and reg['plausibility']['failed'] == [] and good['reference_foot']['kind'] == 'b4_hull'
    off = go('off', '--reference-b4', record('off.json', shift=(8.0, 0.0)))                                # 8 mm across: the stance differs
    ro = off['scans'][0]['registration']
    assert not ro['ok'] and not ro['b_allowed'] and ro['plausibility']['failed'] == ['lateral'] and 'registration_implausible_vs_reference' in ro['reasons'] and ro['rejected']['method'] == 'sheet'
    unreliable = go('unrel', '--reference-b4', record('unrel.json', shift=(30.0, 0.0)), '--reference-mesh', str(chain))
    ru = unreliable['scans'][0]['registration']
    assert not ru['ok'] and ru['plausibility']['kind'] == 'b4_hull'                                          # reliable hull 30 mm off: fails against the hull, the mesh is not consulted
    bad = json.loads((tmp_path / 'unrel.json').read_text(encoding='utf-8'))
    bad.update(reliable=False, reasons=['axis_unstable'])
    (tmp_path / 'unrel2.json').write_text(json.dumps(bad), encoding='utf-8')
    fb = go('fb', '--reference-b4', str(tmp_path / 'unrel2.json'), '--reference-mesh', str(chain))
    rf = fb['scans'][0]['registration']
    assert rf['ok'] and rf['plausibility']['kind'] == 'chain_mesh' and fb['reference_foot']['passed_over'] == dict(b4_hull=['axis_unstable'])
    none = go('none', '--reference-b4', str(tmp_path / 'unrel2.json'))
    rn = none['scans'][0]['registration']
    assert not rn['ok'] and not rn['plausibility']['checked'] and rn['plausibility']['reason'] == 'no_reference_foot' and 'registration_implausible_vs_reference' in rn['reasons']
    wrong = tmp_path / 'wrong.json'
    wrong.write_text(json.dumps(dict(kind='b4_hull')), encoding='utf-8')
    with pytest.raises(SystemExit):
        go('wrong', '--reference-b4', str(wrong))


def _keys(x, acc=None):
    acc = set() if acc is None else acc
    if isinstance(x, dict):
        for k, v in x.items():
            acc.add(k)
            _keys(v, acc)
    elif isinstance(x, list):
        for v in x:
            _keys(v, acc)
    return acc
