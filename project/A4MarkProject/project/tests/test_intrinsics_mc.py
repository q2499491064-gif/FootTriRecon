"""Uncertainty of the pooled intrinsics of a two-group zoom class (rule of 2026-10-19): class status, draws from the covariance, the term, how it enters the B4 record, and the rectified-frame arithmetic
(cameras and mask carry) that the draws are run through."""
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from direct_measure import intrinsics_mc as imc  # noqa: E402
from reconstruction.marked_a4_v2_chain import rectified_frame as rf  # noqa: E402

K0 = np.array([[4900.0, 0.0, 2850.0], [0.0, 4890.0, 1640.0], [0.0, 0.0, 1.0]])
D0 = np.array([0.10, -0.25, 0.004, -0.003])


def fit_record(cov=None):
    names = ['fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2']
    if cov is None:
        sd = np.array([30.0, 28.0, 20.0, 40.0, 0.03, 0.12, 0.002, 0.002])
        corr = np.eye(8)
        corr[0, 1] = corr[1, 0] = 0.9
        corr[4, 5] = corr[5, 4] = -0.95
        cov = corr * np.outer(sd, sd)
    return dict(model='brown4', fx=K0[0, 0], fy=K0[1, 1], cx=K0[0, 2], cy=K0[1, 2], distortion=list(D0) + [0.0], parameter_names=names, parameter_cov=np.asarray(cov).tolist())


# ---------------------------------------------------------------------------------------------------------------------------------- class status

@pytest.mark.parametrize('n_groups,selected,status,reason,term', [
    (1, 'radial2', 'failed', 'single_group_zoom_class', False),
    (1, None, 'failed', 'no_pooled_calibration', False),
    (2, None, 'failed', 'no_pooled_calibration', False),
    (2, 'brown4', 'small_n', None, True),
    (2, 'pinhole', 'small_n', None, True),
    (3, 'radial2', 'ok', None, False),
    (7, 'radial2', 'ok', None, False),
])
def test_zoom_class_status_truth_table(n_groups, selected, status, reason, term):
    s = imc.zoom_class_status(n_groups, selected)
    assert (s['status'], s['reason'], s['intrinsics_term']) == (status, reason, term)
    assert s['flags'] == ([imc.ZOOM_CLASS_SMALL_N] if status == 'small_n' else [])


def test_a_class_without_groups_is_an_error():
    with pytest.raises(ValueError):
        imc.zoom_class_status(0, 'radial2')


# ---------------------------------------------------------------------------------------------------------------------------------- the draws

def test_parameter_vector_round_trips_through_the_intrinsics():
    fit = fit_record()
    names, theta, cov = imc.parameter_vector(fit)
    k, dist = imc.intrinsics_from_vector(fit, names, theta)
    assert np.allclose(k, K0) and np.allclose(dist, D0)
    assert np.allclose(cov, cov.T)
    k2, d2 = imc.intrinsics_from_vector(fit, ['k2'], [-0.4])
    assert np.allclose(k2, K0) and np.allclose(d2, [0.10, -0.4, 0.004, -0.003])


def test_parameters_that_cannot_be_drawn_are_refused():
    fit = fit_record()
    fit['parameter_names'] = fit['parameter_names'][:-1] + ['k3']
    with pytest.raises(ValueError):
        imc.parameter_vector(fit)
    fit = fit_record()
    fit['parameter_cov'] = np.eye(5).tolist()
    with pytest.raises(ValueError):
        imc.parameter_vector(fit)


def test_draws_follow_the_covariance_and_the_seed():
    fit = fit_record()
    draws = imc.draw_intrinsics(fit, 6000, seed=3)
    theta = np.array([[d['params'][n] for n in fit['parameter_names']] for d in draws])
    cov = np.array(fit['parameter_cov'])
    assert np.allclose(theta.mean(axis=0), [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], *D0], atol=4 * np.sqrt(np.diag(cov)) / np.sqrt(len(theta)))
    scale = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    assert (np.abs(np.cov(theta.T) - cov) <= 0.08 * scale).all()                      # sampling error of 6000 draws, relative to each pair of standard deviations
    again = imc.draw_intrinsics(fit, 6000, seed=3)
    assert np.array_equal(draws[17]['K'], again[17]['K']) and np.array_equal(draws[17]['dist'], again[17]['dist'])
    other = imc.draw_intrinsics(fit, 6000, seed=4)
    assert not np.array_equal(draws[17]['K'], other[17]['K'])
    d = draws[0]
    assert d['K'][0][1] == 0 and d['K'][2][2] == 1 and d['dist'].shape == (4,)


def test_a_covariance_with_a_negative_eigenvalue_is_made_semidefinite():
    cov = np.diag([4.0, 4.0, 4.0, 4.0, 1e-4, 1e-4, 1e-6, 1e-6])
    cov[0, 1] = cov[1, 0] = 4.0000001                       # numerically indefinite
    draws = imc.draw_intrinsics(fit_record(cov), 50, seed=1)
    assert all(np.isfinite(d['K']).all() and np.isfinite(d['dist']).all() for d in draws)


def test_a_subset_draws_only_its_block_and_leaves_the_rest_at_the_pooled_value():
    fit = fit_record()
    draws = imc.draw_intrinsics(fit, 400, seed=2, subset=('k1', 'k2'))
    assert all(d['K'][0][0] == K0[0, 0] and d['K'][1][2] == K0[1, 2] and d['dist'][2] == D0[2] for d in draws)
    k = np.array([[d['dist'][0], d['dist'][1]] for d in draws])
    assert k.std(axis=0)[0] == pytest.approx(0.03, rel=0.15) and k.std(axis=0)[1] == pytest.approx(0.12, rel=0.15)
    assert np.corrcoef(k.T)[0, 1] < -0.9                                           # the correlation of k1 and k2 of the covariance is kept
    with pytest.raises(ValueError):
        imc.draw_intrinsics(fit, 3, seed=0, subset=('k3',))


# ---------------------------------------------------------------------------------------------------------------------------------- the term

def test_term_is_the_spread_of_the_draws_and_keeps_the_mean_shift_apart():
    nominal = dict(FL=200.0, FW=90.0)
    draws = [dict(FL=200.0 + x, FW=90.0 - 2 * x) for x in (-1.0, 0.0, 1.0, 2.0)]                # mean shift 0.5 in FL
    t = imc.term_from_draws(nominal, draws)
    assert t['FL']['sigma'] == pytest.approx(np.std([-1, 0, 1, 2], ddof=1))
    assert t['FL']['mean_shift'] == pytest.approx(0.5) and t['FW']['mean_shift'] == pytest.approx(-1.0)
    assert t['FL']['rms_about_nominal'] == pytest.approx(np.sqrt(np.mean([1, 0, 1, 4]))) and t['FL']['max_abs'] == 2.0 and t['FL']['n'] == 4
    assert 'control_rms' not in t['FL']
    controls = [dict(FL=200.3, FW=90.0), dict(FL=199.7, FW=90.4)]
    tc = imc.term_from_draws(nominal, draws, controls)
    assert tc['FL']['control_rms'] == pytest.approx(0.3) and tc['FW']['control_rms'] == pytest.approx(np.sqrt(0.08)) and tc['FL']['n_controls'] == 2


def test_draws_with_only_bounds_are_counted_and_left_out_of_the_sigma():
    nominal = dict(FL=200.0, FW=90.0)
    draws = [dict(FL=200.0 + x, FW=90.0) for x in (-1.0, 0.0, 1.0)] + [dict(FL=203.0, FW=90.0, bounds_only=dict(FL=True, FW=False))]
    t = imc.term_from_draws(nominal, draws)
    assert t['FL']['n'] == 3 and t['FL']['n_bounds_only'] == 1 and t['FL']['sigma'] == pytest.approx(1.0)
    assert t['FL']['bounds_only_fraction'] == 0.25 and t['FL']['unstable'] and not t['FW']['unstable']
    assert t['FL']['sigma_with_bounds_only'] == pytest.approx(np.std([-1, 0, 1, 3], ddof=1))
    assert t['FW']['n'] == 4 and t['FW']['n_bounds_only'] == 0 and 'sigma_with_bounds_only' not in t['FW']


def draws_with_bounds_only(n, n_bounds_only):
    """n draws with FL spread over [-1, 1] mm, the first n_bounds_only of them bounds-only for FL (a point value, as B4 has it)."""
    x = np.linspace(-1.0, 1.0, n)
    return [dict(FL=200.0 + x[i], FW=90.0 + 0.1 * x[i], bounds_only=dict(FL=i < n_bounds_only, FW=False)) for i in range(n)]


def test_more_than_five_percent_bounds_only_draws_make_the_quantity_unstable():
    nominal = dict(FL=200.0, FW=90.0)
    for n_bo, unstable in ((0, False), (1, False), (2, False), (3, True), (10, True)):                  # 5 % of 40 draws is 2
        t = imc.term_from_draws(nominal, draws_with_bounds_only(40, n_bo))
        assert t['FL']['unstable'] is unstable and t['FL']['n_bounds_only'] == n_bo and t['FL']['n'] == 40 - n_bo
        assert t['FL']['bounds_only_fraction'] == pytest.approx(n_bo / 40)
        assert not t['FW']['unstable']
        assert np.isfinite(t['FL']['sigma'])                                                           # the sigma is still the spread of the draws that have a value


def test_without_two_usable_draws_the_sigma_is_not_defined_and_the_quantity_is_unstable():
    t = imc.term_from_draws(dict(FL=200.0, FW=90.0), draws_with_bounds_only(5, 4))
    assert t['FL']['unstable'] and np.isnan(t['FL']['sigma']) and t['FL']['n'] == 1 and np.isfinite(t['FW']['sigma'])


def test_term_needs_two_draws():
    with pytest.raises(ValueError):
        imc.term_from_draws(dict(FL=1.0, FW=1.0), [dict(FL=1.0, FW=1.0)])


def b4_record(split=True):
    def q(sig, shared, nonshared):
        o = dict(estimate=1.0, sigma=sig, lower=0.0, upper=2.0, flags=['edge_contact_endpoint:FL'])
        if split:
            o.update(sigma_shared=shared, sigma_nonshared=nonshared, sigma_all_components=float(np.hypot(shared, nonshared)))
        return o
    return dict(FL=q(1.6, 0.65, 1.27), FW=q(0.8, 0.30, 0.50), qc=dict(flags=['uncalibrated']))


def test_apply_term_adds_in_quadrature_to_the_non_shared_sigma_only():
    rec = b4_record()
    before = copy.deepcopy(rec)
    term = {q: dict(sigma=s) for q, s in (('FL', 0.5), ('FW', 0.2))}
    status = imc.zoom_class_status(2, 'brown4')
    out = imc.apply_term(rec, term, status)
    assert rec == before                                                            # the input record is not touched
    assert out['FL']['sigma_nonshared'] == pytest.approx(np.hypot(1.27, 0.5))
    assert out['FL']['sigma_nonshared_before_intrinsics'] == 1.27 and out['FL']['sigma_intrinsics'] == 0.5
    assert out['FL']['sigma_all_components'] == pytest.approx(np.hypot(0.65, np.hypot(1.27, 0.5)))
    assert out['FW']['sigma_nonshared'] == pytest.approx(np.hypot(0.5, 0.2))
    for q in ('FL', 'FW'):
        assert (out[q]['sigma'], out[q]['lower'], out[q]['upper'], out[q]['sigma_shared']) == (rec[q]['sigma'], rec[q]['lower'], rec[q]['upper'], rec[q]['sigma_shared'])
        assert out[q]['flags'].count(imc.ZOOM_CLASS_SMALL_N) == 1
    assert out['qc']['flags'] == ['uncalibrated', imc.ZOOM_CLASS_SMALL_N]
    assert out['intrinsics_mc']['status'] == 'small_n' and out['intrinsics_mc']['term']['FL']['sigma'] == 0.5
    again = imc.apply_term(out, term, status)                                       # the flag is not stacked (the sigma would be: callers apply the term once)
    assert again['FL']['flags'].count(imc.ZOOM_CLASS_SMALL_N) == 1 and again['qc']['flags'].count(imc.ZOOM_CLASS_SMALL_N) == 1


def test_apply_term_flags_the_unstable_quantity_and_does_not_add_an_undefined_sigma():
    rec = b4_record()
    term = imc.term_from_draws(dict(FL=200.0, FW=90.0), draws_with_bounds_only(40, 3))                  # FL unstable, FW fine
    out = imc.apply_term(rec, term, imc.zoom_class_status(2, 'brown4'))
    assert imc.INTRINSICS_MC_UNSTABLE in out['FL']['flags'] and imc.INTRINSICS_MC_UNSTABLE not in out['FW']['flags']
    assert out['qc']['flags'] == ['uncalibrated', imc.ZOOM_CLASS_SMALL_N, imc.INTRINSICS_MC_UNSTABLE] and out['intrinsics_mc']['unstable'] == ['FL']
    assert out['FL']['sigma_nonshared'] == pytest.approx(np.hypot(1.27, term['FL']['sigma']))        # a defined sigma is added even when the quantity is unstable
    undefined = imc.term_from_draws(dict(FL=200.0, FW=90.0), draws_with_bounds_only(5, 4))
    out = imc.apply_term(rec, undefined, imc.zoom_class_status(2, 'brown4'))
    assert out['FL']['sigma_nonshared'] == 1.27 and out['FL']['sigma_nonshared_before_intrinsics'] == 1.27 and np.isnan(out['FL']['sigma_intrinsics'])
    assert out['FL']['sigma_all_components'] == pytest.approx(np.hypot(0.65, 1.27)) and imc.INTRINSICS_MC_UNSTABLE in out['FL']['flags']
    stable = imc.apply_term(rec, imc.term_from_draws(dict(FL=200.0, FW=90.0), draws_with_bounds_only(40, 1)), imc.zoom_class_status(2, 'brown4'))
    assert imc.INTRINSICS_MC_UNSTABLE not in stable['qc']['flags'] and stable['intrinsics_mc']['unstable'] == []


def test_apply_term_on_a_record_without_the_split_keeps_the_sigma_next_to_it():
    out = imc.apply_term(b4_record(split=False), {q: dict(sigma=0.4) for q in imc.QUANTITIES}, imc.zoom_class_status(2, 'brown4'))
    assert out['FL']['sigma_intrinsics'] == 0.4 and 'sigma_nonshared' not in out['FL']


# ---------------------------------------------------------------------------------------------------------------------------------- the rectified frame

def world_to_board(x):
    return rf.S @ np.asarray(x, float) + rf.PAGE_MM


def test_camera_entry_is_the_undistorted_resized_image_of_the_photo():
    """Closed loop: a world point projected through the landscape photo (pose, intrinsics, distortion), undistorted and rectified (Q, rect_k), resized, lands where the exported pinhole camera projects it."""
    rvec = np.array([2.6, 0.15, -0.3])
    tvec = np.array([-60.0, 30.0, 410.0])
    a = rf.resize_matrix()
    cam = rf.camera_entry(K0, rvec, tvec, a)
    pts = np.array([[10.0, 20.0, 5.0], [-40.0, 90.0, 30.0], [30.0, 150.0, 60.0], [0.0, 0.0, 0.0]])
    for dist in (D0, np.zeros(4)):
        board = np.array([world_to_board(p) for p in pts])
        photo = cv2.projectPoints(board, rvec, tvec, K0, dist)[0].reshape(-1, 2)
        und = cv2.undistortPointsIter(photo[:, None, :], K0, dist, rf.Q, rf.rect_k(K0, a), (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-13)).reshape(-1, 2)
        expected = (a @ np.column_stack((und, np.ones(len(und)))).T).T[:, :2]
        r, t, k = np.array(cam['R']), np.array(cam['t']), np.array(cam['K'])
        cam_pts = (r @ pts.T).T + t
        got = (k @ cam_pts.T).T
        got = got[:, :2] / got[:, 2:]
        assert np.allclose(got, expected, atol=2e-3), (dist, got, expected)
    assert (cam['width'], cam['height'], cam['distortion']) == (480, 640, None)
    assert np.allclose(cam['camera_center_mm'], -np.array(cam['R']).T @ np.array(cam['t']))


def test_source_pixels_invert_the_rectification():
    a = rf.resize_matrix()
    src = rf.source_pixels(K0, D0, a)
    frame = np.stack(np.meshgrid(np.arange(480), np.arange(640)), -1).reshape(-1, 2).astype(float)
    back = cv2.undistortPointsIter(src[:, None, :].astype(np.float64), K0, D0, rf.Q, rf.rect_k(K0, a), (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-13)).reshape(-1, 2)
    back = (a @ np.column_stack((back, np.ones(len(back)))).T).T[:, :2]
    assert np.abs(back - frame).max() < 5e-3


def disc(radius, centre=(240, 320), shape=(640, 480)):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, centre, int(radius), 255, -1)
    return m


def test_carry_to_the_same_intrinsics_changes_nothing():
    m = disc(90)
    assert np.array_equal(rf.carry_mask(m, K0, D0, K0, D0), m)


def test_a_focal_change_moves_the_camera_not_the_mask():
    """The rectified frame is the photo at a fixed scale (focal sqrt(fx fy) * 1920 / 5712 against fx): a focal change leaves the silhouette alone and changes the exported camera matrix."""
    m = disc(100)
    k2 = K0.copy()
    k2[0, 0] *= 1.05
    k2[1, 1] *= 1.05
    d = np.zeros(4)
    assert np.array_equal(rf.carry_mask(m, K0, d, k2, d), m)
    f0, f1 = rf.rect_k(K0)[0, 0], rf.rect_k(k2)[0, 0]
    assert f1 / f0 == pytest.approx(1.05)
    c0 = rf.camera_entry(K0, [2.6, 0.1, -0.2], [0.0, 0.0, 400.0])
    c1 = rf.camera_entry(k2, [2.6, 0.1, -0.2], [0.0, 0.0, 400.0])
    assert c1['K'][0][0] / c0['K'][0][0] == pytest.approx(1.05)


def test_carry_follows_a_principal_point_shift_at_the_scale_of_the_frame():
    m = disc(100)
    k2 = K0.copy()
    k2[0, 2] += 30.0                                                                 # landscape x = portrait y of the frame
    moved = rf.carry_mask(m, K0, D0 * 0, k2, D0 * 0)
    ys, xs = np.nonzero(moved)
    scale = 1920 / 5712 / 3
    assert abs(ys.mean() - 320) == pytest.approx(30.0 * scale, abs=0.5) and abs(xs.mean() - 240) < 0.15      # the edge of a binary mask is re-sampled to whole pixels: the shift of 3.36 px comes out as 3
    back = rf.carry_mask(moved, k2, D0 * 0, K0, D0 * 0)
    assert ((back > 0) & (m > 0)).sum() / ((back > 0) | (m > 0)).sum() > 0.97


def test_carry_through_a_distortion_change_moves_the_edge_by_the_radial_difference():
    """New frame pixel at normalised radius r reads the old pixel at r + (k1' - k1) r^3: a disc of radius R in the old frame has radius R - dk1 r^3 f (frame px) in the new one."""
    radius = 230
    m = disc(radius)
    d2 = D0.copy()
    d2[0] += 0.05
    moved = rf.carry_mask(m, K0, D0, K0, d2)
    f_frame = rf.camera_entry(K0, [2.6, 0.1, -0.2], [0.0, 0.0, 400.0])['K'][0][0]
    r_n = radius / f_frame
    predicted = 0.05 * r_n ** 3 * f_frame                                              # about 2 px
    got = radius - np.sqrt((moved > 0).sum() / np.pi)
    assert predicted > 1.5
    assert got == pytest.approx(predicted, abs=0.6)


# ---------------------------------------------------------------------------------------------------------------------------------- the driver, status paths

def test_the_driver_writes_a_status_and_no_term_when_the_class_is_not_a_two_group_class(tmp_path):
    import b4_intrinsics_mc as driver
    for groups, selected, status in (([f'g{i}' for i in range(3)], 'radial2', 'ok'), (['g0'], 'radial2', 'failed'), (['g0', 'g1'], None, 'failed')):
        b2 = tmp_path / f'b2_{status}_{len(groups)}_{selected}' / 'rigid'
        b2.mkdir(parents=True)
        (b2 / 'pooled.json').write_text(json.dumps({'(1.2,)': dict(groups=groups, n_views=3 * len(groups), selected=selected, status='x', fit=None, tie=None)}))
        out = tmp_path / ('out_' + b2.parent.name)
        res = driver.main(['--data', str(tmp_path), '--b2', str(b2.parent), '--zoom', '(1.2,)', '--groups', 'g0', '--out', str(out)])
        assert res['status'] == status and res['intrinsics_term'] is False
        assert json.loads((out / 'intrinsics_mc.json').read_text())['status']['status'] == status
