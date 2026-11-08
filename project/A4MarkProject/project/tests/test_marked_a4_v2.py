"""Tests for the new-board (marktable.pdf) geometry and detector."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from reconstruction.marked_a4_v2 import detect_board, load_board_spec
from reconstruction.marked_a4_v2.synthetic import (landmark_ground_truth, pose_looking_at_board,
                                                  render_board)

PDF = Path('D:/LQQ/FootTriRecon/datasets/MarkTable/marktable.pdf')
K = np.array([[2800.0, 0, 1200.0], [0, 2800.0, 800.0], [0, 0, 1]])
SIZE = (2400, 1600)


@pytest.fixture(scope='module')
def spec():
    return load_board_spec()


def test_spec_matches_measured_pdf_geometry(spec):
    centres = {n: d['center_mm'] for n, d in spec.diamonds.items()}
    assert centres == {'TL': [30.0, 30.0], 'TR': [180.0, 30.0], 'BL': [30.0, 267.0], 'BR': [180.0, 267.0]}
    assert spec.marker_ids == list(range(16))
    assert spec.page_mm == (210.0, 297.0)
    assert spec.raw['chess_square_mm'] == 10.0 and spec.raw['marker_side_mm'] == 7.0
    assert len(spec.saddles) == 16
    assert spec.raw['expected_point_counts']['total'] == 80


def test_spec_hash_tracks_pdf(spec):
    if not PDF.exists():
        pytest.skip('marktable.pdf not available on this machine')
    assert spec.raw['source']['pdf_sha256'] == hashlib.sha256(PDF.read_bytes()).hexdigest()


def _errors(obs, spec, rvec, tvec):
    truth = landmark_ground_truth(spec, K, rvec, tvec)
    errors = [np.linalg.norm(np.array(p['image_px']) - truth[p['label']][1]) for p in obs['points']]
    assert errors, 'no landmarks'
    return np.array(errors)


def test_full_board_landscape_subpixel(spec):
    rvec, tvec = pose_looking_at_board(spec, distance_mm=520.0, tilt_deg=(25.0, 5.0), roll_deg=2.0)
    image = render_board(spec, K, rvec, tvec, SIZE, seed=1)
    obs = detect_board(image, spec)
    assert obs['status'] == 'ok'
    assert obs['n_markers'] == 16 and obs['n_saddles'] == 16 and obs['n_points'] == 80
    errors = _errors(obs, spec, rvec, tvec)
    assert np.sqrt(np.mean(errors ** 2)) < 0.5          # marker corners carry a blur bias (~0.4 px)
    assert errors.max() < 1.0
    truth = landmark_ground_truth(spec, K, rvec, tvec)
    saddle = [np.linalg.norm(np.array(p['image_px']) - truth[p['label']][1])
              for p in obs['points'] if p['kind'] == 'saddle']
    assert np.sqrt(np.mean(np.square(saddle))) < 0.2    # chess saddles are measured to ~0.1 px


def test_portrait_image_same_result(spec):
    rvec, tvec = pose_looking_at_board(spec, distance_mm=560.0, tilt_deg=(15.0, -4.0), roll_deg=-3.0)
    image = render_board(spec, K, rvec, tvec, SIZE, seed=2)
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    obs = detect_board(rotated, spec)
    assert obs['status'] == 'ok' and obs['capture_orientation'] == 'portrait'
    assert obs['n_markers'] == 16 and obs['n_saddles'] == 16


def test_two_diamonds_are_enough(spec):
    rvec, tvec = pose_looking_at_board(spec, distance_mm=520.0, tilt_deg=(30.0, 0.0), roll_deg=1.0)
    image = render_board(spec, K, rvec, tvec, SIZE, seed=3)
    truth = landmark_ground_truth(spec, K, rvec, tvec)
    # cover the two diamonds that are far from the camera (TL, TR rows) like a leg would
    bottom_row_y = min(truth[f'm{i}:TL'][1][1] for i in (8, 12))
    image[: int(bottom_row_y - 60)] = 120
    obs = detect_board(image, spec)
    assert obs['status'] == 'ok'
    assert len(obs['visible_diamonds']) == 2
    errors = _errors(obs, spec, rvec, tvec)
    assert np.sqrt(np.mean(errors ** 2)) < 0.5


def test_single_diamond_is_flagged_insufficient(spec):
    rvec, tvec = pose_looking_at_board(spec, distance_mm=520.0, tilt_deg=(10.0, 0.0), roll_deg=0.0)
    image = render_board(spec, K, rvec, tvec, SIZE, seed=4)
    truth = landmark_ground_truth(spec, K, rvec, tvec)
    cut_y = int(truth['m0:BL'][1][1] + 60)
    cut_x = int(truth['m4:TL'][1][0] - 60)
    blank = np.full_like(image, 120)
    blank[:cut_y, :cut_x] = image[:cut_y, :cut_x]
    obs = detect_board(blank, spec)
    assert obs['status'] in ('insufficient', 'failed')
    assert obs['n_points'] <= 24


def test_no_board_fails_cleanly(spec):
    image = np.random.default_rng(0).integers(80, 160, (800, 1200), dtype=np.uint8)
    obs = detect_board(image, spec)
    assert obs['status'] == 'failed' and obs['n_points'] == 0


# ---------------------------------------------------------------- calibration (B2)
from reconstruction.marked_a4_v2.calibrate import calibrate, select_model  # noqa: E402


def _three_views(spec, k, dist, seeds=(11, 12, 13)):
    poses = [
        pose_looking_at_board(spec, 520.0, (12.0, 0.0), 2.0),
        pose_looking_at_board(spec, 430.0, (52.0, 25.0), -1.5, shift_mm=(0, 40)),
        pose_looking_at_board(spec, 450.0, (48.0, -30.0), 3.0, shift_mm=(0, 40)),
    ]
    obs = []
    for (rvec, tvec), seed, name in zip(poses, seeds, ('top', 'medial', 'lateral')):
        image = render_board(spec, k, rvec, tvec, SIZE, dist=dist, seed=seed)
        o = detect_board(image, spec)
        o['view'] = name
        obs.append(o)
    return obs, poses


def test_calibration_recovers_known_camera(spec):
    k_true = np.array([[3000.0, 0, 1210.0], [0, 3010.0, 790.0], [0, 0, 1.0]])
    dist_true = np.array([0.10, -0.25, 0.0, 0.0, 0.0])
    obs, poses = _three_views(spec, k_true, dist_true)
    assert all(o['status'] == 'ok' for o in obs), [o['status'] for o in obs]
    result = calibrate(obs, SIZE, model='radial2', heldout=False)
    std = result['parameter_std']
    # focal lengths within 0.5 %, principal point within 3 sigma of the reported uncertainty
    assert abs(result['fx'] - 3000.0) / 3000.0 < 0.005
    assert abs(result['fy'] - 3010.0) / 3010.0 < 0.005
    assert abs(result['cx'] - 1210.0) < max(3.0, 3 * std['cx'])
    assert abs(result['cy'] - 790.0) < 3 * std['cy'] and std['cy'] < 25.0
    assert abs(result['distortion'][0] - 0.10) < 0.03
    assert result['rms_px'] < 0.5
    # camera-to-board distance of the first view recovered within 0.5 %
    d_true = float(np.linalg.norm(poses[0][1]))
    assert abs(result['per_view'][0]['distance_mm'] - d_true) / d_true < 0.005


def test_model_selection_prefers_distortion_when_present(spec):
    k_true = np.array([[3000.0, 0, 1200.0], [0, 3000.0, 800.0], [0, 0, 1.0]])
    dist_true = np.array([0.18, -0.4, 0.0, 0.0, 0.0])
    obs, _ = _three_views(spec, k_true, dist_true, seeds=(21, 22, 23))
    sel = select_model(obs, SIZE, candidates=('pinhole', 'radial2'))
    assert sel['selected'] == 'radial2'
    h = sel['heldout_by_model']
    assert h['radial2'] < 0.8 * h['pinhole']


def test_two_views_need_constraints(spec):
    k_true = np.array([[3000.0, 0, 1200.0], [0, 3000.0, 800.0], [0, 0, 1.0]])
    obs, _ = _three_views(spec, k_true, np.zeros(5), seeds=(31, 32, 33))
    with pytest.raises(ValueError):
        calibrate(obs[:2], SIZE, model='pinhole', heldout=False)
    result = calibrate(obs[:2], SIZE, model='pinhole', fix_aspect=True, fix_principal=True, heldout=False)
    assert abs(result['fx'] - 3000.0) / 3000.0 < 0.01


def test_block_free_calibration_recovers_diamond_offsets(spec):
    k_true = np.array([[3000.0, 0, 1200.0], [0, 3000.0, 800.0], [0, 0, 1.0]])
    offsets = {'TR': (1.2, -0.8, 0.8), 'BL': (-0.7, 1.0, -1.0), 'BR': (0.5, 0.5, 0.5)}
    poses = [pose_looking_at_board(spec, 520.0, (12.0, 0.0), 2.0),
             pose_looking_at_board(spec, 430.0, (45.0, 25.0), -1.5, shift_mm=(0, 40)),
             pose_looking_at_board(spec, 450.0, (42.0, -30.0), 3.0, shift_mm=(0, 40))]
    obs = []
    for (rvec, tvec), seed, name in zip(poses, (41, 42, 43), ('top', 'medial', 'lateral')):
        image = render_board(spec, k_true, rvec, tvec, SIZE, seed=seed, diamond_offsets=offsets)
        o = detect_board(image, spec)
        o['view'] = name
        assert o['status'] == 'ok'
        obs.append(o)
    rigid = calibrate(obs, SIZE, model='pinhole', heldout=False)
    free = calibrate(obs, SIZE, model='pinhole', heldout=False, block_free=True)
    assert free['rms_px'] < 0.6 * rigid['rms_px']
    got = {b['diamond']: b for b in free['block_offsets']}
    for name, (dx, dy, dth) in offsets.items():
        # block 'TL' is the gauge; offsets are relative to it (TL has no offset here)
        # in-plane offsets along the viewing direction are the weakest: allow 0.6 mm
        assert abs(got[name]['dx_mm'] - dx) < 0.6, (name, got[name])
        assert abs(got[name]['dy_mm'] - dy) < 0.6, (name, got[name])
        assert abs(got[name]['dtheta_deg'] - dth) < 0.5, (name, got[name])
    assert abs(free['fx'] - 3000.0) / 3000.0 < 0.01


# ---------------------------------------------------------------- fixed environment and selection rule
from reconstruction.marked_a4_v2 import env as _env  # noqa: E402
from reconstruction.marked_a4_v2.calibrate import choose_model  # noqa: E402
from reconstruction.marked_a4_v2.detect import ARUCO_PARAMETERS  # noqa: E402


def test_aruco_parameters_are_written_out_at_the_pinned_defaults():
    if cv2.__version__ != _env.OPENCV_PINNED:
        pytest.skip(f'defaults are specified for OpenCV {_env.OPENCV_PINNED}')
    fresh = cv2.aruco.DetectorParameters()
    assert set(ARUCO_PARAMETERS) == {n for n in dir(fresh) if not n.startswith('_') and not callable(getattr(fresh, n))}
    for name, value in ARUCO_PARAMETERS.items():
        assert getattr(fresh, name) == pytest.approx(value, abs=1e-6), name


def test_environment_stamp_and_strict_opencv_check(monkeypatch):
    stamp = _env.environment_stamp()
    assert set(stamp) == {'opencv', 'opencv_pinned', 'numpy', 'scipy', 'python'}
    monkeypatch.setattr(_env.cv2, '__version__', _env.OPENCV_PINNED)
    assert _env.check_opencv(strict=True) is True and _env.environment_stamp()['opencv_pinned'] is True
    monkeypatch.setattr(_env.cv2, '__version__', '5.0.0')
    assert _env.environment_stamp()['opencv_pinned'] is False
    with pytest.raises(RuntimeError, match='4.10.0.84'):
        _env.check_opencv(strict=True)
    with pytest.warns(RuntimeWarning):
        assert _env.check_opencv() is False


def test_entry_script_guard_exits_unless_the_pinned_opencv_runs(monkeypatch):
    monkeypatch.delenv(_env.ALLOW_OTHER_OPENCV_ENV, raising=False)
    monkeypatch.setattr(_env.cv2, '__version__', _env.OPENCV_PINNED)
    assert _env.require_pinned_opencv() is True
    monkeypatch.setattr(_env.cv2, '__version__', '5.0.0')
    with pytest.raises(SystemExit, match='4.10.0.84'):
        _env.require_pinned_opencv()
    monkeypatch.setenv(_env.ALLOW_OTHER_OPENCV_ENV, '1')                       # a deliberate comparison between builds
    assert _env.require_pinned_opencv() is True


def test_detection_record_carries_the_environment(spec):
    image = np.random.default_rng(1).integers(80, 160, (400, 600), dtype=np.uint8)
    assert detect_board(image, spec)['environment']['opencv'] == cv2.__version__


def test_model_selection_tie_rule_prefers_the_simpler_model():
    # an improvement within 3 % of the best held-out RMS does not justify more parameters
    s = choose_model(dict(pinhole=10.0, radial1=9.9, radial2=9.8, brown4=9.75))
    assert s['selected'] == 'pinhole' and s['best_model'] == 'brown4'
    # a larger improvement does
    assert choose_model(dict(pinhole=10.0, radial1=9.9, radial2=9.0, brown4=8.9))['selected'] == 'radial2'
    # identical scores: simplest model
    assert choose_model(dict(pinhole=5.0, radial1=5.0, radial2=5.0, brown4=5.0))['selected'] == 'pinhole'
    # missing candidates are skipped, the candidate order decides, not the dict order
    assert choose_model(dict(brown4=8.0, radial2=8.1), candidates=('pinhole', 'radial1', 'radial2', 'brown4'))['selected'] == 'radial2'


def test_model_selection_reports_how_close_the_decision_is():
    # threshold 9.4 * 1.03 = 9.682: radial2 (9.7) misses it by 0.2 %, so brown4 wins, but only just
    near = choose_model(dict(pinhole=11.0, radial1=10.5, radial2=9.7, brown4=9.4))
    assert near['selected'] == 'brown4' and near['fragile'] and near['margin_to_flip'] < 0.01
    clear = choose_model(dict(pinhole=14.0, radial1=12.0, radial2=9.1, brown4=9.0))
    assert clear['selected'] == 'radial2' and not clear['fragile']
    assert clear['slack']['radial2'] < 0 < clear['slack']['radial1']


def test_focal_and_principal_point_priors_constrain_the_fit(spec):
    k_true = np.array([[3000.0, 0, 1210.0], [0, 3000.0, 790.0], [0, 0, 1.0]])
    obs, _ = _three_views(spec, k_true, np.zeros(5), seeds=(51, 52, 53))
    free = calibrate(obs, SIZE, model='pinhole', heldout=False, fix_aspect=True)
    assert free['fx_prior'] is None and free['pp_prior'] is None
    assert set(free['observability']) == {'corr_cond', 'jac_cond', 'fx_rel_std', 'max_abs_corr_fx'}
    # a prior far from the data pulls the estimate towards it, a tight one pins it
    pulled = calibrate(obs, SIZE, model='pinhole', heldout=False, fix_aspect=True, fx_prior=(3090.0, 1e-5))
    assert abs(pulled['fx'] - 3090.0) < 1.0
    pinned = calibrate(obs, SIZE, model='pinhole', heldout=False, fix_aspect=True, pp_prior=(1200.0, 800.0, 0.01))
    assert abs(pinned['cx'] - 1200.0) < 0.5 and abs(pinned['cy'] - 800.0) < 0.5
    # the principal-point prior is ignored (and must not break the fit) when the principal point is fixed
    fixed = calibrate(obs, SIZE, model='pinhole', heldout=False, fix_aspect=True, fix_principal=True, pp_prior=(1.0, 1.0, 1.0))
    assert abs(fixed['cx'] - (SIZE[0] - 1) / 2) < 1e-9


# ---------------------------------------------------------------- stable model selection (B2 cross-environment)
import json as _json  # noqa: E402
import os as _os  # noqa: E402

from reconstruction.marked_a4_v2 import calibrate as _cal  # noqa: E402


def _folds(fx_values, converged=True):
    return [dict(diamond=i, n=100, rms_px=1.0, fx=fx, fy=fx, converged=converged, nfev=10) for i, fx in enumerate(fx_values)]


def test_fold_reliability_flags_unconverged_and_dispersed_folds():
    good = _cal.fold_reliability(_folds([4700, 4710, 4690, 4705]))
    assert good['reliable'] and good['fx_dispersion'] < 0.01
    spread = _cal.fold_reliability(_folds([4439, 5333, 4787, 4751]))        # the people1/rightfoot3 pinhole folds
    assert not spread['reliable'] and spread['fx_dispersion'] > 0.05
    stuck = _cal.fold_reliability(_folds([4700, 4710, 4690, 4705], converged=False))
    assert not stuck['reliable'] and 'not converged' in stuck['unreliable_reasons'][0]
    assert not _cal.fold_reliability([])['reliable']
    # the 5 % limit is a parameter
    assert _cal.fold_reliability(_folds([4439, 5333, 4787, 4751]), max_dispersion=0.10)['reliable']


def _fake_calibrate(fold_fx, held_out, calls):
    def fake(observations, size_wh, model='radial2', heldout=True, **kwargs):
        calls.append((model, kwargs))
        fit = dict(model=model, fx=4700.0, fy=4700.0, cx=2856.0, cy=1606.0, distortion=[0.0] * 5, converged=True)
        if heldout:
            fit['heldout'] = dict(folds=_folds(fold_fx[model]), mean_rms_px=held_out[model], n_folds=4,
                                  **_cal.fold_reliability(_folds(fold_fx[model])))
        return fit
    return fake


def test_indistinguishable_models_fall_back_to_the_simple_model(monkeypatch):
    stable = [4700, 4705, 4695, 4702]
    wild = [4439, 5333, 4787, 4751]
    held_out = dict(pinhole=36.8, radial1=34.9, radial2=30.0, brown4=41.3)
    # radial2 wins clearly, but its folds disagree on fx: the models are indistinguishable -> pinhole by default
    calls = []
    monkeypatch.setattr(_cal, 'calibrate', _fake_calibrate(dict(pinhole=stable, radial1=stable, radial2=wild, brown4=stable), held_out, calls))
    sel = _cal.select_model(None, (5712, 3213))
    assert sel['status'] == 'indistinguishable' and sel['rule_choice'] == 'radial2' and sel['selected'] == 'pinhole'
    assert 'radial2' in sel['indistinguishable_because']
    # radial1 when the pooled fit of the same phone and zoom has distortion, regularised by the pooled intrinsics
    calls.clear()
    prior = _cal.intrinsics_prior(dict(model='radial1', fx=4708.0, cx=2867.0, cy=1665.0, distortion=[0.05, 0, 0, 0, 0]))
    sel = _cal.select_model(None, (5712, 3213), fallback_model='radial1', priors=dict(radial1=prior))
    assert sel['selected'] == 'radial1' and sel['fallback_prior_used'] and sel['fits']['radial1']['prior_regularised']
    assert any(model == 'radial1' and kw.get('fx_prior') == (4708.0, 0.01) and kw['dist_prior'][0] == [0.05] for model, kw in calls)
    # the same selection can be re-resolved with another fallback (kept: the data-only fits)
    again = _cal.resolve_fallback(sel, None, (5712, 3213), 'pinhole')
    assert again['selected'] == 'pinhole' and 'prior_regularised' not in again['fits']['radial1']
    # a decision hanging on a margin below the numerical noise of the held-out score is no decision either
    calls.clear()
    close = dict(pinhole=21.2, radial1=27.4, radial2=20.5, brown4=20.9)      # people2/leftfoot3: pinhole 0.4 % above the threshold
    monkeypatch.setattr(_cal, 'calibrate', _fake_calibrate(dict(pinhole=stable, radial1=stable, radial2=stable, brown4=stable), close, calls))
    sel = _cal.select_model(None, (5712, 3213), fallback_model='radial1')
    assert sel['status'] == 'indistinguishable' and sel['rule_choice'] == 'radial2' and sel['selected'] == 'radial1'
    assert 'rule' in sel['indistinguishable_because']
    # ... except for the pooled fits, which have nothing to fall back on
    pooled = _cal.select_model(None, (5712, 3213), fragile_fallback=False)
    assert pooled['status'] == 'distinguishable' and pooled['selected'] == 'radial2' and pooled['rule']['fragile']
    # reliable folds: the ordinary rule decides
    calls.clear()
    monkeypatch.setattr(_cal, 'calibrate', _fake_calibrate(dict(pinhole=stable, radial1=stable, radial2=stable, brown4=wild), held_out, calls))
    sel = _cal.select_model(None, (5712, 3213))
    assert sel['status'] == 'distinguishable' and sel['selected'] == 'radial2'        # brown4's folds are wild but it decides nothing


def test_distortion_prior_and_fixed_intrinsics_poses(spec):
    k_true = np.array([[3000.0, 0, 1210.0], [0, 3000.0, 790.0], [0, 0, 1.0]])
    dist_true = np.array([0.08, 0.0, 0.0, 0.0, 0.0])
    obs, poses = _three_views(spec, k_true, dist_true, seeds=(61, 62, 63))
    pinned = calibrate(obs, SIZE, model='radial1', heldout=False, dist_prior=([0.02], [1e-5]))
    assert abs(pinned['distortion'][0] - 0.02) < 1e-3 and pinned['dist_prior'] == [[0.02], [1e-5]]
    fixed = _cal.fit_poses_fixed_intrinsics(obs, SIZE, k_true, dist_true)
    assert len(fixed) == 3
    for pose, (rvec, tvec) in zip(fixed, poses):
        assert np.linalg.norm(np.array(pose['tvec_mm']) - np.asarray(tvec).ravel()) < 1.5
        assert pose['converged'] and pose['rms_px'] < 0.5 and 0 < pose['camera_height_std_mm'] < 2.0
        assert pose['camera_height_mm'] > 0 and np.linalg.eigvalsh(np.array(pose['pose_cov'])).min() > 0
    # a +2 % focal length moves the camera away from the board plane by 2-4 % (more than the fx error for oblique views):
    # the camera-frame plane height is not determined to better than fx is
    k_wrong = k_true.copy()
    k_wrong[0, 0] *= 1.02
    k_wrong[1, 1] *= 1.02
    wrong = _cal.fit_poses_fixed_intrinsics(obs, SIZE, k_wrong, dist_true)
    for a, b in zip(fixed, wrong):
        assert 0.01 < b['camera_height_mm'] / a['camera_height_mm'] - 1 < 0.045


def test_calibration_converges_and_does_not_depend_on_the_starting_point(spec):
    k_true = np.array([[3000.0, 0, 1200.0], [0, 3000.0, 800.0], [0, 0, 1.0]])
    obs, _ = _three_views(spec, k_true, np.array([0.10, -0.2, 0, 0, 0]), seeds=(71, 72, 73))
    a = select_model(obs, SIZE, candidates=('pinhole', 'radial2'))
    # a jitter far below the detection noise (1e-4 px) must not change the model, the fits or the converged folds
    rng = np.random.default_rng(5)
    shaken = [dict(o, points=[dict(p, image_px=[p['image_px'][0] + rng.normal(0, 1e-4), p['image_px'][1] + rng.normal(0, 1e-4)])
                              for p in o['points']]) for o in obs]
    b = select_model(shaken, SIZE, candidates=('pinhole', 'radial2'))
    assert a['selected'] == b['selected'] and a['status'] == b['status']
    for model in ('pinhole', 'radial2'):
        fa, fb = a['fits'][model], b['fits'][model]
        assert fa['converged'] and fb['converged']
        assert abs(fa['fx'] / fb['fx'] - 1) < 5e-4
        assert all(f['converged'] for f in fa['heldout']['folds'])
        assert abs(fa['heldout']['mean_rms_px'] / fb['heldout']['mean_rms_px'] - 1) < 5e-3


@pytest.mark.skipif(not _os.environ.get('FOOTTRIRECON_B1_B2_LOCKED'),
                    reason='needs the locked B1 detections of the private data repo: set FOOTTRIRECON_B1_B2_LOCKED to its detections folder')
@pytest.mark.parametrize('group_id', ['people1/leftfoot/leftfoot2', 'people1/rightfoot/rightfoot3'])
def test_regression_groups_are_declared_indistinguishable_not_flipped(group_id):
    """people1/leftfoot2 (radial2 vs brown4) and people1/rightfoot3 (pinhole vs radial2) selected different models on two
    machines before the solver ran to convergence; their held-out folds disagree on fx by 5-8 %, so the rule now declares
    the models indistinguishable and falls back, with the same result however the solver is started."""
    folder = Path(_os.environ['FOOTTRIRECON_B1_B2_LOCKED'])
    parts = group_id.replace('/', '__')
    obs = []
    for view in ('top', 'medial', 'lateral'):
        o = _json.loads((folder / f'{parts}__{view}.json').read_text(encoding='utf-8'))
        o['view'] = view
        obs.append(o)
    sel = select_model(obs, (5712, 3213), fallback_model='radial1')
    assert sel['status'] == 'indistinguishable' and sel['selected'] == 'radial1'
