import cv2
import numpy as np
import pytest

from reconstruction.marked_a4_v2_chain.calibration_adapter import (VIEWS, _to_landscape_points, build_legacy_calibration,
                                                                   build_locked_legacy_calibration,
                                                                   build_pooled_legacy_calibration,
                                                                   estimate_pose_fixed_intrinsics, landscape_rotation_k,
                                                                   load_landscape_image)


@pytest.mark.parametrize('hypothesis, turns', [('cw', 3), ('ccw', 1)])
def test_portrait_points_and_image_return_to_the_landscape_frame(tmp_path, hypothesis, turns):
    landscape = np.zeros((40, 60, 3), np.uint8)
    landscape[7, 21] = (255, 255, 255)
    portrait = np.rot90(landscape, turns).copy()          # stored portrait = landscape turned cw (3) or ccw (1)
    path = tmp_path / 'top.jpg'
    cv2.imwrite(str(path), portrait, [cv2.IMWRITE_JPEG_QUALITY, 100])
    back = load_landscape_image(path, hypothesis)
    assert back.shape[:2] == (40, 60)
    ys, xs = np.nonzero(back.max(-1) > 128)
    assert (xs[0], ys[0]) == pytest.approx((21, 7), abs=1)
    pv, pu = np.nonzero(portrait.max(-1) > 128)
    mapped = _to_landscape_points(np.array([[pu[0], pv[0]]], float), (portrait.shape[1], portrait.shape[0]), hypothesis)[0]
    assert mapped == pytest.approx([21, 7])
    assert landscape_rotation_k(hypothesis) == (1 if hypothesis == 'cw' else 3)


def test_portrait_file_without_a_hypothesis_is_refused(tmp_path):
    cv2.imwrite(str(tmp_path / 'p.jpg'), np.zeros((60, 40, 3), np.uint8))
    with pytest.raises(ValueError):
        load_landscape_image(tmp_path / 'p.jpg', None)


def _fit(model, shift=0.0):
    poses = [dict(view=v, rvec=[0.0, 0.0, 0.1 * i], tvec_mm=[10.0, -20.0 + i, 400.0 + shift], rms_px=1.0 + i)
             for i, v in enumerate(VIEWS)]
    return dict(model=model, K=[[4700.0, 0, 2850.0], [0, 4700.0, 1600.0], [0, 0, 1]], distortion=[0.1, -0.2, 0, 0, 0],
                rms_px=1.5, per_view=poses, heldout=dict(mean_rms_px=3.0), block_free=False, block_offsets=None)


def _detections(tmp_path):
    detections = {}
    for view in VIEWS:
        cv2.imwrite(str(tmp_path / f'{view}.jpg'), np.full((32, 48, 3), 90, np.uint8))
        detections[view] = dict(status='ok', image_size_wh=[5712, 3213], capture_orientation='landscape',
                                image_sha256=None,
                                points=[dict(label=f'm{i}', board_mm=[10.0 * i, 5.0 * i], image_px=[100.0 + i, 200.0 + 2 * i])
                                        for i in range(8)])
    return detections


def test_legacy_calibration_has_what_the_old_stages_read(tmp_path):
    entry = dict(selected='radial2', portrait_hypothesis=None, size_wh=[5712, 3213],
                 selection=dict(fits=dict(pinhole=_fit('pinhole'), radial2=_fit('radial2'))))
    calibration = build_legacy_calibration(entry, _detections(tmp_path), tmp_path)
    assert calibration['selected_model'] == 'group' and calibration['group_selected_model'] == 'radial2'
    assert set(calibration['models']) == {'pinhole', 'radial2', 'group'}
    model = calibration['models']['radial2']
    assert model['per_view'][0]['t_mm'] == [10.0, -20.0, 400.0] and len(model['per_view_rms_px']) == 3
    assert np.allclose(np.array(model['per_view'][2]['R']) @ np.array(model['per_view'][2]['R']).T, np.eye(3))
    obs = calibration['observations']['top']
    assert len(obs['object_points_mm'][0]) == 3 and obs['object_points_mm'][3][2] == 0.0
    assert len(obs['image_sha256']) == 64 and obs['image_size_wh'] == [5712, 3213]


def test_stale_detection_hash_is_refused(tmp_path):
    entry = dict(selected='pinhole', portrait_hypothesis=None, size_wh=[5712, 3213],
                 selection=dict(fits=dict(pinhole=_fit('pinhole'))))
    detections = _detections(tmp_path)
    detections['top']['image_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        build_legacy_calibration(entry, detections, tmp_path)


def test_block_free_offsets_move_only_the_other_diamonds(tmp_path):
    fit = _fit('radial2')
    fit.update(block_free=True, block_offsets=[dict(diamond='TR', dx_mm=1.0, dy_mm=-2.0, dtheta_deg=0.0),
                                               dict(diamond='BL', dx_mm=0.0, dy_mm=0.0, dtheta_deg=0.0),
                                               dict(diamond='BR', dx_mm=0.0, dy_mm=0.0, dtheta_deg=0.0)])
    entry = dict(selected='radial2', portrait_hypothesis=None, size_wh=[5712, 3213], selection=dict(fits=dict(radial2=fit)))
    detections = _detections(tmp_path)
    for view in VIEWS:
        detections[view]['points'] = [dict(label='tl', board_mm=[30.0, 30.0], image_px=[1, 1]),
                                      dict(label='tr', board_mm=[180.0, 30.0], image_px=[2, 2])]
    obs = build_legacy_calibration(entry, detections, tmp_path)['observations']['top']
    assert obs['object_points_mm'][0][:2] == pytest.approx([30.0, 30.0])
    assert obs['object_points_mm'][1][:2] == pytest.approx([181.0, 28.0])


def _synthetic_view(k, dist, rvec, tvec, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.array([[x, y, 0.0] for x in np.linspace(20, 190, 9) for y in np.linspace(25, 270, 11)])
    pixels = cv2.projectPoints(grid, np.array(rvec, float), np.array(tvec, float), np.array(k, float),
                               np.array(dist, float))[0].reshape(-1, 2)
    return grid, pixels + rng.normal(0, noise, pixels.shape)


def test_pose_with_fixed_intrinsics_recovers_the_view():
    k = [[4700.0, 0, 2860.0], [0, 4700.0, 1606.0], [0, 0, 1]]
    dist = [0.2, -0.6, 0, 0, 0]
    rvec, tvec = [0.3, -0.1, 1.5], [90.0, -120.0, 480.0]
    grid, pixels = _synthetic_view(k, dist, rvec, tvec, noise=0.3)
    # a few gross outliers must not move the robust fit
    pixels[:4] += 60.0
    r, t, rms = estimate_pose_fixed_intrinsics(k, dist, grid, pixels)
    assert np.allclose(r, rvec, atol=6e-3) and np.allclose(t, tvec, atol=3.0)
    assert 10.0 < rms < 25.0                               # the rms is over all points, so the outliers dominate it


def test_pooled_calibration_uses_the_pooled_intrinsics_and_keeps_the_group_fit_for_comparison(tmp_path):
    pooled = dict(model='radial2', fx=4700.0, fy=4700.0, cx=2860.0, cy=1606.0, distortion=[0.2, -0.6, 0.0, 0.0],
                  heldout_rms_px=20.0, block_free=False, block_offsets=None)
    k = [[4700.0, 0, 2860.0], [0, 4700.0, 1606.0], [0, 0, 1]]
    detections = {}
    for i, view in enumerate(VIEWS):
        cv2.imwrite(str(tmp_path / f'{view}.jpg'), np.full((32, 48, 3), 90, np.uint8))
        grid, pixels = _synthetic_view(k, [0.2, -0.6, 0, 0, 0], [0.1 * i, 0.05, 1.5], [90.0, -120.0, 480.0 + 5 * i], noise=0.2, seed=i)
        detections[view] = dict(status='ok', image_size_wh=[5712, 3213], capture_orientation='landscape', image_sha256=None,
                                points=[dict(label=f'p{j}', board_mm=g[:2].tolist(), image_px=u.tolist())
                                        for j, (g, u) in enumerate(zip(grid, pixels))])
    entry = dict(selected='pinhole', portrait_hypothesis=None, size_wh=[5712, 3213],
                 selection=dict(fits=dict(pinhole=_fit('pinhole'))))
    calibration = build_pooled_legacy_calibration(pooled, entry, detections, tmp_path)
    assert calibration['selected_model'] == 'pooled' and set(calibration['models']) == {'pooled', 'group'}
    model = calibration['models']['pooled']
    assert model['K'][0][0] == 4700.0 and len(model['distortion']) == 5 and model['heldout_mean_rms_px'] == 20.0
    assert model['per_view'][1]['t_mm'][2] == pytest.approx(485.0, abs=1.0) and max(model['per_view_rms_px']) < 1.0


def test_locked_calibration_takes_the_locked_poses_and_flags_ambiguous_views(tmp_path):
    k = [[4700.0, 0, 2860.0], [0, 4700.0, 1606.0], [0, 0, 1]]
    intrinsics = dict(zoom=[1.1667], size_wh=[5712, 3213], model='radial2', K=k, distortion_k1_k2_p1_p2=[0.2, -0.6, 0.0, 0.0],
                      heldout_by_model=dict(radial2=24.0))
    views = [dict(view=v, rvec=[0.0, 0.0, 0.1 * i], tvec_mm=[10.0, -20.0, 400.0 + i], rms_px=2.0 + i, camera_height_mm=400.0 + i,
                  camera_height_total_std_mm=1.0, orientation_ambiguous=(v == 'top')) for i, v in enumerate(VIEWS)]
    extrinsics = dict(role='primary', zoom=[1.1667], model='radial2', portrait_hypothesis=None, views=views, skipped_views=[])
    calibration = build_locked_legacy_calibration(intrinsics, extrinsics, _detections(tmp_path), tmp_path,
                                                  group_fit=_fit('pinhole'))
    assert calibration['selected_model'] == 'pooled' and set(calibration['models']) == {'pooled', 'group'}
    pooled = calibration['models']['pooled']
    assert pooled['per_view'][2]['t_mm'] == [10.0, -20.0, 402.0] and pooled['heldout_mean_rms_px'] == 24.0
    assert pooled['distortion'] == [0.2, -0.6, 0.0, 0.0, 0.0] and calibration['orientation_ambiguous_views'] == ['top']
    own = build_locked_legacy_calibration(intrinsics, extrinsics, _detections(tmp_path), tmp_path, group_fit=_fit('pinhole'),
                                          selected='group')
    assert own['selected_model'] == 'group'
    with pytest.raises(ValueError):
        build_locked_legacy_calibration(intrinsics, extrinsics, _detections(tmp_path), tmp_path, selected='group')
