import cv2
import numpy as np
import pytest

from reconstruction.roi_crop.board_roi import (box_corners, build_camera, long_axis_rotation, project_points,
                                               quarter_geometry, roi_for_aspect)
from reconstruction.roi_crop.multiview import Q
from reconstruction.roi_crop.tta import _M

K = np.array([[4700.0, 0, 2855.0], [0, 4700.0, 1606.0], [0, 0, 1.0]])


def _pose(distance=500.0, tilt=20.0, yaw=0.0):
    t, a = np.deg2rad(tilt), np.deg2rad(yaw)
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    r = rx @ rz
    centre = np.array([105.0, 148.5, 0.0])
    t_vec = -r @ centre + np.array([0.0, 0.0, distance])
    return cv2.Rodrigues(r)[0].ravel(), t_vec


def test_box_goes_toward_the_camera_side():
    rvec, tvec = _pose()
    cam_centre = -cv2.Rodrigues(rvec)[0].T @ tvec
    pts = box_corners(100.0, cam_centre[2])
    assert pts.shape == (8, 3)
    assert set(np.round(pts[:, 2])) == {0.0, -100.0 if cam_centre[2] < 0 else 100.0}
    assert cam_centre[2] < 0                              # the test pose has the camera on the foot side (z < 0)


def test_projected_box_covers_the_sheet_and_the_roi_keeps_the_aspect():
    rvec, tvec = _pose(distance=520.0, tilt=35.0)
    cam_centre = -cv2.Rodrigues(rvec)[0].T @ tvec
    uv = project_points(K, rvec, tvec, box_corners(150.0, cam_centre[2]))
    sheet = project_points(K, rvec, tvec, np.array([[0, 0, 0], [210, 0, 0], [210, 297, 0], [0, 297, 0.0]]))
    cx, cy, w, h = roi_for_aspect(uv, 4 / 3)
    assert w / h == pytest.approx(4 / 3)
    assert (sheet[:, 0] >= cx - w / 2 - 1e-6).all() and (sheet[:, 0] <= cx + w / 2 + 1e-6).all()
    assert (sheet[:, 1] >= cy - h / 2 - 1e-6).all() and (sheet[:, 1] <= cy + h / 2 + 1e-6).all()
    # a taller box can only enlarge the region
    uv100 = project_points(K, rvec, tvec, box_corners(100.0, cam_centre[2]))
    assert roi_for_aspect(uv100, 4 / 3)[3] <= h + 1e-9


def test_long_axis_rotation_follows_the_paper_orientation():
    rvec, tvec = _pose(yaw=90.0)                          # long axis becomes horizontal in the image
    assert long_axis_rotation(K, rvec, tvec) == 0
    rvec, tvec = _pose(yaw=0.0)                           # long axis (board y) is vertical in the image
    assert long_axis_rotation(K, rvec, tvec) == 1


def _pose_entry(distance=480.0, tilt=40.0, yaw=0.0):
    rvec, tvec = _pose(distance, tilt, yaw)
    centre = -cv2.Rodrigues(rvec)[0].T @ tvec
    return dict(rvec=rvec.tolist(), tvec_mm=tvec.tolist(), camera_center_mm=centre.tolist())


def test_clockwise_turn_of_the_pipeline_is_three_counter_clockwise_turns():
    assert np.allclose(np.linalg.matrix_power(_M, 3), Q)


@pytest.mark.parametrize('k', [0, 1, 2, 3])
def test_quarter_turn_geometry_moves_pixels_like_np_rot90(k):
    pose = _pose_entry(yaw=30.0)
    size_wh = (5712, 3213)
    x = np.array([[40.0, 70.0, -35.0]])
    u = project_points(K, np.array(pose['rvec']), np.array(pose['tvec_mm']), x)[0]
    img = np.zeros((size_wh[1], size_wh[0]), np.uint8)
    img[int(round(u[1])), int(round(u[0]))] = 255
    rotated = np.rot90(img, k)
    ys, xs = np.nonzero(rotated)
    k_k, size_k, rot_k, t_k, _ = quarter_geometry(K, size_wh, pose, k)
    assert rotated.shape[::-1] == size_k
    u_k = project_points(k_k, cv2.Rodrigues(rot_k)[0].ravel(), t_k, x)[0]
    assert np.allclose(u_k, [xs[0], ys[0]], atol=0.51)


@pytest.mark.parametrize('kind', ['full', 'board100', 'board150'])
def test_opposite_orientations_share_one_virtual_camera(kind):
    pose = _pose_entry(distance=520.0, tilt=35.0, yaw=90.0)
    size_wh = (5712, 3213)
    a, _, ma = build_camera(kind, K, size_wh, pose, 0)
    b, _, mb = build_camera(kind, K, size_wh, pose, 2)
    assert a.out_size == b.out_size == (640, 480)
    uv = np.array([[100.0, 50.0], [320.0, 240.0], [600.0, 400.0]])
    flipped = np.array([[639.0, 479.0]]) - uv
    assert np.allclose(a.virtual_rays(uv) @ ma, b.virtual_rays(flipped) @ mb, atol=1e-9)


def test_board_camera_shows_the_whole_sheet_and_height_box():
    pose = _pose_entry(distance=520.0, tilt=35.0, yaw=90.0)
    cam, info, _ = build_camera('board150', K, (5712, 3213), pose, 0)
    assert info['fallback'] is None and cam.out_size == (640, 480)
    corners = box_corners(150.0, pose['camera_center_mm'][2])
    uv = project_points(K, np.array(pose['rvec']), np.array(pose['tvec_mm']), corners)
    v = cam.original_pixel_to_virtual(uv)
    assert (v[:, 0] >= -0.5 - 1e-6).all() and (v[:, 0] <= 639.5 + 1e-6).all()
    assert (v[:, 1] >= -0.5 - 1e-6).all() and (v[:, 1] <= 479.5 + 1e-6).all()


def test_board_camera_falls_back_to_the_whole_frame_when_the_box_reaches_the_camera():
    pose = _pose_entry(distance=140.0, tilt=10.0)
    cam, info, _ = build_camera('board150', K, (5712, 3213), pose, 1)
    assert info['fallback'] is not None
    assert cam.roi[2] == 3213 and cam.roi[3] == 5712                   # whole rotated frame
