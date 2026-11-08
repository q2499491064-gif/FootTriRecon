"""Exactness tests for the foot-ROI virtual camera (C6-H1)."""
import cv2
import numpy as np
import pytest

from reconstruction.roi_crop import (rotate_camera, rotate_normals_back, roi_from_mask, shift_camera,
                                     unwarp_to_original, warp_to_virtual)

K = np.array([[488.9, 0, 240.0], [0, 488.9, 320.0], [0, 0, 1.0]])
ROI = (300.0, 380.0, 180.0, 240.0)           # cx, cy, w, h (aspect 3:4)


def _project(k, pts):
    p = (k @ pts.T).T
    return p[:, :2] / p[:, 2:3]


@pytest.mark.parametrize('maker', [shift_camera, rotate_camera])
def test_homography_matches_3d_projection(maker):
    cam = maker(K, ROI)
    rng = np.random.default_rng(0)
    pts = np.column_stack((rng.uniform(-0.3, 0.3, 200), rng.uniform(-0.3, 0.3, 200), rng.uniform(0.8, 1.6, 200)))
    original = _project(K, pts)
    virtual = _project(cam.Kv, pts @ cam.R.T)          # virtual camera sees R X
    mapped = cam.original_pixel_to_virtual(original)
    assert np.abs(mapped - virtual).max() < 1e-6


@pytest.mark.parametrize('maker', [shift_camera, rotate_camera])
def test_roi_centre_lands_on_image_centre(maker):
    cam = maker(K, ROI)
    centre = cam.original_pixel_to_virtual([[ROI[0], ROI[1]]])[0]
    assert np.allclose(centre, [239.5, 319.5], atol=1e-6)


def test_shift_has_no_rotation_and_scale_matches_roi():
    cam = shift_camera(K, ROI)
    assert np.allclose(cam.R, np.eye(3))
    assert cam.Kv[0, 0] == pytest.approx(488.9 * 480 / ROI[2])
    # ROI corners land on the virtual image corners (pixel-edge convention)
    corners = np.array([[ROI[0] - ROI[2] / 2, ROI[1] - ROI[3] / 2], [ROI[0] + ROI[2] / 2, ROI[1] + ROI[3] / 2]])
    mapped = cam.original_pixel_to_virtual(corners)
    assert np.allclose(mapped, [[-0.5, -0.5], [479.5, 639.5]], atol=1e-6)


def test_rotate_camera_keeps_principal_point_centred():
    cam = rotate_camera(K, ROI)
    assert cam.Kv[0, 2] == pytest.approx(239.5) and cam.Kv[1, 2] == pytest.approx(319.5)
    assert np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(cam.R) == pytest.approx(1.0)
    ray = np.linalg.inv(K) @ np.array([ROI[0], ROI[1], 1.0])
    ray /= np.linalg.norm(ray)
    assert np.allclose(cam.R @ ray, [0, 0, 1], atol=1e-12)


@pytest.mark.parametrize('maker', [shift_camera, rotate_camera])
def test_round_trip_through_virtual_image(maker):
    cam = maker(K, ROI)
    yy, xx = np.mgrid[0:640, 0:480].astype(np.float32)
    image = (0.2 * xx + 0.1 * yy + 20 * np.sin(xx / 60.0) * np.cos(yy / 70.0)).astype(np.float32)
    back = unwarp_to_original(warp_to_virtual(image, cam), cam, (480, 640))
    inside = np.zeros((640, 480), bool)
    inside[int(ROI[1] - ROI[3] / 2) + 8:int(ROI[1] + ROI[3] / 2) - 8,
           int(ROI[0] - ROI[2] / 2) + 8:int(ROI[0] + ROI[2] / 2) - 8] = True
    assert np.abs(back - image)[inside].max() < 0.75


def test_virtual_rays_agree_with_original_pixels():
    cam = rotate_camera(K, ROI)
    uv_v = np.array([[10.0, 20.0], [239.5, 319.5], [470.0, 630.0]])
    rays = cam.virtual_rays(uv_v)
    uv_o = cam.virtual_pixel_to_original(uv_v)
    expect = (np.linalg.inv(K) @ np.column_stack((uv_o, np.ones(3))).T).T
    expect /= np.linalg.norm(expect, axis=1, keepdims=True)
    assert np.abs(rays - expect).max() < 1e-9


def test_normals_rotate_back_to_original_frame():
    cam = rotate_camera(K, ROI)
    n = np.array([[0.3, -0.5, 0.81], [0.0, 0.0, 1.0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n_virtual = n @ cam.R.T
    assert np.allclose(rotate_normals_back(n_virtual, cam), n, atol=1e-12)
    assert np.allclose(rotate_normals_back(n, shift_camera(K, ROI)), n)


def test_roi_from_mask_properties():
    mask = np.zeros((640, 480), bool)
    mask[220:500, 130:250] = True
    cx, cy, w, h = roi_from_mask(mask, margin=1.5)
    assert w / h == pytest.approx(0.75)
    assert (cx, cy) == pytest.approx((190.0, 360.0))
    assert h >= 280 * 1.5 - 1e-9
    # tiny masks are clamped to a minimum zoom
    tiny = np.zeros((640, 480), bool)
    tiny[300:310, 200:210] = True
    assert roi_from_mask(tiny, margin=1.2)[3] >= 0.25 * 640 - 1e-9
    with pytest.raises(ValueError):
        roi_from_mask(np.zeros((10, 10), bool))
