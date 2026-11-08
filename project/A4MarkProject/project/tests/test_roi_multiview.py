"""Geometry of the ROI ablation on the new-board photos: rotation to portrait, letter-box, rays."""
import cv2
import numpy as np
import pytest

from reconstruction.roi_crop import rotate_camera, shift_camera
from reconstruction.roi_crop.multiview import (letterbox_camera, net_rays_board, portrait_intrinsics,
                                               render_virtual, roi_in_portrait, skew_distance)

K = np.array([[4719.4, 0, 2877.5], [0, 4715.4, 1728.5], [0, 0, 1.0]])
SIZE = (5712, 3213)
POSE = dict(rvec=cv2.Rodrigues(np.array([[0.9, 0.1, 0.05], [-0.05, 0.8, -0.6], [-0.1, 0.6, 0.78]]))[0].ravel().tolist(),
            tvec_mm=[-80.0, -120.0, 480.0])


def _rot():
    r, _ = cv2.Rodrigues(np.array(POSE['rvec']))
    return r


def _board_points(n=30, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.uniform(15, 195, n), rng.uniform(15, 282, n), rng.uniform(0, 80, n)))


@pytest.mark.parametrize('mode', ['baseline', 'shift', 'rotate'])
def test_network_pixels_back_to_exact_board_rays(mode):
    kp, a = portrait_intrinsics(K, SIZE)
    size_p = (SIZE[1], SIZE[0])
    cam = {'baseline': lambda: letterbox_camera(kp, size_p),
           'shift': lambda: shift_camera(kp, (1600.0, 2800.0, 1800.0, 2400.0)),
           'rotate': lambda: rotate_camera(kp, (1600.0, 2800.0, 1800.0, 2400.0))}[mode]()
    pts = _board_points()
    xc = (_rot() @ pts.T).T + np.array(POSE['tvec_mm'])
    uv = (K @ xc.T).T
    uv = uv[:, :2] / uv[:, 2:3]                                   # landscape pixels
    up = (a @ np.column_stack((uv, np.ones(len(uv)))).T).T[:, :2]  # portrait pixels
    net = cam.original_pixel_to_virtual(up)
    d, c = net_rays_board(cam, net, POSE)
    v = pts - c
    miss = np.linalg.norm(v - (v * d).sum(1, keepdims=True) * d, axis=1)
    assert miss.max() < 1e-6                                       # mm


def test_portrait_intrinsics_is_a_proper_pinhole_matrix():
    kp, a = portrait_intrinsics(K, SIZE)
    assert kp[0, 1] == 0 and kp[1, 0] == 0 and kp[2, 2] == 1
    assert kp[0, 0] == pytest.approx(K[1, 1]) and kp[1, 1] == pytest.approx(K[0, 0])
    # a landscape pixel maps to the portrait pixel the cv2 rotation puts it on
    image = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    image[1000, 4000] = 255
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    y, x = np.unravel_index(rotated.argmax(), rotated.shape)
    mapped = a @ np.array([4000.0, 1000.0, 1.0])
    assert (x, y) == (round(mapped[0]), round(mapped[1]))


def test_letterbox_matches_focus_resize_pad_and_render():
    kp, _ = portrait_intrinsics(K, SIZE)
    cam = letterbox_camera(kp, (SIZE[1], SIZE[0]))
    assert cam.out_size == (480, 640)
    # the 3213x5712 portrait frame becomes 360x640 with 60 px side padding
    assert cam.original_pixel_to_virtual([[-0.5, -0.5]])[0] == pytest.approx([59.5, -0.5], abs=1e-6)
    assert cam.original_pixel_to_virtual([[3212.5, 5711.5]])[0] == pytest.approx([419.5, 639.5], abs=1e-6)
    portrait = np.zeros((SIZE[0], SIZE[1], 3), np.uint8)
    portrait[2500:2700, 1500:1700] = 255                          # bright square, centre (1599.5, 2599.5)
    net = render_virtual(portrait, cam)
    ys, xs = np.nonzero(net[..., 0] > 127)
    expected = cam.original_pixel_to_virtual([[1599.5, 2599.5]])[0]
    assert (xs.mean(), ys.mean()) == pytest.approx(tuple(expected), abs=0.6)
    assert net[:, :55].max() == 0 and net[:, 425:].max() == 0      # padding stays black


def test_roi_in_portrait_from_network_mask():
    kp, _ = portrait_intrinsics(K, SIZE)
    base = letterbox_camera(kp, (SIZE[1], SIZE[0]))
    mask = np.zeros((640, 480), bool)
    mask[200:420, 150:250] = True
    cx, cy, w, h = roi_in_portrait(base, mask, 1.5, (SIZE[1], SIZE[0]))
    expect_c = base.virtual_pixel_to_original([[199.5, 309.5]])[0]
    assert (cx, cy) == pytest.approx(tuple(expect_c), abs=2.0)
    assert w / h == pytest.approx(0.75)
    assert h >= 220 / base.Kv[0, 0] * kp[0, 0] * 1.5 * 0.99
    with pytest.raises(ValueError):
        roi_in_portrait(base, np.zeros((640, 480), bool), 1.5, (SIZE[1], SIZE[0]))


def test_skew_distance_known_lines():
    c1, c2 = np.array([0.0, 0, 0]), np.array([10.0, 0, 0])
    target = np.array([[3.0, 4.0, 20.0]])
    d1 = target - c1
    d1 /= np.linalg.norm(d1)
    d2 = target - c2
    d2 /= np.linalg.norm(d2)
    dist, mid, s1, s2 = skew_distance(c1, d1, c2, d2)
    assert dist[0] < 1e-9 and np.allclose(mid[0], target[0])
    assert s1[0] > 0 and s2[0] > 0
    # offset one ray by 2 mm perpendicular to both -> distance ~2 mm
    shifted = target + np.array([[0.0, 0.0, 0.0]])
    d2b = (shifted + np.array([[0, 2.0, 0]]) - c2)
    d2b /= np.linalg.norm(d2b)
    dist2, *_ = skew_distance(c1, d1, c2, d2b)
    assert 1.0 < dist2[0] < 3.0
