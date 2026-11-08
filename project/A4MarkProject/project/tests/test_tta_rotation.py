import numpy as np
import pytest

from reconstruction.roi_crop.tta import normal_to_rotated, rotate_image, unrotate_map, unrotate_normals


def _sphere_normals(h=64, w=48):
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    cx, cy, r = (w - 1) / 2 + 3, (h - 1) / 2 - 5, 18.0
    dx, dy = (xx - cx) / r, (yy - cy) / r
    inside = dx ** 2 + dy ** 2 < 1
    n = np.zeros((h, w, 3))
    n[..., 0], n[..., 1] = dx, dy                      # x right, y down; z toward the camera -> use -z forward
    n[..., 2] = -np.sqrt(np.clip(1 - dx ** 2 - dy ** 2, 0, 1))
    n[~inside] = 0
    return n


@pytest.mark.parametrize('k', [0, 1, 2, 3])
def test_unrotate_map_round_trip(k):
    a = np.random.default_rng(k).normal(size=(64, 48, 3))
    assert np.allclose(unrotate_map(rotate_image(a, k), k), a)


@pytest.mark.parametrize('k', [1, 2, 3])
def test_normal_field_is_consistent_after_rotation(k):
    n = _sphere_normals()
    # what a perfect predictor would output on the rotated image: rotate grid AND express in the rotated frame
    perfect_on_rotated = normal_to_rotated(rotate_image(n, k), k)
    back = unrotate_normals(perfect_on_rotated, k)
    assert np.allclose(back, n, atol=1e-12)


def test_one_quarter_turn_matches_pixel_geometry():
    # a surface patch tilted toward +x (right) must tilt toward -y (up) after a CCW quarter turn
    n = np.zeros((8, 8, 3))
    n[..., 0], n[..., 2] = 0.6, -0.8
    rot = normal_to_rotated(rotate_image(n, 1), 1)
    assert np.allclose(rot[0, 0], [0.0, -0.6, -0.8])
    # and the image content really moved: a bright pixel at the right edge lands at the top
    img = np.zeros((8, 8))
    img[4, 7] = 1.0
    r = rotate_image(img, 1)
    assert np.argwhere(r == 1.0)[0].tolist() == [0, 4]


@pytest.mark.parametrize('k', [0, 1, 2, 3])
def test_rotated_intrinsics_project_points_onto_the_rotated_pixels(k):
    from reconstruction.roi_crop.tta import rotated_intrinsics
    K = np.array([[488.9, 0, 240.0], [0, 470.0, 320.0], [0, 0, 1.0]])
    rng = np.random.default_rng(1)
    pts = np.column_stack((rng.uniform(-0.2, 0.2, 20), rng.uniform(-0.3, 0.3, 20), rng.uniform(0.8, 1.5, 20)))
    uv = (K @ pts.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    w, h = 480, 640
    img = np.zeros((h, w), np.uint8)
    # mark one pixel and follow it through np.rot90
    x0, y0 = 123, 456
    img[y0, x0] = 255
    ry, rx = np.unravel_index(rotate_image(img, k).argmax(), rotate_image(img, k).shape)
    Kr, (wr, hr) = rotated_intrinsics(K, (w, h), k)
    # points rotated with the same rule: apply the vector map k times
    pts_r = normal_to_rotated(pts, k)
    uv_r = (Kr @ pts_r.T).T
    uv_r = uv_r[:, :2] / uv_r[:, 2:3]
    # the pixel rule applied to the projected points must equal the projection of the rotated points
    mapped = uv.copy()
    ww, hh = w, h
    for _ in range(k):
        mapped = np.column_stack((mapped[:, 1], ww - 1 - mapped[:, 0]))
        ww, hh = hh, ww
    assert np.allclose(uv_r, mapped, atol=1e-9)
    assert (wr, hr) == ((w, h) if k % 2 == 0 else (h, w))
    # and the rule moves the marked pixel to where np.rot90 put it
    px = np.array([x0, y0], float)
    ww = w
    for _ in range(k):
        px = np.array([px[1], ww - 1 - px[0]])
        ww = h if ww == w else w
    assert (round(px[0]), round(px[1])) == (rx, ry)
