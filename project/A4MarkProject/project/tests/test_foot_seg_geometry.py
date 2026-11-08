"""Geometry used by the foot-segmentation evaluation: GT foot/leg masks and the visual-hull cut."""
import cv2
import numpy as np
import pytest

pytest.importorskip('torch')
from reconstruction.foot_seg.geometry import (Pt3dCamera, carve_hull, project_voxels, render_gt_masks,  # noqa: E402
                                              sample_surface)


def _look_down_camera(height=0.6, f=500.0, size=(160, 160), tilt_deg=0.0, azimuth_deg=0.0):
    """PyTorch3D-convention camera above the origin looking down (world z up), optionally tilted."""
    t, a = np.deg2rad(tilt_deg), np.deg2rad(azimuth_deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    flip = np.diag([1.0, -1.0, -1.0])                  # camera z axis points down
    R = flip @ rx @ rz
    centre = rz.T @ np.array([0, 0, 0.0])
    T = np.array([0.0, 0.0, height]) - R @ np.array([0, 0, 0.0])
    return Pt3dCamera(R=R, T=T, f=f, cx=(size[0] - 1) / 2, cy=(size[1] - 1) / 2, size_wh=size)


def _sphere_points(n=200000, centre=(0, 0, 0.06), radius=0.05):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * radius + np.array(centre)


def test_projection_convention_flips_x_and_y():
    cam = _look_down_camera()
    u, v, z = cam.project(np.array([[0.02, 0.0, 0.0], [0.0, 0.03, 0.0]]))
    assert z[0] == pytest.approx(0.6)                  # camera 0.6 above the origin, looking down
    assert u[0] == pytest.approx(cam.cx - cam.f * 0.02 / 0.6)   # +x world -> left (flipped)
    assert v[1] == pytest.approx(cam.cy + cam.f * 0.03 / 0.6)   # R = diag(1,-1,-1): +y world -> down


def test_gt_foot_and_leg_masks_on_a_sphere():
    cam = _look_down_camera()
    pts = _sphere_points()
    r = render_gt_masks(pts, cam, h_cut=0.08, splat=1)
    centre_px = (int(round(cam.cx)), int(round(cam.cy)))
    # looking down at the top of the sphere: the centre is the highest visible point (z = 0.11 > cut) -> leg
    assert r['leg'][centre_px[1], centre_px[0]] and not r['foot'][centre_px[1], centre_px[0]]
    # the rim of the visible hemisphere is low (z close to 0.06) -> foot
    ys, xs = np.nonzero(r['any'])
    rim = (xs.max(), centre_px[1])
    assert r['foot'][rim[1], rim[0] - 1]
    assert not (r['foot'] & r['leg']).any()
    assert (r['foot'] | r['leg']).sum() == r['any'].sum()
    # the visible world z at the centre is the sphere top
    assert r['world_z'][centre_px[1], centre_px[0]] == pytest.approx(0.11, abs=2e-3)


def test_visual_hull_cut_removes_the_part_above_the_cut():
    # a vertical cylinder (radius 0.03, height 0.15) seen from three directions
    rng = np.random.default_rng(1)
    th = rng.uniform(0, 2 * np.pi, 80000)
    cyl = np.column_stack((0.03 * np.cos(th), 0.03 * np.sin(th), rng.uniform(0, 0.15, th.size)))
    cams = [_look_down_camera(0.6, tilt_deg=40, azimuth_deg=a, size=(240, 240)) for a in (0, 120, 240)]
    masks = []
    for cam in cams:
        u, v, z = cam.project(cyl)
        pts = np.column_stack((u, v)).astype(np.float32)
        hull = cv2.convexHull(pts)
        m = np.zeros((cam.size_wh[1], cam.size_wh[0]), np.uint8)
        cv2.fillConvexPoly(m, hull.astype(np.int32), 1)
        masks.append(m.astype(bool))
    centres = carve_hull(cams, masks, ((-0.1, 0.1), (-0.1, 0.1), (0.0, 0.25)), step=0.004)
    assert len(centres) > 100
    # a 3-view visual hull is a superset of the object (it overshoots the top a little) but stays close
    assert centres[:, 2].max() <= 0.20 and centres[:, 2].min() >= 0.0
    assert np.abs(centres[:, :2]).max() <= 0.06
    full = project_voxels(cams[0], centres, 1.0, 0.004)
    cut = project_voxels(cams[0], centres, 0.05, 0.004)
    assert 0 < cut.sum() < 0.8 * full.sum()
    assert (cut & ~full).sum() < 0.05 * cut.sum()
