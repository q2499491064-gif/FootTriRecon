"""direct_measure (B4): camera model, hull, tangent fits and an end-to-end run on a synthetic foot with known FL and FW."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from direct_measure.calibration import Calibration, finalize, sigma_components, underconstrained  # noqa: E402
from direct_measure.contours import contour_from_mask, mask_from_contour  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull, width_extent  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.qc import mask_check, view_support  # noqa: E402
from direct_measure.tangent import fit_ellipsoid  # noqa: E402
from direct_measure.uncertainty import McConfig, monte_carlo, perturb_camera, summarize  # noqa: E402


def look_at(centre, target, size=(1920, 1080), f=2200.0, up=(0.0, 0.0, 1.0)):
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                                      # camera y points down in the image
    R = np.stack([x, y, z])
    K = np.array([[f, 0, size[0] / 2.0], [0, f, size[1] / 2.0], [0, 0, 1.0]])
    return Camera(K, np.zeros(5), R, -R @ centre, size)


def superquadric(centre, radii, e1=1.0, e2=1.0, n=60):
    """Surface points of a superquadric (e1 vertical, e2 in plan; 1 = ellipsoid, < 1 blockier). Convex for e1, e2 <= 2."""
    eta, om = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, n), np.linspace(-np.pi, np.pi, 2 * n), indexing='ij')

    def sp(v, e):
        return np.sign(v) * np.abs(v) ** e
    x = radii[0] * sp(np.cos(eta), e1) * sp(np.cos(om), e2)
    y = radii[1] * sp(np.cos(eta), e1) * sp(np.sin(om), e2)
    z = radii[2] * sp(np.sin(eta), e1)
    return np.c_[x.ravel(), y.ravel(), z.ravel()] + np.asarray(centre, float)


def synthetic_foot(mirror=False):
    """Union of convex primitives: heel, mid foot, forefoot (blocky), five toes and a lower-leg cylinder. Foot axis = +y, the rear of
    the heel is at y = 0, the longest toe (the second toe) ends at y = FL, the widest points are the forefoot sides."""
    FL = 280.0
    parts = [
        superquadric((-8.0, 34.0, 30.0), (34.0, 34.0, 30.0), 0.8, 1.0),            # heel
        superquadric((-6.0, 120.0, 22.0), (38.0, 100.0, 22.0), 0.8, 1.0),           # arch / mid foot
        superquadric((-2.0, 205.0, 13.0), (49.0, 62.0, 13.0), 0.5, 1.0),            # forefoot, flat sole, steep sides
        superquadric((-32.0, FL - 10.0 - 2.0, 11.0), (11.0, 12.0, 10.0)),           # big toe (a little shorter than the second)
        superquadric((-8.0, FL - 9.0, 9.0), (9.0, 9.0, 8.0)),                       # second toe: the tip is y = FL
        superquadric((10.0, FL - 18.0, 8.0), (9.0, 9.0, 7.5)),
        superquadric((25.0, FL - 29.0, 7.0), (8.5, 9.0, 7.0)),
        superquadric((38.0, FL - 43.0, 6.5), (8.0, 9.0, 6.5)),
    ]
    leg = []
    for z0 in np.linspace(40.0, 220.0, 7):
        a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        leg.append(np.c_[-8.0 + 36 * np.cos(a), 52.0 + 36 * np.sin(a), np.full(80, z0)])
    parts.append(np.vstack(leg))
    if mirror:
        parts = [p * np.array([-1.0, 1.0, 1.0]) for p in parts]
    return parts, FL, 49.0 * 2


def render(parts, cam):
    uv, _ = cam.project(np.vstack(parts))
    mask = np.zeros((cam.size[1], cam.size[0]), np.uint8)
    for p in parts:
        uvp, _ = cam.project(p)
        hull = cv2.convexHull(np.round(uvp * 16).astype(np.int32).reshape(-1, 1, 2))
        cv2.fillConvexPoly(mask, hull, 255, lineType=cv2.LINE_8, shift=4)
    return mask


def make_scene(mirror=False, jitter=0.0):
    parts, FL, FW = synthetic_foot(mirror)
    s = -1.0 if mirror else 1.0
    target = np.array([-6.0 * s, 140.0, 25.0])
    cams = [look_at((40 * s, 90, 440), target),                        # top (a little tilted)
            look_at((-420 * s, 60, 260), target),                      # medial side
            look_at((380 * s, 100, 250), target)]                      # lateral side
    masks = [render(parts, c) for c in cams]
    contours = [contour_from_mask(m) for m in masks]
    return cams, masks, contours, FL, FW, (1 if not mirror else -1)


def test_numpy_projection_matches_opencv():
    rng = np.random.default_rng(0)
    cam = look_at((50, 80, 400), (0, 100, 20))
    cam.dist = np.array([0.02, -0.01, 0.001, -0.0007, 0.003])
    X = rng.uniform(-80, 120, (500, 3)) + np.array([0, 100, 20])
    uv, depth = cam.project(X)
    rvec, _ = cv2.Rodrigues(cam.R)
    ref, _ = cv2.projectPoints(X, rvec, cam.t, cam.K, cam.dist)
    assert np.abs(uv - ref.reshape(-1, 2)).max() < 1e-6
    assert (depth > 0).all()


def test_rays_pass_through_the_projected_point():
    cam = look_at((50, 80, 400), (0, 100, 20))
    cam.dist = np.array([0.02, -0.01, 0.001, -0.0007, 0.003])
    X = np.array([[10.0, 120.0, 30.0], [-20.0, 90.0, 5.0]])
    uv, _ = cam.project(X)
    d = cam.rays(uv)
    off = np.linalg.norm(np.cross(X - cam.centre, d), axis=1)
    assert off.max() < 1e-4


def test_tangent_sphere_fit_recovers_centre_and_radius():
    rng = np.random.default_rng(1)
    c, rho = np.array([10.0, -5.0, 20.0]), 18.0
    O, D = [], []
    for cam_c in ([300.0, 100.0, 250.0], [-250.0, 200.0, 300.0], [20.0, -300.0, 280.0]):
        cam_c = np.array(cam_c)
        u = (c - cam_c) / np.linalg.norm(c - cam_c)
        alpha = np.arcsin(rho / np.linalg.norm(c - cam_c))
        e1 = np.cross(u, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        for th in rng.uniform(0, 2 * np.pi, 80):
            d = np.cos(alpha) * u + np.sin(alpha) * (np.cos(th) * e1 + np.sin(th) * e2)
            O.append(cam_c)
            D.append(d)
    O, D = np.array(O), np.array(D)
    fit = fit_ellipsoid(O, D, np.full(len(O), 0.3), np.eye(3), c + [3.0, -2.0, 4.0], [14.0], 'sphere', bounds_a=(5.0, 60.0))
    assert np.abs(fit['c'] - c).max() < 0.05
    assert abs(fit['a'][0] - rho) < 0.05


def test_silhouette_signed_distance_of_a_disk():
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (150, 100), 40, 255, -1)
    sil = Silhouette(m, pad=20)
    sd = sil.signed_distance(np.array([[150.0, 100.0], [150.0 + 30.0, 100.0], [150.0 + 50.0, 100.0], [5.0, 5.0]]))
    assert abs(sd[0] - 40.5) < 1.0 and abs(sd[1] - 10.5) < 0.6 and abs(sd[2] + 9.5) < 0.6
    n = sil.outward_normals(np.array([[190.0, 100.0], [150.0, 60.0]]))
    assert np.allclose(n, [[1, 0], [0, -1]], atol=0.05)


def test_contour_round_trip_through_a_mask():
    m = np.zeros((120, 160), np.uint8)
    cv2.ellipse(m, (80, 60), (40, 25), 20, 0, 360, 255, -1)
    c = contour_from_mask(m)
    m2 = mask_from_contour(c, m.shape)
    assert ((m > 0) ^ (m2 > 0)).sum() < 0.04 * (m > 0).sum()      # fillPoly also draws the boundary pixels


@pytest.mark.parametrize('mirror', [False, True])
def test_end_to_end_on_a_synthetic_foot(mirror):
    cams, masks, contours, FL, FW, ms = make_scene(mirror)
    res = measure_direct(cams, masks, contours, ms)
    assert not res['qc']['flags'], res['qc']
    assert abs(res['FL'] - FL) < 2.5, res['FL']
    assert abs(res['FW'] - FW) < 3.5, res['FW']
    assert res['FL_upper'] >= FL - 0.5 and res['FW_upper'] >= FW - 0.5
    ax = np.array(res['axis'])
    assert abs(ax[1]) > 0.999                                 # axis along +y


def test_width_extent_finds_the_extreme_of_a_box_hull():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    axis = np.array([0.0, 1.0])
    # forefoot sides: x = -2 -+ 49 at the sole height; medial (ms=+1) is the smaller x
    m1, _ = width_extent(hull, axis, (150.0, 250.0), 13.0, +1, 1, 40.0)
    m5, _ = width_extent(hull, axis, (150.0, 250.0), 13.0, -1, 1, -40.0)
    assert abs((m1 - m5) - FW) < 3.0


def test_monte_carlo_without_noise_reproduces_the_nominal_run():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    p = Params()
    nominal = measure_direct(cams, None, contours, ms, p, hull=hull)
    cfg = McConfig(n=3, sigma_px=0.0, shift_px=0.0, f_rel_sigma=0.0, generic_rot_deg=0.0, generic_centre_mm=0.0)
    d = monte_carlo(cams, hull, contours, ms, nominal, p, cfg)
    assert np.abs(d[:, 0] - nominal['FL']).max() < 0.15 and np.abs(d[:, 1] - nominal['FW']).max() < 0.15


def test_monte_carlo_spread_is_positive_and_small_with_noise():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    p = Params()
    nominal = measure_direct(cams, None, contours, ms, p, hull=hull)
    d = monte_carlo(cams, hull, contours, ms, nominal, p, McConfig(n=8, seed=3))
    s = summarize(d)
    assert s['n_failed'] == 0
    assert 0.0 < s['FL']['sd'] < 2.0 and 0.0 < s['FW']['sd'] < 2.0


def test_perturbed_camera_keeps_the_board_projection():
    cam = look_at((50, 80, 400), (0, 100, 0))
    board = np.array([[x, y, 0.0] for x in np.linspace(-60, 120, 6) for y in np.linspace(40, 200, 6)])
    rng = np.random.default_rng(2)
    cam2 = perturb_camera(cam, board, rng, corner_sigma_px=0.0, f_scale=1.01)
    uv1, _ = cam.project(board)
    uv2, _ = cam2.project(board)
    assert np.abs(uv1 - uv2).max() < 0.5                    # same board image although f differs by 1 %
    assert abs(cam2.K[0, 0] / cam.K[0, 0] - 1.01) < 1e-9


def test_cli_writes_the_json_contract(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('run_b4_direct', ROOT / 'scripts' / 'run_b4_direct.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cams, masks, contours, FL, FW, ms = make_scene(False)
    names = ('top', 'medial', 'lateral')
    json.dump({v: dict(K=c.K.tolist(), dist=c.dist.tolist(), R=c.R.tolist(), t=c.t.tolist(), image_size=list(c.size)) for v, c in zip(names, cams)},
              open(tmp_path / 'cameras.json', 'w'))
    for v, m in zip(names, masks):
        cv2.imwrite(str(tmp_path / f'{v}.png'), m)
    out = tmp_path / 'direct_measurements.json'
    monkeypatch.setattr(sys, 'argv', ['run_b4_direct.py', '--cameras', str(tmp_path / 'cameras.json'), '--masks'] + [str(tmp_path / f'{v}.png') for v in names]
                        + ['--medial-sign', '1', '--mc', '4', '--out', str(out)])
    mod.main()
    r = json.loads(out.read_text())
    for key in ('FL', 'FW', 'landmarks3d', 'heel_model', 'qc', 'mc', 'axis'):
        assert key in r
    assert 'uncalibrated' in r['qc']['flags']
    assert abs(r['FL']['estimate'] - FL) < 3.0 and r['FL']['lower'] <= r['FL']['estimate'] <= r['FL']['upper'] + 1e-6
    assert r['landmarks3d']['toe2'] is not None and r['mc']['n_samples'] == 4


def test_component_parts_are_separate_noise_sources():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    p = Params()
    nominal = measure_direct(cams, None, contours, ms, p, hull=hull)
    cfg = McConfig(n=6, seed=5)
    sd = {part: summarize(monte_carlo(cams, hull, contours, ms, nominal, p, cfg, parts=(part,))) for part in
          ('focal', 'pose', 'plane', 'contour', 'mask', 'height')}
    assert all(v['n_failed'] == 0 for v in sd.values())
    assert sd['focal']['FL']['sd'] > 0 and sd['contour']['FL']['sd'] > 0 and sd['mask']['FW']['sd'] > 0
    assert sd['height']['FL']['sd'] < 0.05 and sd['height']['FW']['sd'] > 0.01            # the heights of the widest points only enter the width
    assert sd['plane']['FL']['sd'] < 0.3 and sd['plane']['FW']['sd'] < 0.3                # a 0.4 mm paper height error hardly moves the sizes


def test_pose_uncertain_view_keeps_the_estimate_and_widens_the_bound():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    base = measure_direct(cams, None, contours, ms, Params(), hull=hull)
    weak = measure_direct(cams, None, contours, ms, Params(view_sigma_mm=(0.0, 0.0, 4.0)), hull=hull)
    assert weak['FL'] == base['FL'] and weak['FW'] == base['FW']                  # no down-weighting of the point estimate by default (G-tier experiment)
    assert weak['FL_upper'] >= base['FL_upper'] - 1e-6 and weak['FW_upper'] >= base['FW_upper'] - 1e-6
    assert weak['FL_upper'] > base['FL_upper'] or weak['FW_upper'] > base['FW_upper']
    rayw = measure_direct(cams, None, contours, ms, Params(view_sigma_mm=(0.0, 0.0, 1.0), weight_rays_by_view_sigma=True), hull=hull)
    assert np.isfinite(rayw['FL']) and abs(rayw['FL'] - base['FL']) < 3.0       # a mild down-weighting stays near the plain estimate


def test_underconstrained_flags_and_sigma_components():
    est = dict(qc=dict(flags=['axis_unstable']), FW=100.0, FW_upper=104.0)
    assert underconstrained(est) == dict(FL=['heel_underconstrained'], FW=['fw_underconstrained'])
    est = dict(qc=dict(flags=[]), FW=100.0, FW_upper=115.0)
    assert underconstrained(est) == dict(FL=[], FW=['fw_underconstrained'])           # hull bracket of the width wider than 12 mm
    assert underconstrained(dict(qc=dict(flags=['toe_radius_at_bound']), FW=100.0, FW_upper=103.0)) == dict(FL=['toe_underconstrained'], FW=[])
    mc = {k: dict(FL=dict(sd=0.3), FW=dict(sd=0.2)) for k in ('focal', 'pose', 'plane', 'contour', 'mask', 'height')}
    comp = sigma_components(dict(mc_parts=mc), None, 'FL', 280.0)
    assert comp['shared']['block_scale'] == pytest.approx(0.28)
    assert comp['shared']['rss'] == pytest.approx(np.sqrt(3 * 0.3 ** 2 + 0.28 ** 2))
    assert comp['nonshared']['rss'] == pytest.approx(np.sqrt(3 * 0.3 ** 2))            # contour, mask and (no calibration) the height spread


def test_mask_check_accepts_consistent_masks_and_flags_a_view_that_lost_the_foot():
    cams, masks, _, FL, FW, ms = make_scene()
    box = ((-80.0, 80.0), (-40.0, 340.0))
    hull = VisualHull(cams, [Silhouette(m, pad=60) for m in masks])
    flags, u = mask_check(cams, hull, box)
    assert flags == [] and max(u) < 0.05
    # the lateral mask is replaced by a blob far from the foot (a segmentation that found something else): the set contradicts itself
    wrong = np.zeros_like(masks[2])
    cv2.circle(wrong, (200, 150), 90, 255, -1)
    hull2 = VisualHull(cams, [Silhouette(masks[0], pad=60), Silhouette(masks[1], pad=60), Silhouette(wrong, pad=60)])
    flags2, u2 = mask_check(cams, hull2, box)
    assert flags2 == ['mask_anomaly'] and max(u2) > 0.5
    # a mask that is a little too large (2 px) is not an anomaly
    big = [cv2.dilate(m, np.ones((5, 5), np.uint8)) for m in masks]
    flags3, u3 = mask_check(cams, VisualHull(cams, [Silhouette(m, pad=60) for m in big]), box)
    assert flags3 == []
