"""Support-function prior of the heel cap: grid, support function, PPCA, bilinear weights, and the conditioning on tangent rays recovering a known translation
from synthetic caps (ellipsoids) seen by synthetic cameras.  No scan, photograph or per-person value is used."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from direct_measure import heel_support as HS  # noqa: E402
import v3a_render as R  # noqa: E402


def ellipsoid_points(rng, n=4000):
    """Heel-cap-like convex body with its rear at x = 0 and its floor at z = 0: (points, true lateral mid-point 0)."""
    ax, ay, az = rng.uniform(34, 52), rng.uniform(28, 38), rng.uniform(26, 38)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    P = u * np.array([ax, ay, az])
    P[:, 0] += ax + 0.0
    P[:, 2] += az
    return P[(P[:, 2] >= 0) & (P[:, 0] <= 50)]


def test_grid_and_support_function():
    assert HS.GRID.shape == (625, 3) and np.allclose(np.linalg.norm(HS.GRID, axis=1), 1.0)
    k0 = np.argmin(np.linalg.norm(HS.GRID - np.array([-1.0, 0.0, 0.0]), axis=1))
    assert np.allclose(HS.GRID[k0], [-1.0, 0.0, 0.0])                                    # az = el = 0 is straight behind
    az, el = HS.direction_coords(HS.GRID[:1])
    assert az[0] == pytest.approx(-60.0) and el[0] == pytest.approx(-60.0)               # first node: lowest elevation, azimuth -60
    rng = np.random.default_rng(0)
    c, r = np.array([3.0, -2.0, 20.0]), 25.0
    u = rng.normal(size=(20000, 3))
    P = c + r * u / np.linalg.norm(u, axis=1, keepdims=True)
    h = HS.support_function(P)
    assert np.allclose(h, HS.GRID @ c + r, atol=0.02)                                    # support function of a ball: n.c + r


def test_bilinear_weights_reproduce_grid_values_and_smooth_functions():
    f = HS.GRID @ np.array([0.3, -0.5, 2.0]) + 4.0
    idx, w, inside = HS.interp_weights(HS.GRID, 0.0)
    assert inside.all() and np.allclose((w * f[idx]).sum(1), f, atol=1e-9)
    az, el = np.radians(12.3), np.radians(-31.7)
    n = np.array([[-np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]])
    idx, w, inside = HS.interp_weights(n)
    assert inside[0] and abs((w * f[idx]).sum() - (n @ np.array([0.3, -0.5, 2.0]) + 4.0)[0]) < 0.03
    far = np.array([[0.0, 1.0, 0.0]])
    assert not HS.interp_weights(far)[2][0]                                             # azimuth 90 deg lies outside the +-60 deg grid


def test_ppca_reconstruction_and_residual_variance():
    rng = np.random.default_rng(1)
    B = rng.normal(size=(3, 625))
    H = 50 + rng.normal(size=(200, 3)) @ (B * 2.0) + rng.normal(0, 0.01, (200, 625))
    p = HS.PPCA(H)
    assert p.s2(3) < 1e-3 and p.s2(1) > 10 * p.s2(3)
    L = p.loadings(3)
    assert L.shape == (625, 3)
    cov_model = L @ L.T + p.s2(3) * np.eye(625)
    cov_data = np.cov(H.T)
    assert np.linalg.norm(cov_model - cov_data) / np.linalg.norm(cov_data) < 0.05


def camera(C, target, f=560.0, size=(480, 640)):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z])
    return dict(K=np.array([[f, 0, size[0] / 2 - 0.5], [0, f, size[1] / 2 - 0.5], [0, 0, 1.0]]), R=Rm, t=-Rm @ C, C=C)


def rear_rays(P, cam, rng, sigma_px, corr_px, window_mm=15.0):
    """Rays through the contour of the projected points `P` (convex hull of the cloud at pixel precision), jittered by correlated noise, rear part only."""
    Xc = P @ cam['R'].T + cam['t']
    uv = Xc[:, :2] / Xc[:, 2:3] * cam['K'][0, 0] + cam['K'][:2, 2]
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(float)
    seg = []
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        n = max(int(np.ceil(np.linalg.norm(b - a) / 0.25)), 1)
        seg.append(a + (b - a) * (np.arange(n) / n)[:, None])
    c = np.vstack(seg)
    s, total = R.contour_arclength(c)
    nz = R.arc_noise(s, total, sigma_px, corr_px, rng) if sigma_px > 0 else np.zeros(len(c))
    c = c + R.outward_normals_polygon(c) * nz[:, None]
    sub = np.arange(0, len(c), 4)
    c, s = c[sub], s[sub]
    xn = (c - cam['K'][:2, 2]) / cam['K'][0, 0]
    dcam = np.c_[xn, np.ones(len(xn))]
    d = (dcam / np.linalg.norm(dcam, axis=1, keepdims=True)) @ cam['R']
    return c, d, s


def synthetic_capture(rng, shape_P, t_true, sigma_px, corr_px=15.0, cams_spec=None):
    """Cap translated by t_true seen by a medial, a lateral and a top camera: Rays-ready arrays."""
    P = shape_P + np.array([t_true[0], t_true[1], 0.0])
    specs = cams_spec or [np.array([-60.0, 380.0, 140.0]), np.array([20.0, -400.0, 220.0]), np.array([30.0, 0.0, 470.0])]
    centre = P.mean(0)
    C_all, d_all, sg_all, s_all, v_all = [], [], [], [], []
    for vi, C in enumerate(specs):
        cam = camera(C, centre)
        c, d, s = rear_rays(P, cam, rng, sigma_px, corr_px)
        depth = np.linalg.norm(centre - C)
        # rear part: the points of the rays whose closest approach to the centre is behind the middle of the cap
        tt = (centre - C) @ d.T
        Pn = C + tt[:, None] * d
        near = np.linalg.norm(Pn - centre, axis=1) < 55.0
        sP = Pn[:, 0]
        keep = near & (sP <= sP[near].min() + 15.0)
        C_all.append(np.repeat(C[None], keep.sum(), 0))
        d_all.append(d[keep])
        sg_all.append(np.full(keep.sum(), max(sigma_px, 0.3) * depth / cam['K'][0, 0]))
        s_all.append(s[keep])
        v_all.append(np.full(keep.sum(), vi))
    return [np.concatenate(a) for a in (C_all, d_all, sg_all, s_all, v_all)]


def train_ppca(rng, n=80):
    H = np.stack([HS.support_function(ellipsoid_points(rng, 3000)) for _ in range(n)])
    return HS.PPCA(H)


def test_conditioning_recovers_translation_noise_free_and_with_jitter():
    rng = np.random.default_rng(3)
    ppca = train_ppca(rng)
    errs0, errs1, sds = [], [], []
    for trial in range(6):
        P = ellipsoid_points(rng, 6000)
        t_true = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6)])
        for sigma, store in ((0.0, errs0), (1.0, errs1)):
            C, d, sg, s, v = synthetic_capture(rng, P, t_true, sigma)
            rays = HS.Rays(C, d, sg, s, v)
            r = HS.condition(rays, ppca, 5, t0=(0.0, 0.0))
            assert np.isfinite(r['t_x']) and r['n_used'] >= 20
            store.append(r['t_x'] - t_true[0])
            if sigma > 0:
                sds.append(r['sd_tx'])
    assert np.sqrt(np.mean(np.square(errs0))) < 0.6            # noise free: the model, not the data, limits the recovery
    assert np.sqrt(np.mean(np.square(errs1))) < 1.5            # 1 px correlated jitter
    assert np.all(np.isfinite(sds)) and np.median(sds) > 0.0


def test_literal_slope_normals_are_ill_conditioned():
    """The plan's literal reading takes the tangent plane normal from the image slope of the contour; with 1 px jitter and 15 px correlation the slope noise
    times the lever arm is tens of mm in the plane offset (the reason `condition` uses the normal the model assigns to the ray)."""
    rng = np.random.default_rng(5)
    P = ellipsoid_points(rng, 6000)
    C0 = np.array([-60.0, 380.0, 140.0])
    cam = camera(C0, P.mean(0))
    c, d, s = rear_rays(P, cam, rng, 1.0, 15.0)
    slope = np.gradient(c[:, 1], c[:, 0] + 1e-9)
    ds = np.abs(np.diff(np.arctan2(np.gradient(c[:, 1]), np.gradient(c[:, 0]))))
    # angle noise of the contour tangent over a 15 px window, times the lever arm of ~400 mm, in mm of plane offset
    window = 15 * 4
    ang = np.arctan2(np.gradient(c[:, 1]), np.gradient(c[:, 0]))
    ang_noise = np.std(np.unwrap(ang)[window:] - np.unwrap(ang)[:-window])
    assert ang_noise * 400.0 > 5.0


def test_rays_best_normal_is_perpendicular_and_inside_grid():
    rng = np.random.default_rng(4)
    ppca = train_ppca(rng, 40)
    P = ellipsoid_points(rng, 6000)
    C, d, sg, s, v = synthetic_capture(rng, P, np.array([2.0, 1.0]), 0.0)
    rays = HS.Rays(C, d, sg, s, v)
    n, gap, valid = rays.best(ppca.mu, ppca.loadings(3), np.zeros(3), np.array([2.0, 1.0, 0.0]))
    assert valid.sum() > 20
    assert np.abs(np.einsum('ij,ij->i', n[valid], d[valid])).max() < 1e-6
    az, el = HS.direction_coords(n[valid])
    assert (np.abs(az) <= 60).all() and (np.abs(el) <= 60).all()
