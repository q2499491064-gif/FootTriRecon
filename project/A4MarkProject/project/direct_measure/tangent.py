"""Tangent-ray fits of rounded ends (heel, toe tips): a sphere or axis-aligned ellipsoid tangent to many camera rays.

Residual of a ray (origin O, unit direction d) against an ellipsoid with centre c and semi-axes a (in the foot frame
x forward, y lateral, z up): in the coordinates u = (X - c) / a the ellipsoid is the unit sphere and the line has distance
|u_O x u_d| / |u_d| from the origin; (that distance - 1) * mean(a) is a millimetre-scale tangency residual (0 on a tangent
ray, > 0 when the ray misses the ellipsoid). Huber loss, per-ray sigma in mm = sigma_px * depth / f.
"""
import numpy as np
from scipy.optimize import least_squares


def frame_matrix(axis_xy):
    """Rows: foot-frame x (forward), y (lateral, 90 deg to the left of x), z (up) in world coordinates."""
    x = np.array([axis_xy[0], axis_xy[1], 0.0])
    x /= np.linalg.norm(x)
    y = np.array([-x[1], x[0], 0.0])
    return np.stack([x, y, np.array([0.0, 0.0, 1.0])])


def ellipsoid_residuals(params, O, D, sigma, Fm, mode):
    """params: sphere (cx, cy, cz, rho) | ellipsoid (cx, cy, cz, ax, ay, az), centre in the foot frame. mode: 'sphere', 'sphere_ground',
    'ellipsoid', 'ellipsoid_ground' (ground: the lowest point of the ellipsoid touches z = 0, c_z = a_z)."""
    if mode.startswith('sphere'):
        c, a = params[:3].copy(), np.full(3, params[3])
    else:
        c, a = params[:3].copy(), params[3:6]
    if mode.endswith('ground'):
        c[2] = a[2]
    Of, Df = O @ Fm.T, D @ Fm.T
    Ou, Du = (Of - c) / a, Df / a
    nd = np.linalg.norm(Du, axis=1)
    dist = np.linalg.norm(np.cross(Ou, Du), axis=1) / nd
    return (dist - 1.0) * np.mean(a) / sigma


def fit_sphere_fixed_height(O, D, sigma, Fm, c0, a0, z_fix, loss_scale=2.0, bounds_a=(8.0, 90.0), max_nfev=200):
    """`fit_ellipsoid` for the sphere with the height of its centre given (foot-frame z = world z): the free parameters are (c_x, c_y, rho).  Same return as `fit_ellipsoid`, `x` holds all four parameters."""
    def full(q):
        return np.array([q[0], q[1], z_fix, q[2]])
    r = least_squares(lambda q: ellipsoid_residuals(full(q), O, D, sigma, Fm, 'sphere'), np.r_[c0[:2], np.mean(a0)], loss='huber', f_scale=loss_scale,
                      bounds=(np.r_[-np.inf, -np.inf, bounds_a[0]], np.r_[np.inf, np.inf, bounds_a[1]]), max_nfev=max_nfev)
    p = full(r.x)
    res = ellipsoid_residuals(p, O, D, sigma, Fm, 'sphere')
    return dict(c=p[:3].copy(), a=np.full(3, p[3]), x=p, cost=float(r.cost), residual=res, rms=float(np.sqrt(np.mean(res ** 2))), success=bool(r.success), mode='sphere')


def fit_ellipsoid(O, D, sigma, Fm, c0, a0, mode='ellipsoid_ground', loss_scale=2.0, bounds_a=(8.0, 90.0), max_nfev=200):
    n_a = 1 if mode.startswith('sphere') else 3
    x0 = np.r_[c0, np.atleast_1d(a0)[:n_a] if n_a == 3 else [np.mean(a0)]]
    if np.ndim(bounds_a[0]) == 0:
        lo = np.r_[[-np.inf] * 3, [bounds_a[0]] * n_a]
        hi = np.r_[[np.inf] * 3, [bounds_a[1]] * n_a]
    else:                                     # per-axis bounds ((lo_x, lo_y, lo_z), (hi_x, hi_y, hi_z))
        lo = np.r_[[-np.inf] * 3, bounds_a[0]]
        hi = np.r_[[np.inf] * 3, bounds_a[1]]
    r = least_squares(ellipsoid_residuals, x0, args=(O, D, sigma, Fm, mode), loss='huber', f_scale=loss_scale, bounds=(lo, hi), max_nfev=max_nfev)
    p = r.x
    c = p[:3].copy()
    a = np.full(3, p[3]) if n_a == 1 else p[3:6].copy()
    if mode.endswith('ground'):
        c[2] = a[2]
    res = ellipsoid_residuals(p, O, D, sigma, Fm, mode)
    return dict(c=c, a=a, x=p, cost=float(r.cost), residual=res, rms=float(np.sqrt(np.mean(res ** 2))), success=bool(r.success), mode=mode)


def build_rays(cams, contours):
    """Rays of all contour points: origins (n,3), unit directions (n,3), view index (n,)."""
    O, D, V = [], [], []
    for vi, (cam, uv) in enumerate(zip(cams, contours)):
        uv = np.asarray(uv, float).reshape(-1, 2)
        if len(uv) == 0:
            continue
        O.append(np.repeat(cam.centre[None], len(uv), 0))
        D.append(cam.rays(uv))
        V.append(np.full(len(uv), vi))
    return np.concatenate(O), np.concatenate(D), np.concatenate(V)


def point_line_distance(p, O, D):
    w = p - O
    return np.linalg.norm(w - np.sum(w * D, axis=1, keepdims=True) * D, axis=1)


def fit_end_sphere(O, D, view, cams, apex, axis, sign, rho0, r_lo, r_hi, sigma_px=0.7, sigma_model=1.0, z0=None, n_iter=4, inlier_mm=2.5,
                   bounds=(5.0, 60.0), reach=1.6, view_sigma_mm=None, z_fix=None):
    """Sphere tangent to the contour rays near one end of the foot.

    Start: centre = apex - sign * rho0 * axis at height z0 (default 0.8 rho0); rays within [r_lo, r_hi] of that centre; then
    iterate fit / re-select (tangency residual < inlier_mm and ray passing within `reach` x rho of the centre).
    `view_sigma_mm`: per-view standard deviation of the camera position (pose-only part of the calibration), added to the ray sigma so that
    a view with an uncertain pose counts less.
    `z_fix`: height of the sphere centre (mm above the floor) held fixed instead of fitted (v2 candidate: the height is weakly determined by the rays and moves the rear point with it).
    Returns dict(c, rho, s_end = c.axis + sign*rho, n_rays, rays_per_view, rms_mm)."""
    rho0 = float(np.clip(rho0, bounds[0], bounds[1]))
    ax3 = np.array([axis[0], axis[1], 0.0])
    c = apex - sign * rho0 * ax3
    c[2] = z_fix if z_fix is not None else (z0 if z0 is not None else max(0.8 * rho0, 6.0))
    f_cam = np.array([cam.f for cam in cams])[view]
    depth = np.array([np.linalg.norm(apex - cam.centre) for cam in cams])[view]
    extra = 0.0 if view_sigma_mm is None else np.asarray(view_sigma_mm, float)[view]          # camera position std of each view (mm), same for all its rays
    sig = np.sqrt((sigma_px * depth / f_cam) ** 2 + sigma_model ** 2 + extra ** 2)
    Fm = frame_matrix(axis)
    dist = point_line_distance(c, O, D)
    cur = (dist > r_lo) & (dist < r_hi)
    rho = rho0
    p = None
    for _ in range(n_iter):
        if cur.sum() < 12:
            break
        a0 = [float(np.clip(rho, bounds[0] + 1e-9, bounds[1] - 1e-9))] * 3
        f = (fit_ellipsoid(O[cur], D[cur], sig[cur], Fm, Fm @ c, a0, 'sphere', bounds_a=bounds) if z_fix is None
             else fit_sphere_fixed_height(O[cur], D[cur], sig[cur], Fm, Fm @ c, a0, z_fix, bounds_a=bounds))
        c, rho, p = f['c'], float(f['a'][0]), f
        c = Fm.T @ c
        r = np.abs(ellipsoid_residuals(f['x'], O, D, sig, Fm, 'sphere')) * sig
        cur = (r < inlier_mm) & (point_line_distance(c, O, D) < reach * rho)
    ok = p is not None and cur.sum() >= 12
    return dict(c=c, rho=rho, s_end=float(c[:2] @ axis + sign * rho), n_rays=int(cur.sum()),
                rays_per_view=np.bincount(view[cur], minlength=len(cams)).tolist(), ok=bool(ok),
                rms_mm=float(np.sqrt(np.mean((np.abs(ellipsoid_residuals(p['x'], O[cur], D[cur], sig[cur], Fm, 'sphere')) * sig[cur]) ** 2))) if ok else np.nan)
