"""Monte-Carlo uncertainty of the direct measurement (spec section 6).

One draw perturbs (1) the cameras, (2) the contour points with noise that is correlated along the contour, and (3) the mask
threshold (a shift of every silhouette boundary by +-shift_px, which dilates / erodes the hull the same amount), then repeats the
point estimate with the nominal initialisation. For the shared / non-shared split of plan A the camera part can be drawn in pieces:
`focal` (the focal length shared by the views), `pose` (board corner noise at the nominal focal length) and `plane` (the paper plane
moved by N(0, plane_sigma_mm)); `height` perturbs the population heights of the widest points that the width is read at. Camera draws keep the board images consistent: the board corners are projected with
the nominal camera, perturbed by the detector noise, and the pose is re-solved with a focal length scaled by a draw shared by the views
(the three views share their intrinsics); that is how a calibration from the printed board is wrong, and it keeps the physical scale
chain (board -> camera) intact. Without a board a generic pose perturbation is used.

Inputs that carry the cameras but not the board corner detections (the exported C5 and Foot3D inputs) cannot re-solve the pose from real corners. With
`McConfig.focal_resolve` the board argument then holds synthetic plane points (`synthetic_board`: a grid of the board plane that each camera sees outside
the foot silhouette): the focal draw is applied as in a real calibration (K scaled, pose re-solved from the noiseless corners, which moves the camera along
its axis by about the focal error times the distance and leaves the rays through the board plane unchanged), and the pose draw stays the declared
generic one (`view_sigma_mm`). Scaling K and leaving the pose where it is (`focal_resolve=False` without a board, the behaviour before 2026-10-16) is not a
calibration error: it turns a 1 % focal error into a 1 % scale error of the silhouette cones (FL moves by about 2.1 mm per 1 % instead of about 0.0-0.3 mm).
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .geometry import Camera
from .measure import measure_direct


@dataclass
class McConfig:
    n: int = 40
    seed: int = 0
    sigma_px: float = 0.7             # amplitude of the correlated contour noise
    corr_px: float = 15.0             # correlation length along the contour (px)
    shift_px: float = 1.0             # mask threshold: every boundary moved by U(-1, 1) * shift_px
    mask_sigma_px: float = None       # edge term of sigma after the scalar edge bias is taken off: every boundary moved by N(0, mask_sigma_px) instead (None = the uniform shift above); a number or one per view (pixels)
    corner_sigma_px: float = 0.3      # board corner detection noise
    f_rel_sigma: float = 0.005        # relative sd of the focal length (shared by the views)
    generic_rot_deg: float = 0.05     # without a board: pose perturbation
    generic_centre_mm: float = 0.5
    plane_sigma_mm: float = 0.4       # paper height uncertainty (B2 Monte Carlo of the merged calibration, 0.1 - 0.4 mm; 0.4 mm is the default of the project)
    view_sigma_mm: tuple = None       # per view: std of the camera position (pose-only part of the calibration) for draws without board corners; None = generic_centre_mm
    block_scale_rel: float = 0.001    # relative scale error of the printed board (caliper 0.03 mm on a 30 mm block edge); analytic, FL and FW scale with it
    focal_resolve: bool = False       # the board argument holds synthetic plane points: the focal draw re-solves the pose from them (noiseless), the pose draw stays generic


def perturb_camera(cam, board_xyz, rng, corner_sigma_px=0.3, f_scale=1.0):
    """Camera consistent with noisy board corner observations under a scaled focal length (see the module docstring)."""
    X = np.asarray(board_xyz, float).reshape(-1, 3)
    uv, _ = cam.project(X)
    uv = uv + rng.normal(0.0, corner_sigma_px, uv.shape)
    K2 = cam.K.copy()
    K2[0, 0] *= f_scale
    K2[1, 1] *= f_scale
    rvec0, _ = cv2.Rodrigues(cam.R)
    ok, rvec, tvec = cv2.solvePnP(X, uv, K2, cam.dist, rvec0.copy(), cam.t.reshape(3, 1).copy(), useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return cam
    return Camera(K2, cam.dist, cv2.Rodrigues(rvec)[0], tvec.reshape(3), cam.size)


def synthetic_board(cam, mask, extent, step=10.0, margin_px=5, dilate_px=15):
    """Points of the board plane (z = 0 of the working frame, x in extent[0:2], y in extent[2:4], `step` mm apart) that `cam` sees inside the image
    and outside the dilated foot mask: a stand-in for the corner detections when the exported inputs hold the cameras only."""
    xs = np.arange(extent[0], extent[1] + 1e-9, step)
    ys = np.arange(extent[2], extent[3] + 1e-9, step)
    pts = np.array([[x, y, 0.0] for x in xs for y in ys])
    uv, z = cam.project(pts)
    h, w = mask.shape
    ok = (z > 0) & (uv[:, 0] >= margin_px) & (uv[:, 0] < w - margin_px) & (uv[:, 1] >= margin_px) & (uv[:, 1] < h - margin_px)
    dil = cv2.dilate((mask > 0).astype(np.uint8), np.ones((dilate_px, dilate_px), np.uint8))
    idx = np.where(ok)[0]
    free = [i for i in idx if dil[int(round(uv[i, 1])), int(round(uv[i, 0]))] == 0]
    return pts[free]


def shift_plane(cam, delta_mm):
    """Camera for a paper plane that lies `delta_mm` higher than assumed: world points keep their coordinates, the cameras move down by delta."""
    return Camera(cam.K, cam.dist, cam.R, cam.t - cam.R[:, 2] * delta_mm, cam.size)


def perturb_camera_generic(cam, rng, rot_deg=0.05, centre_mm=0.5, f_scale=1.0):
    """Pose perturbation without a board: rotation about the camera centre and a shift of the centre."""
    w = np.radians(rot_deg) * rng.normal(size=3)
    R2 = cv2.Rodrigues(w)[0] @ cam.R
    C2 = cam.centre + centre_mm * rng.normal(size=3)
    K2 = cam.K.copy()
    K2[0, 0] *= f_scale
    K2[1, 1] *= f_scale
    return Camera(K2, cam.dist, R2, -R2 @ C2, cam.size)


def correlated_noise(n, corr_px, sigma, rng):
    """Zero-mean noise along an ordered closed contour: Gaussian-filtered white noise, standard deviation `sigma`."""
    w = gaussian_filter1d(rng.normal(size=n), corr_px, mode='wrap')
    return w * (sigma / max(w.std(), 1e-9))


def draw_inputs(cams, board, contours, normals, cfg, rng, parts=('camera', 'contour', 'mask')):
    """One perturbed set (cameras, contours, per-view mask shifts) for the requested parts."""
    use = lambda *names: any(n in parts for n in names)          # noqa: E731
    fs = 1.0 + cfg.f_rel_sigma * rng.normal() if use('camera', 'focal') else 1.0
    corner = cfg.corner_sigma_px if use('camera', 'pose') else 0.0
    if use('camera', 'focal', 'pose'):
        if board is not None and not cfg.focal_resolve:
            cams2 = [perturb_camera(c, b, rng, corner, fs) if b is not None and len(b) >= 6
                     else perturb_camera_generic(c, rng, cfg.generic_rot_deg if corner else 0.0, cfg.generic_centre_mm if corner else 0.0, fs)
                     for c, b in zip(cams, board)]
        else:
            cams2 = []
            for i, c in enumerate(cams):
                c1, f_generic = c, fs
                if board is not None and board[i] is not None and len(board[i]) >= 6:       # focal_resolve: a focal draw is a calibration error, the pose follows it
                    c1, f_generic = (perturb_camera(c, board[i], rng, 0.0, fs) if fs != 1.0 else c), 1.0
                centre = cfg.generic_centre_mm if cfg.view_sigma_mm is None else max(cfg.generic_centre_mm, float(cfg.view_sigma_mm[i]))
                rot = np.degrees(centre / 500.0) if cfg.view_sigma_mm is not None else cfg.generic_rot_deg      # rotation consistent with the position error at ~500 mm
                cams2.append(perturb_camera_generic(c1, rng, rot if corner else 0.0, centre if corner else 0.0, f_generic))
    else:
        cams2 = list(cams)
    if use('plane'):
        delta = cfg.plane_sigma_mm * rng.normal()
        cams2 = [shift_plane(c, delta) for c in cams2]
    if not use('mask'):
        shifts = np.zeros(len(cams))
    elif cfg.mask_sigma_px is not None:
        shifts = np.asarray(cfg.mask_sigma_px, float) * rng.normal(size=len(cams))               # a number, or one sigma per view
    else:
        shifts = rng.uniform(-cfg.shift_px, cfg.shift_px, len(cams))
    cont2 = []
    for uv, nrm, sh in zip(contours, normals, shifts):
        noise = (correlated_noise(len(uv), cfg.corr_px, cfg.sigma_px, rng) if use('contour') else 0.0) + sh
        cont2.append(uv + nrm * (noise if np.ndim(noise) else np.full(len(uv), noise))[:, None])
    return cams2, cont2, shifts


def monte_carlo(cams, hull, contours, medial_sign, nominal, params, cfg=None, board=None, parts=('camera', 'contour', 'mask'), bounds=False):
    """Repeat the estimate under the perturbations of `parts` (camera = focal + pose; or focal, pose, plane, contour, mask, height).
    `nominal` is the result of the unperturbed run (its `init` is reused).
    Returns an array of draws (n, 4): FL, FW, FL_upper, FW_upper (the bounds only with `bounds=True`; NaN where missing or failed)."""
    cfg = cfg or McConfig()
    rng = np.random.default_rng(cfg.seed)
    normals = [s.outward_normals(uv) for s, uv in zip(hull.sil, contours)]
    out = np.full((cfg.n, 4), np.nan)
    for i in range(cfg.n):
        c2, ct2, sh = draw_inputs(cams, board, contours, normals, cfg, rng, parts)
        p2 = params
        if 'height' in parts:
            p2 = replace(params, priors={k: (m + sd * rng.normal(), sd) for k, (m, sd) in params.priors.items()})
        h2 = hull.with_cameras(c2, margin_px=sh if 'mask' in parts else 0.0)
        try:
            r = measure_direct(c2, None, ct2, medial_sign, p2, hull=h2, init=nominal['init'], bounds=bounds)
        except Exception:                                   # a failed draw is recorded, not hidden: counted in `n_failed`
            continue
        out[i] = [r['FL'], r['FW'], r.get('FL_upper', np.nan), r.get('FW_upper', np.nan)]
    return out


def summarize(draws):
    """Mean, standard deviation and 2.5 / 97.5 % quantiles of every column (NaN entries left out) and the number of failed draws."""
    ok = np.isfinite(draws[:, :2]).all(axis=1)
    res = {'n': int(len(draws)), 'n_failed': int((~ok).sum())}
    for j, nm in enumerate(('FL', 'FW', 'FL_upper', 'FW_upper')):
        x = draws[ok, j]
        x = x[np.isfinite(x)]
        if len(x) < 3:
            res[nm] = dict(mean=np.nan, sd=np.nan, q025=np.nan, q975=np.nan)
        else:
            res[nm] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q025=float(np.quantile(x, 0.025)), q975=float(np.quantile(x, 0.975)))
    return res
