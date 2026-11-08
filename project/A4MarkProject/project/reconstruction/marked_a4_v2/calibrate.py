"""Joint multi-view calibration of one phone camera from planar board observations.

Model: one shared camera (fx, fy, cx, cy, radial / tangential distortion) and a
free 6-DoF board pose for every view. The board is planar (z = 0) with the exact
geometry from ``board_spec.json``. Points are weighted by landmark type (chess
saddles are measured far more precisely than marker corners, whose location is
biased inward by blur) and a robust loss limits the effect of outliers.

Validation built in:
* held-out error by leaving one *diamond* out (all of its landmarks in every view),
* parameter standard deviations from the Gauss-Newton covariance,
* automatic model selection among pinhole / radial1 / radial2 / brown4 using the
  held-out error with a parsimony margin; when the held-out folds are not converged or
  disagree on fx the models are declared indistinguishable and the selection falls back
  to a fixed simple model (see ``select_model``).

Numerics: the solver runs to a real convergence (``SOLVER``); stopping at an iteration cap
made the result depend on the BLAS / platform because the held-out folds sit in a flat
valley of (fx, cy, k1, camera distance). Every fit reports ``converged`` and ``nfev``.

Only numpy, scipy and OpenCV are required.
"""
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares

from .env import check_opencv, environment_stamp

MODELS = ('pinhole', 'radial1', 'radial2', 'brown4')
# Model-selection rule (fixed): every candidate is scored by the mean held-out RMS over the leave-one-diamond-out
# folds; the SIMPLEST model (MODELS order) whose score is within SELECTION_MARGIN (relative) of the best score is
# chosen. A more complex model must therefore improve the held-out error by more than SELECTION_MARGIN to win.
SELECTION_MARGIN = 0.03
# The decision is fragile when a score deciding it lies within this relative distance of the threshold. Measured on the
# new-board photos: the held-out score of one model and fold set moves by 0.3-0.6 % when only the numerics change (view
# order, a 1e-3 px jitter, solver tolerance 1e-8 -> 1e-10: the held-out folds sit in a flat valley), and the threshold moves
# with the best score as well, so a margin below 1.5 % is not a decision.
FRAGILE_BAND = 0.015
DEFAULT_SIGMA_PX = dict(saddle=0.15, marker_corner=0.45)
# least-squares stopping rule: run to convergence (the former 1e-12 tolerances with 400 evaluations never converged)
SOLVER = dict(xtol=1e-8, ftol=1e-8, gtol=1e-8, max_nfev=6000)
# held-out folds whose fx disagree by more than this (std / mean) make the fit unreliable for model selection
FOLD_FX_DISPERSION_MAX = 0.05
# the model used when the candidates cannot be told apart: with distortion in the pooled (same phone, same zoom) fit
# radial1 (k2 = p1 = p2 = 0), otherwise pinhole
FALLBACK_WITH_DISTORTION = 'radial1'
FALLBACK_WITHOUT_DISTORTION = 'pinhole'


def _distortion_vector(model, k):
    d = np.zeros(5)
    if model in ('radial1', 'radial2', 'brown4'):
        d[0] = k[0]
    if model in ('radial2', 'brown4'):
        d[1] = k[1]
    if model == 'brown4':
        d[2], d[3] = k[2], k[3]
    return d


def _n_dist(model):
    return dict(pinhole=0, radial1=1, radial2=2, brown4=4)[model]


class _View:
    def __init__(self, name, board_mm, image_px, kind):
        self.name = name
        self.obj = np.column_stack((np.asarray(board_mm, float), np.zeros(len(board_mm))))
        self.img = np.asarray(image_px, float)
        self.kind = np.asarray(kind)


def views_from_observations(observations, min_points=8):
    """Detector dicts -> list of _View (skips views with too few landmarks)."""
    out = []
    for i, obs in enumerate(observations):
        pts = obs['points']
        if len(pts) < min_points:
            continue
        out.append(_View(obs.get('view', f'v{i}'), [p['board_mm'] for p in pts],
                         [p['image_px'] for p in pts], [p['kind'] for p in pts]))
    return out


def _homography_pose(view, k):
    """Initial pose by PnP (planar) with intrinsics ``k``."""
    ok, rvec, tvec = cv2.solvePnP(view.obj.astype(np.float64), view.img.astype(np.float64), k, None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(view.obj, view.img, k, None)
    return rvec.ravel(), tvec.ravel()


def _pack(model, fix_aspect, fix_principal, intr):
    fx, fy, cx, cy = intr['fx'], intr['fy'], intr['cx'], intr['cy']
    x = [fx]
    if not fix_aspect:
        x.append(fy)
    if not fix_principal:
        x += [cx, cy]
    x += list(intr['dist'][:_n_dist(model)])
    return np.array(x, float)


def _unpack(x, model, fix_aspect, fix_principal, size_wh):
    i = 0
    fx = x[i]; i += 1
    if fix_aspect:
        fy = fx
    else:
        fy = x[i]; i += 1
    if fix_principal:
        cx, cy = (size_wh[0] - 1) / 2.0, (size_wh[1] - 1) / 2.0
    else:
        cx, cy = x[i], x[i + 1]; i += 2
    dist = _distortion_vector(model, x[i:i + _n_dist(model)])
    return fx, fy, cx, cy, dist


DIAMOND_CENTERS_MM = np.array([[30.0, 30.0], [180.0, 30.0], [30.0, 267.0], [180.0, 267.0]])


def _apply_blocks(obj_xy, diamond_idx, block):
    """Rigid in-plane transform per diamond: block = (3, 3) rows (dx, dy, dtheta_rad); row 0 fixed = gauge."""
    out = obj_xy.copy()
    for d in range(1, 4):
        sel = diamond_idx == d
        if not sel.any():
            continue
        dx, dy, th = block[d - 1]
        c = DIAMOND_CENTERS_MM[d]
        rel = obj_xy[sel] - c
        cs, sn = np.cos(th), np.sin(th)
        rot = np.array([[cs, -sn], [sn, cs]])
        out[sel] = rel @ rot.T + c + np.array([dx, dy])
    return out


def _initial_guess(views, size_wh, f_hint=None):
    """Focal length (grid over multiples of the long side, plus ``f_hint``) with the lowest PnP reprojection error."""
    w, h = size_wh
    candidates = [f * max(w, h) for f in (0.55, 0.7, 0.85, 1.0, 1.2, 1.4)]
    if f_hint is not None:
        candidates.append(float(f_hint))
    best = None
    for f0 in candidates:
        k0 = np.array([[f0, 0, (w - 1) / 2], [0, f0, (h - 1) / 2], [0, 0, 1.0]])
        try:
            poses = [_homography_pose(v, k0) for v in views]
        except cv2.error:
            continue
        err = 0.0
        for v, (r, t) in zip(views, poses):
            proj = cv2.projectPoints(v.obj, r, t, k0, None)[0].reshape(-1, 2)
            err += float(np.mean(np.linalg.norm(proj - v.img, axis=1)))
        if best is None or err < best[0]:
            best = (err, f0, poses)
    if best is None:
        raise RuntimeError('cannot initialise poses')
    _, f0, poses = best
    return dict(fx=f0, fy=f0, cx=(w - 1) / 2, cy=(h - 1) / 2, dist=np.zeros(4)), poses


def _fit(views, size_wh, model, fix_aspect, fix_principal, sigma, init=None, loss='soft_l1',
         block_free=False, block_prior=(3.0, 1.5), fx_prior=None, pp_prior=None, dist_prior=None, solver=None,
         prior_scale=1.0):
    """Weighted robust least squares. ``init`` = (intrinsics dict, [(rvec, tvec)] per view[, block (3, 3)]) for a warm start.

    dist_prior = (values, sigmas) for the distortion parameters of ``model`` in the order k1, k2, p1, p2.
    The data residuals use the nominal landmark noise (0.15 / 0.45 px) while the real noise is ``s`` times larger
    (s = weighted RMS, about 14); the parameter covariance is scaled by s^2, and so the prior sigmas are meant in the
    same scale: ``prior_scale`` = s multiplies the prior residuals (see ``calibrate``).
    """
    w, h = size_wh
    block0 = None
    if init is None:
        intr0, poses0 = _initial_guess(views, size_wh, None if fx_prior is None else fx_prior[0])
    else:
        intr0, poses0 = init[0], init[1]
        block0 = init[2] if len(init) > 2 else None
    x_cam0 = _pack(model, fix_aspect, fix_principal, intr0)
    n_block = 9 if block_free else 0
    block_x0 = np.zeros(n_block) if (block0 is None or not block_free) else np.asarray(block0, float).ravel()
    x0 = np.concatenate([x_cam0, block_x0] + [np.concatenate([r, t]) for r, t in poses0])
    n_cam = len(x_cam0)          # camera parameters only
    n_head = n_cam + n_block     # camera + block parameters
    n_dist = _n_dist(model)
    i_dist = n_cam - n_dist
    diamond_idx = [_diamond_of(v.obj[:, :2]) for v in views]
    weights = [np.where(v.kind == 'saddle', 1.0 / sigma['saddle'], 1.0 / sigma['marker_corner']) for v in views]
    if dist_prior is not None:
        dist_prior = (np.asarray(dist_prior[0], float)[:n_dist], np.broadcast_to(np.asarray(dist_prior[1], float), (n_dist,)))
        if n_dist == 0:
            dist_prior = None

    def residual(x):
        fx, fy, cx, cy, dist = _unpack(x[:n_cam], model, fix_aspect, fix_principal, size_wh)
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        block = x[n_cam:n_head].reshape(3, 3) if block_free else None
        res = []
        for i, v in enumerate(views):
            o = n_head + 6 * i
            obj = v.obj
            if block_free:
                xy = _apply_blocks(v.obj[:, :2], diamond_idx[i], block)
                obj = np.column_stack((xy, np.zeros(len(xy))))
            proj = cv2.projectPoints(obj, x[o:o + 3], x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            res.append(((proj - v.img) * weights[i][:, None]).ravel())
        if block_free:
            sig_mm, sig_deg = block_prior
            b = x[n_cam:n_head].reshape(3, 3)
            res.append(prior_scale * (b[:, :2] / sig_mm).ravel())
            res.append(prior_scale * np.degrees(b[:, 2]) / sig_deg)
        if fx_prior is not None:     # (fx0 px, relative sigma): e.g. from the EXIF 35 mm equivalent or the pooled fit
            res.append(prior_scale * np.array([(fx - fx_prior[0]) / (fx_prior[1] * fx_prior[0])]))
        if pp_prior is not None and not fix_principal:     # (cx0 px, cy0 px, sigma px): e.g. the pooled principal point of the same phone and zoom
            res.append(prior_scale * np.array([(cx - pp_prior[0]) / pp_prior[2], (cy - pp_prior[1]) / pp_prior[2]]))
        if dist_prior is not None:
            res.append(prior_scale * (x[i_dist:n_cam] - dist_prior[0]) / dist_prior[1])
        return np.concatenate(res)

    # sparsity: camera params touch everything, pose params only their own view
    rows = (sum(2 * len(v.obj) for v in views) + (9 if block_free else 0) + (1 if fx_prior is not None else 0)
            + (2 if pp_prior is not None and not fix_principal else 0) + (n_dist if dist_prior is not None else 0))
    from scipy.sparse import lil_matrix
    sp = lil_matrix((rows, len(x0)), dtype=int)
    r0 = 0
    for i, v in enumerate(views):
        n = 2 * len(v.obj)
        sp[r0:r0 + n, :n_head] = 1
        sp[r0:r0 + n, n_head + 6 * i:n_head + 6 * i + 6] = 1
        r0 += n
    if block_free:
        for j in range(9):
            sp[r0 + j, n_cam + j] = 1
        r0 += 9
    if fx_prior is not None:
        sp[r0, 0] = 1
        r0 += 1
    if pp_prior is not None and not fix_principal:
        i_cx = 1 if fix_aspect else 2
        sp[r0, i_cx] = 1
        sp[r0 + 1, i_cx + 1] = 1
        r0 += 2
    if dist_prior is not None:
        for j in range(n_dist):
            sp[r0 + j, i_dist + j] = 1
    sol = least_squares(residual, x0, jac_sparsity=sp, loss=loss, f_scale=3.0, x_scale='jac',
                        method='trf', **(solver or SOLVER))
    sol.n_head = n_head
    sol.block = sol.x[n_cam:n_head].reshape(3, 3) if block_free else None
    return sol, n_cam, weights


def _covariance(sol, n_cam):
    j = sol.jac
    jt = j.T @ j
    try:
        cov = np.linalg.inv(jt.toarray() if hasattr(jt, 'toarray') else jt)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(jt.toarray() if hasattr(jt, 'toarray') else jt)
    dof = max(1, len(sol.fun) - len(sol.x))
    chi2 = float(np.sum(sol.fun ** 2))
    return cov * (chi2 / dof), chi2, dof


def calibrate(observations, size_wh, model='radial2', fix_aspect=False, fix_principal=False,
              sigma=None, loss='soft_l1', heldout=True, block_free=False, block_prior=(3.0, 1.5), fx_prior=None, pp_prior=None,
              dist_prior=None, solver=None, prior_scale='auto'):
    """Calibrate from detector observations (list of dicts with 'points').

    block_free=False is the rigid board (M0); block_free=True with block_prior=(3 mm, 1.5 deg) is M1 ("free") and with a very
    wide prior (e.g. (1e3, 90)) is M2; block_prior=(0.5 mm, 0.3 deg) is "free + prior" (the scatter of the offsets between
    groups and the steel-ruler check of the printed board). fx_prior=(fx0_px, relative_sigma) adds a focal-length prior (e.g. from EXIF);
    pp_prior=(cx0_px, cy0_px, sigma_px) adds a principal-point prior (e.g. pooled over the same phone and zoom);
    dist_prior=(values, sigmas) adds a prior on the distortion parameters of ``model`` (k1, k2, p1, p2 order).
    Prior sigmas (the intrinsic priors and the block prior) are meant in the scale of the reported ``parameter_std``:
    the data are weighted with the nominal landmark noise, the actual residual scale is s = sqrt(chi2 / dof) (about 14
    on the real photos), so the prior residuals are multiplied by s (``prior_scale='auto'``: s of the data residuals of
    the same fit with the block prior only; a number is used as is).

    Returns a JSON-serialisable dict. Raises ValueError if the problem is
    mathematically underdetermined for the requested model.
    """
    if model not in MODELS:
        raise ValueError(f'unknown model {model}')
    sigma = sigma or DEFAULT_SIGMA_PX
    check_opencv()
    views = views_from_observations(observations)
    min_views = 2 if (fix_aspect and fix_principal) else 3
    if len(views) < min_views:
        raise ValueError(f'{len(views)} usable view(s); at least {min_views} planar views are needed '
                         f'(fix_aspect={fix_aspect}, fix_principal={fix_principal}). '
                         'Use fix_aspect=True, fix_principal=True, or pool groups of the same device.')
    has_prior = (fx_prior is not None or (pp_prior is not None and not fix_principal) or dist_prior is not None
                 or block_free)
    if has_prior and prior_scale == 'auto':
        # residual scale of the data alone: a fit with the block prior at its nominal (unscaled) strength and no other prior
        plain, _, _ = _fit(views, size_wh, model, fix_aspect, fix_principal, sigma, loss=loss, block_free=block_free,
                           block_prior=block_prior, solver=solver)
        n_data = sum(2 * len(v.obj) for v in views)
        prior_scale = float(np.sqrt(np.sum(plain.fun[:n_data] ** 2) / max(1, n_data - len(plain.x))))
    elif not has_prior or prior_scale == 'auto':
        prior_scale = 1.0
    sol, n_cam, weights = _fit(views, size_wh, model, fix_aspect, fix_principal, sigma, loss=loss,
                               block_free=block_free, block_prior=block_prior, fx_prior=fx_prior, pp_prior=pp_prior,
                               dist_prior=dist_prior, solver=solver, prior_scale=prior_scale)
    n_head = sol.n_head
    fx, fy, cx, cy, dist = _unpack(sol.x[:n_cam], model, fix_aspect, fix_principal, size_wh)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    cov, chi2, dof = _covariance(sol, n_cam)
    names = ['fx'] + ([] if fix_aspect else ['fy']) + ([] if fix_principal else ['cx', 'cy']) + \
        ['k1', 'k2', 'p1', 'p2'][:_n_dist(model)]
    std = {n: float(np.sqrt(max(cov[i, i], 0.0))) for i, n in enumerate(names)}
    # observability of the intrinsics: condition number of their correlation matrix (large = parameters trade off against
    # each other, e.g. fx with the camera distance or k1) and of the column-normalised Jacobian
    d = np.sqrt(np.maximum(np.diag(cov)[:n_cam], 1e-300))
    corr = cov[:n_cam, :n_cam] / np.outer(d, d)
    jd = sol.jac.toarray() if hasattr(sol.jac, 'toarray') else np.asarray(sol.jac)
    jd = jd / np.maximum(np.linalg.norm(jd, axis=0), 1e-300)
    observability = dict(corr_cond=float(np.linalg.cond(corr)), jac_cond=float(np.linalg.cond(jd)),
                         fx_rel_std=float(std['fx'] / fx),
                         max_abs_corr_fx=float(np.max(np.abs(corr[0, 1:]))) if n_cam > 1 else 0.0)

    per_view = []
    all_err = []
    kind_err = {'saddle': [], 'marker_corner': []}
    for i, v in enumerate(views):
        o = n_head + 6 * i
        rvec, tvec = sol.x[o:o + 3], sol.x[o + 3:o + 6]
        obj = v.obj
        if block_free:
            xy = _apply_blocks(v.obj[:, :2], _diamond_of(v.obj[:, :2]), sol.block)
            obj = np.column_stack((xy, np.zeros(len(xy))))
        proj = cv2.projectPoints(obj, rvec, tvec, k, dist)[0].reshape(-1, 2)
        err = np.linalg.norm(proj - v.img, axis=1)
        all_err.append(err)
        for kind in kind_err:
            kind_err[kind].append(err[v.kind == kind])
        rot = cv2.Rodrigues(rvec)[0]
        per_view.append(dict(
            view=v.name, n_points=int(len(err)),
            rvec=rvec.tolist(), tvec_mm=tvec.tolist(),
            camera_center_mm=(-rot.T @ tvec).tolist(),
            board_normal_in_camera=rot[:, 2].tolist(),
            tilt_deg=float(np.degrees(np.arccos(abs(rot[2, 2])))),
            distance_mm=float(np.linalg.norm(tvec)),
            rms_px=float(np.sqrt(np.mean(err ** 2))), max_px=float(err.max())))
    e_all = np.concatenate(all_err)
    result = dict(
        model=model, fix_aspect=fix_aspect, fix_principal=fix_principal, n_views=len(views),
        size_wh=list(size_wh),
        K=k.tolist(), distortion=dist.tolist(),
        fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
        parameter_std=std, parameter_names=names, parameter_cov=cov[:n_cam, :n_cam].tolist(), observability=observability, fx_prior=None if fx_prior is None else list(map(float, fx_prior)),
        pp_prior=None if pp_prior is None else list(map(float, pp_prior)),
        prior_scale=float(prior_scale) if has_prior else None,
        dist_prior=None if dist_prior is None else [np.asarray(dist_prior[0], float).tolist(),
                                                    np.broadcast_to(np.asarray(dist_prior[1], float), (_n_dist(model),)).tolist()],
        rms_px=float(np.sqrt(np.mean(e_all ** 2))),
        rms_saddle_px=float(np.sqrt(np.mean(np.concatenate(kind_err['saddle']) ** 2))) if len(np.concatenate(kind_err['saddle'])) else None,
        rms_marker_corner_px=float(np.sqrt(np.mean(np.concatenate(kind_err['marker_corner']) ** 2))) if len(np.concatenate(kind_err['marker_corner'])) else None,
        block_free=bool(block_free),
        block_offsets=None if not block_free else [
            dict(diamond=name, dx_mm=float(b[0]), dy_mm=float(b[1]), dtheta_deg=float(np.degrees(b[2])))
            for name, b in zip(('TR', 'BL', 'BR'), sol.block)],
        weighted_chi2=chi2, dof=dof, weighted_rms=float(np.sqrt(chi2 / max(dof, 1))),
        sigma_px=sigma, loss=loss, per_view=per_view,
        n_points=int(len(e_all)),
        converged=bool(sol.success), status=int(sol.status), nfev=int(sol.nfev), environment=environment_stamp())
    if heldout and len(views) >= 2:
        warm = (dict(fx=fx, fy=fy, cx=cx, cy=cy, dist=dist[:4]),
                [(sol.x[n_head + 6 * i:n_head + 6 * i + 3].copy(), sol.x[n_head + 6 * i + 3:n_head + 6 * i + 6].copy())
                 for i in range(len(views))],
                None if not block_free else sol.block.copy())
        result['heldout'] = _heldout_by_diamond(views, size_wh, model, fix_aspect, fix_principal, sigma, loss,
                                                block_free=block_free, block_prior=block_prior, fx_prior=fx_prior,
                                                pp_prior=pp_prior, dist_prior=dist_prior, solver=solver, warm=warm,
                                                prior_scale=prior_scale)
    return result


def _diamond_of(points_board_mm):
    """Diamond index (0..3) from board coordinates (mm), using the A4 layout."""
    x, y = points_board_mm[:, 0], points_board_mm[:, 1]
    return (x > 105.0).astype(int) + 2 * (y > 148.5).astype(int)


def _heldout_by_diamond(views, size_wh, model, fix_aspect, fix_principal, sigma, loss,
                        block_free=False, block_prior=(3.0, 1.5), fx_prior=None, pp_prior=None, dist_prior=None,
                        solver=None, warm=None, prior_scale=1.0):
    """Leave-one-diamond-out folds. ``warm`` = the full fit (intrinsics, poses, block) as the starting point of every fold."""
    folds = []
    for diamond in range(4):
        sub, held, sub_idx = [], [], []
        for i, v in enumerate(views):
            d = _diamond_of(v.obj[:, :2])
            keep = d != diamond
            out = ~keep
            if keep.sum() >= 8:
                sub.append(_View(v.name, v.obj[keep, :2], v.img[keep], v.kind[keep]))
                sub_idx.append(i)
                held.append((out, v))
            else:
                held.append((None, v))
        if len(sub) < 2 or sum(h[0] is not None and h[0].sum() > 0 for h in held) == 0:
            continue
        init = None if warm is None else (warm[0], [warm[1][i] for i in sub_idx], warm[2])
        try:
            sol, n_cam, _ = _fit(sub, size_wh, model, fix_aspect, fix_principal, sigma, loss=loss, init=init,
                                 block_free=block_free, block_prior=block_prior, fx_prior=fx_prior, pp_prior=pp_prior,
                                 dist_prior=dist_prior, solver=solver, prior_scale=prior_scale)
        except Exception:
            folds.append(dict(diamond=int(diamond), n=0, rms_px=None, fx=None, fy=None, converged=False, nfev=0, failed=True))
            continue
        fx, fy, cx, cy, dist = _unpack(sol.x[:n_cam], model, fix_aspect, fix_principal, size_wh)
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        errs = []
        j = 0
        for out, v in held:
            if out is None:
                continue
            o = sol.n_head + 6 * j
            j += 1
            if out.sum() == 0:
                continue
            obj = v.obj[out]
            if block_free:
                xy = _apply_blocks(obj[:, :2], _diamond_of(obj[:, :2]), sol.block)
                obj = np.column_stack((xy, np.zeros(len(xy))))
            proj = cv2.projectPoints(obj, sol.x[o:o + 3], sol.x[o + 3:o + 6], k, dist)[0].reshape(-1, 2)
            errs.extend(np.linalg.norm(proj - v.img[out], axis=1).tolist())
        if errs:
            folds.append(dict(diamond=int(diamond), n=len(errs), rms_px=float(np.sqrt(np.mean(np.square(errs)))),
                              fx=float(fx), fy=float(fy), converged=bool(sol.success), nfev=int(sol.nfev)))
    good = [f for f in folds if f.get('rms_px') is not None]
    return dict(folds=folds,
                mean_rms_px=float(np.mean([f['rms_px'] for f in good])) if good else None,
                n_folds=len(good), **fold_reliability(folds))


def choose_model(scored, candidates=MODELS, margin=SELECTION_MARGIN):
    """Fixed selection rule on held-out scores ``{model: mean held-out RMS}``.

    Returns dict(selected, threshold, best, best_model, slack, margin_to_flip, fragile). ``selected`` is the first
    model in ``candidates`` order (simplest first) with score <= best * (1 + margin); ties and near-ties therefore
    go to the simpler model. ``slack`` = score / threshold - 1 for every scored model; ``margin_to_flip`` is the
    smallest |slack| among the models that decide the choice (the chosen one and every simpler one), so a value
    below FRAGILE_BAND means a small change in the detections would change the selected model.
    """
    ranked = [m for m in candidates if m in scored]
    best = min(scored[m] for m in ranked)
    threshold = best * (1.0 + margin)
    selected = next(m for m in ranked if scored[m] <= threshold)
    slack = {m: scored[m] / threshold - 1.0 for m in ranked}
    deciding = ranked[:ranked.index(selected) + 1]
    margin_to_flip = min(abs(slack[m]) for m in deciding)
    return dict(selected=selected, threshold=threshold, best=best, best_model=min(ranked, key=lambda m: scored[m]),
                slack=slack, margin_to_flip=margin_to_flip, fragile=bool(margin_to_flip < FRAGILE_BAND))


def fold_reliability(folds, max_dispersion=FOLD_FX_DISPERSION_MAX):
    """Is a set of held-out folds trustworthy for model selection?

    Not when a fold did not converge (its held-out error depends on where the solver stopped) or when the folds
    disagree on fx: relative standard deviation of the fold fx above ``max_dispersion`` (the flat valley of fx, cy,
    k1 and camera distance: the data cannot pin the model down).
    """
    reasons = []
    n_bad = sum(1 for f in folds if not f.get('converged', False))
    if n_bad:
        reasons.append(f'{n_bad} of {len(folds)} folds not converged')
    usable = [f['fx'] for f in folds if f.get('fx') is not None]
    dispersion = None
    if len(usable) >= 2:
        dispersion = float(np.std(usable, ddof=1) / np.mean(usable))
        if dispersion > max_dispersion:
            reasons.append(f'fold fx dispersion {dispersion * 100:.1f}% > {max_dispersion * 100:.0f}%')
    elif not usable:
        reasons.append('no usable fold')
    return dict(folds_converged=n_bad == 0, fx_dispersion=dispersion, reliable=not reasons, unreliable_reasons=reasons)


def intrinsics_prior(fit, fx_rel_sigma=0.01, pp_sigma_px=25.0, dist_sigma=0.05):
    """Prior terms for ``calibrate`` from a pooled fit (same phone, same zoom, same model as the fit to be regularised)."""
    n = _n_dist(fit['model'])
    return dict(fx_prior=(fit['fx'], fx_rel_sigma), pp_prior=(fit['cx'], fit['cy'], pp_sigma_px),
                dist_prior=None if n == 0 else (list(fit['distortion'][:n]), [dist_sigma] * n))


def select_model(observations, size_wh, candidates=MODELS, margin=SELECTION_MARGIN, priors=None, fallback_model=None,
                 max_fold_dispersion=FOLD_FX_DISPERSION_MAX, fragile_fallback=True, **kwargs):
    """Fit every candidate; choose the simplest within ``margin`` of the best held-out RMS (see ``choose_model``).

    The choice is only made when it is reliable: the two models that decide it (the chosen one and the best one) must
    have converged held-out folds whose fx agree within ``max_fold_dispersion``, and (``fragile_fallback``) the decision
    must not hang on a margin below FRAGILE_BAND. Otherwise the models are *indistinguishable* (``status``) and the
    selection falls back to ``fallback_model`` (default pinhole; callers pass radial1 when the pooled fit of the same
    phone and zoom has distortion), see ``resolve_fallback``. Pooled fits pass ``fragile_fallback=False``: there is no
    prior to fall back on, the (reported) rule result stands and ``rule['fragile']`` says how close it was.
    """
    fits = {}
    for model in candidates:
        try:
            fits[model] = calibrate(observations, size_wh, model=model, **kwargs)
        except Exception as exc:  # pragma: no cover - reported to the caller
            fits[model] = dict(model=model, error=f'{type(exc).__name__}: {exc}')
    scored = {m: f['heldout']['mean_rms_px'] for m, f in fits.items()
              if 'heldout' in f and f['heldout']['mean_rms_px'] is not None}
    if not scored:
        return dict(selected=None, fits=fits, reason='no held-out score available')
    rule = choose_model(scored, candidates, margin)
    reliability = {m: fold_reliability(fits[m]['heldout']['folds'], max_fold_dispersion) for m in scored}
    decisive = sorted({rule['selected'], rule['best_model']}, key=list(candidates).index)
    out = dict(selected=rule['selected'], fits=fits, heldout_by_model=scored, margin=margin, rule=rule,
               reliability=reliability, status='distinguishable')
    because = {m: reliability[m]['unreliable_reasons'] for m in decisive if not reliability[m]['reliable']}
    if fragile_fallback and rule['fragile']:
        because['rule'] = [f"decision margin {rule['margin_to_flip'] * 100:.2f}% < {FRAGILE_BAND * 100:.1f}% (numerical noise of the held-out score)"]
    if not because:
        return out
    out.update(status='indistinguishable', rule_choice=rule['selected'], indistinguishable_because=because)
    return resolve_fallback(out, observations, size_wh, fallback_model or FALLBACK_WITHOUT_DISTORTION, priors,
                            max_fold_dispersion=max_fold_dispersion, **kwargs)


def resolve_fallback(selection, observations, size_wh, fallback_model, priors=None,
                     max_fold_dispersion=FOLD_FX_DISPERSION_MAX, **kwargs):
    """Set the model of an indistinguishable ``select_model`` result to ``fallback_model`` (can be applied again with
    another model or other priors: the data-only fits are kept in ``data_only_fits``).

    ``priors`` = {model: dict(fx_prior, pp_prior, dist_prior)} (``intrinsics_prior`` of the pooled fit of that model,
    ideally without the group itself); the fallback model is then refitted with that prior and scored again.
    """
    sel = dict(selection)
    fits = dict(sel['fits'])
    originals = dict(sel.get('data_only_fits', {}))
    for model, fit in originals.items():
        if fit is not None:
            fits[model] = fit
    originals = {}
    prior = (priors or {}).get(fallback_model)
    if prior:
        originals[fallback_model] = fits.get(fallback_model)
        fit = calibrate(observations, size_wh, model=fallback_model, **{**kwargs, **prior})
        fit['prior_regularised'] = True
        fits[fallback_model] = fit
    elif fallback_model not in fits or 'error' in fits[fallback_model]:
        fits[fallback_model] = calibrate(observations, size_wh, model=fallback_model, **kwargs)
    sel.update(fits=fits, selected=fallback_model, fallback_model=fallback_model, data_only_fits=originals,
               fallback_prior_used=bool(prior),
               fallback_reliability=fold_reliability((fits[fallback_model].get('heldout') or {}).get('folds', []),
                                                     max_fold_dispersion))
    return sel


def fit_poses_fixed_intrinsics(observations, size_wh, k, dist, block=None, sigma=None, loss='soft_l1'):
    """Per-view board pose (6-DoF) with the intrinsics held fixed.

    ``k`` is the 3x3 matrix, ``dist`` the OpenCV distortion vector, ``block`` the (3, 3) in-plane block offsets of a
    block-free calibration (None = rigid board). Same weighting and robust loss as the joint calibration. Returns one
    dict per observation with rvec, tvec_mm, rms_px, the pose covariance (6x6; rotation vector in rad, translation in
    mm; Gauss-Newton with the residual scale) and the camera centre in the board frame (z = height above the board).
    """
    sigma = sigma or DEFAULT_SIGMA_PX
    k = np.asarray(k, float)
    dist = np.asarray(dist, float)
    out = []
    for view in views_from_observations(observations):
        obj = view.obj
        if block is not None:
            xy = _apply_blocks(obj[:, :2], _diamond_of(obj[:, :2]), np.asarray(block, float))
            obj = np.column_stack((xy, np.zeros(len(xy))))
        weight = np.where(view.kind == 'saddle', 1.0 / sigma['saddle'], 1.0 / sigma['marker_corner'])
        ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), view.img.astype(np.float64), k, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            raise RuntimeError(f'PnP failed for {view.name}')

        def residual(x, obj=obj, view=view, weight=weight):
            proj = cv2.projectPoints(obj, x[:3], x[3:], k, dist)[0].reshape(-1, 2)
            return ((proj - view.img) * weight[:, None]).ravel()

        sol = least_squares(residual, np.concatenate([rvec.ravel(), tvec.ravel()]), loss=loss, f_scale=3.0, x_scale='jac',
                            method='trf', **SOLVER)
        jtj = sol.jac.T @ sol.jac
        dof = max(1, len(sol.fun) - 6)
        cov = np.linalg.inv(jtj) * (float(np.sum(sol.fun ** 2)) / dof)
        rot = cv2.Rodrigues(sol.x[:3])[0]
        centre = -rot.T @ sol.x[3:]
        proj = cv2.projectPoints(obj, sol.x[:3], sol.x[3:], k, dist)[0].reshape(-1, 2)
        err = np.linalg.norm(proj - view.img, axis=1)
        # distance of the camera centre from the board plane (z = 0 of the board frame) and its standard deviation from
        # the pose covariance; the board z axis points away from the camera, so the centre has z < 0 (camera_center_mm keeps the sign)
        grad = np.zeros(6)
        for i in range(6):
            step = 1e-6
            xp = sol.x.copy()
            xp[i] += step
            xm = sol.x.copy()
            xm[i] -= step
            cp = -cv2.Rodrigues(xp[:3])[0].T @ xp[3:]
            cm = -cv2.Rodrigues(xm[:3])[0].T @ xm[3:]
            grad[i] = (abs(cp[2]) - abs(cm[2])) / (2 * step)
        out.append(dict(view=view.name, rvec=sol.x[:3].tolist(), tvec_mm=sol.x[3:].tolist(), n_points=int(len(err)),
                        rms_px=float(np.sqrt(np.mean(err ** 2))), max_px=float(err.max()),
                        pose_cov=cov.tolist(), camera_center_mm=centre.tolist(),
                        camera_height_mm=float(abs(centre[2])), camera_height_std_mm=float(np.sqrt(max(grad @ cov @ grad, 0.0))),
                        distance_mm=float(np.linalg.norm(sol.x[3:])), converged=bool(sol.success), nfev=int(sol.nfev)))
    return out
