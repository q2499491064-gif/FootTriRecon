"""Turn the new-board B1 detections + B2 joint calibration of one photo group into the structure the existing
marked-A4 chain reads (``calibration_hypotheses.json`` of ``scripts/calibrate_marked_a4.py``).

Everything downstream of the calibration stage (rectification to the FOCUS frame, FOCUS-O, contact, FIND refit, QC)
only needs, per view, the board -> camera pose and the shared intrinsics, plus the measured board points for the
board-reprojection check. The board frame of the new board is the one of the old chain (x right, y down, +z into the
paper, millimetres, A4 centre at (105, 148.5)), so ``diag(1, -1, -1)`` and the 297 mm normalisation keep their meaning.

Two calibration sources (decision-thread ruling for C5):
  * ``build_pooled_legacy_calibration``  intrinsics pooled over all groups of the same phone and digital zoom (B2
    ``pooled.json``), per-view extrinsics re-estimated with the intrinsics held fixed  -> ``selected_model = 'pooled'``
  * ``build_legacy_calibration``         the group's own B2 joint calibration           -> ``selected_model = 'group'``
Both put the other one into ``models`` so that the sensitivity stage can compare them.

Portrait photos: B2 calibrates one *landscape* sensor camera; a portrait image is the landscape frame rotated by a
quarter turn (hypothesis ``cw`` / ``ccw``). ``load_landscape_image`` undoes that rotation so every later step sees the
calibrated landscape frame.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np

VIEWS = ('top', 'medial', 'lateral')
PAGE_CENTRE_MM = (105.0, 148.5)


def landscape_rotation_k(hypothesis):
    """``np.rot90`` turns that bring a stored portrait image back to the landscape sensor frame."""
    if hypothesis not in ('cw', 'ccw'):
        raise ValueError(f'unknown portrait hypothesis {hypothesis!r}')
    return 1 if hypothesis == 'cw' else 3


def load_landscape_image(path, hypothesis=None):
    """BGR image in the landscape sensor frame (a portrait file is rotated back by the B2 hypothesis)."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'cannot decode {path}')
    if image.shape[1] < image.shape[0]:
        if hypothesis is None:
            raise ValueError(f'{path} is portrait but the calibration has no portrait hypothesis')
        image = np.rot90(image, landscape_rotation_k(hypothesis)).copy()
    return image


def _to_landscape_points(points_px, size_wh_portrait, hypothesis):
    """Same mapping as ``calibrate_new_board_batch.to_landscape`` for a (n, 2) array."""
    w_p, h_p = size_wh_portrait
    w_l, h_l = h_p, w_p
    u, v = points_px[:, 0], points_px[:, 1]
    if hypothesis == 'cw':
        return np.column_stack((v, h_l - 1 - u))
    return np.column_stack((w_l - 1 - v, u))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _corrected_board_points(board_xy, fit):
    """Board points with the per-diamond rigid offsets of a block-free fit applied (none for the rigid model)."""
    if not fit.get('block_free') or not fit.get('block_offsets'):
        return board_xy
    from reconstruction.marked_a4_v2.calibrate import _apply_blocks, _diamond_of
    block = np.array([[b['dx_mm'], b['dy_mm'], np.radians(b['dtheta_deg'])] for b in fit['block_offsets']])
    return _apply_blocks(board_xy, _diamond_of(board_xy), block)


def _pose_record(rvec, tvec):
    rotation = cv2.Rodrigues(np.asarray(rvec, float))[0]
    t = np.asarray(tvec, float)
    return dict(rvec=list(map(float, rvec)), t_mm=t.tolist(), R=rotation.tolist(),
                camera_center_mm=(-rotation.T @ t).tolist())


def _model_record(fit, view_order):
    poses = {p['view']: p for p in fit['per_view']}
    if set(poses) != set(view_order):
        raise ValueError(f'fit has views {sorted(poses)}, expected {sorted(view_order)}')
    return dict(K=fit['K'], distortion=list(fit['distortion']), rms_px=fit['rms_px'],
                per_view=[_pose_record(poses[v]['rvec'], poses[v]['tvec_mm']) for v in view_order],
                per_view_rms_px=[poses[v]['rms_px'] for v in view_order],
                heldout_mean_rms_px=(fit.get('heldout') or {}).get('mean_rms_px'),
                heldout_corner_folds=[], distortion_model=fit['model'], block_free=bool(fit.get('block_free')),
                intrinsics_source='joint multi-view calibration of the new board (B2), this group only',
                shared_intrinsics_hypothesis=True)


def _observations(detections, source_dir, size_wh, hypothesis, fit_for_blocks, view_order):
    observations = {}
    for view in view_order:
        record = detections[view]
        if record.get('status') != 'ok':
            raise ValueError(f'{view}: B1 detection failed ({record.get("reason")})')
        path = Path(source_dir) / f'{view}.jpg'
        digest = sha256_file(path)
        if record.get('image_sha256') and record['image_sha256'] != digest:
            raise ValueError(f'{view}: detection was made on a different file than {path}')
        board = np.array([p['board_mm'] for p in record['points']], float)
        pixels = np.array([p['image_px'] for p in record['points']], float)
        if tuple(record['image_size_wh']) != tuple(size_wh):
            if hypothesis is None or tuple(record['image_size_wh'][::-1]) != tuple(size_wh):
                raise ValueError(f'{view}: image size {record["image_size_wh"]} does not match the calibration {size_wh}')
            pixels = _to_landscape_points(pixels, record['image_size_wh'], hypothesis)
        board = _corrected_board_points(board, fit_for_blocks)
        observations[view] = dict(
            image_path=str(path), image_sha256=digest, image_size_wh=list(size_wh),
            object_points_mm=np.column_stack((board, np.zeros(len(board)))).tolist(), image_points_px=pixels.tolist(),
            labels=[p['label'] for p in record['points']], stored_orientation=record.get('capture_orientation'))
    return observations


def estimate_pose_fixed_intrinsics(K, distortion, object_points_mm, image_points_px, f_scale=3.0):
    """Board -> camera pose of one view with the intrinsics held fixed (planar IPPE start, then robust soft-L1 refine).

    Returns (rvec, tvec_mm, rms_px over all points).
    """
    from scipy.optimize import least_squares
    obj = np.asarray(object_points_mm, np.float64).reshape(-1, 3)
    img = np.asarray(image_points_px, np.float64).reshape(-1, 2)
    k, d = np.asarray(K, np.float64), np.asarray(distortion, np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, k, d, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError('planar pose initialisation failed')

    def residual(x):
        return (cv2.projectPoints(obj, x[:3], x[3:], k, d)[0].reshape(-1, 2) - img).ravel()

    solution = least_squares(residual, np.concatenate([rvec.ravel(), tvec.ravel()]), loss='soft_l1', f_scale=f_scale,
                             x_scale='jac', method='trf', max_nfev=200, xtol=1e-12, ftol=1e-12)
    errors = np.linalg.norm(residual(solution.x).reshape(-1, 2), axis=1)
    return solution.x[:3], solution.x[3:], float(np.sqrt(np.mean(errors ** 2)))


def build_legacy_calibration(b2_entry, detections, source_dir, view_order=VIEWS):
    """``calibration_hypotheses.json`` content for one group from its own B2 calibration (``selected_model='group'``).

    b2_entry   : one value of B2's ``groups.json`` (``selection.fits`` holds the model fits, ``selected`` the choice)
    detections : {view: B1 detection record} (``points`` with ``board_mm`` / ``image_px``)
    source_dir : folder with ``<view>.jpg`` (hashes are taken from the files; B1's hash must agree)
    """
    selected = b2_entry.get('selected')
    if not selected:
        raise ValueError('B2 found no usable model for this group')
    hypothesis = b2_entry.get('portrait_hypothesis')
    fits = b2_entry['selection']['fits']
    size_wh = tuple(b2_entry['size_wh'])
    observations = _observations(detections, source_dir, size_wh, hypothesis, fits[selected], view_order)
    models = {name: _model_record(fit, view_order) for name, fit in fits.items() if fit and 'error' not in fit}
    models['group'] = models[selected]
    return dict(board='marked_a4_v2 (10 mm chess squares, 30 mm diamonds)', page_centre_mm=list(PAGE_CENTRE_MM),
                observations=observations, models=models, selected_model='group', group_selected_model=selected,
                portrait_hypothesis=hypothesis, status='B2_PER_GROUP_CALIBRATION',
                metric_accuracy='UNKNOWN', shared_intrinsics_authorization='PER_GROUP_B2_SELECTION')


def build_pooled_legacy_calibration(pooled_fit, b2_entry, detections, source_dir, view_order=VIEWS):
    """Same structure with the pooled (same phone, same digital zoom) intrinsics and per-view poses re-estimated.

    pooled_fit : the ``fit`` entry of B2's ``pooled.json`` for the group's zoom class (fx, fy, cx, cy, distortion, model)
    b2_entry   : the group's own B2 entry (portrait hypothesis, image size, own fit for the side-by-side comparison)
    The group's own calibration stays in ``models['group']`` for the sensitivity stage; ``selected_model`` is ``'pooled'``.
    """
    hypothesis = b2_entry.get('portrait_hypothesis')
    size_wh = tuple(b2_entry['size_wh'])
    observations = _observations(detections, source_dir, size_wh, hypothesis, pooled_fit, view_order)
    k = [[pooled_fit['fx'], 0.0, pooled_fit['cx']], [0.0, pooled_fit['fy'], pooled_fit['cy']], [0.0, 0.0, 1.0]]
    distortion = (list(pooled_fit['distortion']) + [0.0] * 5)[:5]
    per_view, rms = [], []
    for view in view_order:
        rvec, tvec, view_rms = estimate_pose_fixed_intrinsics(k, distortion, observations[view]['object_points_mm'],
                                                              observations[view]['image_points_px'])
        per_view.append(_pose_record(rvec, tvec))
        rms.append(view_rms)
    pooled = dict(K=k, distortion=distortion, rms_px=float(np.sqrt(np.mean(np.square(rms)))), per_view=per_view,
                  per_view_rms_px=rms, heldout_mean_rms_px=pooled_fit.get('heldout_rms_px'),
                  heldout_corner_folds=[], distortion_model=pooled_fit['model'],
                  block_free=bool(pooled_fit.get('block_free')),
                  intrinsics_source='pooled B2 calibration (same phone, same digital zoom); extrinsics re-estimated per view',
                  shared_intrinsics_hypothesis=True)
    models = {'pooled': pooled}
    if b2_entry.get('selected'):
        models['group'] = _model_record(b2_entry['selection']['fits'][b2_entry['selected']], view_order)
    return dict(board='marked_a4_v2 (10 mm chess squares, 30 mm diamonds)', page_centre_mm=list(PAGE_CENTRE_MM),
                observations=observations, models=models, selected_model='pooled', portrait_hypothesis=hypothesis,
                status='B2_POOLED_INTRINSICS', metric_accuracy='UNKNOWN',
                shared_intrinsics_authorization='POOLED_SAME_PHONE_SAME_ZOOM')


def build_locked_legacy_calibration(locked_intrinsics, extrinsics_entry, detections, source_dir, group_fit=None,
                                    selected='pooled', view_order=VIEWS):
    """Legacy calibration structure from the locked B1/B2 release (``derived/b1_b2_locked/rigid``).

    locked_intrinsics : ``locked_intrinsics.json[zoom]`` (pooled K, k1 k2 p1 p2, model, hold-out errors)
    extrinsics_entry  : ``locked_extrinsics.json[group]`` (per-view rvec, tvec_mm under the fixed pooled intrinsics)
    detections        : {view: locked B1 detection record}
    group_fit         : optional own-calibration fit of the group (``groups.json[group].selected_fit_full``), kept for the
                        side-by-side comparison; with ``selected='group'`` it is the calibration the chain uses
    """
    hypothesis = extrinsics_entry.get('portrait_hypothesis')
    size_wh = tuple(locked_intrinsics['size_wh'])
    poses = {v['view']: v for v in extrinsics_entry['views']}
    if set(poses) != set(view_order):
        raise ValueError(f'locked extrinsics have views {sorted(poses)}, expected {sorted(view_order)}')
    observations = _observations(detections, source_dir, size_wh, hypothesis, {}, view_order)
    rms = [poses[v]['rms_px'] for v in view_order]
    model_name = locked_intrinsics['model']
    heldout = (locked_intrinsics.get('heldout_by_model') or {}).get(model_name)
    pooled = dict(K=locked_intrinsics['K'], distortion=(list(locked_intrinsics['distortion_k1_k2_p1_p2']) + [0.0] * 5)[:5],
                  rms_px=float(np.sqrt(np.mean(np.square(rms)))),
                  per_view=[_pose_record(poses[v]['rvec'], poses[v]['tvec_mm']) for v in view_order], per_view_rms_px=rms,
                  heldout_mean_rms_px=heldout, heldout_corner_folds=[], distortion_model=model_name, block_free=False,
                  intrinsics_source='locked pooled B2 calibration (same phone, same digital zoom), extrinsics re-estimated per view',
                  shared_intrinsics_hypothesis=True,
                  camera_height_mm={v: poses[v]['camera_height_mm'] for v in view_order},
                  camera_height_total_std_mm={v: poses[v].get('camera_height_total_std_mm') for v in view_order})
    models = {'pooled': pooled}
    if group_fit is not None:
        models['group'] = _model_record(group_fit, view_order)
    if selected not in models:
        raise ValueError(f'calibration {selected!r} is not available')
    return dict(board='marked_a4_v2 locked (10 mm chess squares, 30 mm diamonds, nominal 150 x 237 mm layout)',
                page_centre_mm=list(PAGE_CENTRE_MM), observations=observations, models=models, selected_model=selected,
                portrait_hypothesis=hypothesis,
                orientation_ambiguous_views=[v for v in view_order if poses[v].get('orientation_ambiguous')],
                status='B2_LOCKED', metric_accuracy='UNKNOWN',
                shared_intrinsics_authorization='POOLED_SAME_PHONE_SAME_ZOOM' if selected == 'pooled' else 'GROUP_OWN_FIT')
