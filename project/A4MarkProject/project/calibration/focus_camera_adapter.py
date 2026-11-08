"""Resolve A4 corner gauges against multiview poses, then adapt to frozen FOCUS."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math

import cv2
import numpy as np

from calibration.contracts import REQUIRED_VIEWS
from scale.metric_transform import write_strict_json

D = np.diag([-1., -1., 1.])


def _require(condition, code, message):
    if not condition:
        raise ValueError(code + ': ' + message)


def _rotation(value):
    R = np.asarray(value, dtype=float)
    _require(R.shape == (3, 3) and np.isfinite(R).all(), 'INVALID_CAMERA_CONVENTION', 'finite 3x3 rotation required')
    _require(np.linalg.det(R) > 0, 'REFLECTION_DETECTED', 'camera rotation is reflected')
    _require(np.allclose(R.T@R, np.eye(3), atol=1e-6, rtol=0), 'INVALID_CAMERA_CONVENTION', 'rotation is not orthonormal')
    return R


def _vector(value):
    t = np.asarray(value, dtype=float)
    _require(t.shape == (3,) and np.isfinite(t).all(), 'INVALID_CAMERA_CONVENTION', 'finite three-vector required')
    return t


def _angle(A, B):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(A@B.T)-1)/2, -1, 1))))


def _rectangle(size):
    w, h = size
    _require(sorted(size) == [210., 297.], 'INVALID_UNIT', 'A4 dimensions must be 210x297 mm')
    return np.array([[0.,0.,0.],[w,0.,0.],[w,h,0.],[0.,h,0.]])


def _candidates(pose, canonical):
    local = _rectangle(pose['a4_size_mm'])
    R, t = _rotation(pose['R']), _vector(pose['T'])
    _require(pose.get('translation_unit') == 'mm' and pose.get('camera_center_unit') == 'mm',
             'INVALID_UNIT', 'Phase4 pose must declare mm')
    _require(np.allclose(-R.T@t, _vector(pose['camera_center']), rtol=0, atol=1e-4),
             'INVALID_CAMERA_CONVENTION', 'pose centre disagrees with extrinsics')
    choices = []
    for shift in range(4):
        assigned = np.roll(canonical, -shift, axis=0)
        Q = np.eye(3)
        Q[:2,:2] = np.column_stack((local[1,:2], local[3,:2])) @ np.linalg.inv(
            np.column_stack((assigned[1,:2]-assigned[0,:2], assigned[3,:2]-assigned[0,:2])))
        if not np.allclose(Q.T@Q, np.eye(3), rtol=0, atol=1e-9):
            continue
        b = -Q @ assigned[0]
        Rc, tc = R@Q, R@b+t
        choices.append({'R': Rc, 'T': tc, 'C': -Rc.T@tc, 'Q': Q, 'b': b,
                        'physical_corner_ids': np.roll(np.arange(4), -shift).tolist()})
    return choices


def adapt_metric_cameras(metric, reference_cameras=None):
    """Require independent multiview camera evidence to resolve each A4 gauge.

    Reference poses use COLMAP/CV column world-to-camera in any one common
    scale. Only the A4 poses supply absolute length. Anchor top corner zero
    defines the shared gauge. No manual scale, rotation or corner ID is used.
    """
    _require(isinstance(metric, dict) and metric.get('schema_version') == 'camera-metric-1'
             and metric.get('status') == 'SUCCESS' and metric.get('error') is None,
             'CAMERA_ADAPTER_UNSUPPORTED', 'successful Phase4 artifact required')
    _require(metric.get('image_frame') == 'exif_transposed', 'VIEW_CAMERA_MISMATCH', 'image orientation frame missing')
    _require(set(metric['views']) == set(REQUIRED_VIEWS), 'VIEW_CAMERA_MISMATCH', 'exactly top/medial/lateral required')
    ref = reference_cameras if reference_cameras is not None else metric.get('colmap')
    _require(isinstance(ref, dict) and ref.get('status') == 'SUCCESS' and ref.get('provenance') == 'colmap',
             'METRIC_FRAME_RELATION_UNPROVEN', 'independent registered multiview poses required')
    canonical = _rectangle(metric['views']['top']['pose']['a4_size_mm'])
    choices, refs, inputs, identifiers = {}, {}, {}, set()
    for view in REQUIRED_VIEWS:
        source = metric['views'][view]
        name = Path(source['source_path']).name
        _require(name == view+'.jpg' and source.get('image_frame') == 'exif_transposed',
                 'VIEW_CAMERA_MISMATCH', 'source path/view/orientation mismatch')
        _require(source.get('status') == 'SUCCESS' and source.get('error') is None
                 and source['pose'].get('status') == 'SUCCESS', 'CAMERA_ADAPTER_UNSUPPORTED', 'failed view or pose')
        width, height = source['detection']['image_size_wh']
        K = np.asarray(source['intrinsics'], dtype=float)
        _require(K.shape == (3,3) and np.isfinite(K).all() and min(width,height) > 0
                 and np.allclose(K[2], [0,0,1], rtol=0, atol=1e-12)
                 and abs(K[0,1])+abs(K[1,0]) < 1e-12 and K[0,0] > 0,
                 'CAMERA_MODEL_UNSUPPORTED', 'invalid pinhole intrinsics')
        _require(np.isclose(K[0,0],K[1,1],rtol=0,atol=1e-9)
                 and np.allclose(K[:2,2],[width/2,height/2],rtol=0,atol=1e-9),
                 'CAMERA_MODEL_UNSUPPORTED', 'FOCUS requires square focal and centred principal point')
        distortion = source.get('distortion')
        _require(distortion is not None and np.isfinite(distortion).all()
                 and np.all(np.asarray(distortion) == 0), 'CAMERA_MODEL_UNSUPPORTED',
                 'explicit zero distortion required; unmeasured/nonzero distortion is not lossless')
        r = ref.get('images',{}).get(name)
        _require(isinstance(r,dict) and r.get('status') == 'SUCCESS'
                 and r.get('image_frame') == 'exif_transposed' and r.get('image_size_wh') == [width,height],
                 'VIEW_CAMERA_MISMATCH', 'registered camera for identical image and dimensions required')
        identifier = r.get('image_id')
        _require(type(identifier) is int and identifier > 0 and identifier not in identifiers,
                 'VIEW_CAMERA_MISMATCH', 'unique positive image ID required')
        identifiers.add(identifier)
        Rr, tr = _rotation(r['R']), _vector(r['T'])
        Cr = -Rr.T@tr
        _require(np.allclose(Cr,_vector(r['camera_center']),rtol=0,atol=1e-6),
                 'CAMERA_ALIGNMENT_INCONSISTENT', 'reference centre/extrinsic inconsistency')
        refs[view] = (Rr,Cr)
        choices[view] = _candidates(source['pose'],canonical)
        inputs[view] = (source,K,width,height,identifier)
    anchor = next(c for c in choices['top'] if c['physical_corner_ids'] == [0,1,2,3])
    A = anchor['R'].T @ refs['top'][0]
    selected, residuals = {'top':anchor}, {'top':0.}
    for view in REQUIRED_VIEWS:
        ranked = sorted((_angle(c['R'].T@refs[view][0],A), index)
                        for index,c in enumerate(choices[view]))
        _require(ranked[0][0] <= 1., 'CAMERA_ALIGNMENT_INCONSISTENT', 'relative camera orientation disagreement >1 degree')
        _require(len(ranked)==1 or ranked[1][0]-ranked[0][0] >= 1.,
                 'METRIC_FRAME_RELATION_UNPROVEN', 'corner assignment is ambiguous')
        selected[view] = choices[view][ranked[0][1]]
        residuals[view] = ranked[0][0]
    source_centres = np.array([A@refs[v][1] for v in REQUIRED_VIEWS])
    target_centres = np.array([selected[v]['C'] for v in REQUIRED_VIEWS])
    X = source_centres-source_centres.mean(0)
    Y = target_centres-target_centres.mean(0)
    singular = np.linalg.svd(X,compute_uv=False)
    _require(singular[0] > 1e-9 and singular[1]/singular[0] > 1e-3
             and np.linalg.norm(Y,axis=1).max() > 1., 'CAMERA_ALIGNMENT_DEGENERATE', 'insufficient noncollinear camera baseline')
    scale = float(np.sum(X*Y)/np.sum(X*X))
    _require(scale>0, 'CAMERA_ALIGNMENT_INCONSISTENT', 'nonpositive reference-to-A4 scale')
    translation = target_centres.mean(0)-scale*source_centres.mean(0)
    errors = np.linalg.norm(scale*source_centres+translation-target_centres,axis=1)
    _require(errors.max() <= 3., 'CAMERA_ALIGNMENT_INCONSISTENT', 'camera centre residual >3 mm')
    result = {'schema_version':'focus-metric-camera-1', 'status':'SUCCESS', 'error':None,
        'confidence':min(float(metric['confidence']),float(np.exp(-errors.max()/3))),
        'world_frame':'a4_anchor_top', 'unit':'m', 'source_unit':'mm', 'camera_unit_conversion':.001,
        'world_corners_mm':canonical.tolist(), 'views':{},
        'alignment':{'method':'cyclic_A4_correspondence_against_registered_camera_geometry',
            'camera_center_rms_mm':float(np.sqrt(np.mean(errors**2))),
            'rotation_residual_deg':residuals, 'per_view_center_error_mm':dict(zip(REQUIRED_VIEWS,errors.tolist())),
            'reference_to_a4_scale':scale, 'reference_to_a4_rotation':A.tolist(),
            'reference_to_a4_translation_mm':translation.tolist(), 'reference_singular_values':singular.tolist(),
            'condition_ratio':float(singular[1]/singular[0]), 'max_rotation_error_deg':1., 'max_center_error_mm':3.}}
    for view in REQUIRED_VIEWS:
        source,K,width,height,identifier = inputs[view]
        chosen = selected[view]
        R,t = chosen['R'],chosen['T']
        stored_R,stored_t = D@R,D@t/1000
        local = canonical@chosen['Q'].T+chosen['b']
        original = cv2.projectPoints(local,cv2.Rodrigues(np.asarray(source['pose']['R']))[0],
                                     np.asarray(source['pose']['T']),K,None)[0].reshape(-1,2)
        xyz = canonical/1000@stored_R.T+stored_t
        _require(np.all(xyz[:,2] > 0), 'INVALID_CAMERA_CONVENTION', 'A4 behind camera')
        projected = K[:2,2]-K[0,0]*xyz[:,:2]/xyz[:,2:3]
        projection_error = float(np.max(np.abs(original-projected)))
        _require(projection_error < 1e-8, 'PROJECTION_EQUIVALENCE_FAILED', 'camera adapter changed source pixels')
        result['views'][view] = {'width':width,'height':height,'f':float(K[0,0]),'cx':width/2,'cy':height/2,'k':0.,
            'R':stored_R.tolist(),'T':stored_t.tolist(),'C':(chosen['C']/1000).tolist(),
            'image_id':identifier,'pth':view+'.jpg','view':view,'source_path':source['source_path'],
            'source_corner_ids':chosen['physical_corner_ids'],'R_cv':R.tolist(),'T_mm':t.tolist(),
            'projection_max_error_px':projection_error}
    return result


def write_focus_cameras(adapted, directory):
    _require(adapted.get('status')=='SUCCESS', 'CAMERA_ADAPTER_UNSUPPORTED', 'cannot write failed cameras')
    directory = Path(directory)
    images = []
    for view, camera in adapted['views'].items():
        write_strict_json(directory/view/'colmap.json',camera)
        images.append(deepcopy(camera))
    first = next(iter(adapted['views'].values()))
    root = {'camera':{k:first[k] for k in ('width','height','f','cx','cy','k')},
            'images':images,'world_frame':adapted['world_frame'],'unit':adapted['unit'],
            'per_view_intrinsics_authoritative':True}
    write_strict_json(directory/'colmap.json',root)
    return root
