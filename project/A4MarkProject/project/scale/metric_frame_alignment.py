"""Route A: solve a rigid frame relation with scale fixed by declared SI units.

This is not an arbitrary-unit similarity fitter. Absolute scale must already
be carried by A4-derived injected cameras. Wrong-scale evidence is rejected.
"""
import numpy as np
from pathlib import Path
from calibration.focus_camera_adapter import D, _require, _rotation, _vector
from scale.metric_transform import MetricTransform


def solve_camera_frame(source, target, *, source_frame, target_frame, source_unit, target_unit):
    _require(source_unit=='m' and target_unit=='mm', 'INVALID_UNIT', 'Route A requires proven metre cameras to millimetres')
    _require(set(source)==set(target) and len(source)>=3, 'VIEW_CAMERA_MISMATCH', 'at least three paired cameras required')
    names=sorted(source)
    X=np.array([_vector(source[n]['C']) for n in names])
    Y=np.array([_vector(target[n]['C']) for n in names])
    orientations=[_rotation(target[n]['R']).T@_rotation(source[n]['R']) for n in names]
    R=orientations[0]
    rotation_errors=[float(np.rad2deg(np.arccos(np.clip((np.trace(A@R.T)-1)/2,-1,1)))) for A in orientations]
    _require(max(rotation_errors)<1e-4, 'CAMERA_ALIGNMENT_INCONSISTENT', 'cameras disagree on world rotation')
    singular=np.linalg.svd(X-X.mean(0),compute_uv=False)
    _require(singular[0]>.001 and singular[1]/singular[0]>1e-3,
             'CAMERA_ALIGNMENT_DEGENERATE', 'noncollinear metric baseline >1 mm required')
    differences=Y-1000*(X@R.T)
    t=differences.mean(0)
    errors=np.linalg.norm(differences-t,axis=1)
    _require(errors.max()<1e-3, 'CAMERA_ALIGNMENT_INCONSISTENT', 'not the verified exact unit/rigid frame relation')
    return MetricTransform(source_frame,target_frame,1000.,R,t,'m','mm',
        'ROUTE_A_METRIC_CAMERA_INJECTION',
        {'scale_origin':'A4-derived metric cameras; exact SI m to mm conversion',
         'rotation_origin':'paired camera orientations','translation_origin':'paired camera centres',
         'scale_fitted':False},
        residuals={'camera_center_rms_mm':float(np.sqrt(np.mean(errors**2))),
                   'per_view_center_error_mm':dict(zip(names,errors.tolist())),
                   'rotation_residual_deg':dict(zip(names,rotation_errors)),
                   'singular_values_m':singular.tolist(),'condition_ratio':float(singular[1]/singular[0])})


def solve_metric_frame(focus, adapted):
    """Match persisted FOCUS cameras to the camera injection artifact exactly."""
    _require(focus.get('unit')=='m', 'DOUBLE_SCALE_DETECTED', 'source must not already have been converted')
    _require(adapted.get('schema_version')=='focus-metric-camera-1' and adapted.get('status')=='SUCCESS'
             and adapted.get('unit')=='m' and 'alignment' in adapted,
             'METRIC_FRAME_RELATION_UNPROVEN', 'validated adapter evidence required')
    _require(focus.get('world_frame')==adapted.get('world_frame'), 'FRAME_CONVENTION_MISMATCH', 'injected world differs')
    source,target={},{}
    _require(set(focus['views'])==set(adapted['views']), 'VIEW_CAMERA_MISMATCH', 'camera view sets differ')
    for name,camera in focus['views'].items():
        expected=adapted['views'][name]
        _require(type(camera.get('image_id')) is int and camera['image_id']==expected['image_id']
                 and camera.get('pth')==expected['pth'] and camera.get('view')==expected['view']
                 and bool(camera.get('source_path'))
                 and Path(camera['source_path']).resolve()==Path(expected['source_path']).resolve(),
                 'VIEW_CAMERA_MISMATCH','injected image ID, filename, view or source path differs')
        for field in ('width','height','f','cx','cy','k'):
            _require(camera[field]==expected[field], 'PROJECTION_EQUIVALENCE_FAILED', 'injected intrinsics differ')
        R=_rotation(camera['R']); T=_vector(camera['T']); C=_vector(camera['C'])
        _require(np.allclose(-R.T@T,C,atol=1e-6,rtol=0), 'INVALID_CAMERA_CONVENTION', 'source centre mismatch')
        source[name]={'R':D@R,'C':C}
        target[name]={'R':D@_rotation(expected['R']),'C':1000*_vector(expected['C'])}
    result=solve_camera_frame(source,target,source_frame=focus['world_frame'],
                              target_frame=adapted['world_frame'],source_unit='m',target_unit='mm')
    _require(np.allclose(result.rotation_3x3,np.eye(3),atol=1e-8,rtol=0)
             and np.linalg.norm(result.translation)<1e-3,
             'METRIC_CAMERA_MESH_MISMATCH','Route A artifact must retain the injected frame')
    return result
