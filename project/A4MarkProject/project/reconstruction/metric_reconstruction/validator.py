"""Independent numeric validation of metric geometry and camera projections."""
import hashlib
from pathlib import Path
import numpy as np
from calibration.focus_camera_adapter import _require, _rotation, _vector
from reconstruction.focus_find.validator import validate_mesh
from scale.metric_transform import MetricTransform, read_strict_json


def topology_hash(faces):
    return hashlib.sha256(np.asarray(faces,dtype='<i8').tobytes()).hexdigest()


def project(points,camera):
    xyz=np.asarray(points,dtype=float)@_rotation(camera['R']).T+_vector(camera['T'])
    _require(np.all(xyz[:,2]>1e-12),'PROJECTION_INVARIANCE_FAILED','points behind or at camera')
    return np.array([camera['cx'],camera['cy']])-camera['f']*xyz[:,:2]/xyz[:,2:3]


def validate_metric_result(source_vertices,source_faces,result):
    transform=MetricTransform(**result['transform'].as_dict())
    metadata=result['metadata'];source=result['source_cameras'];target=result['cameras']
    _require(metadata['unit']=='mm' and target['unit']=='mm' and source['unit']=='m'
             and transform.source_unit=='m' and transform.target_unit=='mm',
             'INVALID_UNIT','source m and canonical mm required')
    _require(metadata['world_frame']==target['world_frame']==transform.target_frame
             and metadata['source_frame']==source['world_frame']==transform.source_frame,
             'FRAME_CONVENTION_MISMATCH','mesh/camera/transform frame identifiers differ')
    chain=metadata['scale_provenance_chain']
    _require(len(chain)==1 and chain[0]['source_unit']=='m' and chain[0]['target_unit']=='mm'
             and chain[0]['factor']==1000. and transform.scale==1000.,
             'DOUBLE_SCALE_DETECTED','exactly one explicit SI conversion required')
    vertices=np.asarray(result['vertices'],dtype=float); faces=np.asarray(result['faces'])
    _require(vertices.shape==np.asarray(source_vertices).shape and np.array_equal(source_faces,faces),
             'TOPOLOGY_CHANGED','canonical vertices/faces must retain indexing')
    geometry=validate_mesh(vertices,faces,max_abs_coordinate=100000.)
    expected=transform.scale*(np.asarray(source_vertices,dtype=float)@transform.rotation_3x3.T)+transform.translation
    _require(np.allclose(vertices,expected,atol=1e-4,rtol=0),
             'METRIC_CAMERA_MESH_MISMATCH','mesh differs from declared transformation')
    _require(set(source['views'])==set(target['views']),'METRIC_CAMERA_MESH_MISMATCH','camera view sets differ')
    errors={}
    for name,camera in source['views'].items():
        target_camera=target['views'][name]
        for c in (camera,target_camera):
            _require(np.allclose(-_rotation(c['R']).T@_vector(c['T']),_vector(c['C']),atol=1e-4,rtol=0),
                     'METRIC_CAMERA_MESH_MISMATCH','camera centre and extrinsic disagree')
        expected_R=np.asarray(camera['R'])@transform.rotation_3x3.T
        expected_C=transform.scale*(transform.rotation_3x3@np.asarray(camera['C']))+transform.translation
        _require(np.allclose(expected_R,target_camera['R'],atol=1e-8,rtol=0)
                 and np.allclose(expected_C,target_camera['C'],atol=1e-4,rtol=0),
                 'METRIC_CAMERA_MESH_MISMATCH','camera did not follow mesh transform')
        _require(all(camera[k]==target_camera[k] for k in ('width','height','f','cx','cy','k','image_id','pth')),
                 'PROJECTION_INVARIANCE_FAILED','intrinsics or camera identity changed')
        before=project(source_vertices,camera);after=project(vertices,target['views'][name])
        errors[name]=float(np.max(np.abs(before-after)))
    _require(max(errors.values())<1e-5,'PROJECTION_INVARIANCE_FAILED','metric transformation changed pixels')
    plane=metadata.get('a4_plane')
    plane_error=None
    if metadata['provenance']['scale_source']=='A4_METRIC_CAMERA':
        _require(isinstance(plane,dict) and plane.get('unit')=='mm' and plane.get('world_frame')==target['world_frame'],
                 'METRIC_CAMERA_MESH_MISMATCH','A4 plane missing or in incompatible frame')
        corners=np.asarray(plane['corners'],dtype=float)
        _require(corners.shape==(4,3) and np.isfinite(corners).all() and np.allclose(corners[:,2],0,atol=1e-8)
                 and np.allclose(np.sort(np.linalg.norm(np.roll(corners,-1,axis=0)-corners,axis=1)),[210,210,297,297],atol=1e-5),
                 'METRIC_CAMERA_MESH_MISMATCH','A4 plane geometry is not 210x297 mm')
        inv=(corners-transform.translation)@transform.rotation_3x3/transform.scale
        plane_error=max(float(np.max(np.abs(project(inv,source['views'][name])-project(corners,c))))
                        for name,c in target['views'].items())
        _require(plane_error<1e-8,'PROJECTION_INVARIANCE_FAILED','A4 plane projection changed')
    return {'status':'PASS','error':None,'confidence':result['metadata']['confidence'],
            'geometry':geometry,'topology_sha256':topology_hash(faces),
            'projection_max_error_px':max(errors.values()),'per_view_projection_error_px':errors,
            'plane_projection_max_error_px':plane_error,
            'accuracy_claim':'NONE: engineering consistency only'}


def validate_exported_run(directory):
    """Reopen exported files, verify content hashes, recompute numeric acceptance."""
    from visualization.converters.mesh_loader import load_mesh
    from .pipeline import file_hash
    folder=Path(directory).resolve();manifest=read_strict_json(folder/'source_manifest.json')
    for name,expected in manifest['export_files'].items():
        path=(folder/name).resolve()
        _require(path.is_relative_to(folder) and path.is_file() and file_hash(path)==expected,
                 'SOURCE_HASH_MISMATCH','export file changed: '+name)
    metadata=read_strict_json(folder/'metric_mesh_metadata.json')
    mesh=load_mesh(folder/'scaled_model.obj')
    with np.load(folder/'source_mesh.npz',allow_pickle=False) as archive:
        original_vertices=archive['vertices'];original_faces=archive['faces']
    result={'vertices':np.asarray(mesh.vertices),'faces':np.asarray(mesh.triangles),'metadata':metadata,
            'transform':MetricTransform.from_json(folder/'metric_transform.json'),
            'source_cameras':read_strict_json(folder/'source_cameras.json'),
            'cameras':read_strict_json(folder/'camera_metric.json')}
    acceptance=validate_metric_result(original_vertices,original_faces,result)
    _require(metadata['topology_sha256']==acceptance['topology_sha256'],'TOPOLOGY_CHANGED','topology metadata mismatch')
    return acceptance
