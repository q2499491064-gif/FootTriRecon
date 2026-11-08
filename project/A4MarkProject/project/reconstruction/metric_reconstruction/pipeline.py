"""Consume serialized frozen-model artifacts; transform mesh and cameras together."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from calibration.focus_camera_adapter import adapt_metric_cameras, _require
from reconstruction.focus_find.fitting import load_serialized_focus_artifact
from reconstruction.focus_find.validator import load_obj, validate_mesh
from scale.metric_frame_alignment import solve_metric_frame
from scale.metric_transform import read_strict_json
from .validator import validate_metric_result


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def payload_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def load_source(path,provenance):
    required={'source_frame','source_unit','scale_source','artifact_sha256','camera_sha256','mesh_sha256',
              'focus_revision','find_revision','checkpoint_sha256','experiment_label'}
    _require(required<=provenance.keys() and all(provenance[k] for k in required),
             'MISSING_PROVENANCE','source revisions, hashes, frame, unit and experiment label required')
    _require(provenance['source_unit']=='m','DOUBLE_SCALE_DETECTED','only declared metre source accepted')
    _require(provenance['scale_source'] in ('A4_METRIC_CAMERA','CALIBRATED_CAMERA_ORACLE'),
             'INVALID_SCALE_SOURCE','planar pixel scale cannot scale 3D mesh')
    _require(provenance['artifact_sha256']==file_hash(path),'SOURCE_HASH_MISMATCH','manifest changed')
    manifest=read_strict_json(path)
    _require(manifest.get('upstream_source_modified') is False,'INVALID_SOURCE_ARTIFACT','frozen-model provenance missing')
    artifact=load_serialized_focus_artifact(path)
    for key,source in [('camera_sha256',Path(manifest['camera_path'])),('mesh_sha256',artifact.official_mesh_path)]:
        if not source.is_absolute(): source=Path(path).parent/source
        _require(provenance[key]==file_hash(source),'SOURCE_HASH_MISMATCH',key+' changed')
    _require(artifact.runtime_metadata.get('status')=='success','INVALID_SOURCE_ARTIFACT','runtime failed')
    _require(len(set(artifact.footedness))==1,'HANDEDNESS_UNPROVEN','views disagree on foot side')
    _require(np.all(artifact.registration_parameters[-3:]>0),'REFLECTION_DETECTED','FIND registration has nonpositive axis scale')
    vertices,faces=load_obj(artifact.official_mesh_path)
    validate_mesh(vertices,faces,max_abs_coordinate=100.)
    hashes={}
    for key in ('shape_parameters_path','pose_parameters_path','registration_parameters_path','metadata_path'):
        entry=Path(manifest[key]);entry=entry if entry.is_absolute() else Path(path).parent/entry
        hashes[key]={'path':str(entry.resolve()),'sha256':file_hash(entry)}
    return artifact,vertices.astype(float),faces,hashes


def transform_result(vertices,faces,source_cameras,transform,provenance,*,side,parameter_sources,plane_mm=None):
    """No independent mesh-only scaling: the same similarity updates cameras."""
    cameras=deepcopy(source_cameras)
    cameras['world_frame']=transform.target_frame;cameras['unit']=transform.target_unit
    for camera in cameras['views'].values():
        R=np.asarray(camera['R'])@transform.rotation_3x3.T
        T=transform.scale*np.asarray(camera['T'])-R@transform.translation
        C=transform.apply_camera_centres(camera['C'])
        camera.update(R=R.tolist(),T=T.tolist(),C=C.tolist())
        # These source-only convenience fields would be stale after conversion.
        for key in ('R_cv','T_mm'): camera.pop(key,None)
    metadata={'schema_version':'metric-mesh-1','unit':transform.target_unit,'world_frame':transform.target_frame,
              'source_unit':transform.source_unit,'source_frame':transform.source_frame,'side':side,
              'confidence':min(float(source_cameras.get('confidence',1.)),transform.confidence),
              'method':transform.method,'provenance':deepcopy(provenance),
              'parameter_sources':parameter_sources,'parameter_frame':transform.source_frame,
              'parameter_unit':transform.source_unit,'parameter_decoding':'decode original parameters, then apply metric_transform',
              'scale_provenance_chain':[{'source_unit':'m','target_unit':'mm','factor':1000.,
                                        'origin':provenance['scale_source']}],
              'transform_sha256':payload_hash(transform.as_dict()),
              'source_camera_sha256':payload_hash(source_cameras),
              'scale_origin':transform.provenance.get('scale_origin'),
              'rotation_origin':transform.provenance.get('rotation_origin'),
              'translation_origin':transform.provenance.get('translation_origin'),
              'a4_plane':None if plane_mm is None else {'unit':'mm','world_frame':transform.target_frame,
                                                       'corners':np.asarray(plane_mm).tolist()},
              'accuracy_claim':'NONE'}
    result={'vertices':transform.apply_points(vertices),'faces':faces.copy(),'transform':transform,
            'source_vertices':vertices.copy(),'source_faces':faces.copy(),'source_cameras':deepcopy(source_cameras),
            'cameras':cameras,'metadata':metadata,'source_manifest':deepcopy(provenance)}
    result['acceptance']=validate_metric_result(vertices,faces,result)
    return result


def reconstruct_metric(artifact_manifest,camera_metric,provenance,*,reference_cameras=None):
    """Phase4 artifact + frozen FOCUS result -> canonical mm result, no guessed scale."""
    _require(provenance.get('scale_source')=='A4_METRIC_CAMERA','INVALID_SCALE_SOURCE','A4 production path requires metric camera provenance')
    artifact,vertices,faces,parameters=load_source(artifact_manifest,provenance)
    adapted=adapt_metric_cameras(camera_metric,reference_cameras)
    _require(provenance['source_frame']==adapted['world_frame'],'FRAME_CONVENTION_MISMATCH','mesh frame differs from A4 injection')
    root=artifact.camera
    _require(root.get('world_frame')==adapted['world_frame'] and root.get('unit')=='m',
             'METRIC_FRAME_RELATION_UNPROVEN','runtime must preserve metric injection metadata')
    views={Path(c['pth']).stem:c for c in root['images']}
    _require(len(views)==len(root['images']),'VIEW_CAMERA_MISMATCH','duplicate camera names')
    source={'world_frame':root['world_frame'],'unit':root['unit'],'views':views,'confidence':adapted['confidence']}
    transform=solve_metric_frame(source,adapted)
    evidence=deepcopy(provenance)
    evidence.update(camera_metric_sha256=payload_hash(camera_metric),adapter_sha256=payload_hash(adapted),
                    alignment=adapted['alignment'])
    return transform_result(vertices,faces,source,transform,evidence,side=artifact.footedness[0],
                            parameter_sources=parameters,plane_mm=adapted['world_corners_mm'])
