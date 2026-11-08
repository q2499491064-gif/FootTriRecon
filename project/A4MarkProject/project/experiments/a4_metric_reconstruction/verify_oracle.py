"""Reproducible Stage3 calibrated oracle; never evidence of A4 metric accuracy."""
import argparse
from pathlib import Path
import platform
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scale.metric_transform import MetricTransform, read_strict_json, write_strict_json
from calibration.focus_camera_adapter import _require
from reconstruction.metric_reconstruction.pipeline import load_source, transform_result, file_hash
from reconstruction.metric_reconstruction.exporter import export_metric_result
from reconstruction.metric_reconstruction.validator import validate_exported_run
from reconstruction.focus_find.validator import load_obj

LABEL='CALIBRATED_CAMERA_ORACLE'


def validate_oracle_claim(label,vertices,faces,cameras):
    _require(label==LABEL,'INVALID_EXPERIMENT_CLAIM','Foot3D must not be labelled A4 validation')
    _require((vertices,faces,cameras)==(44395,88786,24),'ORACLE_SOURCE_MISMATCH','expected accepted Stage3 sample0037 counts')


def run_oracle(output_dir):
    source=ROOT/'outputs/focus_find_demo';path=source/'focus_runtime/artifact_manifest.json'
    manifest=read_strict_json(path)
    provenance={'source_frame':'foot3d_0037_world','source_unit':'m','scale_source':LABEL,
        'artifact_sha256':file_hash(path),'camera_sha256':file_hash(manifest['camera_path']),
        'mesh_sha256':file_hash(manifest['official_mesh_path']),
        'focus_revision':'b98f5699c9148434d3ee16c3dd4d436d2560b822',
        'find_revision':'4c6e28c9334704c32c27e2fe54be9fbcc400807e',
        'checkpoint_sha256':file_hash(ROOT/'third_party/FOCUS/FOCUS-main/data/find/model.pth'),
        'experiment_label':LABEL,'unit_evidence':'accepted Stage3 Foot3D calibrated metre world; not inferred from mesh extent',
        'unit_evidence_document_sha256':file_hash(ROOT/'docs/PHASE5_METRIC_FRAME_CONTRACT.md')}
    artifact,vertices,faces,parameters=load_source(path,provenance)
    root=artifact.camera
    source_cameras={'world_frame':provenance['source_frame'],'unit':'m','confidence':1.,
        'views':{Path(c['pth']).stem:{**root['camera'],**c} for c in root['images']},
        'projection_contract':'frozen FOCUS pinhole; historical k retained but not consumed by FOCUS'}
    validate_oracle_claim(LABEL,len(vertices),len(faces),len(source_cameras['views']))
    transform=MetricTransform(provenance['source_frame'],provenance['source_frame'],1000.,np.eye(3),[0.,0.,0.],
        'm','mm','ROUTE_A_CALIBRATED_CAMERA_ORACLE',
        {'scale_origin':'declared Stage3 metre cameras; exact SI conversion',
         'rotation_origin':'same calibrated world; identity','translation_origin':'same calibrated origin; zero'})
    result=transform_result(vertices,faces,source_cameras,transform,provenance,side=artifact.footedness[0],
                            parameter_sources=parameters)
    directory=export_metric_result(result,output_dir)
    independent=validate_exported_run(directory)
    stage3_vertices,stage3_faces=load_obj(source/'reconstruction.obj')
    _require(np.array_equal(stage3_faces,faces),'TOPOLOGY_CHANGED','official and Stage3 wrapper topology differs')
    delta=float(np.max(np.abs(stage3_vertices-vertices)))
    _require(delta<1e-6,'ORACLE_GEOMETRY_CHANGED','Stage3 wrapper and serialized mesh differ')
    record={'schema_version':'phase5-oracle-1','label':LABEL,'status':'PASS','error':None,
            'confidence':1.,'sample':'0037','vertex_count':len(vertices),'face_count':len(faces),
            'camera_count':len(source_cameras['views']),'output_dir':str(directory),
            'source_manifest':provenance,'source_mesh_sha256':file_hash(manifest['official_mesh_path']),
            'stage3_decoded_mesh_sha256':file_hash(source/'reconstruction.obj'),
            'stage3_vs_official_max_vertex_error_m':delta,
            'source_extents_m':np.ptp(vertices,axis=0).tolist(),
            'metric_extents_mm':np.ptp(result['vertices'],axis=0).tolist(),
            'unit_roundtrip_max_error_m':float(np.max(np.abs(transform.inverse().apply_points(result['vertices'])-vertices))),
            'projection_max_error_px':result['acceptance']['projection_max_error_px'],
            'exported_projection_max_error_px':independent['projection_max_error_px'],
            'topology_sha256':independent['topology_sha256'],
            'alignment':'NONE: exact declared m-to-mm conversion','icp_used':False,'best_fit_scale_used':False,
            'python':platform.python_version(),'numpy':np.__version__,'script_sha256':file_hash(__file__),
            'real_a4_status':'REAL_A4_VALIDATION_PENDING','accuracy_claim':'NONE'}
    write_strict_json(directory/'oracle_results.json',record)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--results')
    args=parser.parse_args();result=run_oracle(args.output)
    if args.results:write_strict_json(args.results,result)
    print(LABEL+': PASS; '+result['output_dir'])
