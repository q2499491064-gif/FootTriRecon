"""Transactional run-directory publication using existing project exporters."""
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import numpy as np
import open3d as o3d
from calibration.focus_camera_adapter import _require
from reconstruction.find.postprocess import _export_obj
from visualization.converters.obj_to_glb import convert_to_glb
from visualization.converters.mesh_loader import load_mesh
from scale.metric_transform import write_strict_json
from .pipeline import file_hash
from .validator import validate_metric_result, topology_hash


def export_metric_result(result,output_dir):
    output=Path(output_dir).resolve()
    if output.exists(): raise FileExistsError('Refusing to overwrite metric run: '+str(output))
    acceptance=validate_metric_result(result['source_vertices'],result['source_faces'],result)
    _require(result['metadata']['unit']=='mm','EXPORT_UNIT_AMBIGUOUS','canonical mesh must be mm')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.metric-') as temporary:
        folder=Path(temporary)/'run';folder.mkdir()
        vertices=np.ascontiguousarray(result['vertices'],dtype=np.float64)
        faces=np.ascontiguousarray(result['faces'],dtype=np.int32)
        _export_obj(folder/'scaled_model.obj',vertices,faces)
        metre_source=Path(temporary)/'metres.obj'
        _export_obj(metre_source,vertices*.001,faces)
        convert_to_glb(metre_source,folder/'scaled_model.glb')
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
        mesh.compute_triangle_normals()
        _require(o3d.io.write_triangle_mesh(str(folder/'scaled_model.stl'),mesh),
                 'EXPORT_FAILED','STL exporter failed')
        metadata=deepcopy(result['metadata']);metadata['artifacts']={}
        for suffix,unit,factor in [('obj','mm',1.),('stl','mm',1.),('glb','m',.001)]:
            path=folder/('scaled_model.'+suffix); loaded=load_mesh(path)
            bounds=np.array([loaded.get_min_bound(),loaded.get_max_bound()])
            expected=np.array([vertices.min(0),vertices.max(0)])*factor
            _require(len(loaded.triangles)==len(faces) and np.allclose(bounds,expected,rtol=0,atol=1e-4*factor),
                     'EXPORT_GEOMETRY_CHANGED','export round trip failed for '+suffix)
            entry={'source_unit':'mm','artifact_unit':unit,'conversion_from_mm':factor,
                   'world_frame':metadata['world_frame'],'sha256':file_hash(path),
                   'vertex_count':len(loaded.vertices),'face_count':len(loaded.triangles),
                   'bounds':bounds.tolist(),'canonical_topology_sha256':topology_hash(faces),
                   'index_contract':'canonical OBJ indices' if suffix=='obj' else 'triangle geometry; format may reorder or duplicate vertices'}
            metadata['artifacts'][suffix]=entry
            if suffix in ('obj','stl'): write_strict_json(path.with_suffix(path.suffix+'.metadata.json'),entry)
        metadata['geometry']=acceptance['geometry']
        metadata['topology_sha256']=topology_hash(faces)
        (folder/'parameters').mkdir()
        for name,source in metadata['parameter_sources'].items():
            if not name.endswith('_parameters_path'): continue
            path=Path(source['path'])
            _require(file_hash(path)==source['sha256'],'SOURCE_HASH_MISMATCH','parameter changed before export')
            destination=folder/'parameters'/path.name;shutil.copyfile(path,destination)
            source['export_path']='parameters/'+path.name
        np.savez(folder/'source_mesh.npz',vertices=result['source_vertices'],faces=result['source_faces'])
        write_strict_json(folder/'source_cameras.json',result['source_cameras'])
        result['transform'].to_json(folder/'metric_transform.json')
        write_strict_json(folder/'metric_mesh_metadata.json',metadata)
        write_strict_json(folder/'camera_metric.json',result['cameras'])
        write_strict_json(folder/'acceptance.json',acceptance)
        source_manifest=deepcopy(result['source_manifest'])
        source_manifest['export_files']={p.relative_to(folder).as_posix():file_hash(p)
                                         for p in folder.rglob('*') if p.is_file()}
        write_strict_json(folder/'source_manifest.json',source_manifest)
        folder.rename(output)
    return output
