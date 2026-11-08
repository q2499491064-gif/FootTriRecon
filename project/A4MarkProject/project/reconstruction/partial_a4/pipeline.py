"""Cached FOCUS/FIND artifacts -> audited partial-A4 metric outputs."""
from pathlib import Path
import json
import shutil
import tempfile
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences, sha256
from reconstruction.focus_find.validator import load_obj, validate_mesh
from reconstruction.find.postprocess import _export_obj
from scale.metric_transform import write_strict_json
from .geometry import Camera, ViewEvidence, initialize_plantar_plane, transform_camera
from .detection import detect_partial_lines
from .optimizer import FitConfig, fit_partial_a4
from .measurements import measure_planar_outline

REQUIRED_VIEWS=('top','medial','lateral')


def load_line_observations(run, folder, name, rgb, mask, size_wh,
                           external_lines=None, manual_a4_lines=None):
    """Replace only line observations; explicit manual mode keeps human pixels."""
    if external_lines is not None and manual_a4_lines is not None:
        raise ValueError('Choose external-lines or manual-a4-lines, not both')
    files=[]
    directory=manual_a4_lines if manual_a4_lines is not None else external_lines
    external=None
    annotated=False
    if directory is not None:
        directory=Path(directory)
        line_path=directory/(name+'.npy')
        annotated=(directory/'annotation_metadata.json').exists()
        if manual_a4_lines is not None or annotated:
            from .manual_annotation import load_manual_lines
            external=load_manual_lines(directory,run,name,folder/'rgb.png',size_wh)
            files.append(directory/'annotation_metadata.json')
        else:
            external=np.load(line_path,allow_pickle=False)
        files.append(line_path)
    if manual_a4_lines is not None:
        stats={'backend':'manual_a4_lines','raw_manual_segment_count':len(external),
               'raw_segment_count':len(external),'after_mask_segment_count':len(external),
               'after_appearance_segment_count':len(external),'retained_segments':len(external),
               'mask_filter_applied':False,'appearance_filter_applied':False,
               'pixel_frame':'FOCUS prediction RGB','closed_contour_required':False}
        return external,stats,files
    lines,stats=detect_partial_lines(rgb,mask,segments=external,backend='external_lines')
    if annotated:
        stats['raw_manual_segment_count']=len(external)
    return lines,stats,files


def map_toc_to_mesh(toc_points, template_vertices, mesh_vertices):
    """Use fixed topology to move canonical TOC observations onto frozen shape."""
    template=np.asarray(template_vertices,dtype=float)
    mesh=np.asarray(mesh_vertices,dtype=float)
    toc=np.asarray(toc_points,dtype=float)
    if (template.ndim!=2 or template.shape[1]!=3 or template.shape!=mesh.shape
            or not all(np.isfinite(a).all() for a in (template,mesh,toc))):
        raise ValueError('TOC requires finite topology-aligned template and deformed mesh')
    _,indices=cKDTree(template).query(toc)
    return mesh[indices]


def load_run(run_dir, template_path, sole_faces_path, external_lines=None, manual_a4_lines=None):
    """Read only; all images and cameras use the exact FOCUS prediction frame."""
    run=Path(run_dir).resolve()
    if external_lines is not None and manual_a4_lines is not None:
        raise ValueError('Choose external-lines or manual-a4-lines, not both')
    manifest_path=run/'focus_runtime/artifact_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status')!='success' or manifest.get('upstream_source_modified') is not False:
        raise ValueError('Successful frozen FOCUS artifact required')
    if len(manifest.get('footedness',[]))!=3 or len(set(manifest['footedness']))!=1:
        raise ValueError('Three views must agree on footedness')
    camera_path=run/'camera_non_metric.json'
    cameras=json.loads(camera_path.read_text(encoding='utf-8'))
    if cameras.get('focus_camera_convention')!='focus_pytorch3d_xy_flip_v1':
        raise ValueError('LEGACY_CAMERA_CONVENTION: rerun non-metric reconstruction with the corrected FOCUS camera adapter')
    if (cameras.get('status')!='PASS' or cameras.get('unit')!='native_find_arbitrary'
            or set(cameras.get('views',{}))!=set(REQUIRED_VIEWS)):
        raise ValueError('Valid native three-view cameras required; refusing repeated metric scaling')
    mesh_path=run/'reconstruction.obj'
    vertices,faces=load_obj(mesh_path)
    validate_mesh(vertices,faces,max_abs_coordinate=100.)
    if Path(template_path).suffix.lower() in ('.pth','.pt'):
        import torch
        checkpoint=torch.load(template_path,map_location='cpu',weights_only=False)
        template=checkpoint['state_dict']['template_verts'].detach().cpu().numpy().reshape(-1,3)
        template_faces=checkpoint['state_dict']['template_faces'].detach().cpu().numpy().reshape(-1,3)
    else:
        template,template_faces=load_obj(Path(template_path))
    if template.shape!=vertices.shape or not np.array_equal(faces,template_faces):
        raise ValueError('FIND mesh topology differs from template; cannot transfer TOC or sole indices')
    bounds=manifest['find_template_bounds']
    if not (np.allclose(template.min(0),bounds['min'],atol=1e-5) and np.allclose(template.max(0),bounds['max'],atol=1e-5)):
        raise ValueError('Template differs from FOCUS checkpoint bounds')
    sole_faces=np.load(sole_faces_path,allow_pickle=False)
    if (sole_faces.ndim!=1 or sole_faces.dtype.kind not in 'iu' or len(sole_faces)==0
            or sole_faces.min()<0 or sole_faces.max()>=len(faces)):
        raise ValueError('Invalid template sole face indices')
    plane=initialize_plantar_plane(vertices,np.unique(faces[sole_faces]))
    source_files=[manifest_path,camera_path,mesh_path,Path(template_path),Path(sole_faces_path)]
    evidence=[];images={};detection={}
    for name in REQUIRED_VIEWS:
        folder=run/'focus_runtime/prediction'/name
        rgb=np.asarray(Image.open(folder/'rgb.png').convert('RGB'))
        mask=np.asarray(Image.open(folder/'mask.png').convert('L'))
        c=cameras['views'][name]
        if [rgb.shape[1],rgb.shape[0]]!=[c['width'],c['height']]:
            raise ValueError('Camera and FOCUS prediction dimensions differ')
        if abs(float(c.get('k',0)))>1e-12:
            raise ValueError('Undistort RGB, mask, TOC and line pixels before using this pinhole pipeline')
        k=np.array([[c['f'],0,c['cx']],[0,c['f'],c['cy']],[0,0,1.]])
        camera=Camera(k,c['rotation'],c['translation'],(c['width'],c['height']))
        lines,stats,line_files=load_line_observations(run,folder,name,rgb,mask,
                                                      (c['width'],c['height']),external_lines,manual_a4_lines)
        source_files.extend(line_files)
        toc,pixels,_=decode_toc_correspondences(folder/'toc.png',folder/'mask.png',
                                                np.asarray(bounds['min']),np.asarray(bounds['max']),max_points=500)
        points=map_toc_to_mesh(toc,template,vertices)
        # Cameras and the exported FIND mesh share the final FOCUS-O world
        # frame.  Test the topology-mapped *deformed/registered* points here;
        # canonical TOCs live in the pre-registration template frame and are
        # not projectable when cameras are anchored to the common A4 plane.
        errors=np.linalg.norm(camera.project(points)-pixels,axis=1)
        valid=(errors<8.)&(camera.depths(points)>0)
        if valid.sum()<50: raise ValueError(f'Insufficient TOC inliers for {name}')
        evidence.append(ViewEvidence(name,camera,lines,points[valid],pixels[valid]))
        images[name]=rgb;detection[name]=stats
        source_files.extend(folder/file for file in ('rgb.png','mask.png','toc.png','colmap.json'))
    for file in ('shape.npy','pose.npy','registration.npy'):
        source_files.append(run/'focus_runtime'/file)
    anchor=cameras.get('a4_camera_anchor',{})
    shared_a4_scale=None
    if anchor.get('status')=='AVAILABLE':
        board_long_side=float(anchor.get('board_long_side_native',0.))
        if np.isfinite(board_long_side) and board_long_side>0:
            corner_source=anchor.get('corner_source')
            directly_observed=(
                corner_source=='automatic_neutral_paper_component'
                or (
                    isinstance(corner_source,dict)
                    and set(corner_source)==set(REQUIRED_VIEWS)
                    and all(
                        value=='automatic_neutral_paper_component'
                        for value in corner_source.values()
                    )
                )
            )
            shared_a4_scale={
                'board_long_side_native':board_long_side,
                'paper_long_side_mm':297.0,
                'native_per_mm':board_long_side/297.0,
                'corner_source':corner_source,
                # Direct quadrilateral observations provide a physical scale
                # observation.  A repaired/missing corner remains useful for
                # common-plane identity and candidate selection, but is not
                # strong enough to pull the final metric scale.
                'joint_prior_log_sigma':0.0035 if directly_observed else None,
                'absolute_metric_scale_consumed_upstream':bool(
                    anchor.get('absolute_metric_scale_consumed',False)
                ),
            }
    source={'source_run':str(run),'non_metric_mesh':str(mesh_path),'detection':detection,
            'line_source':'manual' if manual_a4_lines is not None else ('external' if external_lines is not None else 'automatic'),
            'camera_initialization':cameras.get('camera_initialization'),
            'shared_a4_scale':shared_a4_scale,
            'template_mapping':'nearest canonical vertex -> same frozen deformed vertex index',
            'files':{str(p.resolve()):sha256(p) for p in source_files}}
    return evidence,vertices.astype(float),faces,plane,images,source


def _overlay(image, view, result):
    bgr=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
    for segment in view.segments:
        cv2.line(bgr,tuple(np.rint(segment[0]).astype(int)),tuple(np.rint(segment[1]).astype(int)),(0,180,255),1,cv2.LINE_AA)
    if result.candidate_corners_native is not None:
        index=result.diagnostics.get('view_order',[]).index(view.name)
        camera=result.cameras[index]
        if np.all(camera.depths(result.candidate_corners_native)>0):
            corners=np.rint(camera.project(result.candidate_corners_native)).clip(-10000,10000).astype(int)
            cv2.polylines(bgr,[corners],True,(0,200,0) if result.accepted else (0,0,230),2,cv2.LINE_AA)
    label='METRIC ACCEPTED' if result.accepted else 'CANDIDATE ONLY - METRIC UNAVAILABLE'
    cv2.putText(bgr,label,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.43,(20,20,240),1,cv2.LINE_AA)
    return bgr


def publish_result(result, vertices, faces, views, output_dir, source, images=None):
    """Transactional output: failed fits never create metric-named meshes."""
    output=Path(output_dir).resolve()
    views=result.evidence_views or views
    if output.exists(): raise FileExistsError(f'Refusing to overwrite run: {output}')
    if result.accepted and result.transform is None: raise ValueError('Accepted metric fit has no transform')
    for name,digest in source.get('files',{}).items():
        if sha256(Path(name))!=digest: raise ValueError('Source changed during metric fitting: '+name)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.partial-a4-',dir=output.parent) as temporary:
        folder=Path(temporary)/'run';folder.mkdir()
        report=dict(result.diagnostics)
        report.update(source=source,artifacts={},view_order=[v.name for v in views])
        result.diagnostics['view_order']=report['view_order']
        if images:
            (folder/'overlays').mkdir()
            for view in views:
                if not cv2.imwrite(str(folder/'overlays'/(view.name+'.png')),_overlay(images[view.name],view,result)):
                    raise RuntimeError('Cannot write diagnostic overlay')
        write_strict_json(folder/'line_observations.json',{
            view.name:{'segments_px':view.segments.tolist(),'size_wh':list(view.camera.size_wh),
                       'toc_points':len(view.object_points)} for view in views})
        write_strict_json(folder/'plantar_and_rectangle.json',{
            'candidate_corners_native':None if result.candidate_corners_native is None else result.candidate_corners_native.tolist(),
            'candidate_is_measurement':bool(result.accepted)})
        if result.accepted:
            from visualization.converters.obj_to_glb import convert_to_glb
            from visualization.converters.mesh_loader import load_mesh
            mm=result.transform.apply_points(vertices)
            _export_obj(folder/'metric_find.obj',mm,faces)
            metre_source=Path(temporary)/'metres.obj'
            _export_obj(metre_source,mm*.001,faces)
            convert_to_glb(metre_source,folder/'metric_find.glb')
            obj,obj_faces=load_obj(folder/'metric_find.obj')
            if not np.array_equal(obj_faces,faces) or not np.allclose(obj,mm,atol=1e-4,rtol=0):
                raise RuntimeError('OBJ metric round trip failed')
            glb=load_mesh(folder/'metric_find.glb')
            used=mm[np.unique(faces)]
            if (len(glb.triangles)!=len(faces) or not np.allclose(
                    [glb.get_min_bound(),glb.get_max_bound()],
                    [used.min(0)*.001,used.max(0)*.001],atol=1e-6,rtol=0)):
                raise RuntimeError('GLB metre round trip failed')
            result.transform.to_json(folder/'metric_transform.json')
            updated={}
            for view,camera in zip(views,result.cameras):
                c=transform_camera(camera,result.transform)
                updated[view.name]={'K':c.K.tolist(),'R':c.R.tolist(),'T':c.t.tolist(),
                                    'C':(-c.R.T@c.t).tolist(),'size_wh':list(c.size_wh)}
            write_strict_json(folder/'camera_metric.json',{'world_frame':'a4_centered','unit':'mm',
                                                         'convention':'opencv_world_to_camera','views':updated})
            # Geometric outline spans are explicitly distinguished from
            # validated anatomical landmark measurements.
            write_strict_json(folder/'measurements.json',measure_planar_outline(mm))
            for suffix,unit in (('obj','mm'),('glb','m')):
                path=folder/('metric_find.'+suffix)
                report['artifacts'][suffix]={'path':path.name,'unit':unit,'sha256':sha256(path)}
            # Native parameters remain native; decode then apply saved transform.
            if source.get('source_run'):
                parameters=folder/'parameters';parameters.mkdir()
                for name in ('shape.npy','pose.npy','registration.npy'):
                    shutil.copyfile(Path(source['source_run'])/'focus_runtime'/name,parameters/name)
                report['parameter_contract']='native FIND parameters; apply metric_transform after decoding'
        write_strict_json(folder/'result.json',report)
        folder.rename(output)
    return output


def run_partial_a4(run_dir, output_dir, *, template_path, sole_faces_path,
                   external_lines=None, manual_a4_lines=None, config=None):
    if Path(output_dir).exists(): raise FileExistsError(f'Refusing to overwrite run: {output_dir}')
    views,vertices,faces,plane,images,source=load_run(run_dir,template_path,sole_faces_path,external_lines,manual_a4_lines)
    a4_anchored=(
        source.get('camera_initialization')
        == 'A4_ASPECT_COMMON_PLANE_WITH_TOC_EPIPOLAR_IDENTITY'
    )
    result=fit_partial_a4(
        views,
        vertices,
        plane,
        config or FitConfig(),
        camera_corrections_enabled=not a4_anchored,
        shared_a4_native_per_mm=(
            None if source.get('shared_a4_scale') is None
            else source['shared_a4_scale']['native_per_mm']
        ),
        shared_a4_scale_prior_log_sigma=(
            None if source.get('shared_a4_scale') is None
            else source['shared_a4_scale']['joint_prior_log_sigma']
        ),
    )
    result.diagnostics['line_source']=source['line_source']
    for name,stats in source['detection'].items():
        stats['unique_segment_count']=result.diagnostics['line_evidence_counts'][name]['unique_visible_fragments']
    result.diagnostics['plantar_plane']={'origin':plane.origin.tolist(),'basis':plane.basis.tolist(),
                                       'contact_vertex_count':len(plane.contact_points)}
    publish_result(result,vertices,faces,views,output_dir,source,images)
    return result
