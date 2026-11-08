"""C5: new-board calibration (B2) -> rectified FOCUS -> FOCUS-O -> mm candidate.

Copy of ``run_marked_a4_reconstruction.py`` for the new board: the calibration comes from
``reconstruction.marked_a4_v2_chain.calibration_adapter`` (``selected_model`` is B2's choice, not the minimum hold-out),
and a portrait photo is rotated back to the calibrated landscape sensor frame first. Everything else is unchanged.
An exported candidate is deliberately not a millimetre accuracy PASS.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reconstruction.a4_first.geometry import focus_resize_pad_transform,transform_points
from reconstruction.focus_find.validator import load_obj
from reconstruction.marked_a4.geometry import VIEWS,validate_calibration_inputs
from reconstruction.marked_a4_v2_chain.calibration_adapter import load_landscape_image


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command,log,cwd=ROOT):
    print('RUN',subprocess.list2cmdline(list(map(str,command))),flush=True)
    with log.open('w',encoding='utf-8') as stream:
        result=subprocess.run(list(map(str,command)),cwd=cwd,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Process exit {result.returncode}: {log}')


def prepare_rectification(source,output,calibration):
    model=calibration['selected_model']
    fitted=calibration['models'][model]
    k=np.array(fitted['K']);d=np.array(fitted['distortion'])
    size=(1080,1920)
    a,resize_record=focus_resize_pad_transform(size)
    source_size=calibration['observations'][VIEWS[0]]['image_size_wh']
    if source_size[0]<=source_size[1]:
        raise ValueError('This adapter requires confirmed landscape capture geometry')
    focal=float(np.sqrt(k[0,0]*k[1,1])*size[1]/source_size[0])
    principal=np.linalg.inv(a)@np.array([240,320,1])
    newk=np.array([[focal,0,principal[0]],[0,focal,principal[1]],[0,0,1]])
    q=np.array([[0,-1,0],[1,0,0],[0,0,1]],float)
    s=np.diag([1.,-1.,-1.])
    cameras={}
    rectdir=output/'rectified_input'/'rgb';rectdir.mkdir(parents=True,exist_ok=True)
    inputs={}
    for i,view in enumerate(VIEWS):
        path=source/(view+'.jpg')
        frozen=output/'input'/path.name;frozen.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,frozen)
        assert sha(path)==sha(frozen)
        raw=load_landscape_image(frozen,calibration.get('portrait_hypothesis'))
        if (raw.shape[1],raw.shape[0])!=tuple(calibration['observations'][view]['image_size_wh']):
            raise ValueError('Calibration/source pixel size mismatch')
        mapx,mapy=cv2.initUndistortRectifyMap(k,d,q,newk,size,cv2.CV_32FC1)
        derived=cv2.remap(raw,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(str(rectdir/(view+'.png')),derived)
        rv=np.array(fitted['per_view'][i]['rvec'])
        rotation=cv2.Rodrigues(rv)[0]
        translation=np.array(fitted['per_view'][i]['t_mm'])
        r=q@rotation@s
        t=q@(rotation@np.array([105,148.5,0])+translation)/297
        focusk=a@newk
        if not np.allclose(focusk[0,0],focusk[1,1],atol=1e-8):
            raise ValueError('FOCUS square pixels unsupported after resize')
        measured=calibration['observations'][view]
        und=cv2.undistortPoints(np.array(measured['image_points_px'])[:,None,:],k,d,R=q,P=newk).reshape(-1,2)
        focusuv=transform_points(und,a)
        world=np.array(measured['object_points_mm'])
        world=(world-np.array([105,148.5,0]))@s/297
        predicted=cv2.projectPoints(world,cv2.Rodrigues(r)[0],t,focusk,None)[0].reshape(-1,2)
        error=np.linalg.norm(predicted-focusuv,axis=1)
        cameras[view]=dict(K=focusk.tolist(),f=float(focusk[0,0]),rotation=r.tolist(),
            translation=t.tolist(),camera_center=(-r.T@t).tolist(),
            camera_center_mm=(-r.T@t*297).tolist(),observed_focus_px=focusuv.tolist(),
            projected_focus_px=predicted.tolist(),board_world_native=world.tolist(),
            board_reprojection_rms_focus_px=float(np.sqrt(np.mean(error**2))),
            board_reprojection_rms_source_px=fitted['per_view_rms_px'][i])
        inputs[view]=dict(source=str(path),source_sha256=sha(path),frozen_sha256=sha(frozen),
                          rectified_path=str(rectdir/(view+'.png')),rectified_sha256=sha(rectdir/(view+'.png')))
    record=dict(status='ESTIMATED',calibration_model=model,calibration=fitted,
        model_selection='B2 selection (simplest model within the hold-out margin), no foot GT',
        capture_confirmation='one capture group: shared intrinsics from the B2 joint calibration of its three views',
        portrait_hypothesis=calibration.get('portrait_hypothesis'),
        intrinsics_shared_across_views=True,shared_constraint_scope='this confirmed capture only',
        input=inputs,source_K=k.tolist(),source_distortion=d.tolist(),rectification_R=q.tolist(),
        rectified_K=newk.tolist(),rectified_size_wh=size,resize=resize_record,
        world='A4 center; x toward paper right; y toward paper top; z out of paper; native=mm/297',
        native_to_mm=297.0,views=cameras,foot_GT_used=False,
        metric_accuracy='UNVERIFIED',SCALE_STATUS='ESTIMATED_FROM_MEASURED_DIAMONDS')
    write(output/'camera_estimate.json',record)
    return rectdir,record


def attach_cameras(prediction,record):
    images=[]
    for view,camera in record['views'].items():
        axes=np.diag([-1.,-1.,1.])
        payload=dict(width=480,height=640,f=camera['f'],cx=240.,cy=320.,k=0.,
            R=(axes@np.array(camera['rotation'])).tolist(),
            T=(axes@np.array(camera['translation'])).tolist(),C=camera['camera_center'],
            camera_convention='focus_pytorch3d_xy_flip_v1',
            rectification='source distortion removed and estimated principal point recentered',
            unit='a4_long_side_normalized',native_to_mm=297.)
        write(prediction/view/'colmap.json',payload)
        images.append(dict(pth=view+'.png',**payload))
    write(prediction/'colmap.json',dict(images=images,views=record['views'],
        unit='a4_long_side_normalized',native_to_mm=297.,foot_GT_used=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--capture-confirmed',action='store_true')
    p.add_argument('--optimization-seed',type=int,default=20261010,help='seed of numpy / torch before each start (the official matcher fixes its own sampling seed, see --matching-seed)')
    p.add_argument('--num-samples-per-view',type=int,default=100,help='FOCUS-O pixel correspondences sampled per view (official: 100); stability studies only')
    p.add_argument('--force-start',choices=['official','prior_flip0','prior_flip1'],default=None,help='start-selection studies: fit and select only this start (multistart registration)')
    p.add_argument('--match-correspondences',type=int,default=None,help='cross-view matches of the official start registration (official 1000); stability studies only, multistart registration')
    p.add_argument('--matching-seed',type=int,default=None,help='seed of the official matcher pixel sampling; stability studies only, multistart registration. Default (not given): the official fixed seed 10, official behaviour unchanged')
    p.add_argument('--reuse-predictor',type=Path,default=None,
                   help='copy this finished predictor folder instead of running the network again (identical predictions)')
    p.add_argument('--registration',choices=['multistart','official'],default='multistart',
                   help='multistart: metric-prior starts, residual selection (default); official: FOCUS-O Procrustes start')
    args=p.parse_args()
    if not args.capture_confirmed:
        raise ValueError('Shared camera calibration requires the capture group to be confirmed (one zoom class)')
    output=args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be fresh; cached predictions from other inputs are forbidden')
    output.mkdir(parents=True,exist_ok=True)
    calibration=json.loads(args.calibration.read_text(encoding='utf-8'))
    validate_calibration_inputs(calibration,args.input_dir)
    rectdir,record=prepare_rectification(args.input_dir,output,calibration)
    record['calibration_file_sha256']=sha(args.calibration)
    write(output/'camera_estimate.json',record)
    prediction=output/'predictor'/'prediction'
    focus=(Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime')
    python=Path(sys.executable)
    if args.reuse_predictor is not None and not (output/'predictor').exists():
        shutil.copytree(args.reuse_predictor,output/'predictor')
    if not (output/'predictor'/'run_manifest.json').exists():
        run([python,'-B','-I',ROOT/'experiments/focus_demo/run_official_predictor.py',
             '--focus-root',focus,'--input-dir',rectdir,
             '--checkpoint',str(Path(__file__).resolve().parents[1] / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'),
             '--output-root',output/'predictor','--batch-size','1'],output/'predictor.log')
    attach_cameras(prediction,record)
    artifact=output/'focus_runtime'/'artifact_manifest.json'
    if not artifact.exists():
        if args.registration=='multistart':
            # metric-prior multi-start registration, official optimisation (C5); the paper is the ground plane z = 0
            run([python,'-B','-I',ROOT/'reconstruction/marked_a4_v2_chain/focus_multistart.py',
                '--focus-root',focus,'--prediction-dir',prediction,'--output-dir',output/'focus_runtime',
                '--optimization-seed',str(args.optimization_seed),'--num-samples-per-view',str(args.num_samples_per_view)]+
               (['--matching-seed',str(args.matching_seed)] if args.matching_seed is not None else [])+
               (['--match-correspondences',str(args.match_correspondences)] if args.match_correspondences is not None else [])+
               (['--force-start',args.force_start] if args.force_start else []),output/'focus_optimizer.log')
        else:
            run([python,'-B','-I',ROOT/'reconstruction/focus_find/focus_runtime.py',
                '--focus-root',focus,'--input',output/'rectified_input',
                '--prediction-dir',prediction,'--output-dir',output/'focus_runtime',
                '--optimization-seed',str(args.optimization_seed),'--num-samples-per-view',str(args.num_samples_per_view)],output/'focus_optimizer.log')
    manifest=json.loads(artifact.read_text(encoding='utf-8'))
    vertices,faces=load_obj(Path(manifest['official_mesh_path']))
    if not np.isfinite(vertices).all() or len(vertices)<100 or len(faces)<100:
        raise ValueError('Invalid official FIND mesh')
    vertices=vertices*297.
    import trimesh
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    winding_corrected=bool(mesh.volume<0)
    if winding_corrected:mesh.invert()
    mesh.export(output/'candidate_mm.obj')
    mesh.export(output/'candidate_mm.stl')
    metre=mesh.copy();metre.vertices=vertices*.001;metre.export(output/'candidate_metres.glb')
    write(output/'result.json',dict(chain_status='COMPLETE',
        metric_acceptance='PENDING_MULTIVIEW_QC',millimetre_accuracy='UNVERIFIED',
        independent_accuracy_validation='NO_GROUND_TRUTH',mesh_role='REJECTABLE_RESEARCH_CANDIDATE',
        scale_source='measured chess squares (10 mm) and ArUco corners of the four diamonds, joint B2 calibration',
        native_to_mm=297.,world=record['world'],calibration_model=record['calibration_model'],
        candidate_obj=str(output/'candidate_mm.obj'),candidate_glb=str(output/'candidate_metres.glb'),
        winding_corrected_for_right_foot_reflection=winding_corrected,
        vertices=len(vertices),faces=len(faces),diagnostic_extent_mm=np.ptp(vertices,axis=0).tolist(),
        foot_reference_dimensions_used=False,official_mesh_sha256=sha(Path(manifest['official_mesh_path'])),
        export_sha256={name:sha(output/name) for name in ('candidate_mm.obj','candidate_mm.stl','candidate_metres.glb')},
        limitations=['Printed-board uncertainty not supplied','Three poses only',
                     'Planar calibration is not a 3D foot accuracy certificate']))
    print('CHAIN_COMPLETE; accuracy and multiview QC remain unverified',flush=True)


if __name__=='__main__':
    main()
