"""Constrained, image-only registration of a frozen FIND shape above A4 (C5 version of ``refine_marked_a4_contact.py``).

No camera, board dimensions, network, checkpoint or latent shape is changed.
This diagnoses the missing physical non-penetration condition in FOCUS-O.

Difference to the legacy script: the final gate flags instead of rejecting. ``result.json`` gets ``contact_qc`` (optimizer
success / message / iterations, minimum world z, penetration, ``penetration_fail`` (= ``contact_fail``: geometry), the separate
``optimizer_not_converged``, ``hard_fail``, ``legacy_gate_would_reject``) and the mesh is always written; only penetration deeper than ``--hard-fail-mm`` stops the chain.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import hashlib
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import torch
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.focus_find.validator import load_obj
from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences
from reconstruction.marked_a4.geometry import VIEWS


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--tol-k',type=float,default=3.,help='flag threshold for penetration = tol-k x max(sigma_plane, plane-floor-mm)')
    p.add_argument('--plane-floor-mm',type=float,default=.4,
                   help='floor of the plane uncertainty: the Monte Carlo value covers the triangulation only, not paper flatness, thickness or contact deformation')
    p.add_argument('--tol-mm',type=float,default=None,help='explicit flag threshold, overrides the formula (default: formula, 1.2 mm while sigma_plane <= 0.4 mm)')
    p.add_argument('--hard-fail-mm',type=float,default=5.,help='penetration deeper than this stops the chain (fixed value)')
    p.add_argument('--sigma-plane-mm',type=float,default=.4,
                   help='height uncertainty of the paper plane (default 0.4 mm; the per-group Monte Carlo value when known)')
    p.add_argument('--view-weights',type=float,nargs=3,default=[1.,1.,1.],metavar=('TOP','MEDIAL','LATERAL'),
                   help='weight of the dense data term of each view (1 / sigma^2 down-weighting of views with an uncertain pose)')
    args=p.parse_args()
    args.penetration_tol_mm=args.tol_mm if args.tol_mm is not None else args.tol_k*max(args.sigma_plane_mm,args.plane_floor_mm)
    view_weight=dict(zip(VIEWS,args.view_weights))
    run=args.run_dir.resolve();out=args.output_dir.resolve()
    if out.exists():
        raise ValueError('Refinement requires a fresh output directory')
    out.mkdir(parents=True)
    focus=(Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime')
    os.chdir(focus);sys.path.insert(0,str(focus))
    sys.path.insert(0,str(focus/'FOCUS/utils/FOUND'))
    from FOCUS.utils.FOUND.FOUND.model import FIND
    from pytorch3d.transforms import Transform3d,euler_angles_to_matrix
    model=FIND(str(focus/'data/find')).to('cuda')
    for key,filename in [('shapevec','shape.npy'),('posevec','pose.npy')]:
        getattr(model,key).data=torch.from_numpy(np.load(run/'focus_runtime'/filename)).cuda()[None]
    reg=torch.from_numpy(np.load(run/'focus_runtime'/'registration.npy')).cuda()[None]
    transform=Transform3d(device='cuda').scale(reg[:,6:]).rotate(euler_angles_to_matrix(reg[:,3:6],'XYZ')).translate(reg[:,:3])
    artifact=json.loads((run/'focus_runtime/artifact_manifest.json').read_text())
    cameras=json.loads((run/'camera_estimate.json').read_text())
    vertices,faces=load_obj(run/'candidate_mm.obj');center=np.median(vertices,axis=0)
    evidence={}
    for view in VIEWS:
        folder=run/'predictor/prediction'/view
        obj,pix,_=decode_toc_correspondences(folder/'toc.png',folder/'mask.png',
            np.array(artifact['find_template_bounds']['min']),np.array(artifact['find_template_bounds']['max']),max_points=1000)
        with torch.no_grad():
            x=torch.from_numpy(obj.astype(np.float32)).cuda()[None]
            res=model.model(x,shapevec=model.shapevec,posevec=model.posevec,texvec=model.texvec)
            points=transform.transform_points(x+res['disp'])[0].cpu().numpy()*297.
        c=cameras['views'][view]
        observed=cv2.imread(str(folder/'mask.png'),0)>0
        distance=cv2.distanceTransform((~observed).astype(np.uint8),cv2.DIST_L2,5)
        evidence[view]=dict(points=points,pixels=pix,r=np.array(c['rotation']),
            t=np.array(c['translation'])*297.,k=np.array(c['K']),distance=distance)
    masked=np.load(focus/'data/find/templ_masked_faces.npy')
    footfaces=np.setdiff1d(np.arange(len(faces)),masked)
    valid=np.unique(faces[footfaces]);sample=valid[np.linspace(0,len(valid)-1,2500).astype(int)]
    def apply(points,x):
        rotation=cv2.Rodrigues(x[:3])[0]
        return ((points-center)*np.exp(x[6]))@rotation.T+center+x[3:6]
    def project(points,e):
        c=points@e['r'].T+e['t']
        return c[:,:2]/c[:,2,None]@e['k'][:2,:2].T+e['k'][:2,2],c[:,2]/e['k'][0,0]
    def objective(x,detail=False):
        transformed=apply(vertices[sample],x)
        values={}
        total=0.
        for view,e in evidence.items():
            uv,mmperpx=project(apply(e['points'],x),e)
            error=np.linalg.norm(uv-e['pixels'],axis=1)*mmperpx
            # Huber scale is measured from initial model reprojection residuals,
            # not chosen by comparison with any real foot dimensions.
            delta=e['huber_mm']
            robust=np.where(error<=delta,error**2,2*delta*error-delta**2)
            dense=float(robust.mean())
            uv,sizes=project(transformed,e)
            dist=cv2.remap(e['distance'],uv[:,0].astype(np.float32)[None],
                uv[:,1].astype(np.float32)[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=640).ravel()
            outside=float(np.mean((dist*sizes)**2))
            values[view]=dict(dense_huber_mean_mm2=dense,mean_reprojection_mm=float(error.mean()),
                median_reprojection_mm=float(np.median(error)),silhouette_outside_mean_mm2=outside)
            # The FOCUS mask cuts off the ankle, while FIND is a closed mesh
            # including an ankle cap. Penalizing all projected surface samples
            # outside that mask spuriously shrinks the whole foot. Keep that
            # quantity diagnostic until a topology-safe mask boundary exists.
            total+=view_weight[view]*dense
        return values if detail else total
    for e in evidence.values():
        uv,mmperpx=project(e['points'],e)
        e['huber_mm']=float(np.median(np.linalg.norm(uv-e['pixels'],axis=1)*mmperpx))
    before=objective(np.zeros(7),True)
    # Separate smooth inequalities avoid a nonsmooth min(vertex_z) switching
    # its active vertex and stalling SLSQP.
    constraints=[dict(type='ineq',fun=lambda x:apply(vertices,x)[:,2]+.01)]
    result=minimize(objective,np.zeros(7),method='SLSQP',constraints=constraints,
        options=dict(maxiter=200,ftol=1e-8,eps=1e-5))
    fitted=apply(vertices,result.x)
    print(result.success,result.message,'minz',fitted[:,2].min(),'x',result.x,flush=True)
    print('before',before,'after',objective(result.x,True),flush=True)
    for name in ('camera_estimate.json','result.json'):
        shutil.copy2(run/name,out/name)
    # Keep all inputs/predictions/parameters linked to their actual base run.
    # Directory links are unnecessary: the audit reads an explicit base path.
    metadata=json.loads((out/'result.json').read_text());metadata.update(
        base_run=str(run),refinement='image-only constrained similarity of frozen FIND shape',
        formal_foot_measurements='DISABLED',metric_acceptance='PENDING_MULTIVIEW_QC',
        optimizer_success=bool(result.success),refinement_parameters=result.x.tolist(),
        before_fit=before,after_fit=objective(result.x,True),
        constraint='all mesh vertices z >= -0.01 mm in fixed measured A4 world',
        camera_modified=False,board_dimensions_modified=False,latent_modified=False,
        foot_reference_dimensions_used=False,
        optimizer_message=str(result.message),min_world_z_mm=float(fitted[:,2].min()))
    metadata['objective']='equal-per-view Huber dense reprojection in approximate mm; hard nonpenetration; silhouette diagnostic only'
    metadata['candidate_obj']=str(out/'candidate_mm.obj')
    metadata['candidate_glb']=str(out/'candidate_metres.glb')
    (out/'result.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    mesh=trimesh.Trimesh(fitted,faces,process=False)
    if mesh.volume<0:mesh.invert()
    mesh.export(out/'candidate_mm.obj');mesh.export(out/'candidate_mm.stl')
    metre=mesh.copy();metre.vertices*=.001;metre.export(out/'candidate_metres.glb')
    metadata['export_sha256']={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
        for name in ('candidate_mm.obj','candidate_mm.stl','candidate_metres.glb')}
    metadata['diagnostic_extent_mm']=np.ptp(fitted,axis=0).tolist()
    # C5 ruling: the gate flags, it does not drop the candidate. Only a clear geometric failure is a hard failure.
    minimum_z=float(fitted[:,2].min())
    metadata['contact_qc']=dict(
        optimizer_success=bool(result.success),optimizer_message=str(result.message),iterations=int(result.nit),
        iteration_limit=('Iteration limit' in str(result.message)),min_world_z_mm=minimum_z,
        penetration_mm=float(max(0.,-minimum_z)),penetration_tolerance_mm=args.penetration_tol_mm,
        sigma_plane_mm=args.sigma_plane_mm,view_weights=args.view_weights,penetration_fail=bool(minimum_z<-args.penetration_tol_mm),
        contact_fail=bool(minimum_z<-args.penetration_tol_mm),optimizer_not_converged=not bool(result.success),
        hard_fail_penetration_mm=args.hard_fail_mm,hard_fail=bool(minimum_z<-args.hard_fail_mm),
        legacy_gate_would_reject=bool((not result.success) or minimum_z<-.02))
    (out/'result.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('contact_qc',json.dumps(metadata['contact_qc']),flush=True)
    if metadata['contact_qc']['hard_fail']:
        raise RuntimeError(f'Hard geometric failure: mesh {-minimum_z:.2f} mm below the paper (limit {args.hard_fail_mm} mm)')


if __name__=='__main__':
    main()
