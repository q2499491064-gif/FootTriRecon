"""Image-only contour ablation of the frozen foot, with measured cameras.

No foot dimensions are inputs. RGB-supported external edges replace the
unobserved mask cut across the leg. This diagnostic uses small affine shape
freedom; it is not a retrained network or an anatomical accuracy certificate.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.marked_a4.contour_evidence import extract_external_contour,project_mm,transform_in_foot_frame,projected_a4_region
from reconstruction.partial_a4.measurements import measure_planar_outline


def silhouette_points(vertices,mesh,camera):
    uv,_=project_mm(vertices,camera)
    raster=np.zeros((640,480),np.uint8)
    for f in mesh.faces:cv2.fillConvexPoly(raster,np.rint(uv[f]).astype(np.int32),1)
    contours,_=cv2.findContours(raster,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    boundary=np.zeros_like(raster);cv2.drawContours(boundary,contours,-1,1,1)
    distance=cv2.distanceTransform(1-boundary,cv2.DIST_L2,5)
    triangles=vertices[mesh.faces]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    center=np.asarray(camera['camera_center_mm'])
    front=np.einsum('ij,ij->i',normals,center-triangles.mean(axis=1))>0
    adjacency=mesh.face_adjacency
    indices=np.flatnonzero(front[adjacency[:,0]]!=front[adjacency[:,1]])
    edges=mesh.face_adjacency_edges[indices]
    lengths=np.linalg.norm(uv[edges[:,0]]-uv[edges[:,1]],axis=1)
    samples=[];fractions=[];edge_ids=[]
    for i,length in enumerate(lengths):
        amount=max(2,min(30,int(np.ceil(length*2))+1))
        alpha=np.linspace(0,1,amount)
        samples.append(vertices[edges[i,0]]*(1-alpha[:,None])+vertices[edges[i,1]]*alpha[:,None])
        fractions.extend(alpha);edge_ids.extend([i]*amount)
    points=np.concatenate(samples);screen,_=project_mm(points,camera)
    d=cv2.remap(distance,screen[:,0].astype(np.float32)[None],screen[:,1].astype(np.float32)[None],
                cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=640).ravel()
    valid=d<=1.5
    edge_ids=np.asarray(edge_ids)[valid];fractions=np.asarray(fractions)[valid]
    return screen[valid],edges[edge_ids],fractions,raster


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--audit-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--toc-weight',type=float,default=0.)
    parser.add_argument('--contact-mode',choices=['two_regions','one_contact'],default='one_contact')
    parser.add_argument('--view-poses',action='store_true')
    parser.add_argument('--source-mesh-mm',type=Path)
    parser.add_argument('--isotropic',action='store_true')
    parser.add_argument('--fixed-longitudinal-scale',type=float)
    parser.add_argument('--outer-iterations',type=int,default=18)
    args=parser.parse_args();run=args.run_dir.resolve();out=args.output_dir.resolve()
    if out.exists():raise ValueError('Use a fresh contour experiment directory')
    out.mkdir(parents=True)
    source=args.source_mesh_mm or run/'final/candidate_mm.obj';mesh=trimesh.load(source,process=False,force='mesh')
    vertices=np.asarray(mesh.vertices);pivot=np.median(vertices,axis=0)
    camera_record=json.loads((run/'base/camera_estimate.json').read_text());cameras=camera_record['views']
    measurement=measure_planar_outline(vertices);axis=np.asarray(measurement['longitudinal_axis_xy'])
    basis=np.array([[axis[1],axis[0],0],[-axis[0],axis[1],0],[0,0,1.]])
    along=(vertices-pivot)@basis[:,1]
    groups=[np.flatnonzero((along>=np.quantile(along,a))&(along<=np.quantile(along,b))) for a,b in ((0,.25),(.65,.92))]
    # Express contact penalty in pixel units using measured camera geometry.
    pixel_per_mm=np.mean([c['K'][0][0]/c['camera_center_mm'][2] for c in cameras.values()])
    observed={};dense={}
    for view in cameras:
        folder=run/'base/predictor/prediction'/view
        rgb=cv2.imread(str(folder/'rgb.png'))[:,:,::-1];mask=cv2.imread(str(folder/'mask.png'),0)
        edge=extract_external_contour(rgb,mask,projected_a4_region(cameras[view]));points=edge['points_px']
        # Keep alternating spatial contour blocks out of optimization.
        train=np.arange(len(points))//12%2==0
        observed[view]=dict(points=points,train=train)
        vis=rgb[:,:,::-1].copy()
        for p,accepted in zip(edge['original_contour_px'],edge['accepted']):
            cv2.circle(vis,tuple(p.astype(int)),1,(0,220,0) if accepted else (0,0,255),-1)
        cv2.imwrite(str(out/(view+'_external_evidence.png')),vis)
        (out/(view+'_external_evidence.json')).write_text(json.dumps(dict(
            accepted_points=int(len(points)),all_mask_contour_points=len(edge['accepted']),
            contrast_threshold=edge['otsu_contrast_threshold'],internal_cut_used=False,profile_method=edge['profile_method'],
            image_source=str(folder/'rgb.png')),indent=2),encoding='utf-8')
        data=np.load(args.audit_dir/(view+'_dense_evidence.npz'))
        dense[view]=dict(points=data['points_mm'],pixels=data['pixels'])
    params=np.zeros(21 if args.view_poses else 9);history=[]
    if args.fixed_longitudinal_scale is not None:
        if args.isotropic or args.fixed_longitudinal_scale<=0:raise ValueError('Positive affine longitudinal profile required')
        params[1]=np.log(args.fixed_longitudinal_scale)
    views=list(cameras)
    def transformed(points,p):
        global_params=p[:9].copy()
        if args.isotropic:global_params[:3]=p[0]
        return transform_in_foot_frame(points,global_params,basis,pivot)
    def rawposed(points,p,view):
        result=transformed(points,p)
        if args.view_poses and view!=views[0]:
            offset=9+(views.index(view)-1)*6;v=p[offset:offset+6]
            result=(result-pivot)@cv2.Rodrigues(v[:3])[0].T+pivot+v[3:]
        return result
    def posed(points,p,view):
        result=rawposed(points,p,view)
        if args.contact_mode=='one_contact':
            result[:,2]-=rawposed(vertices,p,view)[:,2].min()
        return result
    active=list(range(len(params)))
    if args.isotropic:active=[i for i in active if i not in (1,2)]
    if args.fixed_longitudinal_scale is not None:active=[i for i in active if i!=1]
    if args.contact_mode=='one_contact':active=[i for i in active if i not in (8,14,20)]
    for step in range(args.outer_iterations):
        matches={}
        for view,camera in cameras.items():
            current=posed(vertices,params,view)
            screen,edge,alpha,raster=silhouette_points(current,mesh,camera)
            distances,indices=cKDTree(screen).query(observed[view]['points'])
            edges=edge[indices];weights=alpha[indices]
            original=vertices[edges[:,0]]*(1-weights[:,None])+vertices[edges[:,1]]*weights[:,None]
            matches[view]=original
        def residual(p,training=True,physical=True):
            rows=[]
            for view,camera in cameras.items():
                points=observed[view]['points'];keep=observed[view]['train'] if training else ~observed[view]['train']
                uv,_=project_mm(posed(matches[view],p,view),camera)
                error=uv-points
                # Robustify actual image boundary mismatches, with 3 px search
                # support. This is numerical robustness, not a metric foot GT.
                norm=np.linalg.norm(error,axis=1);factor=np.sqrt(np.minimum(1.,3./np.maximum(norm,1e-8)))
                rows.append((error[keep]*factor[keep,None]/np.sqrt(keep.sum())).ravel())
                if args.toc_weight:
                    d=dense[view];uv,_=project_mm(posed(d['points'],p,view),camera)
                    keep2=np.arange(len(uv))%2==(0 if training else 1)
                    error=uv-d['pixels'];norm=np.linalg.norm(error,axis=1)
                    factor=np.sqrt(np.minimum(1.,3./np.maximum(norm,1e-8)))
                    rows.append((error[keep2]*factor[keep2,None]*np.sqrt(args.toc_weight/keep2.sum())).ravel())
            if physical:
                for view in (views if args.view_poses else views[:1]):
                    z=posed(vertices,p,view)[:,2]
                    rows.append(np.array([max(0.,-z.min())])*pixel_per_mm*20)
                    if args.contact_mode=='two_regions':
                        for indices in groups:
                            count=max(2,int(len(indices)*.01))
                            rows.append(np.sort(z[indices])[:count]*pixel_per_mm*5/np.sqrt(count))
                    else:
                        rows.append(np.array([z.min()])*pixel_per_mm*5)
            return np.concatenate(rows)
        before=np.linalg.norm(residual(params,False,False))
        def unpack(free):
            full=params.copy();full[active]=free;return full
        fitted=least_squares(lambda free:residual(unpack(free)),params[active],max_nfev=100,ftol=1e-7,xtol=1e-7)
        updated=unpack(fitted.x);change=float(np.linalg.norm(updated-params));params=updated
        after=np.linalg.norm(residual(params,False,False))
        dims=measure_planar_outline(posed(vertices,params,views[0]))
        row=dict(iteration=step,heldout_boundary_objective_before=float(before),heldout_boundary_objective_after=float(after),
                 foot_length_mm=dims['foot_length_mm'],foot_width_mm=dims['foot_width_mm'],parameter_change=change,
                 optimizer_success=bool(fitted.success),termination_status=int(fitted.status),
                 termination_message=str(fitted.message),first_order_optimality=float(fitted.optimality),
                 function_evaluations=int(fitted.nfev),training_residual_cost=float(fitted.cost))
        history.append(row);print(row,flush=True)
        if step>4 and change<1e-4:break
    final=posed(vertices,params,views[0]);result_mesh=trimesh.Trimesh(final,mesh.faces,process=False)
    result_mesh.export(out/'candidate_mm.obj');result_mesh.export(out/'candidate_mm.stl')
    metre=result_mesh.copy();metre.vertices*=.001;metre.export(out/'candidate_metres.glb')
    view_poses={}
    if args.view_poses:
        (out/'view_meshes').mkdir()
        for view in views:
            xyz=posed(vertices,params,view)
            trimesh.Trimesh(xyz,mesh.faces,process=False).export(out/'view_meshes'/(view+'_mm.obj'))
            offset=9+(views.index(view)-1)*6
            view_poses[view]=[0.]*6 if view==views[0] else params[offset:offset+6].tolist()
    (out/'camera_estimate.json').write_text(json.dumps(camera_record,indent=2),encoding='utf-8')
    result=dict(chain_status='CONTOUR_ABLATION_COMPLETE',base_run=str(run/'base'),
        candidate_obj=str(out/'candidate_mm.obj'),candidate_glb=str(out/'candidate_metres.glb'),
        optimizer_success=bool(fitted.success),history=history,parameters=params.tolist(),axis_scales=np.exp(np.repeat(params[0],3) if args.isotropic else params[:3]).tolist(),
        refinement='RGB external contour ICP with fixed measured cameras and affine foot-frame deformation',
        contact_mode=args.contact_mode,toc_weight=args.toc_weight,camera_modified=False,foot_reference_used=False,
        foot_poses_independently_estimated=args.view_poses,view_pose_parameters=view_poses,
        registration_model='similarity' if args.isotropic else 'affine foot-frame scales plus rigid pose',
        fixed_longitudinal_scale=args.fixed_longitudinal_scale,
        model_measurements=measure_planar_outline(final),max_penetration_mm=max(0.,float(-final[:,2].min())),
        source_mesh_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        accuracy='UNVERIFIED',formal_foot_measurements='DISABLED',metric_acceptance='PENDING_QC',
        numerical_hyperparameters=dict(contour_search_radius_px=12,paper_palette_match_radius_lab_codes=3,robust_error_scale_px=3,contact_pixel_per_mm=float(pixel_per_mm),
            nonpenetration_weight=20,contact_weight=5,source='computational choices; no foot GT used'),
        topology='frozen FIND; global affine correction, no network or latent retraining',optimality_proven=False)
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
