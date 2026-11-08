"""Fixed-camera FIND fit to lossless TOCs, normals and RGB external edges.

All physical scaling stays in the measured A4 world. The network is frozen.
The mask's artificial leg cut is not treated as an external object boundary.
Sparse raster/contour associations are refreshed between optimization blocks.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.marked_a4.contour_evidence import extract_external_contour,project_mm,projected_a4_region
from reconstruction.marked_a4.prediction_evidence import load_float_evidence,decode_float_toc
from reconstruction.marked_a4.surface_evidence import predicted_opencv_normals
from reconstruction.partial_a4.measurements import measure_planar_outline
from scripts.refit_marked_a4_contours import silhouette_points


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--float-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--normal-weight',type=float,default=1.);p.add_argument('--toc-weight',type=float,default=1.)
    p.add_argument('--blocks',type=int,default=8);p.add_argument('--steps',type=int,default=50)
    p.add_argument('--freeze-latents',action='store_true');p.add_argument('--view-poses',action='store_true');args=p.parse_args()
    run=args.run_dir.resolve();out=args.output_dir.resolve();floating=args.float_dir.resolve()
    if out.exists():raise ValueError('Fresh output required')
    out.mkdir(parents=True);start=time.time()
    focus=(Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime')
    os.chdir(focus);sys.path.insert(0,str(focus));sys.path.insert(0,str(focus/'FOCUS/utils/FOUND'))
    from FOCUS.utils.FOUND.FOUND.model import FIND
    from FOCUS.utils.normals import kappa_to_alpha
    from pytorch3d.transforms import Transform3d,euler_angles_to_matrix,axis_angle_to_matrix
    from pytorch3d.renderer import PerspectiveCameras,MeshRasterizer,RasterizationSettings
    from pytorch3d.structures import Meshes
    torch.manual_seed(20261010);np.random.seed(20261010)
    device='cuda'
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    model=FIND(str(focus/'data/find')).to(device)
    for param in model.model.parameters():param.requires_grad_(False)
    model.shapevec.data=tensor(np.load(run/'final/shape.npy')).reshape(1,-1)
    model.posevec.data=tensor(np.load(run/'final/pose.npy')).reshape(1,-1)
    reg=tensor(np.load(run/'base/focus_runtime/registration.npy')).reshape(1,-1)
    baseT=Transform3d(device=device).scale(reg[:,6:]).rotate(euler_angles_to_matrix(reg[:,3:6],'XYZ')).translate(reg[:,:3])
    old=tensor(np.load(run/'final/correction.npy'))
    rawmesh=trimesh.load(run/'base/candidate_mm.obj',process=False,force='mesh')
    oldcenter=tensor(np.median(rawmesh.vertices,axis=0)/297.)
    template=model.model.template_verts[0].detach();canonical=template.cpu().numpy()
    source=trimesh.load(run/'final/candidate_mm.obj',process=False,force='mesh');faces=np.asarray(source.faces)
    camrecord=json.loads((run/'base/camera_estimate.json').read_text());cams=camrecord['views'];views=list(cams)
    pivot=tensor(np.median(source.vertices,axis=0));a=np.array(measure_planar_outline(source.vertices)['longitudinal_axis_xy'])
    basis=tensor([[a[1],a[0],0],[-a[0],a[1],0],[0,0,1]])
    parameter=torch.nn.Parameter(torch.zeros(21 if args.view_poses else 9,device=device))
    def deformed(points):
        value=model.model(points[None],shapevec=model.shapevec,posevec=model.posevec,texvec=model.texvec)
        xyz=baseT.transform_points((points[None]+value['disp']))[0]
        xyz=((xyz-oldcenter)*old[6].exp()@axis_angle_to_matrix(old[:3]).T+oldcenter+old[3:6])*297.
        xyz=((xyz-pivot)@basis)*parameter[:3].exp()
        # Vertical translation is a gauge once analytic ground contact is used.
        translation=torch.cat([parameter[6:8],torch.zeros(1,device=device)])
        return xyz@basis.T@axis_angle_to_matrix(parameter[3:6]).T+pivot+translation
    def body_pose(xyz,view):
        if args.view_poses and view!=views[0]:
            offset=9+(views.index(view)-1)*6;v=parameter[offset:offset+6]
            translation=torch.cat([v[3:5],torch.zeros(1,device=device)])
            xyz=(xyz-pivot)@axis_angle_to_matrix(v[:3]).T+pivot+translation
        return xyz
    camera_t={v:(tensor(c['rotation']),tensor(c['translation'])*297.,tensor(c['K'])) for v,c in cams.items()}
    def project(xyz,v):
        r,t,k=camera_t[v];q=xyz@r.T+t
        return q[:,:2]/q[:,2,None]@k[:2,:2].T+k[:2,2]
    d=np.diag([-1.,-1.,1.])
    cameras=PerspectiveCameras(device=device,in_ndc=False,
        R=tensor(np.array([(d@np.array(c['rotation'])).T for c in cams.values()])),
        T=tensor(np.array([d@np.array(c['translation'])*297. for c in cams.values()])),
        focal_length=tensor([[c['K'][0][0],c['K'][1][1]] for c in cams.values()]),
        principal_point=tensor([[c['K'][0][2],c['K'][1][2]] for c in cams.values()]),
        image_size=tensor([[640,480]]*3))
    rasterizer=MeshRasterizer(cameras=cameras,raster_settings=RasterizationSettings(
        image_size=(640,480),blur_radius=0.,faces_per_pixel=1,max_faces_per_bin=100000))
    evidence={};all_tocs=[]
    bounds=json.loads((run/'base/focus_runtime/artifact_manifest.json').read_text())['find_template_bounds']
    for view in views:
        folder=run/'base/predictor/prediction'/view;data=load_float_evidence(floating/(view+'.npz'))
        mask=cv2.imread(str(folder/'mask.png'),0)>0
        edges=extract_external_contour((data['rgb']*255).astype(np.uint8),mask,projected_a4_region(cams[view]))
        points=edges['points_px'];train=np.arange(len(points))//12%2==0
        objects,pixels,std=decode_float_toc(data,mask,np.array(bounds['min']),np.array(bounds['max']),max_points=500)
        # Keep normalized TOCs as gradient variables, exactly as in FOCUS.
        toc=(objects-np.array(bounds['min']))/(np.array(bounds['max'])-np.array(bounds['min']))
        alpha=np.radians(kappa_to_alpha(data['normal_kappa'][0]))
        evidence[view]=dict(edges=points,edge_train=train,toc=tensor(toc).requires_grad_(),pixels=tensor(pixels),
            toc_std=tensor(std/(np.array(bounds['max'])-np.array(bounds['min']))),
            normal=predicted_opencv_normals(data['norm_rgb']),alpha=alpha,
            interior=cv2.erode(mask.astype(np.uint8),np.ones((7,7),np.uint8))>0)
        all_tocs.append(evidence[view]['toc'])
        (out/(view+'_edge_points.json')).write_text(json.dumps(dict(points_px=points.tolist(),training=train.tolist(),
            internal_mask_cut_used=False,profile_method=edges['profile_method'],
            search_radius_px=edges['pixel_search_radius'],background_chroma_median=edges['background_chroma_median'],
            background_chroma_sigma=edges['background_chroma_robust_sigma'],
            background_model=edges['background_model'],palette_color_count=edges['palette_color_count'])),encoding='utf-8')
    minimum=tensor(bounds['min']);span=tensor(np.array(bounds['max'])-np.array(bounds['min']))
    sole=np.unique(faces[np.load(focus/'data/find/templ_sole_faces.npy')])
    supports=np.unique(np.r_[sole,np.linspace(0,len(canonical)-1,4500).astype(int)])
    optimizer=torch.optim.Adam([parameter]+([] if args.freeze_latents else [model.shapevec,model.posevec]),lr=.001)
    history=[]
    for block in range(args.blocks):
        with torch.no_grad():
            full=deformed(template);full_views=[];world_views={}
            for view in views:
                value=body_pose(full,view);value=value-value[:,2].min()*tensor([0,0,1])
                full_views.append(value);world_views[view]=value.cpu().numpy()
            world=world_views[views[0]]
            fragments=rasterizer(Meshes(verts=full_views,faces=[torch.as_tensor(faces,device=device)]*3))
            visible=fragments.pix_to_face[...,0].cpu().numpy()
        # Include each current full mesh's actual lowest vertex; a broad
        # sample by itself is not a full-mesh nonpenetration proof.
        current_supports=np.unique(np.r_[supports,[np.argmin(world_views[v][:,2]) for v in views]])
        indices=list(current_supports);associations={}
        for vi,view in enumerate(views):
            e=evidence[view];uv,edge,alpha,raster=silhouette_points(world_views[view],source,cams[view])
            _,closest=cKDTree(uv).query(e['edges']);edge=edge[closest];alpha=alpha[closest]
            yy,xx=np.nonzero(e['interior']&(visible[vi]>=0))
            sel=np.linspace(0,len(xx)-1,min(800,len(xx))).astype(int);xx=xx[sel];yy=yy[sel]
            fi=visible[vi,yy,xx]-vi*len(faces)
            triangles=faces[fi];train=(xx//12+yy//12)%2==0
            associations[view]=dict(edge=edge,alpha=tensor(alpha),triangles=triangles,normal=tensor(e['normal'][yy,xx]),
                alpha_normal=tensor(e['alpha'][yy,xx]),normal_train=torch.as_tensor(train,device=device))
            indices.extend(edge.ravel());indices.extend(triangles.ravel())
        unique=np.unique(indices);lookup=np.full(len(canonical),-1,int);lookup[unique]=np.arange(len(unique))
        support_ids=torch.as_tensor(lookup[current_supports],device=device);points=template[torch.as_tensor(unique,device=device)]
        for v,a in associations.items():
            a['edge_ids']=torch.as_tensor(lookup[a['edge']],device=device)
            a['triangle_ids']=torch.as_tensor(lookup[a['triangles']],device=device)
        covariance={}
        for step in range(args.steps):
            optimizer.zero_grad()
            global_xyz=deformed(points)
            losses={'contour':torch.zeros((),device=device),'normal':torch.zeros((),device=device),'toc':torch.zeros((),device=device)}
            heldout={'contour':[], 'normal':[], 'toc':[]}
            for view in views:
                a=associations[view];e=evidence[view]
                xyz=body_pose(global_xyz,view);ground=xyz[support_ids,2].min();xyz=xyz-ground*tensor([0,0,1])
                edge_xyz=xyz[a['edge_ids']];q=edge_xyz[:,0]*(1-a['alpha'][:,None])+edge_xyz[:,1]*a['alpha'][:,None]
                err=project(q,view)-tensor(e['edges']);train=torch.as_tensor(e['edge_train'],device=device)
                losses['contour']+=torch.nn.functional.huber_loss(err[train]/3.,torch.zeros_like(err[train]),delta=1.)
                heldout['contour'].append(float(torch.linalg.norm(err[~train],dim=1).median().detach()))
                triangles=xyz[a['triangle_ids']];n=torch.nn.functional.normalize(torch.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0],dim=1),dim=1)
                n=n@camera_t[view][0].T;cos=(n*a['normal']).sum(1).clamp(-.999999,.999999)
                angle=torch.acos(cos);nt=a['normal_train']
                losses['normal']+=torch.nn.functional.huber_loss(angle[nt]/a['alpha_normal'][nt].clamp(min=.02),torch.zeros_like(angle[nt]),delta=1.)
                heldout['normal'].append(float(torch.rad2deg(angle[~nt]).median().detach()))
                toc=e['toc'];tocxyz=body_pose(deformed(toc*span+minimum),view)-ground*tensor([0,0,1]);uvtoc=project(tocxyz,view)
                if step==0:
                    jac=[]
                    for j in range(2):
                        jac.append(torch.autograd.grad(uvtoc[:,j].sum(),toc,retain_graph=True)[0])
                    jac=torch.stack(jac,dim=1).detach();cov=(jac*e['toc_std'][:,None]**2)@jac.transpose(1,2)
                    # One pixel numerical localization floor; not a measured sensor variance.
                    cov+=torch.eye(2,device=device)[None];covariance[view]=torch.linalg.cholesky(cov)
                whitened=torch.linalg.solve_triangular(covariance[view],(uvtoc-e['pixels'])[:,:,None],upper=False)[:,:,0]
                tt=torch.arange(len(toc),device=device)%2==0
                losses['toc']+=torch.nn.functional.huber_loss(whitened[tt],torch.zeros_like(whitened[tt]),delta=1.)
                heldout['toc'].append(float(torch.linalg.norm(uvtoc[~tt]-e['pixels'][~tt],dim=1).median().detach()))
            loss=losses['contour']+args.normal_weight*losses['normal']+args.toc_weight*losses['toc']
            loss.backward();optimizer.step()
            if step==0 or step==args.steps-1:
                row=dict(block=block,step=step,losses={k:float(v.detach()) for k,v in losses.items()},heldout_medians=heldout)
                history.append(row);print(row,flush=True)
        with torch.no_grad():
            full=body_pose(deformed(template),views[0]);full=full-full[:,2].min()*tensor([0,0,1]);world=full.cpu().numpy()
            dims=measure_planar_outline(world)
        print(dict(block=block,foot_length_mm=dims['foot_length_mm'],foot_width_mm=dims['foot_width_mm']),flush=True)
    mesh=trimesh.Trimesh(world,faces,process=False);mesh.export(out/'candidate_mm.obj');mesh.export(out/'candidate_mm.stl')
    metre=mesh.copy();metre.vertices*=.001;metre.export(out/'candidate_metres.glb')
    for key in ('shapevec','posevec'):np.save(out/(key+'.npy'),getattr(model,key).detach().cpu().numpy())
    np.save(out/'correction.npy',parameter.detach().cpu().numpy())
    if args.view_poses:
        (out/'view_meshes').mkdir()
        with torch.no_grad():
            for view in views:
                full=body_pose(deformed(template),view);full-=full[:,2].min()*tensor([0,0,1])
                trimesh.Trimesh(full.cpu().numpy(),faces,process=False).export(out/'view_meshes'/(view+'_mm.obj'))
    (out/'camera_estimate.json').write_text(json.dumps(camrecord,indent=2),encoding='utf-8')
    result=dict(chain_status='SURFACE_FIT_COMPLETED',optimizer_completion='FIXED_BLOCK_BUDGET',optimality_proven=False,
        candidate_obj=str(out/'candidate_mm.obj'),candidate_glb=str(out/'candidate_metres.glb'),
        method='FIND latents and affine registration; lossless TOCs, predicted normals, RGB external edges',
        model_measurements=measure_planar_outline(world),history=history,
        parameters=parameter.detach().cpu().tolist(),normal_weight=args.normal_weight,toc_weight=args.toc_weight,
        parameter_gauge_indices_fixed_zero=[8,14,20] if args.view_poses else [8],
        camera_modified=False,network_modified=False,reference_dimensions_used=False,shared_foot_pose=not args.view_poses,
        ground_contact='estimated lowest surface touching recovered paper plane; no imposed rear/forefoot contact regions',
        max_penetration_mm=max(0.,float(-world[:,2].min())),elapsed_seconds=time.time()-start,
        numerical_choices=dict(seed=20261010,lr=.001,robust_contour_scale_px=3,normal_alpha_floor_rad=.02,
            covariance_localization_floor_px2=1,edge_search_radius_px=12,paper_palette_match_radius_lab_codes=3,
            chroma_selection_minimum_lab_codes=2,background_neutral_band_robust_sigma_multiple=3,
            source='computational choices, no physical foot GT'),
        status='DIAGNOSTIC_CANDIDATE',metric_acceptance='UNVERIFIED',formal_measurements='DISABLED',accuracy='UNVERIFIED',
        export_sha256={f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in ('candidate_mm.obj','candidate_mm.stl','candidate_metres.glb')})
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
