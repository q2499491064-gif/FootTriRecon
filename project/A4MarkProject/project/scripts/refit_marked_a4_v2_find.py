"""FIND refit with fixed measured cameras and paper contact, plus an optional normal term (C5 ablation).

Copy of ``refit_marked_a4_find.py`` (same data term on the TOC correspondences, same paper non-penetration / contact
terms, same seed and optimiser) with one optional addition: a **normal term** that compares the FOCUS predicted normals
with the normals of the fitted mesh, rendered into every view by PyTorch3D (face normals, nearest face), and is
restricted to the pixels the predictor is confident about (predicted normal uncertainty alpha < ``--alpha-max``
degrees, inside the predicted foot mask). ``--normal-weight 0`` (default) reproduces the legacy fit exactly.

Normal convention: FOCUS predictions are (x, y, -z) of the camera-frame normal in PyTorch3D axes (x left, y up,
z forward); rendered normals (barycentric interpolation of the vertex normals) are rotated into the same frame and
flipped to face the camera, so the mesh winding does not matter. Loss: weight * mean(1 - cos) over the confident pixels
that the mesh covers. The weight is set from the gradient balance at the start (see ``--normal-balance``).

The nine chosen values (seed, learning rate, Huber delta, physical weight) are unchanged from the legacy script; the
normal weight is a stated choice, not tuned on any reference size.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
import os
from pathlib import Path
import sys
import shutil
import hashlib
import cv2
import numpy as np
import torch
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.focus_find.validator import load_obj
from reconstruction.marked_a4.geometry import VIEWS
from reconstruction.marked_a4_v2_chain.heel_term import project as project_points
from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences

NORM_UNC_VMAX=45.0                       # FOCUS/toc_prediction/predict.py


def load_normal_evidence(base,cameras,alpha_max,device,scale=0.3):
    """Per view: predicted camera-frame normals (PyTorch3D axes), confident-pixel mask, and the PyTorch3D camera."""
    from pytorch3d.renderer import PerspectiveCameras
    axes=torch.diag(torch.tensor([-1.,-1.,1.],device=device))
    normals,selected,rows,count=[],[],[],[]
    for view in VIEWS:
        folder=base/'predictor/prediction'/view
        rgb=cv2.cvtColor(cv2.imread(str(folder/'normal.png')),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
        xyz=(rgb-.5)*2
        xyz[...,2]*=-1                                   # View.norm_xyz: invert z -> PyTorch3D camera frame
        xyz/=np.maximum(np.linalg.norm(xyz,axis=-1,keepdims=True),1e-9)
        mask=cv2.imread(str(folder/'mask.png'),cv2.IMREAD_UNCHANGED)
        mask=(mask[...,0] if mask.ndim==3 else mask)>0
        alpha=cv2.imread(str(folder/'norm_unc.png'),cv2.IMREAD_UNCHANGED)
        alpha=(alpha[...,0] if alpha.ndim==3 else alpha).astype(np.float32)/255.*NORM_UNC_VMAX
        keep=mask&(alpha<alpha_max)
        if scale!=1.0:                                  # render small (like FOUND, 192 x 144): fast and no bin overflow
            size=(int(round(xyz.shape[1]*scale)),int(round(xyz.shape[0]*scale)))
            xyz=cv2.resize(xyz,size,interpolation=cv2.INTER_NEAREST)
            keep=cv2.resize(keep.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
        normals.append(torch.from_numpy(xyz).to(device));selected.append(torch.from_numpy(keep).to(device))
        count.append(int(keep.sum()))
        c=cameras['views'][view]
        r=torch.tensor(c['rotation'],device=device,dtype=torch.float32);t=torch.tensor(c['translation'],device=device,dtype=torch.float32)
        rows.append((r.T@axes,axes@t,float(c['K'][0][0])*scale,(float(c['K'][0][2])+.5)*scale-.5,(float(c['K'][1][2])+.5)*scale-.5))
    height,width=normals[0].shape[:2]
    cams=PerspectiveCameras(device=device,R=torch.stack([x[0] for x in rows]),T=torch.stack([x[1] for x in rows]),
        focal_length=torch.tensor([[x[2],x[2]] for x in rows],device=device),
        principal_point=torch.tensor([[x[3],x[4]] for x in rows],device=device),in_ndc=False,
        image_size=torch.tensor([[height,width]]*len(rows),device=device))
    return dict(normals=torch.stack(normals),selected=torch.stack(selected),cameras=cams,rotation=torch.stack([x[0] for x in rows]),
                size=(height,width),pixels=count)


def normal_loss(vertices,faces,evidence):
    """Weighted-ready mean (1 - cos) between predicted and rendered normals over the confident covered pixels."""
    from pytorch3d.renderer import MeshRasterizer,RasterizationSettings
    from pytorch3d.structures import Meshes
    from pytorch3d.ops import interpolate_face_attributes
    views=len(evidence['normals'])
    meshes=Meshes(verts=[vertices]*views,faces=[faces]*views)
    rasterizer=MeshRasterizer(cameras=evidence['cameras'],
        raster_settings=RasterizationSettings(image_size=evidence['size'],blur_radius=0.0,faces_per_pixel=1,max_faces_per_bin=100000))
    fragments=rasterizer(meshes)
    pix=fragments.pix_to_face[...,0]                          # (V, H, W) packed face index, -1 = background
    # smooth, differentiable pixel normals: barycentric interpolation of the vertex normals (face normals alone give a
    # noisy, partly degenerate gradient on these meshes)
    vertex_normals=meshes.verts_normals_packed()
    world=interpolate_face_attributes(fragments.pix_to_face,fragments.bary_coords,vertex_normals[meshes.faces_packed()])[...,0,:]
    world=torch.nn.functional.normalize(world,dim=-1)
    camera=torch.einsum('vhwc,vcd->vhwd',world,evidence['rotation'])   # row-vector rotation into each camera frame
    camera=torch.where((camera[...,2:3]>0),-camera,camera)  # face the camera: forward component negative
    use=evidence['selected']&(pix>=0)
    if not use.any():
        return vertices.sum()*0,0
    cosine=(camera*evidence['normals']).sum(-1)[use]
    return (1-cosine).mean(),int(use.sum())


def main():
    p=argparse.ArgumentParser();p.add_argument('--base-run',type=Path,required=True)
    p.add_argument('--contact-run',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=300)
    p.add_argument('--normal-weight',type=float,default=0.0,help='0 = legacy fit without a normal term')
    p.add_argument('--normal-balance',type=float,default=0.0,
                   help='>0: set the normal weight at the start so that the normal gradient is this fraction of the data+physical '
                        'gradient (norm over the optimised parameters); overrides --normal-weight')
    p.add_argument('--normal-scale',type=float,default=0.3,help='render the normals at this fraction of the image size')
    p.add_argument('--view-poses',choices=['none','free','prior'],default='none',
                   help='H3: an own rigid foot pose (6 degrees of freedom) for the medial and the lateral view; none = the chain default '
                        '(one shared rigid transform); free = no prior; prior = Gaussian prior (--pose-sigma-mm, --pose-sigma-deg)')
    p.add_argument('--pose-sigma-mm',type=float,default=1.0)
    p.add_argument('--view-weights',type=float,nargs=3,default=[1.,1.,1.],metavar=('TOP','MEDIAL','LATERAL'),
                   help='weight of the TOC data term of each view (1 / sigma^2 down-weighting of views with an uncertain pose)')
    p.add_argument('--pose-sigma-deg',type=float,default=0.5)
    p.add_argument('--alpha-max',type=float,default=20.0,help='only pixels with predicted normal uncertainty below this (degrees)')
    p.add_argument('--heel-masks',type=Path,default=None,help='H2: zip with <group>/<view>.png foot + ankle + leg masks (SAM 2.1); enables the heel silhouette term')
    p.add_argument('--heel-weight',type=float,default=0.0,help='H2: weight of the heel silhouette term (0 = off unless --heel-balance is given)')
    p.add_argument('--heel-balance',type=float,default=0.0,
                   help='>0: set the heel weight at the start so that the heel gradient is this fraction of the data+physical gradient')
    p.add_argument('--heel-region',choices=['heel','foot'],default='heel',help='H2: vertices / contour the term acts on: the heel (rear 12 %) or the whole foot contour up to 90 mm above the sole')
    p.add_argument('--heel-window-px',type=int,default=30,help='radius (px, full resolution) of the heel window around the projected heel vertices')
    p.add_argument('--group-id',default=None,help='group id of the mask zip entries (default: read from ../input_manifest.json of the base run)')
    args=p.parse_args()
    base=args.base_run.resolve();contact=args.contact_run.resolve();out=args.output_dir.resolve()
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    focus=(Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime')
    os.chdir(focus);sys.path.insert(0,str(focus));sys.path.insert(0,str(focus/'FOCUS/utils/FOUND'))
    from FOCUS.utils.FOUND.FOUND.model import FIND
    from pytorch3d.transforms import Transform3d,euler_angles_to_matrix,axis_angle_to_matrix
    np.random.seed(20261010);torch.manual_seed(20261010);torch.cuda.manual_seed_all(20261010)
    model=FIND(str(focus/'data/find')).to('cuda')
    for param in model.model.parameters():param.requires_grad_(False)
    for key,filename in [('shapevec','shape.npy'),('posevec','pose.npy')]:
        getattr(model,key).data=torch.from_numpy(np.load(base/'focus_runtime'/filename)).cuda()[None]
    reg=torch.from_numpy(np.load(base/'focus_runtime/registration.npy')).cuda()[None]
    base_transform=Transform3d(device='cuda').scale(reg[:,6:]).rotate(euler_angles_to_matrix(reg[:,3:6],'XYZ')).translate(reg[:,:3])
    vertices,faces=load_obj(base/'candidate_mm.obj')
    center=torch.from_numpy(np.median(vertices,axis=0).astype(np.float32)/297).cuda()
    correction=np.array(json.loads((contact/'result.json').read_text())['refinement_parameters'])
    correction[3:6]/=297
    variable=torch.nn.Parameter(torch.from_numpy(correction.astype(np.float32)).cuda())
    template=model.model.template_verts.reshape(-1,3).detach()
    solefaces=np.load(focus/'data/find/templ_sole_faces.npy')
    soleidx=np.unique(faces[solefaces])
    # Sample the full topology for penetration, preserving every sole vertex.
    uniform=np.linspace(0,len(template)-1,5000).astype(int)
    support_idx=np.unique(np.r_[uniform,soleidx])
    supports=template[torch.from_numpy(support_idx).cuda()]
    base_support=vertices[support_idx]
    along=base_support[:,1]
    groups=[np.flatnonzero((along>=np.quantile(along,lo))&(along<=np.quantile(along,hi)))
            for lo,hi in ((0,.25),(.65,.92))]
    evidence=[]
    artifact=json.loads((base/'focus_runtime/artifact_manifest.json').read_text())
    cameras=json.loads((base/'camera_estimate.json').read_text())
    for view in VIEWS:
        folder=base/'predictor/prediction'/view
        objects,pixels,_=decode_toc_correspondences(folder/'toc.png',folder/'mask.png',
            np.array(artifact['find_template_bounds']['min']),np.array(artifact['find_template_bounds']['max']),max_points=1000)
        c=cameras['views'][view]
        evidence.append((torch.from_numpy(objects.astype(np.float32)).cuda(),torch.from_numpy(pixels.astype(np.float32)).cuda(),
            torch.tensor(c['rotation'],device='cuda'),torch.tensor(c['translation'],device='cuda'),torch.tensor(c['K'],device='cuda')))
    all_points=torch.cat([x[0] for x in evidence]+[supports])[None]
    normal_evidence=None;face_tensor=None
    normal_weight=args.normal_weight
    if args.normal_weight>0 or args.normal_balance>0:
        normal_evidence=load_normal_evidence(base,cameras,args.alpha_max,'cuda',args.normal_scale)
        face_tensor=torch.from_numpy(faces.astype(np.int64)).cuda()
        print('normal term: weight',normal_weight,'balance',args.normal_balance,'alpha <',args.alpha_max,'confident pixels per view (full resolution)',normal_evidence['pixels'],flush=True)
    heel_evidence=None;heel_weight=args.heel_weight
    def fitted(points):
        res=model.model(points,shapevec=model.shapevec,posevec=model.posevec,texvec=model.texvec)
        xyz=base_transform.transform_points(points+res['disp'])[0]
        return (xyz-center)*variable[6].exp()@axis_angle_to_matrix(variable[:3]).T+center+variable[3:6]
    # Check that the low-level model evaluation reproduces the stored official
    # vertex ordering before using topology or physical support evidence.
    with torch.no_grad():
        raw=model.model(template[None],shapevec=model.shapevec,posevec=model.posevec,texvec=model.texvec)
        baseline=base_transform.transform_points(template[None]+raw['disp'])[0].cpu().numpy()*297
        reproducibility=float(np.max(np.linalg.norm(baseline-vertices,axis=1)))
    if reproducibility>.02:
        raise ValueError(f'FIND evaluation/topology differs from official mesh: {reproducibility} mm')
    view_pose=torch.nn.Parameter(torch.zeros(len(VIEWS)-1,6,device='cuda')) if args.view_poses!='none' else None
    if args.heel_masks is not None and (args.heel_weight>0 or args.heel_balance>0):
        from reconstruction.marked_a4_v2_chain.heel_term import heel_indices,load_heel_evidence
        group_id=args.group_id or json.loads((base.parent/'input_manifest.json').read_text(encoding='utf-8'))['group_id']
        heel_idx=heel_indices(template.cpu().numpy(),args.heel_region)
        with torch.no_grad():
            initial=fitted(template[None])
        heel_idx_tensor=torch.from_numpy(heel_idx).cuda()
        heel_evidence=load_heel_evidence(args.heel_masks,group_id,cameras,VIEWS,initial[heel_idx_tensor].cpu().numpy(),'cuda',args.heel_window_px)
        print('heel term: group',group_id,'heel vertices',len(heel_idx),'contour points per view',heel_evidence['contour_points'],flush=True)
    optimizer=torch.optim.Adam([model.shapevec,model.posevec,variable]+([view_pose] if view_pose is not None else []),lr=.001)
    history=[];weight=10.
    for step in range(args.iterations):
        optimizer.zero_grad();xyz=fitted(all_points)
        data=torch.zeros((),device='cuda');offset=0
        for view_index,(points,observed,r,t,k) in enumerate(evidence):
            n=len(points);own=xyz[offset:offset+n];offset+=n
            if view_pose is not None and view_index>0:        # the foot of this view is moved rigidly about the foot centre
                own=(own-center)@axis_angle_to_matrix(view_pose[view_index-1,:3]).T+center+view_pose[view_index-1,3:]
            cam=own@r.T+t
            uv=cam[:,:2]/cam[:,2,None]@k[:2,:2].T+k[:2,2]
            # Approximate transverse 3D ray error in the fixed mm world.
            err=(uv-observed)*cam[:,2,None]/k[0,0]*297.
            data+=args.view_weights[view_index]*torch.nn.functional.huber_loss(err,torch.zeros_like(err),delta=3.)
        heights=xyz[offset:,2]*297.
        penetration=torch.relu(-heights)
        contact_loss=torch.zeros((),device='cuda')
        for indices in groups:
            h=heights[torch.from_numpy(indices).cuda()]
            lowest=torch.topk(h,max(2,int(len(h)*.01)),largest=False).values
            contact_loss+=(lowest**2).mean()
        physical=penetration.square().mean()+penetration.max().square()+contact_loss
        loss=data+weight*physical
        if args.view_poses=='prior':                             # translations in native units (mm / 297), rotations as axis-angle (rad)
            loss=loss+((view_pose[:,3:]*297./args.pose_sigma_mm)**2).sum()+((view_pose[:,:3]*57.29578/args.pose_sigma_deg)**2).sum()
        heel_value=torch.zeros((),device='cuda')
        if heel_evidence is not None:
            from reconstruction.marked_a4_v2_chain.heel_term import heel_loss
            heel_value,heel_stats=heel_loss(fitted(template[None]),heel_idx_tensor,heel_evidence)
            if step==0 and args.heel_balance>0:
                parameters=[model.shapevec,model.posevec,variable]
                g_data=torch.autograd.grad(loss,parameters,retain_graph=True)
                g_heel=torch.autograd.grad(heel_value,parameters,retain_graph=True)
                norm=lambda gs:float(torch.sqrt(sum((g**2).sum() for g in gs)))
                heel_weight=args.heel_balance*norm(g_data)/max(norm(g_heel),1e-12)
                print('heel weight set by gradient balance:',heel_weight,flush=True)
            loss=loss+heel_weight*heel_value
        normal_value=torch.zeros((),device='cuda');covered=0
        if normal_evidence is not None:
            normal_value,covered=normal_loss(fitted(template[None]),face_tensor,normal_evidence)
            if step==0 and args.normal_balance>0:
                parameters=[model.shapevec,model.posevec,variable]
                g_data=torch.autograd.grad(loss,parameters,retain_graph=True)
                g_normal=torch.autograd.grad(normal_value,parameters,retain_graph=True)
                norm=lambda gs:float(torch.sqrt(sum((g**2).sum() for g in gs)))
                normal_weight=args.normal_balance*norm(g_data)/max(norm(g_normal),1e-12)
                print('normal weight set by gradient balance:',normal_weight,flush=True)
            loss=loss+normal_weight*normal_value
        loss.backward();optimizer.step()
        if step%25==0 or step==args.iterations-1:
            row=dict(iteration=step,data_loss_mm2=float(data.detach()),physical_loss_mm2=float(physical.detach()),
                max_penetration_mm=float(penetration.max().detach()),contact_weight=weight,
                normal_loss_1mcos=float(normal_value.detach()),normal_pixels=covered,heel_loss=float(heel_value.detach()))
            history.append(row);print(row,flush=True)
    with torch.no_grad():
        final=fitted(template[None]).cpu().numpy()*297.
    heel_final=None
    if heel_evidence is not None:                      # diagnostics at the end: per-view contour reach and share of heel vertices outside the mask
        with torch.no_grad():
            final_value,heel_final=heel_loss(fitted(template[None]),heel_idx_tensor,heel_evidence)
        print('final heel loss',float(final_value),heel_final,flush=True)
        for item in heel_evidence['views']:
            image=np.zeros((*item['size'],3),np.uint8)
            image[item['sdf'].cpu().numpy()<=0]=(60,60,60)
            xyz_final=torch.from_numpy(final).cuda()/297.
            uv=project_points(xyz_final,item['k'],item['r'],item['t']).cpu().numpy()
            for x,y in np.round(uv).astype(int):
                if 0<=x<item['size'][1] and 0<=y<item['size'][0]:image[y,x]=(0,0,255)
            for x,y in item['contour'].cpu().numpy().astype(int):cv2.circle(image,(int(x),int(y)),2,(0,255,0),-1)
            cv2.imwrite(str(out/f"heel_debug_{item['view']}.png"),image)
    mesh=trimesh.Trimesh(final,faces,process=False)
    winding_corrected=bool(mesh.volume<0)
    if winding_corrected:mesh.invert()
    mesh.export(out/'candidate_mm.obj');mesh.export(out/'candidate_mm.stl')
    metre=mesh.copy();metre.vertices*=.001;metre.export(out/'candidate_metres.glb')
    np.save(out/'shape.npy',model.shapevec.detach().cpu().numpy());np.save(out/'pose.npy',model.posevec.detach().cpu().numpy())
    np.save(out/'correction.npy',variable.detach().cpu().numpy())
    shutil.copy2(base/'camera_estimate.json',out/'camera_estimate.json')
    result=json.loads((contact/'result.json').read_text());result.update(
        base_run=str(base),optimizer_success=True,refinement='fixed-camera FIND latent + registration fit with measured paper nonpenetration/contact',
        candidate_obj=str(out/'candidate_mm.obj'),candidate_glb=str(out/'candidate_metres.glb'),
        camera_modified=False,latent_modified=True,network_weights_modified=False,board_dimensions_modified=False,
        foot_reference_dimensions_used=False,history=history,iterations=args.iterations,
        view_poses=None if view_pose is None else dict(mode=args.view_poses,sigma_mm=args.pose_sigma_mm,sigma_deg=args.pose_sigma_deg,
            views=list(VIEWS[1:]),translation_mm=(view_pose[:,3:]*297.).detach().tolist(),rotation_deg=(view_pose[:,:3]*57.29578).detach().tolist()),
        normal_term=dict(weight=normal_weight,balance=args.normal_balance,render_scale=args.normal_scale,alpha_max_deg=args.alpha_max,
                         confident_pixels_per_view=None if normal_evidence is None else normal_evidence['pixels'],
                         loss='mean(1 - cos) over confident, covered pixels; mesh winding irrelevant (faces the camera)'),
        heel_term=None if heel_evidence is None else dict(weight=heel_weight,balance=args.heel_balance,region=args.heel_region,window_px=args.heel_window_px,
            contour_points_per_view=heel_evidence['contour_points'],masks=str(args.heel_masks),final_per_view=heel_final,
            loss='contour Chamfer in the image around the heel: mean relu(SDF - 1 px)^2 over heel vertices + mean truncated (25 px) squared distance '
                 'from the mask contour points in the heel window to the nearest projected mesh vertex, pixel^2, mean over views'),
        numerical_hyperparameters=dict(seed=20261010,learning_rate=.001,huber_delta_mm=3.,physical_weight=10.,
            normal_weight=normal_weight,view_weights=args.view_weights,
            provenance='optimizer choices; no parameter selected against foot GT; Huber scale near initial reprojection residuals; '
                       'the normal weight is a stated value, not tuned on any reference size'),
        baseline_vertex_reproduction_max_error_mm=reproducibility,
        winding_corrected_for_right_foot_reflection=winding_corrected,
        metric_acceptance='PENDING_QC',formal_foot_measurements='DISABLED',millimetre_accuracy='UNVERIFIED')
    result['export_sha256']={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
        for name in ('candidate_mm.obj','candidate_mm.stl','candidate_metres.glb')}
    result['diagnostic_extent_mm']=np.ptp(final,axis=0).tolist()
    result['optimizer_completion_status']='FIXED_ITERATION_BUDGET_COMPLETED'
    result['optimality_proven']=False
    result['correction_parameters_native']=variable.detach().cpu().numpy().tolist()
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('full mesh minz',final[:,2].min(),flush=True)


if __name__=='__main__':main()
