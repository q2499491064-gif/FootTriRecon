"""Project-owned FIND fitting with fixed measured cameras and paper contact.

Official weights/code remain unchanged. Latent shape/pose and registration
are image-fitted variables, not measured physical dimensions. Every physical
length comes from the measured board and the serialized mm world.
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
from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences


def main():
    p=argparse.ArgumentParser();p.add_argument('--base-run',type=Path,required=True)
    p.add_argument('--contact-run',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=300);args=p.parse_args()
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
    optimizer=torch.optim.Adam([model.shapevec,model.posevec,variable],lr=.001)
    history=[];weight=10.
    for step in range(args.iterations):
        optimizer.zero_grad();xyz=fitted(all_points)
        data=torch.zeros((),device='cuda');offset=0
        for points,observed,r,t,k in evidence:
            n=len(points);cam=xyz[offset:offset+n]@r.T+t;offset+=n
            uv=cam[:,:2]/cam[:,2,None]@k[:2,:2].T+k[:2,2]
            # Approximate transverse 3D ray error in the fixed mm world.
            err=(uv-observed)*cam[:,2,None]/k[0,0]*297.
            data+=torch.nn.functional.huber_loss(err,torch.zeros_like(err),delta=3.)
        heights=xyz[offset:,2]*297.
        penetration=torch.relu(-heights)
        contact_loss=torch.zeros((),device='cuda')
        for indices in groups:
            h=heights[torch.from_numpy(indices).cuda()]
            lowest=torch.topk(h,max(2,int(len(h)*.01)),largest=False).values
            contact_loss+=(lowest**2).mean()
        physical=penetration.square().mean()+penetration.max().square()+contact_loss
        loss=data+weight*physical
        loss.backward();optimizer.step()
        if step%25==0 or step==args.iterations-1:
            row=dict(iteration=step,data_loss_mm2=float(data.detach()),physical_loss_mm2=float(physical.detach()),
                max_penetration_mm=float(penetration.max().detach()),contact_weight=weight)
            history.append(row);print(row,flush=True)
    with torch.no_grad():
        final=fitted(template[None]).cpu().numpy()*297.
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
        numerical_hyperparameters=dict(seed=20261010,learning_rate=.001,huber_delta_mm=3.,physical_weight=10.,
            provenance='optimizer choices; no parameter selected against foot GT; Huber scale near initial reprojection residuals'),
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
