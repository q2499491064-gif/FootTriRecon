"""Read-only candidate comparison, fresh diagnostics; never reads foot GT."""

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
from scipy.spatial import cKDTree
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.marked_a4.contour_evidence import extract_external_contour,project_mm,projected_a4_region
from reconstruction.marked_a4.prediction_evidence import load_float_evidence
from reconstruction.partial_a4.measurements import measure_planar_outline
from reconstruction.partial_a4.geometry import initialize_plantar_plane
from reconstruction.partial_a4.optimizer import _contact_envelope_heights_mm


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    root=args.root.resolve();old=root/'delivery';out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((old/'prediction_frozen.json').read_text())
    closure={name:sha(old/name)==digest for name,digest in frozen['frozen_output_sha256'].items()}
    original={view:sha(Path(record['source']))==record['sha256'] for view,record in frozen['input'].items()}
    if not all(closure.values()) or not all(original.values()):raise ValueError('Original input/prediction changed')
    cams=json.loads((old/'base/camera_estimate.json').read_text())['views']
    observations={};uncertainty={}
    for view in cams:
        pred=old/'base/predictor/prediction'/view;rgb=cv2.imread(str(pred/'rgb.png'))
        mask=cv2.imread(str(pred/'mask.png'),0)>0
        external=extract_external_contour(rgb[:,:,::-1],mask,projected_a4_region(cams[view]))
        observations[view]=dict(rgb=rgb,mask=mask,points=external['points_px'],train=np.arange(len(external['points_px']))//12%2==0)
        floating=load_float_evidence(root/'length_float_predictions'/(view+'.npz'))
        std=floating['toc_std'][mask];stored=cv2.imread(str(pred/'toc_unc.png'))[:,:,::-1][mask]/255.*.05
        overflow=std>.05;ratio=std/np.maximum(stored,.05/255.)
        uncertainty[view]=dict(overflow_component_fraction=float(overflow.mean()),
            pixels_with_any_overflow_fraction=float(overflow.any(1).mean()),
            uncertainty_understatement_on_overflow_percentiles=np.percentile(ratio[overflow],[0,50,90,100]).tolist(),
            toc_quantization_max=float(np.abs(floating['toc'][mask]-cv2.imread(str(pred/'toc.png'))[:,:,::-1][mask]/255.).max()))
    sole=np.load((Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime/data/find/templ_sole_faces.npy'))
    names=['delivery/base','delivery/final','length_float_baseline','length_contour_onecontact',
        'length_contour_viewposes','length_uniform_contours','length_uniform_viewposes','length_surface_v1',
        'length_surface_viewposes','length_surface_no_toc','length_surface_rgb_only','length_surface_repair_v2']
    names += [str(path.relative_to(root)) for path in sorted((root/'length_profile').glob('scale_*')) if path.is_dir()]
    records={}
    for name in names:
        folder=root/name
        if not (folder/'candidate_mm.obj').exists():continue
        mesh=trimesh.load(folder/'candidate_mm.obj',force='mesh',process=False);xyz=np.asarray(mesh.vertices)
        planar=measure_planar_outline(xyz);plane=initialize_plantar_plane(xyz,np.unique(mesh.faces[sole]))
        sole_dims=measure_planar_outline((xyz-plane.origin)@plane.basis)
        world_ground=_contact_envelope_heights_mm(xyz,plane,np.zeros(3),np.array([0,0,1.]),1.)
        norm=plane.basis[:,2];view_rows={}
        result=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
        for view,camera in cams.items():
            path=folder/'view_meshes'/(view+'_mm.obj')
            posed=trimesh.load(path,force='mesh',process=False) if path.exists() else mesh
            points=np.asarray(posed.vertices);uv,depth=project_mm(points,camera)
            raster=np.zeros((640,480),np.uint8)
            for face in posed.faces[np.all(depth[posed.faces]>0,axis=1)]:cv2.fillConvexPoly(raster,np.rint(uv[face]).astype(np.int32),1)
            contours,_=cv2.findContours(raster,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            boundary=np.concatenate(contours).reshape(-1,2);data=observations[view]
            distance,_=cKDTree(boundary).query(data['points']);heldout=distance[~data['train']]
            posplane=initialize_plantar_plane(points,np.unique(posed.faces[sole]))
            contact=_contact_envelope_heights_mm(points,posplane,np.zeros(3),np.array([0,0,1.]),1.)
            row=dict(external_rgb_boundary_median_px=float(np.median(distance)),
                reserved_boundary_median_px=float(np.median(heldout)),reserved_boundary_p95_px=float(np.percentile(heldout,95)),
                all_boundary_points=len(distance),reserved_boundary_points=len(heldout),
                penetration_mm=max(0.,float(-points[:,2].min())),contact_rms_mm=float(np.sqrt(np.mean(contact**2))),
                whole_mask_iou=float(np.sum(data['mask']&(raster>0))/np.sum(data['mask']|(raster>0))))
            view_rows[view]=row
            if name in ('delivery/final','length_surface_viewposes','length_surface_no_toc','length_surface_rgb_only','length_surface_repair_v2'):
                image=data['rgb'].copy();cv2.drawContours(image,contours,-1,(0,0,255),1)
                for point in data['points']:cv2.circle(image,tuple(np.rint(point).astype(int)),1,(0,220,0),-1)
                target=out/name.replace('/','_');target.mkdir(exist_ok=True)
                cv2.imwrite(str(target/(view+'_overlay.png')),image)
        glb=trimesh.load(folder/'candidate_metres.glb',force='scene').to_geometry()
        roundtrip,_=cKDTree(xyz).query(np.asarray(glb.vertices)*1000.)
        row=dict(planar_length_mm=planar['foot_length_mm'],planar_width_mm=planar['foot_width_mm'],
            sole_plane_length_mm=sole_dims['foot_length_mm'],sole_plane_width_mm=sole_dims['foot_width_mm'],
            sole_to_paper_tilt_degrees=float(np.degrees(np.arccos(abs(norm[2])))),
            contact_rms_mm=float(np.sqrt(np.mean(world_ground**2))),
            world_z_range_mm=[float(xyz[:,2].min()),float(xyz[:,2].max())],
            watertight=bool(mesh.is_watertight),components=len(mesh.split(only_watertight=False)),
            outward=bool(mesh.volume>0 and mesh.is_winding_consistent),
            glb_roundtrip_max_mm=float(roundtrip.max()),views=view_rows,
            physical_contact_qc=all(v['contact_rms_mm']<=4 and v['penetration_mm']<=4 for v in view_rows.values()),
            mesh_sha256=sha(folder/'candidate_mm.obj'),path=str(folder))
        if result.get('history') and 'losses' in result['history'][-1]:row['surface_objective_history_endpoint']=result['history'][-1]
        if (folder/'shapevec.npy').exists():
            row['shape_latent_norm']=float(np.linalg.norm(np.load(folder/'shapevec.npy')))
            row['pose_latent_norm']=float(np.linalg.norm(np.load(folder/'posevec.npy')))
        records[name]=row
        print(name,round(row['planar_length_mm'],3),round(row['planar_width_mm'],3),row['physical_contact_qc'],flush=True)
    payload=dict(original_output_hashes=closure,original_input_hashes=original,uncertainty_serialization=uncertainty,
        candidates=records,reference_values_used=False,accuracy='UNVERIFIED',
        caveat='reserved image samples are internal fit diagnostics, not independent anatomical accuracy validation',
        contact_qc_source='existing 4 mm partial-A4 physical guard, not relaxed',
        image_evidence_source='actual RGB-supported NN boundary; internal leg cut excluded')
    (out/'comparison.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')


if __name__=='__main__':main()
