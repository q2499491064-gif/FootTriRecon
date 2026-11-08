"""Independent projection and export checks for marked-A4 candidates."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.focus_find.validator import load_obj
from reconstruction.a4_first.pipeline import _symmetric_epipolar_error
from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences
from reconstruction.partial_a4.measurements import measure_planar_outline
from reconstruction.partial_a4.geometry import initialize_plantar_plane
from reconstruction.partial_a4.optimizer import _contact_envelope_heights_mm
from reconstruction.marked_a4.geometry import VIEWS


def audit(run):
    result=json.loads((run/'result.json').read_text())
    base=Path(result.get('base_run',str(run)))
    record=json.loads((run/'camera_estimate.json').read_text())
    artifact=json.loads((base/'focus_runtime'/'artifact_manifest.json').read_text())
    vertices,faces=load_obj(run/'candidate_mm.obj')
    native=vertices/297.
    out=run/'qc';out.mkdir(exist_ok=True)
    contact=Image.new('RGB',(1440,640))
    decoded={};diagnostics={}
    for i,view in enumerate(VIEWS):
        camera=record['views'][view];k=np.array(camera['K']);r=np.array(camera['rotation']);t=np.array(camera['translation'])
        pred=base/'predictor'/'prediction'/view
        objects,pixels,dinfo=decode_toc_correspondences(pred/'toc.png',pred/'mask.png',
            np.array(artifact['find_template_bounds']['min']),np.array(artifact['find_template_bounds']['max']),max_points=4000)
        decoded[view]=(objects,pixels)
        cp=native@r.T+t
        positive=cp[:,2]>1e-6
        uv=(cp[:,:2]/cp[:,2,None])@k[:2,:2].T+k[:2,2]
        mask=np.zeros((640,480),np.uint8)
        for f in faces[np.all(positive[faces],axis=1)]:
            cv2.fillConvexPoly(mask,np.rint(uv[f]).astype(np.int32),255)
        observed=cv2.imread(str(pred/'mask.png'),0)>0
        predicted=mask>0
        count,_,stats,_=cv2.connectedComponentsWithStats(observed.astype(np.uint8))
        contour_o,_=cv2.findContours(observed.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        contour_p,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        rgb=cv2.imread(str(pred/'rgb.png'))
        cv2.drawContours(rgb,contour_o,-1,(0,220,0),2)
        cv2.drawContours(rgb,contour_p,-1,(0,0,255),1)
        cv2.putText(rgb,view,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
        cv2.imwrite(str(out/(view+'_overlay.png')),rgb)
        contact.paste(Image.fromarray(rgb[:,:,::-1]),(i*480,0))
        iou=np.sum(observed&predicted)/np.sum(observed|predicted)
        dist=cv2.distanceTransform((~observed).astype(np.uint8),cv2.DIST_L2,5)
        boundary=np.concatenate(contour_p).reshape(-1,2)
        distances=dist[boundary[:,1].clip(0,639),boundary[:,0].clip(0,479)]
        diagnostics[view]=dict(silhouette_iou=float(iou),mask_components=count-1,
            mask_component_areas_px=sorted(stats[1:,cv2.CC_STAT_AREA].tolist(),reverse=True),
            mesh_outline_outside_mask_p95_px=float(np.percentile(distances,95)),
            board_reprojection_rms_focus_px=camera['board_reprojection_rms_focus_px'],
            foreground_px=int(np.sum(observed)))
    contact.save(out/'multiview_contact.png')
    pairs={}
    for i,first in enumerate(VIEWS):
        for second in VIEWS[i+1:]:
            obj1,uv1=decoded[first];obj2,uv2=decoded[second]
            dd,ix=cKDTree(obj2).query(obj1)
            radius=.015*np.linalg.norm(np.ptp(np.vstack([obj1,obj2]),axis=0))
            keep=dd<=radius
            def camera(v):
                c=record['views'][v]
                return (np.array(c['rotation']),np.array(c['translation']),np.array(c['K']))
            error=_symmetric_epipolar_error(camera(first),camera(second),uv1[keep],uv2[ix[keep]])
            pairs[first+'+'+second]=dict(match_count=int(keep.sum()),
                median_symmetric_epipolar_error_px=error,
                matching_method='nearest TOC in FIND template; model-derived, not exact measured landmarks')
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    glb=trimesh.load(run/'candidate_metres.glb',force='scene')
    glbmesh=glb.to_geometry()
    dd,_=cKDTree(vertices).query(np.asarray(glbmesh.vertices)*1000)
    measurements=measure_planar_outline(vertices)
    threshold=.55
    fit_ok=all(x['silhouette_iou']>=threshold for x in diagnostics.values())
    camera_ok=all(x['board_reprojection_rms_focus_px']<=2 for x in diagnostics.values())
    mesh_ok=bool(mesh.is_watertight and len(mesh.split(only_watertight=False))==1)
    mesh_ok=bool(mesh_ok and mesh.is_winding_consistent and mesh.volume>0)
    penetration=float(max(0,-vertices[:,2].min()))
    physical_ok=penetration<=4.0
    sole=np.load(ROOT/'third_party/FOCUS/FOCUS-main/data/find/templ_sole_faces.npy')
    if len(vertices)==44395:
        plane=initialize_plantar_plane(vertices,np.unique(faces[sole]))
        heights=_contact_envelope_heights_mm(vertices,plane,np.zeros(3),np.array([0,0,1.]),1.)
        contact_rms=float(np.sqrt(np.mean(heights**2)))
        physical_ok=physical_ok and contact_rms<=4.
    else:
        contact_rms=None
    optimizer_ok=result.get('optimizer_success',True) is True
    qc=dict(views=diagnostics,epipolar_pairs=pairs,camera_projection_qc=camera_ok,
        shared_mesh_silhouette_qc=fit_ok,mesh_qc=mesh_ok,watertight=bool(mesh.is_watertight),
        outward_winding=bool(mesh.volume>0 and mesh.is_winding_consistent),
        silhouette_minimum_iou=threshold,threshold_source='existing reliable-view A4-first QC gate',
        glb_mm_roundtrip_max_error_mm=float(dd.max()),
        candidate_planar_dimensions=measurements,
        candidate_world_z_range_mm=[float(vertices[:,2].min()),float(vertices[:,2].max())],
        accuracy='UNVERIFIED',independent_accuracy='NO_GROUND_TRUTH',
        max_penetration_mm=penetration,nonpenetration_qc=physical_ok,
        heel_forefoot_contact_rms_mm=contact_rms,
        penetration_limit_mm=4.0,physical_threshold_source='existing partial-A4 FitConfig.max_contact_mm',
        optimizer_success=optimizer_ok,
        acceptance='REJECTED' if not (fit_ok and camera_ok and mesh_ok and physical_ok and optimizer_ok) else 'GEOMETRIC_QC_ONLY',
        foot_dimensions_publishable=False)
    (out/'qc.json').write_text(json.dumps(qc,indent=2),encoding='utf-8')
    result=json.loads((run/'result.json').read_text());result['metric_acceptance']=qc['acceptance']
    result['qc_path']=str(out/'qc.json');result['formal_foot_measurements']='DISABLED'
    (run/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(qc,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_dir',type=Path);args=p.parse_args();audit(args.run_dir)
