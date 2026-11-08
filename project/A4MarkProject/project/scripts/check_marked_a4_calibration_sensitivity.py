"""Propagate fitted calibration alternatives to off-plane 3D points.

This is conditional sensitivity using synthetic reprojections of the frozen
candidate. It is not an independent accuracy or full uncertainty measurement.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.focus_find.validator import load_obj
from reconstruction.marked_a4.geometry import VIEWS
from reconstruction.partial_a4.measurements import measure_planar_outline


def main(calibration_path,run,output):
    calibration=json.loads(calibration_path.read_text());record=json.loads((run/'camera_estimate.json').read_text())
    mesh,_=load_obj(run/'candidate_mm.obj')
    sampled=mesh[np.linspace(0,len(mesh)-1,2000).astype(int)]
    objects=sampled@np.diag([1,-1,-1])+np.array([105,148.5,0])
    chosen=record['calibration'];k=np.array(chosen['K']);d=np.array(chosen['distortion'])
    uv=[]
    for pose in chosen['per_view']:
        uv.append(cv2.projectPoints(objects,np.array(pose['rvec']),np.array(pose['t_mm']),k,d)[0].reshape(-1,2))
    variants={name:(r['K'],r['distortion']) for name,r in calibration['models'].items()}
    selected=calibration['models'][record['calibration_model']]
    variants.update({f'leave_corner_{i}':(r['K'],r['distortion']) for i,r in enumerate(selected['heldout_corner_folds'])})
    rows={}
    for name,(intrinsic,distortion) in variants.items():
        ki=np.array(intrinsic);di=np.array(distortion);equations=[]
        for view,pixels in zip(VIEWS,uv):
            obs=calibration['observations'][view]
            ok,rv,t=cv2.solvePnP(np.array(obs['object_points_mm']),np.array(obs['image_points_px']),ki,di)
            if not ok:
                raise ValueError('Alternative calibration PnP failed')
            projection=np.column_stack([cv2.Rodrigues(rv)[0],t])
            normalized=cv2.undistortPoints(pixels[:,None],ki,di).reshape(-1,2)
            equations.extend([normalized[:,0,None]*projection[2]-projection[0],
                              normalized[:,1,None]*projection[2]-projection[1]])
        matrices=np.stack(equations,axis=1)
        _,_,vh=np.linalg.svd(matrices,full_matrices=False)
        homogeneous=vh[:,-1];xyz=homogeneous[:,:3]/homogeneous[:,3,None]
        world=(xyz-np.array([105,148.5,0]))@np.diag([1,-1,-1])
        distances=np.linalg.norm(world-sampled,axis=1)
        rows[name]=dict(point_displacement_median_mm=float(np.median(distances)),
                       point_displacement_p95_mm=float(np.percentile(distances,95)),
                       point_displacement_max_mm=float(distances.max()),
                       sampled_planar_spans_mm=measure_planar_outline(world))
    report=dict(method='reproject frozen candidate with chosen raw calibration, triangulate with alternatives anchored to observed board',
        interpretation='CONDITIONAL_SENSITIVITY_ONLY',GT_used=False,
        full_uncertainty_budget=False,unknown=['print measurement uncertainty','target planarity','focus breathing','mask and learned TOC systematic bias'],
        variants=rows)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({name:{k:v for k,v in x.items() if k!='sampled_planar_spans_mm'} for name,x in rows.items()})


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
