"""Independent silhouette outer-envelope diagnostic in measured A4 coordinates.

Voxel pitch is numerical resolution, never claimed measurement accuracy.
Paper-footprint ROI and camera-height ceiling are checked for truncation.
"""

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
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.marked_a4.geometry import VIEWS
from reconstruction.partial_a4.measurements import measure_planar_outline


def voxel_surface(volume,origin,pitch):
    padded=np.pad(volume,1)
    quads=[]
    facespec=[(2,1,[[.5,-.5,-.5],[.5,.5,-.5],[.5,.5,.5],[.5,-.5,.5]]),
              (2,-1,[[-.5,-.5,-.5],[-.5,-.5,.5],[-.5,.5,.5],[-.5,.5,-.5]]),
              (1,1,[[-.5,.5,-.5],[-.5,.5,.5],[.5,.5,.5],[.5,.5,-.5]]),
              (1,-1,[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,-.5,.5],[-.5,-.5,.5]]),
              (0,1,[[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]]),
              (0,-1,[[-.5,-.5,-.5],[-.5,.5,-.5],[.5,.5,-.5],[.5,-.5,-.5]])]
    for axis,direction,offsets in facespec:
        slices=[slice(1,-1)]*3
        slices[axis]=slice(2,None) if direction==1 else slice(None,-2)
        exposed=volume&~padded[tuple(slices)]
        coords=np.argwhere(exposed)[:,::-1].astype(float)
        quads.append(coords[:,None,:]+np.array(offsets)[None,:,:])
    q=np.concatenate(quads)
    unique,indices=np.unique(q.reshape(-1,3),axis=0,return_inverse=True)
    ids=indices.reshape(-1,4)
    faces=np.concatenate([ids[:,[0,1,2]],ids[:,[0,2,3]]])
    return trimesh.Trimesh(unique*pitch+origin,faces,process=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--pitch-mm',type=float,default=1.)
    args=p.parse_args();run=args.run_dir.resolve();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    record=json.loads((run/'camera_estimate.json').read_text());pitch=args.pitch_mm
    if not .5<=pitch<=2:
        raise ValueError('Use numerical pitch between 0.5 and 2 mm')
    centers=np.array([record['views'][v]['camera_center_mm'] for v in VIEWS])
    ceiling=float(centers[:,2].min())
    nx=int(np.ceil(210/pitch));ny=int(np.ceil(297/pitch));nz=int(np.ceil(ceiling/pitch))
    x=-105+(np.arange(nx)+.5)*pitch;y=-148.5+(np.arange(ny)+.5)*pitch
    xx,yy=np.meshgrid(x,y);xy=np.column_stack([xx.ravel(),yy.ravel()])
    volume=np.zeros((nz,ny,nx),bool);evidence={}
    for view in VIEWS:
        c=record['views'][view]
        evidence[view]=(np.array(c['rotation']),np.array(c['translation'])*297.,np.array(c['K']),
            (cv2.imread(str(run/'predictor/prediction'/view/'mask.png'),0)>0).astype(np.uint8))
    for iz in range(nz):
        xyz=np.column_stack([xy,np.full(len(xy),(iz+.5)*pitch)])
        keep=np.ones(len(xy),bool)
        for r,t,k,mask in evidence.values():
            c=xyz@r.T+t;valid=c[:,2]>1e-6
            uv=c[:,:2]/np.maximum(c[:,2,None],1e-6)@k[:2,:2].T+k[:2,2]
            indices=np.rint(uv).astype(np.int64)
            inside=(indices[:,0]>=0)&(indices[:,0]<480)&(indices[:,1]>=0)&(indices[:,1]<640)
            hit=(mask[indices[:,1].clip(0,639),indices[:,0].clip(0,479)]>0)&inside
            keep&=hit&valid
        volume[iz]=keep.reshape(ny,nx)
    if not volume.any():
        raise ValueError('No common silhouette volume above A4')
    truncated=bool(volume[-1].any() or volume[:,:,0].any() or volume[:,:,-1].any()
                   or volume[:,0,:].any() or volume[:,-1,:].any())
    mesh=voxel_surface(volume,np.array([x[0],y[0],pitch/2]),pitch)
    mesh.export(out/'hull_mm.obj');metre=mesh.copy();metre.vertices*=.001;metre.export(out/'hull_metres.glb')
    (out/'hull_diagnostics.json').write_text(json.dumps(dict(
        role='SILHOUETTE_OUTER_ENVELOPE_CONTROL',pitch_mm=pitch,accuracy='UNVERIFIED',
        NOT_A_FIND_MODEL=True,concavities_recoverable=False,foot_GT_used=False,
        bounds_source='measured A4 footprint and lowest estimated camera height; truncation checked',
        touches_search_boundary=truncated,occupied_voxels=int(volume.sum()),
        watertight=bool(mesh.is_watertight),component_count=len(mesh.split(only_watertight=False)),
        bounds_mm=mesh.bounds.tolist(),planar_dimensions=measure_planar_outline(mesh.vertices)),indent=2),encoding='utf-8')
    print('hull voxels',volume.sum(),'bounds',mesh.bounds,'watertight',mesh.is_watertight,'truncated',truncated,flush=True)


if __name__=='__main__':
    main()
