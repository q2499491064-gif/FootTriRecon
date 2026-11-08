"""Audit calibration hypotheses, not a stand-alone accuracy certification."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reconstruction.marked_a4.geometry import VIEWS,detect_board,calibrate_board,board_geometry


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    obs=[detect_board(args.input_dir/(v+'.jpg'),args.output_dir/v) for v in VIEWS]
    models={}
    for model in ('pinhole','radial1','radial2','brown4'):
        r=calibrate_board(obs,obs[0]['image_size_wh'],model)
        models[model]=r
        print(model,'rms',r['rms_px'],'K',np.round(r['K'],2).tolist(),
              'd',np.round(r['distortion'],4).tolist(),'std',np.round(r['intrinsic_stddev'][:9],2).tolist(),flush=True)
        folds=[]
        for held in range(4):
            train=[]
            for o in obs:
                keep=np.array([int(l.split(':')[1])!=held for l in o['labels']])
                train.append(dict(object_points_mm=np.array(o['object_points_mm'])[keep].tolist(),
                                  image_points_px=np.array(o['image_points_px'])[keep].tolist()))
            fitted=calibrate_board(train,obs[0]['image_size_wh'],model)
            errors=[]
            for i,o in enumerate(obs):
                keep=np.array([int(l.split(':')[1])==held for l in o['labels']])
                pose=fitted['per_view'][i]
                pr=cv2.projectPoints(np.array(o['object_points_mm'])[keep],
                    np.array(pose['rvec']),np.array(pose['t_mm']),np.array(fitted['K']),
                    np.array(fitted['distortion']))[0].reshape(-1,2)
                errors.extend(np.linalg.norm(pr-np.array(o['image_points_px'])[keep],axis=1).tolist())
            folds.append(dict(held_corner_index=held,heldout_rms_px=float(np.sqrt(np.mean(np.array(errors)**2))),
                              K=fitted['K'],distortion=fitted['distortion']))
        r['heldout_corner_folds']=folds
        r['heldout_mean_rms_px']=float(np.mean([f['heldout_rms_px'] for f in folds]))
        print('heldout',model,r['heldout_mean_rms_px'],flush=True)
    payload=dict(board_centers_mm=board_geometry(),square_mm=11,
        observations=dict(zip(VIEWS,obs)),models=models,
        status='DIAGNOSTIC_SHARED_INTRINSICS_HYPOTHESIS',
        metric_accuracy='UNKNOWN',shared_intrinsics_authorization='PENDING_CAPTURE_METADATA')
    (args.output_dir/'calibration_hypotheses.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
