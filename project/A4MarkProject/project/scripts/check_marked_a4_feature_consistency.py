"""Compare observed skin features with board-derived epipolar geometry."""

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
from reconstruction.a4_first.pipeline import _symmetric_epipolar_error
from reconstruction.marked_a4.geometry import VIEWS


def main(run):
    record=json.loads((run/'camera_estimate.json').read_text())
    features={}
    for view in VIEWS:
        image=cv2.imread(str(run/'rectified_input/rgb'/(view+'.png')),0)
        mask=cv2.imread(str(run/'predictor/prediction'/view/'mask.png'),0)
        small=cv2.resize(image,(360,640))
        fullmask=mask[:,60:420]
        fullmask=cv2.resize(fullmask,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
        fullmask=cv2.erode(fullmask,np.ones((9,9),np.uint8))
        kp,desc=cv2.SIFT_create(nfeatures=8000).detectAndCompute(image,fullmask)
        features[view]=(kp,desc)
    result={}
    for i,first in enumerate(VIEWS):
        for second in VIEWS[i+1:]:
            kp1,d1=features[first];kp2,d2=features[second]
            matcher=cv2.BFMatcher(cv2.NORM_L2)
            forward=matcher.knnMatch(d1,d2,k=2);backward=matcher.knnMatch(d2,d1,k=2)
            accepted={m.queryIdx:m.trainIdx for m,n in backward if m.distance<.75*n.distance}
            matches=[m for m,n in forward if m.distance<.75*n.distance and accepted.get(m.trainIdx)==m.queryIdx]
            if len(matches)<8:
                result[first+'+'+second]=dict(matches=len(matches),status='INSUFFICIENT_FEATURE_MATCHES')
                print(first,second,'insufficient',len(matches),flush=True)
                continue
            uv1=np.array([kp1[m.queryIdx].pt for m in matches])/3+np.array([60-1/3,-1/3])
            uv2=np.array([kp2[m.trainIdx].pt for m in matches])/3+np.array([60-1/3,-1/3])
            fundamental,inliers=cv2.findFundamentalMat(uv1,uv2,cv2.USAC_MAGSAC,1.,.999)
            keep=inliers.ravel()>0 if inliers is not None else np.ones(len(matches),bool)
            def camera(view):
                c=record['views'][view]
                return np.array(c['rotation']),np.array(c['translation']),np.array(c['K'])
            error=_symmetric_epipolar_error(camera(first),camera(second),uv1[keep],uv2[keep])
            result[first+'+'+second]=dict(mutual_ratio_matches=len(matches),ransac_F_inliers=int(keep.sum()),
                board_camera_median_epipolar_error_focus_px=error,
                first_pixels=uv1[keep].tolist(),second_pixels=uv2[keep].tolist(),
                caveat='SIFT matches are automatic evidence, not surveyed ground truth')
            print(first,second,len(matches),int(keep.sum()),error,flush=True)
    (run/'skin_feature_consistency.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':
    main(Path(sys.argv[1]))
