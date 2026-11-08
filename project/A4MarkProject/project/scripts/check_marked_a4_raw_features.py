"""Higher-resolution real RGB feature check; no learned TOC matching."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    c=json.loads((args.run_dir/'base/camera_estimate.json').read_text());features={};images={}
    k=np.array(c['source_K']);d=np.array(c['source_distortion']);q=np.array(c['rectification_R'])
    nk=np.array(c['rectified_K']);nk[:2]*=2
    nk[:2,2]+=.5  # x' = 2*(x+.5)-.5, preserving pixel centers.
    mx,my=cv2.initUndistortRectifyMap(k,d,q,nk,(2160,3840),cv2.CV_32FC1)
    sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.008,edgeThreshold=15)
    for view in c['views']:
        source=Path(c['input'][view]['source']);rgb=cv2.imread(str(source));rect=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR)
        # Same known affine resize map; this is a search mask, not calibration.
        rect=cv2.resize(rect,(1440,2560));rect=cv2.copyMakeBorder(rect,0,0,240,240,cv2.BORDER_CONSTANT)
        mask=cv2.imread(str(args.run_dir/'base/predictor/prediction'/view/'mask.png'),0)
        mask=cv2.resize(mask,(1920,2560),interpolation=cv2.INTER_NEAREST)
        mask=cv2.erode(mask,np.ones((21,21),np.uint8))
        key,desc=sift.detectAndCompute(rect,mask);features[view]=(key,desc);images[view]=rect
    pairs={};views=list(features)
    for i,a in enumerate(views):
        for b in views[i+1:]:
            ka,da=features[a];kb,db=features[b];bf=cv2.BFMatcher()
            ab=bf.knnMatch(da,db,k=2);ba=bf.knnMatch(db,da,k=2)
            reverse={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.75*n.distance}
            mutual=[m for m,n in ab if m.distance<.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
            points=np.array([[ka[m.queryIdx].pt,kb[m.trainIdx].pt] for m in mutual])
            vis=cv2.drawMatches(images[a],ka,images[b],kb,mutual,None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            cv2.imwrite(str(out/(a+'_'+b+'.jpg')),cv2.resize(vis,None,fx=.25,fy=.25))
            pairs[a+'+'+b]=dict(count=len(mutual),points_px=((points+.5)/4.-.5).tolist(),
                status='UNVERIFIED_VISUAL_MATCHES; descriptors alone are not exact material correspondences')
    record=dict(feature_counts={v:len(features[v][0]) for v in features},pairs=pairs,
        camera_changed=False,role='real-image cross-view correspondence diagnostic',
        image_scale_relative_to_frozen_FOCUS=4,search_contrast=.008,ratio=.75,
        limitations='SIFT descriptor ambiguity and view-dependent occlusion; no claim that scarce matches prove capture failure')
    (out/'features.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record,indent=2))


if __name__=='__main__':main()
