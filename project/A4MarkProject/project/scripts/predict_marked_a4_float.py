"""Preserve official predictor tensors before PNG quantization, read-only model."""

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
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    if args.output_dir.exists():raise ValueError('Fresh output required')
    args.output_dir.mkdir(parents=True)
    focus=(Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime');sys.path.insert(0,str(focus))
    from FOCUS.toc_prediction.model import FootPredictorModel
    from FOCUS.toc_prediction.predict import _preprocess_image
    checkpoint=(Path(__file__).resolve().parents[1] / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth')
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest!='46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb':
        raise ValueError('Unexpected checkpoint')
    model=FootPredictorModel.load(checkpoint,device=torch.device('cuda'));model.eval()
    record={}
    with torch.no_grad():
        for view in ('top','medial','lateral'):
            path=args.run_dir/'base/rectified_input/rgb'/(view+'.png')
            rgb=cv2.imread(str(path))[:,:,::-1].copy();input_tensor=_preprocess_image(rgb).cuda()[None]
            prediction=model(input_tensor)
            fields={key:value[0].detach().cpu().numpy() for key,value in prediction.items() if isinstance(value,torch.Tensor)}
            fields['rgb']=input_tensor[0].detach().cpu().numpy()
            np.savez_compressed(args.output_dir/(view+'.npz'),**fields)
            # Compare on the retained official component, not removed islands.
            hm=cv2.imread(str(args.run_dir/'base/predictor/prediction'/view/'mask.png'),0)>0
            unc=np.exp(fields['TOC_unc_log_var']*.5)
            old=cv2.imread(str(args.run_dir/'base/predictor/prediction'/view/'toc.png'))[:,:,::-1]/255.
            toc=fields['TOC'].transpose(1,2,0)
            record[view]=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                fields=list(fields),toc_float_png_difference_max=float(np.max(np.abs(toc[hm]-old[hm]))),
                toc_std_percentiles=np.percentile(unc[:,hm],[0,10,50,90,100]).tolist(),
                uncertainty_exceeds_png_display_range_fraction=float(np.mean(unc[:,hm]>.05)),
                footedness=fields['footedness'].tolist())
            print(view,record[view],flush=True)
    (args.output_dir/'manifest.json').write_text(json.dumps(dict(checkpoint_sha256=digest,
        network_weights_modified=False,GT_used=False,preprocessing='official _preprocess_image',views=record),indent=2),encoding='utf-8')


if __name__=='__main__':main()
