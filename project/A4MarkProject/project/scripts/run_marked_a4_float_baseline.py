"""Unmodified FOCUS optimizer supplied lossless official prediction tensors.

The display normalization of uncertainty is retained, so this isolates PNG
wrapping/quantization without changing the official optimization schedule.
"""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--float-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();out=args.output_dir.resolve();source=args.run_dir.resolve();floating=args.float_dir.resolve()
    if out.exists():raise ValueError('Fresh baseline output required')
    out.mkdir(parents=True)
    shutil.copy2(source/'base/camera_estimate.json',out/'camera_estimate.json')
    shutil.copytree(source/'base/predictor/prediction',out/'predictor/prediction')
    focus=(Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime')
    os.chdir(focus);sys.path.insert(0,str(focus))
    import cv2
    import numpy as np
    import torch
    import trimesh
    from FOCUS.data.view import View
    from FOCUS.data.dataset import _load_calibration_data
    from FOCUS.optim import optim as optim_module
    from FOCUS.optim.hyperparameters import OptimHyperparameters
    from FOCUS.utils.normals import kappa_to_alpha
    from reconstruction.focus_find.focus_runtime import serialize_runtime_artifact
    from reconstruction.marked_a4.prediction_evidence import load_float_evidence
    from reconstruction.partial_a4.measurements import measure_planar_outline
    np.random.seed(20261010);torch.manual_seed(20261010);torch.cuda.manual_seed_all(20261010)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    views=[]
    for i,view in enumerate(sorted(['top','medial','lateral'])):
        folder=source/'base/predictor/prediction'/view
        data=load_float_evidence(floating/(view+'.npz'));mask=cv2.imread(str(folder/'mask.png'),0)>0
        if data['normal_kappa'] is None:raise ValueError('Actual predicted normal uncertainty required')
        views.append(View(rgb=data['rgb'],norm_rgb=data['norm_rgb'],norm_unc=kappa_to_alpha(data['normal_kappa'][0])/45.,
            toc_rgb=data['toc'],toc_unc=data['toc_std']/.05,mask=mask,
            calibration_data=_load_calibration_data(folder),key=view,idx=i))
    original=optim_module.found_model.FIND;captured={}
    def constructor(*a,**k):
        model=original(*a,**k);captured['model']=model;return model
    optim_module.found_model.FIND=constructor
    runtime=out/'focus_runtime';official=runtime/'official_optimizer';official.mkdir(parents=True)
    started=time.time()
    try:optim_module.optim(views,official,hyperparameters=OptimHyperparameters(num_samples_per_view=100))
    finally:optim_module.found_model.FIND=original
    model=captured['model'];template=model.model.template_verts[0].detach()
    artifact=serialize_runtime_artifact(model=model,prediction_dir=out/'predictor/prediction',
        official_output_dir=official,runtime_dir=runtime,
        template_min=template.min(0)[0].cpu().numpy(),template_max=template.max(0)[0].cpu().numpy(),
        runtime_metadata=dict(status='success',view_count=3,prediction_mode='lossless_float_tensors',
            float_prediction_source=str(floating),started_at_unix=started,ended_at_unix=time.time(),
            official_optimizer=dict(loss_modified=False,network_modified=False,uncertainty_display_normalization=.05,
                actual_uncertainty_wrapped=False,num_samples_per_view=100,optimization_seed=20261010)))
    mesh=trimesh.load(official/'mesh.obj',force='mesh',process=False);mesh.vertices*=297.
    if mesh.volume<0:mesh.invert()
    mesh.export(out/'candidate_mm.obj');mesh.export(out/'candidate_mm.stl')
    metre=mesh.copy();metre.vertices*=.001;metre.export(out/'candidate_metres.glb')
    record=dict(chain_status='LOSSLESS_OFFICIAL_BASELINE_COMPLETE',optimizer_success=True,
        candidate_obj=str(out/'candidate_mm.obj'),candidate_glb=str(out/'candidate_metres.glb'),
        method='unmodified FOCUS optimizer with lossless TOC and uncertainty input',
        scale_source='same frozen measured A4 cameras',camera_modified=False,foot_reference_used=False,
        model_measurements=measure_planar_outline(mesh.vertices),min_world_z_mm=float(mesh.vertices[:,2].min()),
        formal_foot_measurements='DISABLED',accuracy='UNVERIFIED',metric_acceptance='PENDING_QC',
        export_sha256={f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in ['candidate_mm.obj','candidate_mm.stl','candidate_metres.glb']})
    (out/'result.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
