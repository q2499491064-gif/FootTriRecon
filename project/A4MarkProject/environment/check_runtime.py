"""Fail-closed portability check, including real CUDA kernels and frozen models."""
from pathlib import Path
import hashlib
import json
import os
import sys

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE / 'project'
FOCUS = PROJECT / 'third_party/FOCUS/FOCUS-runtime'
os.environ['TORCH_HOME'] = str(PROJECT/'pretrained/torch')
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(FOCUS))
sys.path.insert(0,str(FOCUS/'FOCUS/utils/FOUND'))

def main():
    assert sys.version_info[:2] == (3,10), 'This frozen environment requires Python 3.10 x64'
    import cv2
    import numpy as np
    import scipy
    import torch
    import torchvision
    import pytorch3d
    import open3d
    from pytorch3d.ops import knn_points
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import MeshRasterizer, RasterizationSettings, FoVPerspectiveCameras
    assert torch.__version__ == '2.5.1+cu118', f'Wrong Torch ABI: {torch.__version__}'
    assert torch.cuda.is_available(), 'CUDA is unavailable; check NVIDIA GPU and driver'
    points=torch.tensor([[[0.,0.,0.],[1.,0.,0.]]],device='cuda')
    result=knn_points(points,points,K=1)
    assert torch.allclose(result.dists,torch.zeros_like(result.dists))
    vertices=torch.tensor([[[-.5,-.5,2.],[.5,-.5,2.],[0.,.5,2.]]],device='cuda')
    faces=torch.tensor([[[0,1,2]]],device='cuda')
    mesh=Meshes(verts=vertices,faces=faces)
    rasterizer=MeshRasterizer(cameras=FoVPerspectiveCameras(device='cuda'),
                            raster_settings=RasterizationSettings(image_size=32,faces_per_pixel=1))
    assert (rasterizer(mesh).pix_to_face>=0).any(), 'CUDA rasterizer failed'
    from FOCUS.toc_prediction.model import FootPredictorModel
    from FOCUS.utils.FOUND.FOUND.model import FIND
    from FOCUS.optim import optim
    checkpoint=PROJECT/'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == '46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb'
    predictor=FootPredictorModel.load(checkpoint,device=torch.device('cuda'))
    predictor.eval()
    with torch.no_grad():
        prediction=predictor(torch.zeros((1,3,640,480),device='cuda'))
        assert torch.isfinite(prediction['TOC']).all()
    del predictor,prediction
    torch.cuda.empty_cache()
    previous=Path.cwd()
    try:
        os.chdir(FOCUS)
        find=FIND(str(FOCUS/'data/find')).to('cuda')
        assert torch.isfinite(find.model.template_verts).all()
    finally:
        os.chdir(previous)
    print(json.dumps(dict(status='PASS',python=sys.version.split()[0],torch=torch.__version__,
          pytorch3d=pytorch3d.__version__,pytorch3d_path=pytorch3d.__file__,gpu=torch.cuda.get_device_name(0),
          compute_capability=torch.cuda.get_device_capability(0),
          cuda_kernels=['knn_points','mesh_rasterizer'],
          predictor_forward=True,find_loaded=True,project=str(PROJECT),
          torch_home=os.environ['TORCH_HOME'],accuracy='NOT_ASSESSED_BY_ENVIRONMENT_CHECK'),indent=2))

if __name__=='__main__':main()
