"""Fail-closed check of the RTX 50-series (sm_120) GPU environment: Torch 2.7.1+cu128, PyTorch3D 0.7.8 built
from source, real CUDA kernels, the frozen FOCUS TOC predictor and the FIND model. Run with the GPU venv:

    environment/runtime_gpu/Scripts/python.exe environment/check_runtime_sm120.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE / 'project'
FOCUS = PROJECT / 'third_party/FOCUS/FOCUS-runtime'
os.environ['TORCH_HOME'] = str(PROJECT / 'pretrained/torch')
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(FOCUS))
sys.path.insert(0, str(FOCUS / 'FOCUS/utils/FOUND'))

TOC_SHA256 = '46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb'


def main():
    import torch
    import pytorch3d
    from pytorch3d import _C  # noqa: F401
    from pytorch3d.ops import knn_points
    from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings
    from pytorch3d.structures import Meshes

    assert sys.version_info[:2] == (3, 10), sys.version
    assert torch.__version__.startswith('2.7.1') and torch.version.cuda == '12.8', torch.__version__
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert 'sm_120' in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    points = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]], device='cuda')
    result = knn_points(points, points, K=1)
    assert torch.allclose(result.dists, torch.zeros_like(result.dists))
    vertices = torch.tensor([[[-.5, -.5, 2.], [.5, -.5, 2.], [0., .5, 2.]]], device='cuda')
    faces = torch.tensor([[[0, 1, 2]]], device='cuda')
    rasterizer = MeshRasterizer(cameras=FoVPerspectiveCameras(device='cuda'),
                                raster_settings=RasterizationSettings(image_size=32, faces_per_pixel=1))
    assert (rasterizer(Meshes(verts=vertices, faces=faces)).pix_to_face >= 0).any(), 'CUDA rasterizer failed'

    from FOCUS.optim import optim  # noqa: F401
    from FOCUS.toc_prediction.model import FootPredictorModel
    from FOCUS.utils.FOUND.FOUND.model import FIND
    checkpoint = PROJECT / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == TOC_SHA256
    predictor = FootPredictorModel.load(checkpoint, device=torch.device('cuda'))
    predictor.eval()
    with torch.no_grad():
        prediction = predictor(torch.zeros((1, 3, 640, 480), device='cuda'))
        assert torch.isfinite(prediction['TOC']).all()
    del predictor, prediction
    torch.cuda.empty_cache()
    previous = Path.cwd()
    try:
        os.chdir(FOCUS)
        find = FIND(str(FOCUS / 'data/find')).to('cuda')
        assert torch.isfinite(find.model.template_verts).all()
    finally:
        os.chdir(previous)
    print(json.dumps(dict(status='PASS', python=sys.version.split()[0], torch=torch.__version__,
                          cuda=torch.version.cuda, pytorch3d=pytorch3d.__version__,
                          pytorch3d_path=pytorch3d.__file__, gpu=torch.cuda.get_device_name(0),
                          compute_capability=list(torch.cuda.get_device_capability(0)),
                          cuda_kernels=['knn_points', 'mesh_rasterizer'], predictor_forward=True, find_loaded=True,
                          accuracy='NOT_ASSESSED_BY_ENVIRONMENT_CHECK'), indent=2))


if __name__ == '__main__':
    main()
