import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reconstruction.marked_a4_v2_chain.heel_term import heel_indices, heel_loss, load_heel_evidence  # noqa: E402

K = np.array([[500., 0, 240.], [0, 500., 320.], [0, 0, 1.]])
R = np.diag([1., 1., 1.])
T = np.array([0., 0., 1.6])
VIEWS = ('top', 'medial', 'lateral')


def cloud(radius=0.1, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True) * radius


def mask_zip(path, points, shift=(0., 0.)):
    cam = points @ R.T + T
    uv = cam[:, :2] / cam[:, 2:3] @ K[:2, :2].T + K[:2, 2] + np.array(shift)
    mask = np.zeros((640, 480), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv).astype(np.int32)), 255)
    with zipfile.ZipFile(path, 'w') as z:
        for view in VIEWS:
            z.writestr(f'g/{view}.png', cv2.imencode('.png', mask)[1].tobytes())


def evidence(tmp_path, points, shift=(0., 0.)):
    zip_path = tmp_path / 'masks.zip'
    mask_zip(zip_path, points, shift)
    estimate = dict(views={v: dict(K=K.tolist(), rotation=R.tolist(), translation=T.tolist()) for v in VIEWS})
    return load_heel_evidence(zip_path, 'g', estimate, VIEWS, points[:500], 'cpu', window_px=40)


def test_loss_is_small_when_the_mesh_matches_the_mask_and_grows_when_the_mesh_is_too_short(tmp_path):
    points = cloud()
    ev = evidence(tmp_path, points)
    idx = torch.arange(500)
    matched, _ = heel_loss(torch.tensor(points, dtype=torch.float32), idx, ev)
    shrunk, _ = heel_loss(torch.tensor(points * 0.85, dtype=torch.float32), idx, ev)
    assert float(matched) < 2.0
    assert float(shrunk) > 10 * float(matched)


def test_gradient_pushes_a_short_mesh_outward_and_a_too_large_mesh_inward(tmp_path):
    points = cloud()
    ev = evidence(tmp_path, points)
    idx = torch.arange(500)
    for factor, sign in ((0.85, 1.0), (1.15, -1.0)):
        v = torch.tensor(points * factor, dtype=torch.float32, requires_grad=True)
        loss, _ = heel_loss(v, idx, ev)
        loss.backward()
        radial = (v.grad * v.detach()).sum()                 # d loss / d radius along the radial direction
        assert float(radial) * sign < 0                      # descent (-grad) points outward for the short mesh, inward for the large one


def test_heel_indices_select_the_rear_low_part_and_the_foot_region_the_whole_low_foot():
    rng = np.random.default_rng(1)
    v = rng.uniform([-0.12, -0.04, -0.05], [0.14, 0.05, 0.09], size=(4000, 3))
    heel = heel_indices(v, 'heel')
    foot = heel_indices(v, 'foot')
    assert len(heel) > 0 and set(heel) <= set(foot)
    assert v[heel, 0].max() <= v[:, 0].min() + 0.12 * (v[:, 0].max() - v[:, 0].min()) + 1e-9
    assert v[foot, 2].max() <= v[:, 2].min() + 0.09 + 1e-9
