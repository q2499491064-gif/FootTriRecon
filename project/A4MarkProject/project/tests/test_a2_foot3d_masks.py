"""A2 'ends only' on a photo in the dataset frame (Foot3D): the edge is moved in the blocks around the end points and nowhere else."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from a2_foot3d_masks import ends_mask  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402

W, H, F, CX, CY, DEPTH_Z = 480, 640, 700.0, 240.0, 320.0, 600.0          # camera 600 mm above the plane, looking down; the scale at z = 40 mm is 560 / 700 = 0.8 mm per pixel


def camera():
    return Camera(np.array([[F, 0, CX], [0, F, CY], [0, 0, 1.0]]), np.zeros(5), np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, DEPTH_Z]), (W, H))


def ellipse(a, b, ss=4):
    big = np.zeros((H * ss, W * ss), np.uint8)
    cv2.ellipse(big, (int(CX * ss), int(CY * ss)), (int(a * ss), int(b * ss)), 0, 0, 360, 255, -1)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def photo(a, b, fg=0.08, bg=0.8, sigma=1.0):
    cover = cv2.GaussianBlur(ellipse(a, b), (0, 0), sigma)
    lin = fg * cover + bg * (1 - cover)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.repeat(enc[..., None], 3, axis=2) * 255.0, 0, 255).astype(np.uint8)


def test_the_edge_moves_out_at_the_two_ends_and_the_rest_of_the_mask_is_the_base_mask():
    img = photo(60.0, 150.0)                                                # the true object
    base = ellipse(57.5, 147.5) >= 0.5                                      # a mask 2.5 px (2 mm) inside the true edge everywhere
    cam = camera()
    ends = np.array([[0.0, -150 * 0.8, 40.0], [0.0, 150 * 0.8, 40.0]])      # image rows CY + 150 (heel, bottom) and CY - 150 (toe, top)
    new, rec = ends_mask(img, base, cam, ends, 60.0)
    assert rec['ok'] and abs(rec['mm_per_px'] - 0.8) < 0.01
    ys, xs = np.nonzero(new != base)
    near_end = np.minimum(np.abs(ys - (CY + 150)), np.abs(ys - (CY - 150)))
    assert len(ys) > 0 and near_end.max() <= 0.5 * 60 / 0.8 + 3 / 0.8 + 3                       # block half side + taper + a margin of rasterising
    col = int(CX)
    assert new[:, col].sum() >= base[:, col].sum() + 2                       # the end rows moved outward: at least a pixel at each end (the prior of 1 mm and the curved tip take part of the 2 mm)
    row = int(CY)
    assert new[row].sum() == base[row].sum()                                 # the side is untouched
    assert rec['classes']['heel']['mean_mm'] > 0.5 and rec['classes']['toe']['mean_mm'] > 0.5 and rec['classes']['side']['mean_mm'] == 0.0
