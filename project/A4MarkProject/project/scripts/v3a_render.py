"""v3 part A, render side: meshes in the photo frame of the real capture groups, exact silhouettes with correlated edge jitter.

The plan (experiment plan v3, A0-A2) renders public scans (UQ fBW / mBW, Foot3D pose A, Foot3D Multiview ground-truth meshes) with the real camera
extrinsics of the 23 capture groups (C5 12, P01 new batch 7, P02 4: top, medial, lateral camera of each group, camera parameters only) so that the
cameras see the heel from the directions the phone captures use.  A scan is placed in the frame of a group by the group's own B4 axis and heel point
(plain B4 records, i.e. what the photos gave, no scan value of any person): rotated about z so that the mesh axis (specification v2.5 `measure_foot`)
points along the B4 axis, the mesh pternion on the B4 heel point.  A scan of the other foot is mirrored first, so every mesh is a right foot in the pool and
a left foot where the group is a left foot.

Two resolution tiers with the same extrinsics and the same field of view: the chain frame 480 x 640 (the 1080 x 1920 rectified photo / 3, zero padded by 60
columns left and right) and the rectified photo 1080 x 1920 (K = 3 x frame K, principal point 541 / 961).  A mesh is placed on a group only if the foot
(everything below 120 mm) lies inside the rectified frame with a margin in every view, so both tiers see the same geometry.

Silhouettes are exact: the mesh is filled on an S x finer grid (painter's algorithm, one convex polygon per triangle, near-plane clipped), area-averaged and
thresholded at 0.5 (S = 8 / 4 for the two tiers: the fill of a polygon edge is dilated by half a fine pixel, 0.06 px / 0.12 px of the tier, below 0.05 mm).
The observed mask is the exact one with the outline moved along its normals by noise that is correlated along the contour (Gaussian-filtered white noise,
standard deviation `sigma_px`, correlation length `corr_px` in pixels of arc length), refilled the same exact way.
"""
import hashlib
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from direct_measure.contours import contour_from_mask  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from synthetic_benchmark.render import raster_mask  # noqa: E402

A4_HALF = np.array([105.0, 148.5, 0.0])
VIEWS = ('top', 'medial', 'lateral')
TIERS = {'frame': dict(size=(480, 640), scale=1.0, S=8), 'rect': dict(size=(1080, 1920), scale=3.0, S=4)}
RECT_PP = (541.0, 961.0)                       # principal point of the rectified photos (groups.json frame.rectified_K)
FRAME_PAD = 60                                 # zero columns left and right of the 360 x 640 content in the chain frame
FOV_MARGIN_FRAME_PX = 10.0                     # margin of the foot inside the content, in pixels of the chain frame
LEG_TOP_MM = (380.0, 480.0)                    # height of the shin proxy (as the G tier)
Z_FOOT_FRAC = 0.40                             # the foot below this fraction of FL must lie in every image (the assumption of the B4 hull, `outside_cut`)


def stream(*tag):
    return np.random.default_rng(int(hashlib.sha256('-'.join(str(t) for t in tag).encode()).hexdigest()[:8], 16))


# --------------------------------------------------------------------------------------------------------------------------------------------------- groups

def load_groups(data):
    """The 23 capture groups: {'<group id>': dict(cams=[3 dicts K, R, t, world = paper frame], foot 'L'/'R', axis (2,), pternion (3,))}.
    Axis and pternion are those of the plain B4 record of the group (original SAM masks, no edge bias), in the paper frame."""
    sets = [('c5', 'derived/c5/b4_inputs', 'derived/ends_only/runs/c5_base'),
            ('p1scan', 'derived/p1scan_photo_compare/b4_inputs', 'derived/ends_only/runs/p01new_base'),
            ('p2scan', 'derived/p2scan_photo_compare/b4_inputs', 'derived/p2scan_photo_compare/b4_plain')]
    out = {}
    for name, inp, rec_dir in sets:
        cams = json.load(open(os.path.join(data, inp, 'cameras.json')))['cameras']
        info = json.load(open(os.path.join(data, inp, 'groups.json')))
        for g in sorted(info):
            rec = json.load(open(os.path.join(data, rec_dir, g.replace('/', '__') + '.json')))['direct']
            lm = rec['landmarks3d']
            cs = []
            for v in VIEWS:
                e = cams[g][v]
                R = np.array(e['R'], float)
                cs.append(dict(K=np.array(e['K'], float), R=R, t=np.array(e['t'], float) - R @ A4_HALF))
            out[g] = dict(cams=cs, foot=info[g]['footedness'], axis=np.array(rec['axis'], float), pternion=np.array(lm['pternion'], float), acropodion=np.array(lm['acropodion'], float), set=name)
    return out


def tier_cameras(cams, tier):
    """Camera dicts (K, dist, R, t, image_size) of a group at a tier; the chain frame is the rectified photo / 3 with a 60 px zero pad."""
    T = TIERS[tier]
    out = []
    for c in cams:
        K = c['K'].copy()
        if tier == 'rect':
            f = 3.0 * K[0, 0]
            K = np.array([[f, 0.0, RECT_PP[0]], [0.0, f, RECT_PP[1]], [0.0, 0.0, 1.0]])
        out.append(dict(K=K, dist=[0.0] * 5, R=c['R'], t=c['t'], image_size=list(T['size'])))
    return out


def to_camera(c):
    return Camera(np.array(c['K'], float), np.zeros(5), np.array(c['R'], float), np.array(c['t'], float), tuple(c['image_size']))


def foot_in_frame(V, cams_rect, fl, margin_rect_px=3.0 * FOV_MARGIN_FRAME_PX):
    """True when everything below Z_FOOT_FRAC x FL projects inside the rectified frame (with a margin) in all three views and is in front of every camera."""
    P = V[V[:, 2] <= Z_FOOT_FRAC * fl]
    for c in cams_rect:
        Xc = P @ np.asarray(c['R']).T + np.asarray(c['t'])
        if (Xc[:, 2] <= 20.0).any():
            return False
        uv = Xc[:, :2] / Xc[:, 2:3] * c['K'][0][0] + np.array([c['K'][0][2], c['K'][1][2]])
        W, H = c['image_size']
        if uv[:, 0].min() < margin_rect_px or uv[:, 1].min() < margin_rect_px or uv[:, 0].max() > W - margin_rect_px or uv[:, 1].max() > H - margin_rect_px:
            return False
    return True


# --------------------------------------------------------------------------------------------------------------------------------------------------- meshes

def mirror(V, F):
    V2 = V.copy()
    V2[:, 0] *= -1.0
    return V2, F[:, [0, 2, 1]]


def place(V, leg, axis, pternion, axis_g, pternion_g):
    """Rotate the mesh (and shin proxy start) about z so that `axis` points along `axis_g`, then move its pternion xy onto `pternion_g` xy.
    Returns (V', leg', axis', pternion') (axis, pternion are those of the placed mesh)."""
    ang = np.arctan2(axis_g[1], axis_g[0]) - np.arctan2(axis[1], axis[0])
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    o = np.array([pternion[0], pternion[1], 0.0])
    shift = np.array([pternion_g[0], pternion_g[1], 0.0])
    f = lambda X: (np.asarray(X) - o) @ R.T + shift                       # noqa: E731
    leg2 = None if leg is None else (f(leg[0]), leg[1])
    return f(V), leg2, R[:2, :2] @ axis, f(pternion)


def exact_mask(V, F, cam, S):
    """Coverage-thresholded silhouette of a mesh at an S x finer grid: (mask uint8 0/255 at the camera's size, coverage float32)."""
    W, H = cam['image_size']
    K = np.array(cam['K'], float).copy()
    K[0, 0] *= S
    K[1, 1] *= S
    K[0, 2] = S * (K[0, 2] + 0.5) - 0.5
    K[1, 2] = S * (K[1, 2] + 0.5) - 0.5
    fine = raster_mask(V, F, dict(K=K.tolist(), dist=[0.0] * 5, R=np.asarray(cam['R']).tolist(), t=np.asarray(cam['t']).tolist(), image_size=[W * S, H * S]))
    cov = cv2.resize(fine, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((cov >= 0.5).astype(np.uint8) * 255), cov


def fill_polygon_exact(uv, shape, S):
    """Filled polygon of a closed sub-pixel contour on an S x finer grid, area-averaged and thresholded at 0.5 (no boundary dilation of the fill)."""
    H, W = shape
    pts = np.round((np.asarray(uv, float) + 0.5) * S * 16.0 - 0.5 * 16.0).astype(np.int32).reshape(-1, 1, 2)
    fine = np.zeros((H * S, W * S), np.uint8)
    cv2.fillPoly(fine, [pts], 255, lineType=cv2.LINE_8, shift=4)
    cov = cv2.resize(fine, (W, H), interpolation=cv2.INTER_AREA)
    return (cov >= 128).astype(np.uint8) * 255


def contour_arclength(c):
    d = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
    return np.r_[0.0, np.cumsum(d)][:-1], float(d.sum())


def outward_normals_polygon(c):
    """Unit outward normals of an ordered closed polygon (central differences over +-3 points; the orientation from the signed area)."""
    tg = np.roll(c, -3, 0) - np.roll(c, 3, 0)
    n = np.stack([tg[:, 1], -tg[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    return n if area < 0 else -n                                       # image coordinates (y down): area > 0 is clockwise on screen


def arc_noise(s, total, sigma, corr_px, rng, step=0.25):
    """Gaussian-filtered white noise on the arc length of a closed contour, standard deviation `sigma`, correlation length `corr_px` (the sigma of the
    filter, pixels of arc length), sampled at the arc positions `s`."""
    n = max(int(np.ceil(total / step)), 8)
    w = gaussian_filter1d(rng.normal(size=n), corr_px / step, mode='wrap')
    w *= sigma / max(w.std(), 1e-9)
    grid = np.arange(n) * (total / n)
    return np.interp(s, np.r_[grid, total], np.r_[w, w[0]])


def jitter_mask(mask, tier_S, sigma_px, corr_px, rng):
    """The mask with its outline moved along the normals by correlated noise, refilled exactly -> (mask, contour_before, noise)."""
    c = contour_from_mask(mask)
    if len(c) < 20 or sigma_px <= 0:
        return mask, c, np.zeros(len(c))
    s, total = contour_arclength(c)
    nz = arc_noise(s, total, sigma_px, corr_px, rng)
    n = outward_normals_polygon(c)
    return fill_polygon_exact(c + n * nz[:, None], mask.shape, tier_S), c, nz
