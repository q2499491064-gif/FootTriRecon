"""Synthetic photographs of the new board with exactly known camera and pose.

Used by unit tests and by the calibration validation (B2): the true K, distortion,
rotation and translation are inputs, so detector and calibrator can be checked
against ground truth.
"""
import cv2
import numpy as np

from .board import CORNER_NAMES


def _transform_diamond(points_xy, center, offset):
    """Apply an in-plane rigid offset (dx_mm, dy_mm, dtheta_deg) about ``center``."""
    if not offset:
        return np.asarray(points_xy, float)
    dx, dy, dth = offset
    th = np.deg2rad(dth)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rel = np.asarray(points_xy, float) - center
    return rel @ rot.T + center + np.array([dx, dy])


def render_texture(spec, ppm=10, paper=235, ink=18, outside=90, diamond_offsets=None):
    """Board texture at ``ppm`` pixels per mm. Returns (texture, ppm, outside_value).

    ``diamond_offsets`` = {'TR': (dx_mm, dy_mm, dtheta_deg), ...} moves whole diamonds
    (their squares and markers rigidly), mimicking printer / paper placement errors.
    """
    diamond_offsets = diamond_offsets or {}
    w_mm, h_mm = spec.page_mm
    tex = np.full((int(round(h_mm * ppm)), int(round(w_mm * ppm))), paper, np.uint8)
    shift = 4

    def poly(points_xy, value):
        # OpenCV drawing uses pixel-centre coordinates: mm X <-> pixel coordinate X * ppm - 0.5
        pts = np.round((np.asarray(points_xy, float) * ppm - 0.5) * (1 << shift)).astype(np.int32)
        cv2.fillConvexPoly(tex, pts, int(value), lineType=cv2.LINE_AA, shift=shift)

    def square(x0, y0, size, value, center, offset):
        corners = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]]
        poly(_transform_diamond(corners, center, offset), value)

    for name, diamond in spec.diamonds.items():
        cx, cy = diamond['center_mm']
        center = np.array([cx, cy])
        offset = diamond_offsets.get(name)
        for ox, oy in ((-10, -10), (10, -10), (0, 0), (-10, 10), (10, 10)):
            square(cx + ox - 5, cy + oy - 5, 10.0, ink, center, offset)
    for marker in spec.markers.values():
        name = marker['diamond']
        center = np.array(spec.diamonds[name]['center_mm'], float)
        offset = diamond_offsets.get(name)
        x0, y0 = marker['center_mm'][0] - 3.5, marker['center_mm'][1] - 3.5
        square(x0, y0, 7.0, ink, center, offset)
        bits = np.array(marker['bits'], np.uint8)
        for r in range(5):
            for c in range(5):
                if bits[r, c]:
                    square(x0 + 1 + c, y0 + 1 + r, 1.0, paper, center, offset)
    return tex, ppm, outside


def pose_looking_at_board(spec, distance_mm=520.0, tilt_deg=(25.0, 0.0), roll_deg=2.0, shift_mm=(0.0, 0.0)):
    """Camera pose (rvec, tvec) with the page centre near the optical axis."""
    ax, ay = np.deg2rad(tilt_deg)
    rz = np.deg2rad(roll_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rzm = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    rot = rx @ ry @ rzm
    centre = np.array([spec.page_mm[0] / 2 + shift_mm[0], spec.page_mm[1] / 2 + shift_mm[1], 0.0])
    t = -rot @ centre + np.array([0.0, 0.0, distance_mm])
    return cv2.Rodrigues(rot)[0].ravel(), t


def render_board(spec, K, rvec, tvec, size_wh, dist=None, ppm=10, supersample=2,
                 blur_sigma=0.7, noise_sigma=1.5, seed=0, diamond_offsets=None):
    width, height = size_wh
    tex, ppm, outside = render_texture(spec, ppm, diamond_offsets=diamond_offsets)
    ss = supersample
    us = (np.arange(width * ss) + 0.5) / ss - 0.5
    vs = (np.arange(height * ss) + 0.5) / ss - 0.5
    uu, vv = np.meshgrid(us, vs)
    pts = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    norm = cv2.undistortPoints(pts, np.asarray(K, float), dist).reshape(-1, 2)
    d = np.column_stack((norm, np.ones(len(norm))))
    rot = cv2.Rodrigues(np.asarray(rvec, float))[0]
    t = np.asarray(tvec, float).ravel()
    n = rot[:, 2]
    s = (n @ t) / (d @ n)
    xcam = d * s[:, None]
    xb = (xcam - t) @ rot                                # R^T (X - t) for row vectors
    map_x = (xb[:, 0] * ppm - 0.5).astype(np.float32).reshape(height * ss, width * ss)
    map_y = (xb[:, 1] * ppm - 0.5).astype(np.float32).reshape(height * ss, width * ss)
    img = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=outside)
    if ss > 1:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    if noise_sigma > 0:
        img += np.random.default_rng(seed).normal(0, noise_sigma, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def landmark_ground_truth(spec, K, rvec, tvec, dist=None, diamond_offsets=None):
    """{label: (nominal_board_mm, image_px)} for all 80 landmarks (px unclipped).

    With ``diamond_offsets`` the image position is that of the *moved* landmark while
    the first element stays the nominal board coordinate (what a detector reports).
    """
    diamond_offsets = diamond_offsets or {}
    labels, board, moved = [], [], []
    for mid in spec.marker_ids:
        dname = spec.marker_diamond[mid]
        centre = np.array(spec.diamonds[dname]['center_mm'], float)
        for k, name in enumerate(CORNER_NAMES):
            labels.append(f'm{mid}:{name}')
            board.append(spec.marker_corners[mid][k])
            moved.append(_transform_diamond(spec.marker_corners[mid][k], centre, diamond_offsets.get(dname)))
    for label, dname, xy in spec.saddles:
        labels.append(f's:{label}')
        board.append(xy)
        centre = np.array(spec.diamonds[dname]['center_mm'], float)
        moved.append(_transform_diamond(xy, centre, diamond_offsets.get(dname)))
    board = np.array(board, float)
    moved = np.array(moved, float).reshape(-1, 2)
    obj = np.column_stack((moved, np.zeros(len(moved))))
    px, _ = cv2.projectPoints(obj, np.asarray(rvec, float), np.asarray(tvec, float),
                              np.asarray(K, float), np.zeros(5) if dist is None else np.asarray(dist, float))
    return {l: (b, p) for l, b, p in zip(labels, board, px.reshape(-1, 2))}
