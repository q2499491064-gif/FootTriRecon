"""Geometry shared by the ROI ablations on the new-board photos (CPU only, no torch).

The current pipeline turns every landscape photo into a portrait network input by a fixed
90 degree clockwise rotation (camera rotation ``Q``) and letter-boxes the whole frame into
480 x 640. These helpers reproduce that exactly, build ROI virtual cameras on the same
portrait frame, and carry network pixels back to viewing rays in the board frame so that
predictions from different views can be triangulated with the calibrated (B2) cameras.
"""
import cv2
import numpy as np

from .virtual_camera import VirtualCamera, roi_from_mask

W, H = 480, 640
Q = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])      # camera rotation of the fixed 90 deg (CW) turn


def portrait_intrinsics(K, size_wh):
    """Landscape (undistorted) K -> (proper pinhole K of the CW-rotated image, pixel map A)."""
    w, h = size_wh
    a = np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1.0]])      # pixel map (x, y) -> (h-1-y, x)
    # axes swap (fx <-> fy); the principal point rotates with the image
    kp = np.array([[K[1, 1], 0, h - 1 - K[1, 2]], [0, K[0, 0], K[0, 2]], [0, 0, 1.0]])
    return kp, a


def letterbox_camera(Kp, size_p_wh):
    """FOCUS ``resize_preserve_aspect`` of the portrait frame, expressed as a VirtualCamera."""
    wp, hp = size_p_wh
    s = H / hp if hp > wp else W / wp
    new_w, new_h = int(wp * s), int(hp * s)
    pad_w, pad_h = (W - new_w) // 2, (H - new_h) // 2
    t = np.array([[s, 0, 0.5 * s - 0.5 + pad_w], [0, s, 0.5 * s - 0.5 + pad_h], [0, 0, 1.0]])
    return VirtualCamera('shift', Kp, t @ Kp, np.eye(3), t, (W, H), (0.5 * wp, 0.5 * hp, wp, hp))


def letterbox_camera_to(K, size_wh, out_size):
    """Whole frame (pinhole ``K``, ``size_wh``) letter-boxed into ``out_size`` (any orientation) as a VirtualCamera."""
    w, h = size_wh
    ow, oh = out_size
    s = min(ow / w, oh / h)
    new_w, new_h = int(w * s), int(h * s)
    pad_w, pad_h = (ow - new_w) // 2, (oh - new_h) // 2
    t = np.array([[s, 0, 0.5 * s - 0.5 + pad_w], [0, s, 0.5 * s - 0.5 + pad_h], [0, 0, 1.0]])
    return VirtualCamera('shift', np.asarray(K, float), t @ K, np.eye(3), t, tuple(out_size), (0.5 * w, 0.5 * h, w, h))


def render_virtual(image, cam):
    """Area-average pre-shrink (so every variant is resampled fairly), then a perspective warp."""
    s = cam.Kv[0, 0] / cam.K[0, 0]
    k = max(1, int(np.floor(1.0 / s))) if s < 1 else 1
    if k > 1:
        small = cv2.resize(image, None, fx=1.0 / k, fy=1.0 / k, interpolation=cv2.INTER_AREA)
        sk = np.array([[1.0 / k, 0, 0.5 / k - 0.5], [0, 1.0 / k, 0.5 / k - 0.5], [0, 0, 1.0]])
        h_small = cam.H @ np.linalg.inv(sk)
    else:
        small, h_small = image, cam.H
    return cv2.warpPerspective(small, h_small, cam.out_size, flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def roi_in_portrait(base_cam, mask_net, margin, size_p_wh):
    """ROI (cx, cy, w, h) in the portrait frame from a network-frame mask via the letter-box camera."""
    ys, xs = np.nonzero(mask_net)
    if len(xs) == 0:
        raise ValueError('empty mask')
    corners = base_cam.virtual_pixel_to_original(
        [[xs.min() - 0.5, ys.min() - 0.5], [xs.max() + 0.5, ys.max() + 0.5]])
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    fake = np.zeros((int(size_p_wh[1]), int(size_p_wh[0])), bool)
    fake[max(int(y0), 0):int(y1) + 1, max(int(x0), 0):int(x1) + 1] = True
    return roi_from_mask(fake, margin=margin)


def net_rays_board(cam, uv_net, pose, frame_rotation=Q):
    """Unit rays (board frame) and camera centre for network-frame pixels.

    ``pose`` holds the B2 board->camera pose of the *landscape* camera (rvec, tvec_mm). ``frame_rotation`` is the
    camera rotation of the quarter turn applied to the landscape image before the virtual camera (default: the
    fixed clockwise turn ``Q`` of the current pipeline; for ``k`` counter-clockwise ``np.rot90`` turns pass
    ``np.linalg.matrix_power(tta._M, k)``).
    """
    r_p = cam.virtual_rays(uv_net)                     # rays in the rotated camera frame
    r_u = r_p @ frame_rotation                         # R_q^T r (row-vector form) -> landscape frame
    rot = cv2.Rodrigues(np.array(pose['rvec']))[0]
    t = np.array(pose['tvec_mm'])
    return r_u @ rot, -rot.T @ t                       # R^T r ; camera centre


def skew_distance(c1, d1, c2, d2):
    """Closest points of two lines (rows of d1, d2 share centres c1, c2): (distance, midpoint, s1, s2)."""
    w0 = c1 - c2
    a = (d1 * d1).sum(1)
    b = (d1 * d2).sum(1)
    c = (d2 * d2).sum(1)
    d = d1 @ w0
    e = d2 @ w0
    den = a * c - b * b
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    p1 = c1 + s[:, None] * d1
    p2 = c2 + t[:, None] * d2
    return np.linalg.norm(p1 - p2, axis=1), 0.5 * (p1 + p2), s, t
