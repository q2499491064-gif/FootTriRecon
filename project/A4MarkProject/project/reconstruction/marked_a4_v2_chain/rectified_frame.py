"""The 480 x 640 FOCUS frame of the C5 chain as a function of the calibration, and the move of a mask from the frame of one calibration to the frame of another.

``scripts/run_marked_a4_v2_reconstruction.py::prepare_rectification`` rectifies the landscape photo with the pooled intrinsics (distortion removed, principal point re-centred, rotated by a quarter turn into the portrait
1080 x 1920 frame), then resizes and zero-pads it to 480 x 640.  B4 reads the cameras and the masks of that frame (``scripts/export_b4_inputs_c5.py``).  The same arithmetic is kept here so that the frame can be
rebuilt for other intrinsics (a draw from the covariance of the pooled fit, a substitute calibration) without the photo, the GPU or the FOCUS-O stages:

* ``rect_k`` / ``camera_entry``  the camera of the frame for intrinsics (K, distortion) and a board pose, as ``cameras.json`` of the B4 inputs holds it (OpenCV convention, world = frame of ``candidate_mm.obj``, mm);
* ``carry_mask``  the silhouette of a mask made in the frame of (K_from, d_from) as it would appear in the frame of (K_to, d_to): new frame pixel -> source pixel under the new intrinsics -> pixel of the old frame.

The carried mask is a re-sampling of a binary raster (bilinear, thresholded at half): where the shift is a fraction of a pixel the edge is quantised again, which moves a few boundary pixels; callers that read a
size from it should measure that with a null move (carry to a frame and back) before reading a small difference.
"""
import cv2
import numpy as np

from reconstruction.a4_first.geometry import focus_resize_pad_transform

Q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])        # rectification rotation: landscape sensor frame -> portrait frame
S = np.diag([1.0, -1.0, -1.0])                                           # board frame (x right, y down, z into the paper) -> world of candidate_mm.obj
PAGE_MM = np.array([105.0, 148.5, 0.0])                                  # A4 centre in the board frame
RECT_SIZE_WH = (1080, 1920)                                              # rectified portrait frame before the resize
FRAME_SIZE_WH = (480, 640)
LANDSCAPE_WIDTH = 5712


def resize_matrix():
    """3 x 3 pixel transform 1080 x 1920 -> 480 x 640 (resize with preserved aspect, zero padding)."""
    return focus_resize_pad_transform(RECT_SIZE_WH, FRAME_SIZE_WH)[0]


def rect_k(k, a=None, landscape_width=LANDSCAPE_WIDTH):
    """Camera matrix of the rectified 1080 x 1920 frame: focal sqrt(fx fy) scaled to the frame height, principal point where the 480 x 640 centre falls."""
    a = resize_matrix() if a is None else a
    focal = float(np.sqrt(k[0][0] * k[1][1]) * RECT_SIZE_WH[1] / landscape_width)
    principal = np.linalg.inv(a) @ np.array([FRAME_SIZE_WH[0] / 2, FRAME_SIZE_WH[1] / 2, 1.0])
    return np.array([[focal, 0.0, principal[0]], [0.0, focal, principal[1]], [0.0, 0.0, 1.0]])


def camera_entry(k, rvec, tvec_mm, a=None, landscape_width=LANDSCAPE_WIDTH):
    """The camera of the 480 x 640 frame in the format of ``cameras.json`` of the B4 inputs: dict(K, R, t (mm), width, height, distortion=None, camera_center_mm)."""
    a = resize_matrix() if a is None else a
    rotation = cv2.Rodrigues(np.asarray(rvec, float))[0]
    r = Q @ rotation @ S
    t_mm = Q @ (rotation @ PAGE_MM + np.asarray(tvec_mm, float))
    focus_k = a @ rect_k(k, a, landscape_width)
    return dict(K=focus_k.tolist(), R=r.tolist(), t=t_mm.tolist(), width=FRAME_SIZE_WH[0], height=FRAME_SIZE_WH[1], distortion=None, camera_center_mm=(-r.T @ t_mm).tolist())


def source_pixels(k, dist, a=None, landscape_width=LANDSCAPE_WIDTH):
    """(640 * 480, 2) pixel of the landscape photo that each pixel of the 480 x 640 frame comes from under intrinsics (k, dist = k1, k2, p1, p2); the map of ``cv2.initUndistortRectifyMap`` through the resize."""
    a = resize_matrix() if a is None else a
    xs, ys = np.meshgrid(np.arange(FRAME_SIZE_WH[0]), np.arange(FRAME_SIZE_WH[1]))
    p = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]).astype(float)
    ray = np.linalg.inv(Q) @ np.linalg.inv(rect_k(k, a, landscape_width)) @ np.linalg.inv(a) @ p
    x, y = ray[0] / ray[2], ray[1] / ray[2]
    k1, k2, p1, p2 = (list(dist) + [0.0] * 4)[:4]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack((k[0][0] * xd + k[0][2], k[1][1] * yd + k[1][2]))


def carry_mask(mask, k_from, d_from, k_to, d_to, a=None, landscape_width=LANDSCAPE_WIDTH):
    """A 0/255 mask of the frame made with (k_from, d_from) -> the same silhouette in the frame made with (k_to, d_to)."""
    a = resize_matrix() if a is None else a
    src = source_pixels(k_to, d_to, a, landscape_width)
    criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-12)
    und = cv2.undistortPointsIter(src[:, None, :].astype(np.float64), np.asarray(k_from, float), np.asarray(list(d_from)[:4], float), Q, rect_k(k_from, a, landscape_width), criteria).reshape(-1, 2)
    old = (a @ np.column_stack((und, np.ones(len(und)))).T).T
    w, h = FRAME_SIZE_WH
    mapx = old[:, 0].reshape(h, w).astype(np.float32)
    mapy = old[:, 1].reshape(h, w).astype(np.float32)
    moved = cv2.remap(np.asarray(mask).astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (moved > 127.5).astype(np.uint8) * 255
