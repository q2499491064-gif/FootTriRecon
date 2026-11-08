"""Exact virtual cameras that zoom the FOCUS predictor onto the foot.

The FOCUS TOC predictor always sees a 480 x 640 (W x H) image. When the foot covers
only a small part of the frame, most of the network's pixels are background. A
*virtual camera* re-renders the photograph so that the foot region fills the input;
because it is a pure homography of a pinhole camera it keeps the geometry exact:

* ``shift`` mode: crop and scale, no rotation. The principal point moves off-centre but
  the camera frame is unchanged, so predicted camera-frame normals are comparable
  directly.
* ``rotate`` mode: additionally rotate the camera about its centre so that the ROI
  centre lies on the optical axis (principal point stays at the image centre, as in the
  data the network was trained on). Predicted normals live in the rotated frame and must
  be rotated back with :func:`rotate_normals_back`.

Both are described by one 3x3 homography ``H`` mapping original pixels to virtual
pixels (``H = K_v R K^-1``), so predictions can be carried back to the original frame
(:func:`unwarp_to_original`) or to rays (:meth:`VirtualCamera.virtual_pixel_to_original`).
Lens distortion must be removed before calling these functions.
"""
from dataclasses import dataclass

import cv2
import numpy as np

OUT_W, OUT_H = 480, 640            # FOCUS input size (W x H)


@dataclass
class VirtualCamera:
    """Original pinhole K -> virtual pinhole K_v via rotation R (identity for 'shift')."""
    mode: str
    K: np.ndarray            # original intrinsics (3x3)
    Kv: np.ndarray           # virtual intrinsics (3x3)
    R: np.ndarray            # rotation original-camera -> virtual-camera frame (3x3)
    H: np.ndarray            # 3x3 homography, original pixel -> virtual pixel
    out_size: tuple          # (W, H) of the virtual image
    roi: tuple               # ROI in original pixels (cx, cy, w, h) used to build it

    def original_pixel_to_virtual(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        v = np.column_stack((uv, np.ones(len(uv)))) @ self.H.T
        return v[:, :2] / v[:, 2:3]

    def virtual_pixel_to_original(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        v = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(self.H).T
        return v[:, :2] / v[:, 2:3]

    def virtual_rays(self, uv_virtual):
        """Unit viewing rays *in the original camera frame* for virtual pixels."""
        uv = np.asarray(uv_virtual, float).reshape(-1, 2)
        d = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(self.Kv).T      # virtual frame
        d = d @ self.R                                                              # R^T d (row vectors)
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def roi_from_mask(mask, margin=1.5, aspect=OUT_W / OUT_H, min_height_frac=0.25,
                  image_size_wh=None):
    """ROI (cx, cy, w, h) in the mask's pixel frame with the network's aspect ratio.

    margin: multiplies the tight bounding box. min_height_frac: smallest ROI height as a
    fraction of the image height, to avoid extreme zooms on tiny/spurious masks.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError('empty mask: cannot build ROI')
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    w, h = (x1 - x0) * margin, (y1 - y0) * margin
    h = max(h, w / aspect)
    w = h * aspect
    if image_size_wh is None:
        image_size_wh = (mask.shape[1], mask.shape[0])
    h = max(h, min_height_frac * image_size_wh[1])
    w = h * aspect
    return float(cx), float(cy), float(w), float(h)


def _as_k(K):
    K = np.asarray(K, float)
    if K.shape != (3, 3):
        raise ValueError('K must be 3x3')
    return K


def shift_camera(K, roi, out_size=(OUT_W, OUT_H)):
    """Crop + scale (no rotation): virtual image shows the ROI rectangle."""
    K = _as_k(K)
    cx, cy, w, h = roi
    ow, oh = out_size
    s = ow / w
    if abs(s - oh / h) > 1e-6 * s:
        raise ValueError('ROI aspect ratio must match the output aspect ratio')
    # pixel-centre convention: the ROI centre lands on the virtual image centre ((W-1)/2, (H-1)/2)
    t = np.array([[s, 0, 0.5 * (ow - 1) - s * cx],
                  [0, s, 0.5 * (oh - 1) - s * cy],
                  [0, 0, 1.0]])
    Kv = t @ K
    H = Kv @ np.linalg.inv(K)
    return VirtualCamera('shift', K, Kv, np.eye(3), H, out_size, tuple(map(float, roi)))


def rotate_camera(K, roi, out_size=(OUT_W, OUT_H)):
    """Rotate the camera so the ROI centre is on the optical axis, then zoom onto the ROI."""
    K = _as_k(K)
    cx, cy, w, h = roi
    ow, oh = out_size
    s = ow / w
    ray = np.linalg.inv(K) @ np.array([cx, cy, 1.0])
    ray /= np.linalg.norm(ray)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(ray, z)
    sin = np.linalg.norm(axis)
    cos = float(ray @ z)
    if sin < 1e-12:
        R = np.eye(3)
    else:
        axis /= sin
        R = cv2.Rodrigues(axis * np.arctan2(sin, cos))[0]        # rotates `ray` onto +z
    # focal length at the ROI: scale by s relative to the original focal length (mean of fx, fy)
    fv = s * 0.5 * (K[0, 0] + K[1, 1])
    Kv = np.array([[fv, 0, 0.5 * (ow - 1)], [0, fv, 0.5 * (oh - 1)], [0, 0, 1.0]])
    H = Kv @ R @ np.linalg.inv(K)
    return VirtualCamera('rotate', K, Kv, R, H, out_size, tuple(map(float, roi)))


def warp_to_virtual(image, cam, interpolation=cv2.INTER_LINEAR):
    """Render ``image`` (original frame) into the virtual camera; zeros outside the frame."""
    return cv2.warpPerspective(image, cam.H, cam.out_size, flags=interpolation,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def unwarp_to_original(pred, cam, original_size_wh, interpolation=cv2.INTER_LINEAR):
    """Carry a virtual-frame map (H x W [x C]) back into the original image frame."""
    return cv2.warpPerspective(pred, cam.H, tuple(original_size_wh),
                               flags=interpolation | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rotate_normals_back(normals_xyz, cam):
    """Normals predicted in the virtual frame -> original camera frame. ``normals_xyz``: (..., 3)."""
    if cam.mode == 'shift':
        return normals_xyz
    return normals_xyz @ cam.R            # n_orig = R^T n_virtual for row vectors
