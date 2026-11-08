"""Board-geometry ROI for the new-board photos (5g): where the foot can be, from the A4 sheet and a height box.

The sheet is 210 x 297 mm in the board frame (x right, y down, +z into the paper: cameras and the foot are at
z < 0). The foot stands on the sheet, so every foot point lies in the box [0, 210] x [0, 297] x [-h, 0].
Projecting the 8 corners with the calibrated camera gives a region that does not depend on any network
prediction; its bounding box (matched to the network aspect, no extra margin) is the ROI.
"""
import cv2
import numpy as np

PAGE_MM = (210.0, 297.0)


def box_corners(h_mm, camera_center_z, page_mm=PAGE_MM):
    """8 corners of the sheet x height box on the camera side of the sheet (board frame, mm)."""
    sign = -1.0 if camera_center_z < 0 else 1.0           # camera side of the plane z = 0
    w, l = page_mm
    zs = (0.0, sign * float(h_mm))
    return np.array([[x, y, z] for z in zs for y in (0.0, l) for x in (0.0, w)], float)


def project_points(K, rvec, tvec, pts):
    """Pinhole projection (no distortion; images are undistorted beforehand)."""
    uv, _ = cv2.projectPoints(np.asarray(pts, float).reshape(-1, 1, 3), np.asarray(rvec, float),
                              np.asarray(tvec, float), np.asarray(K, float), None)
    return uv.reshape(-1, 2)


def roi_for_aspect(uv, aspect):
    """(cx, cy, w, h) of the bounding box of ``uv`` grown (never shrunk) to width/height == aspect."""
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return float(0.5 * (x0 + x1)), float(0.5 * (y0 + y1)), float(w), float(h)


def long_axis_rotation(K, rvec, tvec):
    """Quarter turns k in {0, 1} (np.rot90, counter-clockwise) that make the sheet's long axis most horizontal.

    The long axis is the board y axis (297 mm). k = 0: keep the image; k = 1: rotate it 90 degrees.
    """
    p = project_points(K, rvec, tvec, np.array([[0.0, 0.0, 0.0], [0.0, PAGE_MM[1], 0.0]]))
    d = p[1] - p[0]
    return 0 if abs(d[0]) >= abs(d[1]) else 1


def quarter_geometry(K, size_wh, pose, k):
    """Intrinsics, size and board pose of the camera after ``k`` counter-clockwise quarter turns of its image.

    ``pose`` is a B2 per-view entry (``rvec``, ``tvec_mm``: board -> landscape camera). Returns
    (K_k, size_k, R_k, t_k, M^k) where M^k maps landscape camera vectors to the rotated camera frame.
    """
    from .tta import _M, rotated_intrinsics
    k_k, size_k = rotated_intrinsics(K, size_wh, k)
    mk = np.linalg.matrix_power(_M, k % 4)
    rot = cv2.Rodrigues(np.asarray(pose['rvec'], float))[0]
    return k_k, size_k, mk @ rot, mk @ np.asarray(pose['tvec_mm'], float), mk


def build_camera(kind, K, size_wh, pose, k, out_size=None, min_depth_mm=20.0):
    """Virtual camera for the k-times rotated frame: whole frame (``'full'``) or the board ROI (``'board<h>'``).

    The board ROI is the bounding box of the sheet x [0, h] mm height box, grown to the network aspect (no margin).
    Falls back to the whole frame when a box corner is closer than ``min_depth_mm`` to the camera plane.
    Returns (VirtualCamera, info, M^k); ``info['fallback']`` is None or the reason.
    """
    from .multiview import letterbox_camera_to
    from .virtual_camera import shift_camera
    k_k, size_k, rot_k, t_k, mk = quarter_geometry(K, size_wh, pose, k)
    if out_size is None:
        out_size = (640, 480) if size_k[0] >= size_k[1] else (480, 640)
    full = letterbox_camera_to(k_k, size_k, out_size)
    info = dict(kind=kind, k=int(k % 4), out_size=list(out_size), fallback=None)
    if kind == 'full':
        return full, info, mk
    height = float(kind[len('board'):])
    corners = box_corners(height, pose['camera_center_mm'][2])
    depth = (corners @ rot_k.T + t_k)[:, 2]
    if depth.min() < min_depth_mm:
        info['fallback'] = f'box corner {depth.min():.0f} mm from the camera plane'
        return full, info, mk
    uv = project_points(k_k, cv2.Rodrigues(rot_k)[0].ravel(), t_k, corners)
    roi = roi_for_aspect(uv, out_size[0] / out_size[1])
    cx, cy, w, h = roi
    ix = max(0.0, min(cx + w / 2, size_k[0] - 0.5) - max(cx - w / 2, -0.5))
    iy = max(0.0, min(cy + h / 2, size_k[1] - 0.5) - max(cy - h / 2, -0.5))
    info.update(roi=list(roi), roi_inside_frame=float(ix * iy / (w * h)))
    return shift_camera(k_k, roi, out_size), info, mk
