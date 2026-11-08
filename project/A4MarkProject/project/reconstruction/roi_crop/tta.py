"""Test-time rotation helpers for the FOCUS predictor (0/90/180/270 deg in-plane).

``rotate_image(img, k)`` rotates an image counter-clockwise by ``k`` quarter turns (``np.rot90``).
A camera-frame vector field predicted on the rotated image is brought back to the original
frame with ``unrotate_normals``; any other spatial map with ``unrotate_map``.

Camera frame: x right, y down, z forward (OpenCV). For one counter-clockwise quarter turn a pixel
(x, y) goes to (y, W-1-x) i.e. vectors change as (vx, vy, vz) -> (vy, -vx, vz).
"""
import numpy as np

_M = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # original -> rotated frame (one turn)


def rotate_image(img, k):
    return np.rot90(img, k, axes=(0, 1)).copy()


def unrotate_map(arr_hwc, k):
    """Undo ``rotate_image`` on an H x W (x C) map."""
    return np.rot90(arr_hwc, -k, axes=(0, 1)).copy()


def normal_to_rotated(n, k):
    """Normals (..., 3) of the original frame expressed in the frame of the k-times rotated image."""
    return n @ np.linalg.matrix_power(_M, k).T


def unrotate_normals(n_rotated_hwc, k):
    """Predicted normals on a rotated image -> original image grid *and* original camera frame."""
    n = unrotate_map(n_rotated_hwc, k)
    return n @ np.linalg.matrix_power(_M, k)                 # n_orig = (M^k)^T n_rot


def rotated_intrinsics(K, size_wh, k):
    """Pinhole K and (W, H) of an image after ``k`` counter-clockwise quarter turns (``np.rot90``).

    One turn maps pixel (x, y) -> (y, W-1-x) and camera vectors (vx, vy, vz) -> (vy, -vx, vz), so
    fx' = fy, fy' = fx, cx' = cy, cy' = W-1-cx and the size swaps.
    """
    K = np.array(K, float).copy()
    w, h = size_wh
    for _ in range(k % 4):
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        K = np.array([[fy, 0.0, cy], [0.0, fx, w - 1 - cx], [0.0, 0.0, 1.0]])
        w, h = h, w
    return K, (w, h)
