"""Coordinate and covariance conversions for image-only surface fitting."""
import numpy as np


def predicted_opencv_normals(rgb):
    rgb = np.asarray(rgb, float)
    if rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise ValueError('Finite RGB normal channels required')
    xyz = 1. - 2. * rgb
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError('Undefined normal direction')
    return xyz / norm


def projected_covariance(jacobian, std):
    jacobian = np.asarray(jacobian, float); std = np.asarray(std, float)
    if jacobian.shape[-2:] != (2, 3) or std.shape != jacobian.shape[:-2] + (3,):
        raise ValueError('Aligned projection Jacobian and uncertainty required')
    if not np.isfinite(jacobian).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Finite positive uncertainty required')
    return (jacobian * std[..., None, :] ** 2) @ np.swapaxes(jacobian, -1, -2)
