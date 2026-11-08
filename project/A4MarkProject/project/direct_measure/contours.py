"""Contours from masks and masks from contours (pixel coordinates: the centre of pixel (row i, column j) is (x=j, y=i))."""
import cv2
import numpy as np


def mask_from_contour(uv, shape):
    """Filled polygon of an ordered closed contour (n,2 pixel coordinates), sub-pixel (4 fractional bits)."""
    m = np.zeros(shape, np.uint8)
    pts = np.round(np.asarray(uv, float) * 16.0).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [pts], 255, lineType=cv2.LINE_8, shift=4)
    return m


def contour_from_mask(mask, upsample=4, blur_sigma=0.0):
    """Outer contour of the largest component of a (binary or soft) mask at sub-pixel accuracy, in pixel coordinates.

    The level 0.5 of the mask (optionally blurred) is traced on a `upsample`-times finer grid; the result is the boundary between
    mask and background pixels (half a pixel outside the centres of the outermost mask pixels)."""
    f = (np.asarray(mask) > 0).astype(np.float32) if np.asarray(mask).dtype != np.float32 else np.asarray(mask)
    if blur_sigma > 0:
        f = cv2.GaussianBlur(f, (0, 0), blur_sigma)
    big = cv2.resize(f, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_LINEAR)
    cs, _ = cv2.findContours((big >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    return (c + 0.5) / upsample - 0.5


def drop_border(uv, shape, margin=3.0):
    """Remove contour points within `margin` px of the image border: where the silhouette is cut by the frame the contour is not the
    outline of the object, so its rays are not tangent to anything."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    H, W = shape
    keep = (uv[:, 0] > margin - 0.5) & (uv[:, 1] > margin - 0.5) & (uv[:, 0] < W - 0.5 - margin) & (uv[:, 1] < H - 0.5 - margin)
    return uv[keep]
