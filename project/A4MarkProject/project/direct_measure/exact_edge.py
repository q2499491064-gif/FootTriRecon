"""Exact signed distance of points to the boundary of a binary mask (sub-pixel), for measuring the offset between a mask and a known outline.

`Silhouette` (hull.py) keeps the Euclidean distance transform between pixel centres: away from the boundary it reads the distance to the boundary plus 0.3 - 0.5 px (an inside pixel next to
the boundary reads +1, an outside one -1, while the boundary lies half-way).  For a fit the zero level is what counts and it is right; as a *reading* of an offset of a few pixels the bias is
as large as the offset.  `ExactEdge` reads the distance to the boundary polyline itself: marching squares at the 0.5 level of the mask (the polyline runs through the mid-points between inside and
outside pixel centres, so a straight edge of any direction is reproduced), distance by `cv2.pointPolygonTest` (+ inside).
"""
import cv2
import numpy as np
from skimage.measure import find_contours


class ExactEdge:
    def __init__(self, mask):
        m = np.asarray(mask) > 0
        self.mask = m
        h, w = m.shape
        ys, xs = np.nonzero(m)
        pad = 4
        self.x0, self.y0 = max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0)
        x1, y1 = min(int(xs.max()) + pad + 1, w), min(int(ys.max()) + pad + 1, h)
        crop = np.zeros((y1 - self.y0 + 2, x1 - self.x0 + 2), np.float32)               # a ring of zeros so that every contour closes
        crop[1:-1, 1:-1] = m[self.y0:y1, self.x0:x1]
        cs = find_contours(crop, 0.5)
        c = max(cs, key=lambda q: cv2.arcLength(q[:, ::-1].astype(np.float32).reshape(-1, 1, 2), True))
        self.poly = np.c_[c[:, 1] - 1 + self.x0, c[:, 0] - 1 + self.y0].astype(np.float32).reshape(-1, 1, 2)

    def signed_distance(self, uv):
        """+ inside the boundary, - outside, in pixels of the mask's own frame."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        return np.array([cv2.pointPolygonTest(self.poly, (float(u), float(v)), True) for u, v in uv])
