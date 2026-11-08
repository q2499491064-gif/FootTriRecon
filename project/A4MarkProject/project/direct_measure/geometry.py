"""Camera model and pixel rays (OpenCV convention: camera x right, y down, z forward; X_cam = R X_world + t, mm)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    K: np.ndarray            # 3x3
    dist: np.ndarray         # OpenCV distortion (k1, k2, p1, p2[, k3])
    R: np.ndarray            # 3x3 world -> camera
    t: np.ndarray            # 3, mm
    size: tuple              # (width, height) of the image the pixels refer to

    @staticmethod
    def from_dict(d):
        return Camera(np.asarray(d['K'], float), np.asarray(d.get('dist') if d.get('dist') is not None else np.zeros(5), float).reshape(-1),
                      np.asarray(d['R'], float), np.asarray(d['t'], float).reshape(3), tuple(int(x) for x in d['image_size']))

    @property
    def centre(self):
        return -self.R.T @ self.t

    @property
    def f(self):
        return float(0.5 * (self.K[0, 0] + self.K[1, 1]))

    def project(self, X):
        """World points (n,3) -> distorted pixels (n,2) and depths (n,). The OpenCV radial/tangential model (k1, k2, p1, p2[, k3])
        evaluated in numpy (identical to cv2.projectPoints to 1e-11 px, 15x faster on large arrays)."""
        X = np.asarray(X, float).reshape(-1, 3)
        Xc = X @ self.R.T + self.t
        depth = Xc[:, 2]
        if len(self.dist) > 5 and np.any(self.dist[5:]):
            rvec, _ = cv2.Rodrigues(self.R)
            uv, _ = cv2.projectPoints(X, rvec, self.t, self.K, self.dist)
            return uv.reshape(-1, 2), depth
        k = np.zeros(5)
        k[:min(len(self.dist), 5)] = self.dist[:5]
        with np.errstate(divide='ignore', invalid='ignore'):
            x, y = Xc[:, 0] / depth, Xc[:, 1] / depth
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]))
        xd = x * rad + 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x)
        yd = y * rad + k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y
        return np.c_[self.K[0, 0] * xd + self.K[0, 2], self.K[1, 1] * yd + self.K[1, 2]], depth

    def rays(self, uv):
        """Distorted pixels (n,2) -> unit directions in the world frame (n,3); all rays start at `centre`."""
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        xn = cv2.undistortPoints(uv, self.K, self.dist).reshape(-1, 2)
        d = np.c_[xn, np.ones(len(xn))]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d @ self.R          # R^T d_cam, row-vector form


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def point_ray_distance(p, origin, d):
    """Distance from points p (n,3) to the lines (origin, d (unit)); origin (3,) or (n,3), d (3,) or (n,3)."""
    w = p - origin
    t = np.sum(w * d, axis=-1, keepdims=True)
    return np.linalg.norm(w - t * d, axis=-1)
