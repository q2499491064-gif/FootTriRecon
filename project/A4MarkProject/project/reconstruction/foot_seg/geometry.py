"""Cameras, ground-truth foot masks and visual-hull cutting (no PyTorch3D needed).

Foot3D cameras (``colmap.json``) use the PyTorch3D/FOCUS convention: ``X_c = R X + T`` and the image
point is ``(cx - f X_c / Z_c, cy - f Y_c / Z_c)`` (x and y flipped with respect to OpenCV). The world
frame is the mesh frame: metres, z up, foot sole near z = 0.

* ``render_gt_masks``: visible-surface masks of a GT mesh by dense point splatting with a z-buffer,
  split into foot (visible surface with world z <= h_cut) and leg (z > h_cut).
* ``carve_hull`` / ``project_voxels``: visual hull of silhouettes on a voxel grid, keep z <= h_cut and
  project the kept voxels back into any camera: a geometric "foot only" region.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Pt3dCamera:
    R: np.ndarray       # 3x3 world -> camera (PyTorch3D row convention is handled inside project)
    T: np.ndarray       # (3,)
    f: float
    cx: float
    cy: float
    size_wh: tuple

    @classmethod
    def from_colmap(cls, camera, image):
        return cls(R=np.array(image['R'], float), T=np.array(image['T'], float).reshape(3), f=float(camera['f']),
                   cx=float(camera['cx']), cy=float(camera['cy']), size_wh=(int(camera['width']), int(camera['height'])))

    def to_camera(self, X):
        return np.asarray(X, float) @ self.R.T + self.T

    def project(self, X):
        """World points (n, 3) -> (u, v, depth)."""
        Xc = self.to_camera(X)
        z = Xc[:, 2]
        return self.cx - self.f * Xc[:, 0] / z, self.cy - self.f * Xc[:, 1] / z, z


def sample_surface(vertices, faces, n, seed=0):
    """n points uniformly on a triangle mesh (area weighted)."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = 1 - s, s * (1 - r2), s * r2
    t = tri[pick]
    return a[:, None] * t[:, 0] + b[:, None] * t[:, 1] + c[:, None] * t[:, 2]


@torch.no_grad()
def render_gt_masks(points_world, cam, h_cut, splat=1, device='cpu'):
    """Visible foot / leg / any masks of a point-sampled surface, z-buffered at the camera's resolution."""
    w, h = cam.size_wh
    u, v, z = cam.project(points_world)
    ok = z > 0
    u, v, z = u[ok], v[ok], z[ok]
    wz = np.asarray(points_world)[ok, 2]
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ui, vi, z, wz = ui[inside], vi[inside], z[inside], wz[inside]
    flat = torch.from_numpy(vi * w + ui).to(device)
    zt = torch.from_numpy(z).to(device)
    wzt = torch.from_numpy(wz).to(device)
    depth = torch.full((h * w,), float('inf'), device=device, dtype=torch.float64)
    depth.scatter_reduce_(0, flat, zt, reduce='amin', include_self=True)
    nearest = zt <= depth[flat] + 1e-4              # points belonging to the visible layer of their pixel
    world_z = torch.full((h * w,), float('nan'), device=device, dtype=torch.float64)
    world_z[flat[nearest]] = wzt[nearest]
    depth = depth.view(h, w)
    world_z = world_z.view(h, w)
    cover = torch.isfinite(depth)
    if splat:
        k = 2 * splat + 1
        cover_f = torch.nn.functional.max_pool2d(cover[None, None].float(), k, 1, splat)[0, 0] > 0
        # fill pixels newly covered by the splat with the minimum-depth neighbour's world z
        wz_fill = torch.where(cover, world_z, torch.full_like(world_z, float('inf')))
        wz_min = -torch.nn.functional.max_pool2d((-wz_fill)[None, None].float(), k, 1, splat)[0, 0]
        world_z = torch.where(cover, world_z, wz_min.double())
        cover = cover_f
    world_z_np = world_z.cpu().numpy()
    cover_np = cover.cpu().numpy()
    foot = cover_np & (world_z_np <= h_cut)
    leg = cover_np & (world_z_np > h_cut)
    return dict(any=cover_np, foot=foot, leg=leg, world_z=world_z_np)


def voxel_grid(bounds, step):
    (x0, x1), (y0, y1), (z0, z1) = bounds
    xs, ys, zs = (np.arange(a, b + 1e-9, step) for a, b in ((x0, x1), (y0, y1), (z0, z1)))
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    return np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), (len(xs), len(ys), len(zs))


def carve_hull(cams, masks, bounds, step=0.002, min_views=None):
    """Voxels whose projection lies inside the mask in all (or ``min_views``) views. Returns centres (n, 3)."""
    pts, _ = voxel_grid(bounds, step)
    need = len(cams) if min_views is None else min_views
    votes = np.zeros(len(pts), int)
    for cam, mask in zip(cams, masks):
        u, v, z = cam.project(pts)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        w, h = cam.size_wh
        ok = (z > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        inside = np.zeros(len(pts), bool)
        inside[ok] = mask[vi[ok], ui[ok]]
        votes += inside
    return pts[votes >= need]


def project_voxels(cam, centres, z_max, step, dilate=1):
    """Silhouette of the hull voxels with z <= z_max in ``cam`` (splatted, then dilated)."""
    keep = centres[centres[:, 2] <= z_max]
    w, h = cam.size_wh
    out = np.zeros((h, w), np.uint8)
    if len(keep) == 0:
        return out.astype(bool)
    u, v, z = cam.project(keep)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (z > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out[vi[ok], ui[ok]] = 1
    # a voxel of size `step` covers about f*step/z pixels: close the gaps with a matching kernel
    size = int(np.clip(round(cam.f * step / np.median(z[ok]) if ok.any() else 1), 1, 15)) + 2 * dilate
    import cv2
    k = np.ones((size, size), np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
    return out.astype(bool)
