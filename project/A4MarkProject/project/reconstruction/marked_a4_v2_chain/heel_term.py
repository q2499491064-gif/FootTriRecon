"""H2: heel contour term for the FIND refit (mesh silhouette against a foot + ankle + leg mask around the heel).

The FOCUS mask is cut at the ankle (no heel evidence) and the TOC / paper terms of the refit say nothing about where the back of the heel
ends, so the prior pulls the heel inward and the foot comes out short. With a mask that contains the heel (SAM 2.1 leg masks, scripts/
segment_sam_leg.py) the viewing rays through the mask contour around the heel must be tangent to the mesh: the silhouette of the fitted mesh
has to end exactly where the mask ends. The term is the contour Chamfer distance in the image, in both directions, restricted to a window
around the projected heel vertices (pixel^2, full-resolution 480 x 640 frame):

    outside  = mean over heel vertices of relu(SDF_mask(uv) - slack)^2            mesh must not cross the mask contour (rays are not cut)
    reach    = mean over contour points c in the window of min(min_i |c - uv_i|^2, tau^2)    mesh silhouette must reach the contour (tangency)

``uv_i`` are the projections of all mesh vertices (the contour of a smooth surface is touched by vertices of its occluding rim, whose spacing is
about 1 mm), ``SDF_mask`` is the signed distance to the mask in pixels (positive outside), ``tau`` truncates the reach term so that contour of
the leg above the mesh stub (which the mesh cannot reach) is ignored. Heel vertices: template vertices of the rear 12 % of the foot length up to
90 mm above the sole (the heel and Achilles surface, not the leg stub). The window is fixed at the start (30 px around the projected heel
vertices of the initial mesh). A soft-silhouette renderer was tried first; PyTorch3D's ``dists`` of these dense meshes are not usable for it.
"""
import zipfile

import cv2
import numpy as np
import torch

HEEL_X_FRACTION = 0.12            # rear fraction of the template length (long axis x, toe +x)
HEEL_Z_ABOVE_SOLE = 0.09          # metres above the sole
MAX_CONTOUR_POINTS = 400


def heel_indices(template_verts, region='heel'):
    """Indices of the vertices the contour term acts on, in the FIND template (metres; x long axis with the toe at +x, z up, sole at the minimum z).

    ``heel``: the rear 12 % of the foot length up to 90 mm above the sole (the heel and Achilles surface); ``foot``: the whole foot up to 90 mm above
    the sole (heel, sides, toes: the whole contour of the foot, the leg stub excluded), which also stops the fit from satisfying the heel by
    enlarging the whole foot.
    """
    v = np.asarray(template_verts)
    length = v[:, 0].max() - v[:, 0].min()
    low = v[:, 2] <= v[:, 2].min() + HEEL_Z_ABOVE_SOLE
    if region == 'foot':
        return np.flatnonzero(low)
    return np.flatnonzero((v[:, 0] <= v[:, 0].min() + HEEL_X_FRACTION * length) & low)


def read_mask_zip(path, group, view):
    with zipfile.ZipFile(path) as z:
        image = cv2.imdecode(np.frombuffer(z.read(f'{group}/{view}.png'), np.uint8), cv2.IMREAD_UNCHANGED)
    return (image[..., 0] if image.ndim == 3 else image) > 0


def project(points, k, r, t):
    cam = points @ r.T + t
    return cam[:, :2] / cam[:, 2:3] @ k[:2, :2].T + k[:2, 2]


def load_heel_evidence(mask_zip, group, camera_estimate, views, heel_vertices_native, device, window_px=30):
    """Per view: signed distance map of the mask, contour points in the heel window and the camera.

    ``camera_estimate``: the chain's ``camera_estimate.json`` (OpenCV cameras of the 480 x 640 frame, world in native units = mm / 297);
    ``heel_vertices_native``: (n, 3) heel vertices of the initial mesh in the same world.
    """
    rows = []
    for view in views:
        c = camera_estimate['views'][view]
        k, r, t = np.array(c['K'], float), np.array(c['rotation'], float), np.array(c['translation'], float)
        mask = read_mask_zip(mask_zip, group, view)
        h, w = mask.shape
        uv = project(np.asarray(heel_vertices_native, float), k, r, t)
        window = np.zeros((h, w), np.uint8)
        for x, y in np.round(uv).astype(int):
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(window, (int(x), int(y)), window_px, 1, -1)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        points = np.concatenate([c_[:, 0, :] for c_ in contours]) if contours else np.zeros((0, 2), int)
        points = points[window[points[:, 1], points[:, 0]] > 0].astype(np.float32)
        # contour pixels on the frame border are not mask boundary evidence (the leg continues out of the frame)
        points = points[(points[:, 0] > 1) & (points[:, 0] < w - 2) & (points[:, 1] > 1) & (points[:, 1] < h - 2)]
        if len(points) > MAX_CONTOUR_POINTS:
            points = points[np.linspace(0, len(points) - 1, MAX_CONTOUR_POINTS).astype(int)]
        sdf = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        rows.append(dict(view=view, sdf=torch.from_numpy(sdf.astype(np.float32)).to(device), contour=torch.from_numpy(points).to(device),
                         k=torch.tensor(k, dtype=torch.float32, device=device), r=torch.tensor(r, dtype=torch.float32, device=device),
                         t=torch.tensor(t, dtype=torch.float32, device=device), size=(h, w)))
    return dict(views=rows, contour_points=[len(x['contour']) for x in rows])


def heel_loss(vertices, heel_idx, evidence, tau=25.0, slack=1.0):
    """(outside + reach) averaged over views, in pixel^2; also returns per-view diagnostics (median reach distance, share of heel vertices outside)."""
    total = vertices.sum() * 0
    stats = []
    for item in evidence['views']:
        k, r, t = item['k'], item['r'], item['t']
        uv_all = project(vertices, k, r, t)
        uv_heel = uv_all[heel_idx]
        h, w = item['size']
        grid = torch.stack([uv_heel[:, 0] / (w - 1) * 2 - 1, uv_heel[:, 1] / (h - 1) * 2 - 1], -1)[None, None]
        sdf = torch.nn.functional.grid_sample(item['sdf'][None, None], grid, align_corners=True, padding_mode='border')[0, 0, 0]
        outside = torch.relu(sdf - slack).square().mean()
        if len(item['contour']):
            nearest = torch.cdist(item['contour'], uv_all).min(1).values
            reach = torch.clamp(nearest.square(), max=tau ** 2).mean()
        else:
            nearest, reach = torch.zeros(0, device=vertices.device), vertices.sum() * 0
        total = total + outside + reach
        stats.append(dict(view=item['view'], outside_loss=float(outside.detach()), reach_loss=float(reach.detach()),
                          median_reach_px=float(nearest.median()) if len(nearest) else None,
                          share_heel_vertices_outside=float((sdf > slack).float().mean().detach())))
    return total / len(evidence['views']), stats
