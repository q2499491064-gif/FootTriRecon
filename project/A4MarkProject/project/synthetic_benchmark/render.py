"""G-tier rendering: binary masks, labelled outer contours with realistic noise, board corners.

No appearance model. Requires numpy, scipy, opencv-python.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .cameras import project, camera_centre

SHIFT = 4  # cv2.fillPoly fixed-point sub-pixel bits


NEAR_MM = 20.0   # triangles are clipped to depth >= NEAR_MM and |x|,|y| <= XMAX * depth (normalised coords)
XMAX = 3.0       # far outside the field of view (half-diagonal is ~0.8): keeps the radial polynomial monotonic


def _clip_polygon(poly):
    """Sutherland-Hodgman clip of a camera-space polygon (k,3) against depth and side planes."""
    planes = [(0.0, 0.0, 1.0, -NEAR_MM), (-1.0, 0.0, XMAX, 0.0), (1.0, 0.0, XMAX, 0.0),
              (0.0, -1.0, XMAX, 0.0), (0.0, 1.0, XMAX, 0.0)]
    for a, b, c, d in planes:
        if len(poly) == 0:
            break
        dist = poly @ np.array([a, b, c]) + d
        out = []
        for i in range(len(poly)):
            j = (i + 1) % len(poly)
            if dist[i] >= 0:
                out.append(poly[i])
            if (dist[i] >= 0) != (dist[j] >= 0):
                tt = dist[i] / (dist[i] - dist[j])
                out.append(poly[i] + tt * (poly[j] - poly[i]))
        poly = np.array(out)
    return poly


def raster_mask(V, F, cam):
    """Binary mask of a closed or open mesh. Triangles crossing the near plane or far outside the frustum are
    clipped first (a leg proxy reaching past the camera would otherwise vanish or overflow the fixed-point fill)."""
    W, H = cam['image_size']
    R, t = np.asarray(cam['R']), np.asarray(cam['t'])
    Xc = V @ R.T + t
    z = Xc[:, 2]
    zs = np.maximum(z, 1e-9)
    inside = (z >= NEAR_MM) & (np.abs(Xc[:, 0]) <= XMAX * zs) & (np.abs(Xc[:, 1]) <= XMAX * zs)
    ok = inside[F].all(1)
    with np.errstate(all='ignore'):
        uv, _ = project(V, cam)
    uv = np.where(inside[:, None], uv, 0.0)
    tri = np.round(uv[F[ok]] * (1 << SHIFT)).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    # one call per triangle: cv2.fillPoly with many overlapping polygons uses an even-odd
    # rule and would punch holes where triangles overlap in projection
    for t3 in tri:
        cv2.fillConvexPoly(mask, t3, 255, lineType=cv2.LINE_8, shift=SHIFT)
    for f in F[~ok]:
        poly = _clip_polygon(Xc[f])
        if len(poly) < 3:
            continue
        uvp, _ = project(poly, dict(cam, R=np.eye(3).tolist(), t=[0.0, 0.0, 0.0]))
        cv2.fillConvexPoly(mask, np.round(uvp * (1 << SHIFT)).astype(np.int32), 255, lineType=cv2.LINE_8, shift=SHIFT)
    return mask


def silhouette_edges(V, F, cam):
    """Mesh edges on the silhouette (shared by a front- and a back-facing triangle) plus boundary edges of open meshes."""
    C = camera_centre(cam)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    front = np.einsum('ij,ij->i', n, C - V[F].mean(1)) > 0
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    e, o = edges[order], owner[order]
    same = (e[1:] == e[:-1]).all(1)
    i = np.flatnonzero(same)
    sil = front[o[i]] != front[o[i + 1]]
    # boundary edges of open meshes also bound the silhouette
    counts_unique, idx, cnt = np.unique(e, axis=0, return_index=True, return_counts=True)
    boundary = counts_unique[cnt == 1]
    return np.concatenate([e[i[sil]], boundary])


def sample_silhouette(V, E, cam, step_px=1.0, max_n=64):
    """Points along the silhouette edges at ~step_px spacing in the image: (uv (m,2), 3D points (m,3)).

    Attribution to the nearest silhouette *vertex* (vertex spacing ~10 px at 1 mm resolution) gave P95 errors of
    4-7 px; the nearest point on the edges is limited by the mask quantisation only."""
    uv0, d0 = project(V[E[:, 0]], cam)
    uv1, d1 = project(V[E[:, 1]], cam)
    ok = (d0 > 1.0) & (d1 > 1.0)
    E, uv0, uv1 = E[ok], uv0[ok], uv1[ok]
    n = np.clip(np.ceil(np.linalg.norm(uv1 - uv0, axis=1) / step_px).astype(int) + 1, 2, max_n)
    rep = np.repeat(np.arange(len(E)), n)
    start = np.cumsum(n) - n
    t = (np.arange(n.sum()) - np.repeat(start, n)) / (n[rep] - 1)
    P = V[E[rep, 0]] + t[:, None] * (V[E[rep, 1]] - V[E[rep, 0]])
    uv, _ = project(P, cam)
    return uv, P


def outer_contour(mask):
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    return c


def contour_normals(c):
    tg = np.roll(c, -3, 0) - np.roll(c, 3, 0)
    n = np.stack([tg[:, 1], -tg[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return n  # sign fixed by caller (outward)


def labelled_contour(V_foot, F_foot, V_leg, F_leg, cam, rng, cfg, foot_axis, medial_dir, s0, L):
    """Return dict with true/noisy contour points, outward normals and labels.

    label: 0 = foot outline (real), 1 = leg (real but not foot), 2 = image border (truncated).
    region: 0 heel (u<0.15), 1 toe (u>0.85), 2 medial side, 3 lateral side, -1 n/a.
    """
    W, H = cam['image_size']
    m_foot = raster_mask(V_foot, F_foot, cam)
    m_leg = raster_mask(V_leg, F_leg, cam) if len(V_leg) else np.zeros_like(m_foot)
    mask = np.maximum(m_foot, m_leg)
    c = outer_contour(mask)
    n = contour_normals(c)
    probe = np.round(c + 2.5 * n).astype(int)
    inside = mask[np.clip(probe[:, 1], 0, H - 1), np.clip(probe[:, 0], 0, W - 1)] > 0
    n[inside] *= -1  # make normals point outward
    label = np.zeros(len(c), int)
    border = (c[:, 0] <= 1) | (c[:, 1] <= 1) | (c[:, 0] >= W - 2) | (c[:, 1] >= H - 2)
    leg_near = cv2.dilate(m_leg, np.ones((5, 5), np.uint8))
    foot_near = cv2.dilate(m_foot, np.ones((3, 3), np.uint8))
    ci = np.round(c).astype(int)
    on_leg = (leg_near[ci[:, 1], ci[:, 0]] > 0) & (foot_near[ci[:, 1], ci[:, 0]] == 0)
    label[on_leg] = 1
    label[border] = 2
    # 3D attribution via projected silhouette vertices of the foot
    uvs, Ps = sample_silhouette(V_foot, silhouette_edges(V_foot, F_foot, cam), cam)
    d, j = cKDTree(uvs).query(c)
    P = Ps[j]
    z = P[:, 2]
    u = ((P[:, :2] @ foot_axis) - s0) / L
    side = P[:, :2] @ medial_dir - (V_foot[:, :2] @ medial_dir).mean()
    region = np.where(u < 0.15, 0, np.where(u > 0.85, 1, np.where(side > 0, 2, 3)))
    region[label != 0] = -1
    # noise: correlated along the contour + contact-shadow inward bias near the floor
    sig = cfg.get('contour_sigma_px', 0.8)
    ell = cfg.get('contour_corr_px', 15.0)
    white = rng.normal(0, 1, len(c))
    corr = gaussian_filter1d(white, ell, mode='wrap')
    corr *= sig / max(corr.std(), 1e-9)
    shadow = np.zeros(len(c))
    low = (label == 0) & (z < cfg.get('shadow_z_mm', 5.0)) & np.isin(region, [0, 1])
    shadow[low] = -rng.uniform(*cfg.get('shadow_bias_px', (0.5, 2.5)))
    c_obs = c + (corr + shadow)[:, None] * n
    return dict(uv_true=c, uv_obs=c_obs, normal=n, label=label, region=region, z_mm=z,
                u=u, attribution_px=d, shadow_bias_px=shadow), mask, m_leg


def board_observations(corners, cam, mask, rng, cfg):
    """Project board corners; decide detectability; add detector noise."""
    W, H = cam['image_size']
    X = np.array([c['world'] for c in corners])
    uv, depth = project(X, cam)
    occl = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    margin = cfg.get('border_margin_px', 5)
    inside = (uv[:, 0] > margin) & (uv[:, 1] > margin) & (uv[:, 0] < W - margin) & (uv[:, 1] < H - margin) & (depth > 0)
    ui = np.clip(np.round(uv).astype(int), [0, 0], [W - 1, H - 1])
    free = occl[ui[:, 1], ui[:, 0]] == 0
    vis = inside & free
    # an ArUco marker is detected only if all 4 corners are visible and its side is >= min px
    out = []
    groups = {}
    for i, c in enumerate(corners):
        if c['type'] == 'aruco':
            groups.setdefault((c['block'], c['marker']), []).append(i)
    marker_ok = {}
    for key, idx in groups.items():
        side = np.mean(np.linalg.norm(uv[idx] - np.roll(uv[idx], 1, 0), axis=1))
        marker_ok[key] = bool(vis[idx].all() and side >= cfg.get('min_marker_px', 25))
    for i, c in enumerate(corners):
        if c['type'] == 'aruco':
            detected = marker_ok[(c['block'], c['marker'])]
            sd = cfg.get('aruco_sigma_px', 0.4)
        else:
            # a saddle needs the neighbouring markers of its block to be decoded (seeded detection)
            near = [marker_ok[(c['block'], m)] for m in range(4)]
            detected = bool(vis[i] and sum(near) >= 2)
            sd = cfg.get('saddle_sigma_px', 0.15)
        obs = uv[i] + rng.normal(0, sd, 2)
        if detected and rng.random() < cfg.get('outlier_rate', 0.0):
            obs = obs + rng.normal(0, 3.0, 2)
        out.append(dict(**c, uv_true=uv[i].tolist(), uv_obs=obs.tolist() if detected else None,
                        detected=bool(detected)))
    return out
