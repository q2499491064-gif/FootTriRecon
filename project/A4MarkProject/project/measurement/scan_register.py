"""Registration of a hand-held scan to the calibration sheet S1 (A7: reference values from scans).

Frame of S1: X to the right along the printed page, Y toward the top of the page (= -y of `board_spec.json`, which runs down the page), Z up from the paper, origin at the top-left corner of the page,
mm.  It is right-handed: a proper rotation takes the scanner frame to it, so a left foot stays a left foot.  Three ways to find the transform (the protocol's tiers, decided by the trial scan):

  color   the texture of the ground (paper) is rendered as a top view and the ChArUco blocks are detected in it (`reconstruction.marked_a4_v2.detect_board`); rigid fit of the detected landmarks to
          the printed positions (the similarity scale is reported, not applied).
  holes   four 6 mm reflective markers left round holes in the ground: circle fits of the hole boundaries, matched to the marker positions in S1 found in the footprint photo.
  cones   four 3D-printed cones (base 15 mm, height 12 mm): centres of the cone cross-sections at 2-3 mm height, matched in the same way.

Common first step: the ground plane (largest flat area, paper and floor are coplanar to the paper thickness) becomes Z = 0 with Z pointing to the side the foot is on.
"""
import itertools

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .scan_floor import rotation_to_z
from .scan_io import sample_texture


# ---------------------------------------------------------------------------------------------------------------------------------------------------- ground plane

def face_geometry(V, F):
    """(centroids, unit normals, areas) of the faces."""
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(n, axis=1)
    return tri.mean(1), n / np.maximum(a2[:, None], 1e-12), 0.5 * a2


def fit_ground_plane(V, F, tol=0.8, n_seeds=80, seed=0, refine_iter=4):
    """Largest plane of the mesh by face area: seeds are drawn by area, the plane through a seed face collects the faces whose centroid lies within tol and whose normal is within 11 deg of it, then a
    least-squares refit with area weights.  The normal points to the side of the foot (the side the vertices reach farther).  Returns dict(point, normal, rms, area_mm2, n_faces, tol)."""
    c, n, a = face_geometry(V, F)
    rng = np.random.default_rng(seed)
    seeds = rng.choice(len(F), size=min(n_seeds, len(F)), replace=False, p=a / a.sum())
    best, bi = -1.0, int(seeds[0])
    for i in seeds:
        ok = (np.abs((c - c[i]) @ n[i]) <= tol) & (np.abs(n @ n[i]) >= 0.98)
        s = a[ok].sum()
        if s > best:
            best, bi = s, int(i)
    p0, nn = c[bi].copy(), n[bi].copy()
    ok = None
    for _ in range(refine_iter):
        ok = (np.abs((c - p0) @ nn) <= tol) & (np.abs(n @ nn) >= 0.98)
        w = a[ok]
        p0 = (c[ok] * w[:, None]).sum(0) / w.sum()
        _, _, vt = np.linalg.svd(np.sqrt(w)[:, None] * (c[ok] - p0), full_matrices=False)
        new = vt[-1]
        nn = new if new @ nn >= 0 else -new
    h = (V - p0) @ nn
    if np.percentile(h, 99.5) < -np.percentile(h, 0.5):
        nn = -nn
    d = (c[ok] - p0) @ nn
    return dict(point=p0, normal=nn, rms=float(np.sqrt(np.mean(d ** 2))), area_mm2=float(a[ok].sum()), n_faces=int(ok.sum()), tol=float(tol))


def to_plane_frame(V, plane):
    """(Vp, R0): Vp = (V - point) R0^T with R0 a proper rotation taking the plane normal to +z."""
    R0 = rotation_to_z(plane['normal'])
    return (np.asarray(V, float) - plane['point']) @ R0.T, R0


# ---------------------------------------------------------------------------------------------------------------------------------------------------- top view of the ground

def render_ground(Vp, F, uv, mat, textures, ppm=6.0, ztol=1.0, max_samples=3_000_000):
    """Top view of the textured ground faces (all vertices within ztol of z = 0) of a mesh in the plane frame, as seen from above (x to the right, y up the screen).  Pixel centres are at integer
    coordinates: pixel (px, py) is the point x = x0 + (px + 0.5) / ppm, y = y1 - (py + 0.5) / ppm.  Triangles are sampled on a barycentric lattice finer than half a pixel and the colours of the samples
    that fall on a pixel are averaged; single missing pixels are filled.  Returns dict(image BGR uint8, x0, y1, ppm, valid)."""
    if uv is None:
        raise ValueError('the mesh has no texture coordinates')
    g = np.abs(Vp[F][:, :, 2]).max(1) <= ztol
    if not g.any():
        raise ValueError('no ground faces in the plane frame')
    Fg, uvg, mg = F[g], uv[g], mat[g]
    xy = Vp[Fg][:, :, :2]
    lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
    x0, y1 = lo[0] - 1.0 / ppm, hi[1] + 1.0 / ppm
    W, H = int(np.ceil((hi[0] - lo[0]) * ppm)) + 3, int(np.ceil((hi[1] - lo[1]) * ppm)) + 3
    acc = np.zeros((H * W, 3))
    cnt = np.zeros(H * W)
    px = np.stack([(xy[:, :, 0] - x0) * ppm - 0.5, (y1 - xy[:, :, 1]) * ppm - 0.5], axis=2)
    edge = np.maximum.reduce([np.linalg.norm(px[:, 1] - px[:, 0], axis=1), np.linalg.norm(px[:, 2] - px[:, 1], axis=1), np.linalg.norm(px[:, 0] - px[:, 2], axis=1)])
    ndiv = np.clip(np.ceil(2.0 * edge).astype(int), 1, 64)
    for m, tex in enumerate(textures):
        if tex is None:
            continue
        for nd in np.unique(ndiv[mg == m]):
            ij = np.array([(i, j) for i in range(nd + 1) for j in range(nd + 1 - i)], float)
            B = np.stack([1.0 - (ij[:, 0] + ij[:, 1]) / nd, ij[:, 0] / nd, ij[:, 1] / nd], axis=1)               # (K, 3)
            idx = np.nonzero((mg == m) & (ndiv == nd))[0]
            step = max(1, max_samples // len(B))
            for s in range(0, len(idx), step):
                k = idx[s:s + step]
                p = np.einsum('kj,mjc->mkc', B, px[k]).reshape(-1, 2)
                t = np.einsum('kj,mjc->mkc', B, uvg[k]).reshape(-1, 2)
                col = sample_texture(tex, t).astype(float)
                ix, iy = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
                ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                flat = iy[ok] * W + ix[ok]
                cnt += np.bincount(flat, minlength=H * W)
                for ch in range(3):
                    acc[:, ch] += np.bincount(flat, weights=col[ok, ch], minlength=H * W)
    valid = (cnt > 0).reshape(H, W)
    img = np.zeros((H * W, 3), np.uint8)
    nz = cnt > 0
    img[nz] = np.clip(acc[nz] / cnt[nz, None], 0, 255).astype(np.uint8)
    img = img.reshape(H, W, 3)
    closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    gaps = closed & ~valid
    if gaps.any():
        img = cv2.inpaint(img, gaps.astype(np.uint8) * 255, 2, cv2.INPAINT_TELEA)
        valid = closed
    return dict(image=img, x0=float(x0), y1=float(y1), ppm=float(ppm), valid=valid)


def pixel_to_plane(top, xy_px):
    xy_px = np.asarray(xy_px, float)
    return np.stack([top['x0'] + (xy_px[:, 0] + 0.5) / top['ppm'], top['y1'] - (xy_px[:, 1] + 0.5) / top['ppm']], axis=1)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- rigid / similarity fits

def fit_rigid_2d(P, Q, scale=False):
    """Proper rotation R (2x2), translation t and, with scale=True, the similarity scale s such that Q ~ s R P + t (Umeyama, reflections excluded).  Returns (R, t, s)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    mp, mq = P.mean(0), Q.mean(0)
    A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (A ** 2).sum()) if scale else 1.0
    t = mq - s * R @ mp
    return R, t, s


def match_points(scan_xy, s1_xy, max_rms=2.0):
    """Match unordered scan points to unordered S1 points (3-8 points): the rigid fit with the smallest residual over all assignments.  Returns dict(R, t, rms, second_rms, pairs) or None.
    `second_rms` is the best residual of an assignment that differs from the best one (a symmetric arrangement of the points shows as second_rms ~ rms)."""
    scan_xy, s1_xy = np.asarray(scan_xy, float), np.asarray(s1_xy, float)
    k = len(s1_xy)
    if len(scan_xy) < k or k < 3:
        return None
    best, fits = None, []
    for sel in itertools.combinations(range(len(scan_xy)), k):
        for perm in itertools.permutations(range(k)):
            P, Q = scan_xy[list(sel)], s1_xy[list(perm)]
            R, t, _ = fit_rigid_2d(P, Q)
            r = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
            fits.append((r, sel, perm, R, t))
    fits.sort(key=lambda x: x[0])
    r, sel, perm, R, t = fits[0]
    if r > max_rms:
        return None
    second = fits[1][0] if len(fits) > 1 else float('nan')                    # every other entry is a different assignment
    return dict(R=R, t=t, rms=r, second_rms=float(second), pairs=[(int(a), int(b)) for a, b in zip(sel, perm)])


# ---------------------------------------------------------------------------------------------------------------------------------------------------- tier color

def diamond_of_label(label):
    return label.split(':')[1] if label.startswith('s:') else None


def register_color(Vp, F, uv, mat, textures, spec, ppm=6.0, block_offsets=None, max_rms=0.6, min_points=12):
    """Detect the ChArUco blocks in the top view of the ground and fit the plane frame to S1.  block_offsets: {block name: (dx, dy)} in board mm added to the printed positions of that block's
    landmarks (measured block positions).  Returns dict(ok, R2, t2, scale, rms, max, n_points, blocks, scale_dev_mm, reason, top)."""
    from reconstruction.marked_a4_v2.detect import detect_board
    top = render_ground(Vp, F, uv, mat, textures, ppm=ppm)
    obs = detect_board(top['image'], spec)
    out = dict(ok=False, tier='color', status=obs['status'], reason=obs.get('reason'), n_points=0, top=top)
    pts = [p for p in obs['points']]
    if obs['status'] != 'ok' or len(pts) < min_points:
        out['reason'] = out['reason'] or f'only {len(pts)} landmarks'
        return out
    offs = block_offsets or {}
    P = pixel_to_plane(top, [p['image_px'] for p in pts])
    Q = []
    names = []
    for p in pts:
        d = diamond_of_label(p['label']) or spec.marker_diamond[int(p['label'][1:].split(':')[0])]
        dx, dy = offs.get(d, (0.0, 0.0))
        bx, by = p['board_mm']
        Q.append([bx + dx, -(by + dy)])                                           # board y runs down the page, S1 Y up
        names.append(d)
    Q = np.array(Q)
    R, t, s = fit_rigid_2d(P, Q, scale=True)
    Rr, tr, _ = fit_rigid_2d(P, Q, scale=False)
    res = np.linalg.norm(P @ Rr.T + tr - Q, axis=1)
    blocks = {}
    for d in sorted(set(names)):
        sel = np.array([n == d for n in names])
        blocks[d] = dict(n=int(sel.sum()), rms=float(np.sqrt(np.mean(res[sel] ** 2))), centroid_s1=Q[sel].mean(0).tolist(), centroid_scan=P[sel].mean(0).tolist())
    out.update(ok=bool(np.sqrt(np.mean(res ** 2)) <= max_rms), R2=Rr, t2=tr, scale=float(s), rms=float(np.sqrt(np.mean(res ** 2))), max=float(res.max()), n_points=len(pts), blocks=blocks,
               scale_dev_mm_150=float((s - 1.0) * 150.0), homography_rms_px=obs.get('homography_rms_px'))
    if not out['ok']:
        out['reason'] = f'registration residual {out["rms"]:.2f} mm above {max_rms} mm'
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------- tiers holes / cones

def fit_circle(xy):
    """Algebraic (Kasa) circle fit: (centre, radius, rms of the radial residual)."""
    xy = np.asarray(xy, float)
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    return c, r, float(np.sqrt(np.mean((np.linalg.norm(xy - c, axis=1) - r) ** 2)))


def _angular_gap(xy, c):
    a = np.sort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return float(np.degrees(gaps.max()))


def find_marker_holes(Vp, F, ztol=1.0, r_range=(2.0, 4.5), max_rms=0.35, max_gap_deg=90.0):
    """Round holes in the ground (boundary loops of the ground faces that are circles of radius 2-4.5 mm).  Returns a list of dict(centre (plane frame), radius, rms)."""
    from .open_section import boundary_components
    g = np.abs(Vp[F][:, :, 2]).max(1) <= ztol
    out = []
    for comp in boundary_components(Vp, F[g]):
        if len(comp) < 8:
            continue
        xy = Vp[comp, :2]
        if np.ptp(xy, axis=0).max() > 2 * r_range[1] + 2.0:
            continue
        c, r, rms = fit_circle(xy)
        if r_range[0] <= r <= r_range[1] and rms <= max_rms and _angular_gap(xy, c) <= max_gap_deg:
            out.append(dict(centre=c, radius=r, rms=rms, n=int(len(comp))))
    return out


def find_cones(Vp, F, ztol=1.5, h_range=(8.0, 16.0), d_range=(8.0, 22.0), band=(1.5, 3.5)):
    """Small protrusions from the ground (the 3D-printed cones): connected pieces of the faces above ztol with height 8-16 mm and a footprint of 8-22 mm.  The centre is the circle fit of the
    vertices in the height band `band` (a right cone has the same axis at every height).  Returns a list of dict(centre, height, diameter)."""
    up = np.abs(Vp[F][:, :, 2]).max(1) > ztol
    Fu = F[up]
    if len(Fu) == 0:
        return []
    used = np.unique(Fu)
    idx = -np.ones(len(Vp), int)
    idx[used] = np.arange(len(used))
    r, c = idx[Fu[:, 0]], idx[Fu[:, 1]]
    r2, c2 = idx[Fu[:, 1]], idx[Fu[:, 2]]
    n, lab = connected_components(coo_matrix((np.ones(len(r) + len(r2)), (np.r_[r, r2], np.r_[c, c2])), shape=(len(used), len(used))), directed=False)
    out = []
    for k in range(n):
        vi = used[lab == k]
        if len(vi) < 20:
            continue
        P = Vp[vi]
        h = float(P[:, 2].max())
        d = float(np.ptp(P[:, :2], axis=0).max())
        if not (h_range[0] <= h <= h_range[1] and d_range[0] <= d <= d_range[1]):
            continue
        sel = P[(P[:, 2] >= band[0]) & (P[:, 2] <= band[1])]
        if len(sel) < 6:
            continue
        cen, rad, rms = fit_circle(sel[:, :2])
        out.append(dict(centre=cen, height=h, diameter=d, rms=rms))
    return out


def register_points(centres, marker_xy_s1, max_rms=1.0, tier='holes'):
    """Rigid fit of detected marker centres (plane frame) to the marker positions in S1 (from the footprint photo)."""
    out = dict(ok=False, tier=tier, n_points=int(len(centres)))
    m = match_points(np.asarray(centres, float), np.asarray(marker_xy_s1, float), max_rms=max_rms)
    if m is None:
        out['reason'] = f'no assignment of {len(centres)} detected points to {len(marker_xy_s1)} S1 points within {max_rms} mm'
        return out
    out.update(ok=True, R2=m['R'], t2=m['t'], rms=m['rms'], second_rms=m['second_rms'], pairs=m['pairs'], ambiguous=bool(m['second_rms'] < 3.0 * max(m['rms'], 0.05)))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------- apply

def apply_transform(Vp, R2, t2):
    """Plane frame -> S1: x, y by the rigid 2D transform, z unchanged."""
    out = np.array(Vp, float)
    out[:, :2] = Vp[:, :2] @ R2.T + t2
    return out


def register_scan(mesh, spec, tiers=('color', 'holes', 'cones'), marker_xy_s1=None, ppm=6.0, block_offsets=None, plane=None):
    """Put a textured scan (`scan_io.read_textured_obj`) in the frame of S1.  marker_xy_s1: (k, 2) positions of the markers in S1 (X, Y up the page), or {'holes': ..., 'cones': ...} when the two kinds
    sit at different positions.  Returns dict(V (n, 3) S1 frame, plane, registration (the tier that worked), attempts)."""
    V, F = mesh['V'], mesh['F']
    plane = plane or fit_ground_plane(V, F)
    Vp, R0 = to_plane_frame(V, plane)
    attempts, reg = [], None
    for tier in tiers:
        if tier == 'color':
            if mesh.get('uv') is None or not any(t is not None for t in mesh['textures']):
                attempts.append(dict(tier='color', ok=False, reason='no texture'))
                continue
            r = register_color(Vp, F, mesh['uv'], mesh['mat'], mesh['textures'], spec, ppm=ppm, block_offsets=block_offsets)
        elif tier in ('holes', 'cones'):
            xy = marker_xy_s1.get(tier) if isinstance(marker_xy_s1, dict) else marker_xy_s1
            if xy is None or len(xy) == 0:
                attempts.append(dict(tier=tier, ok=False, reason='no marker positions in S1'))
                continue
            found = find_marker_holes(Vp, F) if tier == 'holes' else find_cones(Vp, F)
            r = register_points([f['centre'] for f in found], xy, tier=tier) if len(found) >= len(xy) else dict(ok=False, tier=tier, reason=f'{len(found)} {tier} found, {len(xy)} needed')
        else:
            raise ValueError(tier)
        attempts.append({k: v for k, v in r.items() if k not in ('top', 'R2', 't2')})
        if r['ok']:
            reg = r
            break
    if reg is None:
        return dict(V=None, plane=plane, registration=None, attempts=attempts, ok=False)
    return dict(V=apply_transform(Vp, reg['R2'], reg['t2']), plane=plane, registration={k: v for k, v in reg.items() if k != 'top'}, attempts=attempts, ok=True)
