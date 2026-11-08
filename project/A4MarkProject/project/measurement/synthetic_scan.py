"""Synthetic hand-held scans for the reference-value pipeline (tests and dry runs): a foot mesh (floor z = 0, mm) standing on a textured calibration sheet S1, in an arbitrary scanner frame.

The ground is a Delaunay triangulation of the sheet and a margin (the foot's contact area is cut out, as a scanner never sees under the foot), textured with the printed S1 (`marked_a4_v2.synthetic.render_texture`);
optionally four marker holes (6 mm) or four cones (base 15 mm, height 12 mm) near the corners of the sheet, and a second foot beside the sheet.  `truth` carries the S1 -> scanner transform.
"""
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.transform import Rotation

from .scan_io import write_textured_obj


def board_texture(spec, ppm=8.0, margin_mm=40.0, paper=235, ink=18, outside=90, diamond_offsets=None):
    """BGR texture of the page plus a margin; returns (texture, ppm, margin_mm, (u, v) of a skin-coloured patch in the margin)."""
    from reconstruction.marked_a4_v2.synthetic import render_texture
    tex, ppm, outside_val = render_texture(spec, ppm=ppm, paper=paper, ink=ink, outside=outside, diamond_offsets=diamond_offsets)
    m = int(round(margin_mm * ppm))
    gray = np.full((tex.shape[0] + 2 * m, tex.shape[1] + 2 * m), outside_val, np.uint8)
    gray[m:m + tex.shape[0], m:m + tex.shape[1]] = tex
    bgr = np.repeat(gray[:, :, None], 3, axis=2)
    bgr[2:2 + int(10 * ppm), 2:2 + int(10 * ppm)] = (110, 150, 205)                       # skin patch in the corner of the margin
    return bgr, float(ppm), float(margin_mm), ((2 + 5 * ppm) / bgr.shape[1], 1.0 - (2 + 5 * ppm) / bgr.shape[0])


def _uv_of_ground(XY, spec, ppm, margin, shape_hw):
    h, w = shape_hw
    xb, yb = XY[:, 0], -XY[:, 1]
    return np.stack([(xb + margin) * ppm / w, 1.0 - (yb + margin) * ppm / h], axis=1)


def ground_mesh(spec, cutout_hull_xy=None, holes=(), cones=(), spacing=1.5, margin=40.0, ppm=8.0, tex_shape=None, ring_n=48, cone_r=7.5, cone_h=12.0, seed=0):
    """(V, F, uv_per_face, n_ground_faces): holes = [(cx, cy, r)] cut out as exact circles, cones = [(cx, cy)] added on top of an exact circular hole of radius cone_r."""
    W, H = spec.page_mm
    xs = np.arange(-margin, W + margin + 1e-9, spacing)
    ys = np.arange(-(H + margin), margin + 1e-9, spacing)
    rng = np.random.default_rng(seed)
    G = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2) + rng.normal(0, 0.05 * spacing, (len(xs) * len(ys), 2))
    discs = [(cx, cy, r) for cx, cy, r in holes] + [(cx, cy, cone_r) for cx, cy in cones]
    keep = np.ones(len(G), bool)
    for cx, cy, r in discs:
        keep &= np.hypot(G[:, 0] - cx, G[:, 1] - cy) > r + 0.6 * spacing
    pts = [G[keep]]
    ang = np.linspace(0, 2 * np.pi, ring_n, endpoint=False)
    ring_index = []
    start = len(pts[0])
    for cx, cy, r in discs:
        ring = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
        pts.append(ring)
        ring_index.append(np.arange(start, start + ring_n))
        start += ring_n
    P = np.vstack(pts)
    tri = Delaunay(P).simplices
    cen = P[tri].mean(1)
    drop = np.zeros(len(tri), bool)
    for cx, cy, r in discs:
        drop |= np.hypot(cen[:, 0] - cx, cen[:, 1] - cy) < r * 0.999
    if cutout_hull_xy is not None:
        drop |= Delaunay(cutout_hull_xy).find_simplex(cen) >= 0
    tri = tri[~drop]
    d1, d2 = P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]
    tri = np.where((d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0)[:, None], tri[:, ::-1], tri)           # up-facing
    V = np.c_[P, np.zeros(len(P))]
    F = tri.copy()
    nground = len(F)
    extra_v, extra_f = [], []
    levels = np.linspace(0.0, cone_h, 7)[1:-1]                                              # rings at 2, 4, ..., 10 mm between the base circle and the apex
    for k, (cx, cy) in enumerate(cones):
        prev = ring_index[len(holes) + k]
        for z in levels:
            rad = cone_r * (1.0 - z / cone_h)
            cur = len(V) + len(extra_v) + np.arange(ring_n)
            extra_v += [[cx + rad * np.cos(t), cy + rad * np.sin(t), z] for t in ang]
            for i in range(ring_n):
                j = (i + 1) % ring_n
                extra_f += [[prev[i], prev[j], cur[j]], [prev[i], cur[j], cur[i]]]
            prev = cur
        apex = len(V) + len(extra_v)
        extra_v.append([cx, cy, cone_h])
        for i in range(ring_n):
            extra_f.append([prev[i], prev[(i + 1) % ring_n], apex])
    if extra_v:
        V = np.vstack([V, np.array(extra_v)])
        F = np.vstack([F, np.array(extra_f)])
    uv_xy = _uv_of_ground(V[:, :2], spec, ppm, margin, tex_shape)
    uv = uv_xy[F]
    if extra_v:
        uv[nground:] = uv_xy[F[nground:]]                                                  # cones carry the paper colour under their base
    return V, F, uv, nground


def make_scan(foot_V, foot_F, spec, foot_xy=(105.0, -148.5), foot_yaw_deg=90.0, spacing=1.5, margin=40.0, ppm=8.0, markers=None, marker_kind=None, other_foot=False, noise=0.0,
              scanner_frame=True, seed=0, block_offsets=None, scale=1.0, texture=True, out_path=None):
    """A synthetic scan.  foot_V, foot_F: foot with the floor at z = 0 (toes toward +x for `make_foot`); it is turned by foot_yaw_deg about z and put at foot_xy (S1 frame).  markers: four (x, y) positions in
    S1 for holes (marker_kind = 'holes') or cones ('cones').  scale: the scanner's scale error (vertices multiplied about the scanner origin).  Returns dict(V, F, uv, mat, textures, truth, foot_s1)."""
    rng = np.random.default_rng(seed)
    tex, tppm, tmargin, skin_uv = board_texture(spec, ppm=ppm, margin_mm=margin, diamond_offsets=block_offsets)
    a = np.radians(foot_yaw_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    c0 = foot_V[:, :2].mean(0)
    Vf = (foot_V - np.r_[c0, 0.0]) @ Rz.T + np.r_[foot_xy, 0.0]
    low = Vf[Vf[:, 2] < 2.0, :2]
    hull = low[ConvexHull(low).vertices]
    holes = [(x, y, 3.0) for x, y in markers] if (markers is not None and marker_kind == 'holes') else []
    cones = [(x, y) for x, y in markers] if (markers is not None and marker_kind == 'cones') else []
    Vg, Fg, uvg, nground = ground_mesh(spec, hull, holes, cones, spacing, margin, tppm, tex.shape[:2], seed=seed)
    parts_V, parts_F, parts_uv = [Vg, Vf], [Fg, foot_F + len(Vg)], [uvg, np.tile(np.array(skin_uv)[None, None], (len(foot_F), 3, 1))]
    off = len(Vg) + len(Vf)
    if other_foot:
        Vo = Vf * np.array([1.0, 1.0, 1.0])
        Vo = np.c_[2 * (foot_xy[0] + 270.0) - Vo[:, 0], Vo[:, 1], Vo[:, 2]]                  # mirrored about a line 270 mm to the side (a right foot, standing outside the sheet)
        Fo = foot_F[:, ::-1] + off
        parts_V.append(Vo)
        parts_F.append(Fo)
        parts_uv.append(np.tile(np.array(skin_uv)[None, None], (len(Fo), 3, 1)))
    V = np.vstack(parts_V)
    F = np.vstack(parts_F)
    uv = np.vstack(parts_uv)
    if noise:
        V = V + rng.normal(0, noise, V.shape)
    truth = dict(R=np.eye(3), t=np.zeros(3), scale=scale)
    if scanner_frame:
        R = Rotation.random(random_state=seed).as_matrix()
        t = rng.uniform(-300, 300, 3)
        V = (V @ R.T + t) * scale
        truth = dict(R=R, t=t, scale=scale)
    scan = dict(V=V, F=F, uv=uv, mat=np.zeros(len(F), int), materials=['scan'], textures=[tex] if texture else [None], truth=truth,
                foot_s1=Vf, nground=nground, foot_rows=(len(Vg), len(Vg) + len(Vf)), marker_xy_s1=None if markers is None else np.asarray(markers, float))
    if out_path is not None:
        write_textured_obj(out_path, V, F, uv, tex if texture else None)
    return scan


def to_scanner(points_s1, truth):
    """S1 points -> scanner frame by the truth of a synthetic scan."""
    return (np.asarray(points_s1, float) @ truth['R'].T + truth['t']) * truth['scale']
