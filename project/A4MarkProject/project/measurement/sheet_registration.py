"""Registration of a scan to the photo world by the paper sheet (acceptance analysis plan, section 5 item 4, for the edge bias b): the scan frame (ground at z = 0, any yaw, `scan_ring`) -> the S1 frame the photo
cameras live in (X right along the printed page, Y up the page = -y of `board_spec.json`, origin at the top-left corner of the page, mm; the same frame as `s1_from_ink`).  A proper 2D rigid motion, p_S1 = R p + t.

    scan side    `scan_ring.paper_check` fits the four sides of the paper in the scan (robust lines); `rectangle_pose` turns up to four lines into the centre and the axes of the sheet, a missing fourth side is
                 completed at the nominal A4 length (three sides fix position and yaw, only one length cannot be checked)
    photo side   `detect_photo_sheet`: the paper edges in the photos, looked for along the page outline projected with the B2 cameras (locked intrinsics and extrinsics), each edge point back-projected onto the
                 ground plane of the board, one robust line per side over all views; the sheet frame of the photos is then the real paper, not the printed layout.  Without usable edges (fewer than three sides) the
                 layout of the PDF is used and 1 mm of print offset is counted (`PDF_OFFSET_MM`)
    registration `register_scan`: sheet pose of the scan -> sheet pose of the photos, two candidates a half turn apart (a rectangle has no end), the end is chosen by the ink alignment when there is one (the
                 candidate nearest in rotation), else by the foot direction seen in the photos (`foot_axis_s1`, heel to toe, within `AXIS_TOL_DEG` of one candidate; the fitted mesh's heel-to-toe is the primary
                 value, the B4 landmark vector can be given alongside as `foot_axis_alongside_s1`: it does not decide, it is checked and a disagreement is flagged); both transforms are computed when both exist
                 and their disagreement over the foot is reported: more than `DISAGREE_MM` (3 mm) and the registration is not trusted, so no b.  A side missing in the scan is completed at the length of this sheet measured in the photos
                 (`completion_dims`; the nominal A4 length is kept alongside as the comparison and falls in only where the photos give no length).
    error        `registration_sd`: the statistical part (residuals of the fitted sides of the scan and of the photos, propagated to the foot; the difference between the two ways to complete a side) and the
                 systematic floor `SD_FLOOR_MM` in quadrature: SD = sqrt(statistical^2 + 0.5^2) (plan, section 5 item 4).  A sheet registration with SD above `B_SD_MAX_MM` (1.5 mm) allows no b.

frames       two conventions meet here and must not be mixed.  S1 of this module (scans, `foot_axis_s1`, `reference_foot_s1`, R and t of the result): X right, **Y up the page**, origin at the top-left corner of the page,
             right-handed like the scan frame, so R is a proper rotation.  The board frame of the B2 cameras and of the `foot_axis_s1.json` of a photo comparison: x right, **y down**, same origin (`board_to_sheet_direction` turns
             a direction of the board frame into S1: (x, y) -> (x, -y)).  A foot axis taken from the board frame and handed over unturned points to the other end of the page (a half turn for an axis along the page) and
             the wrong end of the sheet is chosen; `foot_axis_check` cannot show it, because the check is against the same wrong axis (P01 2026-10-19, `load_axes` of `scripts/s1_from_sheet.py`).
plausibility the registration is checked against a foot that exists before the edge bias and is not made of the SAM masks.  Reference 1, the B4 visual hull of the photos (`reference_foot_from_hull`: the footprint of the hull
             below `FOOT_Z_MAX_MM`, straight from the photos, no shape prior): the scan and the hull are described the same way, by the area centroid and the principal axis of the convex hull of their footprint (z below
             `FOOT_Z_MAX_MM`; `footprint_frame`), the axis turned toward the toes (the B4 axis for the hull, the heel-to-toe direction of the specification measurement for the scan decide the end only).  The centroid
             difference is split along the reference axis: across it at most `HULL_LATERAL_MM` (6.7 mm), along it at most `HULL_ALONG_MM` (20.9 mm; the hull is not symmetric at the heel and the leg), and the axes within
             `HULL_ANGLE_DEG` (5.0 degrees); all three must hold (limits measured on Foot3D).  Reference 2, only where the B4 hull is not reliable (`b4_reference_reasons`): the selected chain mesh of the same photos (`reference_foot_from_mesh`: centroid and
             the specification heel-to-toe direction on both sides), centroid within `REF_CENTROID_MM` (20 mm) and direction within `REF_ANGLE_DEG` (30 degrees).  Neither: not checkable, which counts as failed.  A registration
             that fails is rejected and there is no b (`check_plausibility`, `choose_reference`).  The verdict is also taken per foot (`foot_plausibility`): a foot has b only where at least one photo group
             was checked against the B4 hull and passed, and none failed; a group that could only be checked against the chain mesh cannot release b alone.  Same stance as in the photos is what the tight limits ask for: a scan of a foot that was set down again elsewhere is not the
             foot the masks saw.

Nothing here reads a size or a reference value.  The synthetic tests (`tests/test_sheet_registration.py`) and the check on the development photos (`scripts/photo_sheet_edges_check.py`) are what it has been run on.
"""
import cv2
import numpy as np

from .scan_ring import A4_MM

PDF_OFFSET_MM = 1.0                  # print offset of the page layout counted when the paper edges cannot be found in the photos
SD_FLOOR_MM = 0.5                    # systematic floor of the registration SD: curled paper, a paper edge 2 mm below the ground, ... what a line fit cannot see (plan, section 5 item 4)
PHOTO_LEN_TOL_MM = 3.0               # a length measured in the photos further than this from A4 is not used to complete a side of the scan
DISAGREE_MM = 3.0                    # sheet and ink registration further apart than this over the foot: registration not trusted (plan, section 5 item 4)
B_SD_MAX_MM = 1.5                    # a sheet registration with a larger SD allows no b: the method stays v1 (plan, section 5 item 4, main a5021cc)
# plausibility against the B4 visual hull of the same photos.  The first limits of v2 (3 mm across, 6 mm along, 2 degrees, #71) were set before anyone knew how the hull footprint itself sits against a scan of the same foot;
# they are replaced by values measured on Foot3D (13 cases without 0042, 11 with a reliable hull; `scripts/hull_centroid_offset.py`, data `derived/hull_centroid_offset/`, decision thread 2026-10-19).  Scan minus hull, along
# the foot axis: mean +4.85 mm (SE 1.44, SD 4.77); across: +0.99 (SE 0.60, SD 1.98); the principal axes differ with SD 1.66 degrees.  No offset is taken off: the rigid objects photographed the way the feet are (two backgrounds)
# show opposite signs along the page and +0.9 mm together, so the +4.85 of the Foot3D camera layout is not shown to hold for S1 photographs.  Limit = 3 x the root mean square of the differences about zero, not below 3 mm (along 20.9,
# across 6.7); the angle scatters with SD 1.66 degrees, above 1, so its limit is 3 SD (4.97), not 2 degrees.  Rounded to 0.1.
HULL_LATERAL_MM = 6.7                # footprint centroid of the registered scan across the foot axis at most this far from the hull centroid
HULL_ALONG_MM = 20.9                 # ... along the foot axis at most this far
HULL_ANGLE_DEG = 5.0                 # ... and the principal axis of the footprint at most this many degrees from that of the hull
REF_CENTROID_MM = 20.0               # fallback where the B4 hull is not reliable: the chain mesh of the same photos, footprint centroid of the registered scan at most this far from the reference
REF_ANGLE_DEG = 30.0                 # ... and the heel-to-toe direction at most this many degrees from the reference
FOOT_Z_MAX_MM = 30.0                 # footprint: the vertices below this height (the foot part that stands on the sheet)
AXIS_TOL_DEG = 60.0                  # the foot axis decides the end of the sheet only when it is within this angle of one of the two candidates (plan, section 5 item 4)
PHOTO = dict(win_mm=10.0, step_mm=4.0, inset_mm=20.0, sigma_px=1.5, min_contrast=10.0, ransac_mm=1.0, min_points=12, min_support_mm=60.0, gap_mm=15.0, iters=300, tol_mm=3.0, seed=0, max_resid_mm=1.0)
SIDES = ('right', 'top', 'left', 'bottom')      # in S1, counter-clockwise from the outward normal along +X: normals at 0, 90, 180, 270 degrees, the order of the scan lines
BOARD_SIDES = {                                # page outline in board coordinates (x right, y down, mm): start, end, outward normal
    'right': ((210.0, 0.0), (210.0, 297.0), (1.0, 0.0)),
    'top': ((0.0, 0.0), (210.0, 0.0), (0.0, -1.0)),
    'left': ((0.0, 0.0), (0.0, 297.0), (-1.0, 0.0)),
    'bottom': ((0.0, 297.0), (210.0, 297.0), (0.0, 1.0)),
}


def rot2(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def angle_deg(v):
    return float(np.degrees(np.arctan2(v[1], v[0])))


def wrap180(a):
    return float((a + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the sheet from lines

def rectangle_pose(lines, dims=A4_MM):
    """Centre, axes and lengths of a sheet from up to four lines (dict n (unit outward normal), d (n . p = d), centroid (the mean of the points on the line), covered_mm); `lines[q]` has its outward normal near
    the angle q x 90 degrees (counter-clockwise), None where the side is missing.  The orientation is the mean of the line angles (weights: covered length); the lengths of the pairs that have both sides are
    measured (distance of the two lines at their centroids), the pair with one side is completed at the nominal length.  Returns dict(ok, reason, centre, long_axis (unit vector along the long sides),
    theta_deg, lengths_mm (measured, None where completed), completed ('u' / 'v' / None), n_lines)."""
    found = [q for q in range(4) if lines[q] is not None]
    if len(found) < 3:
        return dict(ok=False, reason=f'{len(found)} sides: at least three are needed', n_lines=len(found))
    z = sum(lines[q].get('covered_mm', 1.0) * np.exp(1j * (np.arctan2(lines[q]['n'][1], lines[q]['n'][0]) - q * np.pi / 2)) for q in found)
    th = float(np.angle(z))
    u, v = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    cen = lambda q: np.asarray(lines[q]['centroid'], float)                    # noqa: E731
    x0, x2 = (u @ cen(0) if lines[0] else None), (u @ cen(2) if lines[2] else None)
    y1, y3 = (v @ cen(1) if lines[1] else None), (v @ cen(3) if lines[3] else None)
    meas = {'u': (x0 - x2) if x0 is not None and x2 is not None else None, 'v': (y1 - y3) if y1 is not None and y3 is not None else None}
    short, long = float(min(dims)), float(max(dims))
    known = {k: x for k, x in meas.items() if x is not None}
    use = {}
    if len(known) == 2:
        k_long = max(known, key=known.get)
        use = {k_long: long, ('v' if k_long == 'u' else 'u'): short}
    else:
        (k, x), = known.items()
        near_long = abs(x - long) <= abs(x - short)
        use = {k: long if near_long else short, ('v' if k == 'u' else 'u'): short if near_long else long}
    cu = (x0 + x2) / 2 if meas['u'] is not None else (x0 - use['u'] / 2 if x0 is not None else x2 + use['u'] / 2)
    cv = (y1 + y3) / 2 if meas['v'] is not None else (y1 - use['v'] / 2 if y1 is not None else y3 + use['v'] / 2)
    long_axis = u if use['u'] == long else v
    return dict(ok=True, centre=(cu * u + cv * v), long_axis=long_axis, theta_deg=float(np.degrees(th)), lengths_mm=dict(u=meas['u'], v=meas['v']), dims_used=use, completed=[k for k, x in meas.items() if x is None] or None,
                n_lines=len(found), u=u, v=v, lines=lines)


def pdf_page_pose(a4=A4_MM):
    """The page of the printed layout in S1: x in [0, 210], Y in [-297, 0]."""
    return dict(ok=True, centre=np.array([a4[0] / 2, -a4[1] / 2]), long_axis=np.array([0.0, 1.0]), theta_deg=0.0, lengths_mm=dict(u=float(a4[0]), v=float(a4[1])), dims_used=dict(u=float(a4[0]), v=float(a4[1])), completed=None,
                n_lines=0, u=np.array([1.0, 0.0]), v=np.array([0.0, 1.0]))


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the paper edges in the photos

def pixel_to_board(px, K, dist, rvec, tvec):
    """Board coordinates (x right, y down, z = 0) of image pixels (original, distorted image): undistort, ray from the camera centre, intersection with the board plane."""
    pts = cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), np.asarray(K, float), np.asarray(dist, float)).reshape(-1, 2)
    Rm = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    t = np.asarray(tvec, float).reshape(3)
    C = -Rm.T @ t
    d = (Rm.T @ np.c_[pts, np.ones(len(pts))].T).T
    lam = -C[2] / d[:, 2]
    return (C + lam[:, None] * d)[:, :2]


def board_to_pixel(xy, K, dist, rvec, tvec):
    obj = np.c_[np.asarray(xy, float).reshape(-1, 2), np.zeros(len(np.reshape(xy, (-1, 2))))]
    return cv2.projectPoints(obj, np.asarray(rvec, float).reshape(3, 1), np.asarray(tvec, float).reshape(3, 1), np.asarray(K, float), np.asarray(dist, float))[0].reshape(-1, 2)


def edge_points_in_view(image, cam, params=None, expected=None):
    """The paper edge points of one photo: along the page outline projected with the camera (K, dist, rvec, tvec; board plane z = 0), profiles of the grey values from 10 mm inside to 10 mm outside the
    expected edge, the sharpest bright-to-dark step (sub-pixel) on every profile, back-projected onto the board.  `expected` replaces the page outline ({side: (start, end, outward normal)} in board mm).
    Returns {side: dict(s (position along the side), r (offset of the edge from the expected one along the outward normal, mm), xy (board), mm_per_px)}."""
    P = dict(PHOTO, **(params or {}))
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), P['sigma_px'])
    h, w = g.shape
    out = {}
    for side, (p0, p1, nrm) in (expected or BOARD_SIDES).items():
        p0, p1, nrm = np.array(p0, float), np.array(p1, float), np.array(nrm, float)
        length = float(np.linalg.norm(p1 - p0))
        tdir = (p1 - p0) / length
        s = np.arange(P['inset_mm'], length - P['inset_mm'] + 1e-9, P['step_mm'])
        pc = p0[None] + s[:, None] * tdir[None]
        a = board_to_pixel(pc - P['win_mm'] * nrm[None], cam['K'], cam['dist'], cam['rvec'], cam['tvec'])                # inside
        b = board_to_pixel(pc + P['win_mm'] * nrm[None], cam['K'], cam['dist'], cam['rvec'], cam['tvec'])                # outside
        L = np.linalg.norm(b - a, axis=1)
        ok = (L >= 8.0) & (a[:, 0] >= 2) & (b[:, 0] >= 2) & (a[:, 1] >= 2) & (b[:, 1] >= 2) & (a[:, 0] < w - 3) & (b[:, 0] < w - 3) & (a[:, 1] < h - 3) & (b[:, 1] < h - 3)
        rows = []
        for i in np.nonzero(ok)[0]:
            n = int(np.ceil(L[i] * 2)) + 1
            f = np.linspace(0.0, 1.0, n)
            xs, ys = a[i, 0] + f * (b[i, 0] - a[i, 0]), a[i, 1] + f * (b[i, 1] - a[i, 1])
            prof = cv2.remap(g, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
            q = max(n // 5, 2)
            if prof[:q].mean() - prof[-q:].mean() < P['min_contrast']:               # the paper is brighter than the floor: inside minus outside
                continue
            dprof = np.gradient(prof)
            lo, hi = n // 8, n - n // 8
            j = int(np.argmin(dprof[lo:hi])) + lo
            if 0 < j < n - 1:
                den = dprof[j - 1] - 2 * dprof[j] + dprof[j + 1]
                j = j + (0.5 * (dprof[j - 1] - dprof[j + 1]) / den if abs(den) > 1e-9 else 0.0)
            ff = j / (n - 1)
            rows.append((i, a[i, 0] + ff * (b[i, 0] - a[i, 0]), a[i, 1] + ff * (b[i, 1] - a[i, 1])))
        if not rows:
            out[side] = dict(s=np.zeros(0), r=np.zeros(0), xy=np.zeros((0, 2)), mm_per_px=np.zeros(0))
            continue
        idx = np.array([r[0] for r in rows])
        pix = np.array([[r[1], r[2]] for r in rows])
        xy = pixel_to_board(pix, cam['K'], cam['dist'], cam['rvec'], cam['tvec'])
        out[side] = dict(s=s[idx], r=(xy - pc[idx]) @ nrm, xy=xy, mm_per_px=2 * P['win_mm'] / L[idx])
    return out


def _fit_side(s, r, w, P, rng):
    """Robust line r = a + b s of the offsets of one side (RANSAC on two points, then weighted least squares on the inliers).  Returns (a, b, inlier mask) or None."""
    n = len(s)
    if n < P['min_points']:
        return None
    best, bm = -1, None
    for _ in range(P['iters']):
        i, j = rng.choice(n, 2, replace=False)
        if abs(s[i] - s[j]) < 40.0:
            continue
        b = (r[j] - r[i]) / (s[j] - s[i])
        a = r[i] - b * s[i]
        m = np.abs(r - (a + b * s)) <= P['ransac_mm']
        score = float(w[m].sum())
        if score > best:
            best, bm = score, m
    if bm is None or bm.sum() < P['min_points']:
        return None
    for _ in range(3):
        A = np.c_[np.ones(bm.sum()), s[bm]]
        coef = np.linalg.lstsq(A * np.sqrt(w[bm])[:, None], r[bm] * np.sqrt(w[bm]), rcond=None)[0]
        bm = np.abs(r - (coef[0] + coef[1] * s)) <= P['ransac_mm']
        if bm.sum() < P['min_points']:
            return None
    return float(coef[0]), float(coef[1]), bm


def detect_photo_sheet(views, params=None):
    """The paper rectangle of the photos in S1 from the edges found in all views: `views` = list of dict(image, K, dist, rvec, tvec) (the B2 camera of that view in the board frame; the image the one the pose
    belongs to).  One robust line per side over the points of all views (weights 1 / (mm per pixel)^2, so a near-top view counts more than a grazing one).  Returns dict(ok, source 'photos', lines (S1,
    in the order of `SIDES`; None where fewer than `min_support_mm` of the side were found), n_edges, residual_mm, per_side details, pose (`rectangle_pose`)); ok when at least three sides."""
    P = dict(PHOTO, **(params or {}))
    rng = np.random.default_rng(P['seed'])
    per_view = [edge_points_in_view(v['image'], v, P) for v in views]
    lines, detail = [], {}
    for side in SIDES:
        p0, p1, nrm = (np.array(x, float) for x in BOARD_SIDES[side])
        tdir = (p1 - p0) / np.linalg.norm(p1 - p0)
        s = np.concatenate([pv[side]['s'] for pv in per_view]) if per_view else np.zeros(0)
        r = np.concatenate([pv[side]['r'] for pv in per_view]) if per_view else np.zeros(0)
        w = np.concatenate([1.0 / pv[side]['mm_per_px'] ** 2 for pv in per_view]) if per_view else np.zeros(0)
        vid = np.concatenate([np.full(len(pv[side]['s']), k) for k, pv in enumerate(per_view)]) if per_view else np.zeros(0, int)
        fit = _fit_side(s, r, w, P, rng) if len(s) else None
        if fit is None:
            lines.append(None)
            detail[side] = dict(found=False, n_points=int(len(s)))
            continue
        a, b, m = fit
        ss = np.sort(s[m])
        d = np.diff(ss)
        covered = float(d[d <= P['gap_mm']].sum())
        res = r[m] - (a + b * s[m])
        rms = float(np.sqrt(np.sum(w[m] * res ** 2) / w[m].sum()))
        found = bool(covered >= P['min_support_mm'])
        P1, P2 = p0 + s[m].min() * tdir + (a + b * s[m].min()) * nrm, p0 + s[m].max() * tdir + (a + b * s[m].max()) * nrm          # two points of the fitted line, board mm
        ln = (P2 - P1) / np.linalg.norm(P2 - P1)
        n_b = np.array([ln[1], -ln[0]])
        if n_b @ nrm < 0:
            n_b = -n_b
        cen_b = (w[m, None] * np.array([p0 + si * tdir + (a + b * si) * nrm for si in s[m]])).sum(0) / w[m].sum()
        detail[side] = dict(found=found, n_points=int(len(s)), n_inliers=int(m.sum()), covered_mm=covered, rms_mm=rms, offset_mm=float(a + b * s[m].mean()), turn_deg=float(np.degrees(np.arctan(b))), n_views=int(len(np.unique(vid[m]))))
        lines.append(dict(n=np.array([n_b[0], -n_b[1]]), d=float(n_b @ cen_b), centroid=np.array([cen_b[0], -cen_b[1]]), covered_mm=covered, rms_mm=rms) if found else None)       # board (x, y down) -> S1 (X, Y up)
    pose = rectangle_pose(lines)
    n_e = sum(1 for x in lines if x is not None)
    res_all = [detail[s_]['rms_mm'] for s_ in SIDES if detail[s_].get('found')]
    return dict(ok=bool(n_e >= 3 and pose['ok']), source='photos', lines=lines, n_edges=n_e, residual_mm=(float(np.sqrt(np.mean(np.square(res_all)))) if res_all else None), per_side=detail, pose=pose)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- registration

def scan_sheet_pose(paper_check, require_gate=True, dims=A4_MM):
    """The pose of the sheet in the scan frame from `scan_ring.paper_check` (its `lines`, ordered by the outward normal at 0, 90, 180, 270 degrees from the fitted direction).  None when the check did not run or
    the plan's gate is not passed (`gate.passed`) while `require_gate`."""
    if not paper_check or not paper_check.get('ok') or not paper_check.get('lines'):
        return None
    if require_gate and not paper_check['gate']['passed']:
        return None
    lines = []
    edges = paper_check.get('edges') or [None] * 4
    for q, l in enumerate(paper_check['lines']):
        lines.append(None if l is None else dict(n=np.array(l['n']), d=l['d'], centroid=np.array(l['centroid']), covered_mm=l.get('covered_mm', 1.0), rms_mm=(edges[q] or {}).get('rms_mm') or 0.0))
    pose = rectangle_pose(lines, dims)
    return pose if pose['ok'] else None


def scan_foot_direction(Vc, Fc, side):
    """Unit vector (scan frame, xy) from the heel to the toes of the cleaned foot: the foot axis of `measure_foot`, turned to point from the heel point to the middle of the foot."""
    from .foot_measure import measure_foot
    m = measure_foot(np.asarray(Vc, float), np.asarray(Fc, int), footedness=side)
    ax = np.asarray(m['axis']['direction'], float)[:2]
    ax = ax / np.linalg.norm(ax)
    pt = np.asarray(m['landmarks']['pternion'], float)[:2]
    mid = np.asarray(Vc, float)[np.asarray(Vc)[:, 2] < 30.0][:, :2].mean(0)
    return ax if (mid - pt) @ ax >= 0 else -ax


def transform_from_poses(scan_pose, page_pose, half_turn):
    """R, t (scan frame -> S1) that put the scan sheet on the page: long axes parallel (the end given by `half_turn` 0 / 1), centres together."""
    phi = angle_deg(page_pose['long_axis']) - angle_deg(scan_pose['long_axis']) + 180.0 * half_turn
    R = rot2(phi)
    return R, page_pose['centre'] - R @ scan_pose['centre']


def disagreement(Ra, ta, Rb, tb, points):
    """Distances (mm) between two scan->S1 transforms over scan-frame points (n, 2): dict(mean, rms, max, rot_deg)."""
    P = np.asarray(points, float)
    d = np.linalg.norm((P @ Ra.T + ta) - (P @ Rb.T + tb), axis=1)
    rot = wrap180(angle_deg(Ra @ np.array([1.0, 0.0])) - angle_deg(Rb @ np.array([1.0, 0.0])))
    return dict(mean_mm=float(d.mean()), rms_mm=float(np.sqrt(np.mean(d ** 2))), max_mm=float(d.max()), rot_deg=rot)


def completion_dims(photo_sheet, complete_with='photo', a4=A4_MM, tol=PHOTO_LEN_TOL_MM):
    """The (short, long) lengths a missing side of the scan sheet is completed with.  'photo' (the default, plan section 5 item 4 as revised 2026-10-19): the length of this sheet measured in the photos, per
    dimension and only where the photos measured it (both sides of that pair found) and it is within `tol` of A4; the nominal A4 length elsewhere, and everywhere when the photos have fewer than three
    sides.  'nominal': A4 as printed.  Returns ((short, long), source {'short', 'long': 'photo' / 'nominal'}, sd {'short', 'long': SD of the photo length, mm, where it comes from the photos}, flags)."""
    nominal = dict(short=float(min(a4)), long=float(max(a4)))
    dims, src, sd, flags = dict(nominal), dict(short='nominal', long='nominal'), {}, []
    if complete_with == 'photo' and photo_sheet and photo_sheet.get('ok'):
        lines = photo_sheet['pose'].get('lines')
        for key, pair in (('u', (0, 2)), ('v', (1, 3))):
            x = photo_sheet['pose']['lengths_mm'].get(key)
            if x is None:
                continue
            name = 'short' if abs(x - nominal['short']) <= abs(x - nominal['long']) else 'long'
            if abs(x - nominal[name]) > tol:
                flags.append('photo_length_implausible')
                continue
            dims[name], src[name] = float(x), 'photo'
            r = [lines[q]['rms_mm'] for q in pair] if lines and all(lines[q] is not None for q in pair) else [photo_sheet.get('residual_mm') or 0.0] * 2
            sd[name] = float(np.sqrt(r[0] ** 2 + r[1] ** 2))
    return (dims['short'], dims['long']), src, sd, flags


def pose_sd(pose, r2_mean, len_sd=None):
    """Statistical position error (mm, rms of the 2D displacement) of a sheet pose over a foot whose points are `r2_mean` (mm^2, mean) from the sheet centre.  Every fitted side counts with the RMS of its own
    residuals as the SD of its position (not divided by the number of points: the points of a run are not independent), the centre is the middle of a pair (both sides: a quarter of the sum of the variances,
    one side: its variance plus a quarter of the variance of the length it is completed with, `len_sd`['u' / 'v']), the yaw is the covered-length weighted mean of the side directions (each side: sqrt(2) times
    its SD over its covered length).  Returns dict(centre_mm, yaw_deg, foot_mm) or None where the pose has no lines."""
    lines = pose.get('lines')
    if not lines or not any(l is not None for l in lines):
        return None
    var_c = 0.0
    for ax, (qa, qb) in (('u', (0, 2)), ('v', (1, 3))):
        sg = [lines[q]['rms_mm'] for q in (qa, qb) if lines[q] is not None]
        if not sg:
            continue
        var_c += (sg[0] ** 2 + sg[1] ** 2) / 4.0 if len(sg) == 2 else sg[0] ** 2 + ((len_sd or {}).get(ax, 0.0)) ** 2 / 4.0
    found = [l for l in lines if l is not None]
    var_th = 2.0 * sum(l['rms_mm'] ** 2 for l in found) / sum(l['covered_mm'] for l in found) ** 2
    return dict(centre_mm=float(np.sqrt(var_c)), yaw_deg=float(np.degrees(np.sqrt(var_th))), foot_mm=float(np.sqrt(var_c + r2_mean * var_th)))


def registration_sd(scan_pose, page_pose, page_source, points, completion_mm=0.0, scan_len_sd=None, photo_fallback_mm=None, floor_mm=SD_FLOOR_MM):
    """The SD of the sheet registration over the foot (plan, section 5 item 4): sqrt(statistical^2 + floor^2) with the statistical part sqrt(scan^2 + page^2 + completion^2): `scan` and `page` from the residuals of
    the fitted sides (`pose_sd`; the page is the layout of the PDF with `PDF_OFFSET_MM` of print offset when the photos give no sheet), `completion` the difference between completing the missing side of the scan
    with the photo length and with the nominal one (rms over the foot), `floor` the systematic part (curled paper, an edge below the ground, ...).  `photo_fallback_mm`: residual used for the page where its
    pose carries no lines.  Returns dict(sd_mm, statistical_mm, scan_mm, page_mm, completion_mm, floor_mm, scan, page)."""
    pts = np.asarray(points, float)
    r2 = float(np.mean(np.sum((pts - np.asarray(scan_pose['centre'], float)) ** 2, axis=1)))
    sc = pose_sd(scan_pose, r2, scan_len_sd)
    if page_source == 'photos':
        pg = pose_sd(page_pose, r2)
        page_mm = pg['foot_mm'] if pg else float(photo_fallback_mm or 0.0)
    else:
        pg, page_mm = None, float(PDF_OFFSET_MM)
    scan_mm = sc['foot_mm'] if sc else 0.0
    stat = float(np.sqrt(scan_mm ** 2 + page_mm ** 2 + completion_mm ** 2))
    return dict(sd_mm=float(np.sqrt(stat ** 2 + floor_mm ** 2)), statistical_mm=stat, scan_mm=scan_mm, page_mm=page_mm, completion_mm=float(completion_mm), floor_mm=float(floor_mm), scan=sc, page=pg)


def board_to_sheet_direction(v):
    """A direction of the board frame (x right, y down: B2 cameras, `foot_axis_s1.json`) in S1 (X right, Y up)."""
    v = np.asarray(v, float)
    return np.array([v[0], -v[1]])


def polygon_moments(P):
    """Area centroid (xy, mm) and principal axis (unit xy, the long one, sign arbitrary) of the convex hull of the points `P` (n, 2), from the area integrals of the hull polygon: independent of how densely the points are
    sampled."""
    from scipy.spatial import ConvexHull
    Q = np.asarray(P, float)
    poly = Q[ConvexHull(Q).vertices]                                         # counter-clockwise
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2.0
    cx, cy = ((x + x1) * cr).sum() / (6.0 * a), ((y + y1) * cr).sum() / (6.0 * a)
    ixx = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12.0 - a * cx * cx           # second moments of the area about the centroid
    iyy = ((y * y + y * y1 + y1 * y1) * cr).sum() / 12.0 - a * cy * cy
    ixy = ((x * y1 + 2.0 * x * y + 2.0 * x1 * y1 + x1 * y) * cr).sum() / 24.0 - a * cx * cy
    w, v = np.linalg.eigh(np.array([[ixx, ixy], [ixy, iyy]]))
    return np.array([cx, cy]), v[:, int(np.argmax(w))]


def polygon_centroid(P):
    """Area centroid (xy, mm) of the convex hull of the points `P` (n, 2)."""
    return polygon_moments(P)[0]


def footprint_points(V, z_max=FOOT_Z_MAX_MM):
    """xy of the vertices below `z_max` (ground at z = 0): the foot part that stands on the sheet (all vertices where fewer than 20)."""
    V = np.asarray(V, float)
    P = V[V[:, 2] < z_max][:, :2]
    return P if len(P) >= 20 else V[:, :2]


def footprint_centroid(V, z_max=FOOT_Z_MAX_MM):
    """Area centroid (xy, mm) of the convex hull of the vertices below `z_max` (ground at z = 0): where the foot stands, independent of how densely the mesh is sampled and of the sole being closed or open."""
    return polygon_centroid(footprint_points(V, z_max))


def footprint_frame(V, heel_to_toe, z_max=FOOT_Z_MAX_MM):
    """(centroid, axis) of the footprint of a mesh below `z_max`: the area centroid and the principal axis of the convex hull of its footprint, the axis turned to the side of `heel_to_toe` (which decides the end only)."""
    c, ax = polygon_moments(footprint_points(V, z_max))
    return c, (ax if float(ax @ np.asarray(heel_to_toe, float)[:2]) >= 0.0 else -ax)


def reference_foot_from_mesh(V, F, side, a4=A4_MM):
    """Reference foot 2 (the fallback) from a mesh in the A4-centre world of the chain (x right, y up, z out of the paper, origin at the centre of the page, mm, lowest point on the ground): footprint
    centroid and heel-to-toe direction, in S1 (X right, Y up, origin at the top-left corner of the page).  The direction is the one `scan_foot_direction` gives, the same measurement as for the scans."""
    V = np.asarray(V, float)
    centroid = footprint_centroid(V) + np.array([a4[0] / 2.0, -a4[1] / 2.0])
    return dict(kind='chain_mesh', centroid=centroid.tolist(), heel_to_toe=scan_foot_direction(V, F, side).tolist())


def reference_foot_from_hull(footprint_xy, b4_axis, a4=A4_MM, **info):
    """Reference foot 1 from the B4 visual hull of the photos: `footprint_xy` (n, 2) = the points of the hull below `FOOT_Z_MAX_MM` and `b4_axis` = the B4 foot axis (xy, heel to toe; it decides the end of the principal axis, nothing
    more), both in the working frame of B4 (the world of the chain shifted by the half page: x right, y **up the page**, origin at the bottom-left corner of the page, mm).  -> the area centroid and the principal axis of the
    convex hull of the footprint, in S1 (X right, Y up, origin at the top-left corner: S1 = (x, y - page length), a direction is unchanged: both frames have y up), the same construction as for the scan (`footprint_frame`).
    Extra keyword arguments (`reliable`, `reasons`, ...) are kept in the dict."""
    c, ax = polygon_moments(footprint_xy)
    b = np.asarray(b4_axis, float)[:2]
    ax = ax if float(ax @ b) >= 0.0 else -ax
    return dict(kind='b4_hull', centroid=(c - np.array([0.0, a4[1]])).tolist(), heel_to_toe=ax.tolist(), b4_axis=(b / np.linalg.norm(b)).tolist(), **info)


def b4_reference_reasons(qc_flags, oriented_by, n_points, angle_to_hull_axis_deg=None, min_points=20, max_reversed_deg=90.0):
    """Why the B4 hull cannot serve as the reference foot (an empty list: it can).  From B4's own flags and from the hull, nothing else: `mask_anomaly` (the silhouettes contradict each other), `axis_unstable` (the axis moved by more than
    `Params.axis_unstable_deg` between the passes), a footprint of fewer than `min_points` grid points, a hull whose heel-to-toe orientation could not be taken from the leg (`oriented_by` not 'leg'), the B4 axis more than
    `max_reversed_deg` from the leg-oriented principal axis of the hull footprint (`angle_to_hull_axis_deg`): ends swapped.  (The same swap against the chain mesh is looked at in `choose_reference`.)"""
    flags = set(qc_flags or [])
    r = [f for f in ('mask_anomaly', 'axis_unstable') if f in flags]
    if n_points < min_points:
        r.append('hull_footprint_too_small')
    if oriented_by != 'leg':
        r.append('hull_axis_not_oriented_by_leg')
    if angle_to_hull_axis_deg is not None and angle_to_hull_axis_deg > max_reversed_deg:
        r.append('b4_axis_reversed_vs_hull_axis')
    return r


def choose_reference(b4_reference=None, mesh_reference=None, max_reversed_deg=90.0):
    """The reference foot of the plausibility check: the B4 hull where there is one and it is reliable (`reliable` True, and, where a chain mesh is given too, its axis not more than `max_reversed_deg` from the axis of the mesh: ends
    swapped, the `b4_axis_reversed` check of `measurement.b4_axis_check`), else the chain mesh, else none (`kind` None: the check cannot be made and fails).  What was passed over is kept in `passed_over` (the reasons the B4 hull
    was not used)."""
    why = None
    if b4_reference is not None:
        why = list(b4_reference.get('reasons') or [])
        if b4_reference.get('reliable') is not True and not why:
            why.append('b4_reference_not_marked_reliable')
        if mesh_reference is not None and b4_reference.get('heel_to_toe') is not None:
            a, m = np.asarray(b4_reference['heel_to_toe'], float), np.asarray(mesh_reference['heel_to_toe'], float)
            if float(np.degrees(np.arccos(np.clip(float(a @ m) / float(np.linalg.norm(a) * np.linalg.norm(m)), -1.0, 1.0)))) > max_reversed_deg:
                why.append('b4_axis_reversed_vs_chain_mesh')
        if b4_reference.get('reliable') is True and not why:
            return b4_reference
    over = dict(passed_over=dict(b4_hull=why) if why else None)
    if mesh_reference is not None:
        return dict(mesh_reference, **over)
    return dict(kind=None, centroid=None, heel_to_toe=None, reason='no_reference_foot', **over)


def plausibility_limits(kind):
    """The limits that apply to a reference of this `kind`: B4 hull -> lateral, along, angle; chain mesh -> centroid distance, angle."""
    if kind == 'b4_hull':
        return dict(lateral_mm=HULL_LATERAL_MM, along_mm=HULL_ALONG_MM, angle_deg=HULL_ANGLE_DEG)
    if kind == 'chain_mesh':
        return dict(centroid_mm=REF_CENTROID_MM, angle_deg=REF_ANGLE_DEG)
    return None


def check_plausibility(R, t, V, F, side, reference):
    """The registered scan foot against the reference foot (`choose_reference`, S1): -> dict(kind, checked, ok, centroid_distance_mm, lateral_mm, along_mm, angle_deg, limits, failed, reason).  The centroid difference (scan minus
    reference) is also split along and across the reference foot axis (along: positive toward the toes; lateral: positive to the left of heel-to-toe in S1); the limits of the kind of reference decide (`plausibility_limits`):
    B4 hull: |lateral| <= `HULL_LATERAL_MM`, |along| <= `HULL_ALONG_MM` and the angle between the principal axes of the two footprints <= `HULL_ANGLE_DEG`, all three; chain mesh: the centroid distance <= `REF_CENTROID_MM` and the angle <= `REF_ANGLE_DEG`.  `failed` names the
    limits that were exceeded.  Not checkable (no reference, no mesh, no foot found): `checked` False and `ok` False, since a registration that cannot be shown to be at the right place of the page allows no b."""
    kind = (reference or {}).get('kind') or ('chain_mesh' if (reference or {}).get('centroid') is not None else None)
    limits = plausibility_limits(kind)
    out = dict(kind=kind, checked=False, ok=False, centroid_distance_mm=None, lateral_mm=None, along_mm=None, angle_deg=None, limits=limits, failed=None, reason=None)
    if limits is None or reference.get('centroid') is None or reference.get('heel_to_toe') is None:
        return dict(out, reason=(reference or {}).get('reason') or 'no_reference_foot')
    if V is None:
        return dict(out, reason='scan_has_no_mesh')
    try:
        d = scan_foot_direction(V, F, side)
        c, d_axis = footprint_frame(V, d) if kind == 'b4_hull' else (footprint_centroid(V), d)           # hull: principal axis of the footprint like the reference; chain mesh: the specification direction on both sides
    except Exception as e:                                                   # noqa: BLE001  the measurement refuses the mesh
        return dict(out, reason=f'scan_foot_not_measurable:{type(e).__name__}')
    R, t = np.asarray(R, float), np.asarray(t, float)
    ref_c, ref_d = np.asarray(reference['centroid'], float), np.asarray(reference['heel_to_toe'], float)
    ref_d = ref_d / np.linalg.norm(ref_d)
    diff = R @ c + t - ref_c
    dist = float(np.linalg.norm(diff))
    along = float(diff @ ref_d)
    lateral = float(diff @ np.array([-ref_d[1], ref_d[0]]))
    ang = float(np.degrees(np.arccos(np.clip(float((R @ d_axis) @ ref_d), -1.0, 1.0))))
    if kind == 'b4_hull':
        failed = [n for n, bad in (('lateral', abs(lateral) > limits['lateral_mm']), ('along', abs(along) > limits['along_mm']), ('angle', ang > limits['angle_deg'])) if bad]
    else:
        failed = [n for n, bad in (('centroid', dist > limits['centroid_mm']), ('angle', ang > limits['angle_deg'])) if bad]
    return dict(out, checked=True, ok=not failed, centroid_distance_mm=dist, lateral_mm=lateral, along_mm=along, angle_deg=ang, failed=failed)


def plausibility_status(plausibility, registered=True):
    """What one registration of a scan in one photo group says to the per-foot rule: 'hull_pass' / 'hull_fail' (checked against the B4 hull), 'fallback_pass' / 'fallback_fail' (checked against the chain mesh, the reference only where the B4
    hull is not reliable), 'not_checkable' (`check_plausibility` could not make the check: no reference foot, no mesh) and 'no_verdict' (no `plausibility` in the registration: the scan was not registered, or no reference was
    given)."""
    if not registered or plausibility is None:
        return 'no_verdict'
    if not plausibility.get('checked'):
        return 'not_checkable'
    tag = {'b4_hull': 'hull', 'chain_mesh': 'fallback'}.get(plausibility.get('kind'))
    return 'not_checkable' if tag is None else f"{tag}_{'pass' if plausibility.get('ok') else 'fail'}"


def foot_plausibility(entries):
    """The plausibility verdict of a whole foot over its photo groups (decision thread 2026-10-19): `entries` = one dict(group, scan, plausibility, registered) per scan used for b and per photo group it was registered in (`plausibility`
    = the `plausibility` of `register_scan`, None where there is none).  A foot has b (`b_allowed` True) only where at least one entry was checked against the B4 hull and passed AND no entry failed: not against the hull, not against the
    chain mesh, and no entry is left without a verdict (an entry whose check could not be made, or whose scan was not registered at all, counts like a failure: a group cannot be left out of the verdict by being unreadable).  An entry
    that was only checked against the chain mesh (the fallback of a hull that is not reliable, 20 mm and 30 degrees) and passed is a record that the check could be made; it does not release b and does not block it.  -> dict(b_allowed,
    reasons, counts, entries): `reasons` is empty where b is allowed; otherwise 'no_group_passed_the_b4_hull_check', 'b4_hull_check_failed:<group>/<scan>, ...', 'chain_mesh_check_failed:...', 'check_not_possible:...', 'no_entries'."""
    rows, reasons = [], []
    for e in entries:
        st = plausibility_status(e.get('plausibility'), e.get('registered', True))
        p = e.get('plausibility') or {}
        rows.append(dict(group=e.get('group'), scan=e.get('scan'), status=st, kind=p.get('kind'), failed=p.get('failed'), along_mm=p.get('along_mm'), lateral_mm=p.get('lateral_mm'),
                         angle_deg=p.get('angle_deg'), centroid_distance_mm=p.get('centroid_distance_mm'), reason=p.get('reason')))
    counts = {k: sum(r['status'] == k for r in rows) for k in ('hull_pass', 'hull_fail', 'fallback_pass', 'fallback_fail', 'not_checkable', 'no_verdict')}
    name = lambda k: ', '.join(f"{r['group']}/{r['scan']}" for r in rows if r['status'] == k)           # noqa: E731
    if not rows:
        reasons.append('no_entries')
    else:
        if counts['hull_fail']:
            reasons.append(f"b4_hull_check_failed:{name('hull_fail')}")
        if counts['fallback_fail']:
            reasons.append(f"chain_mesh_check_failed:{name('fallback_fail')}")
        if counts['not_checkable'] or counts['no_verdict']:
            reasons.append(f"check_not_possible:{', '.join(x for x in (name('not_checkable'), name('no_verdict')) if x)}")
        if not counts['hull_pass']:
            reasons.append('no_group_passed_the_b4_hull_check')
    return dict(schema='foot_b_decision/1', b_allowed=not reasons, reasons=reasons, counts=counts, entries=rows,
                limits=dict(b4_hull=plausibility_limits('b4_hull'), chain_mesh=plausibility_limits('chain_mesh')))


def end_by_axis(cands, d, axis_s1):
    """Which of the candidate motions `cands` ((R, t) list, a half turn apart) puts the scan foot direction `d` nearest to `axis_s1`: (index, angle in degrees to the axis)."""
    a = np.asarray(axis_s1, float)
    a = a / np.linalg.norm(a)
    ang = [float(np.degrees(np.arccos(np.clip(float((R @ d) @ a), -1.0, 1.0)))) for R, _ in cands]
    k = int(np.argmin(ang))
    return k, ang[k]


def register_scan(scan, photo_sheet=None, foot_axis_s1=None, params=None, complete_with='photo', foot_axis_alongside_s1=None, reference_foot_s1=None):
    """The registration of one scan to S1 for the edge bias.  `scan` = `scan_ring.process_scan_ring` result (its `paper_check`, its cleaned mesh and, when the ink print was aligned, `s1_from_ink`);
    `photo_sheet` = `detect_photo_sheet` result (None or not ok: the page layout of the PDF, 1 mm of print offset counted); `foot_axis_s1` = unit vector heel to toe of the foot in S1 (X right, Y up the page: not the y-down board frame of the cameras, see `board_to_sheet_direction`) as the photos see it
    (the heel-to-toe of the fitted mesh; the B4 axis where there is no mesh), used only to choose the end of the sheet when there is no ink alignment, and only within `AXIS_TOL_DEG` of a candidate; `foot_axis_alongside_s1`
    = a second direction (the B4 landmark vector) that is checked against the chosen end and never decides (`foot_axis_alongside_disagrees` where it points the other way or is outside the tolerance).  `reference_foot_s1` (`choose_reference`: the B4 hull, else the chain mesh) switches on the plausibility check against a foot that exists before the edge bias: a registration that
    exceeds the limits of the kind of reference (`check_plausibility`: B4 hull lateral 6.7 mm, along 20.9 mm, angle 5 degrees; chain mesh centroid 20 mm, angle 30 degrees) or that cannot be checked is rejected (`ok` False,
    `R` / `t` None, kept in `rejected`, reason `registration_implausible_vs_reference`, no b).  Returns dict(ok, method ('sheet' / 'ink' / None), R, t, b_allowed, reasons, sheet, ink, disagreement, flags,
    completion, registration_sd, plausibility).  The rules (plan, section 5 item 4): the sheet first, the ink print when the sheet fails; both when both can be computed, then more than `DISAGREE_MM` apart over the foot
    means not trusted, no b.  A side missing in the scan (three sides found) is completed at the length measured in the photos (`complete_with='photo'`, the default; where the photos have fewer than three
    sides the nominal A4 length) or at the nominal length (`'nominal'`): the paper is about 211.6 x 297.6 mm, so the nominal length moves the centre by up to 0.8 mm along that axis.  The other way is computed
    alongside (`completion.alternative`) and its difference over the foot goes into `registration_sd` (`completion_dims`, `registration_sd`)."""
    P = dict(DISAGREE_MM=DISAGREE_MM)
    P.update(params or {})
    out = dict(ok=False, method=None, R=None, t=None, b_allowed=False, reasons=[], flags=[], sheet=None, ink=None, disagreement=None, completion=None, registration_sd=None, plausibility=None)
    V, F = scan['mesh'] if scan.get('mesh') is not None else (None, None)
    pts = None
    if V is not None:
        V = np.asarray(V, float)
        pts = V[V[:, 2] < 4.0][:, :2]
        if len(pts) < 20:
            pts = V[V[:, 2] < 30.0][:, :2]
    ink = None
    if scan.get('s1_from_ink'):
        ink = (np.asarray(scan['s1_from_ink']['R'], float), np.asarray(scan['s1_from_ink']['t'], float))
        out['ink'] = dict(R=ink[0].tolist(), t=ink[1].tolist())
    dims, dsrc, dsd, dflags = completion_dims(photo_sheet, complete_with)
    out['flags'] += dflags
    sp = scan_sheet_pose(scan.get('paper_check'), dims=dims)
    if sp is None:
        out['reasons'].append('scan_sheet_gate_not_passed')
    other = 'nominal' if complete_with == 'photo' else 'photo'
    adims, asrc, _, _ = completion_dims(photo_sheet, other)
    sp_alt = scan_sheet_pose(scan.get('paper_check'), dims=adims) if sp is not None and sp['completed'] and adims != dims else None
    if sp is not None and sp['completed'] and complete_with == 'photo' and 'photo' not in dsrc.values():
        out['flags'].append('completion_nominal_fallback')                   # the photos gave no length: the missing side is completed at A4 as printed
    page = photo_sheet['pose'] if photo_sheet and photo_sheet.get('ok') else pdf_page_pose()
    page_src = 'photos' if photo_sheet and photo_sheet.get('ok') else 'pdf_layout'
    if page_src == 'pdf_layout':
        out['flags'].append('photo_sheet_from_pdf_layout')
    if sp is not None:
        cands = [transform_from_poses(sp, page, k) for k in (0, 1)]
        how = None
        axis_check = None
        d = scan_foot_direction(V, F, scan['side']) if V is not None and (foot_axis_s1 is not None or foot_axis_alongside_s1 is not None) else None
        if d is not None:
            axis_check = {}
            for name, ax in (('primary', foot_axis_s1), ('alongside', foot_axis_alongside_s1)):
                if ax is not None:
                    ka, an = end_by_axis(cands, d, ax)
                    axis_check[name] = dict(end=ka, angle_deg=an, within_tol=bool(an <= AXIS_TOL_DEG))
        if ink is not None:
            k = int(np.argmin([abs(wrap180(angle_deg(R @ np.array([1.0, 0.0])) - angle_deg(ink[0] @ np.array([1.0, 0.0])))) for R, _ in cands]))
            how = 'ink'
        elif axis_check and 'primary' in axis_check and axis_check['primary']['within_tol']:
            k = axis_check['primary']['end']
            how = 'foot_axis'
        else:
            k = None
        if axis_check is not None:
            ref = k if k is not None else (axis_check['primary']['end'] if 'primary' in axis_check else None)
            for name in ('primary', 'alongside'):
                c = axis_check.get(name)
                if c is not None and ref is not None:
                    c['agrees_with_chosen_end'] = bool(c['end'] == ref and c['within_tol'])
            al, pr = axis_check.get('alongside'), axis_check.get('primary')
            if al is not None and not al.get('agrees_with_chosen_end', True):
                out['flags'].append('foot_axis_alongside_disagrees')
            if how == 'ink' and pr is not None and not pr.get('agrees_with_chosen_end', True):
                out['flags'].append('foot_axis_disagrees_with_ink')          # the ink chose the end; the foot direction seen in the photos points the other way
        if k is None:
            out['reasons'].append('sheet_end_ambiguous')
            out['sheet'] = dict(ok=False, page_source=page_src, scan_pose=_pose_summary(sp), page_pose=_pose_summary(page), foot_axis_check=axis_check)
        else:
            R, t = cands[k]
            out['sheet'] = dict(ok=True, R=R.tolist(), t=t.tolist(), end_chosen_by=how, page_source=page_src, scan_pose=_pose_summary(sp), page_pose=_pose_summary(page),
                                photo_edges=(None if page_src == 'pdf_layout' else photo_sheet['n_edges']), photo_residual_mm=(None if page_src == 'pdf_layout' else photo_sheet['residual_mm']),
                                completed_scan=sp['completed'], completed_page=page['completed'], foot_axis_check=axis_check)
            comp = dict(requested=complete_with, dims_mm=[float(x) for x in dims], source=dsrc, completed_axes=sp['completed'], alternative=None)
            comp_mm = 0.0
            if sp_alt is not None:
                Ra, ta = transform_from_poses(sp_alt, page, k)
                diff = disagreement(R, t, Ra, ta, pts) if pts is not None else None
                comp['alternative'] = dict(kind=other, dims_mm=[float(x) for x in adims], source=asrc, R=Ra.tolist(), t=ta.tolist(), difference=diff)
                comp_mm = diff['rms_mm'] if diff else 0.0
            out['completion'] = comp
            if pts is not None:
                len_sd = {}
                for ax in sp['completed'] or []:
                    name = 'short' if abs(sp['dims_used'][ax] - min(A4_MM)) <= abs(sp['dims_used'][ax] - max(A4_MM)) else 'long'
                    if dsrc[name] == 'photo':
                        len_sd[ax] = dsd[name]
                out['registration_sd'] = registration_sd(sp, page, page_src, pts, completion_mm=comp_mm, scan_len_sd=len_sd, photo_fallback_mm=(photo_sheet or {}).get('residual_mm'))
    sheet_ok = bool(out['sheet'] and out['sheet'].get('ok'))
    if sheet_ok:
        R, t = np.array(out['sheet']['R']), np.array(out['sheet']['t'])
        out.update(ok=True, method='sheet', R=R.tolist(), t=t.tolist(), b_allowed=True)
        if page_src == 'pdf_layout':
            out['print_offset_mm'] = PDF_OFFSET_MM                    # counted into the registration error of this scan
        if out['registration_sd'] is not None and out['registration_sd']['sd_mm'] > B_SD_MAX_MM:
            out['b_allowed'] = False
            out['reasons'].append('registration_sd_gt_1_5mm')
        if ink is not None and pts is not None:
            out['disagreement'] = disagreement(R, t, ink[0], ink[1], pts)
            if out['disagreement']['max_mm'] > P['DISAGREE_MM'] or out['disagreement']['mean_mm'] > P['DISAGREE_MM']:
                out['b_allowed'] = False
                out['reasons'].append('sheet_ink_disagree_gt_3mm')
    elif ink is not None:
        out.update(ok=True, method='ink', R=ink[0].tolist(), t=ink[1].tolist(), b_allowed=True)
        out['flags'].append('registration_by_ink_only')
    else:
        out['reasons'].append('no_registration')
    if reference_foot_s1 is not None and out['ok']:
        out['plausibility'] = check_plausibility(out['R'], out['t'], V, F, scan['side'], reference_foot_s1)
        if not out['plausibility']['ok']:
            out['rejected'] = dict(method=out['method'], R=out['R'], t=out['t'])
            out.update(ok=False, method=None, R=None, t=None, b_allowed=False)
            out['reasons'].append('registration_implausible_vs_reference')
    return out


def _pose_summary(p):
    return dict(centre=[float(x) for x in p['centre']], long_axis=[float(x) for x in p['long_axis']], theta_deg=p['theta_deg'], lengths_mm={k: (None if v is None else float(v)) for k, v in p['lengths_mm'].items()}, completed=p['completed'], n_lines=p['n_lines'])
