"""Edge bias of the segmentation masks against a co-registered scan (plan A MVP, spec 9.5 "SAM edge bias"): the signed outward deviation between the silhouette of the scan mesh rendered with the
photo cameras and the mask, per class of the foot outline, and the mask correction by distance-transform erosion / dilation (girth plan P0, 3.3).

    b = (position of the mask edge) - (position of the scan edge), along the outward normal of the scan silhouette; > 0 = the mask is larger (fat), < 0 = the mask is thinner.

Method (fixed before any truth is opened; nothing here looks at FL, FW or girth errors, and no segment or case is selected by how it turns out):
  1. the scan mesh (z <= `z_cut` of the floor frame) is rendered by the camera of the view at `scale` x the image resolution inside a region of interest, painter's order, every face with the label of
     its class (`face_classes`), so each silhouette pixel knows the class of the surface in front of it; the mask is cut to the same region and upsampled bilinearly (sub-pixel contour);
  2. for every boundary pixel of the silhouette b = sdf_mask - sdf_scan at that pixel (signed distance to the boundary, positive inside, both measured from pixel centres, so the pixel-grid
     offset cancels), which is the normal offset for locally parallel edges;
  3. per class the median of b over all boundary pixels of all views (the class value) and the dispersion over the (case, view) units;
  4. `correct_mask` moves the mask boundary by b: erosion for b > 0, dilation for b < 0, at sub-pixel precision (threshold of the signed distance); a per-pixel offset field gives class-wise correction.

Classes (foot frame of the spec: u = 0 pternion ... 1 acropodion, m > 0 medial, heights above the floor):
  heel     u < HEEL_U, z <= LOW_Z          toe      u > TOE_U, z <= TOE_Z           medial / lateral   HEEL_U <= u <= TOE_U, CONTACT_Z < z <= LOW_Z, by the sign of m
  dorsal   z > LOW_Z (not behind the heel)  contact  z <= CONTACT_Z (the sole line, where the shadow of the foot merges with the mask)
  excluded: faces within CUT_BAND of the cut at `z_cut` (the artificial edge of the scan), and the Achilles / ankle behind the heel above LOW_Z.

What is applied (decision thread, before any truth is opened): ONE scalar b, the median of the signed deviation over all contour pixels except the contact shadow (`scalar_bias`); the contact shadow is
excluded by the scan geometry (scan faces with z <= CONTACT_Z after registration), so deployment needs no class map: b is a number from the calibration.  The mask edge is moved by b (`correct_mask`, b converted
to pixels of the view), and the heights use the same scalar.  sigma of the edge term is the systematic offset of the whole mask that remains after b is taken off (`edge_sigma`):
    sigma_edge^2 = SD over the views of the per-view medians (non-contact pixels)^2 + SD over the classes of the class medians^2,
both in mm and both from the outline comparison only.  The share of pixels more than TAIL_MM from b is a diagnostic, not part of the formula (the local outline noise is in the Monte Carlo already).
The class medians come from the deployed classes (B4 axis + hull) on the pixels the scan geometry calls non-contact, with the scan classes beside them; they are diagnostics and the second term of sigma.

v2 candidate "ends only" (decision thread 2026-10-19; development set only, P03 uses it only if the adoption conditions are met): instead of the one scalar b the mask edge is moved by b_end at the two ends of the
foot (classes heel and toe: u < HEEL_U, u > TOE_U) and not at all at the sides and the instep; sigma_edge is the measured value as before.  The classes are the deployed ones (B4's own axis and pternion and the chord of
the ray inside the visual hull of the other views, from a first B4 measurement on the raw masks); `end_offset_field` turns them into a field of offsets for `Silhouette.eroded`, with a short taper along the
outline (ENDS_TAPER_MM) where the class changes, so that the moved outline has no steps.  b_end < 0 = the mask is shorter than the scan at the ends: it grows there.

Two ways to give a contour pixel its class.  `face_classes` reads it off the scan surface in front of the pixel (the true class; needs the scan, so it exists only where a scan exists).  The deployed way
(`ray_chords`, `deployed_classifier`) needs only what B4 has: the ray of the pixel is tangent to the foot somewhere in the chord it cuts out of the visual hull of the OTHER views (above the floor); the chord
midpoint, put into the foot frame of B4's own axis and pternion, gives u, the side and the height, and `classify` the class.  The deployed classes only give the diagnostic class medians (the second term of sigma); the contact shadow is not taken from them (the deployed way puts
about 43 % of the contact pixels into other classes) but from the scan geometry.  The scan classes stay beside them (confusion matrix, chord lengths).
"""
import cv2
import numpy as np

CLASSES = ('heel', 'toe', 'medial', 'lateral', 'dorsal', 'contact')
CLASS_ID = {c: i + 1 for i, c in enumerate(CLASSES)}
CUT_ID = 7
Z_CUT = 100.0
CUT_BAND = 6.0
HEEL_U, TOE_U = 0.12, 0.88
LOW_Z, TOE_Z, CONTACT_Z = 50.0, 40.0, 4.0
SCALE = 4
TAIL_MM = 3.0
CONTACT_SD_MM = 2.2                           # robust SD of the contact-shadow deviation over the views (Foot3D, 2.16 mm); a candidate sigma for a flagged end point, NOT applied (decision 16:01: the flag is a diagnostic)
ROI_MARGIN = 30
END_CLASSES = ('heel', 'toe')                   # the classes the ends-only correction moves (u < HEEL_U, u > TOE_U)
ENDS_TAPER_MM = 3.0                           # standard deviation (mm at the foot) of the smoothing of the end indicator along the outline where the class changes; fixed before P03 is opened


def classify(u, m, z, z_cut=Z_CUT):
    """Class id of points given in the foot frame (u along the axis in FL, m medial-positive offset, z height above the floor, mm); CUT_ID for the points that are not a contour of the foot (behind the heel above
    LOW_Z: ankle / Achilles, and the band at the cut)."""
    u, m, z = (np.asarray(a, float) for a in (u, m, z))
    cls = np.full(u.shape, CLASS_ID['lateral'], np.uint8)
    cls[m > 0] = CLASS_ID['medial']
    cls[(u < HEEL_U) & (z <= LOW_Z)] = CLASS_ID['heel']
    cls[(u > TOE_U) & (z <= TOE_Z)] = CLASS_ID['toe']
    cls[z > LOW_Z] = CLASS_ID['dorsal']
    cls[(u < HEEL_U) & (z > LOW_Z)] = CUT_ID
    cls[z <= CONTACT_Z] = CLASS_ID['contact']
    cls[z >= z_cut - CUT_BAND] = CUT_ID
    return cls


def foot_frame(P, axis_dir, pternion, FL, medial_sign):
    """u, m, z of points P (n,3) in the foot frame of the spec (the pternion and axis of the same source as the classes)."""
    P = np.asarray(P, float).reshape(-1, 3)
    ax = np.asarray(axis_dir, float)[:2]
    ax = ax / np.linalg.norm(ax)
    perp = np.array([-ax[1], ax[0]])
    d = P[:, :2] - np.asarray(pternion, float)[:2]
    return (d @ ax) / FL, medial_sign * (d @ perp), P[:, 2]


def face_classes(V_floor, F, axis_dir, pternion, FL, medial_sign, z_cut=Z_CUT):
    """Class id per face (0 = face removed: above the cut).  V_floor: mm, floor frame (z = 0 at the sole); axis_dir / pternion / FL / medial_sign from `measure_foot` of the same mesh."""
    V_floor = np.asarray(V_floor, float)
    C = V_floor[F].mean(1)
    above = (V_floor[F][:, :, 2] > z_cut).any(1)
    u, m, z = foot_frame(C, axis_dir, pternion, FL, medial_sign)
    cls = classify(u, m, z, z_cut)
    cls[above] = 0
    return cls


def sdf(mask):
    """Signed distance of the mask edge from every pixel centre: > 0 inside, < 0 outside (the edge lies half a pixel from the nearest pixel centre of the other side)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float64)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5).astype(np.float64)
    return np.where(m > 0, din - 0.5, -(dout - 0.5))


def roi_of(cam, V, margin=ROI_MARGIN):
    uv, depth = cam.project(V)
    ok = depth > 1.0
    w, h = cam.size
    x0 = int(max(np.floor(uv[ok, 0].min()) - margin, 0))
    y0 = int(max(np.floor(uv[ok, 1].min()) - margin, 0))
    x1 = int(min(np.ceil(uv[ok, 0].max()) + margin, w))
    y1 = int(min(np.ceil(uv[ok, 1].max()) + margin, h))
    return x0, y0, x1, y1


def render_labels(V, F, cls, cam, roi, scale=SCALE):
    """Label image (uint8, class id of the front-most face, 0 = background) of the faces with a class, inside `roi` at `scale` x resolution; pixel (I, J) of it has its centre at the original
    image coordinate x0 + (I + 0.5) / scale - 0.5."""
    x0, y0, x1, y1 = roi
    uv, depth = cam.project(V)
    ok = (depth[F] > 1.0).all(1) & (cls > 0)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(-depth[F[idx]].mean(1), kind='stable')]                     # far first, near faces overwrite
    P = (uv - np.array([x0, y0], float) + 0.5) * scale - 0.5
    lab = np.zeros(((y1 - y0) * scale, (x1 - x0) * scale), np.uint8)
    tri = np.round(P[F[order]] * 16.0).astype(np.int32)
    for t3, c in zip(tri, cls[order]):
        cv2.fillConvexPoly(lab, t3, int(c), lineType=cv2.LINE_8, shift=4)
    return lab


def upsample_mask(mask, roi, scale=SCALE):
    x0, y0, x1, y1 = roi
    crop = (np.asarray(mask)[y0:y1, x0:x1] > 0).astype(np.float32)
    up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return (up > 0.5).astype(np.uint8)


def inner_holes(sil):
    """Pixels outside the silhouette but enclosed by its outer contours: the holes of the rendered scan (open mesh holes, the see-through of the cut leg tube)."""
    sil = (np.asarray(sil) > 0).astype(np.uint8)
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(sil)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return (filled > 0) & (sil == 0)


def contour_deviation(lab, mask_up, outer_only=False):
    """Per boundary pixel of the scan silhouette: class id and b (pixels of the working resolution; > 0 = the mask edge is outside the scan edge).  `outer_only`: leave out the boundary
    pixels next to an inner hole of the silhouette (`inner_holes`, 8-neighbourhood), which are not an edge of the foot against the background (default: every boundary pixel, as before)."""
    sil = (lab > 0).astype(np.uint8)
    boundary = (sil > 0) & (cv2.erode(sil, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) == 0)
    boundary[[0, -1], :] = False
    boundary[:, [0, -1]] = False
    if outer_only:
        boundary &= cv2.dilate(inner_holes(sil).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    b = sdf(mask_up) - sdf(sil)
    ys, xs = np.nonzero(boundary)
    return lab[ys, xs], b[ys, xs], np.c_[xs, ys]


def class_summary(cls_ids, b, scale, mm_per_px):
    """Median etc. of b per class in mm; classes with no pixel are left out."""
    out = {}
    for name, cid in CLASS_ID.items():
        v = b[cls_ids == cid] / scale * mm_per_px
        if len(v):
            out[name] = dict(n=int(len(v)), median_mm=float(np.median(v)), mean_mm=float(v.mean()), p25_mm=float(np.quantile(v, 0.25)), p75_mm=float(np.quantile(v, 0.75)))
    return out


def edge_bias_view(V, F, cls, cam, mask, scale=SCALE, classifier=None, outer_only=False):
    """One view: the class summary, the pixel-wise samples (class ids, b in working px) and the mm per pixel used.  With `classifier` (xy pixel coordinates of the view -> deployed class ids, chord lengths;
    `deployed_classifier`) the boundary pixels also get the deployed class: `deploy` holds their summary, ids, b and the scan classes and chord lengths of the same pixels (pixels the scan marks as the cut
    edge, or the classifier as not a contour of the foot, are left out; pixels without a chord are counted).  `outer_only`: see `contour_deviation` (default off)."""
    roi = roi_of(cam, V[np.unique(F[cls > 0])] if (cls > 0).any() else V)
    lab = render_labels(V, F, cls, cam, roi, scale)
    mask_up = upsample_mask(mask, roi, scale)
    ids, b, pix = contour_deviation(lab, mask_up, outer_only=outer_only)
    keep = (ids >= 1) & (ids <= len(CLASSES))                                              # the cut edge (7) is not a contour of the foot
    centre = V[np.unique(F[cls > 0])].mean(0)
    mm_per_px = float(np.linalg.norm(cam.centre - centre) / cam.f)
    out = dict(summary=class_summary(ids[keep], b[keep], scale, mm_per_px), mm_per_px=mm_per_px, ids=ids[keep], b=b[keep], roi=roi)
    if classifier is not None:
        xy = np.c_[roi[0] + (pix[keep, 0] + 0.5) / scale - 0.5, roi[1] + (pix[keep, 1] + 0.5) / scale - 0.5]
        dep, chord = classifier(xy)
        kd = (dep >= 1) & (dep <= len(CLASSES))
        out['deploy'] = dict(summary=class_summary(dep[kd], out['b'][kd], scale, mm_per_px), ids=dep[kd], b=out['b'][kd], scan_ids=out['ids'][kd], chord_mm=chord[kd],
                             n_boundary=int(keep.sum()), n_no_chord=int((dep == 0).sum()), n_not_foot=int((dep == CUT_ID).sum()), scan_ids_all=out['ids'], deployed_ids_all=dep)
    return out


def _longest_run(ok_row):
    """(start, stop) of the longest run of True in a 1-d boolean array; None when there is none."""
    pad = np.concatenate([[False], ok_row, [False]])
    d = np.diff(pad.astype(np.int8))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(st) == 0:
        return None
    k = int(np.argmax(en - st))
    return int(st[k]), int(en[k])


def ray_chords(cams, hull, view, uv, centre, half_range=260.0, step=2.0, z_min=0.0, chunk=1200):
    """Chord of the ray of every pixel `uv` (n,2) of `view` inside the visual hull of the other views, above the floor (z >= z_min): the longest contiguous stretch of the samples (every `step` mm within
    `half_range` of the distance to `centre`).  Returns midpoints (n,3; NaN where the ray has no chord) and chord lengths (n, mm; 0 where none).  The view's own silhouette is not used: a contour pixel sits on
    its boundary, so the own-view test would be a coin flip."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    cam = cams[view]
    D = cam.rays(uv)
    O = cam.centre
    ts = np.arange(np.linalg.norm(O - np.asarray(centre, float)) - half_range, np.linalg.norm(O - np.asarray(centre, float)) + half_range + 1e-9, step)
    others = [v for v in range(len(cams)) if v != view]
    mg = hull.margins()
    mid = np.full((len(uv), 3), np.nan)
    length = np.zeros(len(uv))
    for a in range(0, len(uv), chunk):
        Dc = D[a:a + chunk]
        X = (O[None, None, :] + ts[None, :, None] * Dc[:, None, :]).reshape(-1, 3)
        ok = X[:, 2] >= z_min
        idx = np.flatnonzero(ok)
        for v in others:
            if len(idx) == 0:
                break
            keep = hull.signed(X[idx], v) >= -mg[v]
            ok[idx[~keep]] = False
            idx = idx[keep]
        ok = ok.reshape(len(Dc), len(ts))
        for r in np.flatnonzero(ok.any(1)):
            run = _longest_run(ok[r])
            if run is None:
                continue
            i0, i1 = run
            t_mid = 0.5 * (ts[i0] + ts[i1 - 1])
            mid[a + r] = O + t_mid * Dc[r]
            length[a + r] = (i1 - i0) * step
    return mid, length


def deployed_classifier(cams, hull, view, b4, medial_sign, centre, z_cut=Z_CUT, grid=1.0):
    """Function xy (n,2 pixel coordinates of the view) -> (class ids, chord lengths) by the deployed rule: class of the midpoint of the hull chord of the ray in B4's own foot frame (`b4`: dict with
    axis, pternion, FL, as `measure_direct` returns them in the frame of the cameras).  Class 0: the ray has no chord.  Pixels are put on a `grid` px lattice first (rays of neighbours are alike)."""
    def classifier(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        q = np.round(xy / grid).astype(np.int64)
        uq, inv = np.unique(q, axis=0, return_inverse=True)
        mid, length = ray_chords(cams, hull, view, uq * grid, centre)
        ids = np.zeros(len(uq), np.uint8)
        ok = np.isfinite(mid[:, 0])
        if ok.any():
            u, m, z = foot_frame(mid[ok], b4['axis'], b4['pternion'], b4['FL'], medial_sign)
            ids[ok] = classify(u, m, z, z_cut)
        return ids[inv.reshape(-1)], length[inv.reshape(-1)]
    return classifier


def confusion(scan_ids, deployed_ids):
    """Counts [scan class][deployed class] over the classes 1..6 and 0 (no chord) as a (6, 7) array: rows the scan classes, columns 0 then the deployed classes; and the agreement among the classified pixels."""
    M = np.zeros((len(CLASSES), len(CLASSES) + 1), np.int64)
    for i in range(1, len(CLASSES) + 1):
        sel = deployed_ids[scan_ids == i]
        for j in range(len(CLASSES) + 1):
            M[i - 1, j] = int((sel == j).sum())
    classified = M[:, 1:].sum()
    return M, float(np.trace(M[:, 1:]) / classified) if classified else float('nan')


def pooled(units, scale=SCALE):
    """Class values over all views: the median of all boundary pixels of the class (the class b) and the spread of the per-view medians (SD and the robust 1.4826 MAD; the dispersion that goes into sigma)."""
    out = {}
    for name in CLASSES:
        pix = [u['b'][u['ids'] == CLASS_ID[name]] / scale * u['mm_per_px'] for u in units]
        pix = [p for p in pix if len(p)]
        med_units = np.array([np.median(p) for p in pix if len(p) >= 20])
        if not pix:
            continue
        allp = np.concatenate(pix)
        rsd = float(1.4826 * np.median(np.abs(med_units - np.median(med_units)))) if len(med_units) > 1 else None
        out[name] = dict(n_pixels=int(len(allp)), n_units=int(len(med_units)), median_mm=float(np.median(allp)), p25_mm=float(np.quantile(allp, 0.25)), p75_mm=float(np.quantile(allp, 0.75)),
                         unit_median_mm=float(np.median(med_units)) if len(med_units) else None, unit_sd_mm=float(med_units.std(ddof=1)) if len(med_units) > 1 else None, unit_rsd_mm=rsd)
    return out


def _unit_mm(u, scale):
    return np.asarray(u['b'], float) / scale * u['mm_per_px']


def _foot_non_contact(ids, exclude=('contact',)):
    ids = np.asarray(ids)
    return (ids >= 1) & (ids <= len(CLASSES)) & ~np.isin(ids, [CLASS_ID[c] for c in exclude])


def scalar_bias(units, scale=SCALE, exclude=('contact',)):
    """The correction scalar (mm, > 0 = the mask is fat): median of the signed deviation over all contour pixels of all views whose SCAN class is a foot class and not in `exclude` (the contact shadow).
    `units`: dicts with ids (scan classes), b (working px), mm_per_px."""
    v = np.concatenate([_unit_mm(u, scale)[_foot_non_contact(u['ids'], exclude)] for u in units])
    return float(np.median(v)), int(len(v))


def _robust_sd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) > 1 else float('nan')


def class_medians(units, scale=SCALE, group='scan', exclude=('contact',)):
    """Pooled median per class (mm) over the pixels the scan geometry calls foot and not `exclude`.  group='scan': by the scan class; group='deploy': by the deployed class `dep_ids` of the unit
    (pixels the classifier put in `exclude` or gave no class are left out).  Units for the deployed grouping carry ids (scan), dep_ids, b, mm_per_px, all of one length."""
    out = {}
    pix = {c: [] for c in CLASSES if c not in exclude}
    for u in units:
        mm = _unit_mm(u, scale)
        keep = _foot_non_contact(u['ids'], exclude)
        g = np.asarray(u['ids'] if group == 'scan' else u['dep_ids'])
        for c in pix:
            sel = keep & (g == CLASS_ID[c])
            if sel.any():
                pix[c].append(mm[sel])
    for c, v in pix.items():
        if v:
            out[c] = float(np.median(np.concatenate(v)))
    return out


def edge_sigma(units, deploy_units=None, scale=SCALE, exclude=('contact',), tail_mm=TAIL_MM, min_pixels=20):
    """The edge term of sigma after the scalar b is taken off (see the module docstring): hypot(SD_view, SD_class).
      SD_view   SD (ddof 1) over the views of the per-view median of the signed deviation (non-contact pixels, views with >= min_pixels), mm; the robust SD (1.4826 MAD) beside it;
      SD_class  SD (ddof 1) over the classes of the class medians: the deployed classes when `deploy_units` is given (the main), the scan classes beside it.
    Diagnostic: share of the non-contact pixels (and of all pixels) more than tail_mm from b."""
    b, n_core = scalar_bias(units, scale, exclude)
    vm = [np.median(_unit_mm(u, scale)[_foot_non_contact(u['ids'], exclude)]) for u in units if _foot_non_contact(u['ids'], exclude).sum() >= min_pixels]
    sd_view = float(np.std(vm, ddof=1))
    cm_scan = class_medians(units, scale, 'scan', exclude)
    cm_dep = class_medians(deploy_units, scale, 'deploy', exclude) if deploy_units is not None else None
    sd_class_scan = float(np.std(list(cm_scan.values()), ddof=1))
    sd_class_dep = float(np.std(list(cm_dep.values()), ddof=1)) if cm_dep else None
    main = sd_class_dep if sd_class_dep is not None else sd_class_scan
    allv = np.concatenate([_unit_mm(u, scale)[(np.asarray(u['ids']) >= 1) & (np.asarray(u['ids']) <= len(CLASSES))] for u in units])
    core = np.concatenate([_unit_mm(u, scale)[_foot_non_contact(u['ids'], exclude)] for u in units])
    return dict(b_mm=b, n_pixels_scalar=n_core, n_views=len(vm), sd_view_mm=sd_view, sd_view_robust_mm=_robust_sd(vm), view_medians_mm=[float(x) for x in vm],
                class_medians_scan_mm=cm_scan, class_medians_deploy_mm=cm_dep, sd_class_scan_mm=sd_class_scan, sd_class_deploy_mm=sd_class_dep,
                sigma_edge_mm=float(np.hypot(sd_view, main)), sigma_edge_scan_classes_mm=float(np.hypot(sd_view, sd_class_scan)),
                sigma_edge_robust_view_mm=float(np.hypot(_robust_sd(vm), main)),
                tail_mm=tail_mm, p_tail_non_contact=float(np.mean(np.abs(core - b) > tail_mm)), p_tail_all=float(np.mean(np.abs(allv - b) > tail_mm)))


RADIUS_AT_BOUND = dict(pternion='heel_radius_at_bound', acropodion='toe_radius_at_bound')            # B4 flag of the end sphere whose radius sits on its bound
HULL_APEX_END = dict(pternion='heel', acropodion='toe')                                               # key of `measure_direct(...)['hull_apex']`


def edge_contact_endpoints(landmarks, flags=(), hull_apex=None, z_contact=CONTACT_Z):
    """Diagnostic flag (decision thread 15:49 for the height reading, 16:01 for the use): B4 endpoints that lie on the contact shadow, where the mask edge is not the outline of the foot.  FL ends at the heel and
    toe tangent points (pternion, acropodion), FW at the widest points (M1, M5); an endpoint with z <= z_contact is listed.

    Height of an FL end point: the centre height of the end sphere when the sphere fit is normal.  The centre height is a free parameter of the fit (`fit_end_sphere` only gives a start, 0.8 rho0) and
    when the radius sits on its bound (`heel_radius_at_bound` / `toe_radius_at_bound` in `flags`) the fit trades radius against height, so the centre is not a height read from the outline; then the height
    of the rearmost (heel) or frontmost (toe) point of the visual hull along the foot axis is used (`hull_apex`, 3-D points, the output of `measure_direct`).  The widest points M1, M5 are read at prior heights
    (12.6, 8.2 mm), which are always above the shadow: the FW flag never fires (kept as it is, stated in the spec).

    Returns {'FL': [names], 'FW': [names], 'z': {name: height used}, 'source': {name: 'sphere' | 'hull' | 'prior'}, 'z_sphere': {name: centre / landmark height}}; an undefined end is not listed.  A listed
    endpoint only sets the flag edge_contact_endpoint:FL / :FW and adds nothing to any sigma: on Foot3D the flag is a false alarm in 4 of 5 cases (the photo side has no reliable toe height), and the end point error is
    in the model term of B4 already.  Whether to add CONTACT_SD_MM back is decided on the development set (P01, P02) once their truth is open; P03 does not take part.  To be checked against the scan at acceptance."""
    z, src, z_sphere, out = {}, {}, {}, {'FL': [], 'FW': []}
    flags = set(flags or ())
    for q, names in (('FL', ('pternion', 'acropodion')), ('FW', ('M1', 'M5'))):
        for n in names:
            pt = (landmarks or {}).get(n)
            if pt is not None and len(pt) >= 3 and pt[2] is not None and np.isfinite(pt[2]):
                z_sphere[n] = float(pt[2])
            h = (hull_apex or {}).get(HULL_APEX_END.get(n))
            if n in RADIUS_AT_BOUND and RADIUS_AT_BOUND[n] in flags and h is not None and len(h) >= 3 and np.isfinite(h[2]):
                z[n], src[n] = float(h[2]), 'hull'
            elif n in z_sphere:
                z[n], src[n] = z_sphere[n], 'sphere' if q == 'FL' else 'prior'
            else:
                continue
            if z[n] <= z_contact:
                out[q].append(n)
    out.update(z=z, source=src, z_sphere=z_sphere)
    return out


def px_per_mm(cam, centre):
    """Pixels per mm at the foot of the view (the inverse of the mm per pixel of `edge_bias_view`): to turn the scalar b (mm) into the offset of `correct_mask`."""
    return float(cam.f / np.linalg.norm(cam.centre - np.asarray(centre, float)))


def foot_centre(cams):
    """Point closest (least squares) to the optical axes of the cameras: where the views look, taken as the position of the foot for the pixel scale (the scale changes by well under 1 % over the foot)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cams:
        d = c.R[2]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c.centre
    return np.linalg.solve(A, b)


def px_per_mm_views(cams, centre=None):
    """Pixels per mm of every camera at the foot (`centre`, default: `foot_centre(cams)`; any frame, only the distance counts)."""
    centre = foot_centre(cams) if centre is None else np.asarray(centre, float)
    return [px_per_mm(c, centre) for c in cams]


def view_px(cams, mm, centre=None):
    """A length in mm (the scalar b, or the edge term sigma_edge) as one value in pixels per view."""
    return tuple(float(mm) * p for p in px_per_mm_views(cams, centre))


B_SD_MAX_MM = 1.5                                 # gate of b (acceptance analysis plan, main a5021cc): b is made only where the registration SD of the scan is at most this; = sheet_registration.B_SD_MAX_MM
EDGE_BIAS_SCHEMA = 'edge_bias_applied/1'


FOOT_DECISION_SCHEMA = 'foot_b_decision/1'


def edge_bias_record(b_mm, sigma_edge_mm, registration_sd_mm=None, registration='sheet', source=None, foot_decision=None, b_end_mm=None):
    """The file that the B4 runners read with `--edge-bias` (v2 item 1): b (> 0 = the mask is fat), the measured sigma_edge, and the registration of the scan that b was measured against.  Refuses a
    sheet registration without a registration SD or with an SD above `B_SD_MAX_MM`: b does not exist there.  A sheet registration also needs the verdict of its whole foot (`foot_decision`: `scripts/b_foot_decision.py`,
    `sheet_registration.foot_plausibility`): b only where one photo group passed the check against the B4 hull and none failed.  Foot3D is co-registered by the dataset (`registration='dataset'`, no SD, no foot verdict): its b is
    the calibration of the method itself and not evidence for P01 / P02 / P03.
    `b_end_mm` (optional, the v2 candidate "ends only"): the bias at the two ends of the foot alone (classes heel and toe; same sign as b); it is read by the runners only with `--edge-bias-mode ends` and is under the same gate."""
    rec = dict(schema=EDGE_BIAS_SCHEMA, b_mm=float(b_mm), sigma_edge_mm=float(sigma_edge_mm), registration=registration,
               registration_sd_mm=None if registration_sd_mm is None else float(registration_sd_mm), b_sd_max_mm=B_SD_MAX_MM, source=source or {},
               sign='b > 0: the mask is bigger than the scan silhouette, its edge is moved inwards by b; b < 0: outwards')
    if b_end_mm is not None:
        rec['b_end_mm'] = float(b_end_mm)
    if foot_decision is not None:
        rec['foot_decision'] = foot_decision
    check_edge_bias(rec)
    return rec


def check_edge_bias(rec):
    """Raises ValueError where the record is not a usable b (schema, missing registration SD, SD above the gate, a sheet registration without the verdict of its foot or with a verdict that does not allow b); returns the record."""
    if rec.get('schema') != EDGE_BIAS_SCHEMA:
        raise ValueError(f'not an {EDGE_BIAS_SCHEMA} file')
    if rec.get('registration') not in ('sheet', 'dataset'):
        raise ValueError("registration must be 'sheet' or 'dataset'")
    if rec['registration'] == 'sheet':
        sd = rec.get('registration_sd_mm')
        if sd is None:
            raise ValueError('a sheet registration needs its registration SD (the gate of b)')
        if sd > B_SD_MAX_MM:
            raise ValueError(f'registration SD {sd:.2f} mm is above {B_SD_MAX_MM} mm: b is not allowed')
        fd = rec.get('foot_decision')
        if not isinstance(fd, dict) or fd.get('schema') != FOOT_DECISION_SCHEMA:
            raise ValueError(f'a sheet registration needs the verdict of its foot ({FOOT_DECISION_SCHEMA}, scripts/b_foot_decision.py)')
        if fd.get('b_allowed') is not True:
            raise ValueError('the foot has no b: ' + '; '.join(fd.get('reasons') or ['b_allowed is not true']))
    if rec.get('b_end_mm') is not None and not np.isfinite(float(rec['b_end_mm'])):
        raise ValueError('b_end_mm is not a finite number')
    return rec


def load_edge_bias(path):
    import json
    with open(path, encoding='utf-8') as fh:
        return check_edge_bias(json.load(fh))


EDGE_MODES = ('scalar', 'ends')


def edge_offset_px(cams, rec, mode='scalar'):
    """Per view: (offset of the mask edge in pixels = b x pixels per mm, mask sigma in pixels = sigma_edge x pixels per mm) for the runs of B4 with the bias taken off.  mode 'scalar': b on the whole outline
    (v2 item 1); mode 'ends': b_end, which the run applies at the two ends of the foot only (`end_offset_field`).  The mask sigma is the measured sigma_edge in both."""
    if mode not in EDGE_MODES:
        raise ValueError(f'edge mode {mode!r}: expected one of {EDGE_MODES}')
    if mode == 'ends':
        if rec.get('b_end_mm') is None:
            raise ValueError("the edge-bias file has no b_end_mm: the mode 'ends' needs it")
        return view_px(cams, rec['b_end_mm']), view_px(cams, rec['sigma_edge_mm'])
    return view_px(cams, rec['b_mm']), view_px(cams, rec['sigma_edge_mm'])


def end_flags(ids):
    """Boolean per class id: the contour pixel is at an end of the foot (heel or toe)."""
    return np.isin(np.asarray(ids), [CLASS_ID[c] for c in END_CLASSES])


def sample_field(field, uv):
    """Bilinear value of an image-sized field at pixel coordinates uv (n,2); positions outside the image take the nearest edge value."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    H, W = field.shape
    x = np.clip(uv[:, 0], 0, W - 1)
    y = np.clip(uv[:, 1], 0, H - 1)
    x0, y0 = np.minimum(np.floor(x).astype(int), W - 2), np.minimum(np.floor(y).astype(int), H - 2)
    fx, fy = x - x0, y - y0
    f = field.astype(float)
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy) + f[y0 + 1, x0] * (1 - fx) * fy + f[y0 + 1, x0 + 1] * fx * fy)


def end_offset_field(shape, uv, is_end, offset_px, taper_px):
    """Image-sized offset field (float32, pixels, > 0 = inward) for `Silhouette.eroded`: `offset_px` at the outline points flagged `is_end`, 0 at the others, every pixel taking the value of its nearest outline point, then
    smoothed with a Gaussian of `taper_px` so that the moved outline has no step where the class changes.  uv: (n,2) outline points of the view; is_end: (n,) bool."""
    H, W = shape
    uv = np.asarray(uv, float).reshape(-1, 2)
    flag = np.asarray(is_end, float)
    if len(uv) == 0:
        return np.zeros((H, W), np.float32)
    ix = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    iy = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    count, acc = np.zeros((H, W)), np.zeros((H, W))
    np.add.at(count, (iy, ix), 1.0)
    np.add.at(acc, (iy, ix), flag)
    seeds = count > 0
    _, labels = cv2.distanceTransformWithLabels((~seeds).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(seeds)
    value = np.zeros(int(labels.max()) + 1)
    value[labels[ys, xs]] = acc[ys, xs] / count[ys, xs]
    field = value[labels].astype(np.float32)
    if taper_px > 0:
        field = cv2.GaussianBlur(field, (0, 0), float(taper_px))
    return (field * np.float32(offset_px)).astype(np.float32)


def end_classes_of_contours(cams, hull, res, contours, medial_sign):
    """Deployed class id of every outline point of every view (`deployed_classifier`: B4's own axis, pternion and FL from the first measurement `res` on the raw masks, and the chord of the ray inside the hull of the
    other views; 0 = the ray has no chord)."""
    b4 = dict(axis=res['axis'], pternion=res['pternion'], FL=res['FL'])
    centre = 0.5 * (np.asarray(res['landmarks']['pternion'], float) + np.asarray(res['landmarks']['acropodion'], float))
    out = []
    for j, uv in enumerate(contours):
        uv = np.asarray(uv, float).reshape(-1, 2)
        if len(uv) == 0:
            out.append(np.zeros(0, np.uint8))
            continue
        out.append(deployed_classifier(cams, hull, j, b4, medial_sign, centre)(uv)[0])
    return out


def correct_mask(mask, offset_px):
    """Move the mask edge inward by `offset_px` (b > 0: the mask was fat, erode; b < 0: dilate), sub-pixel (threshold of the signed distance); offset_px: a number or an array of the shape of the mask
    (offset field, class-wise correction)."""
    return ((sdf(mask) > offset_px).astype(np.uint8)) * 255


def offset_field(mask, edge_classes, b_by_class_px):
    """Per-pixel offset field for `correct_mask` from class ids on the edge: every pixel takes the value of its nearest edge pixel.  edge_classes: image of the class id on the edge pixels of `mask`
    (0 elsewhere), b_by_class_px: {class id: b in pixels}; edge pixels of a class with no value get 0."""
    seeds = (edge_classes > 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(1 - seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(seeds)
    value = np.zeros(len(ys) + 1)
    lab_of_seed = labels[ys, xs]
    value[lab_of_seed] = [b_by_class_px.get(int(edge_classes[y, x]), 0.0) for y, x in zip(ys, xs)]
    return value[labels]
