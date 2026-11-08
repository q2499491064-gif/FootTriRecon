"""Detector for the 4-diamond ChArUco A4 board (geometry from ``board_spec.json``).

Pipeline (all steps are orientation-agnostic: portrait and landscape photos use
the same code path, IDs are decoded by OpenCV's rotation-invariant dictionary):

1. OpenCV ArUco detection at several scales -> marker corners (ids 0..15 only).
2. RANSAC homography board(mm) -> image(px) from those corners.
3. *Rectified* sub-pixel refinement: every landmark is cut from a
   fronto-parallel patch (sampled through the current homography at about the
   local image resolution), refined with ``cornerSubPix`` there, verified with
   a four-quadrant intensity test and mapped back. This removes the dependence
   on perspective foreshortening and on the true board rotation of 1-3 degrees.
4. Guided search: markers that OpenCV missed (tiny, foreshortened, partly
   shadowed) are decoded inside the rectified patch predicted by the homography.
5. 16 chess saddles + 64 marker corners (= 80 landmarks per fully visible
   board) are returned with board coordinates in mm.

The result is a plain dict that is JSON-serialisable; nothing here depends on
Torch or PyTorch3D.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .board import CORNER_NAMES, load_board_spec
from .env import check_opencv, environment_stamp

# which quadrant (NW, NE, SE, SW) holds the black frame at each marker corner
_INSIDE_QUADRANT = {'TL': 2, 'TR': 3, 'BR': 0, 'BL': 1}


# Every ArUco detector parameter, written out at the OpenCV 4.10 default so that a different default in another
# build cannot change the detection silently. ``_make_detector`` overrides the ones it needs on top of this.
ARUCO_PARAMETERS = dict(
    adaptiveThreshConstant=7.0,
    adaptiveThreshWinSizeMax=23,
    adaptiveThreshWinSizeMin=3,
    adaptiveThreshWinSizeStep=10,
    aprilTagCriticalRad=0.1745329201221466,
    aprilTagDeglitch=0,
    aprilTagMaxLineFitMse=10.0,
    aprilTagMaxNmaxima=10,
    aprilTagMinClusterPixels=5,
    aprilTagMinWhiteBlackDiff=5,
    aprilTagQuadDecimate=0.0,
    aprilTagQuadSigma=0.0,
    cornerRefinementMaxIterations=30,
    cornerRefinementMethod=0,
    cornerRefinementMinAccuracy=0.1,
    cornerRefinementWinSize=5,
    detectInvertedMarker=False,
    errorCorrectionRate=0.6,
    markerBorderBits=1,
    maxErroneousBitsInBorderRate=0.35,
    maxMarkerPerimeterRate=4.0,
    minCornerDistanceRate=0.05,
    minDistanceToBorder=3,
    minGroupDistance=0.21,
    minMarkerDistanceRate=0.125,
    minMarkerLengthRatioOriginalImg=0.0,
    minMarkerPerimeterRate=0.03,
    minOtsuStdDev=5.0,
    minSideLengthCanonicalImg=32,
    perspectiveRemoveIgnoredMarginPerCell=0.13,
    perspectiveRemovePixelPerCell=4,
    polygonalApproxAccuracyRate=0.03,
    relativeCornerRefinmentWinSize=0.3,
    useAruco3Detection=False,
)


def _make_detector(dictionary_name, min_perimeter_rate=0.006, patch_mode=False, blur_tolerant=False):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    p = cv2.aruco.DetectorParameters()
    for name, value in ARUCO_PARAMETERS.items():
        setattr(p, name, value)
    if blur_tolerant:
        # motion-blurred / over-sharpened captures: sample only the centre of each module
        p.perspectiveRemoveIgnoredMarginPerCell = 0.4
        p.maxErroneousBitsInBorderRate = 0.6
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 143 if not patch_mode else 63
    p.adaptiveThreshWinSizeStep = 12
    p.minMarkerPerimeterRate = min_perimeter_rate if not patch_mode else 0.1
    p.maxMarkerPerimeterRate = 4.0
    p.polygonalApproxAccuracyRate = 0.05
    p.perspectiveRemovePixelPerCell = 8
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMaxIterations = 80
    p.errorCorrectionRate = 0.35
    if blur_tolerant:
        # settings validated on the motion-blurred capture people2/leftfoot5/lateral
        p.errorCorrectionRate = 0.6
        p.adaptiveThreshWinSizeMax = 203 if not patch_mode else 63
        p.adaptiveThreshWinSizeStep = 14
        p.polygonalApproxAccuracyRate = 0.06
        if not patch_mode:
            p.minMarkerPerimeterRate = 0.01
    return cv2.aruco.ArucoDetector(dictionary, p)


def _to_gray(image):
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _apply_h(h, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    v = np.column_stack((pts, np.ones(len(pts)))) @ h.T
    return v[:, :2] / v[:, 2:3]


def _local_scale(h, xy_mm):
    """Image pixels per board millimetre near xy_mm (mean of the two axes)."""
    c = np.asarray(xy_mm, float)
    p0 = _apply_h(h, c)[0]
    px = _apply_h(h, c + [1.0, 0.0])[0]
    py = _apply_h(h, c + [0.0, 1.0])[0]
    return 0.5 * (np.linalg.norm(px - p0) + np.linalg.norm(py - p0))


def _patch(gray, h, center_mm, radius_mm, px_per_mm):
    """Fronto-parallel patch around center_mm; returns (patch, to_board, to_patch)."""
    half = int(round(radius_mm * px_per_mm))
    size = 2 * half + 1
    c = np.asarray(center_mm, float)
    t = np.array([[1.0 / px_per_mm, 0.0, c[0] - half / px_per_mm],
                  [0.0, 1.0 / px_per_mm, c[1] - half / px_per_mm],
                  [0.0, 0.0, 1.0]])
    m = h @ t                                   # patch px -> image px
    patch = cv2.warpPerspective(gray, m, (size, size),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return patch, half, m


def _quadrants(patch, half, px_per_mm, offset_mm=0.5, size_mm=0.4):
    o = offset_mm * px_per_mm
    r = max(1.0, 0.5 * size_mm * px_per_mm)
    out = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):          # NW, NE, SE, SW
        cx, cy = half + sx * o, half + sy * o
        x0, x1 = int(round(cx - r)), int(round(cx + r)) + 1
        y0, y1 = int(round(cy - r)), int(round(cy + r)) + 1
        if x0 < 0 or y0 < 0 or x1 > patch.shape[1] or y1 > patch.shape[0]:
            return None
        out.append(float(patch[y0:y1, x0:x1].mean()))
    return out


def _refine_landmark(gray, h, xy_mm, kind, corner_name=None, min_contrast=35.0):
    """Refine one landmark in a rectified patch. Returns dict or None."""
    scale = _local_scale(h, xy_mm)
    if not np.isfinite(scale) or scale < 1.2:
        return None
    px_per_mm = float(np.clip(scale, 3.0, 16.0))
    win_mm = 1.5 if kind == 'saddle' else 0.8
    radius_mm = win_mm + 1.2
    patch, half, m = _patch(gray, h, xy_mm, radius_mm, px_per_mm)
    quad_before = _quadrants(patch, half, px_per_mm)
    if quad_before is None:
        return None
    win = max(2, int(round(win_mm * px_per_mm)))
    seed = np.array([[[float(half), float(half)]]], np.float32)
    refined = cv2.cornerSubPix(patch, seed, (win, win), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 0.005))
    shift_mm = float(np.linalg.norm(refined.ravel() - half) / px_per_mm)
    # quadrant test around the *refined* location (re-cut the patch there)
    rb = np.array([xy_mm[0] + (refined[0, 0, 0] - half) / px_per_mm,
                   xy_mm[1] + (refined[0, 0, 1] - half) / px_per_mm])
    patch2, half2, m2 = _patch(gray, h, rb, radius_mm, px_per_mm)
    q = _quadrants(patch2, half2, px_per_mm)
    if q is None:
        return None
    nw, ne, se, sw = q
    if kind == 'saddle':
        contrast = abs((nw + se) - (ne + sw)) / 2.0
        mismatch = (abs(nw - se) + abs(ne - sw)) / 2.0
        ok = contrast >= min_contrast and mismatch <= 0.6 * contrast
    else:
        inside = q[_INSIDE_QUADRANT[corner_name]]
        others = [v for i, v in enumerate(q) if i != _INSIDE_QUADRANT[corner_name]]
        contrast = min(others) - inside
        mismatch = max(others) - min(others)
        ok = contrast >= min_contrast and shift_mm <= 1.2
    if kind == 'saddle':
        ok = ok and shift_mm <= 2.0
    return dict(board_mm=rb.tolist(), image_px=_apply_h(h, rb)[0].tolist(),
                shift_mm=shift_mm, contrast=float(contrast), mismatch=float(mismatch),
                px_per_mm=px_per_mm, ok=bool(ok))


def _detect_markers(gray, spec, scales, blur_tolerant=False, found=None):
    detector = _make_detector(spec.dictionary, blur_tolerant=blur_tolerant)
    found = {} if found is None else found
    for s in scales:
        g = gray if s == 1.0 else cv2.resize(
            gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        corners, ids, _ = detector.detectMarkers(g)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            i = int(i)
            if i not in spec.markers:
                continue
            xy = (c.reshape(4, 2).astype(float) + 0.5) / s - 0.5
            if i not in found or (not blur_tolerant and s > found[i]['scale']):
                found[i] = dict(corners=xy, scale=s, blur_tolerant=blur_tolerant)
    return found


def _guided_marker(gray, h, spec, marker_id, detectors):
    """Decode a single marker inside the rectified patch predicted by h."""
    center = np.array(spec.markers[marker_id]['center_mm'], float)
    scale = _local_scale(h, center)
    if not np.isfinite(scale) or scale < 1.0:
        return None
    px_per_mm = float(np.clip(scale * 1.5, 6.0, 20.0))
    patch, half, m = _patch(gray, h, center, 6.5, px_per_mm)
    if patch.size == 0:
        return None
    for detector in detectors:
        corners, ids, _ = detector.detectMarkers(patch)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            if int(i) == marker_id:
                return _apply_h(m, c.reshape(4, 2))
    return None


def _guided_diamond(gray, h, spec, diamond_name, detectors, radius_mm):
    """Decode every marker of one diamond inside a rectified patch around its centre.

    A wide patch (``radius_mm``) tolerates the extrapolation error of a
    homography fitted on a different diamond. Returns {marker_id: quad_px}.
    """
    center = np.array(spec.diamonds[diamond_name]['center_mm'], float)
    scale = _local_scale(h, center)
    if not np.isfinite(scale) or scale < 0.8:
        return {}
    px_per_mm = float(np.clip(scale * 1.5, 5.0, 14.0))
    patch, half, m = _patch(gray, h, center, radius_mm, px_per_mm)
    wanted = set(spec.diamonds[diamond_name]['marker_ids'])
    out = {}
    for detector in detectors:
        corners, ids, _ = detector.detectMarkers(patch)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            i = int(i)
            if i in wanted and i not in out:
                out[i] = _apply_h(m, c.reshape(4, 2))
    return out


def _fit_homography(board_xy, image_xy, threshold_px):
    """RANSAC seed, then iterate least squares on the points within ``threshold_px``.

    OpenCV's RANSAC mask comes from a minimal-sample model and can mark good points
    as outliers; re-evaluating with the refitted model avoids discarding them.
    """
    board_xy = np.asarray(board_xy, np.float64)
    image_xy = np.asarray(image_xy, np.float64)
    if len(board_xy) < 4:
        return None, np.zeros(len(board_xy), bool)
    h, mask = cv2.findHomography(board_xy, image_xy, cv2.RANSAC, threshold_px,
                                 maxIters=5000, confidence=0.999)
    if h is None:
        return None, np.zeros(len(board_xy), bool)
    inliers = mask.ravel().astype(bool)
    for _ in range(5):
        if inliers.sum() < 4:
            break
        h_new, _ = cv2.findHomography(board_xy[inliers], image_xy[inliers], 0)
        if h_new is None:
            break
        h = h_new
        residual = np.linalg.norm(_apply_h(h, board_xy) - image_xy, axis=1)
        updated = residual < threshold_px
        if updated.sum() < 4 or np.array_equal(updated, inliers):
            inliers = updated if updated.sum() >= 4 else inliers
            break
        inliers = updated
    return h, inliers


def detect_board(image, spec=None, scales=(1.0, 0.5), max_refine_rounds=3,
                 min_diamonds=2):
    """Detect and refine the board in a BGR/gray ``image`` (ndarray) or a path."""
    spec = spec or load_board_spec()
    check_opencv()
    record = dict(image_path=None, image_sha256=None, environment=environment_stamp())
    if isinstance(image, (str, Path)):
        path = Path(image)
        data = path.read_bytes()
        record.update(image_path=str(path), image_sha256=hashlib.sha256(data).hexdigest())
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'cannot decode {path}')
    gray = _to_gray(image)
    height, width = gray.shape[:2]
    record.update(image_size_wh=[width, height],
                  capture_orientation='portrait' if height > width else 'landscape',
                  board_spec_source=spec.raw['source']['pdf_sha256'])

    detected = _detect_markers(gray, spec, scales)
    n_diamonds = len({spec.marker_diamond[i] for i in detected})
    blur_fallback = False
    if len(detected) < 4 or n_diamonds < 2:
        # few decodes: retry with blur-tolerant sampling (does not override existing ids)
        before = set(detected)
        _detect_markers(gray, spec, (1.5, 1.0), blur_tolerant=True, found=detected)
        blur_fallback = set(detected) != before
    record['aruco_ids_opencv'] = sorted(detected)
    record['blur_tolerant_fallback_used'] = bool(blur_fallback)

    def corner_labels(mid):
        return [f'm{mid}:{n}' for n in CORNER_NAMES]

    points = {}                                  # label -> dict(board_mm, image_px, source, ...)
    for mid, d in detected.items():
        for name, xy, bxy in zip(CORNER_NAMES, d['corners'], spec.marker_corners[mid]):
            points[f'm{mid}:{name}'] = dict(board_mm=bxy.tolist(), image_px=xy.tolist(),
                                            source='aruco', kind='marker_corner', ok=True)
    status, reason = 'ok', None
    h = None
    if points:
        labels = list(points)
        board = np.array([points[l]['board_mm'] for l in labels])
        img = np.array([points[l]['image_px'] for l in labels])
        h, inliers = _fit_homography(board, img, threshold_px=max(3.0, 0.0015 * max(width, height)))
        if h is not None:
            for l, ok in zip(labels, inliers):
                if not ok:
                    points[l]['ok'] = False
                    points[l]['reject'] = 'ransac_outlier'

    guided = []
    if h is not None:
        patch_detectors = (_make_detector(spec.dictionary, patch_mode=True),
                           _make_detector(spec.dictionary, patch_mode=True, blur_tolerant=True))
        for round_index in range(max_refine_rounds):
            # (a) rectified refinement of every landmark that can be seen
            landmarks = []
            for mid in spec.marker_ids:
                for name, bxy in zip(CORNER_NAMES, spec.marker_corners[mid]):
                    landmarks.append((f'm{mid}:{name}', 'marker_corner', bxy, name))
            for label, _, xy in spec.saddles:
                landmarks.append((f's:{label}', 'saddle', xy, None))
            margin = 12
            new_points = {}
            for label, kind, bxy, cname in landmarks:
                predicted = _apply_h(h, bxy)[0]
                if not (margin <= predicted[0] < width - margin and margin <= predicted[1] < height - margin):
                    continue
                r = _refine_landmark(gray, h, bxy.tolist(), kind, cname)
                if r is None:
                    continue
                src = points.get(label, {}).get('source', 'predicted')
                new_points[label] = dict(kind=kind, source=src, refine_round=round_index, **r)
                # board_mm of the *landmark* is the nominal location, not the refined patch point
                new_points[label]['board_mm'] = [float(bxy[0]), float(bxy[1])]
            # (b) guided decode for markers OpenCV did not return
            for dname in spec.diamonds:
                have = set()
                for mid in spec.diamonds[dname]['marker_ids']:
                    if any(points.get(f'm{mid}:{n}', {}).get('ok') and
                           points[f'm{mid}:{n}'].get('source') in ('aruco', 'guided') for n in CORNER_NAMES):
                        have.add(mid)
                if len(have) == 4:
                    continue
                center = np.array(spec.diamonds[dname]['center_mm'], float)
                predicted = _apply_h(h, center)[0]
                if not (-0.1 * width <= predicted[0] < 1.1 * width and -0.1 * height <= predicted[1] < 1.1 * height):
                    continue
                # wider patch when this diamond has no decoded marker yet (more extrapolation error)
                radius = 24.0 if not have else 18.0
                quads = _guided_diamond(gray, h, spec, dname, patch_detectors, radius)
                for mid, quad in quads.items():
                    if mid in have:
                        continue
                    if not (margin <= quad[:, 0].min() and quad[:, 0].max() < width - margin and
                            margin <= quad[:, 1].min() and quad[:, 1].max() < height - margin):
                        continue
                    guided.append(mid)
                    for name, xy, bxy in zip(CORNER_NAMES, quad, spec.marker_corners[mid]):
                        points[f'm{mid}:{name}'] = dict(board_mm=bxy.tolist(), image_px=xy.tolist(),
                                                        source='guided', kind='marker_corner', ok=True)
            # merge: accepted refined points replace seeds; QC failures for seeds fall back to seeds
            for label, rec in new_points.items():
                if rec['ok']:
                    points[label] = rec
                elif label in points and points[label].get('source') in ('aruco', 'guided'):
                    points[label]['refine_failed'] = True
                else:
                    points[label] = dict(rec, ok=False, reject='quadrant_test')
            # (c) refit homography with all accepted points
            labels = [l for l, p in points.items() if p.get('ok')]
            board = np.array([points[l]['board_mm'] for l in labels], float)
            img = np.array([points[l]['image_px'] for l in labels], float)
            if len(labels) < 4:
                break
            # board_mm of refined points equals nominal landmark position; image_px is measured
            h_new, inliers = _fit_homography(board, img, threshold_px=max(2.0, 0.001 * max(width, height)))
            if h_new is None:
                break
            for l, ok in zip(labels, inliers):
                if not ok:
                    points[l]['ok'] = False
                    points[l]['reject'] = 'ransac_outlier'
            h = h_new

    # summarise
    accepted = {l: p for l, p in points.items() if p.get('ok')}
    labels = list(accepted)
    out_points = []
    for l in labels:
        p = accepted[l]
        out_points.append(dict(label=l, kind=p['kind'], source=p.get('source'),
                               board_mm=p['board_mm'], image_px=p['image_px'],
                               contrast=p.get('contrast'), shift_mm=p.get('shift_mm')))
    diamond_counts = {}
    for l in labels:
        if l.startswith('m'):
            diamond_counts.setdefault(spec.marker_diamond[int(l[1:].split(':')[0])], set()).add(int(l[1:].split(':')[0]))
        else:
            diamond_counts.setdefault(l.split(':')[1], set())
    markers_per_diamond = {d: sorted(v) for d, v in diamond_counts.items()}
    visible_diamonds = [d for d, v in markers_per_diamond.items() if len(v) >= 1]
    rms = None
    if h is not None and labels:
        board = np.array([accepted[l]['board_mm'] for l in labels], float)
        img = np.array([accepted[l]['image_px'] for l in labels], float)
        residual = np.linalg.norm(_apply_h(h, board) - img, axis=1)
        rms = float(np.sqrt(np.mean(residual ** 2)))
        for item, r in zip(out_points, residual):
            item['homography_residual_px'] = float(r)
    n_saddle = sum(1 for p in out_points if p['kind'] == 'saddle')
    n_corner = sum(1 for p in out_points if p['kind'] == 'marker_corner')
    if h is None or not out_points:
        status, reason = 'failed', 'no marker decoded'
    elif len(visible_diamonds) < min_diamonds:
        status, reason = 'insufficient', f'only {len(visible_diamonds)} diamond(s) with decoded markers'
    elif len(out_points) < 12:
        status, reason = 'insufficient', f'only {len(out_points)} landmarks'
    record.update(status=status, reason=reason,
                  markers_per_diamond=markers_per_diamond,
                  visible_diamonds=sorted(visible_diamonds),
                  n_markers=len({int(p['label'][1:].split(':')[0]) for p in out_points if p['kind'] == 'marker_corner'}),
                  n_marker_corners=n_corner, n_saddles=n_saddle, n_points=len(out_points),
                  guided_marker_ids=sorted(set(guided)),
                  homography=None if h is None else h.tolist(),
                  homography_rms_px=rms,
                  mean_px_per_mm=None if h is None else float(_local_scale(h, [105.0, 148.5])),
                  points=out_points,
                  rejected=[dict(label=l, reason=p.get('reject', 'qc'), contrast=p.get('contrast'))
                            for l, p in points.items() if not p.get('ok')])
    return record


def draw_observation(image, obs, max_side=1600):
    """Return a downscaled BGR overlay: green = marker corner, red = saddle."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    canvas = image.copy()
    s = max_side / max(canvas.shape[:2])
    for p in obs['points']:
        x, y = p['image_px']
        color = (0, 200, 0) if p['kind'] == 'marker_corner' else (0, 0, 255)
        r = max(4, int(canvas.shape[1] / 450))
        cv2.circle(canvas, (int(round(x)), int(round(y))), r, color, max(1, r // 3), cv2.LINE_AA)
    text = f"{obs['status']} diamonds={len(obs['visible_diamonds'])} pts={obs['n_points']} rms={obs['homography_rms_px']}"
    cv2.putText(canvas, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, canvas.shape[1] / 1800.0, (0, 255, 255),
                max(2, canvas.shape[1] // 900), cv2.LINE_AA)
    if s < 1:
        canvas = cv2.resize(canvas, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return canvas
