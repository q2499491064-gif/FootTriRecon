"""Edge bias of the masks against a co-registered scan (`direct_measure.edge_bias`): signed deviation per class, mask correction, rendering order, class rules."""
import cv2
import numpy as np

from direct_measure import edge_bias as eb
from direct_measure.geometry import Camera
from direct_measure.hull import Silhouette, VisualHull


def disc(radius, shape=(240, 320), c=(160, 120)):
    """Disc with a sub-pixel radius (fixed-point drawing, 1/16 px)."""
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (c[0] * 16, c[1] * 16), int(round(radius * 16)), 255, -1, lineType=cv2.LINE_8, shift=4)
    return m


def edge_ids(mask, left_id, right_id, cx=160):
    """Class id on the edge pixels of the mask: left half one class, right half another."""
    edge = (mask > 0) & (cv2.erode((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    ids = np.zeros(mask.shape, np.uint8)
    ys, xs = np.nonzero(edge)
    ids[ys, xs] = np.where(xs < cx, left_id, right_id)
    return ids


def test_uniform_fat_and_thin_masks_are_read_back():
    """The pipeline path: scan silhouette rendered at 4x, mask (original resolution, binary) upsampled bilinearly; b in original pixels."""
    scale, shape, c = eb.SCALE, (240, 320), (160, 120)
    lab = np.zeros((shape[0] * scale, shape[1] * scale), np.uint8)
    cv2.circle(lab, ((c[0] * scale + (scale - 1) // 2) * 16 + 8, (c[1] * scale + (scale - 1) // 2) * 16 + 8), 60 * scale * 16, eb.CLASS_ID['medial'], -1, lineType=cv2.LINE_8, shift=4)
    def measured(b):
        S = disc(60.0 + b, shape, c)                                # the mask edge b pixels outside the scan edge (b < 0: inside)
        ids, bb, _ = eb.contour_deviation(lab, eb.upsample_mask(S, (0, 0, shape[1], shape[0]), scale))
        return np.median(bb) / scale
    m0 = measured(0.0)
    assert abs(m0) < 0.35, m0                                       # the drawing of a filled binary disc has its own quarter pixel
    for b in (+2.0, +0.7, -1.5):
        assert abs(measured(b) - m0 - b) < 0.3, (b, measured(b), m0)                  # a binary mask carries the quantisation of its pixel grid (about 0.25 px)
    for b in (2, -1):                                                # whole pixels at the image resolution: the correction is exact
        S = disc(60.0 + b, shape, c)
        back = eb.correct_mask(S, float(b))
        R = disc(60.0, shape, c)
        inter, union = ((back > 0) & (R > 0)).sum(), ((back > 0) | (R > 0)).sum()
        assert inter / union > 0.99, (b, inter / union)


def test_outer_only_leaves_out_the_edge_of_an_inner_hole():
    """A silhouette with a hole (an open mesh hole seen through): by default the hole's edge counts as contour, with b far inside the filled mask; `outer_only` keeps the outer edge alone."""
    R = disc(60.0)
    lab = (R > 0).astype(np.uint8) * eb.CLASS_ID['dorsal']
    cv2.circle(lab, (160, 120), 8, 0, -1)                           # the hole
    S = disc(61.0)                                                   # the mask: no hole, 1 px fat
    ids0, b0, _ = eb.contour_deviation(lab, S)
    ids1, b1, pix1 = eb.contour_deviation(lab, S, outer_only=True)
    assert len(b1) < len(b0) and b0.max() > 40                       # the hole edge sits about 50 px inside the mask edge
    assert abs(np.median(b1) - 1.0) < 0.3 and b1.max() < 3, (np.median(b1), b1.max())
    assert (np.hypot(pix1[:, 0] - 160, pix1[:, 1] - 120) > 50).all()


def test_class_wise_deviation_and_class_wise_correction():
    R = disc(60.0)
    cols = np.arange(R.shape[1])[None, :] * np.ones(R.shape)
    field = np.where(cols < 160, -2.0, +1.0)                         # left: the mask edge 2 px outside, right: 1 px inside
    S = eb.correct_mask(R, field)
    lab = np.zeros(R.shape, np.uint8)
    lab[(R > 0) & (cols < 160)] = eb.CLASS_ID['medial']
    lab[(R > 0) & (cols >= 160)] = eb.CLASS_ID['lateral']
    ids, bb, _ = eb.contour_deviation(lab, S)
    med = {c: np.median(bb[ids == eb.CLASS_ID[c]]) for c in ('medial', 'lateral')}
    assert abs(med['medial'] - 2.0) < 0.25 and abs(med['lateral'] + 1.0) < 0.25, med
    # the correction back, with an offset field built from the classes on the mask's own edge
    ids_S = edge_ids(S, eb.CLASS_ID['medial'], eb.CLASS_ID['lateral'])
    off = eb.offset_field(S, ids_S, {eb.CLASS_ID['medial']: 2.0, eb.CLASS_ID['lateral']: -1.0})
    back = eb.correct_mask(S, off)
    inter, union = ((back > 0) & (R > 0)).sum(), ((back > 0) | (R > 0)).sum()
    assert inter / union > 0.98, inter / union


def test_nearer_face_wins_the_label():
    cam = Camera(np.array([[1000.0, 0, 100.0], [0, 1000.0, 100.0], [0, 0, 1]]), np.zeros(5), np.eye(3), np.zeros(3), (200, 200))
    def square(z, half):
        return np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], float)
    V = np.vstack([square(1000.0, 30.0), square(500.0, 12.0)])
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    cls = np.array([eb.CLASS_ID['heel']] * 2 + [eb.CLASS_ID['toe']] * 2, np.uint8)
    roi = (0, 0, 200, 200)
    lab = eb.render_labels(V, F, cls, cam, roi, scale=2)
    assert lab[200, 200] == eb.CLASS_ID['toe']                          # centre: the near square (|x| <= 24 px) covers the far one
    assert lab[200, 255] == eb.CLASS_ID['heel']                         # 55 working px from the centre: inside the far square (60), outside the near one (48)
    assert lab[5, 5] == 0


def test_face_classes_follow_the_rules():
    ax, pt, FL = np.array([1.0, 0.0]), np.array([0.0, 0.0, 0.0]), 100.0
    def face(x, y, z):
        return [[x, y, z], [x + 0.1, y, z], [x, y + 0.1, z]]
    pts = {'heel': (5, 5, 20), 'toe': (95, 0, 10), 'medial': (50, 20, 20), 'lateral': (50, -20, 20), 'dorsal': (50, 0, 70), 'contact': (50, 0, 2), 'cut': (50, 0, 97), 'achilles': (5, 0, 70), 'above': (50, 0, 130)}
    V = np.array([p for k in pts for p in face(*pts[k])], float)
    F = np.arange(len(V)).reshape(-1, 3)
    cls = eb.face_classes(V, F, ax, pt, FL, +1)
    got = dict(zip(pts, cls))
    for name in ('heel', 'toe', 'medial', 'lateral', 'dorsal', 'contact'):
        assert got[name] == eb.CLASS_ID[name], (name, got[name])
    assert got['cut'] == eb.CUT_ID and got['achilles'] == eb.CUT_ID and got['above'] == 0
    assert eb.face_classes(V, F, ax, pt, FL, -1)[list(pts).index('medial')] == eb.CLASS_ID['lateral']


# --- deployed classes: the chord of a contour ray inside the visual hull of the other views --------------------------------------------------------------------------------------------------------
SEMI, CENTRE = np.array([120.0, 45.0, 35.0]), np.array([0.0, 0.0, 35.0])
B4_FRAME = dict(axis=[1.0, 0.0], pternion=[-120.0, 0.0, 35.0], FL=240.0)


def look_at(el, az, dist=500.0, f=1500.0, size=(1200, 900)):
    el, az = np.radians(el), np.radians(az)
    target = np.array([0.0, 0.0, 30.0])
    cen = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    z = target - cen
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return Camera(np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]]), np.zeros(5), R, -R @ cen, size)


def ellipsoid(n=40):
    th, ph = np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing='ij')
    V = np.c_[(SEMI[0] * np.sin(T) * np.cos(P)).ravel(), (SEMI[1] * np.sin(T) * np.sin(P)).ravel(), (SEMI[2] * np.cos(T)).ravel()] + CENTRE
    idx = np.arange(len(V)).reshape(n, 2 * n)
    F = [[idx[i, j], idx[i, (j + 1) % (2 * n)], idx[i + 1, j]] for i in range(n - 1) for j in range(2 * n)]
    F += [[idx[i, (j + 1) % (2 * n)], idx[i + 1, (j + 1) % (2 * n)], idx[i + 1, j]] for i in range(n - 1) for j in range(2 * n)]
    return V, np.array(F)


def silhouette(V, F, cam):
    uv, _ = cam.project(V)
    m = np.zeros((cam.size[1], cam.size[0]), np.uint8)
    for t in np.round(uv[F] * 16).astype(np.int32):
        cv2.fillConvexPoly(m, t, 255, lineType=cv2.LINE_8, shift=4)
    return m


def synthetic_scene():
    V, F = ellipsoid()
    cams = [look_at(35, 20), look_at(45, 140), look_at(55, 260)]
    masks = [silhouette(V, F, c) for c in cams]
    return V, F, cams, masks, VisualHull(cams, [Silhouette(m) for m in masks])


def test_chord_midpoint_is_near_the_tangent_point_and_classes_mostly_agree():
    V, F, cams, masks, hull = synthetic_scene()
    for view in range(3):
        cs, _ = cv2.findContours(masks[view], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        uv = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)[::6]
        mid, length = eb.ray_chords(cams, hull, view, uv, CENTRE)
        ok = np.isfinite(mid[:, 0])
        assert ok.mean() > 0.99 and (length[ok] > 0).all()
        D, O = cams[view].rays(uv), cams[view].centre
        ts = np.arange(300.0, 700.0, 0.5)
        X = O[None, None] + ts[None, :, None] * D[:, None]
        tangent = X[np.arange(len(uv)), np.linalg.norm((X - CENTRE) / SEMI, axis=2).argmin(1)]        # closest approach of the ray to the ellipsoid
        assert np.nanmedian(np.linalg.norm(mid - tangent, axis=1)) < 12.0                             # three views: the chord is tens of mm long, its middle is within ~9 mm of the tangent point
        true = eb.classify(*eb.foot_frame(tangent, B4_FRAME['axis'], B4_FRAME['pternion'], B4_FRAME['FL'], 1))
        dep = np.zeros(len(uv), np.uint8)
        dep[ok] = eb.classify(*eb.foot_frame(mid[ok], B4_FRAME['axis'], B4_FRAME['pternion'], B4_FRAME['FL'], 1))
        _, agree = eb.confusion(true, dep)
        assert agree > 0.8, (view, agree)


def test_deployed_classes_enter_the_view_summary_and_the_confusion_matrix():
    V, F, cams, masks, hull = synthetic_scene()
    cls = eb.face_classes(V, F, B4_FRAME['axis'], B4_FRAME['pternion'], B4_FRAME['FL'], +1)
    clf = eb.deployed_classifier(cams, hull, 0, B4_FRAME, +1, CENTRE)
    r = eb.edge_bias_view(V, F, cls, cams[0], masks[0], classifier=clf)
    d = r['deploy']
    assert set(d['summary']) <= set(eb.CLASSES) and len(d['ids']) == len(d['b']) == len(d['scan_ids']) == len(d['chord_mm'])
    assert d['n_no_chord'] <= 0.01 * d['n_boundary']                                                  # every contour ray of a consistent set of masks cuts a chord
    M, agree = eb.confusion(d['scan_ids'], d['ids'])
    assert agree > 0.8 and M.sum() == len(d['ids'])
    assert abs(np.median(d['b'])) / eb.SCALE * r['mm_per_px'] < 0.6                                   # mask = the scan silhouette itself: b is the drawing noise of the binary mask, whatever the class
    # the scan classes of the same view are unchanged by the classifier
    r0 = eb.edge_bias_view(V, F, cls, cams[0], masks[0])
    assert np.array_equal(r0['ids'], r['ids']) and r0['summary'] == r['summary']


def test_scalar_bias_leaves_out_the_contact_shadow_and_sigma_has_its_two_parts():
    rng = np.random.default_rng(3)
    true = {'heel': 0.3, 'toe': 1.5, 'medial': 0.5, 'lateral': 0.4, 'dorsal': 0.0, 'contact': 5.0}               # contact shadow far from the rest: must not move the scalar
    view_offset = np.array([-0.6, -0.3, 0.0, 0.3, 0.6, 0.9])                                                       # whole-mask offset of each view
    units = []
    for k in range(6):
        ids = np.repeat([eb.CLASS_ID[c] for c in eb.CLASSES], 400).astype(np.uint8)
        b = np.array([true[eb.CLASSES[i - 1]] for i in ids]) + view_offset[k] + rng.normal(0, 0.2, len(ids))
        dep = ids.copy()
        dep[rng.random(len(ids)) < 0.2] = eb.CLASS_ID['dorsal']                                                    # a fifth of the pixels get a wrong deployed class
        units.append(dict(ids=ids, dep_ids=dep, b=b * eb.SCALE, mm_per_px=1.0))                                     # b in working px: mm = b / SCALE * mm_per_px
    b, n = eb.scalar_bias(units)
    expected = np.median(np.concatenate([(u['b'] / eb.SCALE)[u['ids'] != eb.CLASS_ID['contact']] for u in units]))
    assert np.isclose(b, expected) and n == 6 * 5 * 400 and 0.3 < b < 0.9
    with_contact, _ = eb.scalar_bias(units, exclude=())
    assert with_contact > b + 0.05                                                                                  # leaving the shadow in moves even the median
    s = eb.edge_sigma(units, units)
    assert abs(s['sd_view_mm'] - view_offset.std(ddof=1)) < 0.12                                                    # offsets of the views, seen through the class mixture
    assert abs(s['sd_class_scan_mm'] - np.std([0.3, 1.5, 0.5, 0.4, 0.0], ddof=1)) < 0.25                            # view offsets average out in the pooled class medians
    assert 'contact' not in s['class_medians_scan_mm'] and 'contact' not in s['class_medians_deploy_mm']
    assert s['sd_class_deploy_mm'] != s['sd_class_scan_mm']                                                         # wrong deployed classes change the class medians
    assert np.isclose(s['sigma_edge_mm'], np.hypot(s['sd_view_mm'], s['sd_class_deploy_mm']))
    assert np.isclose(s['sigma_edge_scan_classes_mm'], np.hypot(s['sd_view_mm'], s['sd_class_scan_mm']))
    assert s['p_tail_all'] > s['p_tail_non_contact']                                                                # the shadow is 5 mm out: in the tail of all pixels only (diagnostic)


def test_scalar_offset_in_pixels_moves_the_mask_edge_by_b():
    cam = Camera(np.array([[1000.0, 0, 160.0], [0, 1000.0, 120.0], [0, 0, 1]]), np.zeros(5), np.eye(3), np.zeros(3), (320, 240))
    assert np.isclose(eb.px_per_mm(cam, [0.0, 0.0, 500.0]), 2.0)                                              # 1000 px focal at 500 mm: 2 px per mm
    R = disc(60.0)
    back = eb.correct_mask(disc(62.0), 1.0 * eb.px_per_mm(cam, [0.0, 0.0, 500.0]))                              # the mask 1 mm (2 px) fat is moved in by 1 mm
    inter, union = ((back > 0) & (R > 0)).sum(), ((back > 0) | (R > 0)).sum()
    assert inter / union > 0.99


def test_edge_contact_endpoints_list_endpoints_on_the_shadow():
    lm = dict(pternion=[0.0, 0.0, 25.0], acropodion=[250.0, 0.0, 3.5], toe2=[240.0, 10.0, 12.0], M1=[100.0, 40.0, 18.0], M5=[110.0, -60.0, 4.0])
    ec = eb.edge_contact_endpoints(lm)
    assert ec['FL'] == ['acropodion'] and ec['FW'] == ['M5'] and ec['z']['pternion'] == 25.0           # z <= 4 mm counts
    ok = eb.edge_contact_endpoints(dict(lm, acropodion=[250.0, 0.0, 4.5], M5=[110.0, -60.0, None]))
    assert ok['FL'] == [] and ok['FW'] == [] and 'M5' not in ok['z']                                      # above the shadow, or undefined: not listed
    assert ec['source'] == dict(pternion='sphere', acropodion='sphere', M1='prior', M5='prior') and ec['z'] == ec['z_sphere']


def test_edge_contact_endpoint_reads_the_hull_end_point_when_the_radius_sits_on_its_bound():
    lm = dict(pternion=[0.0, 0.0, 25.0], acropodion=[250.0, 0.0, 2.0], M1=[100.0, 40.0, 12.6], M5=[110.0, -60.0, 8.2])      # toe sphere centre pulled down to 2 mm by the fit
    apex = dict(heel=[-10.0, 0.0, 30.0], toe=[262.0, 0.0, 9.0])                                                            # the hull's own frontmost point is at 9 mm
    normal = eb.edge_contact_endpoints(lm, ['axis_unstable'], apex)                                                         # other flags do not change the reading
    assert normal['FL'] == ['acropodion'] and normal['z']['acropodion'] == 2.0 and normal['source']['acropodion'] == 'sphere'
    bound = eb.edge_contact_endpoints(lm, ['toe_radius_at_bound'], apex)                                                    # radius at its bound: hull end point height, 9 mm, no trigger
    assert bound['FL'] == [] and bound['z']['acropodion'] == 9.0 and bound['source']['acropodion'] == 'hull' and bound['z_sphere']['acropodion'] == 2.0
    assert bound['source']['pternion'] == 'sphere' and bound['z']['pternion'] == 25.0                                       # the heel end keeps its own reading
    low = eb.edge_contact_endpoints(lm, ['toe_radius_at_bound'], dict(apex, toe=[262.0, 0.0, 3.0]))                         # the hull end point itself on the shadow: fires
    assert low['FL'] == ['acropodion'] and low['source']['acropodion'] == 'hull'
    heel = eb.edge_contact_endpoints(dict(lm, pternion=[0.0, 0.0, 1.0]), ['heel_radius_at_bound'], apex)                     # heel: rearmost point of the hull at 30 mm
    assert heel['FL'] == ['acropodion'] and heel['z']['pternion'] == 30.0 and heel['source']['pternion'] == 'hull'
    no_apex = eb.edge_contact_endpoints(lm, ['toe_radius_at_bound'])                                                        # no hull end point given: falls back to the centre height
    assert no_apex['FL'] == ['acropodion'] and no_apex['source']['acropodion'] == 'sphere'
    assert bound['FW'] == [] and bound['source']['M1'] == 'prior'                                                           # the widest points sit at the prior heights (12.6, 8.2 mm): FW never fires


def test_mask_sigma_draws_are_gaussian_per_view_and_the_default_draw_is_unchanged():
    from direct_measure.uncertainty import McConfig, draw_inputs
    cams = [look_at(35, 20), look_at(45, 140), look_at(55, 260)]
    contours = [np.zeros((4, 2)) for _ in cams]
    normals = [np.ones((4, 2)) / np.sqrt(2) for _ in cams]
    _, _, sh = draw_inputs(cams, None, contours, normals, McConfig(seed=5), np.random.default_rng(5), parts=('mask',))
    assert np.allclose(sh, np.random.default_rng(5).uniform(-1.0, 1.0, 3))                              # no mask_sigma_px: the uniform threshold shift as before
    _, _, sg = draw_inputs(cams, None, contours, normals, McConfig(seed=5, mask_sigma_px=0.7), np.random.default_rng(5), parts=('mask',))
    assert np.allclose(sg, 0.7 * np.random.default_rng(5).normal(size=3))
    _, _, s0 = draw_inputs(cams, None, contours, normals, McConfig(mask_sigma_px=0.7), np.random.default_rng(5), parts=('contour',))
    assert np.all(s0 == 0)                                                                              # the mask part is off for other parts
