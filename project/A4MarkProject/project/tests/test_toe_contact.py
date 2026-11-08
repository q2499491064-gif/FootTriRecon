"""A2-TC (toe-tip contact band): synthetic edges with a known true outline.  A round "toe" (ellipse, 0.25 mm per pixel) of skin colour on paper, the contact shadow and the dark rim built from the
distance to the true outline, blurred in linear light and encoded like a photograph.  Cases of the analysis plan (section 6): (1) single transition, (2) skin - dark rim - shadow - paper with a known true edge,
(3) shadow with the red tint of a skin reflection, (4) a black board square within 3 mm; plus the bit-identity of M2, the block limit, the convex-hull condition, the dark-pixel floor and the capture guard."""
import cv2
import numpy as np

from direct_measure.edge_relocate import end_block_weights, relocate_edge
from direct_measure.geometry import Camera
from direct_measure.toe_contact import (BLACK_MARGIN_PX, CAPTURE_SHARE, DOUBLE_MM, black_mask, black_squares_mm, chroma_feature, relocate_band)

MM = 0.25                                                             # mm per pixel
H, W = 560, 640
CX, CY, A, B = 300, 280, 200, 130                                     # the round toe: ellipse semi-axes in pixels; the tip is at (CX + A, CY)
TIP = np.array([CX + A, CY], float)
HEEL = np.array([CX - A, CY], float)
SKIN = np.array([0.22, 0.30, 0.50])                                   # linear RGB, BGR order
PAPER = np.array([0.85, 0.88, 0.90])


def true_mask():
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (CX, CY), (A, B), 0, 0, 360, 1, -1)
    return m > 0


def signed_mm(true):
    """distance of every pixel centre to the true outline, + outside, mm."""
    din = cv2.distanceTransform(true.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~true).astype(np.uint8), cv2.DIST_L2, 5)
    return np.where(true, -(din - 0.5), dout - 0.5) * MM


def encode(lin):
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 1e-9, None) ** (1 / 2.4) - 0.055)
    return np.clip(enc * 255.0 + 0.5, 0, 255).astype(np.uint8)


def layered(d, layers):
    lin = np.zeros(d.shape + (3,), np.float32)
    lin[:] = layers[-1][1]
    for outer, col in reversed(layers[:-1]):
        lin[d <= outer] = col
    return lin


def render(layers, sigma=1.0, x0=None):
    """layers: list of (outer_distance_mm, colour) from the inside out: a pixel at distance d from the true outline (+ outside) takes the colour of the first layer whose outer distance exceeds d; the last colour fills the rest.
    x0: the layers (shadow) exist only from this column on (the contact shadow of the toe tip); left of it the skin meets the paper directly, as along the rest of a foot."""
    d = signed_mm(true_mask())
    lin = layered(d, layers)
    if x0 is not None:
        plain = layered(d, [(0.0, layers[0][1]), (1e9, PAPER)])
        lin = np.where((np.arange(W)[None, :] >= x0)[..., None], lin, plain)
    return encode(cv2.GaussianBlur(lin.astype(np.float32), (0, 0), sigma))


def start_mask(inset_mm):
    return signed_mm(true_mask()) <= -inset_mm


def shadowed(tint=0.0, rim=True, shadow_mm=2.0, shadow_gain=0.40):
    """skin - (dark rim of skin chroma, 1.5 mm) - contact shadow (neutral, or tinted by the reflection of the skin) - paper; the true outline is where the skin ends."""
    shadow = (1 - tint) * PAPER * shadow_gain + tint * SKIN * (shadow_gain * 0.88 / 0.34)
    layers = [(-1.5 if rim else 0.0, SKIN)]
    if rim:
        layers.append((0.0, SKIN * 0.5))
    layers += [(shadow_mm, shadow), (1e9, PAPER)]
    return render(layers, x0=CX + A - 70)


def weights():
    return end_block_weights(np.array([HEEL, TIP]), MM, 60.0), end_block_weights(TIP[None], MM, 60.0)


def tip_offset_mm(mask, true=None, half_rows=12):
    """mean outward offset (mm) of the mask boundary against the true outline at the tip, from the areas of the symmetric difference in a window around the tip."""
    true = true_mask() if true is None else true
    win = np.zeros_like(true)
    win[CY - half_rows:CY + half_rows + 1, CX + A - 40:] = True
    out = (mask & ~true & win).sum()
    inn = (true & ~mask & win).sum()
    return float((out - inn) / (2 * half_rows + 1) * MM)


def run(img, start, black=None, **kw):
    w_end, w_toe = weights()
    return relocate_band(img, start, MM, weights=w_end, toe_weights=w_toe, black=black, **kw)


def test_m2_bit_identical_and_n1_equals_m2():
    img, st = shadowed(), start_mask(1.2)
    r = run(img, st)
    assert r['ok']
    w_end, _ = weights()
    m2 = relocate_edge(img, st, MM, weights=w_end)
    assert np.array_equal(r['masks']['m2'], m2['mask'])
    assert np.array_equal(r['masks']['n1'], m2['mask'])


def test_case1_single_transition_is_left_alone():
    """skin directly on bright paper: the A2 edge is right and the outside is not dark: no band, tc is M2 bit for bit"""
    img = render([(0.0, SKIN), (1e9, PAPER)])
    st = start_mask(1.0)
    r = run(img, st)
    assert r['ok'] and r['stats']['n_band'] == 0 and 'toe_band_empty' in r['flags']
    assert np.array_equal(r['masks']['tc'], r['masks']['m2'])
    assert abs(tip_offset_mm(r['masks']['m2'])) < 0.3                                  # and A2 itself finds the edge


def test_case2_shadow_with_dark_rim_known_edge():
    """skin - dark rim - shadow - paper: A2 without the prior takes the outer edge of the shadow, tc the true edge"""
    img = shadowed(rim=True)
    st = start_mask(0.3)                                                                 # the start is near the edge: the +-3 mm window of A2 reaches the outer edge of the 2.0 mm shadow
    r = run(img, st)
    assert r['ok'] and r['stats']['n_band'] > 100
    assert abs(tip_offset_mm(r['masks']['tc'])) < 0.4
    assert tip_offset_mm(r['masks']['n0']) > 1.5                                         # the shadow edge read as the foot edge: fat
    assert r['stats']['double_share'] > 0.5
    assert r['stats']['census']['double_or_dark'] > 0.5
    assert 'toe_band_shadow_capture' not in r['flags']
    assert r['stats']['tc_minus_m2_mm']['n'] > 100


def test_case2b_no_rim_a2_stalls_tc_finds_the_edge():
    """skin - shadow - paper: on the A2 axis the skin - shadow step is below the weak-peak limit while the paper step is outside the prior: A2 stays near the start, tc finds the true edge"""
    img = shadowed(rim=False)
    st = start_mask(1.5)
    r = run(img, st)
    assert r['ok']
    assert tip_offset_mm(r['masks']['m2']) < -0.6                                       # M2 stays inside
    assert abs(tip_offset_mm(r['masks']['tc'])) < 0.4
    assert tip_offset_mm(r['masks']['tc']) > tip_offset_mm(r['masks']['m2']) + 0.5


def test_case3_red_tinted_shadow_is_not_pushed_outward():
    """the shadow carries a red tint of the skin: its chroma angle is smaller than the skin's but not zero; the true edge is still the steepest fall of the angle, tc does not run to the outer edge"""
    img = shadowed(tint=0.35)
    st = start_mask(1.2)
    r = run(img, st)
    assert r['ok'] and r['stats']['n_band'] > 100
    off = tip_offset_mm(r['masks']['tc'])
    assert -0.4 < off < 0.5
    assert 'toe_band_shadow_capture' not in r['flags']


def test_capture_guard_reverts_the_band():
    """a strongly tinted shadow and no position prior: the steepest fall of the angle is the outer edge, tc follows n0 (captured) and the guard hands the band back to M2"""
    img = shadowed(tint=0.9)
    st = start_mask(0.3)
    free = run(img, st, prior_mm=0, guard=False)
    assert tip_offset_mm(free['masks']['tc']) > 1.5                                      # without the guard tc is captured by the shadow
    r = run(img, st, prior_mm=0)
    assert 'toe_band_shadow_capture' in r['flags'] and r['stats']['double_captured_share'] > CAPTURE_SHARE
    assert np.array_equal(r['masks']['tc'], r['masks']['m2'])
    assert tip_offset_mm(r['masks']['n0']) > 1.5                                         # n0 keeps its reading (diagnostic only)


def test_case4_black_square_within_3mm_excludes_samples():
    img = shadowed(rim=False)
    lin = img.copy()
    sq = np.zeros((H, W), bool)
    sq[CY - 80:CY - 10, CX + A - 30:CX + A + 40] = True                                  # upper half of the tip: a black square starting ~2 mm outside the edge region
    d = signed_mm(true_mask())
    sq &= d > 1.5
    lin[sq] = 4                                                                          # black ink
    st = start_mask(1.5)
    clean = run(img, st)
    r = run(lin, st, black=cv2.dilate(sq.astype(np.uint8), np.ones((2 * BLACK_MARGIN_PX + 1,) * 2, np.uint8)) > 0)
    assert r['stats']['n_touch_black'] > 20 and r['stats']['toe_band_marker_near'] > 20
    assert r['stats']['n_band'] < clean['stats']['n_band']
    # at the square the mask is M2; in the part of the tip that the square covers tc moves much less than without the square, away from it as much
    diff, dclean = r['masks']['tc'] ^ r['masks']['m2'], clean['masks']['tc'] ^ clean['masks']['m2']
    assert not (diff & (cv2.erode(sq.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).any()
    cover = np.zeros((H, W), bool)
    cover[CY - 80:CY - 10, CX + A - 40:] = True
    assert dclean[cover].sum() > 40 and diff[cover].sum() < 0.35 * dclean[cover].sum()
    rest = np.zeros((H, W), bool)
    rest[CY + 10:, CX + A - 40:] = True
    assert diff[rest].sum() > 0.7 * dclean[rest].sum()


def test_outside_the_toe_block_the_mask_is_m2():
    img = shadowed(rim=False)
    st = start_mask(1.5)
    r = run(img, st)
    far = np.zeros((H, W), bool)
    far[:, :CX + A - 130 // 1] = True                                                    # more than ~32 mm from the tip
    assert not (r['masks']['tc'] ^ r['masks']['m2'])[far].any()
    assert (r['masks']['tc'] ^ r['masks']['m2']).sum() > 100                              # and something changed inside


def test_convex_hull_condition_leaves_the_cleft_out():
    """a notch in the outline (toe cleft) filled with shadow is not a contact band: its samples are not in the band"""
    img = shadowed()
    st = start_mask(1.2)
    tm = true_mask().copy()
    notch = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(notch, np.array([[CX + A - 70, CY - 4], [CX + A + 5, CY - 4], [CX + A + 5, CY + 40], [CX + A - 70, CY + 40]], np.int32), 1)
    st2 = st & ~(cv2.dilate(notch, np.ones((9, 9), np.uint8)) > 0)
    r = run(img, st2)
    p = r['points']
    in_notch = (p[:, 1] > CY - 2) & (p[:, 1] < CY + 38) & (p[:, 0] > CX + A - 80) & (p[:, 0] < CX + A - 60)
    assert r['ok'] and in_notch.sum() > 5
    assert not r['band_samples'][in_notch].any()


def test_black_object_in_shadow_is_left_alone():
    """a black object: the chroma angle of dark pixels is unreliable (gradient 0 below 0.1 |c_P|), tc has no peak and keeps the A2 edge"""
    black = np.array([0.012, 0.012, 0.012])
    shadow = PAPER * 0.4
    img = render([(0.0, black), (2.0, shadow), (1e9, PAPER)], x0=CX + A - 70)
    st = start_mask(1.2)
    r = run(img, st)
    assert r['ok'] and 'toe_band_no_chroma_contrast' in r['flags']
    assert np.array_equal(r['masks']['tc'], r['masks']['m2'])


def test_chroma_feature_is_brightness_invariant():
    bg = np.array([0.85, 0.88, 0.90])
    fg = np.array([0.22, 0.30, 0.50])
    v = np.stack([bg, 0.4 * bg, fg, 0.5 * fg])
    s, nv, c = chroma_feature(v, fg, bg)
    assert np.allclose(s[:2], 1.0, atol=1e-9) and np.allclose(s[2:], 0.0, atol=1e-9) and c > 0.1
    s2, _, _ = chroma_feature(v, fg, bg, 'rg')
    assert np.allclose(s2[:2], 1.0, atol=1e-9) and np.allclose(s2[2:], 0.0, atol=1e-9)


def test_black_squares_project_and_do_not_cover_the_paper_centre():
    polys = black_squares_mm()
    assert len(polys) == 36 and all(p.shape == (4, 2) for p in polys)
    K = np.array([[1000.0, 0, 540], [0, 1000.0, 960], [0, 0, 1]])
    R = np.diag([1.0, -1.0, -1.0])                                                       # looking down on the paper, x right, world y up the image
    centre = np.array([105.0, 148.5, 400.0])                                             # above the page centre; the camera world is the page frame (as `camera_from_entry` returns it)
    cam = Camera(K, np.zeros(5), R, -R @ centre, (1080, 1920))
    m = black_mask(cam, (1080, 1920))
    assert m.sum() > 1000
    assert not m[960 - 20:960 + 20, 540 - 20:540 + 20].any()
    u, v = 540 + (30 - 105) * 2.5, 960 - (30 - 148.5) * 2.5                              # the centre of the block at the page corner (30, 30): central chess square
    assert m[int(round(v)), int(round(u))]
    n = np.array([[30.0, 20.0, 0.0]])                                                    # centre of a marker (top slot of the block): black
    uv = cam.project(n)[0][0]
    assert m[int(round(uv[1])), int(round(uv[0]))]


def test_relocate_edge_dispatches_to_the_band():
    img = shadowed()
    st = start_mask(1.2)
    w_end, w_toe = weights()
    a = relocate_edge(img, st, MM, weights=w_end, band='toe_contact', model='shadow', toe_weights=w_toe)
    b = relocate_edge(img, st, MM, weights=w_end, band='toe_contact', model='plain', prior_mm=0, toe_weights=w_toe)
    c = relocate_edge(img, st, MM, weights=w_end, band='toe_contact', model='plain', toe_weights=w_toe)
    assert np.array_equal(a['mask'], a['masks']['tc']) and np.array_equal(b['mask'], a['masks']['n0']) and np.array_equal(c['mask'], a['masks']['m2'])
    assert DOUBLE_MM == 1.0
