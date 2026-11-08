import cv2
import numpy as np

from direct_measure.edge_relocate import END_BLOCK_MM, END_BLOCK_TIERS_MM, end_block_weights, relocate_edge, shifted_start
from direct_measure.exact_edge import ExactEdge
from direct_measure.hull import Silhouette


def blurred_rect(edge_x, h=240, w=320, sigma=1.1, gamma=True, fg=0.05, bg=0.9, y0=60, y1=180):
    """Object (left of edge_x, linear light fg) on a bright background: the step convolved with a Gaussian PSF in linear light, then encoded with the sRGB curve."""
    x = np.arange(w, dtype=np.float64)
    from scipy.special import ndtr
    cover = ndtr((edge_x - x) / sigma)                                   # object share of the pixel (0..1), edge at edge_x (pixel centre coordinates)
    row = fg * cover + bg * (1 - cover)
    lin = np.tile(row, (h, 1))
    lin[:y0] = bg
    lin[y1:] = bg
    lin[:, :40] = bg
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055) if gamma else lin
    return np.clip(np.stack([enc] * 3, -1) * 255.0, 0, 255).astype(np.uint8)


def box_mask(x_left, x_right, h=240, w=320, y0=60, y1=180):
    m = np.zeros((h, w), bool)
    m[y0:y1, x_left:x_right + 1] = True
    return m


def test_exact_edge_straight_and_diagonal():
    m = np.zeros((100, 140), bool)
    m[:, :51] = True                                                      # boundary at x = 50.5
    e = ExactEdge(m)
    d = e.signed_distance(np.array([[50.5 + 2.0, 50.0], [50.5 - 3.0, 50.0], [50.5, 50.0]]))
    assert np.allclose(d, [-2.0, 3.0, 0.0], atol=1e-6)
    yy, xx = np.mgrid[:300, :300]
    m = (xx + yy) <= 300                                                  # boundary x + y = 300.5
    e = ExactEdge(m)
    p = np.array([[100.0, 200.0]]) + 2.0 * np.array([1.0, 1.0]) / np.sqrt(2)
    assert abs(e.signed_distance(p)[0] + (p.sum() - 300.5) / np.sqrt(2)) < 1e-4


def test_chain_distance_overreads_exact_does_not():
    m = np.zeros((100, 140), bool)
    m[:, :51] = True
    read = Silhouette(m, pad=60).signed_distance(np.array([[50.5 + 3.0, 50.0]]))[0]
    assert abs(read + 3.5) < 0.05                                          # distance + 0.5 px
    assert abs(ExactEdge(m).signed_distance(np.array([[53.5, 50.0]]))[0] + 3.0) < 1e-6


def right_edge_shift(r):
    """Shifts (pixels, + = outward) of the samples on the right edge of the test object (outward normal along +x, rows 80..160)."""
    p, n = r['points'], r['normals']
    sel = (n[:, 0] > 0.99) & (p[:, 1] > 80) & (p[:, 1] < 160)
    assert sel.sum() > 40
    return r['shift_px'][sel], p[sel, 0]


def test_relocate_finds_subpixel_edge_from_both_sides():
    edge = 200.3
    img = blurred_rect(edge)
    for start in (box_mask(40, 197), box_mask(40, 203), box_mask(40, 200)):
        r = relocate_edge(img, start, mm_per_px=0.25, half_band_mm=1.5, space='linear', prior_mm=None)
        assert r['ok']
        shift, x = right_edge_shift(r)
        assert abs(float(np.median(x + shift)) - edge) < 0.1, (start.sum(), float(np.median(x + shift)))      # the located edge (before rasterising), pixels
        s = ExactEdge(r['mask'])
        assert abs(s.signed_distance(np.array([[edge, 120.0]]))[0]) < 0.3                                       # the binary mask edge is within a third of a pixel


def test_position_prior_prefers_the_near_transition_and_shrinks_little():
    edge = 200.3
    img = blurred_rect(edge)
    start = box_mask(40, 197)                                              # 0.7 mm inside the edge (0.25 mm per pixel)
    free = relocate_edge(img, start, mm_per_px=0.25, half_band_mm=1.5, prior_mm=None)
    pri = relocate_edge(img, start, mm_per_px=0.25, half_band_mm=1.5, prior_mm=1.0)
    (sf, x), (sp, _) = right_edge_shift(free), right_edge_shift(pri)
    shrink = float(np.median(sf) - np.median(sp)) * 0.25                    # mm
    assert 0.0 <= shrink < 0.1 * 0.7 + 0.02                                 # about d * sigma_edge^2 / sigma_prior^2: under a tenth of the distance to the edge
    # two transitions (object | shadow | paper): the outer one is steeper; unweighted takes it, the prior takes the one at the start boundary
    from scipy.special import ndtr
    x = np.arange(320, dtype=np.float64)
    lin = 0.05 + (0.35 - 0.05) * ndtr((x - 200.0) / 1.1) + (0.9 - 0.35) * ndtr((x - 208.0) / 1.1)
    img2 = blurred_rect(200.0)
    enc = 1.055 * np.tile(lin, (240, 1)) ** (1 / 2.4) - 0.055
    enc[:60], enc[180:], enc[:, :40] = (1.055 * 0.9 ** (1 / 2.4) - 0.055,) * 3
    img2 = np.clip(np.stack([enc] * 3, -1) * 255.0, 0, 255).astype(np.uint8)
    f2 = relocate_edge(img2, box_mask(40, 200), mm_per_px=0.25, half_band_mm=2.5, prior_mm=None)
    p2 = relocate_edge(img2, box_mask(40, 200), mm_per_px=0.25, half_band_mm=2.5, prior_mm=0.5)
    assert np.median(right_edge_shift(f2)[0]) > 5.0                         # the steeper outer transition, 8 px out
    assert np.median(right_edge_shift(p2)[0]) < 1.5                         # the transition at the start boundary


def test_linear_space_removes_the_gamma_shift():
    edge = 200.3
    img = blurred_rect(edge, sigma=1.4)
    start = box_mask(40, 200)
    out = {}
    for space in ('linear', 'lab'):
        r = relocate_edge(img, start, mm_per_px=0.25, half_band_mm=1.5, space=space, prior_mm=None)
        shift, x = right_edge_shift(r)
        out[space] = float(np.median(x + shift))
    assert abs(out['linear'] - edge) < 0.1
    assert out['lab'] < edge - 0.5                                         # Lab places the edge toward the dark object, by about a pixel for this blur


def test_shifted_start_radius():
    m = box_mask(40, 200)
    assert shifted_start(m, 0.0, 0.25) is m
    assert shifted_start(m, 1.0, 0.25).sum() > m.sum() > shifted_start(m, -1.0, 0.25).sum()


# ---------------------------------------------------------------------------------------------------------------------------------- ends only (the block around the end points)
def test_end_block_weights_are_one_in_the_block_zero_far_away_and_smooth_between():
    w = end_block_weights([[100.0, 100.0], [300.0, 100.0]], mm_per_px=0.25, block_mm=20.0, taper_mm=3.0)      # 80 px blocks, taper 12 px
    pts = np.c_[np.arange(0.0, 400.0, 1.0), np.full(400, 100.0)]                                             # a line through both blocks
    v = w(pts, 1.0)
    assert v[100] > 0.99 and v[300] > 0.99 and v[200] < 0.01 and v[0] < 0.01 and v[399] < 0.01              # block centres 1, between and beyond 0
    assert np.abs(np.diff(v)).max() < 0.05                                                                    # no step where the outline enters or leaves a block
    assert (END_BLOCK_MM, END_BLOCK_TIERS_MM) == (120.0, (120.0, 60.0))                                       # the S1.2 specification, fixed beforehand


def test_end_block_to_the_ground_is_the_square_swept_along_the_vertical():
    c, mm = [[100.0, 100.0], [300.0, 100.0]], 0.25
    plain = end_block_weights(c, mm, block_mm=20.0, taper_mm=3.0)                                              # 80 px blocks: rows 60..140, columns 60..140 and 260..340
    down = end_block_weights(c, mm, block_mm=20.0, taper_mm=3.0, ground_px=[[100.0, 160.0], [300.0, 100.0]])  # the first block is swept 60 px down (rows 60..200), the second one has its ground point at its centre
    col = np.c_[np.full(300, 100.0), np.arange(0.0, 300.0)]                                                   # a vertical line through the first block
    a, b = plain(col, 1.0), down(col, 1.0)
    assert np.all(b >= a - 1e-12) and a[180] < 0.01 and b[170] > 0.99 and b[150] > 0.99 and b[230] < 0.05    # swept: the line is inside down to row 200 (taper 12 px), then 0
    assert np.allclose(a[20:50], b[20:50], atol=1e-6)                                                            # the top edge is where it was
    row = np.c_[np.arange(0.0, 400.0), np.full(400, 100.0)]                                                   # a horizontal line through both blocks: the width is unchanged
    assert np.array_equal(plain(row, 1.0), down(row, 1.0))
    same = end_block_weights(c, mm, block_mm=20.0, taper_mm=3.0, ground_px=c)                                  # ground point = end point: the square block, bit for bit
    assert np.array_equal(same(col, 1.0), a) and np.array_equal(same(row, 1.0), plain(row, 1.0))
    side = end_block_weights(c, mm, block_mm=20.0, taper_mm=3.0, ground_px=[[130.0, 100.0], [300.0, 100.0]])  # the vertical need not point down in the image: swept to the right here
    assert side(row, 1.0)[150] > 0.9 and plain(row, 1.0)[150] < 0.25 and side(row, 1.0)[200] < 0.05          # the block now reaches column 170 (columns 60..170), the square block stops at 140


def test_relocate_with_weights_moves_the_edge_in_the_block_only():
    edge = 200.3
    img = blurred_rect(edge)
    start = box_mask(40, 197)                                                                                 # 0.7 mm inside the edge
    full = relocate_edge(img, start, mm_per_px=0.25, half_band_mm=1.5, prior_mm=None)
    w = end_block_weights([[edge, 90.0]], 0.25, block_mm=12.0)                                                # rows 66..114
    part = relocate_edge(img, start, mm_per_px=0.25, half_band_mm=1.5, prior_mm=None, weights=w)
    assert part['ok'] and 'weights' not in full
    p, n = part['points'], part['normals']
    on_edge = (n[:, 0] > 0.99) & (p[:, 1] > 80) & (p[:, 1] < 160)
    sh_part, sh_full = part['shift_px'][on_edge], full['shift_px'][on_edge]
    rows = p[on_edge, 1]
    inside = np.abs(rows - 90.0) < 4
    far = rows > 150
    assert 0.9 * np.median(sh_full[inside]) < np.median(sh_part[inside]) <= np.median(sh_full[inside]) + 1e-9
    assert np.abs(sh_part[far]).max() < 0.1 * np.median(sh_full[inside])                                    # beyond the block and its taper: the starting boundary
    assert np.abs(np.diff(sh_part)).max() < 0.5                                                              # tapered
    far_cols = np.nonzero(part['mask'][150:160, :].any(0))[0].max()
    assert far_cols == np.nonzero(start[150:160, :].any(0))[0].max()                                         # the mask itself is the starting one there
    assert np.array_equal(part['mask'][:, :190], start[:, :190])
