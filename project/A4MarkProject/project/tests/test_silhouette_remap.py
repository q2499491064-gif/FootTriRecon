"""The signed distance of a silhouette and the boundary it stands for: what a shift of k px (`Silhouette.eroded`, the hull margins) really does in 'legacy' mode (v1: pinned as a known defect), and that 'remap'
(v2) moves the boundary by k px.  The tests measure the boundary: the area where the signed distance is >= -m, against the analytic area of the shape moved by m (`scripts/sd_remap_check.py`)."""
import functools
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import sd_remap_check as chk  # noqa: E402
from direct_measure import edge_bias as eb  # noqa: E402
from direct_measure.contours import contour_from_mask  # noqa: E402
from direct_measure.hull import REMAP_F, REMAP_T, Silhouette, VisualHull, legacy_to_px, px_to_legacy  # noqa: E402
from test_direct_measure import look_at, render, synthetic_foot  # noqa: E402


def shapes():
    rng = np.random.default_rng(5)
    ph = lambda: (170.0 + rng.random(), 140.0 + rng.random())                                      # sub-pixel positions
    return [chk.disc(*ph(), 25), chk.disc(*ph(), 60), chk.rect(*ph(), 130.0, 70.0, 5.0), chk.rect(*ph(), 130.0, 70.0, 20.0), chk.rect(*ph(), 130.0, 70.0, 45.0), chk.ellipse(*ph(), 90.0, 40.0, 25.0)]


# ------------------------------------------------------------------------------------------------------------------------------------ the map and the conversion
def test_the_legacy_map_is_the_distance_transform_between_pixel_centres_and_stays_so():
    mask, _ = chk.disc(150.3, 120.6, 40)
    din = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dout = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sil = Silhouette(mask, pad=1000)                                                               # the crop is the whole image
    # to float32 rounding: single-threaded (cv2.setNumThreads(1), set by the scripts some tests import), OpenCV's precise transform can differ in the last bit
    # between two copies of the same mask (its SIMD path depends on the buffer alignment)
    assert sil.sd_mode == 'legacy' and np.allclose(sil.sd, (din - dout).astype(np.float32), rtol=0, atol=1e-4)
    assert sil.distance_px() is sil.sd                                                             # nothing converted in legacy mode
    ev = sil.eroded(1.5)
    assert np.array_equal(ev.sd, sil.sd - np.float32(1.5)) and np.allclose(sil.sd, (din - dout).astype(np.float32), rtol=0, atol=1e-4)
    with pytest.raises(ValueError, match='sd_mode'):
        Silhouette(mask, sd_mode='exact')


def test_the_legacy_shift_is_short_of_its_nominal_value_pinned_as_the_known_v1_defect():
    """A shift of k px of the legacy map moves the boundary by about k/2 up to 1 px and k - 0.4 beyond it (the 'known defect' of the v1 records): if this changes, v1 is no longer reproducible."""
    mask, shape = chk.disc(180.4, 150.7, 60)
    sil = Silhouette(mask)
    got = {m: chk.displacement(mask, shape, sil, -m) for m in (0.5, 1.0, 1.5, 2.0, 3.0)}
    assert got == pytest.approx({0.5: 0.25, 1.0: 0.57, 1.5: 1.10, 2.0: 1.60, 3.0: 2.64}, abs=0.04), got
    inner = chk.displacement(mask, shape, sil, 2.0)                                                # and inward: the same
    assert -inner == pytest.approx(1.60, abs=0.04)


def test_the_conversion_is_odd_monotone_continuous_and_has_slope_1_beyond_the_table():
    t = np.linspace(-20, 20, 4001)
    f = legacy_to_px(t)
    assert np.all(np.diff(f) > 0) and np.allclose(f, -legacy_to_px(-t)) and legacy_to_px(0.0) == 0.0
    assert np.allclose(legacy_to_px(REMAP_T), REMAP_F) and np.allclose(px_to_legacy(REMAP_F), REMAP_T)
    assert np.allclose(px_to_legacy(legacy_to_px(t)), t, atol=1e-9)
    beyond = np.array([13.0, 20.0, 50.0])
    assert np.allclose(np.diff(legacy_to_px(beyond)) / np.diff(beyond), 1.0)
    assert np.all(np.sign(f) == np.sign(t)) and np.isposinf(legacy_to_px(np.inf)) and np.isneginf(legacy_to_px(-np.inf))
    assert np.all(REMAP_T - REMAP_F >= 0.0) and (REMAP_T - REMAP_F).max() < 0.5                    # never ahead of the nominal shift, never more than half a pixel behind


# ------------------------------------------------------------------------------------------------------------------------------------ margin 0 is the same set
def test_at_margin_zero_remap_and_legacy_hold_the_same_points_bit_for_bit():
    rng = np.random.default_rng(1)
    for mask, _ in shapes():
        a, b = Silhouette(mask), Silhouette(mask, sd_mode='remap')
        assert np.allclose(a.sd, b.sd, rtol=0, atol=1e-4)                                          # the same map, only read differently (to float32 rounding, see above)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        on = np.concatenate([c.reshape(-1, 2) for c in cs]).astype(float)
        uv = np.repeat(on, 4, axis=0) + rng.uniform(-1.5, 1.5, (4 * len(on), 2))                  # the points that matter: the ones within 1.5 px of the boundary
        ds = a.signed_distance(uv)
        assert (np.abs(ds) < 1.0).sum() > 100 and (ds >= 0).any() and (ds < 0).any()
        assert np.array_equal(ds >= 0.0, b.signed_distance(uv) >= 0.0)
        assert np.array_equal(np.sign(ds), np.sign(b.signed_distance(uv)))
        edge = np.c_[np.nonzero(cv2.Canny(mask * 255, 50, 150))[::-1]].astype(float)             # on the pixel grid next to the boundary
        assert np.array_equal(a.signed_distance(edge) >= 0.0, b.signed_distance(edge) >= 0.0)
        out = np.array([[-0.6, 10.0], [10.0, 400.0], [1e3, 1e3]])                                  # outside the image: cut in both
        assert np.array_equal(a.signed_distance(out), b.signed_distance(out))


# ------------------------------------------------------------------------------------------------------------------------------------ the boundary moves by the shift
@pytest.mark.parametrize('mode', ['remap'])
def test_a_margin_or_a_shift_moves_the_boundary_by_that_many_pixels(mode):
    """Dilation and erosion by 0.5, 1, 2 and 3 px on discs of two radii, rectangles at 5, 20, 45 deg and an ellipse: error <= 0.1 px up to 2 px; at 3 px <= 0.1 for discs, the ellipse and rectangles at 20 and 45 deg,
    <= 0.15 for the rectangle 5 deg off the pixel axes.  (A straight pixel-aligned edge is the worst case of the pixel-centre transform: tested separately.)"""
    rows = chk.check(shapes(), offsets=(-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0))
    bad = [(r['kind'], r['par'], r['m'], round(r['remap'], 3)) for r in rows if abs(r['remap']) > (0.1 if abs(r['m']) <= 2 else 0.15)]
    assert not bad, bad
    assert all(abs(r['remap_eroded']) <= 0.1 for r in rows if 'remap_eroded' in r)                 # the `eroded` path and the margin path are the same boundary
    for m in (-3.0, 3.0):
        assert np.mean([abs(r['legacy']) for r in rows if r['m'] == m]) > 0.35                      # and legacy is not (the test would pass without the conversion otherwise)


def test_an_axis_aligned_straight_edge_is_the_worst_case_and_stays_inside_the_stated_bound():
    mask, shape = chk.rect(170.4, 140.6, 150.0, 60.0, 0.0)
    sil = Silhouette(mask, sd_mode='remap')
    errs = {m: chk.displacement(mask, shape, sil, -m) - m for m in (-2.0, -1.0, 1.0, 2.0, 3.0)}
    assert max(abs(errs[m]) for m in (-2.0, -1.0, 1.0, 2.0)) <= 0.1 and abs(errs[3.0]) <= 0.3, errs   # pixel-aligned edges: the legacy shortfall is 0.5 px at every shift above 1 px, the table is the mean over orientations


def test_shifts_add_up_and_a_shift_undone_by_the_same_margin_is_the_original_boundary():
    mask, shape = chk.rect(170.2, 140.9, 130.0, 70.0, 20.0)
    s = Silhouette(mask, sd_mode='remap')
    uv = np.c_[np.random.default_rng(2).uniform(60, 280, 20000), np.random.default_rng(3).uniform(60, 220, 20000)]
    one = s.eroded(1.0).eroded(0.5)
    both = s.eroded(1.5)
    assert np.allclose(one.signed_distance(uv), both.signed_distance(uv), atol=1e-9)
    assert np.allclose(one.signed_distance(uv), s.signed_distance(uv) - 1.5, atol=1e-9)
    back = s.eroded(1.0)
    assert np.array_equal(back.signed_distance(uv) >= -1.0, s.signed_distance(uv) >= 0.0)         # inside the shifted boundary with a margin of the shift = inside the original
    assert np.array_equal(s.sd, Silhouette(mask).sd) and s.shift == 0.0                            # the original is untouched
    assert chk.displacement(mask, shape, s.eroded(-2.0), 0.0) == pytest.approx(2.0, abs=0.1)
    field = np.full(mask.shape, 1.0, np.float32)                                                   # a constant field is the scalar
    assert np.allclose(s.eroded(field).signed_distance(uv), s.eroded(1.0).signed_distance(uv), atol=1e-6)


def test_a_field_shift_moves_the_boundary_by_the_value_where_it_runs():
    mask, shape = chk.disc(180.0, 150.0, 60)
    sil = Silhouette(mask, sd_mode='remap')
    field = np.zeros(mask.shape, np.float32)
    field[:, 180:] = -2.0                                                                          # the right half grows by 2 px, the left half stays
    moved = sil.eroded(field)
    th = np.radians(np.arange(-60, 61, 20))
    right = np.c_[180.0 + 60.0 * np.cos(th), 150.0 + 60.0 * np.sin(th)]
    inside_r = moved.signed_distance(right + 1.7 * np.c_[np.cos(th), np.sin(th)]) >= 0              # 1.7 px outside the old boundary: inside the new one
    out_r = moved.signed_distance(right + 2.4 * np.c_[np.cos(th), np.sin(th)]) < 0
    assert inside_r.all() and out_r.all()
    left = np.c_[180.0 - 60.0 * np.cos(th), 150.0 + 60.0 * np.sin(th)]
    assert (moved.signed_distance(left + 0.6 * np.c_[-np.cos(th), np.sin(th)]) < 0).all()           # the left half did not move


def test_distance_px_is_what_signed_distance_samples():
    mask, _ = chk.disc(180.0, 150.0, 40)
    s = Silhouette(mask, sd_mode='remap').eroded(0.7)
    px = s.distance_px()
    uv = np.c_[np.arange(150.0, 210.0), np.full(60, 150.0)]                                          # pixel centres: no interpolation
    assert np.allclose(px[150 - s.y0, 150 - s.x0:210 - s.x0], s.signed_distance(uv), atol=1e-4)
    assert np.allclose(px, legacy_to_px(s.sd) - np.float32(0.7), atol=1e-4) and s.sd.dtype == np.float32


# ------------------------------------------------------------------------------------------------------------------------------------ B4 on a synthetic foot
@functools.lru_cache(maxsize=None)
def scene():
    parts, FL, FW = synthetic_foot(False)
    target = np.array([-6.0, 140.0, 25.0])
    size, f = (960, 540), 1100.0                                                                    # about 2.3-2.6 px/mm: a mm of b is only 2-3 px
    cams = [look_at((40, 90, 440), target, size=size, f=f), look_at((-420, 60, 260), target, size=size, f=f), look_at((380, 100, 250), target, size=size, f=f)]
    masks = [render(parts, c) for c in cams]
    return cams, masks, [contour_from_mask(m) for m in masks]


@functools.lru_cache(maxsize=None)
def b4(b_mm, mode='scalar', sd_mode='legacy'):
    import run_b4_direct as R
    cams, masks, contours = scene()
    off = None if b_mm is None else eb.view_px(cams, b_mm)
    return R.run(cams, masks, [c.copy() for c in contours], 1, ['top', 'medial', 'lateral'], None, 2, 0, None, components=False, edge_offset_px=off, edge_mode=mode, sd_mode=sd_mode)


def test_the_b4_point_estimate_without_correction_is_bit_for_bit_the_same():
    base = {mode: b4(None, sd_mode=mode) for mode in ('legacy', 'remap')}
    for q in ('FL', 'FW'):
        assert base['legacy'][q]['raw_estimate'] == base['remap'][q]['raw_estimate']
    zero = b4(0.0, sd_mode='remap')
    assert zero['FL']['raw_estimate'] == base['legacy']['FL']['raw_estimate'] and zero['FW']['raw_estimate'] == base['legacy']['FW']['raw_estimate']
    assert 'sd_mode' not in base['legacy'] and base['remap']['sd_mode'] == 'remap'                # a legacy record stays as it was


def test_b_taken_off_the_masks_moves_fw_by_twice_b_in_remap_mode_and_short_of_it_in_legacy_mode():
    base = b4(None)
    fl0, fw0 = base['FL']['raw_estimate'], base['FW']['raw_estimate']
    dfw = {'remap': [b4(b, sd_mode='remap')['FW']['raw_estimate'] - fw0 for b in (1.0, -0.8)], 'legacy': [b4(1.0)['FW']['raw_estimate'] - fw0]}
    assert dfw['remap'][0] == pytest.approx(-2.0, abs=0.2) and dfw['remap'][1] == pytest.approx(1.6, abs=0.15), dfw        # FW follows 2 b (mm) with the silhouettes moved by b
    assert dfw['legacy'][0] > -1.95, dfw                                                                                     # legacy delivers 55 - 90 % of it
    ends = b4(-0.8, mode='ends', sd_mode='remap')
    assert abs(ends['FW']['raw_estimate'] - fw0) < 0.1 and ends['FL']['raw_estimate'] - fl0 > 1.0                          # ends only: the length moves, the width does not


def test_the_hull_margin_grows_in_proportion_to_the_margin_in_remap_mode_and_not_in_legacy_mode():
    """The extent along x of the visual hull of a synthetic foot, 3 views: the gain of a margin of 3 px is twice that of 1.5 px in remap mode (the same mm per px); in legacy mode 1.5 px gains 1.1 and 3 px gains 2.64."""
    cams, masks, contours = scene()
    X = np.array([[x, 140.0, 25.0] for x in np.arange(-120.0, 120.0, 0.02)])
    ext = {}
    for sd_mode in ('legacy', 'remap'):
        hull = VisualHull(cams, masks, sd_mode=sd_mode)
        for k in (0.0, 1.5, 3.0):
            ok = hull.inside(X, k)
            ext[sd_mode, k] = X[ok][:, 0].max() - X[ok][:, 0].min()
    gain = {(m, k): ext[m, k] - ext[m, 0.0] for m in ('legacy', 'remap') for k in (1.5, 3.0)}
    assert ext['legacy', 0.0] == ext['remap', 0.0]                                                  # margin 0: the same hull
    assert gain['remap', 3.0] / gain['remap', 1.5] == pytest.approx(2.0, abs=0.12), gain
    assert gain['legacy', 3.0] / gain['legacy', 1.5] > 2.2 and gain['remap', 1.5] > gain['legacy', 1.5] * 1.2, gain
