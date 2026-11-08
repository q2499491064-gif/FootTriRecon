"""Helpers of the v3 part A toe-end experiment (A4b, A4c T1) and of the W2 widest-point-height models: front profile, tip radius, longest-toe segmentation, flip of the summary signs, peak refinement.
Synthetic inputs only (no scan, photograph or per-person value)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import v3a_pass2 as P2  # noqa: E402
import v3a_toe_analyze as TA  # noqa: E402
import v3a_w2_analyze as W2  # noqa: E402
from direct_measure import heel_support as HS  # noqa: E402


def test_front_profile_takes_the_foremost_point_per_lateral_bin():
    rng = np.random.default_rng(0)
    y = rng.uniform(-30, 30, 4000)
    x = -5.0 + y ** 2 / (2 * 9.0) + rng.uniform(0, 6.0, y.size)          # a parabolic front (radius 9 mm) with material behind it
    fp = np.array(P2.front_profile(np.c_[x, y, np.zeros_like(x)]))
    ys = P2.PROFILE_Y
    ok = np.isfinite(fp)
    assert ok[np.abs(ys) <= 25].all()
    expect = -5.0 + ys ** 2 / 18.0
    sel = np.abs(ys) <= 25
    slack = 0.5 * np.abs(ys) / 9.0 + 0.4                                 # the front rises by |y| / R across the half bin width, plus the sampling gap
    assert (np.abs(fp - expect)[sel] <= slack[sel]).all()


def test_tip_radius_recovers_a_parabolic_tip():
    for radius in (5.0, 8.0, 14.0):
        y = np.arange(-40.0, 40.0 + 1e-9, 1.0)
        fp = -3.0 + y ** 2 / (2 * radius)
        r = TA.tip_radius(dict(front_profile=fp.tolist(), front_profile_y=y.tolist()))
        assert abs(r - radius) < 0.1


def test_tip_radius_nan_when_flat_or_empty():
    y = np.arange(-40.0, 40.0 + 1e-9, 1.0)
    assert not np.isfinite(TA.tip_radius(dict(front_profile=np.zeros_like(y).tolist(), front_profile_y=y.tolist())))
    assert not np.isfinite(TA.tip_radius(dict(front_profile=[np.nan] * len(y), front_profile_y=y.tolist())))


def test_longest_toe_segment_stays_on_the_convex_tip():
    # outline running from the lateral side over the tip (x smallest) to the medial side: a circle of radius 8 at the front, straight flanks going back
    th = np.linspace(-np.pi / 2, np.pi / 2, 400)
    arc = np.c_[-8.0 * np.cos(th), 8.0 * np.sin(th)]
    lat = np.c_[np.full(119, 0.0), np.linspace(-60.0, -8.0, 119)]
    med = np.c_[np.full(119, 0.0), np.linspace(8.0, 60.0, 119)]
    xy = np.vstack([lat, arc, med])
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9]]
    lo, hi, i0, tip = TA.longest_toe_segment(xy)
    assert lo <= i0 <= hi
    assert abs(tip[0] - xy[:, 0].min()) < 0.8 and abs(tip[1]) < 2.0                  # the outline is smoothed over 3 mm (apex of a radius-8 arc moves by ~0.5 mm)
    ys = xy[lo:hi + 1, 1]
    assert ys.max() - ys.min() <= 2 * TA.SEG_MAX_LATERAL + 1.0


def test_flip_summary_changes_the_sign_of_bias_and_swaps_limits():
    S = dict(a=dict(bias=0.5, loa_lo=-1.0, loa_hi=2.0, bias_ci95=[0.1, 0.9], sd=0.8), b=dict(n=3))
    F = TA.flip_summary(S)
    assert F['a']['bias'] == -0.5 and F['a']['loa_lo'] == -2.0 and F['a']['loa_hi'] == 1.0
    assert F['a']['bias_ci95'] == [-0.9, -0.1] and F['a']['sd'] == 0.8


def test_person_key_groups_the_scans_of_one_person():
    assert TA.person_key('f3d0123A') == TA.person_key('f3d0123B') == '0123'
    assert TA.person_key('mv0007') == '0007'
    assert TA.person_key('001_fBW') != TA.person_key('002_fBW')


def test_w2_peak_refines_the_extreme_height():
    z = np.arange(0.0, 41.0, 2.0)
    f = -(z - 11.3) ** 2 + 50.0
    assert abs(W2.peak(z, f, +1) - 11.3) < 1e-6
    assert abs(W2.peak(z, -f, -1) - 11.3) < 1e-6
    f2 = np.r_[np.nan, f[1:]]
    assert abs(W2.peak(z, f2, +1) - 11.3) < 1e-6


def test_cap_points_toe_window():
    # the cap rule of the toe version (flipped axis, acropodion as origin): 40 mm behind it, at most 10 mm in front, z <= z_max
    rng = np.random.default_rng(1)
    V = rng.uniform([-120, -40, 0], [120, 40, 80], (6000, 3))
    pt = np.array([0.0, 0.0, 10.0])
    cap, mid = HS.cap_points(V, pt, np.array([1.0, 0.0]), 260.0, ahead_mm=40.0, z_max=30.0)
    assert len(cap) > 0
    assert cap[:, 0].max() <= 40.0 + 1e-9 and cap[:, 0].min() >= -10.0 - 1e-9
    assert cap[:, 2].max() <= 30.0 and cap[:, 2].min() >= -0.5
    assert abs(0.5 * (cap[:, 1].min() + cap[:, 1].max())) < 1e-9
