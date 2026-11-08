"""Diagnostic of A2 from the true outline: sign conventions, the photo edge profile and the wrong-side start on a synthetic photo."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from a2_foot3d_scan_start import PROFILE_T_MM, convergence_gain, diagnose_view, edge_profile, position_mm, profile_numbers, summarise, summarise_profiles  # noqa: E402
from direct_measure.exact_edge import ExactEdge  # noqa: E402
from test_a2_foot3d_masks import camera, ellipse, photo  # noqa: E402

ENDS = np.array([[0.0, -150 * 0.8, 40.0], [0.0, 150 * 0.8, 40.0]])


def test_position_is_positive_outside_the_scan_outline():
    m = np.zeros((100, 140), bool)
    m[:, :51] = True                                       # boundary at x = 50.5
    e = ExactEdge(m)
    assert position_mm(e, np.array([[53.5, 50.0], [48.5, 50.0]]), 0.8) == pytest.approx([2.4, -1.6], abs=1e-6)


def test_profile_numbers_of_a_known_ramp():
    t = PROFILE_T_MM
    s = np.clip((t - 1.0) / 4.0 + 0.5, 0.0, 1.0)           # 0.5 at +1 mm, 0.1 at -0.6, 0.9 at +2.6: width 3.2 mm
    n = profile_numbers(t, s)
    assert n['t50'] == pytest.approx(1.0, abs=0.01) and n['width_10_90'] == pytest.approx(3.2, abs=0.01)


def synthetic_view(inset_px):
    img = photo(60.0, 150.0)                               # the true object (photo edge)
    scan = ellipse(60.0, 150.0) >= 0.5                     # the scan outline = the photo edge
    sam = ellipse(60.0 - inset_px, 150.0 - inset_px) >= 0.5
    return diagnose_view(img, sam, scan, camera(), ENDS, offset_mm=1.5)


def test_the_photo_edge_profile_crosses_half_at_the_scan_edge_when_scan_and_photo_agree():
    img = photo(60.0, 150.0)
    scan = ellipse(60.0, 150.0) >= 0.5
    sam = ellipse(58.0, 148.0) >= 0.5
    prof = edge_profile(img, sam, scan, 0.8, camera().project(ENDS)[0])
    n = profile_numbers(PROFILE_T_MM, np.array(prof['side']))
    assert abs(n['t50']) < 0.3 and 1.5 < n['width_10_90'] < 4.0


def test_from_the_true_outline_a2_stays_and_a_wrong_side_start_comes_back_on_a_sharp_photo():
    v = synthetic_view(2.0)
    scan = v['scan/prior1']
    assert abs(scan['result']['side']) < 0.35                                      # unbiased from the true outline
    assert v['scan_in/noprior']['start']['side'] < -1.2 and v['scan_in/noprior']['result']['side'] > v['scan_in/noprior']['start']['side'] + 0.8      # a start 1.5 mm inside comes back most of the way
    assert v['scan_out/noprior']['result']['side'] < v['scan_out/noprior']['start']['side'] - 0.8
    s = summarise({'a': v, 'b': v})
    gain = convergence_gain(s)
    assert gain['noprior']['side'] > 0.6                                          # sharp synthetic photo: the start is mostly forgotten
    assert s['scan/prior1']['result']['side']['n'] == 2 and s['scan/prior1']['result']['side']['sd'] == pytest.approx(0.0, abs=1e-9)
    v['sam/prior1']['start']['side']                                              # defined for the paired statistic
    p = summarise_profiles({'a': v, 'b': v})
    assert p['side']['per_view']['photo_minus_sam']['n'] == 2
