"""W_rule (scripts/wp1/ghat_b4rule_width.py): the width of a scan section read at the B4 rows rho_med H', rho_lat H' and the girth method v4 files."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'wp1'))

from ghat_b4rule_width import row_run, w_rule_plane  # noqa: E402


def test_row_run_takes_the_run_that_holds_the_inside_point():
    sq = np.array([[(0, 0), (10, 0)], [(10, 0), (10, 10)], [(10, 10), (0, 10)], [(0, 10), (0, 0)],
                   [(20, 0), (30, 0)], [(30, 0), (30, 10)], [(30, 10), (20, 10)], [(20, 10), (20, 0)]], float)
    assert row_run(sq, 5.0, 4.0) == pytest.approx((0.0, 10.0))
    assert row_run(sq, 5.0, 25.0) == pytest.approx((20.0, 30.0))
    assert row_run(sq, 5.0, 14.0) == pytest.approx((0.0, 10.0))             # outside both: the nearest run
    assert np.isnan(row_run(sq, 15.0, 4.0)[0])                              # above the section


def _prism():
    """A prism along x with the trapezoid section y = +-(50 - z / 2), z in [0, 40] (the side faces only)."""
    s = [(-50.0, 0.0), (50.0, 0.0), (30.0, 40.0), (-30.0, 40.0)]
    V = np.array([(x, y, z) for x in (-50.0, 50.0) for y, z in s])
    F = []
    for i in range(4):
        j = (i + 1) % 4
        a, b, c, d = i, j, 4 + j, 4 + i
        F += [(a, b, c), (a, c, d)]
    return V, np.array(F)


def test_w_rule_reads_the_two_rows_of_the_priors():
    V, F = _prism()
    pl = dict(origin=[0.0, 0.0, 0.0], normal=[1.0, 0.0, 0.0])
    pri = dict(rho_med=dict(mean=0.5), rho_lat=dict(mean=0.25))
    r = w_rule_plane(V, F, pl, 1, 40.0, pri)
    assert r['h_med'] == pytest.approx(20.0) and r['h_lat'] == pytest.approx(10.0)
    assert r['W_rule'] == pytest.approx((50 - 10) + (50 - 5))                # medial extreme on the row z = 20, lateral extreme on the row z = 10
    r2 = w_rule_plane(V, F, pl, -1, 40.0, pri)                              # the medial side at smaller l: the same rows, mirrored extremes (symmetric prism: the same width)
    assert r2['W_rule'] == pytest.approx(85.0)


def test_girth_method_v4_files_are_consistent():
    from b4_export_girth_targets import COEF_V4, SIGMA_V4, sigma_v2, width_of
    assert width_of('v4') == 'robust' and width_of('v4', 'robust') == 'robust'
    with pytest.raises(ValueError):
        width_of('v4', 'raw')
    coef = json.load(open(COEF_V4, encoding='utf-8'))
    sig = json.load(open(SIGMA_V4, encoding='utf-8'))
    assert coef['girth_method'] == sig['girth_method'] == 'v4'
    for n in ('BG', 'IG_GB'):
        assert len(coef['planes'][n]['coef']) == 3 and coef['planes'][n]['w_prior']['clip_k'] == 3.0 and coef['planes'][n]['n'] == 100
        v = sig['planes'][n]
        assert abs(v['sigma_reg'] ** 2 - (v['sd'] ** 2 * (v['n'] - 1) / v['n'] + v['bias'] ** 2)) < 1e-6          # RMS with the bias
    assert set(sigma_v2(SIGMA_V4)[0]) == {'BG', 'IG_GB'}
