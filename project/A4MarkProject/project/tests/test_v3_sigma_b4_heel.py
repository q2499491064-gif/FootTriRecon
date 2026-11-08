"""sigma_B4,heel: the recorder around `measure_direct`, the sums of squares, and the mvp_heel_pin/1 layout of the output; synthetic stand-ins, no scan or photograph."""
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import v3_sigma_b4_heel as S  # noqa: E402


def fake_measure(*a, **k):
    n = k.get('n', 0)
    return dict(FL=250.0 + n, landmarks=dict(pternion=[100.0 + n, 30.0, 5.0]), axis=[0.0, 2.0])


def test_recorder_passes_the_result_through_and_records_pternion_and_axis():
    rec = S.Recorder()
    with mock.patch.object(S, 'measure_direct', fake_measure):
        r = rec(n=3)
        rec(n=1)
    assert r['FL'] == 253.0
    assert np.allclose(rec.rows, [[253.0, 103.0, 30.0, 0.0, 2.0], [251.0, 101.0, 30.0, 0.0, 2.0]])


def test_failed_call_raises_and_is_not_recorded():
    rec = S.Recorder()
    with mock.patch.object(S, 'measure_direct', side_effect=RuntimeError('draw failed')):
        with pytest.raises(RuntimeError):
            rec()
    assert rec.rows == []


def test_sd_and_rss_skip_non_finite_values():
    assert S.sd([1.0, 2.0, 3.0, np.nan]) == pytest.approx(1.0)
    assert np.isnan(S.sd([1.0, 2.0]))
    assert S.rss([3.0, 4.0, np.nan]) == pytest.approx(5.0)
    assert np.isnan(S.rss([np.nan]))


def test_nonshared_set_is_the_one_of_sigma_fl():
    from direct_measure.calibration import sigma_components
    mp = {p: dict(FL=dict(sd=s)) for p, s in dict(focal=0.1, pose=0.2, plane=0.3, contour=0.6, mask=0.8, height=0.0).items()}
    comp = sigma_components(dict(mc_parts=mp), None, 'FL', 250.0)
    assert comp['nonshared']['rss'] == pytest.approx(S.rss([0.6, 0.8, 0.0]))
    assert set(S.NONSHARED) == {'contour', 'mask', 'height'}
