import numpy as np
import pytest

from shoe_cavity.foot_dev import synthetic_foot
from shoe_cavity.forefoot_rules import relief_bump
from shoe_cavity.wrap import SIDES, sample_foot


@pytest.fixture(scope="module")
def S():
    V, F = synthetic_foot()
    return sample_foot(V, F, float(V[:, 0].max()))


def test_bump_lives_on_one_side_around_the_station_and_peaks_at_the_amount(S):
    x_c = 0.70 * S.FL
    r = relief_bump(S, "medial", x_c, 14.0, 5.0, 40.0, 2.0)
    assert r.shape == (len(S),) and r.min() >= 0.0 and r.max() <= 2.0 + 1e-12
    on = r > 0
    assert on.any() and np.all(S.side[on] == SIDES.index("medial"))
    assert np.all(np.abs(S.X[on, 0] - x_c) < 14.0) and np.all((S.X[on, 2] > 5.0) & (S.X[on, 2] < 40.0))
    assert r.max() > 1.7  # a sample close to the centre of the window reaches almost the full amount
    assert relief_bump(S, "lateral", x_c, 14.0, 5.0, 40.0, 0.0).max() == 0.0


def test_bump_validates_its_arguments(S):
    with pytest.raises(ValueError):
        relief_bump(S, "inside", 100.0, 10.0, 0.0, 30.0, 1.0)
    with pytest.raises(ValueError):
        relief_bump(S, "medial", 100.0, 10.0, 0.0, 30.0, -1.0)
    with pytest.raises(ValueError):
        relief_bump(S, "medial", 100.0, 10.0, 30.0, 30.0, 1.0)
