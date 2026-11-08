"""E2 helpers of the MVP evaluation (`scripts/run_mvp_e2_eval.py`): within-foot pooled SD."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from run_mvp_e2_eval import foot_of, pooled, sd_interval  # noqa: E402


def test_pooled_sd_weights_by_degrees_of_freedom_and_skips_single_group_feet():
    v = {'p1/leftfoot/a': 0.0, 'p1/leftfoot/b': 2.0, 'p1/leftfoot/c': 4.0, 'p2/rightfoot/a': 10.0, 'p2/rightfoot/b': 11.0, 'p3/leftfoot/a': 99.0}
    r = pooled(v, list(v))
    assert foot_of('p1/leftfoot/a') == 'p1/leftfoot'
    assert r['n_feet'] == 2 and r['df'] == 3 and r['n_groups'] == 5          # p3 has one group: not in the pool
    assert r['sd'] == np.sqrt((2 * 4.0 + 1 * 0.5) / 3)                       # sd 2.0 (n = 3), sd 0.7071 (n = 2)
    assert r['range_max'] == 4.0 and r['range_mean'] == 2.5


def test_empty_pool_and_interval():
    assert pooled({'p1/leftfoot/a': 1.0}, ['p1/leftfoot/a'])['df'] == 0
    lo, hi = sd_interval(2.0, 6)
    assert lo < 2.0 < hi and abs(lo - 1.29) < 0.02 and abs(hi - 4.41) < 0.05
