"""Pure parts of the MVP-v2 girth offline evaluation (`scripts/mvp_girth_offline_eval.py`): kappa, the projection of C, the statistics."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import mvp_girth_offline_eval as M  # noqa: E402


def fake(cases=('0035', '0036', '0037')):
    sig = {'BG': dict(sd=6.0, k68=0.8, k95=2.0, n=100), 'IG_GB': dict(sd=7.0, k68=0.9, k95=2.1, n=100)}
    truth = {'0035': 270.0, '0036': 280.0, '0037': 290.0}
    recs = [dict(sid=s, truth={n: dict(rule=truth[s], orig=truth[s] - 5.0) for n in M.PLANES}, truth_own_zc={n: truth[s] for n in M.PLANES}) for s in cases]
    centre = {'0035': 272.0, '0036': 279.0, '0037': None}                                  # 0037 has no regression centre (no SAM record)
    mesh = {'0035': 250.0, '0036': 282.0, '0037': 310.0}
    est = {'B': {n: dict(centre) for n in M.PLANES}, 'A': {n: dict(mesh) for n in M.PLANES}}
    return recs, dict(est=est, sigma=sig), cases


def test_kappa_combines_sigma_reg_and_b_mv():
    sig = {'BG': dict(sd=6.0, k68=0.8, k95=2.0)}
    kap, sg = M.kappa(sig, 'BG')
    assert np.isclose(sg, np.hypot(6.0, M.B_MV['BG'])) and np.isclose(kap, 0.8 * sg)
    assert np.isclose(M.kappa(sig, 'BG', k=2.0, b_mv=3.0)[0], 2.0 * np.hypot(6.0, 3.0))


def test_projection_clips_into_interval_and_drops_where_there_is_no_centre():
    recs, built, cases = fake()
    out = M.sensitivity_c(recs, built, list(cases))
    # BG kappa = 0.8 * hypot(6, 0.1) = 4.80: 0035 -> 272 - 4.80 = 267.2 (mesh 250 lifted), 0036 -> 282 stays (within 279 + 4.8), 0037 stays 310 (no centre: constraint dropped)
    kap = out['k68（名义）']['BG']['kappa']
    e = np.array([272.0 - kap - 270.0, 282.0 - 280.0, 310.0 - 290.0])
    r = out['k68（名义）']['BG']
    assert np.isclose(r['bias'], e.mean()) and np.isclose(r['rmse'], np.sqrt(np.mean(e ** 2))) and r['n'] == 3


def test_stat_skips_missing_values_and_reports_them():
    s = M.stat({'a': 1.0, 'b': None, 'c': 3.0}, {'a': 0.0, 'b': 0.0, 'c': 1.0}, ['a', 'b', 'c'])
    assert s['n'] == 2 and s['missing'] == ['b'] and np.isclose(s['bias'], 1.5) and np.isclose(s['maxabs'], 2.0)
