"""The `girth_estimates` block (measurement/girth_estimate.py): sigma terms and bias modes, planes left out, the correlations in the matrix of the uncertainty file, the B4 measuring planes, the bundled table."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from direct_measure.height import PlaneFrame, measure_heights  # noqa: E402
from direct_measure.hull import VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement import girth_estimate as ge  # noqa: E402
from test_direct_measure import make_scene  # noqa: E402

TABLE = {'provenance': 'dev_estimate', 'b_mv_mm': {'BG': 0.1, 'IG_GB': 2.7}, 'b_mv_sign': {'BG': 0.0, 'IG_GB': 1.0},
         'corr': {'BG,IG_GB': 0.4, 'BG,FL': 0.3, 'BG,FW': -0.25, 'IG_GB,FL': -0.1, 'IG_GB,FW': -0.2}, 'corr_note': 'test table'}
REG = {'BG': dict(a=5.0, b=2.0, c=1.0, sigma_reg=6.0, k68=0.84), 'IG_GB': dict(a=9.0, b=1.7, c=1.3, sigma_reg=7.0, k68=0.9)}
CASE = {'BG': dict(G_hat=265.0, W=105.0, H=50.0, ewz=1.0, Hp=50.0, cls='steep', height_flags=['height_steep_view']),
        'IG_GB': dict(G_hat=261.0, W=85.0, H=70.0, ewz=0.87, Hp=80.5, cls='regular', height_flags=[])}


def test_sigma_is_sigma_reg_with_the_hold_out_term_by_default():
    b = ge.build_block(CASE, REG, TABLE)
    assert b['BG']['value'] == 265.0 and b['IG_GB']['value'] == 261.0
    assert abs(b['BG']['std'] - math.hypot(6.0, 0.1)) < 1e-12 and abs(b['IG_GB']['std'] - math.hypot(7.0, 2.7)) < 1e-12
    assert b['BG']['bias'] == 0.0 and b['IG_GB']['bias'] == 0.0                              # the bias goes into sigma, not into `bias`
    assert b['BG']['source'] == b['IG_GB']['source'] == 'b4_regression' and b['includes_intrinsics'] is False
    assert b['IG_GB']['inputs'] == dict(W=85.0, H=70.0, H_prime=80.5, ewz=0.87) and b['IG_GB']['terms']['b_mv'] == 2.7
    assert b['IG_GB']['terms']['coefficients'] == [9.0, 1.7, 1.3] and b['BG']['uncertainty_class'] == 'steep' and b['BG']['flags'] == ['height_steep_view'] and 'flags' not in b['IG_GB']
    assert b['corr'] == TABLE['corr'] and b['spec_version'] == 'spec-v2.5' and b['provenance'] == 'dev_estimate'
    json.dumps(b, allow_nan=False)


def test_bias_modes():
    s = ge.build_block(CASE, REG, TABLE, bias_mode='bias')
    assert s['IG_GB']['std'] == 7.0 and s['IG_GB']['bias'] == 2.7                          # measured - true: G_hat is above the rule-corrected truth
    assert s['BG']['std'] == 6.0 and s['BG']['bias'] == 0.0
    n = ge.build_block(CASE, REG, TABLE, bias_mode='none')
    assert n['IG_GB']['std'] == 7.0 and n['IG_GB']['bias'] == 0.0 and n['bias_mode'] == 'none'
    with pytest.raises(ge.GirthEstimateError):
        ge.build_block(CASE, REG, TABLE, bias_mode='absorb')


def test_a_plane_without_g_hat_is_left_out_and_no_plane_means_no_block():
    one = dict(CASE, IG_GB=dict(G_hat=None, dropped='b4_mask_anomaly'))
    b = ge.build_block(one, REG, TABLE)
    assert 'BG' in b and 'IG_GB' not in b
    assert ge.build_block({'BG': dict(G_hat=None), 'IG_GB': dict(G_hat=float('nan'))}, REG, TABLE) is None
    assert ge.build_block({}, REG, TABLE) is None


def test_a_regression_without_sigma_is_an_error():
    with pytest.raises(ge.GirthEstimateError):
        ge.build_block(CASE, {'BG': {}, 'IG_GB': REG['IG_GB']}, TABLE)


def test_planes_of_b4_are_unreliable_with_the_axis_and_bounds_only_flags():
    assert ge.unreliable_planes(['uncalibrated', 'height_steep_view']) == [] and ge.unreliable_planes(None) == [] and ge.unreliable_planes([]) == []
    assert ge.unreliable_planes(['axis_unstable', 'heel_underconstrained', 'fw_underconstrained']) == ['axis_unstable', 'heel_underconstrained', 'fw_underconstrained']
    assert ge.unreliable_planes(['toe_underconstrained']) == ['toe_underconstrained']                                   # a stable axis does not help: FL is only an interval
    assert ge.unreliable_planes(['axis_unstable']) == ['axis_unstable']                                                  # the flag alone is enough
    # the quantity-level flags are the ones direct_measure.calibration.underconstrained writes
    from direct_measure.calibration import underconstrained
    est = {'qc': {'flags': ['axis_unstable', 'toe_radius_at_bound']}, 'FW_upper': 90.0, 'FW': 88.0}
    u = underconstrained(est)
    assert set(u['FL'] + u['FW']) | {'axis_unstable'} == set(ge.UNRELIABLE_PLANE_FLAGS)


def test_check_plane():
    ok = ge.check_plane('ball', dict(origin=[1, 2, 3], normal=[0, 1, 0]))
    assert ok == dict(origin=[1.0, 2.0, 3.0], normal=[0.0, 1.0, 0.0])
    for bad in (dict(origin=[1, 2], normal=[0, 1, 0]), dict(origin=[1, 2, 3], normal=[0, 2, 0]), dict(origin=[1, 2, float('nan')], normal=[0, 1, 0]), dict(origin=[1, 2, 3])):
        with pytest.raises(ge.GirthEstimateError):
            ge.check_plane('ball', bad)
    b = ge.build_block(CASE, REG, TABLE, planes={'ball': dict(origin=[0, 0, 0], normal=[1, 0, 0]), 'other': dict(origin=[0, 0, 0], normal=[1, 0, 0])})
    assert set(b['planes']) == {'ball'}                                                      # only the two planes of the contract


def test_corr_entries_go_into_the_matrix():
    quantities = ['FL', 'FW', 'BG', 'IG', 'IG_GB']
    base = np.full((5, 5), 0.5)
    np.fill_diagonal(base, 1.0)
    C, adj = ge.apply_corr(base, quantities, {'corr': TABLE['corr']})
    i = {q: k for k, q in enumerate(quantities)}
    assert not adj and C[i['BG'], i['IG_GB']] == C[i['IG_GB'], i['BG']] == 0.4 and C[i['FW'], i['BG']] == -0.25 and C[i['IG_GB'], i['FL']] == -0.1
    assert C[i['FL'], i['FW']] == 0.5 and C[i['IG'], i['BG']] == 0.5                         # the other pairs keep the contract's rho
    assert float(np.linalg.eigvalsh(C).min()) > 0
    # a quantity that is not in the file: its pairs are skipped
    C2, adj2 = ge.apply_corr(base[:3, :3], ['FL', 'FW', 'BG'], {'corr': TABLE['corr']})
    assert C2[0, 2] == 0.3 and C2[1, 2] == -0.25
    # no corr in the block: the matrix is returned as it was
    C4, adj4 = ge.apply_corr(base, quantities, {})
    assert not adj4 and np.array_equal(C4, base)


def test_a_result_that_is_not_psd_is_repaired_and_keeps_the_given_entries():
    quantities = ['FL', 'FW', 'BG', 'IG', 'IG_GB', 'IH', 'HW', 'BW', 'TH', 'BH']
    base = np.full((10, 10), 0.5)
    np.fill_diagonal(base, 1.0)
    block = {'corr': {'BG,IG_GB': 0.9, 'BG,FL': -0.6, 'BG,FW': -0.6, 'IG_GB,FL': -0.6, 'IG_GB,FW': -0.6}}          # BG and IG_GB together, both against FL and FW, with 0.5 to everything else
    raw = base.copy()
    for k, r in block['corr'].items():
        a, b = k.split(',')
        raw[quantities.index(a), quantities.index(b)] = raw[quantities.index(b), quantities.index(a)] = r
    assert float(np.linalg.eigvalsh(raw).min()) < 0                                         # the setting alone would not be a correlation matrix
    C, adj = ge.apply_corr(base, quantities, block)
    assert adj and float(np.linalg.eigvalsh(C).min()) > -1e-9 and np.allclose(np.diag(C), 1.0) and np.allclose(C, C.T)
    for k, r in block['corr'].items():
        a, b = k.split(',')
        assert abs(C[quantities.index(a), quantities.index(b)] - r) < 1e-6, k
    assert not np.allclose(C, raw)                                                          # other entries moved
    # no feasible repair is needed when the entries already fit
    ok = ge.apply_corr(base, quantities, {'corr': {'BG,IG_GB': 0.6}})
    assert not ok[1] and ok[0][quantities.index('BG'), quantities.index('IG_GB')] == 0.6


@pytest.fixture(scope='module')
def scene():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    res = measure_direct(cams, None, contours, ms, Params(), hull=hull)
    return measure_heights(cams, hull, res, ms), res


def test_b4_planes_are_the_planes_of_measure_heights(scene):
    H, res = scene
    pl = ge.b4_planes(res['axis'], H)
    assert set(pl) == {'ball', 'ig_gb'}
    for tag, name in (('ball', 'BG'), ('ig_gb', 'IG_GB')):
        fr = PlaneFrame(np.asarray(pl[tag]['origin']), np.asarray(pl[tag]['normal']))
        assert abs(fr.ewz - H['planes'][name]['ewz']) < 1e-9, (tag, fr.ewz, H['planes'][name]['ewz'])        # the same inclination as the one B4 reports
        assert abs(np.linalg.norm(pl[tag]['normal']) - 1.0) < 1e-12
    n_b, n_g = np.asarray(pl['ball']['normal']), np.asarray(pl['ig_gb']['normal'])
    assert n_b[2] == 0.0 and abs(n_g[2]) > 1e-3                                              # BG is vertical, IG_GB is inclined
    # the planes contain the points they were built through
    for tag, pts in (('ball', ('M1s', 'M5s')), ('ig_gb', ('O', 'D'))):
        o, n = np.asarray(pl[tag]['origin']), np.asarray(pl[tag]['normal'])
        for k in pts:
            assert abs(float((np.asarray(H[k], float) - o) @ n)) < 1e-9, (tag, k)
    # the frame shift is subtracted
    sh = ge.b4_planes(res['axis'], H, shift=(105.0, 148.5, 0.0))
    assert np.allclose(np.asarray(sh['ball']['origin']) + [105.0, 148.5, 0.0], pl['ball']['origin']) and sh['ig_gb']['normal'] == pl['ig_gb']['normal']
    # missing parts are left out (the stored records keep only M1s and M5s)
    only = ge.b4_planes(res['axis'], {k: H[k] for k in ('M1s', 'M5s')})
    assert set(only) == {'ball'}


def test_plane_offset():
    mesh = dict(origin=[100.0, 0.0, 0.0], normal=[1.0, 0.0, 0.0])
    d, a = ge.plane_offset(dict(origin=[103.0, 50.0, 7.0], normal=[1.0, 0.0, 0.0]), mesh)
    assert abs(d - 3.0) < 1e-12 and a < 1e-6
    d, a = ge.plane_offset(dict(origin=[100.0, 0.0, 0.0], normal=[math.cos(math.radians(4)), math.sin(math.radians(4)), 0.0]), mesh)
    assert d < 1e-12 and abs(a - 4.0) < 1e-6


def test_the_bundled_table_has_what_the_block_reads():
    t = ge.default_table()
    assert t['schema'] == 'girth_estimate_table/1' and t['provenance'] == 'dev_estimate'
    assert t['b_mv_mm'] == {'BG': 0.1, 'IG_GB': 2.7}
    assert set(t['corr']) == set(ge.CORR_PAIRS) and all(-1.0 < v < 1.0 for v in t['corr'].values())
    assert t['n'] >= 100 and t['persons'] >= 50 and t['corr_note']
    C = np.full((4, 4), 0.5)
    np.fill_diagonal(C, 1.0)
    M, adj = ge.apply_corr(C, ['FL', 'FW', 'BG', 'IG_GB'], t)
    assert not adj and float(np.linalg.eigvalsh(M).min()) > 0                                  # the measured correlations fit into the contract's default matrix
