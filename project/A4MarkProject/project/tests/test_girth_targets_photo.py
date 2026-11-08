"""Girth targets of the photo groups (scripts/b4_export_girth_targets.py, `photo_case`): the record of `run_b4_direct.run(heights=True)` -> G_hat, the planes in the chain frame, the dropped reasons."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from b4_export_girth_targets import A4_HALF, photo_case  # noqa: E402
from direct_measure.height import PlaneFrame, measure_heights  # noqa: E402
from direct_measure.height_e3 import load_e3  # noqa: E402
from direct_measure.measure import Params  # noqa: E402
from direct_measure.uncertainty import McConfig  # noqa: E402
from run_b4_direct import run  # noqa: E402
from test_direct_measure import make_scene  # noqa: E402

COEF = {'BG': np.array([10.0, 1.5, 1.0]), 'IG_GB': np.array([20.0, 1.2, 1.1])}
REG = {n: dict(sigma_reg=6.0 + i, k68=0.9, b_MV=0.0, sigma_G=6.0 + i, kappa_G=5.4 + i) for i, n in enumerate(('BG', 'IG_GB'))}
WPRIOR = {n: dict(coef=[5.0, 0.9, 0.02], sd=1.5, clip_k=3.0) for n in ('BG', 'IG_GB')}


@pytest.fixture(scope='module')
def record():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    p = Params()
    out = run(cams, masks, contours, ms, ['top', 'medial', 'lateral'], None, 4, 0, None, p, McConfig(n=4, seed=0, sigma_px=p.sigma_px), components=False, heights=True, e3=load_e3(), height_mc=4)
    return dict(group='scene', direct=out), cams


def test_g_hat_is_the_regression_of_the_section_width_and_the_plane_height(record):
    rec, _ = record
    c = photo_case(rec, COEF, REG, WPRIOR)
    d = rec['direct']
    for n, key in (('BG', 'BH'), ('IG_GB', 'H_IGGB')):
        p = c['planes'][n]
        assert p['G_hat'] is not None and 'dropped' not in p
        assert p['W'] == p['W_raw'] == d['sections'][n]['W'] and p['H'] == d['heights'][key]['estimate']
        assert abs(p['Hp'] - p['H'] / p['ewz']) < 1e-12 and abs(p['G_hat'] - float(COEF[n] @ [1.0, p['W'], p['Hp']])) < 1e-9
        assert p['cls'] == d['heights'][key]['uncertainty_class'] and p['height_flags'] == d['heights'][key]['flags'] and p['sigma_reg'] == REG[n]['sigma_reg']
    assert c['planes']['BG']['ewz'] == 1.0 and c['planes']['IG_GB']['ewz'] < 1.0                                   # BG is vertical, IG_GB is inclined
    assert c['planes']['BG']['height_method'] == 'E3' and c['planes']['IG_GB']['height_method'] == 'E1'              # the deployed default heights
    assert not c['b4_qc']['mask_anomaly'] and not c['b4_qc']['b4_axis_reversed'] and c['b4_qc']['axis_check'] is None


def test_ewz_is_the_one_measure_heights_reports(record):
    rec, cams = record
    c = photo_case(rec, COEF, REG, WPRIOR)
    d = rec['direct']
    # the planes of B4 are rebuilt from the stored points: the inclination is the one of the plane that measure_heights built
    parts = {}
    for v in d['planes'].values():
        parts.update(v)
    assert set(parts) >= {'M1s', 'M5s', 'O', 'D'}
    assert abs(c['planes']['IG_GB']['ewz'] - float(np.cos(np.radians(d['planes']['IG_GB']['tilt_deg'])))) < 1e-6


def test_the_planes_are_in_the_frame_of_the_chain_mesh(record):
    rec, _ = record
    c = photo_case(rec, COEF, REG, WPRIOR)
    d = rec['direct']
    assert set(c['b4_planes']) == {'ball', 'ig_gb'}
    m1 = np.asarray(d['planes']['BG']['M1s'], float)
    assert np.allclose(np.asarray(c['b4_planes']['ball']['origin']) + A4_HALF, m1)                                 # the B4 working frame minus the A4 half sizes
    for t in ('ball', 'ig_gb'):
        fr = PlaneFrame(c['b4_planes'][t]['origin'], c['b4_planes'][t]['normal'])
        assert abs(fr.ewz - c['planes']['BG' if t == 'ball' else 'IG_GB']['ewz']) < 1e-9


def test_dropped_planes_have_no_numbers_and_no_plane_geometry(record):
    rec, _ = record
    anomaly = copy.deepcopy(rec)
    anomaly['direct']['qc']['flags'].append('mask_anomaly')
    c = photo_case(anomaly, COEF, REG, WPRIOR)
    assert c['b4_qc']['mask_anomaly'] and not c['b4_qc']['hull_reliable'] and c['b4_planes'] == {}
    assert all(p == dict(G_hat=None, dropped='b4_mask_anomaly') for p in c['planes'].values())
    swapped = photo_case(rec, COEF, REG, WPRIOR, axis=dict(checked=True, angle_deg=178.5, reversed=True, reason=None))
    assert all(p == dict(G_hat=None, dropped='b4_axis_reversed') for p in swapped['planes'].values()) and swapped['b4_qc']['b4_axis_reversed'] and swapped['b4_planes'] == {}
    fine = photo_case(rec, COEF, REG, WPRIOR, axis=dict(checked=True, angle_deg=3.0, reversed=False, reason=None))
    assert fine['planes']['BG']['G_hat'] is not None and fine['b4_qc']['axis_check']['angle_deg'] == 3.0
    nosec = copy.deepcopy(rec)
    nosec['direct']['heights']['BH']['estimate'] = None                                                           # a height that is gone (contour truncated)
    one = photo_case(nosec, COEF, REG, WPRIOR)
    assert one['planes']['BG'] == dict(G_hat=None, dropped='no_b4_section') and one['planes']['IG_GB']['G_hat'] is not None and set(one['b4_planes']) == {'ig_gb'}


def test_the_robust_width_is_reported_next_to_the_raw_one_and_chosen_by_width(record):
    rec, _ = record
    wide = copy.deepcopy(rec)
    wide['direct']['sections']['BG']['W'] = 300.0                                                                  # a gross error of the hull reading
    raw = photo_case(wide, COEF, REG, WPRIOR, 'raw')['planes']['BG']
    rob = photo_case(wide, COEF, REG, WPRIOR, 'robust')['planes']['BG']
    assert raw['W'] == 300.0 and rob['W'] == rob['W_robust'] < 150.0 and raw['W_robust'] == rob['W_robust'] and raw['W_raw'] == rob['W_raw'] == 300.0
    assert abs(raw['G_hat'] - raw['G_hat_raw_w']) < 1e-12 and abs(rob['G_hat'] - rob['G_hat_robust_w']) < 1e-12 and raw['G_hat_robust_w'] == rob['G_hat_robust_w']
    fl, fw = wide['direct']['FL']['raw_estimate'], wide['direct']['FW']['raw_estimate']
    prior = 5.0 + 0.9 * fw + 0.02 * fl
    assert abs(rob['W'] - (prior + 3 * 1.5)) < 1e-9                                                                # clipped at +3 sd
    ok = photo_case(rec, COEF, REG, WPRIOR, 'raw')['planes']['IG_GB']
    assert ok['W_raw'] == ok['W'] and abs(ok['W_robust'] - min(max(ok['W_raw'], prior - 4.5), prior + 4.5)) < 1e-9                                  # the clip is the only thing the prior does


def test_girth_method_v1_is_the_raw_width_and_v2_the_clip_rule_of_5d():
    from b4_export_girth_targets import width_of
    assert width_of() == 'raw' and width_of('v1') == 'raw' and width_of('v2') == 'robust'
    assert width_of(None, 'robust') == 'robust' and width_of('v2', 'robust') == 'robust'
    with pytest.raises(ValueError):
        width_of('v2', 'raw')
    assert width_of('v3') == 'hull_robust' and width_of('v3', 'hull_robust') == 'hull_robust'
    with pytest.raises(ValueError):
        width_of('v3', 'robust')


def test_girth_method_v3_takes_the_hull_section_width_with_the_same_clip(record):
    rec, _ = record
    W_hull = rec['direct']['sections']['BG']['W_hull']
    assert W_hull is not None and np.isfinite(W_hull)
    fl, fw = rec['direct']['FL']['raw_estimate'], rec['direct']['FW']['raw_estimate']
    prior = 5.0 + 0.9 * fw + 0.02 * fl
    v2 = photo_case(rec, COEF, REG, WPRIOR, 'robust')['planes']['BG']
    v3 = photo_case(rec, COEF, REG, WPRIOR, 'hull_robust')['planes']['BG']
    assert v3['W_hull'] == W_hull and abs(v3['W'] - min(max(W_hull, prior - 4.5), prior + 4.5)) < 1e-9 and v3['W'] == v3['W_hull_robust']
    assert abs(v3['G_hat'] - COEF['BG'] @ [1.0, v3['W'], v3['Hp']]) < 1e-9 and v3['G_hat'] == v3['G_hat_hull_w']
    assert v3['W_raw'] == v2['W_raw'] and v3['G_hat_robust_w'] == v2['G_hat_robust_w'] and v3['Hp'] == v2['Hp']                  # the B4 width and height are kept as they are
    assert not any(k in v2 for k in ('W_hull', 'W_hull_robust', 'G_hat_hull_w'))                                                  # v1 / v2 entries unchanged
    wide = copy.deepcopy(rec)
    wide['direct']['sections']['BG']['W_hull'] = 300.0
    assert abs(photo_case(wide, COEF, REG, WPRIOR, 'hull_robust')['planes']['BG']['W'] - (prior + 4.5)) < 1e-9                    # clipped at +3 sd
    gone = copy.deepcopy(rec)
    gone['direct']['sections']['BG']['W_hull'] = None
    c3, c2 = photo_case(gone, COEF, REG, WPRIOR, 'hull_robust'), photo_case(gone, COEF, REG, WPRIOR, 'robust')
    assert c3['planes']['BG'] == dict(G_hat=None, dropped='no_w_hull') and set(c3['b4_planes']) == {'ig_gb'}                    # no fallback to the B4 width
    assert c2['planes']['BG']['G_hat'] is not None


def test_a_v2_targets_file_names_its_width_rule_in_the_girth_block(record):
    from measurement import girth_estimate as ge
    rec, _ = record
    planes = photo_case(rec, COEF, REG, WPRIOR, 'robust')['planes']
    reg = {n: dict(a=float(COEF[n][0]), b=float(COEF[n][1]), c=float(COEF[n][2]), **REG[n]) for n in COEF}
    v1 = ge.build_block(planes, reg)
    v2 = ge.build_block(planes, reg, extra={'girth_method': 'v2', 'width': 'robust'})
    assert 'girth_method' not in v1 and v2['girth_method'] == 'v2' and v2['width'] == 'robust'
    assert all(v1[n]['value'] == v2[n]['value'] == planes[n]['G_hat_robust_w'] for n in ('BG', 'IG_GB') if n in v1)


def test_girth_method_v2_states_the_measured_sigma_of_its_recipe():
    from b4_export_girth_targets import SIGMA_V2, sigma_v2
    import json
    sig, notes = sigma_v2()
    doc = json.load(open(SIGMA_V2, encoding='utf-8'))
    assert doc['girth_method'] == 'v2' and len(notes) == 2
    for n in ('BG', 'IG_GB'):
        v = doc['planes'][n]
        assert sig[n]['sd'] == v['sigma_reg'] and abs(v['sigma_reg'] ** 2 - (v['sd'] ** 2 * (v['n'] - 1) / v['n'] + v['bias'] ** 2)) < 1e-6          # RMS with the bias, not the SD
    assert 6.9 < sig['BG']['sd'] < 7.2 and 10.8 < sig['IG_GB']['sd'] < 11.2
