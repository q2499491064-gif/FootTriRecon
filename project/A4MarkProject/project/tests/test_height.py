"""direct_measure.height (B4 heights and sections): plane frames, the roof-line helpers (fit, circle, dual conic) and an end-to-end run on the synthetic foot of
test_direct_measure.py whose section at u = 0.5 is known analytically."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from direct_measure.height import (HeightParams, PlaneFrame, arc_under_lines, conic_top, fit_line, load_priors, measure_heights,  # noqa: E402
                                   monte_carlo_heights, summarize_draws)
from direct_measure.hull import VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.uncertainty import McConfig  # noqa: E402
from test_direct_measure import make_scene, superquadric  # noqa: E402


def test_vertical_plane_frame():
    fr = PlaneFrame([50.0, 0.0, 10.0], [1.0, 0.0, 0.0])
    assert np.allclose(fr.h, [0, 1, 0]) and np.allclose(fr.ew, [0, 0, 1]) and abs(fr.ewz - 1.0) < 1e-12
    assert np.allclose(fr.o0, [50, 0, 0])
    X = fr.point([3.0, -4.0], [7.0, 2.0])
    assert np.allclose(X, [[50, 3, 7], [50, -4, 2]])
    l, w = fr.lw(X)
    assert np.allclose(l, [3, -4]) and np.allclose(w, [7, 2])


def test_oblique_plane_frame_contains_its_origin_and_is_inclined():
    tilt = np.radians(20.0)
    n = np.array([np.cos(tilt), 0.0, -np.sin(tilt)])
    origin = np.array([10.0, 30.0, 25.0])
    fr = PlaneFrame(origin, n)
    assert abs(fr.ewz - np.cos(tilt)) < 1e-12
    assert abs((origin - fr.o0) @ fr.n) < 1e-9 and abs(fr.o0[2]) < 1e-9
    l, w = fr.lw(origin[None, :])
    assert np.allclose(fr.point(l, w)[0], origin)
    assert abs(fr.ew @ fr.n) < 1e-12 and abs(fr.h @ fr.n) < 1e-12


def test_fit_line_rejects_outliers():
    rng = np.random.default_rng(0)
    l = np.linspace(-10, 10, 80)
    w = 40.0 - 0.35 * l + rng.normal(0, 0.05, l.size)
    w[[5, 40, 70]] += [3.0, -2.5, 4.0]
    a, k, rms, n = fit_line(l, w)
    assert abs(a - 40.0) < 0.05 and abs(k + 0.35) < 0.01 and rms < 0.1 and n <= 77
    assert np.isnan(fit_line([0.0, 1.0], [0.0, 1.0])[0])


def test_arc_under_symmetric_roof_lines():
    k, a, R = 0.5, 100.0, 20.0
    l0, w0 = arc_under_lines((a, k), (a, -k), R)
    s = np.sqrt(1 + k * k)
    assert abs(l0) < 1e-9 and abs(w0 - (a - R * s)) < 1e-9
    assert abs((w0 + R) - (a - R * (s - 1))) < 1e-9                     # the top of the circle is below the apex of the roof
    # asymmetric lines: the centre is at distance R from both
    l0, w0 = arc_under_lines((90.0, 0.8), (110.0, -0.2), 15.0)
    for aa, kk in ((90.0, 0.8), (110.0, -0.2)):
        assert abs((aa + kk * l0 - w0) / np.sqrt(1 + kk * kk) - 15.0) < 1e-9
    assert np.isnan(arc_under_lines((0.0, 0.5), (3.0, 0.5), 10.0)[0])   # parallel lines


def test_conic_top_of_an_ellipse():
    cx, cy, a, b = 3.0, 30.0, 40.0, 25.0
    lines = []
    for t in np.radians([20, 70, 110, 160, 200, 250, 290, 340]):
        A, B = np.cos(t) / a, np.sin(t) / b
        lines.append((A, B, -1.0 - A * cx - B * cy))
    c = conic_top(lines[:5])
    assert c['is_ellipse'] and abs(c['top'] - (cy + b)) < 1e-6 and abs(c['bottom'] - (cy - b)) < 1e-6
    c = conic_top([lines[0], lines[2], lines[4], lines[5], lines[7]])
    assert abs(c['top'] - (cy + b)) < 1e-6
    assert abs(c['centre_l'] - cx) < 1e-6


def test_priors_have_the_needed_keys():
    pri = load_priors()
    for name in ('IG', 'D', 'BG', 'IG_GB'):
        assert {'R', 'rho_med', 'rho_lat'} <= set(pri[name])
        assert pri[name]['R']['mean'] > 5 and 0 < pri[name]['rho_med']['mean'] < 1


# ----------------------------------------------------------------------- end to end on the synthetic foot (axis +y, heel at y = 0, FL = 280)

FL_TRUE = 280.0
IG_Y = 0.5 * FL_TRUE
# the section y = 140 belongs to the mid-foot superquadric (centre (-6, 120, 22), radii (38, 100, 22), vertical exponent 0.8): its highest point and width
_P = superquadric((-6.0, 120.0, 22.0), (38.0, 100.0, 22.0), 0.8, 1.0, n=400)
_S = _P[np.abs(_P[:, 1] - IG_Y) < 0.15]
H_IG_TRUE, W_IG_TRUE = float(_S[:, 2].max()), float(np.ptp(_S[:, 0]))              # 43.84, 74.2 mm


@pytest.fixture(scope='module')
def scene():
    cams, masks, contours, FL, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    res = measure_direct(cams, None, contours, ms, Params(), hull=hull)
    return cams, masks, contours, hull, res, ms


def test_ig_section_of_the_synthetic_foot(scene):
    cams, masks, contours, hull, res, ms = scene
    H = measure_heights(cams, hull, res, ms)
    ig = H['planes']['IG']
    assert 'IH' in H['heights'] and abs(ig['tilt_deg']) < 1e-6
    # E0 (the hull) is an upper bound of the truth; the conic (exact for an ellipse) lands near it
    assert ig['H_hull'] >= H_IG_TRUE - 0.8, (ig['H_hull'], H_IG_TRUE)
    assert abs(ig['E2']['H'] - H_IG_TRUE) < 3.5, (ig['E2']['H'], H_IG_TRUE)
    assert ig['E1']['H'] <= ig['H_hull'] + 1e-6
    assert ig['W_hull'] >= W_IG_TRUE - 0.5 and abs(ig['W'] - W_IG_TRUE) < 2.0
    assert set(map(int, ig['beta_deg'])) <= {0, 1, 2}


def test_circle_height_follows_the_radius_prior(scene):
    """E1 is the circle of radius R under the two roof lines: a larger R sits lower, and with the radius of the top of this (flat) section it is exact.
    The default prior (radius of real feet, ~30 mm) overestimates a flatter section: the price of the prior, not a bug."""
    cams, masks, contours, hull, res, ms = scene
    h = {R: measure_heights(cams, hull, res, ms, overrides={'IG': dict(R=R)})['planes']['IG']['E1']['H'] for R in (30.0, 50.0, 75.0)}
    assert h[30.0] > h[50.0] > h[75.0]
    assert abs(h[75.0] - H_IG_TRUE) < 1.5, h
    assert h[30.0] - H_IG_TRUE > 3.0


def test_all_planes_are_reported_and_ordered(scene):
    cams, masks, contours, hull, res, ms = scene
    H = measure_heights(cams, hull, res, ms)
    assert set(H['planes']) == {'IG', 'D', 'BG', 'IG_GB'}
    assert set(H['heights']) == {'IH', 'BH', 'H_D', 'H_IGGB'}
    for n, r in H['planes'].items():
        assert r['H_hull'] > 5.0 and r['E1']['H'] > 5.0, n
        assert r['E1']['H'] <= r['H_hull'] + 1e-6, n
    assert H['planes']['IG_GB']['tilt_deg'] > 5.0                        # the oblique plane is inclined
    assert H['planes']['IG']['tilt_deg'] < 1e-6 and H['planes']['BG']['tilt_deg'] < 1e-6


def test_hull_margin_raises_the_hull_height(scene):
    cams, masks, contours, hull, res, ms = scene
    h0 = measure_heights(cams, hull, res, ms)['planes']['IG']['H_hull']
    h1 = measure_heights(cams, hull, res, ms, margin_px=3.0)['planes']['IG']['H_hull']
    assert h1 > h0


def test_monte_carlo_returns_components_and_a_positive_spread(scene):
    cams, masks, contours, hull, res, ms = scene
    hp = HeightParams()
    H = measure_heights(cams, hull, res, ms, hp)
    cfg = McConfig(n=6, seed=2, sigma_px=1.0, f_rel_sigma=0.003)
    draws = monte_carlo_heights(cams, hull, contours, ms, res, Params(), hp, cfg, None, parts=('contour', 'R'), nominal_heights=H, planes=('IG',))
    s = summarize_draws(draws)
    assert s['n_failed'] == 0
    assert {'IG.hull', 'IG.E1', 'IG.E2', 'IG.W', 'IG.W_hull', 'FL', 'FW'} <= set(s)
    assert s['IG.E1']['sd'] > 0.1 and s['IG.E1']['sd'] > 3 * s['IG.hull']['sd']          # the radius prior is what moves the circle
    assert s['IG.hull']['sd'] < 1.5


def test_ridge_fit_recovers_a_linear_correction():
    from direct_measure.height_e3 import FEATURES, fit_ridge, predict
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, len(FEATURES))) * [3, 10, 10, 1, 1, 5, 5] + [2, 20, 25, 0.3, 0.5, 30, 25]
    y = 0.8 * X[:, 0] - 0.05 * X[:, 2] + 1.5 + rng.normal(0, 0.05, 200)
    m = fit_ridge(X, y, lam=0.1)
    feats = [dict(zip(FEATURES, row)) for row in X[:5]]
    assert np.abs(predict(m, feats) - y[:5]).max() < 0.3
    assert isinstance(predict(m, feats[0]), float)


def test_height_block_has_the_documented_fields(scene):
    from direct_measure.height_output import DEFAULT_METHODS, NAMES, height_block
    cams, masks, contours, hull, res, ms = scene
    p = Params()
    b = height_block(cams, hull, contours, medial_sign=ms, res=res, params=p, cfg=McConfig(n=4, seed=1, sigma_px=1.0), board=None, e3=None, n_part=3)
    assert set(b['heights']) == set(NAMES.values())
    for name, h in b['heights'].items():
        assert h['estimate'] > 5 and h['sigma_total'] > 0 and h['upper'] >= h['estimate'] - 3.0, (name, h)
        assert h['m_hat'] == h['estimate'] and not h['bounds_only'] and h['U'] == h['upper']
        assert h['method'] == 'E1'                                       # no E3 file: the correction falls back to the arc
        assert {'medial', 'lateral'} <= set(h['beta_deg']) and h['uncertainty_class'] in ('regular', 'steep', 'single')
        assert {'focal', 'pose', 'plane', 'contour', 'mask', 'edge', 'R', 'rho', 'model'} <= set(h['components'])
        sg = h['sigma']                                                   # the layout contract_export.b4_std reads
        assert {'shared', 'nonshared', 'pose', 'nonshared_rss', 'nonshared_rss_with_pose', 'nonshared_rss_with_model', 'shared_rss', 'model_proxy'} <= set(sg)
        assert abs(sg['total_rss'] - (sg['shared_rss'] ** 2 + sg['nonshared_rss'] ** 2) ** 0.5) < 1e-9
    assert 'edge_bias_uncalibrated' in b['flags']
    assert set(b['sections']) >= {'IG', 'BG', 'IG_GB'} and 'W' in b['sections']['IG']
    assert set(b['planes']) == {'BG', 'IG_GB'} and 'tilt_deg' in b['planes']['IG_GB']
    assert set(DEFAULT_METHODS) == {'IG', 'D', 'BG', 'IG_GB'}


def test_heel_width_of_the_synthetic_foot(scene):
    from direct_measure.heel_width import HeelParams, draw_hw_priors, measure_heel_width
    cams, masks, contours, hull, res, ms = scene
    r = measure_heel_width(cams, hull, res, ms)
    assert r['HW'] > 30 and r['HW_hull'] >= r['HW'] - 1.0 and not r['flags']
    assert set(r['profile']) == {float(z) for z in range(1, 26)}
    widths = [r['profile'][float(z)] for z in range(1, 26)]
    assert widths[0] < widths[-1]                                          # the heel widens with height
    r2 = measure_heel_width(cams, hull, res, ms, margin_px=3.0)
    assert r2['HW'] > r['HW']
    d = draw_hw_priors(HeelParams(), np.random.default_rng(0))
    assert 2.0 <= d['h_med'] <= 25.0 and 2.0 <= d['h_lat'] <= 25.0


def test_heel_width_block_uses_the_regression_and_keeps_the_direct_reading_as_a_diagnostic(scene):
    from direct_measure.height_output import hw_block
    cams, masks, contours, hull, res, ms = scene
    reg = dict(model='FL', coef=[23.0, 0.15], sd_loo=3.9, n=32, holdout_bias_mm=-1.5, holdout={}, source='test')
    b = hw_block(cams, hull, contours, medial_sign=ms, res=res, params=Params(), cfg=McConfig(n=4, seed=1, sigma_px=1.0), board=None, regression=reg, n_part=3)
    assert abs(b['estimate'] - (23.0 + 0.15 * res['FL'])) < 1e-9 and b['method'] == 'regression_FL' and not b['bounds_only']
    assert abs(b['sigma_total'] - (3.9 ** 2 + 1.5 ** 2) ** 0.5) < 1e-9 and b['sigma']['model_proxy'] == 3.9
    assert 'hw_regression_estimate' in b['flags'] and 'hw_direct_leg_bias' in b['flags'] and 'hw_sigma_exceeds_task' in b['flags']
    assert b['direct'] > 20 and b['upper'] >= b['hull'] - 1e-6 and b['direct_sigma_mc'] > 0
    assert {'focal', 'pose', 'contour', 'mask', 'edge', 'rho'} <= set(b['direct_components'])
    n = hw_block(cams, hull, contours, medial_sign=ms, res=res, params=Params(), cfg=McConfig(n=4, seed=1, sigma_px=1.0), board=None, regression=None, components=False)
    assert n['estimate'] is None and n['bounds_only'] and 'hw_no_regression' in n['flags'] and n['direct'] > 20


def test_run_b4_direct_writes_the_height_and_heel_width_blocks(scene):
    from scripts.run_b4_direct import run
    cams, masks, contours, hull, res, ms = scene
    out = run(cams, masks, contours, ms, ['top', 'medial', 'lateral'], None, n_mc=4, heights=True, height_mc=4, height_mc_part=3, components=False)
    assert {'IH', 'BH', 'H_D', 'H_IGGB'} == set(out['heights']) and 'heel_width' in out and out['spec'] == 'B4-v2'
    assert 'hw_regression_estimate' in out['heel_width']['flags'] or 'hw_no_regression' in out['heel_width']['flags']
    assert 'edge_bias_uncalibrated' in out['qc']['flags']


def test_edge_contact_endpoint_sets_the_flag_and_changes_no_sigma(scene, monkeypatch):
    import scripts.run_b4_direct as rb
    cams, masks, contours, hull, res, ms = scene
    kw = dict(n_mc=4, components=True)
    monkeypatch.setattr(rb, 'edge_contact_endpoints', lambda *a, **k: dict(FL=[], FW=[], z={}, source={}, z_sphere={}))
    base = rb.run(cams, masks, contours, ms, ['top', 'medial', 'lateral'], None, **kw)
    monkeypatch.setattr(rb, 'edge_contact_endpoints', lambda *a, **k: dict(FL=['acropodion'], FW=[], z={'acropodion': 2.0}, source={'acropodion': 'sphere'}, z_sphere={'acropodion': 2.0}))
    flagged = rb.run(cams, masks, contours, ms, ['top', 'medial', 'lateral'], None, **kw)
    assert 'edge_contact_endpoint:FL' in flagged['qc']['flags'] and 'edge_contact_endpoint:FL' not in base['qc']['flags'] and flagged['edge_contact']['FL'] == ['acropodion']
    for q in ('FL', 'FW'):
        assert 'sigma_edge_contact' not in flagged[q]
        for k in ('sigma', 'sigma_nonshared', 'sigma_all_components', 'sigma_mc'):
            assert flagged[q][k] == base[q][k]
