"""direct_measure.spec_ends (v2 candidates "end points by the specification's heights"): the heel rule is the specification's, the height band reads the hull at given heights, and the default of the measurement is unchanged."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from direct_measure.hull import VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.spec_ends import band_point, heel_bin_choice, smooth_valid  # noqa: E402
from direct_measure.tangent import fit_ellipsoid, fit_sphere_fixed_height  # noqa: E402
from measurement.foot_measure import DEFAULTS, _pternion  # noqa: E402
from test_direct_measure import make_scene  # noqa: E402

FL = 280.0


def profile_points(rear_s, z_mid, per_bin=3):
    """Points of a posterior profile: every height bin holds `per_bin` points, the rearmost is rear_s (what `_pternion` takes: s, z)."""
    s, z = [], []
    for r, h in zip(rear_s, z_mid):
        if np.isfinite(r):
            s += [r + 0.0, r + 3.0, r + 7.0][:per_bin]
            z += [h, h, h][:per_bin]
    return np.array(s), np.array(z)


def spec_bin(rear_s, z_mid):
    s, z = profile_points(rear_s, z_mid)
    i, flag, info = _pternion(s, z, FL, DEFAULTS)
    return int(np.floor(z[i] / DEFAULTS['heel_bin'])), info


def profiles():
    zb = np.arange(0, 84) + 0.5
    rng = np.random.default_rng(3)
    out = {}
    out['bulge_then_concavity'] = 0.03 * (zb - 15.0) ** 2
    out['bulge_noisy'] = 0.03 * (zb - 22.0) ** 2 + rng.normal(0, 0.15, len(zb))
    out['leaning_back_no_concavity'] = -0.3 * zb                                      # rearmost at the top of the window: capped at 0.2 FL
    out['flat_wall'] = np.full(len(zb), 1.0) + rng.normal(0, 0.05, len(zb))
    gap = 0.03 * (zb - 18.0) ** 2
    gap[:6] = np.inf                                                                   # nothing below 6 mm (contact region cut away)
    out['floor_bins_empty'] = gap
    out['heel_far_up'] = 0.02 * (zb - 40.0) ** 2
    return zb, out


@pytest.mark.parametrize('name', ['bulge_then_concavity', 'bulge_noisy', 'leaning_back_no_concavity', 'flat_wall', 'floor_bins_empty', 'heel_far_up'])
def test_heel_rule_is_the_one_of_the_specification(name):
    zb, prof = profiles()
    rear = prof[name]
    ref_bin, ref_info = spec_bin(rear, zb)
    cap = 0.20 * FL
    i, info = heel_bin_choice(rear, zb, cap)
    assert i == ref_bin, (name, i, ref_bin)
    assert info['capped'] == ref_info['capped']
    stop_ref = ref_info['stop']
    if stop_ref is None:
        assert info['stop'] is None
    else:
        assert info['stop'] == stop_ref + ref_info['b0']                                # the specification counts the bins from its first non-empty one
    assert zb[i] <= cap + 1.0


def test_heel_rule_without_any_value():
    i, info = heel_bin_choice(np.full(10, np.inf), np.arange(10) + 0.5, 56.0)
    assert i is None and info['stop'] is None and not info['capped']


def test_smooth_valid_keeps_the_empty_bins_empty():
    v = np.array([np.inf, 2.0, 4.0, np.inf, 1.0, 3.0])
    out = smooth_valid(v, 1)
    assert np.isinf(out[0]) and np.isinf(out[3])
    assert out[1] == pytest.approx(3.0) and out[2] == pytest.approx(3.0)           # +-1 bin over the finite bins only
    assert out[4] == pytest.approx(2.0) and out[5] == pytest.approx(2.0)


def test_band_point_stays_in_the_band_and_follows_the_hull():
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    axis = np.array([0.0, 1.0])
    guess = np.array([-8.0, 0.0, 30.0])                                            # the rear of the synthetic heel (sphere-like point at the centre height)
    low, info_low = band_point(hull, axis, guess, (11.0, 14.0), -1)
    high, info_high = band_point(hull, axis, guess, (28.0, 32.0), -1)
    assert low is not None and high is not None
    assert 11.0 - 1e-6 <= low[2] <= 14.0 + 1e-6 and 28.0 - 1e-6 <= high[2] <= 32.0 + 1e-6
    assert info_low['z'] == pytest.approx(low[2]) and info_low['band'] == [11.0, 14.0]
    # the heel superquadric is widest (rearmost) at its centre height: a lower band gives a point in front of the one at the centre height
    assert low[1] > high[1] + 0.5
    # the point is inside the hull (no margin) and a point 1 mm behind it is not
    assert hull.inside(low[None])[0]
    assert not hull.inside((low - np.array([0.0, 1.0, 0.0]))[None])[0]
    # frontmost toe point of the band 6-9 mm: the second toe (tip at FL) is the frontmost
    toe, _ = band_point(hull, axis, np.array([-8.0, FL0 - 9.0, 8.0]), (6.0, 9.0), +1, s_behind=16.0, s_ahead=16.0)
    assert abs(toe[1] - FL0) < 3.0


def test_band_point_with_no_hull_in_the_window_is_none():
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    hull = VisualHull(cams, masks)
    p, info = band_point(hull, np.array([0.0, 1.0]), np.array([-8.0, -400.0, 30.0]), (11.0, 14.0), -1)
    assert p is None and info['z'] is None


def test_default_end_mode_is_the_sphere_reading():
    assert Params().end_mode == 'sphere'
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    res = measure_direct(cams, masks, contours, ms, Params())
    assert 'end_model' not in res and not any('spec_end' in f for f in res['qc']['flags'])


@pytest.mark.parametrize('mode', ['spec', 'band'])
def test_end_modes_report_the_sphere_reading_next_to_their_own(mode):
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    base = measure_direct(cams, masks, contours, ms, Params())
    res = measure_direct(cams, masks, contours, ms, Params(end_mode=mode))
    em = res['end_model']
    assert em['mode'] == mode
    assert em['sphere']['FL'] == pytest.approx(base['FL'])
    assert em['sphere']['pternion'] == pytest.approx(base['landmarks']['pternion'])
    ax = np.array(res['axis'])
    lm = res['landmarks']
    assert res['FL'] == pytest.approx(float((np.array(lm['acropodion']) - np.array(lm['pternion']))[:2] @ ax))
    assert res['FW'] == pytest.approx(base['FW'])                                  # the width does not depend on the end points
    assert abs(res['FL'] - FL0) < 8.0                                              # the synthetic foot has a hull that is not much larger than the body
    assert not [f for f in res['qc']['flags'] if f.startswith('spec_end_failed')]


def test_unknown_end_mode_is_refused():
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    with pytest.raises(ValueError):
        measure_direct(cams, masks, contours, ms, Params(end_mode='hull'))


def sphere_rays(c, rho, seed=1):
    rng = np.random.default_rng(seed)
    O, D = [], []
    for cam_c in ([300.0, 100.0, 250.0], [-250.0, 200.0, 300.0], [20.0, -300.0, 280.0]):
        cam_c = np.array(cam_c)
        u = (c - cam_c) / np.linalg.norm(c - cam_c)
        alpha = np.arcsin(rho / np.linalg.norm(c - cam_c))
        e1 = np.cross(u, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        for th in rng.uniform(0, 2 * np.pi, 80):
            O.append(cam_c)
            D.append(np.cos(alpha) * u + np.sin(alpha) * (np.cos(th) * e1 + np.sin(th) * e2))
    return np.array(O), np.array(D)


def test_fixed_height_sphere_fit_agrees_with_the_free_fit_at_the_true_height():
    c, rho = np.array([10.0, -5.0, 20.0]), 18.0
    O, D = sphere_rays(c, rho)
    sig = np.full(len(O), 0.3)
    free = fit_ellipsoid(O, D, sig, np.eye(3), c + [3.0, -2.0, 4.0], [14.0], 'sphere', bounds_a=(5.0, 60.0))
    fixed = fit_sphere_fixed_height(O, D, sig, np.eye(3), c + [3.0, -2.0, 4.0], [14.0], c[2], bounds_a=(5.0, 60.0))
    assert fixed['c'][2] == c[2] and fixed['x'][2] == c[2]
    assert np.abs(fixed['c'] - free['c']).max() < 0.05 and abs(fixed['a'][0] - free['a'][0]) < 0.05
    assert fixed['rms'] < 0.1


def test_fixed_height_sphere_moves_the_rear_point_when_the_height_is_wrong():
    """A heel that is not a sphere: rays of a sphere centred at 20 mm, the fit held at 14 mm cannot reproduce them: the residual grows and the sphere changes."""
    c, rho = np.array([10.0, -5.0, 20.0]), 18.0
    O, D = sphere_rays(c, rho)
    sig = np.full(len(O), 0.3)
    wrong = fit_sphere_fixed_height(O, D, sig, np.eye(3), c, [14.0], 14.0, bounds_a=(5.0, 60.0))
    assert wrong['c'][2] == 14.0 and wrong['rms'] > 1.0


def test_heel_z_fix_is_off_by_default_and_holds_the_height():
    assert Params().heel_z_fix is None
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    base = measure_direct(cams, masks, contours, ms, Params())
    same = measure_direct(cams, masks, contours, ms, Params(heel_z_fix=None))
    assert same['FL'] == base['FL']
    held = measure_direct(cams, masks, contours, ms, Params(heel_z_fix=30.0))
    assert held['landmarks']['pternion'][2] == pytest.approx(30.0)
    assert abs(held['FL'] - FL0) < 3.5


def test_heel_z_frac_holds_a_fraction_of_the_hull_length():
    cams, masks, contours, FL0, FW, ms = make_scene(False)
    held = measure_direct(cams, masks, contours, ms, Params(heel_z_frac=0.1))
    z = held['heel_z_fixed_mm']
    assert held['landmarks']['pternion'][2] == pytest.approx(z)
    assert 0.1 * (FL0 - 15.0) < z < 0.1 * (FL0 + 15.0)                              # 0.1 x the hull length, close to the length of the synthetic foot
    assert 'heel_z_fixed_mm' not in measure_direct(cams, masks, contours, ms, Params())
    with pytest.raises(ValueError):
        measure_direct(cams, masks, contours, ms, Params(heel_z_fix=25.0, heel_z_frac=0.1))
