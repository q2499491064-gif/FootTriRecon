"""MVP second version: girth structure and soft girth (reconstruction/mvp/girth_measure.py, girth_io.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROTOTYPE = ROOT.parents[2] / 'literature/notes/measurement_spec_prototype'
sys.path.insert(0, str(PROTOTYPE))

import foot_measure as fm  # noqa: E402
from test_spec_cases import half_ellipsoid  # noqa: E402

from reconstruction.mvp.b4_io import SizeConstraint  # noqa: E402,F401
from reconstruction.mvp.girth_io import parse_girth  # noqa: E402
from reconstruction.mvp.girth_measure import GIRTH_PLANES, girth_structure, soft_girth  # noqa: E402


@pytest.fixture(scope='module')
def foot():
    V, F = half_ellipsoid(125.0, 45.0, 55.0, n_u=160, n_v=60)
    V = V.copy()
    out = fm.measure_foot(V, F, footedness='left')
    Vc, _, z_c, _, _ = fm.measurement_points(V, F, 1.0, 0.5)
    return V, F, out, Vc, max(float(z_c), 0.0)


def _structure(foot, name):
    V, F, out, Vc, z_ref = foot
    return girth_structure(fm, Vc, F, out['planes'][GIRTH_PLANES[name]], float(out['FL']), z_ref)


@pytest.mark.parametrize('name', ['BG', 'IG_GB'])
def test_structure_reproduces_the_exact_girth(foot, name):
    st = _structure(foot, name)
    assert st is not None
    assert st.exact == pytest.approx(foot[2][name], abs=1e-6)


@pytest.mark.parametrize('name', ['BG', 'IG_GB'])
def test_soft_girth_exceeds_the_exact_girth_by_a_small_bias_at_the_measured_mesh(foot, name):
    st = _structure(foot, name)
    value = float(soft_girth(torch.tensor(foot[0], dtype=torch.float64), st))
    assert 0.0 < value - foot[2][name] < 2.0                                # log-sum-exp bias, removed by delta in the fit


@pytest.mark.parametrize('name', ['BG', 'IG_GB'])
def test_gradient_matches_finite_differences(foot, name):
    st = _structure(foot, name)
    V = torch.tensor(foot[0], dtype=torch.float64, requires_grad=True)
    soft_girth(V, st).backward()
    grad = V.grad.numpy()
    used = np.unique(st.edge)
    rng = np.random.default_rng(0)
    for idx in rng.choice(used, size=8, replace=False):
        for axis in range(3):
            if foot[0][idx, axis] <= 1e-9 and axis == 2:
                continue                                                    # z is clamped at the floor
            step = np.zeros_like(foot[0])
            step[idx, axis] = 1e-5
            plus = float(soft_girth(torch.tensor(foot[0] + step, dtype=torch.float64), st))
            minus = float(soft_girth(torch.tensor(foot[0] - step, dtype=torch.float64), st))
            assert grad[idx, axis] == pytest.approx((plus - minus) / 2e-5, abs=1e-5)


def test_widening_the_foot_lengthens_the_ball_girth(foot):
    st = _structure(foot, 'BG')
    V = foot[0].copy()
    wide = V.copy()
    wide[:, 1] *= 1.03                                                      # 3 % wider
    base = float(soft_girth(torch.tensor(V), st))
    assert float(soft_girth(torch.tensor(wide), st)) > base + 1.0           # the section grows by a few mm; the structure stays valid for such a step


def test_soft_girth_tracks_the_exact_girth_under_a_small_deformation(foot):
    st = _structure(foot, 'BG')
    base = float(soft_girth(torch.tensor(foot[0], dtype=torch.float64), st))
    for sy, sz in ((1.0025, 1.0), (1.01, 1.0), (1.0, 1.02), (1.01, 1.02)):
        V = foot[0].copy()
        V[:, 1] *= sy
        V[:, 2] *= sz
        soft = float(soft_girth(torch.tensor(V, dtype=torch.float64), st))
        exact = fm.section_on_plane(V, foot[1], foot[2]['planes']['ball'], float(foot[2]['FL']), z_ref=foot[4])['girth']
        assert soft - base == pytest.approx(exact - foot[2]['BG'], abs=0.05 + 0.02 * abs(exact - foot[2]['BG']))   # the change follows the exact girth (a fixed ordered hull would overshoot by 100 %)


def test_parse_girth_intervals_and_drops():
    entry = {'planes': {'BG': {'G_hat': 260.0, 'sigma_G': 6.1, 'kappa_G': 5.2}, 'IG_GB': {'G_hat': None, 'dropped': 'b4_mask_anomaly'}}}
    parsed = parse_girth(entry)
    c = parsed['constraints']['BG']
    assert (c.lo, c.hi, c.scale()) == pytest.approx((254.8, 265.2, 5.2))
    assert 'IG_GB' not in parsed['constraints']
    assert 'mvp_girth_dropped:IG_GB:b4_mask_anomaly' in parsed['flags'] and 'mvp_girth_dropped' not in parsed['flags']
    dropped = parse_girth({'planes': {'BG': {'G_hat': None, 'dropped': 'b4_mask_anomaly'}, 'IG_GB': {'G_hat': None, 'dropped': 'b4_mask_anomaly'}}})
    assert dropped['constraints'] == {} and dropped['flags'][0] == 'mvp_girth_dropped'
    assert parse_girth({})['flags'][0] == 'mvp_girth_dropped'


def test_contact_grounding_makes_the_girth_independent_of_the_vertical_position(foot):
    from reconstruction.mvp.soft_measure import exact_context
    V, F, out, _, _ = foot
    sunk = V.copy()
    sunk[:, 2] -= 3.0                                                       # a fit that sank 3 mm into the floor
    ctx = exact_context(sunk, F, 'left', fm, girth_names=('BG', 'IG_GB'), ground='contact')
    assert ctx.exact['BG'] == pytest.approx(out['BG'], abs=0.05)
    assert ctx.exact['IG_GB'] == pytest.approx(out['IG_GB'], abs=0.05)
    assert ctx.exact['FL'] == pytest.approx(out['FL'], abs=1e-6) and ctx.exact['FW'] == pytest.approx(out['FW'], abs=1e-6)
    assert ctx.girth['BG'].z_shift == pytest.approx(-3.0, abs=0.1)
    soft = float(soft_girth(torch.tensor(sunk, dtype=torch.float64), ctx.girth['BG']))
    assert 0.0 < soft - ctx.exact['BG'] < 2.0                               # the structure carries the shift (bias of the soft operator only)
    scene = exact_context(sunk, F, 'left', fm, girth_names=('BG',), ground='scene')
    assert scene.exact['BG'] != pytest.approx(out['BG'], abs=0.05)          # the scene floor cuts the sunk mesh: another girth
