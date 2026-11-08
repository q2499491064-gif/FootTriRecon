import numpy as np
import pytest

from shoe_cavity.foot_dev import synthetic_foot
from shoe_cavity.foot_noise import toe_shape_bias


@pytest.fixture(scope="module")
def foot():
    V, F = synthetic_foot()
    return V, float(V[:, 0].max())


def test_zero_bias_returns_the_mesh_unchanged(foot):
    V, FL = foot
    assert np.array_equal(toe_shape_bias(V, FL), V)


def test_nothing_moves_behind_the_ramp_and_the_toe_part_turns_the_requested_way(foot):
    V, FL = foot
    W = toe_shape_bias(V, FL, shear_deg=6.0)
    behind = V[:, 0] <= 0.72 * FL
    assert np.array_equal(W[behind], V[behind])
    front = V[:, 0] > 0.92 * FL
    assert W[front, 1].mean() > V[front, 1].mean() + 2.0  # towards +y (lateral for the left foot)
    assert np.abs(W[:, 2] - V[:, 2]).max() == 0.0  # heights untouched
    Wn = toe_shape_bias(V, FL, shear_deg=-6.0)
    assert Wn[front, 1].mean() < V[front, 1].mean() - 2.0


def test_the_displacement_grows_smoothly_through_the_ramp(foot):
    V, FL = foot
    W = toe_shape_bias(V, FL, shear_deg=6.0)
    d = np.linalg.norm(W - V, axis=1)
    mid = d[(V[:, 0] > 0.76 * FL) & (V[:, 0] < 0.80 * FL)].max()
    end = d[V[:, 0] > 0.90 * FL].max()
    assert 0.0 < mid < end


def test_tip_shift_moves_the_toe_part_forward_by_the_amount_and_nothing_behind(foot):
    V, FL = foot
    W = toe_shape_bias(V, FL, tip_mm=-3.0)
    assert np.array_equal(W[V[:, 0] <= 0.72 * FL], V[V[:, 0] <= 0.72 * FL])
    far = V[:, 0] >= 0.86 * FL
    assert np.allclose(W[far, 0] - V[far, 0], -3.0)
    assert np.allclose(W[:, 1], V[:, 1])
    assert W[:, 0].max() == pytest.approx(FL - 3.0)
