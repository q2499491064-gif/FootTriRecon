import numpy as np
import pytest

from shoe_cavity.foot_dev import synthetic_foot
from shoe_cavity.foot_noise import toe_shape_bias
from shoe_cavity.forefoot_warp import plan_envelope, warp_forefoot


@pytest.fixture(scope="module")
def case():
    V, F = synthetic_foot()
    FL = float(V[:, 0].max())
    c0 = np.array([0.55 * FL, 0.0])
    photo = plan_envelope(V, F, c0)  # the "photo" of the true foot: ordered medial → toe → lateral
    Vo = toe_shape_bias(V, FL, shear_deg=6.0, tip_mm=-2.0)
    return V, F, FL, photo, Vo


def outline_gap(A, B, FL):
    """rms radial difference of the plan envelopes of two meshes about the same centre (mm)."""
    c = np.array([0.55 * FL, 0.0])
    ra = np.hypot(*(A - c).T)
    rb = np.hypot(*(B - c).T)
    return float(np.sqrt(np.mean((ra - rb) ** 2)))


def test_warp_pulls_the_observed_forefoot_outline_onto_the_photo_outline(case):
    V, F, FL, photo, Vo = case
    W, info = warp_forefoot(Vo, F, photo, 0.5, 3.0, FL)
    assert info.applied and info.iterations >= 1
    assert info.rms_after < 0.35 * info.rms_before
    c = np.array([0.55 * FL, 0.0])
    before = outline_gap(plan_envelope(Vo, F, c), photo, FL)
    after = outline_gap(plan_envelope(W, F, c), photo, FL)
    assert after < 0.35 * before and after < 1.5
    behind = Vo[:, 0] <= 0.55 * FL
    assert np.array_equal(W[behind], Vo[behind])  # nothing moves behind the station where the outline starts
    assert np.array_equal(W[Vo[:, 2] >= 70.0], Vo[Vo[:, 2] >= 70.0])  # nor above the height fade
    assert np.array_equal(W[:, 2], Vo[:, 2])  # horizontal moves only


def test_a_noisy_photo_outline_gets_less_weight(case):
    V, F, FL, photo, Vo = case
    _, tight = warp_forefoot(Vo, F, photo, 0.5, 3.0, FL)
    W, loose = warp_forefoot(Vo, F, photo, 30.0, 3.0, FL)  # σ_photo ≫ σ_mesh: the weight is about 0.01
    assert loose.max_shift < 0.15 * tight.max_shift


def test_unvalidated_outline_changes_nothing(case):
    V, F, FL, photo, Vo = case
    W, info = warp_forefoot(Vo, F, photo, 0.5, 3.0, FL, photo_weight=np.zeros(len(photo)))
    assert not info.applied and np.array_equal(W, Vo)


def test_a_perfect_observed_foot_is_left_alone(case):
    V, F, FL, photo, _ = case
    W, info = warp_forefoot(V, F, photo, 0.5, 3.0, FL)
    assert not info.applied or info.max_shift < 0.5
