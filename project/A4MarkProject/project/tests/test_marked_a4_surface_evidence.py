import numpy as np
import pytest
from reconstruction.marked_a4.surface_evidence import predicted_opencv_normals, projected_covariance


def test_network_ours_normal_matches_official_pytorch3d_conversion():
    # Official ours -> P3D flips z; OpenCV -> P3D flips x and y.
    rgb = np.array([[.5, .5, 1.], [1., .5, .5]])
    actual = predicted_opencv_normals(rgb)
    np.testing.assert_allclose(actual, [[0, 0, -1], [-1, 0, 0]])


def test_projection_covariance_preserves_correlated_uncertainty():
    jacobian = np.array([[[2., 1., 0.], [0., 3., 1.]]])
    std = np.array([[.2, .3, .4]])
    actual = projected_covariance(jacobian, std)
    np.testing.assert_allclose(actual, [[[.25, .27], [.27, .97]]])
    assert np.linalg.eigvalsh(actual).min() > 0


def test_nonfinite_uncertainty_is_rejected():
    with pytest.raises(ValueError):
        projected_covariance(np.zeros((1, 2, 3)), np.array([[np.nan, .1, .1]]))
