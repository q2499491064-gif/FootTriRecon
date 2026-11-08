"""Task 9b helpers: the σ family of the experiment and the interpolation of the summary (the designs themselves are slow)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hetero_sigma_experiment as H  # noqa: E402
from shoe_cavity.chance import Posterior  # noqa: E402


def base_post():
    names = ("FL", "FW", "BG", "IG", "IH", "HW", "BW", "IG_GB", "TH", "BH", "HPH")
    sd = np.array([1.2, 1.5, 2.69, 2.69, 2.06, 1.5, 1.5, 2.67, 2.06, 2.06, 2.06])
    C = 0.5 * np.ones((11, 11)) + 0.5 * np.eye(11)
    return Posterior(names, np.arange(11.0), np.outer(sd, sd) * C)


def rms_rows(p):
    sd = np.sqrt(np.diag(p.cov))
    return float(np.sqrt(np.mean([sd[p.names.index(n)] ** 2 for n in H.ROWS])))


def test_family_keeps_the_rms_and_changes_the_spread():
    b = base_post()
    p0, p1, p2 = (H.make_post(b, h) for h in (0.0, 1.0, 2.0))
    sd = lambda p: np.sqrt(np.diag(p.cov))
    assert np.ptp(sd(p0)) == pytest.approx(0.0, abs=1e-12)  # equal σ in every row
    np.testing.assert_allclose(sd(p1)[[b.names.index(n) for n in H.ROWS]], sd(b)[[b.names.index(n) for n in H.ROWS]], rtol=1e-9)  # h = 1: the assumed σ
    assert rms_rows(p0) == pytest.approx(rms_rows(b)) and rms_rows(p2) == pytest.approx(rms_rows(b))  # the overall level is the same
    assert np.ptp(sd(p2)) > np.ptp(sd(p1)) > np.ptp(sd(p0))
    assert np.allclose(p0.mean, b.mean) and p0.samples is None


def test_correlation_is_equicorrelation():
    p = H.make_post(base_post(), 1.0, rho=0.9)
    sd = np.sqrt(np.diag(p.cov))
    R = p.cov / np.outer(sd, sd)
    np.testing.assert_allclose(R[np.triu_indices(11, 1)], 0.9, atol=1e-12)
    np.linalg.cholesky(p.cov)  # positive definite


def test_crossing():
    x, y = [1.0, 2.0, 3.0, 4.0], [0.5, 0.1, 0.02, 0.0]
    assert H.crossing(x, y, 0.05) == pytest.approx(2.0 + (np.log(0.1) - np.log(0.05)) / (np.log(0.1) - np.log(0.02)))
    assert H.crossing(x, y, 0.0) == pytest.approx(4.0)  # reached only at the last point
    assert H.crossing(x, y, 0.9) == pytest.approx(1.0)  # starts below the target
    assert H.crossing([1.0, 2.0], [0.5, 0.4], 0.01) is None
    assert H.crossing([4.0, 3.0, 2.0, 1.0], [0.0, 0.02, 0.1, 0.5], 0.05) == H.crossing(x, y, 0.05)  # order of the points does not matter
