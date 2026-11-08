"""Helpers of the v3 part A render experiment: streams, correlated edge noise, exact silhouettes and polygon fill, mirroring, summary statistics, jackknife+ intervals.
Synthetic inputs only (no scan, photograph or per-person value)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import v3a_analyze as A  # noqa: E402
import v3a_models as M  # noqa: E402
import v3a_render as R  # noqa: E402


def uv_sphere(r, centre, n_lat=40, n_lon=80):
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat + 1)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    V = [np.array([0.0, 0.0, -r])]
    for la in lat[1:-1]:
        V += [np.array([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)]) for lo in lon]
    V.append(np.array([0.0, 0.0, r]))
    V = np.array(V) + centre
    F = []
    for lo in range(n_lon):
        F.append([0, 1 + (lo + 1) % n_lon, 1 + lo])
    for la in range(n_lat - 2):
        for lo in range(n_lon):
            a, b = 1 + la * n_lon + lo, 1 + la * n_lon + (lo + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            F += [[a, b, c], [b, d, c]]
    top = len(V) - 1
    for lo in range(n_lon):
        F.append([top, 1 + (n_lat - 2) * n_lon + lo, 1 + (n_lat - 2) * n_lon + (lo + 1) % n_lon])
    return V, np.array(F)


def test_stream_is_deterministic_and_tag_sensitive():
    a = R.stream(0, 'uq_fBW', '001', 'c5/x').normal(size=4)
    b = R.stream(0, 'uq_fBW', '001', 'c5/x').normal(size=4)
    c = R.stream(0, 'uq_fBW', '002', 'c5/x').normal(size=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_arc_noise_has_requested_sd_and_correlation_length():
    rng = np.random.default_rng(0)
    total, corr = 8000.0, 15.0
    s = np.arange(0.0, total, 0.25)
    z = R.arc_noise(s, total, 1.0, corr, rng)
    assert z.std() == pytest.approx(1.0, rel=0.02)
    lag = int(round(2 * corr / 0.25))                       # Gaussian filter of sigma corr: autocorrelation exp(-d^2 / (4 corr^2)) = exp(-1) at d = 2 corr
    r = np.corrcoef(z[:-lag], z[lag:])[0, 1]
    assert r == pytest.approx(np.exp(-1.0), abs=0.08)


def test_mirror_flips_x_and_keeps_faces_outward():
    V, F = uv_sphere(10.0, np.array([3.0, 0.0, 0.0]), 8, 12)
    V2, F2 = R.mirror(V, F)
    assert np.allclose(V2[:, 0], -V[:, 0]) and np.allclose(V2[:, 1:], V[:, 1:])
    c = V2.mean(0)
    n2 = np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]])
    out = np.einsum('ij,ij->i', n2, V2[F2].mean(1) - c)
    n1 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out1 = np.einsum('ij,ij->i', n1, V[F].mean(1) - V.mean(0))
    assert np.sign(out).tolist() == np.sign(out1).tolist()          # the winding is swapped with the mirroring, so the normals keep pointing out


def test_exact_mask_of_a_ball_has_the_projected_area():
    r, zc = 20.0, 300.0
    V, F = uv_sphere(r, np.array([0.0, 0.0, zc]), 40, 80)
    cam = dict(K=[[600.0, 0, 239.5], [0, 600.0, 319.5], [0, 0, 1]], R=np.eye(3).tolist(), t=[0.0, 0.0, 0.0], image_size=[480, 640])
    mask, cov = R.exact_mask(V, F, cam, 4)
    area = float((mask > 0).sum())
    # perspective projection of a ball: an ellipse of semi-axis f * r / sqrt(zc^2 - r^2) on the axis
    rad = 600.0 * r / np.sqrt(zc ** 2 - r ** 2)
    assert area == pytest.approx(np.pi * rad ** 2, rel=0.01)


def test_fill_polygon_exact_follows_the_pixel_centre_convention():
    uv = np.array([[9.5, 9.5], [30.5, 9.5], [30.5, 20.5], [9.5, 20.5]])             # edges on pixel boundaries: the pixels with centres 10..30 x 10..20
    m = R.fill_polygon_exact(uv, (64, 64), 4)
    assert m.shape == (64, 64) and (m > 0).sum() == pytest.approx(21 * 11, abs=8)
    assert m[15, 20] == 255 and m[15, 5] == 0 and m[5, 20] == 0


def test_metrics_and_bootstrap_intervals():
    rng = np.random.default_rng(1)
    err = rng.normal(0.2, 0.7, 400)
    subj = np.repeat(np.arange(80), 5)
    m = A.metrics(err, subj)
    assert m['bias'] == pytest.approx(err.mean()) and m['sd'] == pytest.approx(err.std(ddof=1))
    assert m['bias_ci95'][0] < m['bias'] < m['bias_ci95'][1] and m['sd_ci95'][0] < m['sd'] < m['sd_ci95'][1]
    assert m['loa_hi'] - m['loa_lo'] == pytest.approx(2 * 1.96 * m['sd'])
    assert A.metrics(np.array([np.nan, 1.0]))['n'] == 1


def test_jackknife_plus_covers_exchangeable_data():
    rng = np.random.default_rng(2)
    hits, n_tr = [], 60
    for _ in range(300):
        res = np.abs(rng.normal(0, 1.0, n_tr))
        lo, hi = M.jackknife_plus(np.zeros(n_tr), res, 0.10)                  # every leave-one-out model predicts 0 at the test point
        hits.append(lo <= rng.normal(0, 1.0) <= hi)
    assert np.mean(hits) > 0.86
    lo, hi = M.jackknife_plus(np.zeros(5), np.ones(5), 0.1)
    assert np.isnan(lo) and np.isnan(hi)                                      # fewer than 10 training runs: no interval


def test_baseline_intervals_exclude_the_own_subject():
    rng = np.random.default_rng(3)
    subj = np.repeat(np.arange(40), 5)
    y = rng.normal(0, 1.0, len(subj))
    lo, hi = A.baseline_intervals(np.zeros(len(y)), y, subj, 0.10)
    assert np.all(np.isfinite(lo)) and np.all(hi > lo)
    assert A.coverage(y, lo, hi) > 0.82
    y2 = y.copy()
    y2[subj == 0] = 1e6                                                       # a wild subject must not widen its own interval, only the others'
    lo2, hi2 = A.baseline_intervals(np.zeros(len(y)), y2, subj, 0.10)
    assert np.allclose(hi2[subj == 0], hi[subj == 0])


def test_candidate2_features_are_a_finite_vector():
    rec = dict(heel_centre_z=24.0, heel_rho=30.0, hull_rear=[1.0, 2.0, 3.0], heel_width=[40.0, 50.0, 55.0], obs_sP_median=2.0, obs_sP_min=0.0, obs_sP_max=10.0)
    f = M.features(rec)
    assert f.shape == (len(M.FEATURES),) and np.all(np.isfinite(f)) and f[2] == 1.0 and f[7] == 55.0
