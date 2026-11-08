import numpy as np
import pytest

from helpers import half_ellipsoid
from shoe_cavity.foot_dev import synthetic_foot
from shoe_cavity.geometry import resample_closed
from shoe_cavity.last_param import (
    LastLattice,
    body_mask,
    bspline_basis,
    fit_lattice,
    fit_section,
    reconstruction_error,
    station_positions,
)
from shoe_cavity.meshio import is_watertight, mesh_volume


def test_bspline_basis_partition_of_unity_and_periodicity():
    t = np.linspace(0, 16, 333, endpoint=False)
    B = bspline_basis(t, 16)
    assert np.allclose(B.sum(1), 1.0) and (B >= -1e-12).all()
    assert np.allclose(bspline_basis(np.array([0.3]), 16), bspline_basis(np.array([16.3]), 16))
    # each point depends on exactly 4 control points
    assert ((B > 1e-12).sum(1) <= 4).all()


def test_station_positions():
    tau, x = station_positions(21, 280.0, "uniform")
    assert np.allclose(x, 14.0 * np.arange(21))
    tau, x = station_positions(21, 280.0, "cosine")
    assert x[0] == 0 and x[-1] == pytest.approx(280.0) and np.all(np.diff(x) > 0)
    assert x[1] < 2.5 and (x[11] - x[10]) > 20  # clustered at the ends
    with pytest.raises(ValueError):
        station_positions(5, 1.0, "nope")


def test_fit_section_ellipse():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    yz = np.c_[40 * np.cos(t), 25 + 25 * np.sin(t)]
    P, d = fit_section(yz, 16)
    assert P.shape == (16, 2) and d["max_err"] < 0.2 and d["nonstar"] == 0
    # control point 0 is at the bottom
    assert P[0, 1] == pytest.approx(yz[:, 1].min(), abs=1.5)


def test_fit_section_orientation_independent():
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    yz = np.c_[30 * np.cos(t), 20 * np.sin(t)]
    P1, _ = fit_section(yz, 16)
    P2, _ = fit_section(yz[::-1], 16)  # clockwise input
    assert np.allclose(P1, P2, atol=1e-6)


def test_fit_section_rounded_rectangle_needs_more_points():
    # a 60 x 40 box with 4 mm corner radius
    from shoe_cavity.geometry import resample_closed as rs

    n = 400
    t = np.linspace(0, 1, n, endpoint=False)
    box = np.array([[-30, 0], [30, 0], [30, 40], [-30, 40]], float)
    pts = np.vstack([box[i] + (box[(i + 1) % 4] - box[i]) * t[:100, None] for i in range(4)])
    e16 = fit_section(pts, 16)[1]["max_err"]
    e32 = fit_section(pts, 32)[1]["max_err"]
    assert e32 < e16 and e32 < 2.0


def test_lattice_on_synthetic_foot_is_accurate_and_closed():
    V, F = synthetic_foot()
    lat = fit_lattice(V, F, 21, 32, "cosine")
    assert lat.P.shape == (21, 32, 3)
    assert np.allclose(lat.P[0], lat.P[0, 0]) and np.allclose(lat.P[-1], lat.P[-1, 0])  # poles
    assert np.allclose(lat.P[10, :, 0], lat.P[10, 0, 0])  # station planes are planar
    Vr, Fr = lat.to_mesh()
    assert is_watertight(Fr) and mesh_volume(Vr, Fr) > 0
    assert mesh_volume(Vr, Fr) == pytest.approx(mesh_volume(V, F), rel=0.01)
    e = reconstruction_error(lat, V, F, n_samples=20000)
    assert e["all_mean"] < 0.3 and e["all_p99"] < 1.5, e


def test_lattice_interpolates_fitted_sections_exactly():
    V, F = synthetic_foot()
    lat = fit_lattice(V, F, 11, 24, "cosine")
    G = lat.surface_grid(n_tau=201, n_t=48)  # τ grid contains the stations (τ = 0.1 k)
    i = 5
    # τ_i = 0.5 -> row 100 ; points on that row lie in the plane x = x_i
    assert np.allclose(G[100][:, 0], lat.P[i, 0, 0], atol=1e-6)
    B = bspline_basis(np.linspace(0, 24, 48, endpoint=False), 24)
    assert np.allclose(G[100], B @ lat.P[i], atol=1e-6)


def test_lattice_save_load_copy(tmp_path):
    V, F = synthetic_foot()
    lat = fit_lattice(V, F, 11, 16, "uniform")
    lat.save(tmp_path / "l.npz")
    r = LastLattice.load(tmp_path / "l.npz")
    assert np.allclose(r.P, lat.P) and r.spacing == "uniform" and r.length == pytest.approx(lat.length)
    c = lat.copy()
    c.P[0, 0, 0] += 1
    assert lat.P[0, 0, 0] != c.P[0, 0, 0]


def test_fit_requires_last_frame():
    V, F = synthetic_foot()
    with pytest.raises(ValueError):
        fit_lattice(V + [5.0, 0, 0], F)


def test_body_mask():
    P = np.array([[10.0, 0, 80], [10, 0, 40], [200, 0, 80]])
    assert body_mask(P, 280.0).tolist() == [False, True, True]
