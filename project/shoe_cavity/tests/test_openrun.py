"""Tests on the real Open Run EU 42 last (skipped if the STL is not available)."""
import numpy as np
import pytest

from shoe_cavity.geometry import plane_section
from shoe_cavity.last_features import last_key_quantities, last_style
from shoe_cavity.last_param import fit_lattice, reconstruction_error
from shoe_cavity.meshio import is_watertight, mesh_volume, read_stl
from shoe_cavity.openrun import (
    OPENRUN_LAST_SHA256,
    defeature_openrun,
    load_openrun_last,
    native_to_last_frame,
    sha256_file,
)


def test_stl_is_the_verified_file(openrun_path):
    assert sha256_file(openrun_path) == OPENRUN_LAST_SHA256
    V, F = read_stl(openrun_path)
    assert len(F) == 116744 and is_watertight(F)
    assert np.ptp(V, axis=0) == pytest.approx([105.41, 279.93, 102.14], abs=0.01)


def test_defeature_removes_tooling_features_only(openrun_path):
    V, F = read_stl(openrun_path)
    V2, F2 = defeature_openrun(V, F)
    assert is_watertight(F2)
    dv = mesh_volume(V2, F2) - mesh_volume(V, F)
    assert 3000 < dv < 4000  # pin hole π·5.2²·≈41 mm ≈ 3.4e3 mm³ (dimples add ≈ 50 mm³)
    # sections through the former pin hole / dimples are single loops now
    for z in (75.0, 90.0, 100.0):
        assert len(plane_section(V2, F2, [0, 0, z], [0, 0, 1])) == 1
    assert len(plane_section(V2, F2, [0, 67.4, 0], [0, 1, 0])) == 1
    # outer shape is unchanged: bounding box identical except the (removed) deepest point of a sole dimple
    assert np.allclose(V2.max(0), V.max(0)) and np.allclose(V2.min(0)[:2], V.min(0)[:2])
    assert 5.0 < V.min(0)[2] < V2.min(0)[2] < 10.0


def test_last_frame(openrun_last):
    W, F, fr = openrun_last
    assert W.min(0)[0] == pytest.approx(0.0, abs=1e-9) and W.min(0)[2] == pytest.approx(0.0, abs=1e-9)
    assert fr.length == pytest.approx(280.55, abs=0.05) and fr.alpha_deg == pytest.approx(-3.07, abs=0.01)
    assert mesh_volume(W, F) > 0  # proper rotation keeps orientation
    assert np.allclose(fr.invert(fr.apply(W[:5])), W[:5])


def test_last_is_a_left_foot_last(openrun_last):
    """Ball widest points: lateral (+y) at ≈ 0.62–0.72 L (5th MT head), medial (−y) at ≈ 0.72–0.80 L (1st MT head)."""
    W, F, fr = openrun_last
    low = W[W[:, 2] < 40]
    L = fr.length
    x_lat = low[np.argmax(low[:, 1]), 0] / L
    x_med = low[np.argmin(low[:, 1]), 0] / L
    assert 0.62 < x_lat < 0.72 and 0.72 < x_med < 0.80 and x_med > x_lat


def test_lattice_meets_accuracy_target_with_32_control_points(openrun_last):
    W, F, fr = openrun_last
    lat = fit_lattice(W, F, 21, 32, "cosine")
    e = reconstruction_error(lat, W, F, n_samples=40000)
    assert e["recon_watertight"]
    assert e["body_p99"] < 0.3 and e["body_mean"] < 0.1, e
    assert abs(e["recon_volume"] / mesh_volume(W, F) - 1) < 0.005


def test_lattice_preserves_style_invariants_and_key_quantities(openrun_last):
    W, F, fr = openrun_last
    lat = fit_lattice(W, F, 21, 32, "cosine")
    Vr, Fr = lat.to_mesh()
    a, b = last_key_quantities(W, F), last_key_quantities(Vr, Fr)
    for k in ("L", "ball_width", "ball_girth", "ball_height", "instep_girth", "instep_height", "heel_width"):
        assert abs(b[k] - a[k]) < 0.3, (k, a[k], b[k])
    s, t = last_style(W, F), last_style(Vr, Fr)
    for k in ("heel_rise", "toe_spring", "max_width"):
        assert abs(getattr(t, k) - getattr(s, k)) < 0.3, k
    assert abs(t.pitch_deg - s.pitch_deg) < 0.05
    for p in ("90", "95", "98"):
        assert abs(t.toe_width_ratio[p] - s.toe_width_ratio[p]) < 0.01
