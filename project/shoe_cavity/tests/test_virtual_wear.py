"""Verification tools of the wrap design (scripts/virtual_wear_3d.py, scripts/section_fe.py): the mesh closing and the wall finite element against closed forms."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("skfem")
pytest.importorskip("mapbox_earcut")
pytest.importorskip("shapely")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import section_fe as F  # noqa: E402
import virtual_wear_3d as V  # noqa: E402


def test_closed_foot_caps_an_open_sole():
    import trimesh

    s = trimesh.creation.icosphere(subdivisions=3, radius=40.0)
    keep = s.vertices[s.faces].mean(axis=1)[:, 2] > -25.0  # cut the bottom off: one open boundary loop
    open_mesh = trimesh.Trimesh(s.vertices, s.faces[keep], process=True)
    assert not open_mesh.is_watertight
    capped = V.closed_foot(np.asarray(open_mesh.vertices), np.asarray(open_mesh.faces))
    assert capped.is_watertight and capped.volume > 0


def test_ring_stiffness_matches_the_thin_ring_formula():
    """Closed ring, uniform interference δ0 pushing through the soft-tissue spring: the FE stiffness is the series of the plane-strain ring stiffness E h /((1−ν²) R²)
    and the tissue spring, to a few per cent (thick-wall correction); the project's κ formula (E h / R², no ν) is 5–10 % softer."""
    R, E, h, nu, k_t = 37.5, 1.0, 2.0, 0.35, 8.0
    th = np.linspace(0, 2 * np.pi, int(2 * np.pi * R), endpoint=False)
    P = np.c_[R * np.cos(th), R * np.sin(th)]
    N = np.c_[np.cos(th), np.sin(th)]
    st = F.solve_section(P, N, np.ones(len(P), bool), None, E, h, nu, k_t, None, uniform=2.0)
    k_fe = float((st["p"] * st["w"]).sum() / st["w"].sum() / 2.0)  # kPa/mm
    k_ring = E / (1 - nu**2) * h / R**2 * 1e3
    k_series = 1.0 / (1.0 / k_ring + 1.0 / k_t)
    assert abs(k_fe / k_series - 1.0) < 0.08


def test_contact_pressure_only_where_the_foot_is_inside_the_wall():
    from shapely.geometry import Point

    R = 37.5
    th = np.linspace(0, 2 * np.pi, int(2 * np.pi * R), endpoint=False)
    P = np.c_[R * np.cos(th), R * np.sin(th)]
    N = np.c_[np.cos(th), np.sin(th)]
    foot = Point(0.0, 0.0).buffer(R - 3.0, 128)  # smaller than the cavity: nothing touches
    st = F.solve_section(P, N, np.ones(len(P), bool), lambda q: F.depth_into(foot, q), 1.0, 2.0, 0.35, 8.0, None)
    assert float(np.abs(st["p"]).max()) == 0.0
    foot = Point(0.0, 0.0).buffer(R + 1.0, 128)  # 1 mm interference all round
    st = F.solve_section(P, N, np.ones(len(P), bool), lambda q: F.depth_into(foot, q), 1.0, 2.0, 0.35, 8.0, None)
    p = st["p"].ravel()
    assert 0.5 < p.mean() < 3.0 and p.std() < 0.2 * p.mean()
