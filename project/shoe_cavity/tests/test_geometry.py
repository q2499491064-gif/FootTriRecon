import numpy as np
import pytest

from helpers import box, half_ellipsoid
from shoe_cavity.geometry import (
    MeshDistance,
    bidirectional_distance,
    closest_point_on_triangles,
    grid_to_mesh,
    hull_perimeter,
    plane_section,
    polygon_area,
    resample_closed,
)
from shoe_cavity.meshio import (
    face_areas,
    is_watertight,
    mesh_volume,
    mirror_mesh,
    read_mesh,
    read_obj,
    read_stl,
    subdivide,
    write_obj,
)


def test_box_section_is_rectangle():
    V, F = box(250, 100, 60)
    loops = plane_section(V, F, [125.0, 0, 0], [1, 0, 0])
    assert len(loops) == 1 and loops[0].closed
    yz = loops[0].points[:, 1:3]
    assert np.ptp(yz[:, 0]) == pytest.approx(100) and np.ptp(yz[:, 1]) == pytest.approx(60)
    assert abs(polygon_area(yz)) == pytest.approx(6000)
    assert loops[0].length() == pytest.approx(320)


def test_section_through_vertices_does_not_break():
    V, F = box(250, 100, 60, max_edge=250)  # coarse: plane x = 0 contains vertices
    for x in (0.0, 250.0, 125.0):
        plane_section(V, F, [x, 0, 0], [1, 0, 0])  # must not raise


def test_ellipsoid_volume_and_watertight():
    V, F = half_ellipsoid(closed=True)
    assert is_watertight(F)
    assert mesh_volume(V, F) == pytest.approx(2 / 3 * np.pi * 130 * 50 * 60, rel=2e-3)
    assert face_areas(V, F).min() >= 0


def test_hull_perimeter_square_and_circle():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    assert hull_perimeter(sq) == pytest.approx(4.0)
    t = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    assert hull_perimeter(np.c_[np.cos(t), np.sin(t)]) == pytest.approx(2 * np.pi, rel=1e-4)


def test_resample_closed_keeps_perimeter_and_count():
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    p = np.c_[10 * np.cos(t), 10 * np.sin(t)]
    q = resample_closed(p, 200)
    assert len(q) == 200
    d = np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1)
    assert d.sum() == pytest.approx(2 * np.pi * 10, rel=2e-3)


def test_closest_point_triangle_cases():
    a, b, c = (np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]]))
    cases = {  # point -> expected closest
        (0.2, 0.2, 1.0): (0.2, 0.2, 0.0),  # face interior
        (-1.0, -1.0, 0.0): (0.0, 0.0, 0.0),  # vertex A
        (2.0, -1.0, 0.0): (1.0, 0.0, 0.0),  # vertex B
        (-1.0, 2.0, 0.0): (0.0, 1.0, 0.0),  # vertex C
        (0.5, -1.0, 0.0): (0.5, 0.0, 0.0),  # edge AB
        (-1.0, 0.5, 0.0): (0.0, 0.5, 0.0),  # edge AC
        (1.0, 1.0, 0.0): (0.5, 0.5, 0.0),  # edge BC
    }
    for p, want in cases.items():
        got = closest_point_on_triangles(np.array([p]), a, b, c)[0]
        assert np.allclose(got, want), (p, got, want)


def test_mesh_distance_matches_brute_force():
    V, F = box(40, 30, 20, max_edge=2.5)  # uniform triangles, like the scan / last meshes
    rng = np.random.default_rng(0)
    P = rng.uniform([-30, -45, -20], [70, 45, 40], size=(300, 3))
    d = MeshDistance(V, F, k=24).distance(P)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ref = np.empty(len(P))
    for i, p in enumerate(P):
        cp = closest_point_on_triangles(np.broadcast_to(p, a.shape).copy(), a, b, c)
        ref[i] = np.linalg.norm(cp - p, axis=1).min()
    assert np.abs(d - ref).max() < 1e-6


def test_bidirectional_distance_of_identical_and_offset_meshes():
    V, F = box(40, 30, 20, max_edge=2.5)
    r0 = bidirectional_distance(V, F, V, F, n=5000)
    assert r0["max"] < 1e-8
    r1 = bidirectional_distance(V, F, V + [0.0, 0.0, 1.0], F, n=5000)
    assert 0.3 < r1["mean"] < 1.0 and r1["max"] <= 1.0 + 1e-9


def test_subdivide_edge_length_and_area():
    V, F = box(10, 10, 10, max_edge=100)
    A0 = face_areas(V, F).sum()
    V2, F2 = subdivide(V, F, 2.0)
    e = np.concatenate([F2[:, [0, 1]], F2[:, [1, 2]]])
    assert np.linalg.norm(V2[e[:, 0]] - V2[e[:, 1]], axis=1).max() <= 2.0 + 1e-9
    assert face_areas(V2, F2).sum() == pytest.approx(A0) and is_watertight(F2)


def test_obj_stl_roundtrip(tmp_path):
    V, F = half_ellipsoid(n_alpha=21, n_beta=24)
    write_obj(tmp_path / "m.obj", V, F)
    V2, F2 = read_mesh(tmp_path / "m.obj")
    assert np.allclose(V, V2, atol=1e-5) and (F == F2).all()
    # binary STL
    tri = V[F].astype("<f4")
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tri
    with open(tmp_path / "m.stl", "wb") as fh:
        fh.write(b"\0" * 80 + np.uint32(len(F)).tobytes() + rec.tobytes())
    V3, F3 = read_stl(tmp_path / "m.stl")
    assert len(F3) == len(F) and len(V3) == len(np.unique(F)) and is_watertight(F3)
    assert mesh_volume(V3, F3) == pytest.approx(mesh_volume(V, F), rel=1e-5)


def test_mirror_keeps_outward_orientation():
    V, F = half_ellipsoid(n_alpha=31, n_beta=40)
    Vm, Fm = mirror_mesh(V, F, axis=1)
    assert mesh_volume(Vm, Fm) == pytest.approx(mesh_volume(V, F))


def test_grid_to_mesh_is_closed_and_consistently_oriented():
    t = np.linspace(0, np.pi, 30)
    s = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    G = np.stack([np.cos(t)[:, None] * np.ones(40), np.sin(t)[:, None] * np.cos(s), np.sin(t)[:, None] * np.sin(s)], -1)
    V, F = grid_to_mesh(G)
    assert is_watertight(F) and mesh_volume(V, F) > 0
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    k, rk = e[:, 0] * len(V) + e[:, 1], e[:, 1] * len(V) + e[:, 0]
    assert np.isin(k, rk).all()  # every directed edge has its reverse -> consistent orientation
