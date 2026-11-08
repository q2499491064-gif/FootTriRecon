"""Printable shoe body (task 7): signed-distance construction, bodies, checks, cutting/orientation planning, writers."""
import json

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

from shoe_cavity.printable import JointSpec, PrinterSpec, ShoeStyle, SlicerProfile  # noqa: E402
from shoe_cavity.printable import checks  # noqa: E402
from shoe_cavity.printable.build import build_shoe  # noqa: E402
from shoe_cavity.printable.export import plan_to_json, read_3mf, write_3mf, write_stl  # noqa: E402
from shoe_cavity.printable.plan import align_z, cut_body, make_print_plan, orientation_search, placed_vertices, plan_cuts  # noqa: E402
from shoe_cavity.printable.voxel import Grid, march  # noqa: E402

H = 1.5


@pytest.fixture(scope="module")
def model(base_lattice):
    return build_shoe(base_lattice, ShoeStyle(), h=H)


@pytest.fixture(scope="module")
def parts(model):
    return {b: model.mesh(b) for b in ("upper", "sole")}


def cube(a=10.0, off=(0.0, 0.0, 0.0)):
    x, y, z = (np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * a + off).T
    V = np.c_[x, y, z]
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, F


def box_mesh(lx, ly, lz, h=2.0):
    """Marching-cubes mesh of a box (enough triangles for the planner), lower corner at the origin."""
    g = Grid.from_bounds(np.array([-4.0, -4.0, -4.0]), np.array([lx + 4, ly + 4, lz + 4]), h)
    sd = np.maximum(np.maximum(np.abs(g.X() - lx / 2) - lx / 2, np.abs(g.Y() - ly / 2) - ly / 2), np.abs(g.Z() - lz / 2) - lz / 2)
    sd = np.broadcast_to(sd, g.shape).astype(np.float32)
    return march(sd, g, 0.0, 10.0)


# ------------------------------------------------------------------------------------------------------------------
# style
# ------------------------------------------------------------------------------------------------------------------


def test_style_defaults_validate_and_round_trip(tmp_path):
    st = ShoeStyle()
    assert st.validate() == []
    p = tmp_path / "style.json"
    st.to_json(p)
    assert ShoeStyle.from_json(p) == st
    assert PrinterSpec().usable == (248.0, 248.0, 248.0)


def test_style_rejects_walls_outside_the_hard_range_and_warns_outside_the_recommended_range():
    with pytest.raises(ValueError):
        ShoeStyle(wall_upper=0.8).validate()
    with pytest.raises(ValueError):
        ShoeStyle(edge_mode="somewhere").validate()
    assert ShoeStyle(wall_upper=3.0).validate()  # warning only
    with pytest.raises(KeyError):
        ShoeStyle.from_dict({"nonsense": 1})


# ------------------------------------------------------------------------------------------------------------------
# checks on simple meshes
# ------------------------------------------------------------------------------------------------------------------


def test_mesh_report_cube_and_hole():
    V, F = cube()
    r = checks.mesh_report(V, F)
    assert r["closed"] and r["manifold"] and r["oriented"] and r["shells"] == 1 and r["shell_info"][0]["genus"] == 0
    assert r["volume"] == pytest.approx(1000.0)
    assert not checks.mesh_report(V, F[:-1])["closed"]


def test_self_intersection_detects_overlapping_cubes_only():
    V1, F1 = cube()
    V2, F2 = cube(off=(5.0, 4.0, 3.0))
    both = (np.vstack([V1, V2]), np.vstack([F1, F2 + 8]))
    assert checks.self_intersections(*both)["count"] > 0
    V3, F3 = cube(off=(20.0, 0.0, 0.0))
    far = (np.vstack([V1, V3]), np.vstack([F1, F3 + 8]))
    assert checks.self_intersections(*far)["count"] == 0


def test_overhang_stats_cube_on_the_bed():
    V, F = cube(20.0)
    N, A = checks.face_normals_areas(V, F)
    C = V[F].mean(axis=1)
    st = checks.overhang_stats(N, A, C, np.eye(3), 0.0)
    assert st["bed_contact_mm2"] == pytest.approx(400.0) and st["overhang_45_mm2"] == 0.0
    assert st["bed_hull_mm2"] > 0
    R = align_z(np.array([1.0, 1.0, 1.0]))  # standing on a corner: the three lower faces slope at 54.7° from the horizontal
    zmin = float((V @ R.T)[:, 2].min())
    st = checks.overhang_stats(N, A, C, R, zmin, angles=(45.0, 70.0))
    assert st["bed_contact_mm2"] == 0.0 and st["overhang_45_mm2"] == 0.0 and st["overhang_70_mm2"] == pytest.approx(1200.0)


def test_wall_thickness_of_a_slab():
    g = Grid.from_bounds(np.array([-20.0, -20.0, -4.0]), np.array([20.0, 20.0, 6.0]), 0.5)
    sd = np.maximum(np.abs(g.Z() - 1.0) - 1.0, np.maximum(np.abs(g.X()) - 15.0, np.abs(g.Y()) - 15.0))
    sd = np.broadcast_to(sd, g.shape).astype(np.float32)
    V, F = march(sd, g, 0.0, 10.0)
    r = checks.wall_thickness(V, F, sd, g, 1.2)
    assert r["median"] == pytest.approx(2.0, abs=0.25) and r["fraction_below"] == 0.0
    thin = np.broadcast_to(np.maximum(np.abs(g.Z() - 0.5) - 0.5, np.maximum(np.abs(g.X()) - 15.0, np.abs(g.Y()) - 15.0)), g.shape).astype(np.float32)
    V, F = march(thin, g, 0.0, 10.0)
    assert checks.wall_thickness(V, F, thin, g, 1.2)["fraction_below"] > 0.5  # a 1 mm slab is flagged against 1.2 mm


# ------------------------------------------------------------------------------------------------------------------
# the shoe
# ------------------------------------------------------------------------------------------------------------------


def test_bodies_are_closed_manifold_and_disjoint(model, parts):
    for name, (V, F) in parts.items():
        r = checks.mesh_report(V, F)
        assert r["closed"] and r["manifold"] and r["oriented"] and r["boundary_edges"] == 0, name
        assert r["shells"] == 1, name
    up, so = model.fields["upper"], model.fields["sole"]
    assert int(((up < 0) & (so < 0)).sum()) == 0  # they touch along the glue faces, they do not overlap


def test_shell_inner_face_is_the_optimised_last_and_wall_is_nominal(model, parts, base_lattice):
    V, F = parts["upper"]
    samples = base_lattice.surface_grid(900, 1100).reshape(-1, 3)
    dev = checks.cavity_deviation(V, model.sd_last, model.grid, samples)
    assert dev["n_vertices"] > 1000 and dev["mean"] < 0.5 * H and dev["p99"] < H  # inner face within the grid resolution
    w = checks.wall_thickness(V, F, model.fields["upper"], model.grid, 1.2)
    assert w["median"] == pytest.approx(2.0, abs=0.35) and w["n_below"] == 0


def test_sole_geometry_stacks_and_pocket(model):
    info = model.info
    st = model.style
    assert info["ball_stack"] == st.forefoot_stack
    assert info["drop"] == pytest.approx(info["heel_stack"] - st.forefoot_stack)
    assert 8.0 < info["drop"] < 16.0  # the heel rise of the last
    assert info["min_sole"] >= st.min_sole and model.warnings == []
    # the sole does not enter the last (the foot rests on its top): the last interior is outside both bodies
    inside_last = model.sd_last < -0.5 * H
    assert int(((model.fields["sole"] < 0) & inside_last).sum()) == 0
    assert int(((model.fields["upper"] < 0) & inside_last).sum()) == 0


def test_shell_lower_edge_is_one_plane_in_plane_mode(model, parts):
    V, F = parts["upper"]
    a, b = model.edge_plane
    on_plane = np.abs(V[:, 2] - (a + b * V[:, 0])) < 0.05
    assert on_plane.sum() > 150  # the long sides of the lower edge lie in the print base plane
    assert (V[:, 2] - (a + b * V[:, 0])).min() > -0.05  # nothing below it
    R = align_z(model.base_up("upper"))
    z = (V @ R.T)[:, 2]
    assert (np.abs(z - z.min()) < 0.4).sum() > 250


def test_style_changes_leave_the_cavity_alone(base_lattice, model):
    other = build_shoe(base_lattice, ShoeStyle(collar_height=40.0, wall_upper=2.4, wall_heel_counter=2.8), h=H)
    off = np.rint((other.grid.origin - model.grid.origin) / H).astype(int)  # the grids differ in extent: compare the common nodes
    lo, hi = np.maximum(off, 0), np.minimum(off + np.array(other.grid.shape), np.array(model.grid.shape))
    a = model.sd_last[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    b = other.sd_last[lo[0] - off[0]:hi[0] - off[0], lo[1] - off[1]:hi[1] - off[1], lo[2] - off[2]:hi[2] - off[2]]
    near = np.abs(a) < 2.5  # (the field is exact near the surface; deeper inside it is a bounded approximation)
    assert near.sum() > 10000
    np.testing.assert_allclose(a[near], b[near], atol=1e-4)  # the inner face is the optimised last whatever the style
    assert not np.array_equal(other.fields["upper"], model.fields["upper"])
    Vo, Fo = other.mesh("upper")
    Vm, _ = model.mesh("upper")
    heel = lambda V: V[V[:, 0] < 0.12 * base_lattice.length, 2].max()  # (the top of the shell over the dorsum is not the collar)
    assert heel(Vo) < heel(Vm) - 10.0  # lower collar
    assert Vo[:, 2].max() == pytest.approx(Vm[:, 2].max(), abs=1.0)  # the dorsum covering does not depend on the collar
    assert Vo[:, 2].max() < other.grid.z.max() - 2 * H  # the grid is not cutting the shell off above the dorsum, whatever the collar
    assert checks.mesh_report(Vo, Fo)["closed"]
    w = checks.wall_thickness(*other.mesh("upper"), other.fields["upper"], other.grid, 1.2)
    assert w["median"] == pytest.approx(2.4, abs=0.4)


def test_cavity_offset_shifts_the_inner_face(base_lattice, model):
    off = build_shoe(base_lattice, ShoeStyle(cavity_offset=0.5), h=H)
    d = off.sd_last - model.sd_last
    near = np.abs(model.sd_last) < 5.0
    assert float(np.median(d[near])) == pytest.approx(-0.5, abs=1e-5)


# ------------------------------------------------------------------------------------------------------------------
# planning
# ------------------------------------------------------------------------------------------------------------------


def test_orientation_search_box_and_stability():
    V, F = box_mesh(120.0, 60.0, 30.0)
    r = orientation_search(V, F, PrinterSpec())
    assert r["fits"] and r["stable"] and r["best"]["bed_contact_mm2"] > 0.9 * 120 * 60
    assert r["best"]["overhang_mm2"] < 1.0 and r["best"]["height"] == pytest.approx(30.0, abs=3.0)  # lying flat
    # too long for the plate in any orientation: reported as not fitting
    V, F = box_mesh(380.0, 40.0, 20.0, h=3.0)
    assert not orientation_search(V, F, PrinterSpec())["fits"]


def test_plan_cuts_splits_a_box_that_does_not_fit():
    V, F = box_mesh(300.0, 100.0, 60.0, h=3.0)  # too long even on the diagonal ((300 + 60) / √2 > 248)
    r = plan_cuts(V, F, PrinterSpec(), JointSpec(), window=(0.4, 0.6))
    assert r["study"][0]["feasible_sets"] == 0 and len(r["cuts"]) == 1 and r["stable"]
    assert 100.0 < r["cuts"][0] < 200.0


@pytest.fixture(scope="module")
def small_plan(model):
    return make_print_plan(model, PrinterSpec(volume=(200.0, 200.0, 200.0)), JointSpec(), SlicerProfile())


def test_plan_pieces_fit_are_closed_and_clean(small_plan):
    plan = small_plan
    assert len(plan.cuts["sole"]) == 1 and len(plan.cuts["upper"]) == 1  # a 200 mm cube cannot hold a whole 270 mm sole
    assert abs(plan.cuts["sole"][0] - plan.cuts["upper"][0]) >= 15.0  # staggered seams
    assert len(plan.pieces) == 4
    usable = np.array(plan.printer.usable)
    for p in plan.pieces:
        assert p.orient["fits"] and p.orient["stable"], p.name
        Q = placed_vertices(p, plan.printer)
        assert Q[:, :2].min() >= plan.printer.margin - 1e-6 and Q[:, 2].min() == pytest.approx(0.0, abs=1e-6), p.name
        assert (Q.max(axis=0) <= np.array(plan.printer.volume) - plan.printer.margin + 1e-6).all(), p.name
        r = p.info["mesh"]
        assert r["closed"] and r["manifold"] and r["oriented"] and r["shells"] == 1, p.name
        assert p.info["self_intersections"]["count"] == 0, p.name
        assert p.info["wall"]["n_below"] == 0, p.name
        assert p.info["estimate"]["mass_g"] > 5.0
    assert "cavity" in plan.pieces[2].info and plan.pieces[2].info["cavity"]["p99"] < H
    items = [k for pl in plan.plates for k, *_ in pl]
    assert sorted(items) == [0, 1, 2, 3]


def test_dovetail_pieces_interlock_with_the_clearance(model, small_plan):
    joint = small_plan.joint
    cuts = small_plan.cuts["sole"]
    A, B = cut_body(model, "sole", cuts, joint)
    parent = model.fields["sole"]
    assert int(((A < 0) & (B < 0)).sum()) == 0  # no overlap
    lost = int(((parent < 0) & (A >= 0) & (B >= 0)).sum()) * model.grid.h**3
    total = float((parent < 0).sum()) * model.grid.h**3
    assert 0.0 < lost < 0.01 * total  # the clearance gap costs less than 1 % of the volume
    xs = model.grid.x
    ix = np.nonzero((xs > cuts[0] + 0.5 * joint.depth) & (xs < cuts[0] + joint.depth + 2))[0]
    assert int(((A[ix] < 0)).sum()) > 0  # the tabs of the rear piece reach beyond the cut plane


def test_plan_json_is_serialisable(small_plan):
    s = json.dumps(plan_to_json(small_plan, {"x": 1}), default=float)
    d = json.loads(s)
    assert d["cuts_mm"]["sole"] and len(d["pieces"]) == 4 and d["printer"]["usable"] == [192.0, 192.0, 192.0]
    assert all(p["stable"] for p in d["pieces"]) and all(p["info"]["mesh"]["closed"] for p in d["pieces"])


# ------------------------------------------------------------------------------------------------------------------
# writers
# ------------------------------------------------------------------------------------------------------------------


def test_stl_and_3mf_round_trip(tmp_path):
    V, F = cube(15.0)
    write_stl(tmp_path / "c.stl", V, F)
    raw = np.fromfile(tmp_path / "c.stl", dtype=np.uint8)
    assert len(raw) == 84 + 50 * len(F) and int(np.frombuffer(raw[80:84].tobytes(), "<u4")[0]) == len(F)
    tri = np.frombuffer(raw[84:].tobytes(), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    np.testing.assert_allclose(tri["v"].reshape(-1, 3), V[F].reshape(-1, 3), atol=1e-5)
    nrm = tri["n"]
    cen = tri["v"].mean(axis=1) - V.mean(axis=0)
    assert (np.einsum("ij,ij->i", nrm, cen) > 0).all()  # outward normals
    V2, F2 = cube(8.0, off=(30.0, 0.0, 0.0))
    write_3mf(tmp_path / "p.3mf", [("a", V, F), ("b", V2, F2)])
    back = read_3mf(tmp_path / "p.3mf")
    assert [b[0] for b in back] == ["a", "b"]
    np.testing.assert_allclose(back[1][1], V2, atol=1e-4)
    np.testing.assert_array_equal(back[0][2], F)


# ------------------------------------------------------------------------------------------------------------------
# renderer (figures)
# ------------------------------------------------------------------------------------------------------------------


def test_renderer_draws_meshes_and_scalar_maps():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from shoe_cavity.printable.render import draw_meshes, draw_scalar_mesh

    V, F = box_mesh(40.0, 30.0, 20.0, h=2.0)
    fig, axs = plt.subplots(1, 2)
    draw_meshes(axs[0], [(V, F, (0.3, 0.6, 0.9))], 30, 25, cell=1.0)
    assert len(axs[0].collections) == 1 and len(axs[0].collections[0].get_paths()) > 50
    mappable = draw_scalar_mesh(axs[1], V, F, V[:, 0], 30, 25, "coolwarm", 0.0, 40.0)
    assert mappable.get_clim() == (0.0, 40.0) and len(axs[1].collections) == 1
    plt.close(fig)
