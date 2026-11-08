"""Development foot sets of the closed-loop simulation (``foot_sets``): names, seeds, the PLY / STL readers, and the loaders on a UQ scan (skipped without the data repository)."""
import json
import struct

import numpy as np
import pytest

from shoe_cavity import foot_sets as FS
from shoe_cavity.foot_dev import SyntheticFootParams, synthetic_foot
from shoe_cavity.meshio import is_watertight

ALL_FEET = ("0035", "0036", "0037")


def write_binary_stl(path, V, F):
    tri = np.asarray(V, "<f4")[np.asarray(F)]
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80)
        fh.write(struct.pack("<I", len(F)))
        rec = np.zeros(len(F), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        rec["v"] = tri
        fh.write(rec.tobytes())


@pytest.fixture(scope="module")
def mesh():
    return synthetic_foot(SyntheticFootParams(FL=258.0, FW=98.0, IH=70.0))


def test_names_sets_and_seeds():
    assert [FS.set_of(n) for n in ("0035", "uq001", "uq100", "nb01", "nb50")] == ["foot3d", "uq", "uq", "ningbo", "ningbo"]
    for bad in ("", "x1", "uq", "nbx", "f3d_0035"):
        with pytest.raises(KeyError):
            FS.set_of(bad)
    assert FS.foot_seed("0035") == 35 and FS.foot_seed("0048") == 48  # Foot3D draws keep their seeds
    seeds = [FS.foot_seed("%04d" % c) for c in range(35, 49)] + [FS.foot_seed("uq%03d" % p) for p in range(1, 101)] + [FS.foot_seed("nb%02d" % n) for n in range(1, 51)]
    assert len(seeds) == len(set(seeds)) == 14 + 100 + 50


def test_uq_and_ningbo_names_from_the_folders(tmp_path, monkeypatch):
    uq = tmp_path / "UQ_foot"
    uq.mkdir()
    man = [dict(pid="001", loading="fBW", qc_ok=True), dict(pid="001", loading="mBW", qc_ok=True), dict(pid="003", loading="fBW", qc_ok=True),
           dict(pid="002", loading="fBW", qc_ok=False), dict(pid="010", loading="fBW", qc_ok=True)]
    (uq / "manifest.json").write_text(json.dumps(man))
    nb = tmp_path / "ningbo"
    nb.mkdir()
    for n in (10, 2, 1, 50):
        (nb / ("%d.stl" % n)).write_bytes(b"")
    (nb / "readme.txt").write_text("x")
    monkeypatch.setenv("UQ_FOOT_ROOT", str(uq))
    monkeypatch.setenv("NINGBO_DIR", str(nb))
    assert FS.uq_names() == ["uq001", "uq003", "uq010"]
    assert FS.ningbo_names() == ["nb01", "nb02", "nb10", "nb50"]
    assert FS.set_names("uq,ningbo") == ["uq001", "uq003", "uq010", "nb01", "nb02", "nb10", "nb50"]
    assert FS.set_names("foot3d,uq", foot3d=ALL_FEET)[:4] == ["0035", "0036", "0037", "uq001"]
    with pytest.raises(ValueError):
        FS.set_names("asia")


def test_empty_ningbo_folder_is_an_error_not_an_empty_set(tmp_path, monkeypatch):
    monkeypatch.setenv("NINGBO_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        FS.ningbo_names()


def test_resolve_feet(tmp_path, monkeypatch):
    uq = tmp_path / "UQ_foot"
    uq.mkdir()
    (uq / "manifest.json").write_text(json.dumps([dict(pid="001", loading="fBW", qc_ok=True), dict(pid="002", loading="fBW", qc_ok=True)]))
    monkeypatch.setenv("UQ_FOOT_ROOT", str(uq))
    assert FS.resolve_feet(None, None, ALL_FEET) == list(ALL_FEET)  # the default run is unchanged
    assert FS.resolve_feet(None, "0036,uq002", ALL_FEET) == ["0036", "uq002"]
    assert FS.resolve_feet("uq", "uq002,0035", ALL_FEET) == ["uq001", "uq002", "0035"]  # sets first, then single feet, no duplicates
    assert FS.resolve_feet("foot3d,uq", None, ALL_FEET) == list(ALL_FEET) + ["uq001", "uq002"]
    with pytest.raises(KeyError):
        FS.resolve_feet(None, "0035,abc", ALL_FEET)


def test_ningbo_set_leaves_out_the_two_open_meshes(tmp_path, monkeypatch):
    nb = tmp_path / "nb"
    nb.mkdir()
    for n in (1, 7, 47, 50):
        (nb / ("%d.stl" % n)).write_bytes(b"")
    monkeypatch.setenv("NINGBO_DIR", str(nb))
    assert FS.ningbo_names() == ["nb01", "nb07", "nb47", "nb50"]  # the folder as it is
    assert FS.resolve_feet("ningbo", None, ALL_FEET) == ["nb01", "nb50"]  # the set without nb07 and nb47 (not closed meshes)
    assert FS.resolve_feet(None, "nb07", ALL_FEET) == ["nb07"]  # a single foot can still be named


def test_ply_roundtrip(mesh, tmp_path):
    V, F = mesh
    p = tmp_path / "m.ply"
    FS.write_ply(p, V, F)
    V2, F2 = FS.read_ply(p)
    assert np.array_equal(F2, F)
    assert np.abs(V2 - V).max() < 1e-3 * np.abs(V).max()  # float32 vertices


def test_ply_rejects_other_formats(tmp_path):
    p = tmp_path / "a.ply"
    p.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nelement face 0\nend_header\n")
    with pytest.raises(ValueError):
        FS.read_ply(p)


def test_stl_read_and_clean(mesh, tmp_path):
    V, F = mesh
    p = tmp_path / "1.stl"
    write_binary_stl(p, V, F)
    from shoe_cavity.meshio import read_stl

    V2, F2 = FS.clean_mesh(*read_stl(p))
    assert len(F2) == len(F) and is_watertight(F2)
    assert abs(float(np.ptp(V2[:, 0])) - float(np.ptp(V[:, 0]))) < 1e-3 * float(np.ptp(V[:, 0]))


def test_clean_mesh_drops_degenerate_faces_and_unused_vertices():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5], [1, 1, 0.0]])
    F = np.array([[0, 1, 2], [0, 0, 1], [1, 4, 2]])
    V2, F2 = FS.clean_mesh(V, F)
    assert F2.shape == (2, 3) and len(V2) == 4 and np.array_equal(V2[F2[0]], V[[0, 1, 2]])


def test_foreign_names_are_not_read_here():
    with pytest.raises(KeyError):
        FS.read_foot_mesh("0035")


# ---------------------------------------------------------------------------- loaders on a real scan (data repository)


@pytest.fixture(scope="module")
def uq_root():
    root = FS.uq_root()
    if not (root / "manifest.json").exists() or not (root / "meshes" / "001_fBW.ply").exists():
        pytest.skip("UQ foot meshes not available (data repository UQ_foot/, or UQ_FOOT_ROOT)")
    return root


def test_uq_loader_matches_the_truth_table(uq_root):
    fi = FS.load_foot("uq001")
    tg = fi.targets()
    assert fi.watertight and fi.frame.mirrored  # a right foot, mirrored into the canonical left-foot frame
    truth = uq_root.parent / "derived" / "uq_foot" / "truth.json"
    if truth.exists():
        row = next(r for r in json.loads(truth.read_text())["scans"] if r["sid"] == "001_fBW")
        assert abs(float(tg.FL) - row["FL"]) < 0.5 and abs(float(tg.FW) - row["FW"]) < 0.5
    assert 200.0 < float(tg.FL) < 320.0


def test_ningbo_loader_on_an_stl_stand_in(uq_root, tmp_path, monkeypatch):
    V, F = FS.read_foot_mesh("uq001")
    write_binary_stl(tmp_path / "7.stl", V, F)
    monkeypatch.setenv("NINGBO_DIR", str(tmp_path))
    assert FS.ningbo_names() == ["nb07"]
    a, b = FS.load_foot("nb07"), FS.load_foot("uq001")
    assert a.watertight and a.frame.mirrored
    assert abs(float(a.targets().FL) - float(b.targets().FL)) < 0.05 and abs(float(a.targets().FW) - float(b.targets().FW)) < 0.05
    assert np.abs(a.V.max(axis=0) - b.V.max(axis=0)).max() < 0.05


def test_ground_modes_and_open_meshes(uq_root, tmp_path, monkeypatch):
    c, s = FS.load_foot("uq001", "contact"), FS.load_foot("uq001", "scene")
    assert abs(float(c.targets().FL) - float(s.targets().FL)) < 1.0
    with pytest.raises(ValueError):
        FS.load_foot("uq001", "floor")
    V, F = FS.read_foot_mesh("uq001")
    write_binary_stl(tmp_path / "3.stl", V, F[:-40])  # 40 missing faces: not closed
    monkeypatch.setenv("NINGBO_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        FS.load_foot("nb03")
