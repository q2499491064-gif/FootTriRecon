"""File contract foot-input-v1.1: the ``girth_estimates`` block, ``std_source_kind`` and the versions (decision thread 2026-10-19)."""
import json
import logging
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from shoe_cavity.chance import Posterior
from shoe_cavity.contract import (
    ContractBlocked,
    ContractError,
    UncertaintyModel,
    assumed_uncertainty,
    load_foot_input,
    measure_from_features,
    parse_girth_estimates,
    save_foot_input,
    validate_measure,
)
from shoe_cavity.foot_dev import random_pose, synthetic_foot
from shoe_cavity.foot_features import canonicalize, extract_features
from shoe_cavity.foot_measure import SPEC_VERSION
from shoe_cavity.quality import BLOCK, IGNORE, WARN, assess

NAMES = ("FL", "FW", "BG", "IG", "IH", "HW", "BW", "IG_GB")
STD = {"BG": 6.170, "IG_GB": 7.931}
CORR = {"BG,IG_GB": 0.46, "BG,FL": -0.13, "BG,FW": 0.45, "IG_GB,FL": -0.01, "IG_GB,FW": 0.32}


@pytest.fixture(scope="module")
def foot():
    return synthetic_foot()


@pytest.fixture(scope="module")
def clean(foot):
    m = measure_from_features(extract_features(*foot, axis="given"), "left", "canonical")
    m["qc"] = {"flags": [], "floor_offset": 0.0}
    if m.get("BW") is None or m.get("IG_GB") is None:
        pytest.skip("the synthetic measure lacks BW / IG_GB")
    return m


def block(m, **kw):
    """A girth_estimates block as part 1 writes it: Ĝ differs from the mesh numbers (BG +4, IG_GB −9 mm)."""
    b = {
        "model": "uq-fbw-m1", "spec_version": "spec-v2.5", "provenance": "dev_estimate", "includes_intrinsics": False, "bias_mode": "sigma",
        "BG": {"value": m["BG"] + 4.0, "std": STD["BG"], "bias": 0.0, "source": "b4_regression", "inputs": {"W": 100.0, "H": 50.0, "H_prime": 50.0}},
        "IG_GB": {"value": m["IG_GB"] - 9.0, "std": STD["IG_GB"], "bias": 0.0, "source": "b4_regression", "inputs": {"W": 85.0, "H_prime": 80.0}},
        "corr": dict(CORR),
    }
    b.update(kw)
    return b


def with_block(clean, b=None, **kw):
    return {**deepcopy(clean), "contract_version": "foot-input-v1.1", "girth_estimates": b if b is not None else block(clean, **kw)}


def unc_v11(names=NAMES, rho=0.5):
    """What the exporter writes: B4 for FL / FW / BW, the regression for BG and IG_GB (the correlations of the block in the matrix), the rest assumed."""
    u = assumed_uncertainty(names=names, rho=rho)
    u, _ = u.with_girth_estimates({q: {"std": STD[q], "bias": 0.0} for q in STD}, {tuple(k.split(",")): v for k, v in CORR.items()})  # (part 1 repairs the matrix the same way)
    kinds = {n: "assumed" for n in names} | {"FL": "b4", "FW": "b4", "BW": "b4", "BG": "regression", "IG_GB": "regression"}
    text = {n: "assumed" for n in names} | {"FL": "b4 constrained", "FW": "b4 constrained", "BW": "FW (BW follows FW)", "BG": "regression: UQ fBW m1", "IG_GB": "regression: UQ fBW m1"}
    return replace(u, provenance="measured", components=("intrinsics",), std_source=text, std_source_kind=kinds, version="uncertainty-v1.1")


def write(tmp_path, foot, m, unc):
    V, F = foot
    save_foot_input(tmp_path, V, F, m, unc)
    return tmp_path


def items(disp):
    """The decisions without the intrinsics note (the exporter's IG_GB σ is a regression, so the loader adds the fx term: an ignore-level decision of its own)."""
    return [d.item for d in disp.decisions if d.item != "intrinsics"]


def level(disp, item):
    got = [d.level for d in disp.decisions if d.item == item]
    assert len(got) == 1, (item, [d.item for d in disp.decisions])
    return got[0]


# ---------------------------------------------------------------------------------------------- the block

def test_a_valid_block_is_parsed(clean):
    p = parse_girth_estimates(with_block(clean, planes={"ball": {"origin": [1, 2, 3], "normal": [0, 2, 0]}, "ig_gb": {"origin": [0, 0, 0], "normal": [0, 0, 1]}, "other": 5}))
    assert set(p["rows"]) == {"BG", "IG_GB"} and p["rows"]["BG"]["std"] == STD["BG"] and p["includes_intrinsics"] is False
    assert p["corr"][("BG", "IG_GB")] == 0.46 and p["corr"][("IG_GB", "FW")] == 0.32 and len(p["corr"]) == 5
    assert p["planes"]["ball"]["normal"] == [0.0, 1.0, 0.0] and set(p["planes"]) == {"ball", "ig_gb"}  # normals normalised, unknown keys ignored
    assert parse_girth_estimates(clean) is None  # no block: the first contract
    only = parse_girth_estimates(with_block(clean, b={"model": "x", "BG": block(clean)["BG"]}))  # one plane without a usable section is left out
    assert set(only["rows"]) == {"BG"} and only["corr"] == {}


@pytest.mark.parametrize(
    "edit,match",
    [
        (lambda b: b.update(includes_intrinsics="no"), "includes_intrinsics"),
        (lambda b: b["BG"].update(value=2.65), "BG.value"),  # metres
        (lambda b: b["BG"].update(value=float("nan")), "BG.value"),
        (lambda b: b["IG_GB"].update(std=0.0), "std"),
        (lambda b: b["IG_GB"].update(std=-1.0), "std"),
        (lambda b: b["BG"].update(bias="0"), "bias"),
        (lambda b: b["BG"].update(flags="height_steep_view"), "flags"),
        (lambda b: b.update(BG=[1, 2]), "must be an object"),
        (lambda b: b["corr"].update({"BG,NOPE": 0.1}), "corr"),
        (lambda b: b["corr"].update({"BG,BG": 0.1}), "corr"),
        (lambda b: b["corr"].update({"BG,FL": 1.5}), "corr"),
        (lambda b: b["corr"].update({"FL,BG": 0.3}), "different values"),
        (lambda b: b.update(planes={"ball": {"origin": [0, 0, 0]}}), "planes.ball"),
        (lambda b: b.update(planes={"ball": {"origin": [0, 0, 0], "normal": [0, 0, 0]}}), "normal non-zero"),
    ],
)
def test_a_malformed_block_is_refused(clean, edit, match):
    b = block(clean)
    edit(b)
    with pytest.raises(ContractError, match=match):
        validate_measure(with_block(clean, b))
    validate_measure(with_block(clean))
    with pytest.raises(ContractError, match="girth_estimates must be an object"):
        validate_measure({**clean, "girth_estimates": [1]})
    with pytest.raises(ContractError, match="contract_version"):
        validate_measure({**clean, "contract_version": 1.1})


# ---------------------------------------------------------------------------------------------- the loader

def test_the_estimates_replace_the_numbers_and_the_uncertainty_rows(tmp_path, foot, clean):
    m = with_block(clean)
    write(tmp_path, foot, m, unc_v11())
    fi = load_foot_input(tmp_path, mode="print")
    assert not fi.blocked and fi.warnings == []
    assert fi.measure["BG"] == m["girth_estimates"]["BG"]["value"] and fi.measure["IG_GB"] == m["girth_estimates"]["IG_GB"]["value"]
    assert fi.measure["mesh_values"] == {"BG": m["BG"], "IG_GB": m["IG_GB"]} and fi.measure["girth_source"] == "estimate"
    assert fi.measure["BG"] != m["BG"] and fi.measure["FL"] == m["FL"]  # only the two girths change
    assert fi.targets().BG == fi.measure["BG"] and fi.targets().IG_GB == fi.measure["IG_GB"] and fi.measured()["BG"] == fi.measure["BG"]
    u = fi.uncertainty
    sd = np.sqrt(np.diag(u.cov))
    assert sd[u.index("BG")] == pytest.approx(STD["BG"]) and sd[u.index("IG_GB")] == pytest.approx(STD["IG_GB"])  # the file holds the error without the ground term
    assert sd[u.index("FL")] == pytest.approx(1.2)  # the other rows are the file's
    r = u.cov / np.outer(sd, sd)
    for key, v in CORR.items():
        a, b = key.split(",")
        assert r[u.index(a), u.index(b)] == pytest.approx(v)
    assert np.allclose(u.cov, unc_v11().cov)  # the exporter's matrix already holds the block's entries: the loader leaves it as it is
    tot = np.sqrt(np.diag(u.cov_total))  # the loader adds the ground term (coefficients BG 2.0, IG_GB 1.9; sigma_ground 0.4)
    assert tot[u.index("BG")] == pytest.approx(np.hypot(STD["BG"], 2.0 * 0.4)) and tot[u.index("IG_GB")] > np.hypot(STD["IG_GB"], 1.9 * 0.4)
    assert u.std_source_kind["BG"] == "regression" and u.std_source["IG_GB"].startswith("regression")
    post = Posterior.from_uncertainty(u, fi.measured())
    assert post.mean[u.index("BG")] == pytest.approx(fi.measure["BG"])  # bias 0
    g = fi.girth
    assert g["requested"] == "estimate" and g["used"] == ["BG", "IG_GB"] and g["quantities"]["BG"]["mesh_minus_estimate"] == pytest.approx(-4.0)
    assert g["quantities"]["IG_GB"]["mesh_minus_estimate"] == pytest.approx(9.0) and g["quantities"]["IG_GB"]["plane"] == "mesh"
    assert items(fi.disposition) == ["girth_from_regression"]


def test_the_difference_to_the_mesh_is_reported_not_judged(tmp_path, foot, clean, caplog):
    b = block(clean)
    b["IG_GB"]["value"] = clean["IG_GB"] - 25.0  # far beyond the E1 spread: no gate
    write(tmp_path, foot, with_block(clean, b), unc_v11())
    with caplog.at_level(logging.INFO, logger="shoe_cavity.contract"):
        fi = load_foot_input(tmp_path, mode="print")
    assert not fi.blocked and fi.warnings == []
    assert fi.girth["quantities"]["IG_GB"]["mesh_minus_estimate"] == pytest.approx(25.0)
    assert any("mesh − Ĝ = +25.0" in r.getMessage() for r in caplog.records)
    # the 1 mm consistency check compares the loader's re-measurement with the mesh values of the file, as before (not with Ĝ)
    assert max(abs(v) for v in fi.consistency.values()) < 0.05
    assert "mesh_remeasured" in fi.girth["quantities"]["BG"]


def test_a_mesh_value_of_the_file_that_the_mesh_does_not_show_still_warns(tmp_path, foot, clean):
    m = with_block(clean)
    m["BG"] += 5.0
    write(tmp_path, foot, m, unc_v11())
    fi = load_foot_input(tmp_path)
    assert any("differ" in w for w in fi.warnings) and fi.consistency["BG"] == pytest.approx(-5.0, abs=1e-3)


def test_girth_source_mesh_is_the_comparison_route(tmp_path, foot, clean):
    m = with_block(clean)
    write(tmp_path, foot, m, unc_v11())
    fi = load_foot_input(tmp_path, girth_source="mesh")
    assert fi.measure["BG"] == m["BG"] and fi.measure["IG_GB"] == m["IG_GB"] and "mesh_values" not in fi.measure
    assert fi.girth == {"requested": "mesh", "used": [], "quantities": {}, "sources": {"BG": "mesh", "IG_GB": "mesh"}, "source": "mesh"} and fi.warnings == []
    assert fi.measure["girth_source"] == "mesh"
    assert np.allclose(fi.uncertainty.cov, unc_v11().cov)  # the file's rows as they are (the exporter's: the regression σ)
    assert items(fi.disposition) == ["girth_source=mesh"]
    with pytest.raises(ContractBlocked, match="girth_source=mesh"):
        load_foot_input(tmp_path, mode="print", girth_source="mesh")
    with pytest.raises(ValueError, match="girth_source"):
        load_foot_input(tmp_path, girth_source="both")


def test_without_estimates_the_development_path_warns_and_the_print_path_blocks(tmp_path, foot, clean):
    write(tmp_path / "v1", foot, clean, replace(unc_v11(), std_source_kind=None, version="uncertainty-v1"))  # a first-contract file
    fi = load_foot_input(tmp_path / "v1")
    assert fi.measure["BG"] == clean["BG"] and "mesh_values" not in fi.measure and fi.girth["used"] == []
    assert sorted(d.item for d in fi.disposition.warnings) == ["girth_estimate_missing:BG", "girth_estimate_missing:IG_GB"]
    assert any("girth_estimate_missing:BG" in w for w in fi.warnings)
    with pytest.raises(ContractBlocked, match="girth_estimate_missing:BG"):
        load_foot_input(tmp_path / "v1", mode="print")
    # a v1.1 file whose block has no usable IG_GB section: BG from the estimate, IG_GB from the mesh with a warning (print: block)
    m = with_block(clean, b={"model": "x", "includes_intrinsics": False, "BG": block(clean)["BG"]})
    write(tmp_path / "half", foot, m, unc_v11())
    fi = load_foot_input(tmp_path / "half")
    assert fi.measure["BG"] == m["girth_estimates"]["BG"]["value"] and fi.measure["IG_GB"] == clean["IG_GB"] and fi.girth["used"] == ["BG"]
    assert [d.item for d in fi.disposition.warnings] == ["girth_estimate_missing:IG_GB"]
    u = fi.uncertainty
    assert np.sqrt(u.cov[u.index("BG"), u.index("BG")]) == pytest.approx(STD["BG"]) and np.sqrt(u.cov[u.index("IG_GB"), u.index("IG_GB")]) == pytest.approx(7.931)  # the file's row of IG_GB stays
    assert np.linalg.eigvalsh(u.cov).min() > -1e-9
    with pytest.raises(ContractBlocked, match="girth_estimate_missing:IG_GB"):
        load_foot_input(tmp_path / "half", mode="print")
    assert fi.girth["sources"] == {"BG": "estimate", "IG_GB": "mesh"} and fi.measure["girth_source"] == "mixed"  # (the file's IG_GB σ is the regression's here: not a table σ)
    # an empty block is no estimate
    write(tmp_path / "empty", foot, with_block(clean, b={"model": "x"}), unc_v11())
    assert load_foot_input(tmp_path / "empty").girth["used"] == []


def test_the_girth_source_label_says_what_the_design_is_built_on(tmp_path, foot, clean):
    """decision thread 2026-10-19: a group without a block keeps its mesh numbers with the table σ and says so (``mesh_table_sigma``); its design numbers are not design results."""
    fi = load_foot_input(write(tmp_path / "est", foot, with_block(clean), unc_v11()))
    assert fi.girth["sources"] == {"BG": "estimate", "IG_GB": "estimate"} and fi.girth["source"] == fi.measure["girth_source"] == "estimate"
    table = replace(unc_v11(), std_source_kind={**unc_v11().std_source_kind, "BG": "table", "IG_GB": "table"})  # what the exporter writes for a group without a block
    for mode in ("development", "print"):
        fi = load_foot_input(write(tmp_path / f"nb_{mode}", foot, clean, table), mode=mode, on_block="return")
        assert fi.girth["sources"] == {"BG": "mesh_table_sigma", "IG_GB": "mesh_table_sigma"} and fi.measure["girth_source"] == "mesh_table_sigma"
        assert fi.measure["BG"] == clean["BG"] and fi.measure["IG_GB"] == clean["IG_GB"] and fi.girth["used"] == []
    assert fi.blocked and any("girth_estimate_missing:BG" == d.item for d in fi.disposition.blocks)
    dev = load_foot_input(tmp_path / "nb_development")
    assert not dev.blocked and any("not design results" in w for w in dev.warnings)
    v1 = load_foot_input(write(tmp_path / "v1", foot, clean, replace(unc_v11(), std_source_kind=None, version="uncertainty-v1")))
    assert fi.girth["source"] == "mesh_table_sigma" and v1.girth["source"] == "mesh"  # a σ of unknown origin is not called a table σ
    assert load_foot_input(tmp_path / "est", girth_source="mesh").girth["source"] == "mesh"  # the control route is its own label


def test_the_estimate_works_without_an_uncertainty_file_and_repairs_the_matrix(tmp_path, foot, clean):
    write(tmp_path, foot, with_block(clean), unc_v11())
    (tmp_path / "foot_uncertainty.json").unlink()
    fi = load_foot_input(tmp_path)  # the assumed model takes the rows of the block
    u = fi.uncertainty
    assert u.source == "assumed-dev" and np.sqrt(u.cov[u.index("BG"), u.index("BG")]) == pytest.approx(STD["BG"])
    assert np.linalg.eigvalsh(u.cov).min() > -1e-9
    # entries that are not given are scaled so that the matrix stays positive semi-definite, the given ones stay
    names = ("FL", "FW", "BG", "IG_GB")
    base = UncertaintyModel(names, np.zeros(4), np.full((4, 4), 0.99) * np.outer([1.2, 1.5, 2.5, 2.5], [1.2, 1.5, 2.5, 2.5]) + 0.01 * np.diag(np.square([1.2, 1.5, 2.5, 2.5])))
    got, notes = base.with_girth_estimates({q: {"std": STD[q], "bias": 0.0} for q in STD}, {("BG", "IG_GB"): 0.46, ("BG", "FL"): -0.13, ("BG", "FW"): 0.45, ("IG_GB", "FL"): -0.01, ("IG_GB", "FW"): 0.32})
    sd = np.sqrt(np.diag(got.cov))
    r = got.cov / np.outer(sd, sd)
    assert np.linalg.eigvalsh(got.cov).min() > -1e-9 and r[2, 3] == pytest.approx(0.46) and r[0, 2] == pytest.approx(-0.13) and r[1, 3] == pytest.approx(0.32)
    assert any("scaled by" in n for n in notes) and 0 <= r[0, 1] < 0.99  # FL,FW is the entry that moved


def test_a_pair_with_a_girth_quantity_that_has_no_estimate_is_skipped():
    names = ("FL", "FW", "BG", "IG_GB")
    base = UncertaintyModel(names, np.zeros(4), np.full((4, 4), 0.2) * np.outer([1.2, 1.5, 2.5, 2.5], [1.2, 1.5, 2.5, 2.5]) + 0.8 * np.diag(np.square([1.2, 1.5, 2.5, 2.5])))
    got, notes = base.with_girth_estimates({"BG": {"std": 6.17, "bias": 0.0}}, {("BG", "IG_GB"): 0.46, ("BG", "FL"): -0.13})
    sd = np.sqrt(np.diag(got.cov))
    r = got.cov / np.outer(sd, sd)
    assert notes == [] and sd[2] == pytest.approx(6.17) and sd[3] == pytest.approx(2.5)
    assert r[2, 3] == pytest.approx(0.2) and r[0, 2] == pytest.approx(-0.13) and r[1, 2] == pytest.approx(0.2)  # BG,IG_GB: IG_GB is not an estimate here
    same, _ = base.with_girth_estimates({}, {("BG", "FL"): -0.13})
    assert same is base


def test_samples_of_the_mesh_girths_are_dropped(tmp_path, foot, clean):
    u = unc_v11()
    u = replace(u, samples=np.random.default_rng(1).normal(size=(40, len(u.names))) + np.array([100.0] * len(u.names)))
    write(tmp_path, foot, with_block(clean), u)
    fi = load_foot_input(tmp_path)
    assert fi.uncertainty.samples is None and any("posterior samples" in w for w in fi.warnings)
    assert load_foot_input(tmp_path, girth_source="mesh").uncertainty.samples is not None  # the comparison route keeps them


def test_the_block_says_whether_its_sigma_carries_the_intrinsics_term(tmp_path, foot, clean):
    # exporter file: FL, FW, BW from B4 (they carry the fx term), BG and IG_GB regression: IG_GB gets the term from the loader (BG has none)
    write(tmp_path / "a", foot, with_block(clean), unc_v11())
    assert load_foot_input(tmp_path / "a").uncertainty.extra_sigma["intrinsics"] == {"IG_GB": 0.52}
    # the block declares the term included: nothing is added for IG_GB
    write(tmp_path / "b", foot, with_block(clean, includes_intrinsics=True), unc_v11())
    assert "intrinsics" not in load_foot_input(tmp_path / "b").uncertainty.extra_sigma
    # a file that declares no component: every quantity gets the term, the estimate for IG_GB included unless it declares itself
    plain = replace(unc_v11(), components=None, std_source=None, std_source_kind=None)
    write(tmp_path / "c", foot, with_block(clean), plain)
    assert load_foot_input(tmp_path / "c").uncertainty.extra_sigma["intrinsics"] == {"FL": 0.30, "FW": 0.24, "BW": 0.24, "IG_GB": 0.52}
    write(tmp_path / "d", foot, with_block(clean, includes_intrinsics=True), plain)
    assert load_foot_input(tmp_path / "d").uncertainty.extra_sigma["intrinsics"] == {"FL": 0.30, "FW": 0.24, "BW": 0.24}


def test_planes_of_the_block_replace_the_mesh_planes_in_the_canonical_frame(tmp_path, foot, clean):
    ball = clean["planes"]["ball"]
    shifted = {"origin": [ball["origin"][0] + 3.0, ball["origin"][1], ball["origin"][2]], "normal": [float(v) for v in ball["normal"]]}
    write(tmp_path, foot, with_block(clean, planes={"ball": shifted}), unc_v11())
    fi = load_foot_input(tmp_path)
    got = fi.measure["planes"]
    n = np.asarray(ball["normal"], float) / np.linalg.norm(ball["normal"])
    assert np.allclose(got["ball"]["origin"], shifted["origin"]) and got["ig_gb"] == fi.measure["planes"]["ig_gb"]
    assert fi.girth["quantities"]["BG"]["plane"] == "girth_estimates" and fi.girth["quantities"]["IG_GB"]["plane"] == "mesh"
    assert fi.girth["quantities"]["BG"]["plane_offset_mm"] == pytest.approx(abs(3.0 * n[0])) and fi.girth["quantities"]["BG"]["plane_angle_deg"] == pytest.approx(0.0, abs=1e-6)
    assert fi.targets().planes.origin("ball")[0] == pytest.approx(shifted["origin"][0])
    assert fi.warnings == []
    far = {"origin": [ball["origin"][0] + 40.0, ball["origin"][1], ball["origin"][2]], "normal": [1.0, 0.0, 0.0]}
    write(tmp_path / "far", foot, with_block(clean, planes={"ball": far}), unc_v11())
    assert any("plane of girth_estimates" in w for w in load_foot_input(tmp_path / "far").warnings)


@pytest.mark.parametrize("mirror", [False, True])
def test_planes_of_the_block_follow_the_mesh_into_the_canonical_frame(tmp_path, foot, clean, mirror):
    """The planes of the block are in the frame the file declares, like the mesh's own planes."""
    V, F = foot
    f = extract_features(V, F, axis="given")
    W, G = random_pose(V, F, np.random.default_rng(5), mirror=mirror)
    foot_side = "right" if mirror else "left"
    Vc, Fc, fr, _ = canonicalize(W, G, foot_side)
    origin_world = fr.invert(np.zeros(3))
    ax = fr.invert(np.array([100.0, 0.0, 0.0])) - origin_world
    m = measure_from_features(f, foot_side, "world")
    m["qc"] = {"flags": [], "floor_offset": 0.0}
    m["axis"] = {"origin": [0, 0, 0], "direction": [float(ax[0]), float(ax[1]), 0.0]}
    m["landmarks"]["pternion"] = origin_world.tolist()

    def to_world(pl):
        return {"origin": fr.invert(np.asarray(pl["origin"], float)).tolist(), "normal": (fr.invert(np.asarray(pl["normal"], float)) - origin_world).tolist()}

    canonical = {k: dict(v) for k, v in m["planes"].items()}
    m["planes"] = {k: to_world(v) for k, v in canonical.items()}
    est_ball = {"origin": [canonical["ball"]["origin"][0] + 2.0, canonical["ball"]["origin"][1], canonical["ball"]["origin"][2]], "normal": canonical["ball"]["normal"]}
    b = block(m)
    b["planes"] = {"ball": to_world(est_ball)}
    m = {**m, "contract_version": "foot-input-v1.1", "girth_estimates": b}
    if m.get("BW") is None or m.get("IG_GB") is None:
        pytest.skip("the synthetic measure lacks BW / IG_GB")
    save_foot_input(tmp_path, W, G, m, unc_v11())
    fi = load_foot_input(tmp_path)
    got = fi.measure["planes"]["ball"]
    assert np.allclose(got["origin"], est_ball["origin"], atol=1e-6)  # the estimate's plane, in the canonical frame
    n0, n1 = np.asarray(canonical["ball"]["normal"], float), np.asarray(got["normal"], float)
    assert abs(abs(float(n0 @ n1)) - 1.0) < 1e-9
    assert fi.girth["quantities"]["BG"]["plane_offset_mm"] == pytest.approx(abs(2.0 * n0[0] / np.linalg.norm(n0)), abs=1e-6)


# ---------------------------------------------------------------------------------------------- uncertainty file v1.1

def test_std_source_kind_roundtrip_and_validation():
    u = unc_v11()
    d = json.loads(json.dumps(u.to_dict()))
    assert d["version"] == "uncertainty-v1.1" and d["std_source_kind"]["BG"] == "regression"
    r = UncertaintyModel.from_dict(d)
    assert r.version == "uncertainty-v1.1" and r.std_source_kind == u.std_source_kind
    assert "std_source_kind" not in assumed_uncertainty().to_dict() and assumed_uncertainty().to_dict()["version"] == "uncertainty-v1"
    for bad in ({"BG": "measured"}, ["b4"], "b4"):
        with pytest.raises(ContractError, match="std_source_kind"):
            UncertaintyModel.from_dict({**d, "std_source_kind": bad})
    sub = u.subset(["FL", "BG"])
    assert sub.std_source_kind == {"FL": "b4", "BG": "regression"} and sub.version == "uncertainty-v1.1"


def test_the_kind_wins_over_the_text_for_the_intrinsics_term():
    u = unc_v11()
    assert u.carries_intrinsics("FL") and u.carries_intrinsics("BW") and not u.carries_intrinsics("BG") and not u.carries_intrinsics("IH")
    odd = replace(u, std_source={**u.std_source, "IH": "b4 something", "FL": "table"}, std_source_kind={**u.std_source_kind, "IH": "table", "FL": "b4"})
    assert odd.carries_intrinsics("FL") and not odd.carries_intrinsics("IH")  # the kind decides where both are given
    kinds_only = replace(u, std_source=None)
    assert kinds_only.carries_intrinsics("FW") and not kinds_only.carries_intrinsics("IG_GB")
    text_only = replace(u, std_source_kind=None)  # a first-contract file: the text decides, as before
    assert text_only.carries_intrinsics("FL") and text_only.carries_intrinsics("BW") and not text_only.carries_intrinsics("BG")


# ---------------------------------------------------------------------------------------------- versions and flags

def test_the_versions(tmp_path, foot, clean):
    def disp(contract=None, unc="uncertainty-v1.1"):
        m = with_block(clean)
        if contract is None:
            m.pop("contract_version")
        else:
            m["contract_version"] = contract
        return assess(m, implementation_version=SPEC_VERSION, uncertainty=replace(unc_v11(), version=unc), girth_source="estimate", girth_used=("BG", "IG_GB"))

    assert items(disp()) == ["girth_from_regression"]
    assert items(disp(None)) == ["girth_from_regression"]  # no version = the first contract: read without a decision
    assert items(disp("foot-input-v1")) == ["girth_from_regression"]
    d = disp("foot-input-v2")
    assert d.blocked and level(d, "contract_version") == BLOCK
    d = disp("foot-input-v1.2")
    assert not d.blocked and level(d, "contract_version") == WARN
    assert level(disp("1.1"), "contract_version") == BLOCK  # does not parse
    assert level(disp(unc="uncertainty-v2"), "uncertainty version") == BLOCK
    assert level(disp(unc="uncertainty-v1.3"), "uncertainty version") == WARN
    assert items(disp(unc="uncertainty-v1")) == ["girth_from_regression"]
    # through the loader
    m = with_block(clean)
    m["contract_version"] = "foot-input-v2"
    write(tmp_path, foot, m, unc_v11())
    with pytest.raises(ContractBlocked, match="contract_version"):
        load_foot_input(tmp_path)
    m["contract_version"] = "foot-input-v1.1"
    write(tmp_path / "u", foot, m, replace(unc_v11(), version="uncertainty-v2"))
    with pytest.raises(ContractBlocked, match="uncertainty version"):
        load_foot_input(tmp_path / "u")
    m.pop("contract_version")  # a block in a file without a version is read, with a note
    write(tmp_path / "n", foot, m, unc_v11())
    fi = load_foot_input(tmp_path / "n")
    assert fi.girth["used"] == ["BG", "IG_GB"] and any("without contract_version" in w for w in fi.warnings)


def test_the_flags_of_the_block_go_through_the_same_table(clean):
    def run(flags, mode="development"):
        b = block(clean)
        b["BG"]["flags"] = flags
        return assess(with_block(clean, b), mode=mode, implementation_version=SPEC_VERSION, uncertainty=replace(unc_v11()), girth_source="estimate", girth_used=("BG", "IG_GB"))

    d = run(["height_steep_view", "height_single_side"])
    assert level(d, "height_steep_view (girth_estimates.BG)") == WARN and level(d, "height_single_side (girth_estimates.BG)") == WARN
    assert run(["height_steep_view"], "print").blocked is False
    for f in ("height_radius_clipped", "height_above_hull"):  # decision thread 2026-10-19: a warning on both paths, no extra σ
        for mode in ("development", "print"):
            d = run([f], mode)
            assert level(d, f"{f} (girth_estimates.BG)") == WARN and not d.blocked and d.sigma_terms == ["intrinsics"]
    for f in ("height_conic_not_ellipse", "edge_bias_uncalibrated"):  # information only
        for mode in ("development", "print"):
            d = run([f], mode)
            assert level(d, f"{f} (girth_estimates.BG)") == IGNORE and not d.blocked
    d = run(["height_no_roof_line"])  # a flag the table does not know: not vetted
    assert level(d, "height_no_roof_line (girth_estimates.BG)") == WARN
    assert level(run(["height_no_roof_line"], "print"), "height_no_roof_line (girth_estimates.BG)") == BLOCK
    d = assess(with_block(clean, {**block(clean), "BG": {**block(clean)["BG"], "flags": ["height_steep_view"]}}), implementation_version=SPEC_VERSION, uncertainty=unc_v11(), girth_source="mesh")
    assert items(d) == ["girth_source=mesh"]  # the flags of an estimate that is not used do not count
    d = assess(with_block(clean), implementation_version=SPEC_VERSION, uncertainty=unc_v11())  # girth_source=None: the girth route is not checked (development inputs)
    assert items(d) == []


@pytest.mark.parametrize("flag", ["height_null_contour_truncated", "station_empty", "station_empty:BG"])
def test_a_plane_without_an_estimate_counts_as_missing(tmp_path, foot, clean, flag):
    """station_empty / height_null_contour_truncated: the plane has no Ĝ, whatever the block carries; the rule of a missing estimate applies (no disposition of their own)."""
    b = block(clean)
    b["BG"]["flags"] = [flag]
    p = parse_girth_estimates(with_block(clean, b))
    assert p["rows"]["BG"]["unusable"] and p["rows"]["BG"]["value"] is None and not p["rows"]["IG_GB"].get("unusable")
    b["BG"] = {"flags": [flag]}  # a plane entry without value and std is read as well
    assert parse_girth_estimates(with_block(clean, b))["rows"]["BG"]["unusable"]
    m = with_block(clean, b)
    write(tmp_path, foot, m, unc_v11())
    fi = load_foot_input(tmp_path)  # development path: the mesh number stays for BG, IG_GB takes its estimate
    assert fi.girth["used"] == ["IG_GB"] and fi.girth["unusable"] == {"BG": [flag]}
    assert fi.measure["BG"] == pytest.approx(clean["BG"]) and fi.measure["IG_GB"] == pytest.approx(clean["IG_GB"] - 9.0, abs=1e-6)
    d = fi.disposition
    assert level(d, "girth_estimate_missing:BG") == WARN and level(d, "girth_from_regression") == IGNORE
    assert any(flag in x.why for x in d.decisions if x.item == "girth_estimate_missing:BG")
    with pytest.raises(ContractBlocked, match="girth_estimate_missing:BG"):
        load_foot_input(tmp_path, mode="print")
    # the same through assess alone, and a flag that does not name a missing plane is not one
    kw = dict(implementation_version=SPEC_VERSION, uncertainty=unc_v11(), girth_source="estimate")
    assert level(assess(m, mode="print", **kw, girth_used=("IG_GB",)), "girth_estimate_missing:BG") == BLOCK
    assert not [x for x in assess(m, **kw, girth_used=("IG_GB",)).decisions if "girth_estimates.BG" in x.item]  # the unusable plane's flags are not judged again


def test_the_girth_decisions_by_path(clean):
    kw = dict(implementation_version=SPEC_VERSION, uncertainty=unc_v11(), girth_source="estimate")
    d = assess(clean, **kw, girth_used=())
    assert {x.item: x.level for x in d.decisions if x.item != "intrinsics"} == {"girth_estimate_missing:BG": WARN, "girth_estimate_missing:IG_GB": WARN}
    d = assess(clean, mode="print", **kw, girth_used=())
    assert {x.item: x.level for x in d.decisions if x.item != "intrinsics"} == {"girth_estimate_missing:BG": BLOCK, "girth_estimate_missing:IG_GB": BLOCK}
    d = assess({k: v for k, v in clean.items() if k != "IG_GB"}, **kw, girth_used=("BG",))  # no IG_GB row on this foot: nothing to estimate
    assert items(d) == ["girth_from_regression"]
    assert level(assess(clean, **kw, girth_used=("BG", "IG_GB")), "girth_from_regression") == IGNORE
    with pytest.raises(ValueError, match="girth_source"):
        assess(clean, implementation_version=SPEC_VERSION, girth_source="both")
