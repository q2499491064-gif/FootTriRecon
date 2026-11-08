import json

from dataclasses import replace

import numpy as np
import pytest

from shoe_cavity.contract import (
    ASSUMED_SIGMA,
    GROUND_COEFF,
    KEY_QUANTITIES,
    UNCERTAIN_OPTIONAL,
    ContractBlocked,
    ContractError,
    UncertaintyModel,
    assumed_uncertainty,
    dev_foot_input,
    load_foot_input,
    measure_from_features,
    save_foot_input,
    validate_measure,
)
from shoe_cavity.foot_dev import random_pose, synthetic_foot
from shoe_cavity.foot_features import canonicalize, extract_features
from shoe_cavity.meshio import write_obj


@pytest.fixture(scope="module")
def foot():
    return synthetic_foot()


def test_assumed_uncertainty_matches_brief():
    u = assumed_uncertainty(sigma_ground=0.0)  # the brief's σ without the common ground-height term
    d = dict(zip(u.names, u.std))
    assert d["FL"] == pytest.approx(1.2) and d["FW"] == pytest.approx(1.5)
    assert d["BG"] == pytest.approx(2.5) and d["IH"] == pytest.approx(2.0)
    assert np.allclose(u.corr[np.triu_indices(len(u.names), 1)], 0.5)
    assert np.linalg.eigvalsh(u.cov).min() > 0


def test_sample_true_statistics():
    u = assumed_uncertainty()
    meas = {n: 100.0 + 10 * i for i, n in enumerate(u.names)}
    X = u.sample_true(meas, 200000, np.random.default_rng(0))
    assert np.allclose(X.mean(0), u.true_mean(meas), atol=0.02)
    assert np.allclose(np.cov(X.T), u.cov_total, atol=0.05)


def test_uncertainty_json_roundtrip_and_bias():
    u = assumed_uncertainty()
    u2 = UncertaintyModel(u.names, [0.5, 0, 0, 0, 0, 0], u.cov, samples=np.random.default_rng(1).normal(size=(50, 6)))
    r = UncertaintyModel.from_dict(json.loads(json.dumps(u2.to_dict())))
    assert r.names == u2.names and np.allclose(r.cov, u2.cov) and np.allclose(r.bias, u2.bias)
    assert np.allclose(r.samples, u2.samples)
    meas = {n: 100.0 for n in u.names}
    assert r.true_mean(meas)[0] == pytest.approx(99.5)
    s = r.sample_true(meas, 10)  # posterior samples are resampled
    assert s.shape == (10, 6) and set(map(tuple, s)) <= set(map(tuple, r.samples))


def test_ground_height_term_adds_variance_and_covariance():
    u0 = assumed_uncertainty(names=("IG", "IH", "FL"), sigma_ground=0.0)
    u = assumed_uncertainty(names=("IG", "IH", "FL"), sigma_ground=1.0)
    d = u.cov_total - u0.cov_total
    # IG ×2, IH ×1, FL unaffected: variance c²σ², covariance c_IG c_IH σ²
    assert np.allclose(d, [[4.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert u.std[0] == pytest.approx(np.hypot(2.5, 2.0)) and u.std[2] == pytest.approx(1.2)
    # default dev input carries the placeholder value with its source
    dflt = assumed_uncertainty()
    assert dflt.sigma_ground == pytest.approx(0.4) and "pending" in dflt.ground_source  # σ_plane placeholder = the 0.4 mm floor
    # JSON: the file holds the error WITHOUT the ground term plus the sigma_ground block; the loader adds it back
    dd = json.loads(json.dumps(u.to_dict()))
    assert dd["sigma_ground"]["value"] == 1.0 and dd["sigma_ground"]["coefficients"] == GROUND_COEFF
    # spec v2.2 6.4: girths ×2, heights ×1, HW ≈ 0–0.3; the oblique GB instep girth 1.9 (measured by part 1), at most 2/cos 30°
    assert {k: GROUND_COEFF[k] for k in ("BG", "IG", "IH", "TH", "BH", "HPH")} == {"BG": 2.0, "IG": 2.0, "IH": 1.0, "TH": 1.0, "BH": 1.0, "HPH": 1.0}
    assert GROUND_COEFF["IG_GB"] == pytest.approx(1.9) and GROUND_COEFF["IG_GB"] <= 2.0 / np.cos(np.radians(30.0)) and 0.0 <= GROUND_COEFF["HW"] <= 0.3
    assert "FL" not in GROUND_COEFF and "FW" not in GROUND_COEFF and "BW" not in GROUND_COEFF
    assert dd["std"]["IG"] == pytest.approx(2.5) and dd["std"]["IH"] == pytest.approx(2.0)
    r = UncertaintyModel.from_dict(dd)
    assert np.allclose(r.cov_total, u.cov_total) and np.allclose(r.cov, u.cov) and r.sigma_ground == 1.0
    # a file without the block means no ground term; coefficients can be overridden (other quantities join later)
    del dd["sigma_ground"]
    assert UncertaintyModel.from_dict(dd).sigma_ground == 0.0
    v = UncertaintyModel(("BG", "IH"), [0, 0], np.eye(2), sigma_ground=1.0, ground_coeff={"BG": 2.0, "IH": 1.0})
    assert np.allclose(v.cov_total, [[5.0, 2.0], [2.0, 2.0]])
    with pytest.raises(ContractError):
        UncertaintyModel(("IG",), [0], np.eye(1), sigma_ground=-1.0)


def test_posterior_uses_the_total_covariance():
    from shoe_cavity.chance import Posterior

    u = assumed_uncertainty(names=("FL", "IG", "IH"), sigma_ground=1.0)
    p = Posterior.from_uncertainty(u, {"FL": 258.0, "IG": 258.0, "IH": 70.0})
    assert np.allclose(p.cov, u.cov_total) and p.std(["IG"])[0] == pytest.approx(np.hypot(2.5, 2.0))


def test_uncertainty_validation():
    n = ("FL", "FW")
    with pytest.raises(ContractError):
        UncertaintyModel(n, [0, 0], [[1.0, 2.0], [2.0, 1.0]])  # not PSD
    with pytest.raises(ContractError):
        UncertaintyModel(n, [0, 0], [[1.0, 0.5], [0.0, 1.0]])  # not symmetric
    with pytest.raises(ContractError):
        UncertaintyModel(n, [0, 0, 0], np.eye(2))


def _good_measure(foot):
    f = extract_features(*foot, axis="given")  # the synthetic foot has no toes: use its construction axis
    return measure_from_features(f, "left", "canonical")


def test_validate_measure_rejects_bad_input(foot):
    m = _good_measure(foot)
    validate_measure(m)
    bad = dict(m, FL=0.265)  # metres
    with pytest.raises(ContractError, match="plausible"):
        validate_measure(bad)
    with pytest.raises(ContractError, match="required"):
        validate_measure({k: v for k, v in m.items() if k != "BG"})
    with pytest.raises(ContractError, match="footedness"):
        validate_measure(dict(m, footedness="both"))
    with pytest.raises(ContractError, match="units"):
        validate_measure(dict(m, units="m"))
    with pytest.raises(ContractError, match="finite"):
        validate_measure(dict(m, IH=float("nan")))


def test_roundtrip_canonical(tmp_path, foot):
    V, F = foot
    save_foot_input(tmp_path, V, F, _good_measure(foot), assumed_uncertainty())
    fi = load_foot_input(tmp_path)
    assert fi.watertight and fi.footedness == "left" and fi.frame is None
    # the toe-less synthetic foot takes its second toe from the window edge (σ term axis); the assumed σ is a development estimate
    # (and BG is the first contract's mesh number: no girth_estimates, file contract v1.1)
    # (the frame check is silent: the pternion agrees, and with no second toe the aligner's axis, 2° off the synthetic foot's own, is not judged)
    assert {w.split(":")[0] for w in fi.warnings} == {"[warn] toe2_window_edge", "[warn] provenance=dev_estimate", "[warn] girth_estimate_missing"}
    # (the axis term and the camera-intrinsics term, which a development σ does not carry; BW is not in this model)
    assert fi.disposition.sigma_terms == ["axis", "intrinsics"] and set(fi.uncertainty.extra_sigma["axis"]) == {"FL", "BG"}
    assert set(fi.uncertainty.extra_sigma["intrinsics"]) == {"FL", "FW", "IG_GB"} - {"IG_GB"} and fi.uncertainty.sigma_ground == 0.4
    assert fi.spec_version == "spec-v2.4" and not fi.blocked
    assert max(abs(v) for v in fi.consistency.values()) < 1e-3
    assert np.allclose(fi.V, V, atol=1e-5)
    assert set(fi.measured()) == set(KEY_QUANTITIES)


def test_roundtrip_intrinsics_declared_for_b4_quantities_only(tmp_path, foot):
    """The exporter's file: ``components: ["intrinsics"]`` once, ``std_source`` per quantity. FL, FW (and BW, which follows FW) carry the fx term
    in their B4 σ; IG_GB (assumed σ) gets the loader's term."""
    V, F = foot
    m = _good_measure(foot)
    names = ("FL", "FW", "BW", "BG", "IG", "IH", "HW", "IG_GB")
    if not all(m.get(n) is not None for n in names):
        pytest.skip("the synthetic measure lacks BW / IG_GB")
    b4 = "b4 constrained (model, k=1)"
    src = {n: "assumed development sigma of the contract" for n in names} | {"FL": b4, "FW": b4, "BW": "FW (BW follows FW)"}
    unc = replace(assumed_uncertainty(names=names), components=("intrinsics",), std_source=src)
    save_foot_input(tmp_path, V, F, m, unc)
    fi = load_foot_input(tmp_path)
    assert fi.uncertainty.components == ("intrinsics",) and fi.uncertainty.std_source == src
    assert fi.uncertainty.extra_sigma["intrinsics"] == {"IG_GB": 0.52}
    without = tmp_path / "without"
    save_foot_input(without, V, F, m, replace(unc, components=None, std_source=None))
    assert load_foot_input(without).uncertainty.extra_sigma["intrinsics"] == {"FL": 0.30, "FW": 0.24, "BW": 0.24, "IG_GB": 0.52}


@pytest.mark.parametrize("mirror", [False, True])
def test_world_frame_with_axis_is_exact(tmp_path, foot, mirror):
    V, F = foot
    f = extract_features(V, F, axis="given")
    W, G = random_pose(V, F, np.random.default_rng(5), mirror=mirror)
    # axis / pternion in the posed world frame, as part 1 would report them
    # (found by transforming the canonical landmarks with the same pose)
    Vc, Fc, fr, _ = canonicalize(W, G, "right" if mirror else "left")
    origin_world = fr.invert(np.zeros(3))  # canonical origin = pternion
    ax = fr.invert(np.array([100.0, 0.0, 0.0])) - origin_world  # toe direction in the world frame
    m = measure_from_features(f, "right" if mirror else "left", "world")
    m["axis"] = {"origin": [0, 0, 0], "direction": [float(ax[0]), float(ax[1]), 0.0]}
    m["landmarks"]["pternion"] = origin_world.tolist()
    planes_c = m["planes"]  # canonical (as features give them) ...
    m["planes"] = {  # ... written in the posed world frame, as part 1 reports them (planes follow ``frame``)
        k: {"origin": fr.invert(np.asarray(v["origin"], float)).tolist(), "normal": (fr.invert(np.asarray(v["normal"], float)) - origin_world).tolist()}
        for k, v in planes_c.items()
    }
    save_foot_input(tmp_path, W, G, m, assumed_uncertainty())
    fi = load_foot_input(tmp_path)
    assert fi.frame is not None and fi.frame.mirrored == mirror
    assert np.allclose(fi.V, Vc, atol=1e-6)  # exact placement from axis + pternion
    assert fi.footedness == ("right" if mirror else "left")
    assert set(fi.measure["planes"]) == set(planes_c) and fi.measure["planes_input"] == m["planes"]
    for k, v in planes_c.items():  # the loader brings the planes into the canonical frame with the mesh
        got = fi.measure["planes"][k]
        n0, n1 = np.asarray(v["normal"], float), np.asarray(got["normal"], float)
        assert np.allclose(got["origin"], v["origin"], atol=1e-6), k
        assert abs(abs(float(n0 @ n1)) - 1.0) < 1e-9 and np.allclose(n1, n0 * np.sign(n0 @ n1), atol=1e-6), k


def _world_input(tmp_path, foot, shift=0.0, rot_deg=0.0, mirror=False):
    """A world-frame input as in ``test_world_frame_with_axis_is_exact``; the pternion in the file moved ``shift`` mm along the toe direction and the
    axis turned by ``rot_deg`` (the mesh stays where it is)."""
    V, F = foot
    f = extract_features(V, F, axis="given")
    W, G = random_pose(V, F, np.random.default_rng(5), mirror=mirror)
    Vc, Fc, fr, _ = canonicalize(W, G, "right" if mirror else "left")
    origin_world = fr.invert(np.zeros(3))
    ax = fr.invert(np.array([100.0, 0.0, 0.0])) - origin_world
    ax = ax / np.linalg.norm(ax)
    m = measure_from_features(f, "right" if mirror else "left", "world")
    c, s_ = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    m["axis"] = {"origin": [0, 0, 0], "direction": [float(c * ax[0] - s_ * ax[1]), float(s_ * ax[0] + c * ax[1]), 0.0]}
    m["landmarks"]["pternion"] = (origin_world + shift * ax).tolist()
    m["planes"] = {
        k: {"origin": fr.invert(np.asarray(v["origin"], float)).tolist(), "normal": (fr.invert(np.asarray(v["normal"], float)) - origin_world).tolist()}
        for k, v in m["planes"].items()
    }
    save_foot_input(tmp_path, W, G, m, assumed_uncertainty())
    return Vc


def _frame_warnings(fi):
    return [w for w in fi.warnings if w.startswith("frame check")]


@pytest.mark.parametrize("mirror", [False, True])
def test_frame_check_is_silent_when_the_pternion_is_the_meshs_own(tmp_path, foot, mirror):
    _world_input(tmp_path, foot, mirror=mirror)
    assert _frame_warnings(load_foot_input(tmp_path)) == []


def test_frame_check_warns_for_a_pternion_from_another_source_and_changes_nothing_else(tmp_path, foot):
    """A pternion 4 mm ahead of the mesh's own (file frame): the mesh's pternion lies 4 mm behind the origin in use. Only a warning: the outputs
    are the same with and without the check."""
    _world_input(tmp_path, foot, shift=4.0)
    fi = load_foot_input(tmp_path)
    w = _frame_warnings(fi)
    assert len(w) == 1 and "-4.00 mm along the axis" in w[0] and "+0.00 mm across" in w[0] and "0.00°" in w[0]
    off = load_foot_input(tmp_path, check_frame=False)
    assert _frame_warnings(off) == [] and [x for x in fi.warnings if x not in w] == off.warnings
    assert np.array_equal(fi.V, off.V) and fi.measure == off.measure and fi.consistency == off.consistency
    # within the 1 mm tolerance: silent
    d2 = tmp_path / "small"
    _world_input(d2, foot, shift=0.6)
    assert _frame_warnings(load_foot_input(d2)) == []


def test_frame_check_judges_the_axis_only_against_a_trustworthy_aligner_axis(tmp_path, foot, monkeypatch):
    import shoe_cavity.contract as C

    _world_input(tmp_path, foot, rot_deg=3.0)
    # the synthetic foot has no second toe: the aligner flags its axis as uncertain, the 3° is not judged
    assert _frame_warnings(load_foot_input(tmp_path, consistency_tol_mm=50.0)) == []
    real = C.align_foot

    def unflagged(V, F, footedness="left", floor="given"):  # the same alignment without the second-toe flags
        Vc, fr, info = real(V, F, footedness, floor)
        return Vc, fr, {**info, "flags": []}

    monkeypatch.setattr(C, "align_foot", unflagged)
    w = _frame_warnings(load_foot_input(tmp_path, consistency_tol_mm=50.0))
    assert len(w) == 1 and "3.00°" in w[0] and "+0.00 mm along the axis" in w[0]
    assert C.axis_reference_uncertain(["toe2_window_edge"]) and C.axis_reference_uncertain(["axis_not_converged"]) and not C.axis_reference_uncertain(["coarse_mesh"])


def test_frame_check_on_a_declared_canonical_input(tmp_path, foot):
    """A canonical input is trusted as it is; the check runs the aligner on the mesh once more and compares."""
    V, F = foot
    W, G = random_pose(V, F, np.random.default_rng(5))
    Vc, Fc, _, _ = canonicalize(W, G, "left")  # a mesh the aligner itself put in the canonical frame
    save_foot_input(tmp_path, Vc, Fc, _good_measure(foot), assumed_uncertainty())
    assert _frame_warnings(load_foot_input(tmp_path, consistency_tol_mm=50.0)) == []
    d2 = tmp_path / "shifted"  # the same numbers, the mesh 4 mm further towards the toes: x = 0 is no longer its pternion
    save_foot_input(d2, Vc + np.array([4.0, 0.0, 0.0]), Fc, _good_measure(foot), assumed_uncertainty())
    w = _frame_warnings(load_foot_input(d2, consistency_tol_mm=50.0))
    assert len(w) == 1 and "+4.00 mm along the axis" in w[0] and "canonical" in w[0]


def test_world_frame_without_axis_uses_aligner(tmp_path, foot):
    V, F = foot
    f = extract_features(V, F)
    W, G = random_pose(V, F, np.random.default_rng(6))
    m = measure_from_features(f, "left", "world")
    del m["landmarks"], m["sections"]
    save_foot_input(tmp_path, W, G, m, assumed_uncertainty())
    with pytest.raises(ContractBlocked, match="axis"):  # the world frame needs the axis (rules P4) ...
        load_foot_input(tmp_path, consistency_tol_mm=1.5)
    fi = load_foot_input(tmp_path, consistency_tol_mm=1.5, on_block="return")  # ... the built-in aligner is only a development fallback
    assert fi.blocked and any("aligner" in w for w in fi.warnings)
    assert abs(fi.features.FL - f.FL) < 0.5


def test_undefined_optional_quantity_is_dropped_everywhere(tmp_path, foot):
    """Part 1 writes null for a quantity it cannot define (HPH with an open heel band): the loader treats it as absent, drops it
    from the uncertainty model and says so; the part-1 qc flags are passed on as a warning."""
    V, F = foot
    m = _good_measure(foot)
    unc = assumed_uncertainty(names=tuple(k for k in ("FL", "FW", "BG", "IG", "IH", "HW", "BW", "IG_GB", "TH", "BH", "HPH") if k in m or k in KEY_QUANTITIES))
    assert "HPH" in unc.names
    m["HPH"] = None
    m["qc"] = {"flags": ["hph_band_open"]}
    validate_measure(m)  # null is allowed for the optional quantities ...
    with pytest.raises(ContractError, match="finite"):
        validate_measure(dict(m, IH=None))  # ... not for the required ones
    save_foot_input(tmp_path, V, F, m, unc)
    fi = load_foot_input(tmp_path)
    assert "HPH" not in fi.measure and "HPH" not in fi.uncertainty.names and fi.targets().HPH is None
    assert fi.uncertainty.cov.shape == (len(unc.names) - 1,) * 2
    assert np.allclose(fi.uncertainty.cov, np.delete(np.delete(unc.cov, unc.index("HPH"), 0), unc.index("HPH"), 1))
    assert any("HPH" in w and "null" in w for w in fi.warnings) and any("hph_band_open" in w for w in fi.warnings)
    assert set(fi.measured()) == set(fi.uncertainty.names)


def test_missing_uncertainty_falls_back_with_warning(tmp_path, foot):
    V, F = foot
    save_foot_input(tmp_path, V, F, _good_measure(foot), assumed_uncertainty())
    (tmp_path / "foot_uncertainty.json").unlink()
    fi = load_foot_input(tmp_path)
    assert fi.uncertainty.source == "assumed-dev" and any("uncertainty" in w for w in fi.warnings)


def test_wrong_units_and_missing_files(tmp_path, foot):
    V, F = foot
    save_foot_input(tmp_path, V, F, _good_measure(foot), assumed_uncertainty())
    write_obj(tmp_path / "foot_mm.obj", V / 1000.0, F)  # metres written by mistake
    with pytest.raises(ContractError, match="units"):
        load_foot_input(tmp_path)
    (tmp_path / "foot_measure.json").unlink()
    with pytest.raises(ContractError, match="not found"):
        load_foot_input(tmp_path)


def test_measure_mesh_disagreement_is_reported(tmp_path, foot):
    V, F = foot
    m = _good_measure(foot)
    m["BG"] += 5.0
    save_foot_input(tmp_path, V, F, m, assumed_uncertainty())
    fi = load_foot_input(tmp_path)
    assert any("differ" in w for w in fi.warnings) and fi.consistency["BG"] == pytest.approx(-5.0, abs=1e-3)


def test_dev_foot_input(foot):
    V, F = foot
    W, G = random_pose(V, F, np.random.default_rng(7), mirror=True)
    fi = dev_foot_input(W, G, "right")
    assert fi.frame.mirrored and fi.watertight
    # the toe-less synthetic foot has no second toe (the axis comes from the spec's fallback) but the measurement is
    # pose- and mirror-invariant
    ref = dev_foot_input(V, F, "left")
    for k in ("FL", "FW", "BG", "IG_GB", "IH", "HW"):
        assert fi.measure[k] == pytest.approx(ref.measure[k], abs=0.1), k
    assert fi.measure["spec_version"] == "spec-v2.4" and fi.measure["version"] == "spec-v2.4-dev"
    assert "planes" in fi.measure and fi.measure["floor_zone"] is None
    assert fi.uncertainty.source == "assumed-dev"
    assert ASSUMED_SIGMA["FL"] == 1.2


def test_optional_v21_measures(foot):
    V, F = foot
    fi = dev_foot_input(V, F, "left", axis="given")
    sd = np.sqrt(np.diag(fi.uncertainty.cov))  # assumed σ without the ground term
    for k in UNCERTAIN_OPTIONAL:
        assert k in fi.measure and k in fi.uncertainty.names
        assert sd[fi.uncertainty.index(k)] == pytest.approx(ASSUMED_SIGMA[k])
    assert set(fi.measured()) == set(KEY_QUANTITIES) | {"BW", "IG_GB", "TH", "BH", "HPH"}
    # the ground term enters with the spec 6.4 coefficients
    k = fi.uncertainty.index("IG_GB")
    assert fi.uncertainty.std[k] == pytest.approx(np.hypot(sd[k], 1.9 * 0.4))  # (dev_foot_input: no loader terms)
    t = fi.targets()  # foot-side values and planes for the last
    assert t.IG_GB == fi.measure["IG_GB"] and t.BW == fi.measure["BW"] and t.planes is not None and t.planes.source == "measured"
    # JSON-clean: no NaN anywhere in the measure (NaN landmarks are written as null)
    assert "NaN" not in json.dumps(fi.measure)
    # heights are optional in the file and validated when present
    m = dict(_good_measure(foot))
    validate_measure(m)
    for bad in (5.0, float("nan"), 200.0):
        with pytest.raises(ContractError):
            validate_measure(dict(m, TH=bad))
    validate_measure(dict(m, TH=25.0, BH=40.0, HPH=21.0))


def test_planes_are_validated_and_required_for_a_foot_from_a_file(foot):
    m = _good_measure(foot)
    validate_measure(m)
    bad = json.loads(json.dumps(m))
    bad["planes"]["ball"]["normal"] = [0.0, 0.0, 0.0]
    with pytest.raises(ContractError, match="plane 'ball'"):
        validate_measure(bad)
    bad["planes"]["ball"] = {"origin": [1, 2]}
    with pytest.raises(ContractError, match="plane 'ball'"):
        validate_measure(bad)
    from shoe_cavity.last_metrics import FootTargets

    # a foot from a file needs its planes: there is no nominal stand-in (nominal planes are for hand-built targets only)
    old = {k: v for k, v in m.items() if k not in ("BW", "IG_GB", "planes")}
    with pytest.raises(ValueError, match="no 'planes'"):
        FootTargets.from_measure(old)
    hand = FootTargets(FL=m["FL"], FW=m["FW"], BG=m["BG"], IG=m["IG"], HW=m["HW"])
    assert hand.planes is None and not hand.has("instep_girth") and hand.foot_key("ball_width") == "FW"
    assert hand.foot_planes().source.startswith("default")
    # the vertical station planes are completed from FL (exact); a shape-dependent plane is not
    part = {k: v for k, v in m.items()}
    part["planes"] = {k: v for k, v in m["planes"].items() if k in ("ball", "ig_gb")}
    assert FootTargets.from_measure(part).foot_planes().source.startswith("measured, vertical station planes")
    for gone in ("ball", "ig_gb"):
        part["planes"] = {k: v for k, v in m["planes"].items() if k != gone}
        with pytest.raises(ValueError, match=gone):
            FootTargets.from_measure(part)
    part["IG_GB"] = None  # without IG_GB the instep plane is not needed
    part["planes"] = {k: v for k, v in m["planes"].items() if k != "ig_gb"}
    assert FootTargets.from_measure(part).planes is not None


def test_roundtrip_keeps_the_planes(tmp_path, foot):
    V, F = foot
    save_foot_input(tmp_path, V, F, _good_measure(foot), assumed_uncertainty())
    fi = load_foot_input(tmp_path)
    for k in ("BW", "IG_GB", "TH", "BH", "HPH"):
        assert abs(fi.consistency[k]) < 0.05, k  # the loader re-measures the mesh with the same definitions
    t = fi.targets()
    assert set(t.planes.planes) >= {"ball", "ig_gb", "m1_station", "m5_station", "50", "heel", "th"}
    assert np.allclose(t.planes.normal("ig_gb"), np.array(fi.measure["planes"]["ig_gb"]["normal"]))
