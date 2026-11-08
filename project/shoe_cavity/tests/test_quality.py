"""Quality-flag disposition (rules P4): the table, the two paths, the σ terms, the floor rule, the version rules and the loader."""
import json
import logging
import pickle
from dataclasses import replace

import numpy as np
import pytest

from shoe_cavity.contract import (
    KEY_QUANTITIES,
    UNCERTAIN_OPTIONAL,
    ContractBlocked,
    ContractError,
    UncertaintyModel,
    apply_disposition,
    assumed_uncertainty,
    dev_foot_input,
    load_foot_input,
    measure_from_features,
    save_foot_input,
)
from shoe_cavity.foot_dev import synthetic_foot
from shoe_cavity.foot_features import extract_features
from shoe_cavity.foot_measure import SPEC_VERSION
from shoe_cavity.quality import B4_PREFIX, B4_RULES, BLOCK, GROUND_SIGMA_FLOOR, IGNORE, RULES, SIGMA_TERMS, WARN, assess, lookup, parse_spec_version

ALL = tuple(k for k in ("FL", "FW", "BG", "IG", "IH", "HW", "BW", "IG_GB", "TH", "BH", "HPH"))


@pytest.fixture(scope="module")
def foot():
    return synthetic_foot()


@pytest.fixture(scope="module")
def clean(foot):
    """A complete, clean measure (no flags, sole on the floor, current definition version)."""
    m = measure_from_features(extract_features(*foot, axis="given"), "left", "canonical")
    m["qc"] = {"flags": [], "floor_offset": 0.0}
    m["contract_version"] = "foot-input-v1.1"  # the girth numbers come from the estimates (file contract v1.1); the first contract's file warns on the development path
    m["girth_estimates"] = {"model": "uq-fbw-m1", "includes_intrinsics": False,
                            **{q: {"value": m[q] + 3.0, "std": s, "bias": 0.0, "source": "b4_regression"} for q, s in (("BG", 6.17), ("IG_GB", 7.93)) if m.get(q) is not None}}
    return m


def measured_unc(names=KEY_QUANTITIES) -> UncertaintyModel:
    """A measured file as part-1 E1 writes it: Σ listed by component, the shared intrinsics component among them."""
    return replace(assumed_uncertainty(names=names), provenance="measured", components=("triangulation", "pose", "intrinsics_shared"))


def run(m, mode="development", unc="measured", z_c=0.0, **kw):
    u = measured_unc() if unc == "measured" else unc
    return assess(m, mode=mode, implementation_version=SPEC_VERSION, floor_offset=z_c, uncertainty=u, **kw)


def with_flags(clean, *flags, **extra):
    return {**clean, **extra, "qc": {**clean["qc"], "flags": list(flags)}}


def level(disp, item):
    got = [d.level for d in disp.decisions if d.item == item]
    assert len(got) == 1, (item, [d.item for d in disp.decisions])
    return got[0]


def test_a_clean_measure_has_no_decisions(clean):
    d = run(clean)
    assert d.decisions == [] and not d.blocked and d.sigma_terms == [] and d.nulled == [] and d.ground_sigma_min == GROUND_SIGMA_FLOOR


# (flag, development path, print path)
TABLE = [
    ("toe2_window", IGNORE, IGNORE), ("toe2_profile_rejected", IGNORE, IGNORE), ("toe2_profile_outside_window", IGNORE, IGNORE),
    ("toe2_skyline_disagrees", IGNORE, IGNORE), ("axis_oscillation", IGNORE, IGNORE),
    ("toe2_split", WARN, WARN), ("toe2_window_edge", WARN, WARN), ("toe2_window_unstable", WARN, WARN), ("axis_not_converged", WARN, WARN),
    ("toe2_undefined", BLOCK, BLOCK), ("toe2_fallback", BLOCK, BLOCK), ("toe2_from_skyline", BLOCK, BLOCK), ("toe2_skyline_split", BLOCK, BLOCK),
    ("medial_check_conflict", BLOCK, BLOCK), ("footedness_inferred", WARN, BLOCK),
    ("heel_no_concavity", WARN, WARN), ("heel_capped", WARN, WARN), ("hph_band_open", WARN, WARN),
    ("m1_window_edge", WARN, WARN), ("m5_window_edge", WARN, WARN), ("ball_plane_oblique", BLOCK, BLOCK),
    ("ball_station_empty:m1", BLOCK, BLOCK), ("ball_station_empty:m5", BLOCK, BLOCK), ("section_empty:ball", BLOCK, BLOCK), ("section_empty:heel", BLOCK, BLOCK),
    ("section_empty:ig_gb", WARN, WARN), ("section_empty:ig_gb_top", WARN, WARN), ("section_empty:th", WARN, WARN),
    ("section_empty:0", IGNORE, IGNORE), ("section_empty:20", IGNORE, IGNORE), ("section_empty:100", IGNORE, IGNORE),
    ("leg_component_removed:30", IGNORE, IGNORE), ("fragment_removed", IGNORE, IGNORE), ("coarse_mesh", IGNORE, IGNORE),
    ("penetration_gt_2mm", BLOCK, BLOCK), ("penetration_fail", BLOCK, BLOCK),
    # C5 chain flags (part 1 scripts/c5_qc_flags.py; contact_fail is the numeric floating rule, see test_floor_offset_rule)
    ("hard_fail", BLOCK, BLOCK), ("optimizer_not_converged", WARN, BLOCK), ("view_missing", WARN, BLOCK),
    ("orientation_ambiguous_view:front", WARN, WARN), ("orientation_ambiguous_view:side", WARN, WARN),
    ("view_pose_uncertain:front", WARN, WARN), ("view_pose_uncertain:side", WARN, WARN),
    ("calibration_indistinguishable_fallback", WARN, WARN), ("hull_fallback_n_minus_1", WARN, WARN),
    ("registration_start_prior", IGNORE, IGNORE),
    # girth / heel-width / height route (decision thread 2026-10-17): the σ-exceeds-task flags block the print path unless the row is tight-only
    ("hw_direct_leg_bias", IGNORE, IGNORE), ("hw_regression_estimate", IGNORE, IGNORE), ("hw_sigma_exceeds_task", WARN, BLOCK),
    ("girth_sigma_exceeds_task:BG", WARN, BLOCK), ("girth_sigma_exceeds_task:IG_GB", WARN, BLOCK), ("height_steep_view", WARN, WARN),
    ("height_single_side", WARN, WARN), ("height_radius_clipped", WARN, WARN), ("height_above_hull", WARN, WARN),  # decision thread 2026-10-19: warnings, no extra σ
    ("height_conic_not_ellipse", IGNORE, IGNORE), ("edge_bias_uncalibrated", IGNORE, IGNORE),
    ("height_no_roof_line", WARN, BLOCK), ("height_contour_truncated", WARN, BLOCK),  # B4 flags the table does not know: not vetted
    ("a_flag_part_1_adds_later", WARN, BLOCK),  # not in the table: not vetted
    # exporter / MVP-fit flags (decision thread 2026-10-19, photo-group rehearsal): FL / FW not held by a reliable B4, or the start points disagree
    ("assumed_sigma_unvalidated:IH", WARN, BLOCK), ("assumed_sigma_unvalidated:HPH", WARN, BLOCK), ("mvp_b4_bounds_only:FL", WARN, BLOCK), ("mvp_b4_bounds_only:FW", WARN, BLOCK),
    ("mvp_b4_mask_anomaly", WARN, BLOCK), ("start_ambiguous", WARN, BLOCK),
    # group-level B4 flags the exporter carries with the prefix b4: (same ruling); a b4: flag that is not listed is not vetted
    ("b4:sam_low_score:top", IGNORE, IGNORE), ("b4:edge_contact_endpoint:FL", IGNORE, IGNORE), ("b4:uncalibrated", IGNORE, IGNORE),
    ("b4:hw_regression_estimate", IGNORE, IGNORE), ("b4:hw_direct_leg_bias", IGNORE, IGNORE),
    ("b4:view_pose_uncertain:lateral", WARN, WARN), ("b4:b4_axis_reversed", WARN, BLOCK),
    ("b4:zoom_class_small_n", IGNORE, IGNORE), ("b4:intrinsics_mc_unstable", WARN, BLOCK),
    # a consequence another flag already carries is not handled twice: the b4: copy is information only (decision thread 2026-10-19, second ruling)
    ("b4:axis_unstable", IGNORE, IGNORE), ("b4:heel_underconstrained", IGNORE, IGNORE), ("b4:fw_underconstrained", IGNORE, IGNORE), ("b4:toe_underconstrained", IGNORE, IGNORE),
    ("b4:mask_anomaly", IGNORE, IGNORE), ("b4:heel_radius_at_bound", IGNORE, IGNORE), ("b4:toe_radius_at_bound", IGNORE, IGNORE), ("b4:edge_bias_uncalibrated", IGNORE, IGNORE),
    ("b4:height_steep_view", IGNORE, IGNORE), ("b4:height_radius_clipped", IGNORE, IGNORE), ("b4:height_single_side", IGNORE, IGNORE), ("b4:height_above_hull", IGNORE, IGNORE),
    ("b4:hw_sigma_exceeds_task", WARN, BLOCK), ("b4:girth_sigma_exceeds_task:BG", WARN, BLOCK), ("b4:girth_sigma_exceeds_task:IG_GB", WARN, BLOCK),  # the rules of the unprefixed flags, tight-only exception included (test below)
    ("b4:a_flag_b4_adds_later", WARN, BLOCK), ("b4:height_conic_not_ellipse", WARN, BLOCK),  # not listed: not vetted
]


@pytest.mark.parametrize("flag,dev,prt", TABLE)
def test_disposition_table(clean, flag, dev, prt):
    m = with_flags(clean, flag)
    assert level(run(m, "development"), flag) == dev
    assert level(run(m, "print"), flag) == prt


def test_sigma_exceeds_task_flags_do_not_block_a_row_designed_on_its_tight_side_only(clean):
    m = with_flags(clean, "hw_sigma_exceeds_task", "girth_sigma_exceeds_task:BG", "girth_sigma_exceeds_task:IG_GB")
    two_sided = run(m, "print")  # the default: every row is designed on both sides
    assert two_sided.blocked and {d.item for d in two_sided.blocks} == {"hw_sigma_exceeds_task", "girth_sigma_exceeds_task:BG", "girth_sigma_exceeds_task:IG_GB"}
    d = run(m, "print", tight_only=frozenset({"HW", "BG"}))
    assert level(d, "hw_sigma_exceeds_task") == WARN and level(d, "girth_sigma_exceeds_task:BG") == WARN
    assert level(d, "girth_sigma_exceeds_task:IG_GB") == BLOCK and d.blocked  # IG_GB keeps both sides: its flag still blocks
    assert any("tight side only" in str(x) for x in d.warnings)
    assert not run(m, "print", tight_only={"HW", "BG", "IG_GB"}).blocked
    assert level(run(m, "development"), "hw_sigma_exceeds_task") == WARN  # the development path warned anyway
    assert level(run(with_flags(clean, "hw_regression_estimate"), "print", tight_only={"HW"}), "hw_regression_estimate") == IGNORE  # (information only)
    # the group-level copy b4:hw_sigma_exceeds_task follows the same logic (decision thread 2026-10-19): two-sided HW blocks the print path, tight-only HW warns
    b = with_flags(clean, "b4:hw_sigma_exceeds_task", "b4:girth_sigma_exceeds_task:BG")
    d = run(b, "print", tight_only={"HW", "BG"})
    assert level(d, "b4:hw_sigma_exceeds_task") == WARN and level(d, "b4:girth_sigma_exceeds_task:BG") == WARN and any("tight side only" in str(x) for x in d.warnings)
    assert level(run(b, "print", tight_only={"HW"}), "b4:girth_sigma_exceeds_task:BG") == BLOCK  # BG keeps both sides: its flag still blocks
    assert level(run(b, "print"), "b4:hw_sigma_exceeds_task") == BLOCK and level(run(b, "development", tight_only={"HW"}), "b4:hw_sigma_exceeds_task") == WARN
    assert not run(b, "print", tight_only={"HW", "BG"}).blocked
    assert level(run(with_flags(clean, "b4:girth_sigma_exceeds_task:IG_GB"), "print", tight_only={"HW", "BG"}), "b4:girth_sigma_exceeds_task:IG_GB") == BLOCK


def test_a_reported_only_row_makes_its_sigma_exceeds_task_flag_information(clean):
    m = with_flags(clean, "hw_sigma_exceeds_task", "girth_sigma_exceeds_task:BG", "b4:hw_sigma_exceeds_task")
    assert run(m, "print").blocked  # the two-sided design blocks the print path on them
    d = run(m, "print", report_only={"HW"})  # HW reported only (the connected default): both HW flags are information, BG still blocks
    assert level(d, "hw_sigma_exceeds_task") == IGNORE and level(d, "b4:hw_sigma_exceeds_task") == IGNORE and level(d, "girth_sigma_exceeds_task:BG") == BLOCK
    assert not run(m, "print", report_only={"HW", "BG"}).blocked
    assert level(run(m, "development", report_only={"HW"}), "hw_sigma_exceeds_task") == IGNORE  # (the development path too)
    d = run(m, "print", tight_only={"BG"}, report_only={"HW"})  # the two lists are separate rows: BG tight-only warns, HW reported only is ignored
    assert level(d, "girth_sigma_exceeds_task:BG") == WARN and level(d, "hw_sigma_exceeds_task") == IGNORE and not d.blocked


def test_the_design_config_names_its_tight_only_rows():
    from shoe_cavity.config import AllowanceBands, Band

    assert AllowanceBands().tight_only_quantities() == frozenset()  # the default design keeps both sides everywhere
    bands = AllowanceBands(heel_width=Band(-2.0, 6.0, "x", None, 4.0), ball_girth=Band(-3.0, 7.5, "y", 0.5, 3.5), ball_width=Band(0.0, None, "z"))
    assert bands.tight_only_quantities() == frozenset({"HW", "BG", "BW"})
    assert AllowanceBands(report_only=("ball_width", "heel_protrusion"), ball_width=Band(0.0, None, "z")).tight_only_quantities() == frozenset()
    assert AllowanceBands().report_only_quantities() == frozenset()  # (heel_protrusion has no contract σ-exceeds-task flag)
    assert AllowanceBands(report_only=("heel_protrusion", "heel_width", "ball_girth")).report_only_quantities() == frozenset({"HW", "BG"})


def test_loader_passes_the_tight_only_rows_to_the_print_path(tmp_path, foot, clean):
    write(tmp_path, foot, with_flags(clean, "hw_sigma_exceeds_task"), measured_unc())
    with pytest.raises(ContractBlocked, match="hw_sigma_exceeds_task"):
        load_foot_input(tmp_path, mode="print")
    fi = load_foot_input(tmp_path, mode="print", tight_only={"HW"})
    assert not fi.blocked and any("hw_sigma_exceeds_task" in w for w in fi.warnings)


def test_loader_passes_the_reported_only_rows_to_the_print_path(tmp_path, foot, clean):
    write(tmp_path, foot, with_flags(clean, "hw_sigma_exceeds_task"), measured_unc())
    fi = load_foot_input(tmp_path, mode="print", report_only={"HW"})
    assert not fi.blocked and not any("hw_sigma_exceeds_task" in w and "[warn]" in w for w in fi.warnings)


def test_every_rule_names_a_known_sigma_term_and_nulls_known_quantities():
    for name, r in {**RULES, **{B4_PREFIX + k: v for k, v in B4_RULES.items()}}.items():
        assert r.dev in (BLOCK, WARN, IGNORE) and r.print in (BLOCK, WARN, IGNORE) and r.why, name
        assert r.sigma is None or r.sigma in SIGMA_TERMS, name
        assert set(r.null) <= set(KEY_QUANTITIES) | set(UNCERTAIN_OPTIONAL), name
        if r.sigma:  # a σ term is only for a warning
            assert r.dev == WARN and r.print == WARN, name
    assert lookup("ball_station_empty:whatever").dev == BLOCK  # a tag after the colon does not change the kind
    assert lookup("section_empty:foo") is None  # an unknown tag of a known kind is not vetted either
    assert lookup("b4:sam_low_score:medial") is B4_RULES["sam_low_score"] and lookup("b4:view_pose_uncertain:lateral") is RULES["view_pose_uncertain"]  # a b4: flag is read by its name after the prefix
    assert lookup("b4:") is None and lookup("b4:b4:sam_low_score") is None and lookup("sam_low_score") is None  # ... and only with the prefix; the unprefixed name is not vetted
    assert lookup("b4:height_conic_not_ellipse") is None and lookup("b4:toe2_split") is None  # an unprefixed rule is not borrowed by a b4: flag unless it is listed
    assert lookup("b4:hw_sigma_exceeds_task") is RULES["hw_sigma_exceeds_task"] and lookup("b4:edge_bias_uncalibrated") is RULES["edge_bias_uncalibrated"]
    assert lookup("b4:girth_sigma_exceeds_task:BG") is RULES["girth_sigma_exceeds_task"]


def test_sigma_terms_add_once_in_quadrature(clean):
    names = ("FL", "FW", "BG", "IG", "IH", "HW", "BW")
    base = measured_unc(names)
    flags = ("toe2_split", "toe2_window_edge", "axis_not_converged")  # three flags, one axis term
    d = run(with_flags(clean, *flags), unc=base)
    assert d.sigma_terms == ["axis"]
    _, u = apply_disposition(clean, base, d)
    dv = np.diag(u.cov_total) - np.diag(base.cov_total)
    assert dv == pytest.approx([SIGMA_TERMS["axis"].get(n, 0.0) ** 2 for n in names])  # FL 1, BW 1, BG 2 (variance 4); others untouched
    assert dv[base.index("FL")] == 1.0 and dv[base.index("BW")] == 1.0 and dv[base.index("BG")] == 4.0
    assert np.allclose(u.cov_total - np.diag(dv), base.cov_total)  # the correlation structure of the file is untouched
    d2 = run(with_flags(clean, "toe2_split", "heel_capped", "heel_no_concavity"), unc=base)
    assert d2.sigma_terms == ["axis", "heel"]
    _, u2 = apply_disposition(clean, base, d2)
    assert np.diag(u2.cov_total)[base.index("FL")] - np.diag(base.cov_total)[base.index("FL")] == pytest.approx(2.0)  # axis 1² + heel 1²
    # the terms are derived at load, not written to the file
    assert "extra_sigma" not in json.dumps(u2.to_dict()) and u2.subset(["FL", "BG"]).extra_sigma == u2.extra_sigma


def test_sigma_term_samples_are_widened(clean):
    base = measured_unc(("FL", "BG"))
    rng = np.random.default_rng(0)
    samples = np.c_[rng.normal(265, 0.01, 4000), rng.normal(250, 0.01, 4000)]
    u = replace(base, samples=samples, cov=np.diag([1e-4, 1e-4]))
    _, w = apply_disposition(clean, u, run(with_flags(clean, "toe2_split"), unc=u))
    x = w.sample_true({"FL": 265.0, "BG": 250.0}, 4000, np.random.default_rng(1))
    assert x[:, 0].std() == pytest.approx(1.0, rel=0.1) and x[:, 1].std() == pytest.approx(2.0, rel=0.1)  # FL 1 mm, BG 2 mm
    assert u.sample_true({"FL": 265.0, "BG": 250.0}, 4000).std(axis=0).max() < 0.05  # unchanged without the term


@pytest.mark.parametrize(
    "z_c,expected",
    [(0.0, None), (1.9, None), (-1.9, None), (2.5, WARN), (3.0, WARN), (3.1, BLOCK), (8.0, BLOCK), (-2.1, BLOCK), (-12.0, BLOCK)],
)
def test_floor_offset_rule(clean, z_c, expected):
    flags = ("floor_offset_gt_2mm",) if abs(z_c) > 2 else ()
    d = run(with_flags(clean, *flags), z_c=z_c)
    got = [x for x in d.decisions if x.item == "floor_offset"]
    assert (got[0].level if got else None) == expected
    assert d.ground_sigma_min == (abs(z_c) if expected == WARN else GROUND_SIGMA_FLOOR)


def test_floating_mesh_raises_sigma_ground_to_the_offset(clean):
    base = measured_unc()
    assert base.sigma_ground == 0.4
    d = run(with_flags(clean, "floor_offset_gt_2mm"), unc=base, z_c=2.6)
    _, u = apply_disposition(clean, base, d)
    assert u.sigma_ground == pytest.approx(2.6) and "2.6" in u.ground_source and "|z_c|" in u.ground_source
    bg = base.index("BG")
    assert np.sqrt(u.cov_total[bg, bg]) > np.sqrt(base.cov_total[bg, bg]) + 2.0  # coefficient 2.0 × (2.6 − 0.4)
    big = replace(base, sigma_ground=4.0)  # never lowered
    _, u2 = apply_disposition(clean, big, run(with_flags(clean, "floor_offset_gt_2mm"), unc=big, z_c=2.6))
    assert u2.sigma_ground == 4.0


def test_contact_fail_and_a_flag_without_a_value(clean):
    d = run(with_flags(clean, "contact_fail"), z_c=0.7)  # not touching, but within 2 mm: warns, σ_ground at least 0.7
    assert level(d, "contact_fail") == WARN and d.ground_sigma_min == pytest.approx(0.7)
    assert level(run(with_flags(clean, "contact_fail"), z_c=5.0), "floor_offset") == BLOCK
    for flag in ("floor_offset_gt_2mm", "contact_fail"):  # flagged, but the offset is neither in the file nor measured here
        assert level(run(with_flags(clean, flag), z_c=None), flag) == WARN
        assert level(run(with_flags(clean, flag), "print", z_c=None), flag) == BLOCK


def test_definition_version_rules(clean):
    ok = run(with_flags(clean, spec_version="spec-v2.4"))
    assert ok.decisions == []
    assert run(with_flags(clean, spec_version="spec-v2.4-dev")).decisions == []  # a suffix is ignored
    for old in ("spec-v2.2", "spec-v2.3", "spec-v2.1-r1", "spec-v2", "spec-v1"):
        assert level(run({**clean, "spec_version": old}), "spec_version") == BLOCK, old
    assert run({**clean, "spec_version": "spec-v2.5", "version": "spec-v2.5"}).decisions == []  # part 1 writes v2.5 since 2026-10-17: it differs from v2.4 only in flagged meshes
    assert level(run({**clean, "spec_version": "spec-v2.6", "version": "spec-v2.6"}), "spec_version") == WARN  # a later version is not known to be compatible
    assert level(run({**clean, "spec_version": "nonsense"}), "spec_version") == BLOCK
    legacy = {k: v for k, v in clean.items() if k != "spec_version"}
    assert run({**legacy, "version": "spec-v2.4"}).decisions == []  # the legacy field alone is accepted
    assert level(run({k: v for k, v in legacy.items() if k != "version"}), "missing spec_version") == BLOCK
    assert level(run({**clean, "spec_version": "spec-v2.4", "version": "spec-v2.5"}), "spec_version/version") == WARN
    assert parse_spec_version("spec-v2.4") == (2, 4) and parse_spec_version("spec-v2.4-dev") == (2, 4) and parse_spec_version("v2.4") is None
    assert level(run(clean, uncertainty_spec_version="spec-v2.3"), "uncertainty spec_version") == WARN
    assert run(clean, uncertainty_spec_version="spec-v2.4").decisions == []


def test_required_fields(clean):
    for key in ("units", "frame", "planes"):
        m = {k: v for k, v in clean.items() if k != key}
        assert level(run(m), f"missing {key}") == BLOCK
    world = {**clean, "frame": "world"}
    assert level(run(world), "missing axis") == BLOCK  # the world frame needs the axis; the canonical one does not
    assert run({**world, "axis": {"origin": [0, 0, 0], "direction": [1, 0, 0]}}).decisions == []


def test_shape_dependent_planes_are_required_the_vertical_ones_are_not(clean):
    planes = clean["planes"]
    assert "ball" in planes and "ig_gb" in planes
    only_stations = {k: v for k, v in planes.items() if k in ("ball", "ig_gb")}
    assert run({**clean, "planes": only_stations}).decisions == []  # m1 / m5 / 50 / heel / th are exact from FL
    for gone in ("ball", "ig_gb"):
        m = {**clean, "planes": {k: v for k, v in planes.items() if k != gone}}
        assert level(run(m), f"missing planes.{gone}") == BLOCK
        assert level(run(m, "print"), f"missing planes.{gone}") == BLOCK
    no_instep = {**clean, "IG_GB": None, "planes": {k: v for k, v in planes.items() if k != "ig_gb"}}
    assert run(no_instep).decisions == []  # without IG_GB the instep plane is not used


def test_uncertainty_provenance_and_missing_file(clean):
    for prov, want_dev, want_print in (("dev_estimate", WARN, BLOCK), ("measured", None, None), (None, WARN, BLOCK), ("something_else", WARN, BLOCK)):
        u = replace(assumed_uncertainty(), provenance=prov)  # (no component list)
        for mode, want in (("development", want_dev), ("print", want_print)):
            d = run(clean, mode, unc=u)
            got = [x.level for x in d.decisions if x.item != "intrinsics"]
            assert got == ([] if want is None else [want]), (prov, mode)
            # the file's own component list decides, not the provenance: no list → the loader adds the fx term, measured or not
            assert "intrinsics" in d.sigma_terms, (prov, mode)
            declared = run(clean, mode, unc=replace(u, components=("triangulation", "intrinsics")))
            assert "intrinsics" not in declared.sigma_terms and [x.level for x in declared.decisions] == got, (prov, mode)
    for mode, want in (("development", WARN), ("print", BLOCK)):  # a missing file: the assumed σ is no guarantee for a printed shoe
        d = run(clean, mode, unc=None)
        assert level(d, "uncertainty file missing") == want and "intrinsics" in d.sigma_terms
    assert assumed_uncertainty().provenance == "dev_estimate"


def test_intrinsics_term_is_separate_from_sigma_ground(clean):
    names = ("FL", "FW", "BW", "BG", "IG_GB", "IH")
    base = replace(assumed_uncertainty(names=names), sigma_ground=0.4)
    d = run(clean, unc=base)
    assert d.sigma_terms == ["intrinsics"] and level(d, "intrinsics") == IGNORE  # information, not a warning
    assert [w.item for w in d.warnings] == ["provenance=dev_estimate"]
    _, u = apply_disposition(clean, base, d)
    dv = np.diag(u.cov_total) - np.diag(base.cov_total)
    want = {"FL": 0.30, "FW": 0.24, "BW": 0.24, "IG_GB": 0.52}
    assert dv == pytest.approx([want.get(n, 0.0) ** 2 for n in names])  # fx ±1 % ↔ FL 0.30, FW 0.24, IG_GB 0.52 mm
    assert u.sigma_ground == 0.4  # σ_ground (the paper-surface height uncertainty) does not take the fx error
    _, same = apply_disposition(clean, replace(base, provenance="measured"), run(clean))
    assert same.extra_sigma == {}  # (run(clean) assesses a measured file that declares its intrinsics component)


def test_a_declared_intrinsics_component_is_not_added_twice(clean):
    names = ("FL", "FW", "BW", "BG", "IG_GB", "IH")
    base = replace(assumed_uncertainty(names=names), sigma_ground=0.4)
    for comps, added in ((None, True), ((), True), (("triangulation", "pose"), True), (("triangulation", "intrinsics"), False),
                         (("Intrinsics_Shared",), False), (("pose", " intrinsics_fx"), False)):
        d = run(clean, unc=replace(base, provenance="measured", components=comps))
        assert ("intrinsics" in d.sigma_terms) == added, comps
        _, u = apply_disposition(clean, replace(base, provenance="measured", components=comps), d)
        assert bool(u.extra_sigma) == added, comps
    assert "intrinsics" in run(clean, unc=None).sigma_terms  # a missing file gets the term too


def test_the_intrinsics_declaration_is_read_per_quantity_through_std_source(clean):
    """The exporter writes ``components: ["intrinsics"]`` once for the file, but only the σ of FL, FW (and the BW that follows FW) come from
    the direct measurement, whose σ has its own fx term; IG_GB and the rest come from a table or the assumed σ and get the loader's term."""
    names = ("FL", "FW", "BW", "BG", "IG_GB", "IH")
    b4 = "b4 constrained (model, k=1)"
    src = {"FL": b4, "FW": b4, "BW": "FW (BW follows FW)", "BG": "assumed development sigma of the contract", "IG_GB": "assumed development sigma of the contract", "IH": "table: dev"}
    base = replace(assumed_uncertainty(names=names), sigma_ground=0.4, provenance="dev_estimate", components=("intrinsics",))
    u = replace(base, std_source=src)
    assert [u.carries_intrinsics(n) for n in names] == [True, True, True, False, False, False]
    d = run(clean, unc=u)
    assert d.sigma_terms == ["intrinsics"] and level(d, "intrinsics") == IGNORE
    _, out = apply_disposition(clean, u, d)
    assert out.extra_sigma == {"intrinsics": {"IG_GB": 0.52}}  # FL, FW, BW carry the term already
    dv = np.diag(out.cov_total) - np.diag(u.cov_total)
    assert dv == pytest.approx([{"IG_GB": 0.52}.get(n, 0.0) ** 2 for n in names])
    # every quantity the term covers comes from B4 (or follows it): nothing is added
    allb4 = replace(u, std_source={**src, "IG_GB": b4})
    assert "intrinsics" not in run(clean, unc=allb4).sigma_terms
    # no source list: the declaration holds for the whole file; a source list that leaves a quantity out does not cover it
    assert all(replace(base, std_source=None).carries_intrinsics(n) for n in names)
    assert "intrinsics" not in run(clean, unc=replace(base, std_source=None)).sigma_terms
    partial = replace(base, std_source={"FL": b4, "FW": b4})
    assert [partial.carries_intrinsics(n) for n in names] == [True, True, False, False, False, False]
    assert apply_disposition(clean, partial, run(clean, unc=partial))[1].extra_sigma == {"intrinsics": {"BW": 0.24, "IG_GB": 0.52}}
    # B4 only for FL (FW from a table): FW and BW get the term, FL does not
    fl_only = replace(base, std_source={**src, "FW": "table: dev", "BW": "assumed development sigma of the contract"})
    assert apply_disposition(clean, fl_only, run(clean, unc=fl_only))[1].extra_sigma == {"intrinsics": {"FW": 0.24, "BW": 0.24, "IG_GB": 0.52}}
    # not declared: everything is added, whatever the sources say
    undeclared = replace(u, components=("pose",))
    assert apply_disposition(clean, undeclared, run(clean, unc=undeclared))[1].extra_sigma == {"intrinsics": {"FL": 0.30, "FW": 0.24, "BW": 0.24, "IG_GB": 0.52}}


def test_std_source_is_read_from_the_file_and_written_back():
    base = assumed_uncertainty(names=("FL", "FW", "IG_GB"))
    d = {**base.to_dict(), "components": ["intrinsics"], "std_source": {"FL": "b4 constrained", "FW": "b4 constrained", "IG_GB": "assumed"}}
    u = UncertaintyModel.from_dict(d)
    assert u.std_source == d["std_source"] and [u.carries_intrinsics(n) for n in u.names] == [True, True, False]
    assert UncertaintyModel.from_dict(u.to_dict()).std_source == d["std_source"]
    assert u.subset(["FL", "IG_GB"]).std_source == {"FL": "b4 constrained", "IG_GB": "assumed"}
    assert "std_source" not in base.to_dict() and UncertaintyModel.from_dict(base.to_dict()).std_source is None
    for bad in ("b4", ["FL"], {"FL": 3}):
        with pytest.raises(ContractError):
            UncertaintyModel.from_dict({**d, "std_source": bad})


def test_components_are_read_from_the_file_and_written_back():
    base = assumed_uncertainty()
    d = base.to_dict()
    assert "components" not in d and UncertaintyModel.from_dict(d).components is None and not UncertaintyModel.from_dict(d).declares_intrinsics
    for raw, names in ((["pose", "intrinsics"], ("pose", "intrinsics")), ({"pose": {"FL": 0.4}, "intrinsics_shared": {"FL": 0.3}}, ("pose", "intrinsics_shared")),
                       ([{"name": "triangulation"}, {"name": "intrinsics", "shared": True}], ("triangulation", "intrinsics"))):
        u = UncertaintyModel.from_dict({**d, "components": raw})
        assert u.components == names and u.declares_intrinsics
        assert UncertaintyModel.from_dict(u.to_dict()).components == names  # round trip
        assert u.subset(["FL", "FW"]).components == names
    assert not UncertaintyModel.from_dict({**d, "components": ["pose"]}).declares_intrinsics
    for bad in ("pose", 3, [1, 2], [{"x": 1}]):
        with pytest.raises(ContractError):
            UncertaintyModel.from_dict({**d, "components": bad})


def test_a_required_quantity_cannot_be_nulled(clean):
    d = run(with_flags(clean, "section_empty:50"))  # the table says "set IG and IH to null", but the contract requires them
    assert d.blocked and level(d, "IG/IH undefined") == BLOCK
    assert level(run(with_flags(clean, "hph_band_open")), "hph_band_open") == WARN and run(with_flags(clean, "hph_band_open")).nulled == ["HPH"]
    assert run(with_flags(clean, "section_empty:ig_gb_top", "section_empty:th")).nulled == ["IG_GB", "TH"]


def test_a_blocked_case_adds_no_sigma_terms(clean):
    d = run(with_flags(clean, "toe2_split", "toe2_undefined"))
    assert d.blocked and d.sigma_terms == ["axis"]  # the warning's own term is listed, but nothing is applied to a blocked case
    assert run(with_flags(clean, "toe2_undefined")).sigma_terms == []


def test_invalid_mode_is_refused(clean):
    with pytest.raises(ValueError, match="mode"):
        run(clean, "production")


# ---- through the loader --------------------------------------------------------------------------------------------


def write(tmp_path, foot, m, unc):
    V, F = foot
    save_foot_input(tmp_path, V, F, m, unc)
    return tmp_path


def test_loader_blocks_with_the_reasons(tmp_path, foot, clean):
    m = with_flags(clean, "toe2_undefined", "ball_plane_oblique", "toe2_split")
    write(tmp_path, foot, m, measured_unc())
    with pytest.raises(ContractBlocked) as e:
        load_foot_input(tmp_path)
    assert {r.item for r in e.value.reasons} == {"toe2_undefined", "ball_plane_oblique"}
    assert "toe2_undefined" in str(e.value) and "ball_plane_oblique" in str(e.value) and isinstance(e.value, ValueError)
    assert e.value.foot_input.blocked
    again = pickle.loads(pickle.dumps(e.value))  # batch runs raise it in a worker process: the reasons must survive the trip
    assert [r.item for r in again.reasons] == [r.item for r in e.value.reasons] and str(again) == str(e.value)
    fi = load_foot_input(tmp_path, on_block="return")  # tabulating many cases
    assert fi.blocked and fi.disposition.summary()["blocked"] and any(w.startswith("[block] toe2_undefined") for w in fi.warnings)
    assert fi.uncertainty.extra_sigma == {}  # nothing is applied to a blocked input
    with pytest.raises(ValueError, match="on_block"):
        load_foot_input(tmp_path, on_block="ignore")


def test_loader_applies_warnings(tmp_path, foot, clean):
    names = tuple(k for k in ALL)
    m = with_flags(clean, "toe2_window_edge", "hph_band_open", "ig_gb_note_does_not_exist", "fragment_removed")
    m["HPH"] = 21.0  # a stale value next to the flag: the rule makes HPH undefined
    write(tmp_path, foot, m, measured_unc(names))
    fi = load_foot_input(tmp_path)
    assert not fi.blocked and fi.spec_version == "spec-v2.4"
    assert "HPH" not in fi.measure and "HPH" not in fi.uncertainty.names and fi.targets().HPH is None
    # (the girth estimates declare that their σ has no fx term, whatever the file's blanket declaration says: IG_GB gets the loader's term)
    assert fi.uncertainty.extra_sigma == {"axis": {"FL": 1.0, "BW": 1.0, "BG": 2.0}, "intrinsics": {"IG_GB": 0.52}}
    texts = "\n".join(fi.warnings)
    assert "[warn] toe2_window_edge" in texts and "[warn] hph_band_open" in texts and "[warn] ig_gb_note_does_not_exist" in texts
    assert "fragment_removed" not in texts  # ignore-level: logged only, not a warning
    assert sorted(d.item for d in fi.disposition.ignored) == ["fragment_removed", "girth_from_regression", "intrinsics"]  # (the last two: the girth route and the loader's fx term for IG_GB)


def test_ignored_flags_are_logged(tmp_path, foot, clean, caplog):
    write(tmp_path, foot, with_flags(clean, "toe2_window", "coarse_mesh"), measured_unc())
    with caplog.at_level(logging.INFO, logger="shoe_cavity.quality"):
        fi = load_foot_input(tmp_path)
    text = " ".join(r.getMessage() for r in caplog.records if r.name == "shoe_cavity.quality")
    assert "toe2_window" in text and "coarse_mesh" in text
    assert fi.warnings == [] and not fi.blocked


def test_print_path(tmp_path, foot, clean):
    write(tmp_path / "a", foot, clean, measured_unc())
    assert not load_foot_input(tmp_path / "a", mode="print").blocked  # measured uncertainty, recorded footedness: fine
    write(tmp_path / "b", foot, clean, assumed_uncertainty())  # a development estimate
    assert load_foot_input(tmp_path / "b").warnings and not load_foot_input(tmp_path / "b").blocked
    with pytest.raises(ContractBlocked, match="dev_estimate"):
        load_foot_input(tmp_path / "b", mode="print")
    write(tmp_path / "c", foot, with_flags(clean, "footedness_inferred"), measured_unc())
    assert not load_foot_input(tmp_path / "c").blocked
    with pytest.raises(ContractBlocked, match="footedness_inferred"):
        load_foot_input(tmp_path / "c", mode="print")
    write(tmp_path / "d", foot, clean, measured_unc())
    (tmp_path / "d" / "foot_uncertainty.json").unlink()  # no uncertainty file
    fi = load_foot_input(tmp_path / "d")
    assert any("uncertainty file missing" in w for w in fi.warnings) and fi.uncertainty.source == "assumed-dev"
    with pytest.raises(ContractBlocked, match="uncertainty file missing"):
        load_foot_input(tmp_path / "d", mode="print")
    with pytest.raises(ValueError, match="mode"):
        load_foot_input(tmp_path / "d", mode="production")


def test_loader_floor_offset_from_file_or_remeasure(tmp_path, foot, clean):
    for off, ok in ((2.4, True), (3.5, False), (-2.5, False)):
        write(tmp_path / f"f{off}", foot, with_flags(clean, "floor_offset_gt_2mm"), measured_unc())
        m = json.loads((tmp_path / f"f{off}" / "foot_measure.json").read_text())
        m["qc"]["floor_offset"] = off
        (tmp_path / f"f{off}" / "foot_measure.json").write_text(json.dumps(m))
        fi = load_foot_input(tmp_path / f"f{off}", on_block="return")
        assert fi.blocked == (not ok) and fi.disposition.floor_offset == off
        if ok:
            assert fi.uncertainty.sigma_ground == pytest.approx(off)
    # no qc.floor_offset in the file: the loader's own re-measure of the (canonical) mesh decides — the synthetic foot stands on z = 0
    m = {k: v for k, v in clean.items()}
    m["qc"] = {"flags": []}
    write(tmp_path / "re", foot, m, measured_unc())
    fi = load_foot_input(tmp_path / "re")
    assert fi.disposition.floor_offset == pytest.approx(0.0, abs=0.5)
    no_feat = load_foot_input(tmp_path / "re", compute_features=False)
    assert no_feat.disposition.floor_offset is None


def test_old_definition_version_blocks_in_the_loader(tmp_path, foot, clean):
    write(tmp_path, foot, {**clean, "spec_version": "spec-v2.2", "version": "spec-v2.2"}, measured_unc())
    with pytest.raises(ContractBlocked, match="spec-v2.2"):
        load_foot_input(tmp_path)
    write(tmp_path / "n", foot, {**clean, "spec_version": "spec-v2.5"}, measured_unc())
    fi = load_foot_input(tmp_path / "n")
    assert fi.spec_version == "spec-v2.5" and any("spec_version" in w and "v2.5" in w for w in fi.warnings)


def test_uncertainty_file_carries_provenance_and_spec_version(tmp_path, foot, clean):
    u = replace(measured_unc(), spec_version="spec-v2.3")
    d = u.to_dict()
    assert d["provenance"] == "measured" and d["spec_version"] == "spec-v2.3"
    r = UncertaintyModel.from_dict(json.loads(json.dumps(d)))
    assert r.provenance == "measured" and r.spec_version == "spec-v2.3"
    bare = {k: v for k, v in assumed_uncertainty().to_dict().items() if k not in ("provenance", "spec_version")}
    assert UncertaintyModel.from_dict(bare).provenance is None
    write(tmp_path, foot, clean, u)
    fi = load_foot_input(tmp_path)
    assert any("uncertainty spec_version" in w for w in fi.warnings)  # estimated for another definition version


def test_dev_foot_input_records_the_disposition_but_changes_nothing(foot):
    fi = dev_foot_input(*foot, "left", axis="given")
    assert fi.disposition is not None and fi.spec_version == SPEC_VERSION and not fi.blocked
    assert fi.disposition.mode == "development" and fi.uncertainty.extra_sigma == {}  # the assumed σ stays as it is
    assert "toe2_window_edge" in {d.item for d in fi.disposition.warnings}
