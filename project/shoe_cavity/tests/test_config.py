import json

import pytest

from shoe_cavity.config import AllowanceBands, Band, ShoeConfig


def test_band_properties_and_validation():
    b = Band(-3.0, 3.0)
    assert b.centre == 0.0 and b.width == 6.0
    one = Band(0.0, None)
    assert one.centre != one.centre and one.width == float("inf")  # NaN centre, no loose limit
    with pytest.raises(ValueError):
        Band(2.0, 1.0)


def test_defaults_follow_gb_t_3293_2017():
    c = ShoeConfig()
    b = c.bands
    # decision thread 2026-10-16 (updated from the national standard): length, ball girth, instep girth; spec v2.1: no TH band
    assert (b.toe.lo, b.toe.hi) == (10.0, 20.0)
    assert (b.ball_girth.lo, b.ball_girth.hi) == (-3.0, 4.0)
    assert (b.instep_girth.lo, b.instep_girth.hi) == (0.0, 7.0)
    assert b.toe_thickness is None and not b.active("toe_thickness")  # the GB head-thickness band does not apply to the u = 0.90 TH
    assert (b.heel_protrusion.lo, b.heel_protrusion.hi) == (3.0, 5.5) and b.loose_report_only == ("heel_protrusion",)
    assert (b.ball_width.lo, b.ball_width.hi) == (0.0, 4.0) and (b.heel_width.lo, b.heel_width.hi) == (-2.0, 2.0)  # unchanged
    assert b.heel_clearance == 5.5 and c.insole_thickness == 0.0
    assert (b.instep_height.lo, b.instep_height.hi) == (-1.0, None) and b.active("instep_height")  # the old two-sided IH band is void; only the geometric floor (tight side) is left
    s = c.steps  # table 6, men 255
    assert (s.length, s.ball_girth, s.instep_girth, s.basic_width) == (5.0, 3.5, 3.6, 1.3)
    assert (s.toe_thickness, s.heel_protrusion_height, s.back_height, s.total_front_spring) == (0.4, 0.3, 1.4, 0.4)
    assert (s.type_ball_girth, s.type_basic_width, s.type_height) == (7.0, 2.5, 0.7)
    assert c.section_pairing == "absolute"  # spec v2.1 4.5: same position, x_last = x_foot − heel clearance


def test_every_band_and_the_steps_carry_a_source_tag():
    c = ShoeConfig()
    tags = set(c.sources)
    assert {"G", "S1", "S4", "lit", "est"} <= tags
    for name in c.bands.names():
        src = c.bands.band(name).source
        assert src.startswith("[") and src.split("]")[0].strip("[").split(",")[0].split()[0] in tags, (name, src)
    assert "G" in c.steps.source and "est" in c.steps.source
    assert set(c.bands.names()) == {"toe", "ball_girth", "ball_width", "instep_girth", "heel_width", "heel_protrusion", "instep_height"}


def test_for_sex_sets_the_table_6_targets():
    m, f = ShoeConfig.for_sex("male"), ShoeConfig.for_sex("female")
    assert m.bands.toe.centre == 18.4 and f.bands.toe.centre == 10.8
    assert m.bands.ball_girth.centre == 2.5 and f.bands.ball_girth.centre == -2.5
    assert (m.bands.heel_clearance, f.bands.heel_clearance) == (6.5, 4.5)
    assert m.bands.heel_protrusion.centre == 4.3 and f.bands.heel_protrusion.target == 3.9 and f.steps.toe_thickness == 0.3
    assert (m.bands.toe.lo, m.bands.toe.hi) == (10.0, 20.0)  # the bands themselves do not depend on the sex
    assert ShoeConfig().bands.toe.centre == 15.0
    with pytest.raises(ValueError):
        ShoeConfig.for_sex("other")


def test_json_round_trip_and_partial_override(tmp_path):
    c = ShoeConfig()
    c.bands.ball_girth = Band(-2.0, 2.5, "GB/T 3293-2017 (placeholder)")
    c.steps.type_quantum_girth = 7.0
    c.ffd.d_max = 3.0
    p = tmp_path / "cfg.json"
    c.to_json(p)
    c2 = ShoeConfig.from_json(p)
    assert c2.to_dict() == c.to_dict()
    # a partial file only overrides what it names; unknown keys are ignored
    p.write_text(json.dumps({"steps": {"length": 4.0, "nonsense": 1}, "bands": {"ball_width": {"lo": 1, "hi": 5}}}))
    c3 = ShoeConfig.from_json(p)
    assert c3.steps.length == 4.0 and c3.steps.ball_girth == 3.5
    assert (c3.bands.ball_width.lo, c3.bands.ball_width.hi) == (1, 5)
    assert c3.bands.toe.hi == 20.0
    # a one-sided band (hi = null), a target and the sex survive the JSON round trip
    c4 = ShoeConfig.for_sex("female")
    c4.bands.heel_width = Band(0.0, None, "one-sided")
    c4.to_json(p)
    c5 = ShoeConfig.from_json(p)
    assert c5.bands.heel_width.hi is None and c5.bands.toe.target == 10.8 and c5.sex == "female" and c5.to_dict() == c4.to_dict()
    # report-only switches survive as tuples
    c4.bands.report_only = ("instep_girth",)
    c4.to_json(p)
    c6 = ShoeConfig.from_json(p)
    assert c6.bands.report_only == ("instep_girth",) and c6.bands.loose_report_only == ("heel_protrusion",)


def test_invalid_pairing_is_rejected():
    with pytest.raises(ValueError):
        ShoeConfig.from_dict({"section_pairing": "nearest"})


def test_band_lookup():
    b = AllowanceBands()
    assert b.band("heel_width").hi == 2.0
    with pytest.raises(KeyError):
        b.band("heel_clearance")
