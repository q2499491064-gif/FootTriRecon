"""The alternative design's override (``demo_milestone3.make_config`` ``girth_slack``): only the loose limit of the two girth rows moves; the
centring target stays at the original band centre unless asked otherwise."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # (demo_milestone3 draws figures)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import demo_milestone3 as D  # noqa: E402


def test_the_slack_moves_only_the_loose_limit_of_the_named_rows():
    base = D.make_config({})
    cfg = D.make_config({"girth_slack": {"ball_girth": 3.5, "instep_girth": 3.7}})
    for q, extra in (("ball_girth", 3.5), ("instep_girth", 3.7)):
        b0, b1 = getattr(base.bands, q), getattr(cfg.bands, q)
        assert b1.lo == b0.lo and b1.hi == pytest.approx(b0.hi + extra)
        assert b1.centre == pytest.approx(b0.centre)  # the centring term still aims at the original band centre
        assert "placeholder" in b1.source
    for q in ("toe", "ball_width", "heel_width"):  # the other rows keep both sides as they were
        assert (getattr(cfg.bands, q).lo, getattr(cfg.bands, q).hi) == (getattr(base.bands, q).lo, getattr(base.bands, q).hi)
    assert (cfg.bands.ball_girth.lo, cfg.bands.ball_girth.hi) == (-3.0, 7.5) and (cfg.bands.instep_girth.lo, cfg.bands.instep_girth.hi) == (0.0, 10.7)


def test_the_centre_can_follow_the_widened_band():
    base = D.make_config({})
    cfg = D.make_config({"girth_slack": {"ball_girth": 3.5}, "girth_slack_centre": "moves"})
    assert cfg.bands.ball_girth.centre == pytest.approx(0.5 * (-3.0 + 7.5)) and cfg.bands.ball_girth.centre != base.bands.ball_girth.centre
    assert cfg.bands.instep_girth.hi == base.bands.instep_girth.hi  # a row that is not named is untouched


def test_the_required_sigma_and_the_needed_widening_are_inverse():
    import alt_girth_slack as A

    for delta in (0.0, 2.0, 3.5, 8.0):
        assert A.delta_adj_needed(A.sigma_required(delta)) == pytest.approx(delta, abs=1e-6)
    assert A.sigma_required(0.0) == pytest.approx(1.85, abs=0.01) and A.sigma_required(3.5) == pytest.approx(2.85, abs=0.01)  # the report's σ_req of BG at ε 1 % / 10 %
    assert A.sigma_required(3.5) > A.sigma_required(2.0) > A.sigma_required(0.0)


def test_loose_slack_reaches_the_width_rows_and_labels_them():
    base = D.make_config({})
    cfg = D.make_config({"loose_slack": {"heel_width": 30.0}, "girth_slack": {"ball_girth": 3.5}})
    hw0, hw1 = base.bands.heel_width, cfg.bands.heel_width
    assert hw1.lo == hw0.lo and hw1.hi == pytest.approx(hw0.hi + 30.0) and hw1.centre == pytest.approx(hw0.centre)
    assert "tolerated looseness" in hw1.source and "laces" in cfg.bands.ball_girth.source  # a width row has no laces to absorb the slack
    assert (cfg.bands.ball_width.lo, cfg.bands.ball_width.hi) == (base.bands.ball_width.lo, base.bands.ball_width.hi)


def test_the_connected_default_leaves_the_heel_width_out_of_the_chance_constraints():
    from shoe_cavity.config import ShoeConfig
    from shoe_cavity.last_metrics import FootTargets
    from shoe_cavity.linearize import QuantityTable

    foot = FootTargets(FL=258.0, FW=104.0, BG=255.0, IG=250.0, HW=64.0)

    def row(cfg):
        t = QuantityTable.build(foot, cfg)
        k = t.names.index("heel_width")
        return bool(t.constrained[k]), bool(t.loose_constrained[k])

    assert row(ShoeConfig.alternative()) == (False, False)  # reported, neither side designed on
    assert row(ShoeConfig.alternative(heel_width="tight")) == (True, True) and row(ShoeConfig()) == (True, True)


def test_the_alternative_preset_is_the_connected_default_and_the_two_sided_design_the_control():
    from shoe_cavity.config import ALTERNATIVE_SLACK, ShoeConfig, widen_loose_limits

    control, alt = ShoeConfig(), ShoeConfig.alternative()
    assert control.bands.tight_only_quantities() == frozenset()  # the two-sided design (the control, and what the stored M3 results refer to)
    assert alt.bands.tight_only_quantities() == frozenset({"BG", "IG_GB"})  # the heel width is reported only (decision thread 2026-10-23) ...
    assert alt.bands.report_only_quantities() == frozenset({"HW"}) and "heel_width" in alt.bands.report_only and "heel_protrusion" in alt.bands.report_only
    hw_tight = ShoeConfig.alternative(heel_width="tight")  # ... the earlier design keeps it on its tight side
    assert hw_tight.bands.tight_only_quantities() == frozenset({"BG", "IG_GB", "HW"}) and hw_tight.bands.report_only == ("heel_protrusion",)
    assert D.make_config({"design": "alternative_hw"}).bands == hw_tight.bands and D.make_config({"design": "alternative_hw"}).bands != alt.bands
    with pytest.raises(ValueError):
        ShoeConfig.alternative(heel_width="loose")
    b = alt.bands
    assert (b.ball_girth.lo, b.ball_girth.hi) == (-3.0, 7.5) and (b.instep_girth.lo, b.instep_girth.hi) == (0.0, 10.7)
    assert (b.heel_width.lo, b.heel_width.hi, b.heel_width.loose_slack) == (-2.0, 4.0, 2.0)  # HW +4 mm is an absolute amount of last − foot (the band's own limit is +2)
    assert (b.ball_girth.loose_slack, b.instep_girth.loose_slack) == (3.5, 3.7)
    for q in ("toe", "ball_width", "instep_height"):  # FL (through the size), FW / BW keep both sides; the height is a floor already
        assert getattr(b, q) == getattr(control.bands, q)
    for q in ("ball_girth", "instep_girth", "heel_width"):  # the centring target stays the original band centre
        assert getattr(b, q).centre == pytest.approx(getattr(control.bands, q).centre)
    assert D.make_config({"design": "alternative"}).bands == b  # the demo's override reaches the same preset
    assert D.make_config({"design": "alternative", "loose_slack": {"heel_width": 4.4}}).bands.heel_width.hi == pytest.approx(6.4)  # ... and can be overridden per row
    assert ShoeConfig.alternative({"ball_girth": 1.0}).bands.tight_only_quantities() == frozenset({"BG"})
    assert ShoeConfig.alternative({"ball_girth": 1.0}, heel_width="tight").bands.tight_only_quantities() == frozenset({"BG"})  # (no heel_width slack: nothing raised)
    assert set(ALTERNATIVE_SLACK) == {"ball_girth", "instep_girth", "heel_width"}
    with pytest.raises(ValueError):  # a row without a loose limit has nothing to raise
        widen_loose_limits(control.bands, {"instep_height": 1.0})
