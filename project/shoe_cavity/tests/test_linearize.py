import copy

import numpy as np
import pytest

from shoe_cavity.ffd import SectionFFD
from shoe_cavity.grading import grade
from shoe_cavity.last_metrics import FootTargets
from shoe_cavity.linearize import (
    DESIGN_QUANTITIES,
    STYLE_NAMES,
    QuantityTable,
    linearize,
    make_evaluator,
    style_leakage,
)

FOOT = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IG_GB=247.0)


@pytest.fixture(scope="module")
def setup(base_lattice, cfg):
    ffd = SectionFFD(grade(FOOT, base_lattice, cfg).lattice, cfg.ffd)
    ev = make_evaluator(FOOT.FL, cfg)
    lin = linearize(ffd, ev, step=0.5)
    return ffd, ev, lin


def test_linear_prediction_is_accurate_for_moderate_designs(setup):
    ffd, ev, lin = setup
    rng = np.random.default_rng(0)
    for _ in range(3):
        d = rng.uniform(-1, 1, ffd.n_var) * 2.0  # all variables up to ±2 mm
        got = ev(ffd.apply(d))
        pred = lin.predict(d)
        for n, p in zip(lin.names, pred):
            assert got[n] == pytest.approx(p, abs=0.15), n


def test_relinearisation_at_the_solution_removes_the_error(setup):
    ffd, ev, lin = setup
    rng = np.random.default_rng(1)
    d = rng.uniform(-1, 1, ffd.n_var) * ffd.cfg.d_max
    lin2 = linearize(ffd, ev, d0=d, step=0.5)
    for n in DESIGN_QUANTITIES:
        assert lin2.value(n) == pytest.approx(ev(ffd.apply(d))[n], abs=1e-9)
    d_small = d + rng.normal(size=ffd.n_var) * 0.1
    got = ev(ffd.apply(d_small))
    for n, p in zip(lin2.names, lin2.predict(d_small)):
        assert got[n] == pytest.approx(p, abs=0.05), n


def test_style_rows_vanish_and_leakage_is_zero(setup):
    ffd, ev, lin = setup
    for n in STYLE_NAMES:
        assert np.abs(lin.row(n)).max() < 1e-3, n
    d = np.random.default_rng(2).choice([-1.0, 1.0], ffd.n_var) * ffd.bounds
    leak = style_leakage(ffd, ev, d)
    assert abs(leak["heel_rise"]) < 0.03 and abs(leak["toe_spring"]) < 0.03
    assert abs(leak["pitch_deg"]) < 0.02 and abs(leak["ball_contact_x"]) < 0.3


def test_design_quantities_respond_to_the_variables(setup):
    ffd, ev, lin = setup
    G = np.array([lin.row(n) for n in DESIGN_QUANTITIES])
    s = np.linalg.svd(G, compute_uv=False)
    assert s[-1] > 0.05, s  # the banded quantities can be moved independently
    # widening the lateral stretch widens the ball and the heel
    stretch = np.array([n.startswith("w_") for n in ffd.names], float)
    assert lin.row("ball_width") @ stretch > 0 and lin.row("heel_width") @ stretch > 0


def test_subset_evaluator_matches_the_full_one_on_the_named_rows(setup, cfg):
    ffd, ev, _ = setup
    d = np.random.default_rng(3).uniform(-1, 1, ffd.n_var) * 2.0
    lat = ffd.apply(d)
    full = ev(lat)
    rows = ("ball_width", "ball_girth", "heel_width")
    part = ev.subset(rows)(lat)
    for n in rows:
        assert part[n] == full[n], n
    assert np.isnan(part["heel_protrusion"]) and np.isnan(part["instep_girth"])  # blocks that were skipped
    assert part["toe_allowance"] == full["toe_allowance"]
    # a subset Jacobian equals the corresponding rows of the full one
    lin_full = linearize(ffd, ev, step=0.5, names=rows)
    lin_sub = linearize(ffd, ev.subset(rows), step=0.5, names=rows)
    np.testing.assert_allclose(lin_sub.G, lin_full.G, atol=1e-12)


def test_jacobian_model_measures_the_constrained_rows_only(setup, cfg):
    from shoe_cavity.chance import jacobian_model

    ffd, ev, lin = setup
    tab = QuantityTable.build(FOOT, cfg)
    model = jacobian_model(ffd, ev, None, 0.5, tab)
    assert model.names == tab.names
    assert list(model.active) == [bool(c or cl) for c, cl in zip(tab.constrained, tab.loose_constrained)]
    assert model.active[tab.index("instep_girth")]  # constrained again with the GB-aligned base last
    assert np.all(model.G[~model.active] == 0)
    # a report-only row is not measured: its Jacobian row stays 0
    cfg2 = copy.deepcopy(cfg)
    cfg2.bands.report_only = ("instep_girth", "heel_protrusion")
    model2 = jacobian_model(ffd, ev, None, 0.5, QuantityTable.build(FOOT, cfg2))
    assert not model2.active[tab.index("instep_girth")] and np.all(model2.G[tab.index("instep_girth")] == 0)
    k = tab.index("ball_girth")
    np.testing.assert_allclose(model.G[k], lin.row("ball_girth"), atol=1e-12)


def test_default_report_only_rows(cfg):
    """Default: only the heel protrusion is reported, not constrained (decision thread 2026-10-16); the GB instep girth is
    constrained on both sides again (GB-aligned base last)."""
    assert tuple(cfg.bands.report_only) == ("heel_protrusion",)
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, HPH=21.0, IG_GB=247.0)
    t = QuantityTable.build(f, cfg)
    k = t.index("heel_protrusion")
    assert not t.constrained[k] and not t.loose_constrained[k]
    k = t.index("instep_girth")
    assert t.constrained[k] and t.loose_constrained[k]
    for n in ("ball_width", "ball_girth", "heel_width"):
        k = t.index(n)
        assert t.constrained[k] and t.loose_constrained[k]


def test_quantity_table(cfg):
    cfg = copy.deepcopy(cfg)
    cfg.bands.report_only = ()  # every banded quantity constrained
    t = QuantityTable.build(FOOT, cfg)  # FOOT has no TH / HPH → four banded quantities
    assert t.names == list(DESIGN_QUANTITIES[:4])
    assert np.allclose(t.foot, [FOOT.FW, FOOT.BG, FOOT.IG_GB, FOOT.HW])  # the width band compares with FW when BW is absent
    assert t.keys == ["FW", "BG", "IG_GB", "HW"]
    assert np.allclose(t.lo, [0.0, -3.0, 0.0, -2.0]) and np.allclose(t.hi, [4.0, 4.0, 7.0, 2.0])
    assert np.allclose(t.centre, [2.0, 0.5, 3.5, 0.0])
    assert t.centred().names == t.names and t.constrained.all() and t.loose_constrained.all()


def test_quantity_table_uses_bw_and_skips_the_unbanded_toe_thickness(cfg):
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IH=70.0, TH=22.0, BH=40.0, HPH=21.0, BW=93.0, IG_GB=247.0)
    t = QuantityTable.build(f, cfg)
    assert cfg.bands.toe_thickness is None  # spec v2.1: the GB/T [+3, +9] band does not apply to the TH definition
    assert t.names == [n for n in DESIGN_QUANTITIES if n != "toe_thickness"]  # BH and TH have no band → not in the table; IH has the floor
    assert t.foot[t.index("ball_width")] == 93.0 and t.keys[t.index("ball_width")] == "BW"
    assert t.foot[t.index("instep_girth")] == 247.0 and t.keys[t.index("instep_girth")] == "IG_GB"


def test_quantity_table_with_heights(cfg):
    from shoe_cavity.config import Band

    cfg = copy.deepcopy(cfg)
    cfg.bands.toe_thickness = Band(3.0, 9.0, "test")  # a band re-derived for the TH definition would switch the row on
    cfg.bands.report_only = ()
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IH=70.0, TH=22.0, BH=40.0, HPH=21.0, IG_GB=247.0)
    t = QuantityTable.build(f, cfg)
    assert t.names == list(DESIGN_QUANTITIES)  # BH has no band → not in the table
    k = t.index("toe_thickness")
    assert t.foot[k] == 22.0 and (t.lo[k], t.hi[k], t.centre[k]) == (3.0, 9.0, 6.0)
    k = t.index("heel_protrusion")  # tight side constrained, loose side only reported
    assert t.foot[k] == 21.0 and (t.lo[k], t.hi[k]) == (3.0, 5.5) and t.constrained[k] and not t.loose_constrained[k]
    assert t.loose_constrained[: k].all()
    assert "heel_protrusion" not in t.centred().names and "toe_thickness" in t.centred().names
    assert t.select(("ball_girth", "heel_protrusion")).names == ["ball_girth", "heel_protrusion"]


def test_missing_optional_heights_are_skipped(cfg):
    from shoe_cavity.config import Band

    cfg = copy.deepcopy(cfg)
    cfg.bands.toe_thickness = Band(3.0, 9.0, "test")
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IH=70.0, IG_GB=247.0)  # no TH, HPH
    assert QuantityTable.build(f, cfg).names == list(DESIGN_QUANTITIES[:4]) + ["instep_height"]  # IH has the floor row
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IH=70.0)  # no IG_GB: the instep girth row is absent
    assert QuantityTable.build(f, cfg).names == ["ball_width", "ball_girth", "heel_width", "instep_height"]
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IG_GB=247.0)  # no IH: no floor row
    assert QuantityTable.build(f, cfg).names == list(DESIGN_QUANTITIES[:4])


def test_report_only_rows_carry_no_constraint(cfg):
    from shoe_cavity.config import Band

    cfg = copy.deepcopy(cfg)
    cfg.bands.toe_thickness = Band(3.0, 9.0, "test")
    f = FootTargets(FL=255.0, FW=95.0, BG=250.0, IG=248.0, HW=62.0, IH=70.0, TH=22.0, BH=40.0, HPH=21.0, IG_GB=247.0)
    cfg.bands.report_only = ("instep_girth", "heel_protrusion")
    t = QuantityTable.build(f, cfg)
    assert t.names == list(DESIGN_QUANTITIES)  # the rows stay (they are still evaluated and reported)
    for n in ("instep_girth", "heel_protrusion"):
        k = t.index(n)
        assert not t.constrained[k] and not t.loose_constrained[k]
    assert "instep_girth" not in t.centred().names and t.constrained[t.index("ball_girth")] and t.loose_constrained[t.index("toe_thickness")]


def test_one_sided_band_gives_infinite_limit_and_no_centre(cfg):
    from shoe_cavity.config import Band

    cfg = copy.deepcopy(cfg)
    cfg.bands.heel_width = Band(0.0, None, "test")
    t = QuantityTable.build(FOOT, cfg)
    k = t.index("heel_width")
    assert np.isinf(t.hi[k]) and np.isnan(t.centre[k]) and not t.loose_constrained[k]
    assert "heel_width" not in t.centred().names
