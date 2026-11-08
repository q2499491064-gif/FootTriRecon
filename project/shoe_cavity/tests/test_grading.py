import numpy as np
import pytest

from shoe_cavity.config import ShoeConfig
from shoe_cavity.grading import grade, grade_lattice, scale_lattice, select_size, template_quantities
from shoe_cavity.last_metrics import FootTargets, lattice_style, style_vector


def foot(FL=265.0, FW=100.0, BG=262.0, IG=262.0, HW=66.0):
    return FootTargets(FL=FL, FW=FW, BG=BG, IG=IG, HW=HW)


@pytest.fixture(scope="module")
def tmpl(base_lattice, cfg):
    return template_quantities(base_lattice, cfg)


def test_template_quantities(tmpl, base_lattice):
    assert tmpl["L"] == pytest.approx(base_lattice.length)
    assert "toe_allowance" not in tmpl
    assert 100 < tmpl["ball_width"] < 108 and 250 < tmpl["ball_girth"] < 266


def test_select_size_rounds_to_whole_sizes(tmpl, cfg):
    f = foot(FL=265.0)
    c = select_size(f, tmpl, cfg)
    assert c.L_target == pytest.approx(265.0 + 15.0 - cfg.bands.frame_offset)  # frame version 2: 5.5 − 4.75
    assert c.n_size == round((c.L_target - tmpl["L"]) / 5.0)
    assert c.L_last == pytest.approx(tmpl["L"] + 5.0 * c.n_size)
    # the rounded last stays within half a size of the target → the toe allowance stays inside its band
    a_toe = c.L_last - f.FL + cfg.bands.frame_offset
    assert cfg.bands.toe.lo <= a_toe <= cfg.bands.toe.hi
    assert abs(c.L_last - c.L_target) <= 2.5 + 1e-9


def test_continuous_size_and_fit_type_quantum(tmpl):
    cfg = ShoeConfig()
    cfg.steps.size_quantum = 0.0
    c = select_size(foot(FL=262.3), tmpl, cfg)
    assert c.L_last == pytest.approx(c.L_target)
    cfg = ShoeConfig()
    cfg.steps.type_quantum_girth = 7.0
    c = select_size(foot(BG=270.0), tmpl, cfg)
    assert c.type_shift_girth == pytest.approx(round(c.type_shift_girth / 7.0) * 7.0)
    # without a quantum the ball girth target is met exactly
    c0 = select_size(foot(BG=270.0), tmpl, ShoeConfig())
    assert c0.ball_girth == pytest.approx(270.0 + ShoeConfig().bands.ball_girth.centre)


def test_steps_are_per_size_arithmetic(tmpl, cfg):
    """One size up (fit type fixed by construction) moves the targets by the configured steps."""
    c = select_size(foot(FL=265.0, BG=262.0), tmpl, cfg)
    c1 = select_size(foot(FL=265.0 + 5.0, BG=262.0), tmpl, cfg)
    assert c1.n_size == c.n_size + 1
    assert c1.L_last - c.L_last == pytest.approx(5.0)
    # same ball girth target (type absorbs the girth step), width follows step + type ratio
    assert c1.ball_girth == pytest.approx(c.ball_girth)
    expect_dw = 1.3 + (c1.type_shift_girth - c.type_shift_girth) * 1.3 / 3.5
    assert c1.ball_width - c.ball_width == pytest.approx(expect_dw)


def test_identity_grade(base_lattice, tmpl, cfg):
    FL = tmpl["L"] - cfg.bands.toe.centre + cfg.bands.frame_offset
    # the template is evaluated in the nominal planes of its own foot (FW = 0.375 FL): a foot with those planes is the identity
    f = foot(FL=FL, FW=0.375 * FL, BG=tmpl["ball_girth"] - cfg.bands.ball_girth.centre)
    r = grade(f, base_lattice, cfg)
    assert r.choice.n_size == 0 and r.choice.type_shift_girth == pytest.approx(0.0, abs=1e-9)
    assert r.scales["sx"] == pytest.approx(1.0) and r.scales["sy"] == pytest.approx(1.0, abs=1e-3)
    assert r.scales["sz"] == pytest.approx(1.0, abs=1e-3)
    assert np.abs(r.lattice.P - base_lattice.P).max() < 0.05


@pytest.mark.parametrize("FL,BG", [(250.0, 245.0), (265.0, 268.0), (280.0, 272.0)])
def test_grade_hits_targets_and_keeps_the_sole(base_lattice, cfg, FL, BG):
    f = foot(FL=FL, BG=BG)
    r = grade(f, base_lattice, cfg)
    ch = r.choice
    assert r.lattice.length == pytest.approx(ch.L_last)
    assert r.lattice.P[:, :, 0].max() == pytest.approx(ch.L_last)
    q = r.quantities
    assert q["ball_width"] == pytest.approx(ch.ball_width, abs=5e-3)
    assert q["ball_girth"] == pytest.approx(ch.ball_girth, abs=5e-3)
    assert r.allowances["ball_girth"]["allowance"] == pytest.approx(cfg.bands.ball_girth.centre, abs=5e-3)
    assert r.allowances["toe_allowance"]["inside"]
    # style: absolute heel rise and toe spring do not change with the size; pitch only via the length
    for k in ("heel_rise", "toe_spring"):
        assert r.style_after[k] == pytest.approx(r.style_before[k], abs=0.03), k
    assert r.style_after["pitch_deg"] == pytest.approx(r.style_before["pitch_deg"] * base_lattice.length / ch.L_last, rel=0.02)
    assert r.style_after["ball_contact_x"] / ch.L_last == pytest.approx(r.style_before["ball_contact_x"] / base_lattice.length, abs=2e-3)
    assert abs(r.instep_girth_residual) < 3.0  # not enforced, reported
    assert r.solver["iterations"] <= 6


def test_scale_lattice_is_a_linear_map_of_the_control_points(base_lattice):
    a = scale_lattice(base_lattice, 1.02, 1.03, 1.04)
    b = scale_lattice(base_lattice, 1.0, 1.0, 1.0)
    assert np.allclose(b.P, base_lattice.P)
    assert a.length == pytest.approx(base_lattice.length * 1.02)
    # poles stay single points
    assert np.ptp(a.P[0], axis=0).max() < 1e-9 and np.ptp(a.P[-1], axis=0).max() < 1e-9
    # station bottom heights are fixed by construction
    sa, sb = lattice_style(a), lattice_style(base_lattice)
    assert sa.heel_rise == pytest.approx(sb.heel_rise, abs=0.03)


def test_grading_does_not_mutate_the_template(base_lattice, cfg):
    P0 = base_lattice.P.copy()
    grade(foot(FL=250.0), base_lattice, cfg)
    assert np.array_equal(base_lattice.P, P0)


def test_forced_size_overrides_the_nearest(base_lattice, cfg):
    f = foot(FL=258.0, BG=259.0)
    near = grade(f, base_lattice, cfg)
    up = grade(f, base_lattice, cfg, n_size=near.choice.n_size + 1.0)
    assert up.choice.L_last - near.choice.L_last == pytest.approx(5.0)
    assert up.choice.ball_girth == pytest.approx(near.choice.ball_girth)  # the type absorbs the girth step
