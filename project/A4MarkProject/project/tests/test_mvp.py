import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reconstruction.mvp.augmented_lagrangian import AugmentedLagrangian  # noqa: E402
from reconstruction.mvp.b4_io import TAU, parse_b4  # noqa: E402
from reconstruction.mvp.selection import select_start, start_set  # noqa: E402
from reconstruction.mvp.soft_measure import MeasureContext, deltas, soft_sizes  # noqa: E402


def b4(fl=(234.0, 1.0, 231.0, 238.0), fw=(84.0, 0.8, 80.0, 88.0), flags=(), split=True):
    def entry(values):
        estimate, sigma, lower, upper = values
        item = dict(estimate=estimate, lower=lower, upper=upper)
        if split:
            item['sigma_components'] = [dict(name='contour', value=sigma, shared=False), dict(name='fx', value=0.3, shared=True)]
        else:
            item['sigma'] = sigma
        return item
    return dict(FL=entry(fl), FW=entry(fw), qc=dict(flags=list(flags)))


# ---------------------------------------------------------------------------------------------------------- B4 parsing and intervals
def test_point_constraint_uses_the_nonshared_sigma_and_intersects_with_the_bounds():
    r = parse_b4(b4())
    fl, fw = r['sizes']['FL'], r['sizes']['FW']
    assert r['status'] == 'ok' and fl.mode == 'point' and fw.mode == 'point'
    assert fl.kappa == pytest.approx(1.0) and fl.sigma_shared == pytest.approx(0.3)           # kappa from the non-shared part only
    assert (fl.lo, fl.hi) == pytest.approx((233.0, 235.0))
    assert fw.kappa == pytest.approx(0.8) and (fw.lo, fw.hi) == pytest.approx((83.2, 84.8))


def test_kappa_is_capped_by_the_task_tolerance_and_scaled_by_k():
    r = parse_b4(b4(fl=(234.0, 5.0, 220.0, 250.0)), k=2.0)
    assert r['sizes']['FL'].kappa == pytest.approx(TAU['FL'])                                  # min(2.76, 2 * 5)
    r2 = parse_b4(b4(fl=(234.0, 0.5, 220.0, 250.0)), k=0.5)
    assert r2['sizes']['FL'].kappa == pytest.approx(0.25)


def test_bounds_clip_the_interval_and_a_contradiction_falls_back_to_the_hard_bounds():
    clipped = parse_b4(b4(fl=(234.0, 1.0, 234.5, 238.0)))['sizes']['FL']
    assert (clipped.lo, clipped.hi) == pytest.approx((234.5, 235.0))
    conflict = parse_b4(b4(fl=(234.0, 1.0, 240.0, 245.0)))
    assert conflict['sizes']['FL'].mode == 'bounds' and (conflict['sizes']['FL'].lo, conflict['sizes']['FL'].hi) == (240.0, 245.0)
    assert 'mvp_interval_conflict:FL' in conflict['flags']


def test_underconstrained_size_uses_only_the_bounds_and_unsplit_sigma_is_flagged():
    r = parse_b4(b4(flags=['heel_underconstrained']))
    assert r['sizes']['FL'].mode == 'bounds' and r['sizes']['FW'].mode == 'point'
    assert 'mvp_b4_bounds_only:FL' in r['flags']
    unsplit = parse_b4(b4(split=False))
    assert 'mvp_sigma_not_split:FL' in unsplit['flags'] and unsplit['sizes']['FL'].sigma_nonshared == pytest.approx(1.0)


def test_missing_b4_and_mask_anomaly_give_no_constraints():
    assert parse_b4(None)['status'] == 'unavailable' and parse_b4(None)['flags'] == ['mvp_b4_unavailable']
    anomaly = parse_b4(b4(flags=['view_mask_anomaly:medial']))
    assert anomaly['status'] == 'mask_anomaly' and 'mvp_b4_mask_anomaly' in anomaly['flags']
    assert all(c.mode == 'none' for c in anomaly['sizes'].values())


# ----------------------------------------------------------------------------------------------------------------- start selection
def candidates(*rows):
    return [dict(name=n, toc_residual_px=res, M=dict(FL=fl, FW=fw), converged=True) for n, res, fl, fw in rows]


def test_start_set_depends_on_the_hull():
    assert start_set(True) == ['official', 'prior_fwd'] and start_set(False) == ['official', 'prior_fwd', 'prior_rev']


def test_level_one_filters_by_b4_then_toc_residual_decides_among_the_passing_starts():
    constraints = parse_b4(b4())
    result = select_start(candidates(('official', 3.0, 240.0, 84.0), ('prior_fwd', 3.5, 234.2, 84.1), ('prior_rev', 5.0, 234.9, 84.5)), constraints)
    assert result['selected'] == 'prior_fwd' and result['rule'] == 'b4_consistent_then_toc_residual' and result['flags'] == []
    assert [row['passed'] for row in result['table']] == [False, True, True]


def test_no_passing_start_picks_the_smallest_normalised_violation_and_flags_it():
    constraints = parse_b4(b4())
    result = select_start(candidates(('official', 3.0, 240.0, 84.0), ('prior_fwd', 3.5, 236.5, 84.0)), constraints)
    assert result['selected'] == 'prior_fwd' and 'mvp_constraint_unmet' in result['flags'] and result['rule'] == 'smallest_normalised_violation'


def test_without_usable_b4_the_toc_residual_decides_and_close_residuals_with_far_sizes_are_ambiguous():
    for data in (None, b4(flags=['view_mask_anomaly:top'])):
        constraints = parse_b4(data)
        far = select_start(candidates(('official', 3.0, 247.0, 84.0), ('prior_fwd', 3.4, 232.0, 84.0)), constraints)
        assert far['selected'] == 'official' and 'start_ambiguous' in far['flags'] and far['rule'] == 'toc_residual_only'
        near = select_start(candidates(('official', 3.0, 234.0, 84.0), ('prior_fwd', 3.4, 233.0, 84.5)), constraints)
        assert 'start_ambiguous' not in near['flags']
        apart = select_start(candidates(('official', 3.0, 247.0, 84.0), ('prior_fwd', 5.4, 232.0, 84.0)), constraints)
        assert 'start_ambiguous' not in apart['flags']                                          # residuals differ by more than 1 px


def test_bounds_only_b4_falls_back_to_the_toc_residual():
    constraints = parse_b4(b4(flags=['heel_underconstrained', 'fw_underconstrained']))
    assert all(c.mode == 'bounds' for c in constraints['sizes'].values())
    result = select_start(candidates(('official', 3.0, 247.0, 84.0), ('prior_fwd', 3.2, 232.0, 84.0)), constraints)
    assert result['rule'] == 'toc_residual_only' and 'start_ambiguous' in result['flags']


def with_check(rows, checks):
    """candidates() plus M_check = (FL, FW) of the exported mesh measured again, per start name (None: no re-measurement)."""
    out = candidates(*rows)
    for item in out:
        c = checks.get(item['name'])
        if c is not None:
            item['M_check'] = dict(FL=c[0], FW=c[1])
    return out


def test_mesh_check_drops_a_start_whose_exported_mesh_measures_far_from_the_fit_report():
    constraints = parse_b4(b4())
    rows = (('official', 3.0, 234.4, 84.0), ('prior_fwd', 5.0, 234.6, 84.1))
    plain = select_start(candidates(*rows), constraints)
    assert plain['selected'] == 'official'
    checked = select_start(with_check(rows, {'official': (199.0, 76.0), 'prior_fwd': (234.6, 84.1)}), constraints)
    assert checked['selected'] == 'prior_fwd' and 'mvp_start_mesh_inconsistent:official' in checked['flags']
    by_name = {row['name']: row for row in checked['table']}
    assert by_name['official']['excluded_by_mesh_check'] and by_name['official']['mesh_gap_mm'] == pytest.approx(35.4)
    assert not by_name['prior_fwd']['excluded_by_mesh_check'] and by_name['prior_fwd']['mesh_gap_mm'] == pytest.approx(0.0)


def test_mesh_check_leaves_a_consistent_selection_unchanged_and_ignores_candidates_without_a_check():
    constraints = parse_b4(b4())
    rows = (('official', 3.0, 234.4, 84.0), ('prior_fwd', 5.0, 234.6, 84.1))
    plain = select_start(candidates(*rows), constraints)
    for checks in ({'official': (234.4, 84.0), 'prior_fwd': (234.6, 84.1)}, {'official': (236.0, 85.5), 'prior_fwd': (232.0, 82.0)}, {}):
        out = select_start(with_check(rows, checks), constraints)
        assert out['selected'] == plain['selected'] and out['rule'] == plain['rule'] and out['flags'] == plain['flags']
    assert all('mesh_gap_mm' not in row for row in plain['table'])


def test_mesh_check_treats_an_unmeasurable_mesh_as_inconsistent_and_keeps_all_starts_when_every_one_fails():
    constraints = parse_b4(b4())
    rows = (('official', 3.0, 234.4, 84.0), ('prior_fwd', 5.0, 234.6, 84.1))
    unmeasurable = select_start(with_check(rows, {'official': (None, None), 'prior_fwd': (234.6, 84.1)}), constraints)
    assert unmeasurable['selected'] == 'prior_fwd' and unmeasurable['table'][0]['mesh_gap_mm'] is None and unmeasurable['table'][0]['excluded_by_mesh_check']
    every = select_start(with_check(rows, {'official': (199.0, 76.0), 'prior_fwd': (190.0, 70.0)}), constraints)
    assert every['selected'] == 'official' and 'mvp_mesh_check_all_failed' in every['flags'] and not any(f.startswith('mvp_start_mesh_inconsistent') for f in every['flags'])
    assert not any(row['excluded_by_mesh_check'] for row in every['table'])


def test_mesh_check_without_a_usable_b4_picks_among_the_remaining_starts_by_the_toc_residual():
    constraints = parse_b4(None)
    rows = (('official', 3.0, 247.0, 84.0), ('prior_fwd', 5.0, 232.0, 84.0))
    out = select_start(with_check(rows, {'official': (210.0, 84.0), 'prior_fwd': (232.0, 84.0)}), constraints)
    assert out['selected'] == 'prior_fwd' and out['rule'] == 'toc_residual_only' and 'start_ambiguous' not in out['flags']


def test_remeasure_reports_a_mesh_that_cannot_be_measured_instead_of_raising(tmp_path):
    from reconstruction.mvp.mesh_check import remeasure
    path = tmp_path / 'tri.obj'
    path.write_text(chr(10).join(['v 0 0 0', 'v 1 0 0', 'v 0 1 0', 'f 1 2 3']))
    out = remeasure(path, 'left')
    assert out['FL'] is None and out['FW'] is None and out['error'] and out['spec']


# --------------------------------------------------------------------------------------------------------------- augmented Lagrangian
def test_penalty_is_zero_inside_and_grows_outside_and_the_multiplier_follows_the_violation():
    al = AugmentedLagrangian({'FL': 1.0})
    intervals = {'FL': (233.0, 235.0)}
    inside = al.penalty({'FL': torch.tensor(234.0)}, intervals)
    outside = al.penalty({'FL': torch.tensor(236.0)}, intervals)
    assert float(inside) == pytest.approx(0.0) and float(outside) > 0.4
    al.update({'FL': 236.0}, intervals)
    assert al.lam[('FL', 'hi')] == pytest.approx(1.0) and al.lam[('FL', 'lo')] == 0.0 and al.rho['FL'] == pytest.approx(10.0)
    for _ in range(10):
        al.update({'FL': 234.0}, intervals)
    assert al.rho['FL'] == pytest.approx(1e4)                                                  # capped at 1e4 / scale^2
    assert al.satisfied({'FL': 235.04}, intervals, 0.05) and not al.satisfied({'FL': 235.2}, intervals, 0.05)


def test_penalty_gradient_pushes_the_value_back_into_the_interval():
    al = AugmentedLagrangian({'FW': 0.8})
    intervals = {'FW': (83.2, 84.8)}
    for value, sign in ((86.0, -1.0), (82.0, 1.0)):
        x = torch.tensor(value, requires_grad=True)
        al.penalty({'FW': x}, intervals).backward()
        assert float(x.grad) * sign < 0                                                       # descent moves toward the interval


# ---------------------------------------------------------------------------------------------------------------------- soft measure
def toy_context():
    rng = np.random.default_rng(0)
    n = 3000
    vertices = np.c_[rng.uniform(0, 240, n), rng.uniform(-45, 45, n), rng.uniform(0, 80, n)]
    u = vertices[:, 0] / 240.0
    ctx = MeasureContext(ax=np.array([1.0, 0.0]), perp=np.array([0.0, 1.0]), medial_sign=1, s0=0.0, L=240.0, z_c=0.0, z_cap=96.0, z_heel_top=40.0,
                         front=np.flatnonzero(u >= 0.8), heel=np.flatnonzero((vertices[:, 2] <= 40.0) & (u <= 0.2)),
                         m1=np.flatnonzero((u >= 0.55) & (u <= 0.95)), m5=np.flatnonzero((u >= 0.5) & (u <= 0.9)),
                         exact=dict(FL=float(vertices[u >= 0.8, 0].max() - vertices[(vertices[:, 2] <= 40.0) & (u <= 0.2), 0].min()),
                                    FW=float(vertices[(u >= 0.55) & (u <= 0.95), 1].max() - vertices[(u >= 0.5) & (u <= 0.9), 1].min())))
    return vertices, ctx


def test_soft_sizes_overshoot_the_exact_values_by_at_most_tau_log_n_and_delta_removes_the_bias():
    vertices, ctx = toy_context()
    v = torch.tensor(vertices, dtype=torch.float64)
    soft = soft_sizes(v, ctx, tau=0.5)
    for name in ('FL', 'FW'):
        gap = float(soft[name]) - ctx.exact[name]
        assert 0.0 <= gap <= 2 * 0.5 * np.log(len(vertices))
    d = deltas(v, ctx, tau=0.5)
    assert all(abs(float(soft[n]) + d[n] - ctx.exact[n]) < 1e-9 for n in ('FL', 'FW'))


def test_soft_sizes_follow_a_displacement_of_the_bands_and_carry_gradients():
    vertices, ctx = toy_context()
    v = torch.tensor(vertices, dtype=torch.float64, requires_grad=True)
    base = soft_sizes(v, ctx)
    moved = v.detach().clone()
    moved[ctx.front, 0] += 2.0
    assert float(soft_sizes(moved, ctx)['FL']) - float(base['FL']) == pytest.approx(2.0, abs=1e-6)
    (base['FL'] + base['FW']).backward()
    assert v.grad is not None and float(v.grad.abs().sum()) > 0.0
    assert float(v.grad[ctx.front, 0].sum()) > 0.0 and float(v.grad[ctx.heel, 0].sum()) < 0.0   # lengthening: front forward, heel backward


# ---------------------------------------------------------------------------------------------------------- interval modes (geo)
def real_format(estimate, rss, rss_model, lower, upper, hull_upper, bounds_only=False):
    return dict(m_hat=None if bounds_only else estimate, m_hat_raw=estimate, L=lower, U=upper, hull_upper=hull_upper, bounds_only=bounds_only, flags=[], tau=2.76,
                sigma=dict(shared=dict(rss=0.25), nonshared=dict(rss=rss), pose=1.4, nonshared_rss_with_pose=rss + 0.5, model_proxy=1.6, nonshared_rss_with_model=rss_model))


def test_real_format_kappa_sources_and_the_geo_interval_ignores_the_mc_bounds():
    data = dict(FL=real_format(244.0, 0.84, 1.85, 242.2, 247.0, 254.5), FW=real_format(89.0, 0.63, 1.06, 88.2, 89.5, 94.4), qc=dict(flags=[], mask_anomaly=False))
    tight = parse_b4(data)
    assert (tight['sizes']['FW'].lo, tight['sizes']['FW'].hi) == pytest.approx((88.37, 89.5)) and tight['sizes']['FW'].clipped         # cut by the MC interval
    assert not tight['sizes']['FL'].clipped
    with_model = parse_b4(data, kappa_source='with_model', interval_mode='geo')
    fl, fw = with_model['sizes']['FL'], with_model['sizes']['FW']
    assert fl.kappa == pytest.approx(1.85) and fl.half_width == pytest.approx(1.85) and (fl.lo, fl.hi) == pytest.approx((242.15, 245.85))
    assert fw.kappa == pytest.approx(1.06) and fw.half_width == pytest.approx(1.06) and (fw.lo, fw.hi) == pytest.approx((87.94, 90.06))
    narrow = parse_b4(data, interval_mode='geo')['sizes']['FW']                       # kappa 0.63 < 0.75: half width 0.75, MC interval not used
    assert narrow.half_width == pytest.approx(0.75) and (narrow.lo, narrow.hi) == pytest.approx((88.25, 89.75)) and narrow.scale() == pytest.approx(0.75)


def test_geo_interval_is_cut_by_the_hull_and_a_geo_lower_bound_only():
    data = dict(FL=dict(real_format(244.0, 0.9, 1.9, 242.0, 247.0, 244.5), geo_lower=243.5), FW=real_format(89.0, 0.9, 1.0, 88.0, 89.5, 94.0), qc=dict(flags=[]))
    fl = parse_b4(data, interval_mode='geo')['sizes']['FL']
    assert (fl.lo, fl.hi) == pytest.approx((243.5, 244.5))
    assert parse_b4(data, interval_mode='geo')['sizes']['FW'].lo == pytest.approx(88.1)                  # no geo_lower: 0, so m - h


def test_bounds_only_entries_of_the_real_format_use_the_hull_and_the_mask_anomaly_flag_blocks_b4():
    data = dict(FL=real_format(50.0, 0.9, 1.9, 0.0, 58.0, 58.6, bounds_only=True), FW=real_format(89.0, 0.9, 1.0, 88.0, 89.5, 94.0), qc=dict(flags=[]))
    r = parse_b4(data)
    assert r['sizes']['FL'].mode == 'bounds' and r['sizes']['FL'].hi == pytest.approx(58.0) and 'mvp_b4_bounds_only:FL' in r['flags']
    anomaly = parse_b4(dict(data, qc=dict(flags=['mask_anomaly', 'sam_low_score:v0'], mask_anomaly=True)))
    assert anomaly['status'] == 'mask_anomaly'
    only_info = parse_b4(dict(data, qc=dict(flags=['sam_low_score:medial', 'view_pose_uncertain:medial'], mask_anomaly=False)))
    assert only_info['status'] == 'ok'                                                               # low SAM score and an uncertain pose are information only
