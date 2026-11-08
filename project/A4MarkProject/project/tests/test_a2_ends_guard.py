"""The guard readings of plan 5.1 for a candidate mask set: C5 same-foot SD and Foot3D RMSE (point estimates, no scan value)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import a2_ends_guard as guard  # noqa: E402


def rec(fl, fw, group=None, sid=None, truth=None, flags=(), bounds_only=False, sigma=1.0):
    def one(v):
        return dict(raw_estimate=v, bounds_only=bounds_only, sigma_mc=sigma)
    r = dict(direct=dict(FL=one(fl), FW=one(fw), qc=dict(flags=list(flags))))
    if group:
        r['group'] = group
    if sid:
        r.update(sid=sid, truth=truth)
    return r


def test_the_within_foot_sd_is_pooled_over_the_feet_and_the_ratio_is_held_against_the_limit():
    g = ['p1/leftfoot/a', 'p1/leftfoot/b', 'p1/leftfoot/c', 'p2/rightfoot/a', 'p2/rightfoot/b']
    base = {k: rec(250.0 + 2.0 * i, 90.0, group=k) for k, i in zip(g, [0, 1, 2, 0, 1])}         # FL SDs: 2.0 for the first foot, 2.0 for the second
    cand = {k: rec(250.0 + 2.0 * i + 1.0, 90.0, group=k) for k, i in zip(g, [0, 1, 2, 0, 1])}        # everything +1 mm: the shift is 1, the SD does not change
    r = guard.c5_compare(base, cand)
    assert r['FL']['shift_mean'] == pytest.approx(1.0) and r['FL']['sd_ratio'] == pytest.approx(1.0) and r['FL']['sd_ok'] and r['FL']['within_foot_dof'] == 3
    assert r['FW']['within_foot_sd_base'] == 0.0 or r['FW']['sd_ratio'] != r['FW']['sd_ratio']      # no spread at all: ratio undefined (nan), not a pass by a division
    wide = {k: rec(250.0 + 2.4 * i, 90.0, group=k) for k, i in zip(g, [0, 1, 2, 0, 1])}              # 20 % wider spread: above 1.1
    assert not guard.c5_compare(base, wide)['FL']['sd_ok']


def test_groups_without_a_point_estimate_in_either_run_are_left_out_and_changed_flags_are_listed():
    base = {'p/l/a': rec(250.0, 90.0, group='p/l/a'), 'p/l/b': rec(251.0, 90.0, group='p/l/b'), 'p/l/c': rec(None, None, group='p/l/c', bounds_only=True)}
    cand = {'p/l/a': rec(250.5, 90.0, group='p/l/a', flags=['edge_contact_endpoint:FL']), 'p/l/b': rec(251.5, 90.0, group='p/l/b'), 'p/l/c': rec(250.0, 90.0, group='p/l/c')}
    r = guard.c5_compare(base, cand)
    assert r['groups'] == ['p/l/a', 'p/l/b'] and r['excluded'] == ['p/l/c']
    assert r['flags_changed'] == {'p/l/a': dict(base=[], cand=['edge_contact_endpoint:FL'])}


def foot3d_runs(shifts):
    truth = dict(FL=270.0, FW=100.0)
    errs = [(2.0, 1.0), (3.0, 2.0), (1.0, -1.0), (4.0, 0.0)]
    runs = {}
    for label, s in shifts.items():
        runs[label] = {f'00{i}': rec(270.0 + e[0] + s, 100.0 + e[1], sid=f'00{i}', truth=truth) for i, e in enumerate(errs)}
    return runs


def test_the_foot3d_rmse_change_blocks_a_candidate_only_beyond_one_millimetre_and_counts_cases_within_2_mm():
    runs = foot3d_runs({'base': 0.0, 'small': 0.3, 'large': 1.6})
    r = guard.foot3d_compare(runs['base'], {k: v for k, v in runs.items() if k != 'base'})
    base_rmse = np.sqrt(np.mean([4.0, 9.0, 1.0, 16.0]))
    assert r['runs']['base']['FL']['rmse'] == pytest.approx(base_rmse) and r['runs']['base']['FL']['bias'] == pytest.approx(2.5)
    assert r['runs']['small']['FL']['rmse_change'] > 0 and not r['runs']['small']['FL']['blocked']
    assert r['runs']['large']['FL']['rmse_change'] > 1.0 and r['runs']['large']['FL']['blocked']
    assert not r['runs']['large']['FW']['blocked'] and r['runs']['large']['FW']['rmse_change'] == pytest.approx(0.0)
    assert r['runs']['base']['n_both_within'] == 2 and r['runs']['large']['FL']['shift_mean'] == pytest.approx(1.6)
    assert 'YES' in guard.markdown_foot3d(r) and 'blocked' in guard.markdown_foot3d(r)


def test_foot3d_cases_that_are_bounds_only_in_any_run_are_out_of_every_column():
    runs = foot3d_runs({'base': 0.0, 'cand': 0.2})
    runs['cand']['003'] = rec(None, None, sid='003', truth=dict(FL=270.0, FW=100.0), bounds_only=True)
    r = guard.foot3d_compare(runs['base'], {'cand': runs['cand']})
    assert r['cases'] == ['000', '001', '002'] and r['excluded'] == ['003']


def test_rmse_change_interval_and_reference_gap_reading():
    runs = foot3d_runs({'base': 0.0, 'large': 1.6})
    r = guard.foot3d_compare(runs['base'], {'large': runs['large']}, toe_gap={f'00{i}': 2.0 for i in range(4)} | {'0099': 4.0})
    lg = r['runs']['large']['FL']
    assert lg['rmse_change_ci95'][0] < lg['rmse_change'] < lg['rmse_change_ci95'][1] and 0.0 <= lg['share_boot_change_beyond_guard'] <= 1.0
    assert r['runs']['large']['errors']['FL']['000'] == pytest.approx(3.6) and r['runs']['base']['errors']['FL']['003'] == pytest.approx(4.0)
    g = r['reference_gap_reading']
    assert g['toe_gap_mean_all_cases'] == pytest.approx(2.4)
    assert g['case_gap']['runs']['base']['bias'] == pytest.approx(0.5) and g['case_gap']['runs']['large']['bias'] == pytest.approx(2.1)       # error 2.5 / 4.1 minus the gap 2.0
    assert g['mean_gap']['runs']['base']['bias'] == pytest.approx(0.1) and g['case_gap']['runs']['large']['rmse_change'] == pytest.approx(g['case_gap']['runs']['large']['rmse'] - g['case_gap']['runs']['base']['rmse'])
    assert 'scan + gap of the case' in guard.markdown_foot3d(r) and 'second reading' in guard.markdown_foot3d(r)
    assert 'reference_gap_reading' not in guard.foot3d_compare(runs['base'], {'large': runs['large']})
