"""The leave-one-person-out judge of the "ends only" edge correction (plan 5.1): pass rule, bounds-only groups, groups without a reference, the three-column verdict and the LOPO edge-bias files."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import b4_lopo_ends as lopo  # noqa: E402


def record(fl, fw):
    def one(v):
        return dict(raw_estimate=0.0 if v is None else v, bounds_only=v is None, sigma_mc=1.0, flags=[])
    return dict(direct=dict(FL=one(fl), FW=one(fw)))


def write_run(folder, values):
    folder.mkdir(parents=True)
    (folder / 'direct_measurements.json').write_text(json.dumps({g: record(*v) for g, v in values.items()}))


P01 = ['p1scan/leftfoot/leftfoot2', 'p1scan/leftfoot/leftfoot3', 'p1scan/leftfoot/leftfoot4', 'p1scan/rightfoot/rightfoot1', 'p1scan/rightfoot/rightfoot2', 'p1scan/rightfoot/rightfoot3', 'p1scan/rightfoot/rightfoot4']
P02 = ['p2scan/leftfoot/leftfoot2', 'p2scan/leftfoot/leftfoot3', 'p2scan/rightfoot/rightfoot1', 'p2scan/rightfoot/rightfoot2']
REF = {g: dict(FL=250.0, FW=90.0) for g in P01 + P02}


def runs(tmp_path, plain, pooled, lopo_):
    """each argument: {group: (FL, FW)} for the groups that differ from (250, 90)"""
    for name, groups in (('p01new', P01), ('p02', P02)):
        for col, over in (('plain', plain), ('pooled', pooled), ('lopo', lopo_)):
            write_run(tmp_path / f'{name}_{col}', {g: over.get(g, (250.0, 90.0)) for g in groups})
    return tmp_path


def test_a_group_passes_on_fl_within_5_and_fw_within_the_smaller_of_2_mm_and_2_percent(tmp_path):
    assert lopo.passes(4.9, 1.7, 90.0)
    assert not lopo.passes(5.1, 0.0, 90.0)
    assert not lopo.passes(0.0, 1.81, 90.0)          # 2 % of 90 mm = 1.8
    assert lopo.passes(0.0, 1.99, 100.0) is True     # 2 % of 100 = 2 = the mm limit
    assert not lopo.passes(0.0, 2.01, 120.0)         # the mm limit binds for wide feet
    assert not lopo.passes(None, 0.0, 90.0)          # bounds only: not passed
    assert not lopo.passes(0.0, None, 90.0)


def test_the_three_columns_are_counted_over_both_persons_and_a_candidate_that_is_not_worse_is_recognised(tmp_path):
    plain = {P01[0]: (244.0, 90.0), P01[1]: (246.0, 91.0), P02[0]: (245.5, 89.0)}          # 3 groups off in FL: 244 (fail), 246 and 245.5 (pass, borderline)
    pooled = {P01[0]: (245.1, 90.0), P01[1]: (247.0, 91.0), P02[0]: (246.5, 89.0)}          # all closer in FL, FW as before
    lopo_ = {P01[0]: (245.0, 90.0), P01[1]: (247.0, 91.0), P02[0]: (246.5, 89.0)}
    res = lopo.judge(runs(tmp_path, plain, pooled, lopo_), REF)
    assert res['total']['plain']['n_passed'] == 10 and res['total']['pooled']['n_passed'] == 11 and res['total']['lopo']['n_passed'] == 11
    assert res['verdict']['pooled']['not_worse'] and res['verdict']['lopo']['not_worse']
    assert res['lopo_changes_verdict'] is False
    assert res['by_person']['P01']['plain']['n_groups'] == 7 and res['by_person']['P02']['plain']['n_groups'] == 4
    assert res['matched']['plain']['mean_abs_FL'] == pytest.approx((6.0 + 4.0 + 4.5) / 11)


def test_a_mean_that_gets_worse_by_more_than_the_tolerance_fails_the_condition_and_can_flip_the_lopo_verdict(tmp_path):
    plain = {P01[0]: (248.0, 90.0)}
    pooled = {P01[0]: (249.0, 90.0)}
    lopo_ = {P01[0]: (249.0, 90.0), P02[0]: (250.0, 91.5)}      # one FW error of 1.5 where plain had 0: the mean abs FW rises by 0.14 over the 11 groups
    res = lopo.judge(runs(tmp_path, plain, pooled, lopo_), REF)
    assert res['verdict']['pooled']['not_worse']
    assert res['verdict']['lopo']['mean_abs_FL_ok'] and not res['verdict']['lopo']['mean_abs_FW_ok'] and not res['verdict']['lopo']['not_worse']
    assert res['verdict']['lopo']['mean_abs_FW_diff'] == pytest.approx(1.5 / 11)
    assert res['lopo_changes_verdict'] is True


def test_the_tolerance_of_0_1_mm_lets_a_small_worsening_through_and_zero_does_not(tmp_path):
    plain = {P01[0]: (248.0, 90.0)}
    pooled = {P01[0]: (249.0, 90.0)}
    lopo_ = {P01[0]: (249.0, 90.0), P02[0]: (250.0, 90.88)}     # mean abs FW +0.08 mm over 11 groups, still within the 1.8 mm FW limit of the pass rule
    folder = runs(tmp_path, plain, pooled, lopo_)
    res = lopo.judge(folder, REF)
    assert res['verdict']['lopo']['not_worse'] and res['rule']['not_worse_tolerance_mm'] == 0.1 and res['lopo_changes_verdict'] is False
    assert not lopo.judge(folder, REF, tolerance_mm=0.0)['verdict']['lopo']['not_worse']
    assert not res['verdict_strict']['lopo']['not_worse'] and res['verdict_strict']['pooled']['not_worse'] and res['lopo_changes_verdict_strict'] is True      # both readings in one run
    md = lopo.markdown(res)
    assert 'strict (tolerance 0)' in md and 'tolerance 0.1 mm' in md
    assert 'mean abs FW' in lopo.markdown(res)


def test_bounds_only_groups_do_not_pass_and_stay_out_of_the_means_and_missing_references_are_listed_apart(tmp_path):
    plain = {P01[5]: (None, None)}
    pooled = {P01[5]: (None, None)}
    lopo_ = {P01[5]: (None, None)}
    ref = dict(REF)
    ref[P02[3]] = None
    del ref[P02[2]]
    res = lopo.judge(runs(tmp_path, plain, pooled, lopo_), ref)
    assert sorted(res['listed_apart']) == sorted([P02[2], P02[3]])
    assert len(res['groups_used']) == 9
    assert res['total']['plain']['n_passed'] == 8 and res['total']['plain']['n_with_estimate'] == 8
    assert P01[5] not in res['matched_groups'] and len(res['matched_groups']) == 8
    assert res['total']['pooled']['n_groups'] == 9


def test_the_lopo_files_change_only_b_end_and_the_note(tmp_path):
    pooled = tmp_path / 'pooled.json'
    pooled.write_text(json.dumps(dict(schema='edge_bias_applied/1', b_mm=-0.0134, sigma_edge_mm=1.056, b_end_mm=-0.907, registration_sd_mm=0.93, foot_decision=dict(b_allowed=True), source=dict(text='x', b_end='pooled'))))
    written = lopo.make_files(pooled, tmp_path / 'out')
    assert sorted(p.name for p in written) == ['edge_bias_b_end_-0.80.json', 'edge_bias_b_end_-1.09.json']
    base = json.loads(pooled.read_text())
    for p, value in zip(written, (-1.09, -0.80)):
        d = json.loads(p.read_text())
        assert d['b_end_mm'] == value
        assert {k: v for k, v in d.items() if k not in ('b_end_mm', 'source')} == {k: v for k, v in base.items() if k not in ('b_end_mm', 'source')}
        assert d['source']['text'] == 'x' and 'leave-one-person-out' in d['source']['b_end']


def test_compare_reports_the_largest_difference_between_two_runs(tmp_path):
    write_run(tmp_path / 'a', {'g1': (250.0, 90.0), 'g2': (249.0, 91.0)})
    write_run(tmp_path / 'b', {'g1': (250.0, 90.0), 'g2': (249.5, 91.0), 'g3': (1.0, 1.0)})
    rows, worst, only = lopo.compare(tmp_path / 'a', tmp_path / 'b')
    assert worst == pytest.approx(0.5) and only == ['g3'] and len(rows) == 2


def test_the_table_has_one_row_per_group_with_the_three_columns_and_the_bounds_only_marks(tmp_path):
    res = runs(tmp_path, {P01[5]: (None, None)}, {}, {P02[0]: (251.0, 90.5)})
    rows = lopo.table(res)
    assert len(rows) == 11 and [r['person'] for r in rows] == ['P01'] * 7 + ['P02'] * 4
    r = {x['group']: x for x in rows}
    assert r[P01[5]]['plain']['FL']['bounds_only'] and not r[P01[5]]['pooled']['FL']['bounds_only']
    assert r[P02[0]]['lopo']['FW']['value'] == 90.5 and r[P01[0]]['lopo_b_end_mm'] == -1.09 and r[P02[0]]['lopo_b_end_mm'] == -0.80
    md = lopo.table_markdown(rows)
    assert md.count('*') == 2 and P02[0] in md
