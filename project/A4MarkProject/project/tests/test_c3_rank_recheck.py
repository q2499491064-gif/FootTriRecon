"""C3 recheck: the length offset of the reference (per case, mean re-estimated per draw, toe + heel), the pass logic after the offset, pairs of methods and a smoke run of the script on fake C3 rows."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import c3_rank_recheck as rc  # noqa: E402
from c3_rank_bootstrap import METHODS, build  # noqa: E402


def fake_rows(n=14, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        gt = dict(FL=260.0 + 2 * k, FW=95.0 + k, BG=240.0, IG=250.0, IG_GB=255.0)
        row = dict(sid=f'{35 + k:04d}', GT=gt)
        for i, m in enumerate(METHODS):
            row[m] = dict(FL=gt['FL'] + 2.7 + rng.normal(0, 1.0) + (14.0 if m == 'COLMAP' else 0.0), FW=gt['FW'] + rng.normal(0, 1.5) + (9.0 if m == 'COLMAP' else 0.0),
                          BG=gt['BG'] + rng.normal(0, 3), IG=gt['IG'] + rng.normal(0, 3), IG_GB=gt['IG_GB'] + rng.normal(0, 3))
            row[m + '_chamfer_icp'] = dict(mean=2.0 + 0.2 * i + rng.normal(0, 0.1), p2s=dict(mean=1.8))
            row[m + '_chamfer'] = dict(mean=2.2 + 0.2 * i)
        rows.append(row)
    return rows


def fake_views(rows, toe_gap=2.7, skip_heel=()):
    views = {}
    for k, r in enumerate(rows):
        for v in range(3):
            views[f"{r['sid']}/{v}"] = dict(case=r['sid'], positions={'photo': dict(toe=toe_gap + 0.1 * k + 0.2 * (v - 1), heel=None if r['sid'] in skip_heel else 0.05 * k, side=0.0)})
    return views


def test_offsets_per_case_mean_redrawn_and_with_heel_and_a_missing_heel_takes_the_mean():
    rows = fake_rows()
    views = fake_views(rows, skip_heel=('0040',))
    D = rc.Data(rows, 'icp', views)
    n = len(rows)
    assert D.toe == pytest.approx([2.7 + 0.1 * k for k in range(n)])
    assert D.heel_missing == ['0040']
    heels = np.array([0.05 * k for k in range(n) if f'{35 + k:04d}' != '0040'])
    assert D.heel[5] == pytest.approx(heels.mean()) and D.heel[3] == pytest.approx(0.15)
    idx = np.array([[0, 0, 1, 1] + [2] * (n - 4), list(range(n))])
    case = D.offset('b_case', idx)
    assert case[1] == pytest.approx(D.toe) and case[0, 0] == pytest.approx(D.toe[0])
    mean = D.offset('b_mean', idx)
    assert mean[1] == pytest.approx(np.full(n, D.toe.mean())) and mean[0] == pytest.approx(np.full(n, D.toe[idx[0]].mean()))     # the mean follows the scenes of the draw
    assert D.offset('b_case_th', idx)[1] == pytest.approx(D.toe + D.heel)
    assert D.offset('orig', idx) == pytest.approx(0.0) and D.offset('const', idx, 1.5) == pytest.approx(1.5)


def test_orig_quantities_match_the_original_rank_script_and_the_offset_moves_the_fl_pass():
    rows = fake_rows()
    D = rc.Data(rows, 'icp', fake_views(rows))
    idx0 = np.arange(len(rows))[None, :]
    _, C, Q, _ = build(rows, 'icp')
    q = D.quantities('orig', idx0)
    for k in ('abs_FL', 'abs_FW', 'max_abs', 'joint_pass'):
        assert q[k][:, 0] == pytest.approx(Q[k])
    assert D.C == pytest.approx(C)
    # a +2.7 mm length reference gap pushes FL errors beyond 2 mm; subtracting it brings them back
    qb = D.quantities('b_case', idx0)
    assert qb['abs_FL'][:3].mean() < q['abs_FL'][:3].mean() and qb['joint_pass'][:3].sum() > q['joint_pass'][:3].sum()
    assert qb['abs_FW'] == pytest.approx(q['abs_FW']) and qb['fw_pass'] == pytest.approx(q['fw_pass'])         # FW does not depend on the length offset
    assert qb['abs_FL'][3].mean() > 10.0                                                                        # COLMAP stays far off


def test_rank_stats_tau_and_pairs_of_methods():
    C = np.array([[1.0, 2.0, 3.0, 4.0]]).T[:, None, :].repeat(5, 2)              # mean Chamfer 1 < 2 < 3 < 4
    sz = np.array([[4.0, 3.0, 2.0, 1.0]]).T[:, None, :].repeat(5, 2)             # sizes ordered the other way
    r = rc.rank_stats(C, sz, 'mean')
    assert r['tau'][0] == pytest.approx(-1.0) and r['differ'][0] and (r['pair'] == -1).all()
    same = rc.rank_stats(C, C.copy(), 'mean')
    assert same['tau'][0] == pytest.approx(1.0) and not same['differ'][0] and (same['pair'] == 1).all()
    passes = np.array([[3, 2, 1, 0]]).T[:, None, :].repeat(5, 2).astype(float)   # more passes = better: the same order as the Chamfer
    p = rc.rank_stats(C, passes, 'pass')
    assert p['tau'][0] == pytest.approx(1.0) and (p['pair'] == 1).all()
    tie = rc.rank_stats(C, np.ones_like(C), 'mean')
    assert (tie['pair'] == 0).all() and not np.isfinite(tie['tau'][0])           # one side constant: tau undefined, not 0


def test_script_smoke_run_writes_json_and_markdown(tmp_path, monkeypatch):
    rows = fake_rows()
    (tmp_path / 'results.json').write_text(json.dumps(dict(rows=rows)))
    (tmp_path / 'views.json').write_text(json.dumps(fake_views(rows)))
    monkeypatch.setattr(rc, 'N_BOOT', 60)
    monkeypatch.setattr(sys, 'argv', ['c3_rank_recheck.py', '--results', str(tmp_path / 'results.json'), '--views', str(tmp_path / 'views.json'), '--out-dir', str(tmp_path)])
    rc.main()
    out = json.loads((tmp_path / 'rank_recheck.json').read_text())
    assert set(out['variants']) == set(rc.VARIANTS) and out['toe_gap_mean'] == pytest.approx(2.7 + 0.1 * 6.5)
    v = out['variants']['b_mean']
    assert set(v['rankings']) == {'abs_FL', 'joint_pass'} and set(v['groups']) >= {'FOUND', '3 non-COLMAP merged', 'all 4 merged'}
    assert set(out['variants']['a_girth']['groups']['FOUND']['quantities']) == {'abs_BG', 'abs_IG', 'abs_IG_GB'}
    assert [r['offset_mm'] for r in out['sweep']] == list(rc.SWEEP_MM)
    assert 'Sweep over a constant length offset' in (tmp_path / 'rank_recheck.md').read_text(encoding='utf-8')
