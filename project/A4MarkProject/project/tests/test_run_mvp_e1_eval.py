"""A fit stopped by the output check gives no mesh: the E1 evaluation (`scripts/run_mvp_e1_eval.py`) counts it as a failure and goes on, nothing to size or measure."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_mvp_e1_eval as e1  # noqa: E402


def test_a_missing_mesh_is_a_flagged_empty_record_not_an_error(tmp_path):
    r = e1.one((str(tmp_path), 'recommended', '0035', 'L', 100))
    assert r['case'] == '0035' and r['sizes'] is None and r['flags'] == ['mesh_missing'] and r['chamfer'] is None and r['chamfer_icp'] is None and r['extent_mm'] is None


def test_without_sizes_the_case_has_no_error_and_no_chamfer_and_is_not_a_pass():
    rows = {'0035': dict(GT=dict(FL=250.0, FW=100.0), B_t=dict(sizes=None, chamfer=None)), '0036': dict(GT=dict(FL=250.0, FW=100.0), B_t=dict(sizes=dict(FL=251.0, FW=99.0), chamfer=dict(p2s=dict(mean=1.2))))}
    E = e1.errors(rows, 'B_t', {})
    assert E['0035'] is None and E['0036'] == dict(FL=1.0, FW=-1.0)
    s = e1.col_stats(list(E.values()))
    assert s['n'] == 1 and s['n_pass'] == 1
    assert e1.p2s(rows['0035']['B_t']) is None and e1.p2s(rows['0036']['B_t']) == 1.2 and e1.p2s(None) is None
