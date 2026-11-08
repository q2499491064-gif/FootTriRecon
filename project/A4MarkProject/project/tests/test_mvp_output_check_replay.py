"""Replay of the stored MVP output check with the v1 and the v2 reading of `start_passed` (`scripts/mvp_output_check_replay.py`)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mvp_output_check_replay as rp  # noqa: E402


def group(name, status, passed, fl, fw, stored):
    return dict(group=name, selected='official', b4_status=status, measurement=dict(FL=fl, FW=fw), starts=[dict(name='official', passed=passed)], output_check=dict(reasons=stored))


def test_replay_reproduces_the_stored_check_and_releases_only_what_the_start_rule_alone_stopped(tmp_path):
    data = tmp_path
    (data / 'derived' / 'c2_foot3d' / 'mvp' / 'tight').mkdir(parents=True)
    (data / 'derived' / 'b4_mvp').mkdir(parents=True)
    summ = dict(groups=[group('0035', 'ok', True, 267.7, 109.6, []), group('0036', 'ok', False, 262.0, 100.0, ['selected_start_failed']),
                        group('0042', 'mask_anomaly', False, 385.4, 136.6, ['size_range', 'selected_start_failed']),
                        group('0050', 'mask_anomaly', False, 240.4, 92.0, ['selected_start_failed'])])
    (data / 'derived' / 'c2_foot3d' / 'mvp' / 'tight' / 'summary.json').write_text(json.dumps(summ))
    (data / 'derived' / 'b4_mvp' / 'mvp_direct_measurements.json').write_text(json.dumps(dict(cases={})))
    res = rp.replay(str(data), rp.DEFAULTS['foot3d_tight'])
    by = {r['group']: r for r in res}
    assert all(r['stored'] == r['v1'] for r in res)                                              # the v1 reading reproduces what was stored
    assert by['0036']['v2'] == ['selected_start_failed'] and not by['0036']['released']        # constraints existed and were not met: stays a failure
    assert by['0042']['v2'] == ['size_range'] and not by['0042']['released']
    assert by['0050']['v2'] == [] and by['0050']['released'] and by['0050']['start_passed_unknown']
    assert by['0035']['v2'] == [] and not by['0035']['released']


def test_command_line_skips_results_that_are_not_in_the_data_repository_and_writes_the_table(tmp_path, capsys):
    (tmp_path / 'derived' / 'c2_foot3d' / 'mvp' / 'tight').mkdir(parents=True)
    (tmp_path / 'derived' / 'b4_mvp').mkdir(parents=True)
    (tmp_path / 'derived' / 'c2_foot3d' / 'mvp' / 'tight' / 'summary.json').write_text(json.dumps(dict(groups=[group('0035', 'ok', True, 267.7, 109.6, [])])))
    (tmp_path / 'derived' / 'b4_mvp' / 'mvp_direct_measurements.json').write_text(json.dumps(dict(cases={})))
    res = rp.main(['--data', str(tmp_path), '--out', str(tmp_path / 'out')])
    assert list(res) == ['foot3d_tight'] and (tmp_path / 'out' / 'mvp_output_check_replay.md').exists() and 'c5_tight: not in the data repository' in capsys.readouterr().out
