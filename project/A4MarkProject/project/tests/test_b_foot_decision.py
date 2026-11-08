"""May this foot have an edge bias b (v2, decision thread 2026-10-19): the verdict over all photo groups of a foot, the script that reads the registration files, and the limits of the hull check from the Foot3D offsets."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from measurement import sheet_registration as shr  # noqa: E402


def hull(ok=True, failed=None):
    return dict(checked=True, ok=ok, kind='b4_hull', failed=failed if failed is not None else ([] if ok else ['lateral']), along_mm=1.0, lateral_mm=2.0, angle_deg=1.0, centroid_distance_mm=5.0)


def mesh(ok=True):
    return dict(checked=True, ok=ok, kind='chain_mesh', failed=[] if ok else ['centroid'], centroid_distance_mm=7.0, angle_deg=3.0)


def entry(group, plausibility, scan='blue2.obj', registered=True):
    return dict(group=group, scan=scan, plausibility=plausibility, registered=registered)


def test_the_status_of_one_registration():
    s = shr.plausibility_status
    assert s(hull(True)) == 'hull_pass' and s(hull(False)) == 'hull_fail' and s(mesh(True)) == 'fallback_pass' and s(mesh(False)) == 'fallback_fail'
    assert s(dict(checked=False, ok=False, kind=None, reason='no_reference_foot')) == 'not_checkable' and s(dict(checked=True, ok=True, kind='other')) == 'not_checkable'
    assert s(None) == 'no_verdict' and s(hull(True), registered=False) == 'no_verdict'


def test_a_foot_has_b_only_where_one_group_passed_the_b4_hull_and_none_failed():
    f = shr.foot_plausibility
    ok = f([entry('1', hull(True)), entry('2', hull(True)), entry('3', hull(True))])
    assert ok['b_allowed'] is True and ok['reasons'] == [] and ok['counts']['hull_pass'] == 3 and ok['schema'] == 'foot_b_decision/1'
    assert f([entry('1', hull(True))])['b_allowed'] is True                                                 # one group is enough when it passes against the hull
    assert f([entry('1', hull(True)), entry('3', mesh(True))])['b_allowed'] is True                          # a group that only the chain mesh could check neither releases nor blocks b
    # P01 left: two groups fail against the hull, the third (hull unreliable) passes against the chain mesh: the pass of the fallback does not rescue the foot
    p01 = f([entry('1', hull(False, ['lateral', 'along', 'angle'])), entry('2', hull(False, ['lateral', 'along', 'angle'])), entry('3', mesh(True))])
    assert p01['b_allowed'] is False and p01['reasons'] == ['b4_hull_check_failed:1/blue2.obj, 2/blue2.obj', 'no_group_passed_the_b4_hull_check']
    assert p01['entries'][0]['failed'] == ['lateral', 'along', 'angle'] and p01['entries'][2]['status'] == 'fallback_pass'
    one_bad = f([entry('1', hull(True)), entry('2', hull(True)), entry('3', hull(False, ['angle']))])         # a single failing group is enough for no b
    assert one_bad['b_allowed'] is False and one_bad['reasons'] == ['b4_hull_check_failed:3/blue2.obj']
    only_mesh = f([entry('1', mesh(True)), entry('2', mesh(True))])
    assert only_mesh['b_allowed'] is False and only_mesh['reasons'] == ['no_group_passed_the_b4_hull_check']
    assert f([entry('1', hull(True)), entry('2', mesh(False))])['reasons'] == ['chain_mesh_check_failed:2/blue2.obj']      # a fallback that fails is a failure too
    unreadable = f([entry('1', hull(True)), entry('2', dict(checked=False, ok=False, kind=None, reason='no_reference_foot')), entry('3', None, registered=False)])
    assert unreadable['b_allowed'] is False and unreadable['reasons'] == ['check_not_possible:2/blue2.obj, 3/blue2.obj']      # a group that cannot be judged cannot be left out
    assert f([])['reasons'] == ['no_entries'] and f([])['b_allowed'] is False


def test_the_verdict_is_over_the_groups_and_the_scans_given():
    f = shr.foot_plausibility
    two_scans = f([entry('1', hull(True), 'blue1.obj'), entry('1', hull(False), 'blue2.obj'), entry('2', hull(True), 'blue1.obj'), entry('2', hull(True), 'blue2.obj')])
    assert not two_scans['b_allowed'] and two_scans['reasons'] == ['b4_hull_check_failed:1/blue2.obj'] and two_scans['counts']['hull_pass'] == 3
    assert f([e for e in [entry('1', hull(True), 'blue1.obj'), entry('2', hull(True), 'blue1.obj')]])['b_allowed']
    assert shr.foot_plausibility([entry('1', hull(True))])['limits']['b4_hull']['along_mm'] == 20.9 and shr.foot_plausibility([entry('1', hull(True))])['limits']['chain_mesh']['centroid_mm'] == 20.0


def write_registration(path, rows):
    scans = []
    for name, plaus in rows:
        row = dict(file=name, ok=plaus is not None)
        if plaus is not None:
            row['registration'] = dict(ok=bool(plaus.get('ok')), plausibility=plaus)
        scans.append(row)
    Path(path).write_text(json.dumps(dict(subject='P01', side='L', scans=scans)), encoding='utf-8')


def test_the_script_reads_the_registration_files_of_every_group(tmp_path):
    import b_foot_decision as bfd
    paths = {g: tmp_path / f'g{g}.json' for g in '123'}
    write_registration(paths['1'], [('blue1.obj', hull(True)), ('blue2.obj', hull(True))])
    write_registration(paths['2'], [('blue1.obj', hull(True)), ('blue2.obj', hull(True))])
    write_registration(paths['3'], [('blue1.obj', mesh(True)), ('blue2.obj', mesh(True))])
    args = [f'--registration={g}={p}' for g, p in paths.items()]
    out = tmp_path / 'sub' / 'decision.json'
    res = bfd.main([*args, '--out', str(out)])
    saved = json.loads(out.read_text(encoding='utf-8'))
    assert res['b_allowed'] and saved['b_allowed'] and saved['groups'] == ['1', '2', '3'] and saved['counts']['hull_pass'] == 4 and saved['counts']['fallback_pass'] == 2 and saved['scans'] is None
    write_registration(paths['2'], [('blue1.obj', hull(True)), ('blue2.obj', hull(False, ['lateral', 'along']))])
    res = bfd.main([*args, '--out', str(out)])
    assert not res['b_allowed'] and res['reasons'][0] == 'b4_hull_check_failed:2/blue2.obj'
    only1 = bfd.main([*args, '--scans', 'blue1.obj', '--out', str(out)])                                      # restricted to the scan that b is measured against: blue1 passes everywhere it could be checked
    assert only1['b_allowed'] and only1['scans'] == ['blue1.obj'] and len(only1['entries']) == 3
    write_registration(paths['3'], [('blue1.obj', None), ('blue2.obj', mesh(True))])                           # blue1 was not registered in group 3: no verdict, so no b
    res = bfd.main([*args, '--scans', 'blue1.obj', '--out', str(out)])
    assert not res['b_allowed'] and res['reasons'] == ['check_not_possible:3/blue1.obj']
    with pytest.raises(SystemExit, match='no scan named'):
        bfd.main([*args, '--scans', 'blue9.obj', '--out', str(out)])
    with pytest.raises(SystemExit, match='GROUP=PATH'):
        bfd.main(['--registration', str(paths['1']), '--out', str(out)])
    (tmp_path / 'other.json').write_text(json.dumps(dict(a=1)), encoding='utf-8')
    with pytest.raises(SystemExit, match='not a registration file'):
        bfd.main(['--registration', f"1={tmp_path / 'other.json'}", '--out', str(out)])


def test_the_verdict_of_the_script_gates_the_edge_bias_file(tmp_path, monkeypatch):
    import b_foot_decision as bfd
    import make_edge_bias_file as mk
    reg = tmp_path / 'reg.json'
    write_registration(reg, [('blue2.obj', hull(False, ['lateral']))])
    decision = tmp_path / 'decision.json'
    assert not bfd.main(['--registration', f'1={reg}', '--out', str(decision)])['b_allowed']
    out = tmp_path / 'edge_bias.json'
    monkeypatch.setattr(sys, 'argv', ['make_edge_bias_file.py', '--b-mm', '0.5', '--sigma-edge-mm', '0.8', '--registration-sd-mm', '0.9', '--foot-decision', str(decision), '--out', str(out)])
    with pytest.raises(SystemExit, match='the foot has no b'):
        mk.main()
    assert not out.exists()
    write_registration(reg, [('blue2.obj', hull(True))])
    bfd.main(['--registration', f'1={reg}', '--out', str(decision)])
    mk.main()
    rec = json.loads(out.read_text(encoding='utf-8'))
    assert rec['foot_decision']['b_allowed'] is True and rec['b_mm'] == 0.5


# ---------------------------------------------------------------------------------------------------------------------------------------------- the limits from the Foot3D offsets

def offset_rows(along, lateral, angle, reliable=True):
    return [dict(reliable=reliable, along_mm=a, lateral_mm=l, angle_signed_deg=g) for a, l, g in zip(along, lateral, angle)]


def test_the_limits_are_three_rms_about_zero_not_below_three_millimetres_and_the_angle_keeps_two_degrees_unless_it_scatters():
    import hull_centroid_offset as hco
    rng = np.random.default_rng(3)
    along = 5.0 + rng.normal(0.0, 4.0, 40)                                                                    # an offset of 5 mm stays in: the limit is about zero
    lateral = rng.normal(0.0, 0.3, 40)                                                                        # scatter below the floor
    angle = rng.normal(0.0, 0.4, 40)
    st = hco.limits_from_offsets(offset_rows(along, lateral, angle))
    assert st['n'] == 40 and st['along']['mean_mm'] == pytest.approx(along.mean()) and st['along']['limit_mm'] == pytest.approx(3.0 * np.sqrt(np.sum(along ** 2) / 39.0), rel=1e-6)
    assert st['along']['limit_mm'] > 3.0 * along.std(ddof=1)                                                  # nothing taken off, so a larger limit than for the residuals about the mean
    assert st['lateral']['limit_mm'] == 3.0                                                                   # 3 x 0.3 mm is below the floor of 3 mm
    assert st['angle']['limit_deg'] == 2.0                                                                    # the hull axis scatters less than 1 degree: 2 degrees stay
    wide = hco.limits_from_offsets(offset_rows(along, lateral, rng.normal(0.0, 1.5, 40)))
    assert wide['angle']['limit_deg'] == pytest.approx(3.0 * wide['angle']['sd_deg']) and wide['angle']['limit_deg'] > 2.0
    only_reliable = hco.limits_from_offsets(offset_rows(along, lateral, angle) + offset_rows([-50.0], [30.0], [20.0], reliable=False))
    assert only_reliable['n'] == 40 and only_reliable['along']['limit_mm'] == pytest.approx(st['along']['limit_mm'])        # a case whose hull is not reliable is not in the statistics


def test_the_constants_of_the_check_are_the_rounded_result_of_the_foot3d_measurement():
    """The values in `sheet_registration` come from `scripts/hull_centroid_offset.py` on the 13 Foot3D cases (data repository `derived/hull_centroid_offset/`); this keeps the code and the rule in step."""
    import hull_centroid_offset as hco
    along = np.array([4.25, 6.12, 5.46, -8.05, 6.81, 3.31, 11.17, 4.70, 7.95, 5.06, 6.54])
    lateral = np.array([-0.03, 1.99, 4.19, 3.41, 0.13, -0.53, -2.54, 2.11, 2.18, -0.63, 0.58])
    angle = np.array([0.26, -0.02, -2.73, -2.04, 0.31, 0.28, 3.61, -1.19, -0.03, 0.70, -0.99])
    st = hco.limits_from_offsets(offset_rows(along, lateral, angle))
    assert st['n'] == 11
    assert round(st['along']['limit_mm'], 1) == shr.HULL_ALONG_MM and round(st['lateral']['limit_mm'], 1) == shr.HULL_LATERAL_MM and round(st['angle']['limit_deg'], 1) == shr.HULL_ANGLE_DEG
    assert round(st['along']['mean_mm'], 2) == 4.85                                                           # the mean that is not taken off
