"""MVP output check (`measurement.mvp_qc`)."""
import numpy as np

from measurement.mvp_qc import START_TOL_MM, output_check


def b4(fl_ub=272.7, fw_ub=118.0, reliable=True):
    return dict(FL=dict(hull_upper=fl_ub), FW=dict(hull_upper=fw_ub), qc=dict(hull_reliable=reliable))


def test_a_normal_foot_passes():
    r = output_check(dict(FL=268.4, FW=110.2), start_passed=True, b4=b4())
    assert not r['implausible'] and r['flags'] == [] and r['reasons'] == []


def test_foot3d_0042_is_stopped():
    """0042 of the tight run: selected mesh FL 385.4 / FW 136.6, no start passed."""
    r = output_check(dict(FL=385.36, FW=136.61), start_passed=False, b4=b4(reliable=False))
    assert r['implausible'] and 'size_range' in r['reasons'] and 'selected_start_failed' in r['reasons']
    assert r['flags'][0] == 'mvp_output_implausible' and 'mvp_output_implausible:size_range' in r['flags']


def test_small_and_large_adult_feet_are_not_stopped():
    for fl, fw in ((216.5, 82.1), (306.0, 122.0), (219.1, 84.0)):                           # the UQ extremes and Foot3D 0047
        assert not output_check(dict(FL=fl, FW=fw))['implausible'], (fl, fw)


def test_ratio_and_hull_bound():
    assert 'size_range' in output_check(dict(FL=240.0, FW=157.9))['reasons']                  # 0042 `official` start: far too wide for its length
    r = output_check(dict(FL=280.0, FW=105.0), b4=b4(fl_ub=275.0))
    assert r['reasons'] == ['hull_bound:FL']
    assert not output_check(dict(FL=274.0, FW=105.0), b4=b4(fl_ub=272.7))['implausible']      # within the 2 mm tolerance
    assert not output_check(dict(FL=280.0, FW=105.0), b4=b4(fl_ub=275.0, reliable=False))['implausible']     # B4 hull not reliable: not used


def test_missing_sizes_fail():
    assert output_check(None)['reasons'] == ['no_size']
    assert output_check(dict(FL=float('nan'), FW=100.0))['reasons'] == ['no_size']


def test_without_any_b4_constraint_a_failed_start_is_not_known_and_not_a_failure():
    sizes = dict(FL=240.4, FW=92.0)
    v1 = output_check(sizes, start_passed=False, b4=b4())                                        # the frozen call: passed = False triggers
    assert v1['reasons'] == ['selected_start_failed'] and not v1['start_passed_unknown']
    for status in ('mask_anomaly', 'unavailable'):
        r = output_check(sizes, start_passed=False, b4=b4(), b4_status=status)
        assert not r['implausible'] and r['reasons'] == [] and r['start_passed_unknown']
    ok = output_check(sizes, start_passed=False, b4=b4(), b4_status='ok')                        # there were constraints and none was met: still a failure
    assert ok['reasons'] == ['selected_start_failed'] and not ok['start_passed_unknown']
    assert not output_check(sizes, start_passed=True, b4=b4(), b4_status='ok')['implausible']


def test_the_size_range_and_the_hull_bound_still_stop_an_unconstrained_fit():
    r = output_check(dict(FL=385.36, FW=136.61), start_passed=False, b4=b4(reliable=False), b4_status='mask_anomaly')       # Foot3D 0042
    assert r['reasons'] == ['size_range'] and r['start_passed_unknown']
    r = output_check(dict(FL=280.0, FW=105.0), start_passed=False, b4=b4(fl_ub=275.0), b4_status='unavailable')
    assert r['reasons'] == ['hull_bound:FL']
    assert output_check(None, start_passed=False, b4_status='mask_anomaly')['reasons'] == ['no_size']


def test_a_selected_start_within_the_tolerance_of_its_interval_is_not_stopped_a_larger_miss_is():
    sizes = dict(FL=285.96, FW=100.62)
    hull = b4(fl_ub=300.0, fw_ub=120.0)
    strict = output_check(sizes, start_passed=False, b4=hull, b4_status='ok')                                                          # no violation given: the strict reading
    assert strict['reasons'] == ['selected_start_failed'] and not strict['start_within_tolerance']
    near = output_check(sizes, start_passed=False, b4=hull, b4_status='ok', start_violation_mm=0.04)                                   # a start 0.04 mm outside its interval (FW below the B4 interval)
    assert not near['implausible'] and near['reasons'] == [] and near['start_within_tolerance'] and near['flags'] == []
    edge = output_check(sizes, start_passed=False, b4=hull, b4_status='ok', start_violation_mm=START_TOL_MM)
    assert not edge['implausible'] and edge['start_within_tolerance']
    far = output_check(sizes, start_passed=False, b4=hull, b4_status='ok', start_violation_mm=START_TOL_MM + 0.01)
    assert far['reasons'] == ['selected_start_failed'] and not far['start_within_tolerance']
    assert output_check(sizes, start_passed=False, b4=hull, b4_status='ok', start_violation_mm=2.5)['reasons'] == ['selected_start_failed']


def test_the_tolerance_does_not_touch_the_other_checks_or_a_start_that_passed():
    near = dict(start_passed=False, b4=b4(fl_ub=275.0), b4_status='ok', start_violation_mm=0.04)
    assert output_check(dict(FL=285.0, FW=100.0), **near)['reasons'] == ['hull_bound:FL']                                              # the hull bound still stops it
    assert output_check(dict(FL=385.36, FW=136.61), **dict(near, b4=b4(reliable=False)))['reasons'] == ['size_range']
    passed = output_check(dict(FL=268.4, FW=110.2), start_passed=True, b4=b4(), b4_status='ok', start_violation_mm=-0.2)
    assert not passed['implausible'] and not passed['start_within_tolerance']
    unknown = output_check(dict(FL=240.4, FW=92.0), start_passed=False, b4=b4(), b4_status='mask_anomaly', start_violation_mm=0.04)    # without constraints the start has nothing to pass: not known, not tolerated
    assert unknown['start_passed_unknown'] and not unknown['start_within_tolerance'] and not unknown['implausible']
