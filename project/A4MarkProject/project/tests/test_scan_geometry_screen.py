"""The geometry validity screen of the hand-held scans (acceptance analysis plan, section 3): `scan_geometry_distorted` from the paper rectangle against the paper measured in the photos, the main reference
over the scans that pass, `single_scan_reference`, `reference_geometry_suspect`, and what the A7 health summary carries (flags and paper numbers, no sizes)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from measurement import scan_reference as sref
from measurement import scan_ring as sring
from test_scan_ring import _all_keys, sheet_scene  # noqa: E402

PAPER = (211.6, 297.6)


def check(sides, corners, n_edges=4, ok=True):
    return dict(ok=ok, n_edges=n_edges, sides_mm=sides, corner_deg=corners)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the paper the scans are held to

def test_the_reference_paper_is_the_one_measured_in_the_photos_and_the_development_paper_where_the_photos_give_none():
    assert sref.paper_reference([211.4, 297.7]) == ((211.4, 297.7), dict(short='photo', long='photo'))
    assert sref.paper_reference([297.7, None]) == ((211.6, 297.7), dict(short='dev_default', long='photo'))                         # one length measured, the other from the development paper
    assert sref.paper_reference(None) == (PAPER, dict(short='dev_default', long='dev_default'))
    assert sref.paper_reference([216.0, 301.5]) == (PAPER, dict(short='dev_default', long='dev_default'))                             # further than 3 mm from A4: not this paper, not used
    assert sref.PAPER_DEV_MM == PAPER and sref.PAPER_NOMINAL_MM == (210.0, 297.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the screen

def test_a_side_more_than_3_mm_off_the_paper_or_a_corner_more_than_1_degree_off_90_is_distorted():
    ok = sref.geometry_screen(check([297.4, 211.9, 297.9, 211.2], [90.2, 89.8, 90.4, 89.7]), PAPER)
    assert ok['checked'] and ok['passed'] and not ok['distorted'] and ok['reasons'] == [] and ok['max_side_dev_mm'] == pytest.approx(0.4, abs=1e-6) and ok['max_corner_dev_deg'] == pytest.approx(0.4, abs=1e-6)
    long_side = sref.geometry_screen(check([297.4, 211.9, 301.0, 211.2], [90.2, 89.8, 90.4, 89.7]), PAPER)
    assert long_side['distorted'] and not long_side['passed'] and long_side['reasons'] == ['side_deviates_gt_3mm_from_paper'] and long_side['max_side_dev_mm'] == pytest.approx(3.4, abs=1e-6)
    short_side = sref.geometry_screen(check([297.4, 204.0, 297.9, 211.2], [90.2, 89.8, 90.4, 89.7]), PAPER)
    assert short_side['distorted'] and short_side['max_side_dev_mm'] == pytest.approx(7.6, abs=1e-6)
    corner = sref.geometry_screen(check([297.4, 211.9, 297.9, 211.2], [90.2, 91.3, 90.4, 88.7]), PAPER)
    assert corner['distorted'] and corner['reasons'] == ['corner_off_90_gt_1deg'] and corner['max_corner_dev_deg'] == pytest.approx(1.3, abs=1e-6)
    both = sref.geometry_screen(check([297.4, 204.0, 297.9, 211.2], [90.2, 91.3, 90.4, 88.7]), PAPER)
    assert both['reasons'] == ['side_deviates_gt_3mm_from_paper', 'corner_off_90_gt_1deg']
    at_limit = sref.geometry_screen(check([297.4 + 3.0, 211.9, 297.9, 211.2], [91.0, 89.8, 90.4, 89.7]), PAPER)                    # exactly at the tolerances: passes
    assert at_limit['passed']


def test_three_sides_are_judged_on_the_side_and_corners_the_fits_give_and_fewer_cannot_be_checked():
    three = sref.geometry_screen(check([None, 212.0, None, None], [90.3, 89.5, None, None], n_edges=3), PAPER)
    assert three['checked'] and three['passed'] and three['max_side_dev_mm'] == pytest.approx(0.4, abs=1e-6)
    three_bad = sref.geometry_screen(check([None, 212.0, None, None], [90.3, 92.5, None, None], n_edges=3), PAPER)
    assert three_bad['distorted']
    for pc in (check([None] * 4, [None] * 4, n_edges=2), check([None] * 4, [None] * 4, n_edges=0), None, dict(ok=False, reason='no flat ground')):
        g = sref.geometry_screen(pc, PAPER)
        assert not g['checked'] and not g['passed'] and not g['distorted'] and g['reasons'] == ['sheet_check_unavailable']


def test_the_screen_on_synthetic_scans_with_a_longer_paper_and_a_sheared_one():
    def screen(**kw):
        return sref.geometry_screen(sring.paper_check(*sheet_scene(burrs=False, **kw)), PAPER)
    assert screen(size=PAPER)['passed']                                                                         # the paper itself
    assert screen(size=(210.0, 297.0))['passed']                                                                # A4 as printed is 1.6 mm short in the width: within the tolerance
    long = screen(size=(211.6, 303.0))
    assert long['distorted'] and long['reasons'] == ['side_deviates_gt_3mm_from_paper'] and long['max_side_dev_mm'] == pytest.approx(5.4, abs=1.0)
    sheared = screen(size=PAPER, shear_deg=3.0)
    assert sheared['distorted'] and 'corner_off_90_gt_1deg' in sheared['reasons'] and sheared['max_corner_dev_deg'] > 2.0


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the reference

def mk(fl, fw, passed=True, name=None, applies=True):
    return dict(ok=True, file=name, sizes=dict(FL=fl, FW=fw, BG=240.0), geometry_screen=dict(applies=applies, passed=passed, distorted=not passed, checked=True))


def test_the_main_reference_is_the_mean_of_the_scans_that_pass_and_the_mean_of_all_scans_goes_beside_it():
    r = sref.reference_from_scans([mk(260.0, 100.0, name='a'), mk(262.0, 101.0, passed=False, name='b'), mk(260.2, 100.1, name='c')])
    assert r['n'] == 3 and r['n_main'] == 2 and r['main_set'] == 'screened' and r['n_screened_out'] == 1 and r['screened_out'] == ['b']
    assert r['mean']['FL'] == pytest.approx(260.1) and r['all_scans']['mean']['FL'] == pytest.approx((260.0 + 262.0 + 260.2) / 3) and r['all_scans']['n'] == 3
    assert r['flags'] == [] and r['unstable_codes'] == [] and r['all_scans']['unstable_codes'] == ['FL', 'FW']                       # the distorted scan inflates the spread of all scans, not the main set
    assert 'sigma_ref' not in r


def test_one_scan_left_is_a_single_scan_reference_with_sigma_the_larger_of_the_spread_of_all_scans_and_half_a_millimetre():
    r = sref.reference_from_scans([mk(260.0, 100.0, passed=False), mk(262.0, 101.5), mk(261.0, 100.2, passed=False)])
    assert r['n_main'] == 1 and 'single_scan_reference' in r['flags'] and 'reference_geometry_suspect' not in r['flags'] and r['mean']['FL'] == pytest.approx(262.0)
    assert r['unstable_codes'] == [] and 'reference_unstable' not in r['flags']                                         # repeatability cannot be assessed on one scan
    assert r['sigma_ref']['FL'] == pytest.approx(1.0) and r['sigma_ref']['FW'] == pytest.approx(float(np.std([100.0, 101.5, 100.2], ddof=1)))       # SD (n - 1) of the three scans
    tight = sref.reference_from_scans([mk(260.0, 100.0, passed=False), mk(260.1, 100.05), mk(260.2, 100.1, passed=False)])
    assert tight['sigma_ref']['FL'] == pytest.approx(0.5) and tight['sigma_ref']['FW'] == pytest.approx(0.5)             # never below 0.5 mm


def test_no_scan_passing_uses_all_scans_and_says_so():
    r = sref.reference_from_scans([mk(260.0, 100.0, passed=False), mk(260.3, 100.1, passed=False), mk(260.6, 100.2, passed=False)])
    assert r['main_set'] == 'all' and r['n_main'] == 3 and 'reference_geometry_suspect' in r['flags'] and 'single_scan_reference' not in r['flags'] and r['mean']['FL'] == pytest.approx(260.3)
    assert r['unstable_codes'] == ['FL'] and r['n_screened_out'] == 3


def test_scans_without_a_screen_or_registered_to_the_printed_sheet_pass_and_the_old_behaviour_is_kept():
    plain = dict(ok=True, sizes=dict(FL=260.0, FW=100.0))
    r = sref.reference_from_scans([plain, dict(plain, geometry_screen=dict(applies=False)), dict(plain, sizes=dict(FL=260.2, FW=100.1))])
    assert r['n'] == 3 and r['n_main'] == 3 and r['n_screened_out'] == 0 and r['flags'] == [] and r['main_set'] == 'screened'
    none = sref.reference_from_scans([dict(ok=False), dict(ok=False)])
    assert none['n'] == 0 and none['flags'] == ['fewer_than_3_scans'] and none['mean'] == {} and 'single_scan_reference' not in none['flags']


# ---------------------------------------------------------------------------------------------------------------------------------------------------- the command line and the health summary

def test_health_summary_carries_the_flags_and_the_paper_it_was_judged_against_but_no_size(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import scan_reference as cli
    from measurement import synthetic_scan as ss
    from test_sheet_registration import build_foot_on_sheet
    paths = []
    for k, size in enumerate([PAPER, PAPER, (211.6, 303.0)]):                                                   # two scans on the paper, one stretched by 5.4 mm
        V, F, _ = build_foot_on_sheet(1.0, size)
        p = tmp_path / f'trial_L_scan{k + 1}.obj'
        ss.write_textured_obj(p, V, F)
        paths.append(p)
    reg = tmp_path / 'trial_L_registration.json'
    reg.write_text(json.dumps(dict(photo_sheet=dict(ok=True, lengths_mm=dict(u=211.4, v=None)))))                       # one length measured in the photos
    assert cli.load_paper_lengths(str(reg)) == [211.4] and cli.load_paper_lengths(None) is None
    cli.main(['--subject', 'trial', '--side', 'L', '--scans', *map(str, paths), '--out', str(tmp_path / 'out'), '--health-only', '--paper-from', str(reg)])
    h = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / 'out' / 'trial_L_health.json').read_text()) == h
    assert h['paper_reference_mm'] == [211.4, 297.6] and h['paper_reference_source'] == dict(short='photo', long='dev_default')
    assert h['n_ok'] == 3 and h['n_main'] == 2 and h['main_set'] == 'screened' and h['screened_out'] == ['trial_L_scan3.obj'] and h['single_scan_reference'] is False and h['reference_geometry_suspect'] is False
    assert [s['geometry_screen']['passed'] for s in h['scans']] == [True, True, False] and 'side_deviates_gt_3mm_from_paper' in h['scans'][2]['geometry_screen']['reasons']
    assert 'scan_geometry_distorted' in h['scans'][2]['flags'] and all('scan_geometry_distorted' not in s['flags'] and 'scan_geometry_unchecked' not in s['flags'] for s in h['scans'][:2])
    assert not (set(sref.SIZE_KEYS) | {'sizes', 'mean', 'sd', 'range', 'span_mm', 'FL', 'FW'}) & _all_keys(h)                         # flags and paper numbers only
    # an explicit --paper-mm wins over the registration file
    cli.main(['--subject', 'trial', '--side', 'L', '--scans', *map(str, paths), '--out', str(tmp_path / 'out2'), '--health-only', '--paper-mm', '211.0', '296.0', '--paper-from', str(reg)])
    h2 = json.loads(capsys.readouterr().out)
    assert h2['paper_reference_mm'] == [211.0, 296.0] and h2['paper_reference_source'] == dict(short='photo', long='photo') and h2['screened_out'] == ['trial_L_scan3.obj']
    # only the stretched scans are wrong, twice: one scan is left
    only_one = [paths[0], paths[2], paths[2]]
    single = cli.run_foot('trial', 'L', only_one, None, None, mode='ring')
    assert 'single_scan_reference' in single['reference']['flags'] and single['reference']['n_main'] == 1 and single['reference']['screened_out'] == ['trial_L_scan3.obj'] * 2
    assert '参考 σ（单次）' in cli.markdown(single) and 'single_scan_reference' in cli.foot_health(single).get('reference_flags') and cli.foot_health(single)['single_scan_reference'] is True
    # none passes: all scans are the main set and the reference is flagged suspect
    none = cli.run_foot('trial', 'L', [paths[2], paths[2], paths[2]], None, None, mode='ring')
    assert none['reference']['main_set'] == 'all' and 'reference_geometry_suspect' in none['reference']['flags'] and cli.foot_health(none)['reference_geometry_suspect'] is True
    md = cli.markdown(res := cli.run_foot('trial', 'L', paths, None, None, mode='ring'))                              # the full run prints the mean of all scans beside the main one
    assert '几何筛选' in md and '全部各次平均' in md and 'trial_L_scan3.obj' in md and res['reference']['n_main'] == 2
