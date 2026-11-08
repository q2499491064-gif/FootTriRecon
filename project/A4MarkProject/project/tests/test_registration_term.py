"""SD of the scan registration -> extra sigma of sigma_edge (`direct_measure.registration_term`), from sensitivity runs of the shape `edge_bias_registration_sensitivity.py` writes."""
import json
import sys
from pathlib import Path

import pytest

from direct_measure import registration_term as rt


def run(level, along, across, yaw, combo, base=0.9):
    """A sensitivity run with the given sigma_edge per perturbation (b changes by a tenth of the extra)."""
    def s(sig, db=0.0):
        return dict(sigma_edge=sig, b=0.5 + db)
    return {'none': s(base),
            f'along +{level:g} mm': s(along[0]), f'along -{level:g} mm': s(along[1]),
            f'across +{level:g} mm': s(across[0]), f'across -{level:g} mm': s(across[1]),
            f'yaw +{level / 2:g} deg': s(yaw, 0.02),
            f'along+across {level:g} mm, yaw {level / 2:g} deg': s(combo[0], 0.2), f'along+across -{level:g} mm, yaw -{level / 2:g} deg': s(combo[1], 0.1)}


@pytest.fixture
def runs():
    return {1.0: run(1, (0.82, 1.26), (1.05, 1.10), 0.89, (1.10, 1.57)),
            2.0: run(2, (1.06, 1.75), (1.49, 1.61), 0.95, (1.86, 2.56)),
            3.0: run(3, (1.44, 2.25), (2.10, 2.23), 1.07, (2.70, 3.65))}


def test_extra_sigma_is_the_quadrature_difference_to_the_unperturbed_run_and_never_negative(runs):
    e = rt.extra_sigma(runs[1.0])
    assert e['along +1 mm'] == 0.0 and e['along -1 mm'] == pytest.approx((1.26 ** 2 - 0.9 ** 2) ** 0.5) and 'none' not in e


def test_the_table_keeps_the_envelope_of_all_perturbations_and_the_pure_shifts_apart(runs):
    t = rt.build_table(runs)
    assert t['levels_mm'] == [1.0, 2.0, 3.0] and t['baseline_sigma_edge_mm'] == 0.9
    assert t['envelope'] == pytest.approx([(1.57 ** 2 - 0.81) ** 0.5, (2.56 ** 2 - 0.81) ** 0.5, (3.65 ** 2 - 0.81) ** 0.5])
    assert t['translation_only'] == pytest.approx([(1.26 ** 2 - 0.81) ** 0.5, (1.75 ** 2 - 0.81) ** 0.5, (2.25 ** 2 - 0.81) ** 0.5])
    assert all(a > b for a, b in zip(t['envelope'], t['translation_only'])) and t['b_max_change_mm'] == pytest.approx([0.2, 0.2, 0.2])


def test_the_term_is_linear_between_the_levels_through_zero_and_flags_what_lies_beyond_the_last_one(runs):
    t = rt.build_table(runs)
    k = t['translation_only']
    assert rt.registration_term(0.0, t)['extra_sigma_mm'] == 0.0 and rt.registration_term(0.0, t)['kind'] == 'translation_only'          # the reading of the report is the default
    assert rt.registration_term(0.5, t)['extra_sigma_mm'] == pytest.approx(k[0] / 2)
    assert rt.registration_term(1.5, t)['extra_sigma_mm'] == pytest.approx((k[0] + k[1]) / 2)
    assert rt.registration_term(3.0, t)['extra_sigma_mm'] == pytest.approx(k[2]) and not rt.registration_term(3.0, t)['extrapolated']
    far = rt.registration_term(4.0, t)
    assert far['extrapolated'] and far['extra_sigma_mm'] == pytest.approx(k[2] + (k[2] - k[1]))
    assert rt.registration_term(1.5, t, 'envelope')['extra_sigma_mm'] > rt.registration_term(1.5, t)['extra_sigma_mm']


def test_the_registration_share_reports_a_part_of_the_measured_sigma_edge_and_changes_nothing(runs):
    t = rt.build_table(runs)
    r = rt.registration_share(0.9, 1.0, t)
    assert r['sigma_edge_mm'] == 0.9 and r['kind'] == 'translation_only'                                      # the measured value, not summed with the term
    assert r['extra_sigma_mm'] == pytest.approx(t['translation_only'][0]) and r['registration_part_mm'] == pytest.approx(r['extra_sigma_mm'])
    assert r['share_of_variance'] == pytest.approx(r['registration_part_mm'] ** 2 / 0.9 ** 2)
    big = rt.registration_share(0.9, 3.0, t)                                                                    # a term larger than the measured value cannot be more than all of it
    assert big['extra_sigma_mm'] > 0.9 and big['registration_part_mm'] == 0.9 and big['share_of_variance'] == 1.0
    assert not hasattr(rt, 'sigma_edge_with_registration')


def test_command_line_reads_the_three_runs_and_writes_the_table(runs, tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import registration_term as cli
    for name, x in rt.LEVELS_MM.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / 'registration_sensitivity.json').write_text(json.dumps(runs[x]))
    t = cli.main(['--sensitivity', str(tmp_path), '--out', str(tmp_path / 'table.json'), '--sd', '0.8', '--sigma-edge', '0.9'])
    out = capsys.readouterr().out
    assert json.loads((tmp_path / 'table.json').read_text()) == pytest.approx(t) and 'SD 0.8 mm' in out and 'share_of_variance' in out and 'quadrature' not in out
