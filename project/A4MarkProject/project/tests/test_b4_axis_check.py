"""B4 heel-to-toe direction against a fitted mesh (`measurement.b4_axis_check`) and its place in the MVP export (`scripts/b4_export_mvp.py`)."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from measurement import b4_axis_check as axc
from measurement.contract_export import b4_std
from measurement.synthetic_foot import make_foot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import b4_export_mvp as exp  # noqa: E402


@pytest.fixture(scope='module')
def foot():
    V, F = make_foot(2.0)                                       # heel at x = 0, toes up to x = 250 (left foot), mm, ground at z = 0
    return V, F


def landmarks(heel=(0.1, 2.0, 39.0), tip=(250.0, -36.0, 9.0)):
    return dict(pternion=list(heel), acropodion=list(tip))


def rotated(deg, heel=(0.1, 2.0), length=250.0):
    a = np.radians(deg)
    return landmarks((heel[0], heel[1], 39.0), (heel[0] + length * np.cos(a), heel[1] + length * np.sin(a), 9.0))


def test_a_b4_axis_along_the_mesh_passes(foot):
    c = axc.axis_check(landmarks(), *foot, 'L')
    assert c['checked'] and c['angle_deg'] < 10.0 and not c['reversed'] and c['flag'] is None


def test_swapped_heel_and_toe_is_an_end_swap(foot):
    swapped = landmarks(heel=(250.0, -36.0, 9.0), tip=(0.1, 2.0, 39.0))
    c = axc.axis_check(swapped, *foot, 'left')
    assert c['checked'] and c['angle_deg'] > 170.0 and c['reversed'] and c['flag'] == axc.FLAG == 'b4_axis_reversed'


def test_the_limit_is_ninety_degrees(foot):
    base = axc.axis_check(landmarks(), *foot, 'L')['mesh_vector']
    offset = np.degrees(np.arctan2(base[1], base[0]))
    for deg, rev in ((60.0, False), (85.0, False), (95.0, True), (120.0, True)):
        c = axc.axis_check(rotated(offset + deg), *foot, 'L')
        assert c['reversed'] is rev and c['angle_deg'] == pytest.approx(deg, abs=0.5), deg


def test_what_cannot_be_checked_keeps_its_b4(foot):
    assert axc.axis_check(None, *foot, 'L')['reason'] == 'no_b4_landmarks'
    c = axc.axis_check(landmarks(), foot[0] / 1000.0, foot[1], 'L')                    # a mesh in metres: the measurement refuses it
    assert not c['checked'] and not c['reversed'] and c['flag'] == axc.FLAG_UNCHECKED and c['reason'].startswith('mesh_measure_failed')


def test_prepare_mesh_gives_millimetres_with_the_lowest_point_on_the_ground():
    V = np.array([[0.0, 0.0, 0.5], [0.1, 0.0, 0.7], [0.0, 0.2, 0.9]])
    W = axc.prepare_mesh(V, 'm')
    assert W.min(0)[2] == 0.0 and W[1, 0] == pytest.approx(100.0) and W[2, 2] == pytest.approx(400.0)
    assert axc.prepare_mesh(V * 1000.0, 'mm')[2, 2] == pytest.approx(400.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- export

def size_block(m):
    return dict(raw_estimate=m, lower=m - 1.0, upper=m + 1.0, hull_upper=m + 6.0, bounds_only=False, flags=[],
                sigma_components=dict(shared=dict(plane=0.1, block_scale=0.1, focal=0.2, pose=0.1), nonshared=dict(contour=0.4, mask=0.3, height=0.1)))


def b4_record(lm):
    return dict(footedness='L', mask_source='sam', f_rel_sigma=0.005,
                direct=dict(FL=size_block(250.0), FW=size_block(95.0), landmarks3d=lm, mc=dict(n_samples=40, n_failed=0),
                            qc=dict(flags=['uncalibrated'], view_unsupported=dict(top=0.0, medial=0.0, lateral=0.0), views_supporting=3)))


HULL = dict(hull_reliable=True, prior_fwd='prior_flip1', prior_rev='prior_flip0')


def test_export_keeps_a_case_whose_axis_agrees_and_records_the_check(foot):
    rec = b4_record(landmarks())
    out = exp.case_record(rec, 'c5', HULL, 0.005, None, exp.axis_of(rec, None, 'x', 'mm'))
    assert 'FL' in out and 'FW' in out and 'b4_withheld' not in out and 'qc' in out and 'b4_axis_reversed' not in out['qc']       # no mesh given: the record is as before
    c = axc.axis_check(rec['direct']['landmarks3d'], *foot, 'L')
    out = exp.case_record(rec, 'c5', HULL, 0.005, None, c)
    assert out['FL']['m_hat'] == 250.0 and out['qc']['b4_axis_reversed'] is False and out['qc']['axis_check']['checked'] and 'b4_axis_reversed' not in out['qc']['flags']


def test_export_takes_the_sizes_out_of_a_swapped_case_and_keeps_them_as_diagnostics(foot):
    rec = b4_record(landmarks(heel=(250.0, -36.0, 9.0), tip=(0.1, 2.0, 39.0)))
    c = axc.axis_check(rec['direct']['landmarks3d'], *foot, 'L')
    out = exp.case_record(rec, 'c5', HULL, 0.005, None, c)
    assert 'FL' not in out and 'FW' not in out and out['b4_withheld']['FL']['m_hat'] == 250.0
    assert out['qc']['b4_axis_reversed'] is True and 'b4_axis_reversed' in out['qc']['flags'] and not out['qc']['mask_anomaly'] and out['starts_to_run'] == ['official', 'prior_fwd']
    assert b4_std(out, 'FL') is None                                                           # the contract export falls back to its table for a case without B4
    truth = dict(FL=249.0, FW=94.0)
    cases = {'foot3d/0035': exp.case_record(dict(rec, truth=truth), 'foot3d', HULL, 0.005, None, c),
             'foot3d/0036': exp.case_record(dict(b4_record(landmarks()), truth=truth), 'foot3d', HULL, 0.005, None, None),
             'foot3d/0037': exp.case_record(dict(b4_record(landmarks()), truth=dict(FL=251.0, FW=96.0)), 'foot3d', HULL, 0.005, None, None)}
    err = exp.foot3d_error(cases)
    assert err['FL']['n'] == 2                                                                 # the swapped case is not part of the B4 error estimate


def write_obj(path, V, F):
    with open(path, 'w') as fh:
        for v in V:
            fh.write('v %.4f %.4f %.4f\n' % tuple(v))
        for f in F:
            fh.write('f %d %d %d\n' % tuple(f + 1))


def test_chain_meshes_are_found_in_a_directory_and_in_a_zip_in_millimetres_or_metres(foot, tmp_path):
    V, F = foot
    d = tmp_path / 'dir'
    d.mkdir()
    write_obj(d / 'people1__leftfoot__leftfoot2.obj', V + np.array([0.0, 0.0, 5.0]), F)
    (d / '0035').mkdir()
    write_obj(d / '0035' / 'mesh.obj', (V + np.array([0.0, 0.0, 5.0])) / 1000.0, F)
    V1, _ = exp.axis_mesh(str(d), 'people1__leftfoot__leftfoot2')
    assert V1.min(0)[2] == 0.0 and V1.max(0)[0] == pytest.approx(250.0, abs=0.01)
    V2, _ = exp.axis_mesh(str(d), '0035', 'm')
    assert V2.max(0)[0] == pytest.approx(250.0, abs=0.01) and exp.axis_mesh(str(d), 'nothing') is None
    z = tmp_path / 'chain.zip'
    with zipfile.ZipFile(z, 'w') as zz:
        zz.write(d / 'people1__leftfoot__leftfoot2.obj', 'c5_locked/people1__leftfoot__leftfoot2/candidate_mm.obj')
        zz.write(d / '0035' / 'mesh.obj', 'multistart_selected/0035/mesh.obj')
    assert exp.axis_mesh(str(z), 'people1__leftfoot__leftfoot2')[0].max(0)[0] == pytest.approx(250.0, abs=0.01)
    assert exp.axis_mesh(str(z), '0035', 'm')[0].max(0)[0] == pytest.approx(250.0, abs=0.01)
    rec = b4_record(landmarks(heel=(250.0, -36.0, 9.0), tip=(0.1, 2.0, 39.0)))
    assert exp.axis_of(rec, str(z), 'people1__leftfoot__leftfoot2', 'mm')['reversed']
    miss = exp.axis_of(rec, str(z), 'people9__leftfoot__leftfoot9', 'mm')
    assert not miss['checked'] and not miss['reversed'] and miss['reason'] == 'no_axis_mesh'


def test_apply_to_an_existing_mvp_file_only_changes_the_swapped_cases(foot, tmp_path):
    import b4_axis_apply as app
    V, F = foot
    d = tmp_path / 'chain'
    d.mkdir()
    for g in ('p/leftfoot/a', 'p/leftfoot/b'):
        (d / g.replace('/', '__')).mkdir()
        write_obj(d / g.replace('/', '__') / 'candidate_mm.obj', V + np.array([0.0, 0.0, 5.0]), F)
    raw = {'p/leftfoot/a': b4_record(landmarks()), 'p/leftfoot/b': b4_record(landmarks(heel=(250.0, -36.0, 9.0), tip=(0.1, 2.0, 39.0)))}
    mvp = dict(schema='mvp_direct_measurements/1', cases={f'c5/{g}': exp.case_record(r, 'c5', HULL, 0.005, None) for g, r in raw.items()})
    mvp['cases']['c5/p/leftfoot/c'] = exp.case_record(b4_record(landmarks()), 'c5', HULL, 0.005, None)                 # no raw record: left as it is
    before = {k: dict(v) for k, v in mvp['cases'].items()}
    out, rows = app.apply(mvp, raw, str(d))
    assert mvp['cases'] == before                                                                    # the input is not changed
    a, b, c = (out['cases'][f'c5/p/leftfoot/{x}'] for x in 'abc')
    assert 'FL' in a and a['qc']['b4_axis_reversed'] is False and a['FL'] == before['c5/p/leftfoot/a']['FL']
    assert 'FL' not in b and 'FW' not in b and b['qc']['b4_axis_reversed'] is True and b['b4_withheld']['FL']['m_hat'] == 250.0 and 'b4_axis_reversed' in b['qc']['flags']
    assert c == before['c5/p/leftfoot/c'] and out['b4_axis_check']['withheld'] == ['c5/p/leftfoot/b'] and out['b4_axis_check']['not_checked'] == ['c5/p/leftfoot/c']
    direct = exp.case_record(raw['p/leftfoot/b'], 'c5', HULL, 0.005, None, exp.axis_of(raw['p/leftfoot/b'], str(d), 'p__leftfoot__b', 'mm'))
    assert direct == b                                                                               # the same record as the export with --axis-meshes
    with pytest.raises(ValueError):
        app.apply(out, raw, str(d))                                                                  # a file that has been checked is not checked again
    assert '| c5/p/leftfoot/b |' in '\n'.join(app.markdown(rows))
