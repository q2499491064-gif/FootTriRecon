"""Spec-version QC of the FL / FW acceptance scoring (measurement/spec_version_qc.py, scripts/mvp_columns_judge.py, scripts/mvp_judge.py; decision thread 2026-10-24):
the vendored spec-v2.4 module is the frozen MVP one, the flag `spec_version_mismatch` is set exactly when FL or FW differs by more than 0.5 mm between the two versions, and it never changes the verdict
(spec-v2.5 numbers, no group dropped)."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from measurement import foot_measure as v25  # noqa: E402
from measurement import spec_version_qc as qc  # noqa: E402
from measurement.legacy import foot_measure_v24 as v24  # noqa: E402
from measurement.synthetic_foot import half_ellipsoid, write_obj  # noqa: E402

TIER, GROUP, SET = 'mvp_T', 'leftfoot2', 'p1scan'


@pytest.fixture(scope='module')
def foot():
    """A closed half-ellipsoid, 250 x 90 mm: both versions measure it (no scikit-image needed)."""
    return half_ellipsoid(125.0, 45.0, 40.0)


def test_vendored_v24_module_is_the_frozen_mvp_one():
    assert v24.SPEC_VERSION == 'spec-v2.4' and v25.SPEC_VERSION == 'spec-v2.5'
    assert qc.v24_blob_sha1() == qc.EXPECTED_V24_BLOB


@pytest.mark.parametrize('d_fl, d_fw, flagged', [(0.0, 0.0, False), (0.3, -0.3, False), (0.5, 0.0, False), (0.0, -0.5, False), (0.51, 0.0, True), (-0.6, 0.0, True), (0.0, 0.6, True),
                                                 (0.0, -1.53, True), (1.15, -1.53, True)])
def test_threshold_is_strictly_greater_than_half_a_millimetre(d_fl, d_fw, flagged):
    r = qc.evaluate(dict(FL=250.0 + d_fl, FW=90.0 + d_fw), dict(FL=250.0, FW=90.0))
    assert r['mismatch'] is flagged
    assert r['flags'] == ([qc.FLAG_MISMATCH] if flagged else [])
    assert r['dFL'] == pytest.approx(d_fl) and r['dFW'] == pytest.approx(d_fw)


def test_a_version_that_cannot_measure_gives_unmeasurable_not_mismatch():
    for a, b in ((None, dict(FL=1.0, FW=1.0)), (dict(FL=1.0, FW=1.0), None), (None, None)):
        r = qc.evaluate(a, b)
        assert r['flags'] == [qc.FLAG_UNMEASURABLE] and r['mismatch'] is False and r['dFL'] is None


def test_both_versions_agree_on_a_clean_synthetic_foot(foot):
    skimage = pytest.importorskip('skimage')                       # the foot-like model (toes, arch) needs marching cubes
    del skimage
    from measurement.synthetic_foot import make_foot
    V, F = make_foot(spacing=1.5)
    r = qc.check_mesh(V, F, 'left')
    assert r['errors'] == {}
    assert r['v25']['version'] == 'spec-v2.5' and r['v24']['version'] == 'spec-v2.4'
    assert abs(r['dFL']) <= qc.THRESHOLD_MM and abs(r['dFW']) <= qc.THRESHOLD_MM
    assert r['flags'] == []


def test_both_versions_agree_on_the_half_ellipsoid(foot):
    r = qc.check_mesh(*foot, 'left')
    assert r['errors'] == {} and r['flags'] == [] and r['dFL'] == pytest.approx(0.0, abs=1e-6) and r['dFW'] == pytest.approx(0.0, abs=1e-6)
    assert r['v25']['FL'] == pytest.approx(250.0, abs=0.1)


def test_check_mesh_flags_a_disagreement_and_reports_a_failing_version(foot, monkeypatch):
    V, F = foot
    real = v24.measure_foot

    def shifted(V_, F_, footedness=None, **kw):
        out = real(V_, F_, footedness=footedness, **kw)
        out['FL'] = out['FL'] - 0.8
        return out

    monkeypatch.setattr(v24, 'measure_foot', shifted)
    r = qc.check_mesh(V, F, 'left')
    assert r['flags'] == [qc.FLAG_MISMATCH] and r['dFL'] == pytest.approx(0.8)

    def broken(*a, **kw):
        raise ValueError('second toe not found')

    monkeypatch.setattr(v24, 'measure_foot', broken)
    r = qc.check_mesh(V, F, 'left')
    assert r['flags'] == [qc.FLAG_UNMEASURABLE] and 'ValueError' in r['errors']['v24'] and r['v25'] is not None


def make_tier(tmp_path, foot_xy, scored_matches=True):
    """<pc>/foot_input/<tier>/<group>/{foot_mm.obj, foot_measure.json} and <pc>/<tier>/groups/<set>__leftfoot__<group>/fit_mvp.json, as the packaging writes them."""
    V, F = foot_xy
    pc = tmp_path / f'{SET}_photo_compare'
    gd = pc / 'foot_input' / TIER / GROUP
    gd.mkdir(parents=True)
    write_obj(str(gd / 'foot_mm.obj'), V, F)
    m = v25.measure_foot(V, F, footedness='left')
    (gd / 'foot_measure.json').write_text(json.dumps(dict(FL=m['FL'] + (0.0 if scored_matches else 0.7), FW=m['FW'])), encoding='utf-8')
    fd = pc / TIER / 'groups' / f'{SET}__leftfoot__{GROUP}'
    fd.mkdir(parents=True)
    (fd / 'fit_mvp.json').write_text(json.dumps(dict(flags=[], solver=dict(converged=True, outer_iters=3, returned_round=2, start_id='official', history=[1, 2, 3]))), encoding='utf-8')
    ref = tmp_path / 'ref.json'
    ref.write_text(json.dumps({f'{SET}/leftfoot/{GROUP}': dict(FL=m['FL'] - 1.0, FW=m['FW'] + 0.5)}), encoding='utf-8')
    return pc, ref, m


def test_check_export_notes_when_the_folder_mesh_is_not_the_scored_one(tmp_path, foot):
    pc, _, _ = make_tier(tmp_path, foot, scored_matches=False)
    r = qc.check_export(pc / 'foot_input' / TIER / GROUP, 'left')
    assert r['json_matches_v25'] is False
    pc2, _, _ = make_tier(tmp_path / 'ok', foot, scored_matches=True)
    assert qc.check_export(pc2 / 'foot_input' / TIER / GROUP, 'left')['json_matches_v25'] is True


def run_script(script, argv, monkeypatch):
    monkeypatch.setattr(sys, 'argv', [str(script)] + argv)
    runpy.run_path(str(script), run_name='__main__')


def test_columns_judge_marks_a_flagged_group_but_the_verdict_stays_on_v25(tmp_path, foot, monkeypatch):
    pc, ref, m = make_tier(tmp_path, foot)
    script = ROOT / 'scripts' / 'mvp_columns_judge.py'
    col = f'A={SET}:{pc}:{TIER}'

    def judge(out, md, extra=()):
        run_script(script, ['--reference', str(ref), '--out', str(out), '--md', str(md), '--col', col, *extra], monkeypatch)
        return json.loads(Path(out).read_text(encoding='utf-8')), Path(md).read_text(encoding='utf-8')

    plain, _ = judge(tmp_path / 'plain.json', tmp_path / 'plain.md', ['--no-spec-qc'])
    assert plain['spec_version_mismatch'] is None

    agree, md_agree = judge(tmp_path / 'agree.json', tmp_path / 'agree.md')
    key = f'{SET}/leftfoot/{GROUP}'
    assert agree['spec_version_mismatch']['flagged']['A'] == [] and agree['per_group'][key]['A']['spec_qc']['flags'] == []
    assert 'spec_version_mismatch (' in md_agree and ': none' in md_agree

    real = v24.measure_foot

    def shifted(V_, F_, footedness=None, **kw):
        out = real(V_, F_, footedness=footedness, **kw)
        out['FW'] = out['FW'] + 1.2
        return out

    monkeypatch.setattr(v24, 'measure_foot', shifted)
    flagged, md_flagged = judge(tmp_path / 'flagged.json', tmp_path / 'flagged.md')
    assert flagged['spec_version_mismatch']['flagged']['A'] == [key]
    row = flagged['per_group'][key]['A']
    assert row['spec_qc']['flags'] == [qc.FLAG_MISMATCH] and row['spec_qc']['dFW'] == pytest.approx(-1.2)
    assert qc.FLAG_MISMATCH in md_flagged
    # the verdict is the spec-v2.5 one: errors, pass, means and the matched group list are those of the run without the QC
    assert row['FL_err'] == pytest.approx(plain['per_group'][key]['A']['FL_err']) and row['FW_err'] == pytest.approx(plain['per_group'][key]['A']['FW_err'])
    assert row['passed'] == plain['per_group'][key]['A']['passed']
    assert flagged['matched_groups'] == plain['matched_groups'] == [key]
    assert flagged['summary'] == plain['summary']


def test_single_tier_judge_marks_a_flagged_group_and_keeps_the_verdict(tmp_path, foot, monkeypatch):
    pc, ref, m = make_tier(tmp_path, foot)
    b4 = pc / 'b4'
    b4.mkdir()
    (b4 / f'{SET}__leftfoot__{GROUP}.json').write_text(json.dumps(dict(direct=dict(FL=dict(estimate=m['FL'] - 2.0), FW=dict(estimate=m['FW'] + 1.0)))), encoding='utf-8')
    ref.write_text(json.dumps({f'{SET}/leftfoot/{GROUP}': dict(FL=m['FL'] - 1.0, FW=m['FW'] + 0.5, source_scans=['1'])}), encoding='utf-8')
    script = ROOT / 'scripts' / 'mvp_judge.py'
    spec = f'{SET}={pc}={TIER}=b4'

    def judge(tag, extra=()):
        run_script(script, ['--reference', str(ref), '--out', str(tmp_path / f'{tag}.json'), '--md', str(tmp_path / f'{tag}.md'), *extra, spec], monkeypatch)
        return json.loads((tmp_path / f'{tag}.json').read_text(encoding='utf-8')), (tmp_path / f'{tag}.md').read_text(encoding='utf-8')

    plain, _ = judge('plain', ['--no-spec-qc'])
    real = v24.measure_foot
    monkeypatch.setattr(v24, 'measure_foot', lambda V_, F_, footedness=None, **kw: dict(real(V_, F_, footedness=footedness, **kw), FL=real(V_, F_, footedness=footedness, **kw)['FL'] + 0.9))
    flagged, md = judge('flagged')
    key = f'{SET}/leftfoot/{GROUP}'
    assert flagged['spec_version_mismatch']['flagged'] == [key] and qc.FLAG_MISMATCH in md
    assert flagged['summary'] == plain['summary'] and flagged['verdict_mvp_vs_b4'] == plain['verdict_mvp_vs_b4']
    assert [x['mvp_FL_err'] for x in flagged['rows']] == [x['mvp_FL_err'] for x in plain['rows']]
