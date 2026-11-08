"""Pinned tier (v2 item 4): the B4 file with tau = 0.25 mm (`scripts/mvp_b4_pin_file.py`) and the five-condition decision table (`scripts/mvp_kappa_pin_decision.py`)."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mvp_b4_pin_file as pinf  # noqa: E402
import mvp_kappa_pin_decision as dec  # noqa: E402

CASES = dec.CASES


def b4_entry(m, tau):
    return dict(m_hat=m, m_hat_raw=m, L=m - 1, U=m + 1, hull_upper=m + 8, bounds_only=False, flags=[], tau=tau, sigma=dict(shared=dict(rss=0.3), nonshared=dict(rss=0.8)))


def test_pin_file_sets_tau_of_every_size_and_keeps_the_rest():
    data = dict(schema='mvp_direct_measurements/1', cases={
        'c5/p/leftfoot/a': dict(FL=b4_entry(250.0, 2.76), FW=b4_entry(95.0, 1.11), qc=dict(flags=[])),
        'c5/p/leftfoot/b': dict(qc=dict(flags=['b4_axis_reversed']), b4_withheld=dict(FL=b4_entry(250.0, 2.76)))})            # an axis-withheld case has no sizes: nothing to pin
    before = copy.deepcopy(data)
    out, n = pinf.pin_file(data)
    assert data == before and n == 2
    a = out['cases']['c5/p/leftfoot/a']
    assert a['FL']['tau'] == 0.25 and a['FW']['tau'] == 0.25 and a['FL']['tau_unpinned'] == 2.76 and a['FW']['tau_unpinned'] == 1.11
    assert a['FL']['m_hat'] == 250.0 and a['FL']['sigma'] == before['cases']['c5/p/leftfoot/a']['FL']['sigma'] and out['kappa_pin_mm'] == 0.25
    assert out['cases']['c5/p/leftfoot/b'] == before['cases']['c5/p/leftfoot/b']
    assert pinf.check(out) == (2, []) and pinf.check(data)[1] == ['(no kappa_pin_mm in the header)']
    again, _ = pinf.pin_file(out, 0.5)                                                       # pinning again changes tau, keeps the first original
    assert again['cases']['c5/p/leftfoot/a']['FL']['tau'] == 0.5 and again['cases']['c5/p/leftfoot/a']['FL']['tau_unpinned'] == 2.76


def e1_rows(pin_shift=0.0, pin_chamfer=0.0, pin_flags_for=(), pin_stopped=(), base_stopped=('0042',)):
    """Rows of E1 for the 14 cases: truth 250 / 95; the recommended tier is 1.0 mm off in FL and 0.5 mm in FW (Chamfer 2.0), the pinned tier `pin_shift` further off."""
    rows = {}
    for c in CASES:
        def tier(stopped, shift, ch, flags):
            if stopped:
                return dict(sizes=None, chamfer=None, flags=['mesh_missing'])
            return dict(sizes=dict(FL=251.0 + shift, FW=95.5 + shift), chamfer=dict(p2s=dict(mean=2.0 + ch)), flags=list(flags))
        rows[c] = dict(case=c, GT=dict(FL=250.0, FW=95.0), A=dict(sizes=dict(FL=253.0, FW=97.0), chamfer=dict(p2s=dict(mean=2.4))),
                       B_recommended=tier(c in base_stopped, 0.0, 0.0, []),
                       B_pin=tier(c in pin_stopped or c in base_stopped, pin_shift, pin_chamfer, ['mvp_constraint_unmet:FL'] if c in pin_flags_for else []))
    return rows


def test_all_five_conditions_hold_when_the_pin_is_as_good():
    f3 = dec.foot3d_conditions(e1_rows(), 'recommended', 'pin')
    assert f3['pass_base'] == f3['pass_pin'] == 13 and f3['stopped_base'] == ['0042'] and f3['median_base'] == f3['median_pin'] and f3['chamfer_diff_mean'] == pytest.approx(0.0)
    L, ok = dec.verdict(f3, None)
    assert [x[3] for x in L] == [True, True, True, None, None] and ok is None                  # C5 missing: conditions 4 and 5 are open, nothing is adopted by default
    text = '\n'.join(dec.markdown(f3, None, L, ok))
    assert '待定' in text and '| 4 |' in text


def test_each_condition_can_fail_on_its_own():
    f = lambda **kw: dec.verdict(dec.foot3d_conditions(e1_rows(**kw), 'recommended', 'pin'), None)
    L, ok = f(pin_shift=1.2)                                                                  # 2.2 mm off in FL: pass count drops (and the median is worse by 1.2 mm)
    assert L[0][3] is False and L[1][3] is False and ok is False
    L, ok = f(pin_chamfer=0.31)
    assert [x[3] for x in L][:3] == [True, True, False] and ok is False
    L, ok = f(pin_chamfer=0.29)
    assert L[2][3] is True
    L, ok = f(pin_flags_for=('0035', '0036'))                                                 # 2 of 14 = 14 % unmet
    assert L[4][3] is False and ok is False
    L, ok = f(pin_flags_for=('0035',))                                                        # 1 of 14 = 7 %: the Foot3D part holds, C5 is still open
    assert L[4][3] is None
    L, ok = f(pin_stopped=('0036',))                                                          # a fit stopped only in the pinned tier: a failure in the count
    assert L[0][3] is False


def c5_res(sd_base, sd_pin, unmet_pin=()):
    pool = lambda sd: {q: dict(sd=sd[q], df=8) for q in ('FL', 'FW')}
    groups = [f'p{i}/leftfoot/g{j}' for i in (1, 2) for j in (1, 2, 3)]
    return dict(columns={'B:recommended': {'no_unconverged': pool(sd_base), 'all': pool(sd_base)}, 'B:pin': {'no_unconverged': pool(sd_pin), 'all': pool(sd_pin)}},
                mvp={'recommended': dict(rows={g: dict(flags=[]) for g in groups}), 'pin': dict(rows={g: dict(flags=(['mvp_interval_conflict:FW'] if g in unmet_pin else [])) for g in groups})})


def test_c5_conditions_same_foot_sd_with_the_ten_percent_margin_and_unmet_share():
    f3 = dec.foot3d_conditions(e1_rows(), 'recommended', 'pin')
    c5 = dec.c5_conditions(c5_res(dict(FL=2.0, FW=1.0), dict(FL=2.0, FW=0.9)), 'recommended', 'pin')
    L, ok = dec.verdict(f3, c5)
    assert [x[3] for x in L] == [True] * 5 and ok is True
    c5 = dec.c5_conditions(c5_res(dict(FL=2.0, FW=1.0), dict(FL=2.19, FW=1.09)), 'recommended', 'pin')                 # up to 1.1 times is inside the margin
    L, ok = dec.verdict(f3, c5)
    assert L[3][3] is True and ok is True
    c5 = dec.c5_conditions(c5_res(dict(FL=2.0, FW=1.0), dict(FL=2.25, FW=0.9)), 'recommended', 'pin')                 # 1.125 times in FL: not
    L, ok = dec.verdict(f3, c5)
    assert L[3][3] is False and ok is False
    c5 = dec.c5_conditions(c5_res(dict(FL=2.0, FW=1.0), dict(FL=1.5, FW=1.12)), 'recommended', 'pin')                  # FW 1.12 times: each size has to hold
    assert dec.verdict(f3, c5)[0][3][3] is False
    c5 = dec.c5_conditions(c5_res(dict(FL=2.0, FW=1.0), dict(FL=1.9, FW=0.9), unmet_pin=('p1/leftfoot/g1',)), 'recommended', 'pin')           # 1 of 6 groups = 17 %
    L, ok = dec.verdict(f3, c5)
    assert L[3][3] is True and L[4][3] is False and ok is False
    assert 'pin' in '\n'.join(dec.markdown(f3, c5, L, ok))


def test_merge_of_e1_files_adds_the_tier_columns(tmp_path):
    rows = e1_rows()
    only_base = {c: {k: v for k, v in r.items() if k != 'B_pin'} for c, r in rows.items()}
    only_pin = {c: dict(case=c, B_pin=r['B_pin']) for c, r in rows.items()}
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    a.write_text(json.dumps(dict(tiers=['recommended'], rows=only_base)), encoding='utf-8')
    b.write_text(json.dumps(dict(tiers=['pin'], rows=only_pin)), encoding='utf-8')
    merged = dec.merge_e1([str(a), str(b)])
    assert merged['0035']['B_pin'] == rows['0035']['B_pin'] and merged['0035']['B_recommended'] == rows['0035']['B_recommended']
    with pytest.raises(ValueError):
        dec.foot3d_conditions(dec.merge_e1([str(a)]), 'recommended', 'pin')
