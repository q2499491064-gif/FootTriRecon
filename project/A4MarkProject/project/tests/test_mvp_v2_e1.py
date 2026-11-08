"""Pure parts of the E1 evaluation of the MVP second version (`scripts/run_mvp_v2_e1_eval.py`): sources of the fits, the estimate / truth bookkeeping and the girth table."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_mvp_v2_e1_eval as M  # noqa: E402


def fake_res(cases=('0035', '0036')):
    res = []
    for k, c in enumerate(cases):
        tr = {n: dict(rule=270.0 + 10 * k, orig=265.0 + 10 * k) for n in M.PLANES3}
        fit = lambda d: dict(contact={n: 270.0 + 10 * k + d for n in M.PLANES3}, scene={n: 268.0 + 10 * k + d for n in M.PLANES3}, FL=270.0, FW=100.0, z_c=3.0)   # noqa: E731
        res.append(dict(case=c, truth=dict(contact=tr, scene=tr), fits=dict(A=fit(-4.0), B=fit(2.0), B2=fit(1.0))))
    return res


def fake_targets(cases=('0035', '0036')):
    return dict(cases={f'foot3d/{c}': dict(planes={n: dict(G_hat=270.0 + 10 * k + 0.5) for n in M.G.PLANES}) for k, c in enumerate(cases)})


def test_sources_zip_for_find_alone_and_obj_for_tiers_missing_file_is_none(tmp_path):
    assert M.source('/d', None, '0035')[0] == 'zip' and M.source('/d', None, '0035')[2] == 'multistart_selected/0035/mesh.obj'
    assert M.source('/d', 'v2_girth', '0035') == ('obj', '/d/derived/c2_foot3d/mvp/v2_girth/meshes/0035.obj')
    assert M.load_source(('obj', str(tmp_path / 'nothing.obj'))) is None


def test_estimates_keep_conventions_apart_and_c_only_in_contact():
    est = M.estimates(fake_res(), fake_targets())
    assert est['B2']['contact']['BG']['0035'] == 271.0 and est['B2']['scene']['BG']['0035'] == 269.0
    assert est['C']['contact']['BG']['0036'] == 280.5 and est['C']['scene']['BG']['0036'] is None


def test_girth_table_errors_are_estimate_minus_truth():
    res = fake_res()
    est = M.estimates(res, fake_targets())
    t = '\n'.join(M.girth_table(res, est, 'contact', ['0035', '0036'], 'x'))
    # A is 4 mm below the rule truth in both planes, B2 1 mm above, C 0.5 mm above (C has no IG column)
    lines = {ln.split('|')[1].strip(): ln.split('|') for ln in t.splitlines() if ln.startswith('| ') and 'FIND' in ln or 'B2' in ln or '回归中心' in ln}
    assert '-4.00' in lines['A FIND 单独'][3] and '+1.00' in lines['B2 MVP 第二版'][3] and '+0.50' in lines['C 回归中心 Ĝ 单独'][3]
    assert lines['C 回归中心 Ĝ 单独'][-3].strip() == '-'


def test_convention_table_flags_differences_over_one_mm():
    res = fake_res()
    res[0]['fits']['B2']['scene'] = {n: res[0]['fits']['B2']['contact'][n] - 0.4 for n in M.PLANES3}      # 0.4 mm apart: not flagged
    res[1]['fits']['B2']['scene'] = {n: res[1]['fits']['B2']['contact'][n] - (6.0 if n == 'BG' else 0.5) for n in M.PLANES3}   # BG 6 mm apart: flagged, IG_GB not
    L, n = M.convention_table(res)
    assert n == 1 and 'BG' in L[-1] and 'IG_GB' not in L[-1].split('|')[-2]
    assert '接地口径差' not in L[-2]
