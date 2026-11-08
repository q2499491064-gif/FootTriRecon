"""D12 diagnosis of the scored photo groups (scripts/topview/forefoot_d12_diagnose.py): a photo whose hallux - second toe cleft is closed makes the third toe pass for the second
(`second_is_third`, the error = the scan's second minus third tip, the photo cleft below the valley rule); the scan's own render is `ok`; a photo without toe tips is `no_value`."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'topview'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import forefoot_d12_diagnose as D  # noqa: E402
from test_acceptance_forefoot_items import A, TOES, block_foot, top_camera, write_group  # noqa: E402


def test_closed_cleft_open_cleft_and_no_tips(tmp_path):
    V, F = block_foot()
    cam = top_camera()
    closed = A.render_mask(*block_foot(merged=True), cam)
    no_toes = A.render_mask(*block_foot(toes=False), cam)
    rows = [A.score_group(str(tmp_path), write_group(tmp_path, name, V, F, cam, photo_mask=m), 15.0, False) for name, m in (('ok', None), ('closed', closed), ('none', no_toes))]
    path = tmp_path / 'forefoot_items.json'
    path.write_text(json.dumps(dict(groups=rows), default=float))
    s = D.main(['--scored', str(path), '--out', str(tmp_path / 'diag.md')])
    assert s['groups_by_code'] == {'ok': ['ok'], 'second_is_third': ['closed'], 'no_value': ['none']}
    assert abs(s['error_ok']['mean']) < 1e-9 and s['no_value_flags'] == {'toe_peaks_missing': 1} and s['no_value_tips'] == [1]
    e, gap = s['error_misidentified']['mean'], s['second_minus_third_main']['mean']
    assert abs(e - (TOES[2][1] - TOES[1][1])) < 1.5 and abs(e - gap) < 1.0                      # the error is the scan's second - third tip distance
    assert s['cleft_photo_below_rule'] >= 2 and s['cleft_main_below_rule'] == 0                  # closed cleft and no toes below the rule, the scan's cleft open
    assert '| closed | second_is_third |' in (tmp_path / 'diag.md').read_text(encoding='utf-8')
