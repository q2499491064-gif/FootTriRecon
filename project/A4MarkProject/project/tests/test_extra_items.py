"""Extra acceptance items (W50, IH, BG judged; BH, TH, HW, IG, IG_GB, H_D report only): the W50 output of `measure_foot` / A7 and the per-group judgement."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('skimage')

from measurement import extra_items as xi  # noqa: E402
from measurement import scan_reference as sref  # noqa: E402
from measurement.foot_measure import measure_foot, section_on_plane  # noqa: E402
from measurement.synthetic_foot import make_foot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def foot():
    V, F = make_foot(1.0, closed=True)
    return V, F, measure_foot(V, F, footedness='left')


def test_w50_is_the_width_of_the_ig_ih_section(foot):
    V, F, m = foot
    s = section_on_plane(V, F, m['planes']['50'], m['FL'], z_ref=max(m['qc']['floor_offset'], 0.0))
    assert m['W50'] == pytest.approx(s['width'], abs=1e-9)
    assert m['IH'] == pytest.approx(s['height'], abs=1e-9)
    assert 40.0 < m['W50'] < m['FW']


def test_a7_exports_w50(foot):
    V, F, m = foot
    assert sref.SIZE_KEYS[-1] == 'W50' and sref.SIZE_KEYS[:-1] == ('FL', 'FW', 'FWd', 'FBmax', 'BW', 'BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH', 'HW', 'AL')
    r = sref.measure_scan(V, F, 'L')
    assert r['sizes']['W50'] == pytest.approx(m['W50'], abs=1e-9)


def _b4(w=80.0, ih=60.0, flags=(), ih_bounds=False):
    return dict(direct=dict(qc=dict(flags=list(flags)), sections=dict(IG=dict(W=w)), heel_width=dict(estimate=60.0),
                            heights=dict(IH=dict(estimate=None if ih_bounds else ih, bounds_only=ih_bounds), H_D=dict(estimate=55.0), BH=dict(estimate=40.0))))


REF = dict(mean=dict(W50=80.0, IH=61.0, BG=250.0, BH=41.0, TH=25.0, HW=61.0, IG=255.0, IG_GB=252.0, H_D=56.0), sd=dict(W50=0.2, IH=1.0), sigma_open=dict(BG=2.8))


def test_lines_sources_and_sigma():
    v = xi.item_values(dict(b4=_b4(w=81.5, ih=57.5), mvp_sizes=dict(W50=84.0, IH=60.0, BG=245.0, BH=40.0, TH=24.0, HW=63.0, IG=250.0, IG_GB=249.0),
                            girth_estimates=dict(BG=dict(value=253.5), IG_GB=dict(value=254.0))))
    j = xi.judge_group(v, REF)
    assert j['W50']['line_mm'] == pytest.approx(1.6) and j['W50']['passed']               # 1.5 <= min(2, 2 % of 80)
    assert j['W50']['sources']['mvp']['error'] == pytest.approx(4.0)                         # parallel column only
    assert j['W50']['sigma_ref'] == pytest.approx(0.58)                                      # SD 0.2 below the floor
    assert j['IH']['passed'] and not j['IH']['extra']['2mm_target']                          # -3.5: within 4, not within 2
    assert j['IH']['sigma_ref'] == pytest.approx(1.0)
    assert j['BG']['sources']['ghat']['error'] == pytest.approx(3.5) and j['BG']['passed']
    assert j['BG']['sigma_ref'] == pytest.approx(math.hypot(0.73, 2.8))
    assert j['HW']['status'] == 'report_only' and j['HW']['sources']['b4']['error'] == pytest.approx(-1.0)


def test_failed_groups_count_as_not_passed():
    rows = [dict(group='a', items=xi.judge_group(xi.item_values(dict(b4=_b4(flags=['mask_anomaly']), mvp_sizes=None, girth_estimates=None)), REF)),
            dict(group='b', items=xi.judge_group(xi.item_values(dict(b4=_b4(ih_bounds=True), mvp_sizes=dict(IH=61.0), girth_estimates=dict(BG=dict(value=250.0)))), REF)),
            dict(group='c', items=xi.judge_group(xi.item_values(dict(b4=_b4(), mvp_sizes=None, girth_estimates=None)), dict(mean={})))]
    a, b = rows[0]['items'], rows[1]['items']
    assert a['W50']['status'] == 'failed' and a['W50']['reason'] == 'b4:mask_anomaly' and a['BG']['reason'] == 'ghat:missing'
    assert b['IH']['status'] == 'failed' and b['IH']['reason'] == 'b4:IH_bounds_only'      # the MVP value does not stand in for the main source
    assert rows[2]['items']['W50']['status'] == 'no_reference'
    s = xi.summarize(rows)
    assert s['W50']['n'] == 2 and s['W50']['passed'] == 1 and s['W50']['failed'] == {'b4:mask_anomaly': 1}
    assert s['IH']['passed'] == 0 and s['BG']['passed'] == 1


def test_wilson():
    lo, hi = xi.wilson(11, 13)
    assert lo == pytest.approx(0.576, abs=0.002) and hi == pytest.approx(0.957, abs=0.002)
    assert xi.wilson(13, 13)[1] == 1.0 and xi.wilson(0, 0) == (None, None)


def test_command_line(tmp_path, foot):
    V, F, m = foot
    (tmp_path / 'b4.json').write_text(json.dumps(_b4(w=m['W50'] + 1.0, ih=m['IH'] - 1.0)))
    ref = dict(mean={k: m[k] for k in ('W50', 'IH', 'BG', 'BH', 'TH', 'HW', 'IG', 'IG_GB')}, sd={})
    pairs = dict(groups=[dict(group='g1', b4='b4.json', mvp_sizes={k: m[k] for k in ('W50', 'IH', 'BG')}, girth_estimates=dict(BG=dict(value=m['BG'] + 5.0)), reference=ref)])
    (tmp_path / 'pairs.json').write_text(json.dumps(pairs))
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'acceptance_extra_items.py'), '--pairs', str(tmp_path / 'pairs.json'), '--out', str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    d = json.loads((out / 'extra_items.json').read_text())
    assert d['summary']['W50']['passed'] == 1 and d['summary']['IH']['passed'] == 1 and d['summary']['BG']['passed'] == 0
    assert d['summary']['BG']['extra']['7mm_one_type_unverified'] == 1
    assert '| W50 | b4 |' in (out / 'extra_items.md').read_text()
    assert np.isfinite(d['groups'][0]['items']['W50']['sigma_ref'])
