"""Coverage of the girth v2 sigma (scripts/wp1/girth_sigma_coverage.py): residuals truth - G_hat counted inside +- 1 / k68 / k95 sigma, keys with or without the targets prefix, missing planes counted;
the contract std (BG 7.05, IG_GB 11.34) and the targets-header sigma_G (IG_GB 11.02) side by side."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'wp1'))

import girth_sigma_coverage as C  # noqa: E402


def test_coverage_counts_and_keys(tmp_path):
    sig = C.sigma_of(C.SIGMA_V2)
    assert abs(sig['contract']['BG']['sigma'] - 7.05) < 0.01 and abs(sig['contract']['IG_GB']['sigma'] - 11.34) < 0.01 and abs(sig['targets']['IG_GB']['sigma'] - 11.02) < 0.01
    s = sig['contract']['BG']['sigma']
    res = [0.0, 0.5 * s, -0.9 * s, 1.5 * s, -3.0 * s]                                            # truth - G_hat
    cases = {f'p1/g{k}': dict(planes=dict(BG=dict(G_hat_robust_w=250.0, G_hat_raw_w=250.0, G_hat=250.0), IG_GB=dict(G_hat=None, dropped='no_b4_section'))) for k in range(5)}
    cases['p1/gx'] = dict(planes=dict(BG=dict(G_hat_robust_w=250.0), IG_GB=dict(G_hat_robust_w=240.0)))
    truth = {('g%d' % k if k % 2 else 'p1/g%d' % k): dict(BG=250.0 + r, IG_GB=240.0) for k, r in enumerate(res)}
    (tmp_path / 't.json').write_text(json.dumps(dict(cases=cases)))
    (tmp_path / 'truth.json').write_text(json.dumps(truth))
    cov = C.main(['--targets', str(tmp_path / 't.json'), '--truth', str(tmp_path / 'truth.json'), '--out', str(tmp_path / 'cov.md')])
    assert list(cov) == ['contract', 'targets']
    bg = cov['contract']['BG']
    assert bg['n'] == 5 and bg['no_truth'] == 1 and bg['in_1sigma']['count'] == 3
    assert bg['in_k95']['count'] == sum(abs(r) <= sig['contract']['BG']['k95'] * s for r in res)
    assert abs(bg['bias'] - sum(res) / 5) < 1e-9 and abs(bg['z_rms'] - math.sqrt(sum((r / s) ** 2 for r in res) / 5)) < 1e-9
    assert cov['contract']['IG_GB']['n'] == 0 and cov['contract']['IG_GB']['no_g_hat'] == 5 and cov['contract']['IG_GB']['no_truth'] == 1
    assert (tmp_path / 'cov.json').exists() and (tmp_path / 'cov.md').read_text(encoding='utf-8').count('| BG | 5 |') == 2
