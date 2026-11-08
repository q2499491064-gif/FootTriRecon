"""Coverage of the girth method v2 sigma on photo groups with scan truth (local only): does the scan girth fall within G_hat +- k sigma_G?  Only aggregates are printed and written.

    python scripts/wp1/girth_sigma_coverage.py --targets <mvp_girth_targets json> [--targets ...] --truth <json> --out <md> [--center robust|raw|G_hat] [--sigma measurement/girth_sigma_v2.json]

  targets   files of `b4_export_girth_targets.py` for photo groups (both centres in every plane: `G_hat_robust_w` = girth method v2, `G_hat_raw_w` = v1)
  truth     {group key: {"BG": mm, "IG_GB": mm}} from the scans (the girths of the same planes as the evaluation of the photo groups); a key may carry the prefix of the targets file or not
  sigma     sigma_reg, k68, k95 from the sigma file of girth method v2, in two conventions (both reported, the contract one first):
              contract  std of the `girth_estimates` block that part 2 reads (`measurement.girth_estimate.plane_terms`, bias_mode sigma): sqrt(sigma_reg^2 + b^2) with b of
                        `measurement/girth_estimate_table.json` (`b_mv_mm`: BG 0.1, IG_GB 2.7 mm) - BG 7.05, IG_GB 11.34
              targets   sigma_G of the targets file header: sqrt(sigma_reg^2 + b_MV^2) with b_MV of `mvp_girth_offline_eval` (BG 0.1, IG_GB 0) - BG 7.05, IG_GB 11.02
Per plane and convention: n, bias and RMS of truth - G_hat, RMS of z = (truth - G_hat) / sigma, and the share inside +- 1 sigma, +- k68 sigma (kappa, the contract interval, nominal 68 %) and
+- k95 sigma (nominal 95 %), each with its Wilson 95 % interval.  Planes without G_hat or without truth are counted, not used.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from measurement.girth_estimate import plane_terms  # noqa: E402
from mvp_girth_offline_eval import B_MV, PLANES  # noqa: E402

CENTRE = {'robust': 'G_hat_robust_w', 'raw': 'G_hat_raw_w', 'G_hat': 'G_hat'}
SIGMA_V2 = os.path.join(ROOT, 'measurement', 'girth_sigma_v2.json')
TABLE = os.path.join(ROOT, 'measurement', 'girth_estimate_table.json')
CONVENTIONS = ('contract', 'targets')


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sigma_of(path, table_path=TABLE):
    """{convention: {plane: sigma, k68, k95}}: the contract std (girth_estimates block) and the sigma_G of the targets file header."""
    with open(path, encoding='utf-8') as fh:
        doc = json.load(fh)
    with open(table_path, encoding='utf-8') as fh:
        table = json.load(fh)
    return dict(contract={n: dict(sigma=plane_terms(n, v['sigma_reg'], table)[0], k68=v['k68'], k95=v['k95']) for n, v in doc['planes'].items()},
                targets={n: dict(sigma=math.hypot(v['sigma_reg'], B_MV[n]), k68=v['k68'], k95=v['k95']) for n, v in doc['planes'].items()})


def truth_of(truth, key):
    if key in truth:
        return truth[key]
    for k, v in truth.items():
        if key.endswith('/' + k):
            return v
    return None


def residuals(targets, truth, centre='robust'):
    out = {}
    for n in PLANES:
        r, missing = [], dict(no_g_hat=0, no_truth=0)
        for doc in targets:
            for key, c in doc['cases'].items():
                p = c['planes'].get(n) or {}
                g = p.get(CENTRE[centre])
                if g is None:
                    missing['no_g_hat'] += 1
                    continue
                t = (truth_of(truth, key) or {}).get(n)
                if t is None:
                    missing['no_truth'] += 1
                    continue
                r.append(float(t) - float(g))
        out[n] = (np.array(r, float), missing)
    return out


def coverage(targets, truth, sig, centre='robust'):
    """{convention: {plane: entry}} for the conventions of `sig` (see `sigma_of`)."""
    res = residuals(targets, truth, centre)
    out = {}
    for conv, planes in sig.items():
        out[conv] = {}
        for n in PLANES:
            r, missing = res[n]
            s = planes[n]
            e = dict(n=len(r), sigma=s['sigma'], k68=s['k68'], k95=s['k95'], **missing)
            if len(r):
                e.update(bias=float(r.mean()), rms=float(np.sqrt(np.mean(r ** 2))), z_rms=float(np.sqrt(np.mean((r / s['sigma']) ** 2))))
                for name, k in (('in_1sigma', 1.0), ('in_k68', s['k68']), ('in_k95', s['k95'])):
                    m = int(np.sum(np.abs(r) <= k * s['sigma']))
                    e[name] = dict(count=m, share=m / len(r), wilson95=wilson(m, len(r)))
            out[conv][n] = e
    return out


def markdown(cov, centre):
    f = lambda v, fmt='{:+.2f}': '-' if v is None else fmt.format(v)                                  # noqa: E731
    title = dict(contract='contract std (girth_estimates block, read by part 2): sqrt(sigma_reg^2 + b^2), b BG 0.1 / IG_GB 2.7 mm - main convention',
                 targets='sigma_G of the targets file header: sqrt(sigma_reg^2 + b_MV^2), b_MV BG 0.1 / IG_GB 0 mm')
    L = [f'# Girth sigma v2 coverage on photo groups (centre {CENTRE[centre]}; aggregates only)', '']
    for conv, planes in cov.items():
        L += _table(planes, f'## {title[conv]}', f)
    return '\n'.join(L) + '\n'


def _table(cov, head, f):
    L = [head, '',
         '| plane | n | sigma | bias (truth - G_hat) | RMS | z RMS | in +-1 sigma | in +-k68 sigma (nominal 68 %) | in +-k95 sigma (nominal 95 %) | no G_hat / no truth |',
         '|---|---:|---:|---:|---:|---:|---|---|---|---|']
    for n, e in cov.items():
        cells = []
        for name in ('in_1sigma', 'in_k68', 'in_k95'):
            x = e.get(name)
            cells.append('-' if x is None else f"{x['count']}/{e['n']} ({x['share']:.0%}, {f(x['wilson95'][0], '{:.2f}')}-{f(x['wilson95'][1], '{:.2f}')})")
        L.append(f"| {n} | {e['n']} | {e['sigma']:.2f} | {f(e.get('bias'))} | {f(e.get('rms'), '{:.2f}')} | {f(e.get('z_rms'), '{:.2f}')} | " + ' | '.join(cells) +
                 f" | {e['no_g_hat']} / {e['no_truth']} |")
    return L + ['']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--targets', action='append', required=True)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--center', choices=list(CENTRE), default='robust')
    ap.add_argument('--sigma', default=SIGMA_V2)
    a = ap.parse_args(argv)
    targets = []
    for p in a.targets:
        with open(p, encoding='utf-8') as fh:
            targets.append(json.load(fh))
    with open(a.truth, encoding='utf-8') as fh:
        truth = json.load(fh)
    cov = coverage(targets, truth, sigma_of(a.sigma), a.center)
    md = markdown(cov, a.center)
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write(md)
    with open(os.path.splitext(a.out)[0] + '.json', 'w', encoding='utf-8') as fh:
        json.dump(dict(centre=CENTRE[a.center], sigma_file=os.path.basename(a.sigma), conventions=cov), fh, indent=1)
    print(md)
    return cov


if __name__ == '__main__':
    main()
