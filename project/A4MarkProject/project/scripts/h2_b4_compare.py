"""Side by side on the Foot3D 3-view cases: the fits (current chain, H2 variants; spec v2.4 sizes in the scene convention) and B4 alone.

Inputs: `p0_girth_grounding_cases.json` of p0_girth_grounding.py (fit and scan sizes with the specification v2.4 measurement) and the records of
b4_eval_foot3d.py (`<case>_sam.json`, SAM masks, not refined; raw estimate, truth = spec v2.4 size of the scan).  Metrics per source: number of
cases with |FL error| <= 2 mm and |FW error| <= 2 mm (both), median and MAE of the signed errors of FL and FW.  0042 (the FOCUS mask of one view lies
beside the foot, `mask_anomaly` of B4) is left out of the first block.

    python scripts/h2_b4_compare.py --p0 <p0_girth_grounding_cases.json> --b4 <b4_eval_foot3d dir> --out <file.md>
"""
import argparse
import json
import os

import numpy as np

ORDER = ['focus_o_three', 'multistart_selected', 'found_three', 'h2_focus_o', 'h2_control', 'h2_heel', 'h2_foot']
LABEL = {'focus_o_three': 'FOCUS-O 3 views (C2)', 'multistart_selected': 'FOCUS-O multistart selected (C9)', 'found_three': 'FOUND 3 views (C2)',
         'h2_focus_o': 'H2 base: multistart FOCUS-O fit', 'h2_control': 'H2 control (TOC-only refit)', 'h2_heel': 'H2 heel contour term', 'h2_foot': 'H2 whole-foot contour term'}


def row(label, e, total):
    """e: list of (FL error, FW error) of the cases with a usable estimate (None where one of the two is missing); total: cases of the block."""
    both = [x for x in e if x[0] is not None and x[1] is not None]
    fl, fw = [x[0] for x in e if x[0] is not None], [x[1] for x in e if x[1] is not None]
    n_both = sum(1 for x in both if abs(x[0]) <= 2 and abs(x[1]) <= 2)
    n_fl, n_fw = sum(1 for x in fl if abs(x) <= 2), sum(1 for x in fw if abs(x) <= 2)
    med = lambda v: f'{np.median(v):+.1f} / {np.abs(v).mean():.1f}' if v else '-'                 # noqa: E731
    return (f'| {label} | {len(fl)} / {len(fw)} | {n_both} / {total} | {n_fl} / {total} | {n_fw} / {total} | {med(fl)} | {med(fw)} |')


def b4_errors(r, drop_anomaly=True, bias=None):
    d = r['direct']
    out = []
    for q in ('FL', 'FW'):
        usable = not d[q]['bounds_only'] and d[q]['raw_estimate'] is not None and np.isfinite(d[q]['raw_estimate']) and not (drop_anomaly and 'mask_anomaly' in d['qc']['flags'])
        out.append(d[q]['raw_estimate'] - r['truth'][q] - (bias[q] if bias else 0.0) if usable else None)
    return tuple(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p0', required=True)
    ap.add_argument('--b4', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cases = {r['case']: r for r in json.load(open(a.p0))}
    b4 = {}
    for c in cases:
        f = os.path.join(a.b4, f'{c}_sam.json')
        if os.path.exists(f):
            r = json.load(open(f))
            if 'error' not in r:
                b4[c] = r
    L = []
    check = [abs(b4[c]['truth']['FL'] - cases[c]['truth']['scene']['FL']) for c in b4] + [abs(b4[c]['truth']['FW'] - cases[c]['truth']['scene']['FW']) for c in b4]
    L.append(f'Truth consistency: the scan sizes of the two pipelines differ by at most {max(check):.3f} mm over {len(b4)} cases.\n')
    for title, drop in (('13 cases (all but 0042)', {'0042'}), ('14 cases', set())):
        total = len([c for c in cases if c not in drop])
        L += [f'### {title}', '', '| source | n with estimate (FL / FW) | FL and FW both <= 2 mm | FL <= 2 | FW <= 2 | FL error median / MAE (mm) | FW error median / MAE (mm) |', '|---|---|---|---:|---:|---|---|']
        for n in ORDER:
            e = [(cases[c]['fits'][n]['scene']['FL'] - cases[c]['truth']['scene']['FL'], cases[c]['fits'][n]['scene']['FW'] - cases[c]['truth']['scene']['FW'])
                 for c in cases if c not in drop and n in cases[c]['fits'] and 'error' not in cases[c]['fits'][n]]
            if e:
                L.append(row(LABEL[n], e, total))
        used = [c for c in b4 if c not in drop]
        e_b4 = [b4_errors(b4[c]) for c in used]
        L.append(row('B4 alone (SAM, raw; bounds_only / mask_anomaly count as no estimate)', e_b4, total))
        # the same with the mean error of the other usable cases removed (leave one case out): what a bias calibration on Foot3D would give
        loo = []
        for c in used:
            others = [b4_errors(b4[k]) for k in used if k != c]
            bias = {q: float(np.mean([x[i] for x in others if x[i] is not None])) for i, q in enumerate(('FL', 'FW'))}
            loo.append(b4_errors(b4[c], bias=bias))
        L.append(row('B4 alone, mean error removed (leave one case out; dev calibration)', loo, total))
        L.append('')
    open(a.out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
