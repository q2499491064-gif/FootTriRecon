"""FL / FW (spec v2.4) of the H2 meshes (FIND refit with a contour term against the SAM masks) against the original final meshes of the same runs.

    python scripts/c5_h2_sizes.py --data <FootTriRecon-data> --out <dir> [--public-report <file.md>]

Reads `derived/c5/h2/meshes_h2_{heel,foot}.zip`, `derived/c5/sizes/c5_sizes.json` (the original `locked` rows, made by c5_sizes.py) and the B4 SAM result
`derived/c5/b4/sam/direct_measurements.json` (raw estimates, for the offset against the direct measurement).  Per-group numbers go to `<out>/c5_h2_sizes.md` / `.json`
(private), the pooled numbers (offset against the original, same-foot SD, offset against B4) to the public report.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_sizes import QUANTITIES, foot_id, measure_archive, stats  # noqa: E402

VARIANTS = (('heel', 'meshes_h2_heel.zip', 'c5_h2_heel'), ('foot', 'meshes_h2_foot.zip', 'c5_h2_foot'))
QS = ('FL', 'FW')


def pooled_sd(values_by_group):
    """Dof-weighted pooled within-foot sd and the largest range of a foot; values_by_group: {group: value}."""
    feet = {}
    for g, v in values_by_group.items():
        feet.setdefault(foot_id(g), []).append(v)
    per = {f: stats(v) for f, v in feet.items() if len(v) >= 2}
    dof = sum(s['n'] - 1 for s in per.values())
    sd = float(np.sqrt(sum((s['n'] - 1) * s['sd'] ** 2 for s in per.values()) / dof)) if dof else float('nan')
    return sd, dof, (max(s['range'] for s in per.values()) if per else float('nan'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--public-report', default=None)
    a = ap.parse_args()
    c5 = os.path.join(a.data, 'derived', 'c5')
    ref = {r['group']: r for r in json.load(open(os.path.join(c5, 'sizes', 'c5_sizes.json'))) if r['source'] == 'locked'}
    b4 = json.load(open(os.path.join(c5, 'b4', 'sam', 'direct_measurements.json')))
    runs = [dict(group=g, footedness=r['footedness']) for g, r in sorted(ref.items())]
    sizes = {'original': {g: ref[g]['sizes'] for g in ref}}
    with tempfile.TemporaryDirectory() as tmp:
        for name, zname, folder in VARIANTS:
            sizes[name] = measure_archive(os.path.join(c5, 'h2', zname), folder, runs, tmp)
    groups = sorted(ref)
    names = ['original'] + [v[0] for v in VARIANTS]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for g in groups:
        d = b4[g]['direct']
        rows.append(dict(group=g, footedness=ref[g]['footedness'], c5_flags=ref[g]['c5_flags'],
                         sizes={n: {q: sizes[n][g][q] for q in QUANTITIES} for n in names if g in sizes[n]},
                         b4={q: dict(value=d[q]['raw_estimate'], bounds_only=bool(d[q]['bounds_only'])) for q in QS},
                         spec_flags={n: (ref[g]['spec_flags'] if n == 'original' else sizes[n][g]['spec_flags']) for n in names if g in sizes[n]}))
    json.dump(rows, open(os.path.join(a.out, 'c5_h2_sizes.json'), 'w'), indent=1)

    L = ['# C5 H2: spec-v2.4 sizes of the contour-term meshes against the original final meshes (mm)', '',
         '| group | FL orig | FL heel | FL foot | FW orig | FW heel | FW foot | FL B4 | FW B4 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        s = r['sizes']
        L.append(f"| {r['group']} | " + ' | '.join(f"{s[n]['FL']:.1f}" for n in names) + ' | ' + ' | '.join(f"{s[n]['FW']:.1f}" for n in names) + ' | '
                 + ' | '.join(f"{r['b4'][q]['value']:.1f}{'*' if r['b4'][q]['bounds_only'] else ''}" for q in QS) + ' |')
    L += ['', '(* = B4 gave only bounds for this quantity)']

    P = []
    # 1. offset of each variant against the original, same group
    P += ['## Variant minus original, same group (12 groups; mm)', '',
          '| variant | quantity | mean | sd | RMS | median abs | max abs |', '|---|---|---:|---:|---:|---:|---:|']
    for n in names[1:]:
        for q in QUANTITIES:
            x = np.array([r['sizes'][n][q] - r['sizes']['original'][q] for r in rows], float)
            x = x[np.isfinite(x)]
            P.append(f"| {n} | {q} | {x.mean():+.2f} | {x.std(ddof=1):.2f} | {np.sqrt((x ** 2).mean()):.2f} | {np.median(np.abs(x)):.2f} | {np.abs(x).max():.2f} |")
    # 2. same-foot SD
    conv = [r['group'] for r in rows if 'optimizer_not_converged' not in r['c5_flags']]
    matched = [r['group'] for r in rows if 'optimizer_not_converged' not in r['c5_flags'] and not r['b4']['FL']['bounds_only'] and not r['b4']['FW']['bounds_only']]
    scopes = (('all 12 groups', groups), ('converged original runs', conv), (f'the {len(matched)} groups where B4 FL and FW are usable and the original run converged', matched))
    P += ['', '## Pooled same-foot sd (largest range of a foot), by scope (mm)', '', '| scope | method | FL | FW |', '|---|---|---|---|']
    for label, gs in scopes:
        by = {g: r for g, r in ((r['group'], r) for r in rows) if g in gs}
        for n in names:
            cells = []
            for q in QS:
                sd, dof, rng = pooled_sd({g: by[g]['sizes'][n][q] for g in by})
                cells.append(f'{sd:.2f} / {rng:.1f} (dof {dof})')
            P.append(f'| {label} | FIND {n} | ' + ' | '.join(cells) + ' |')
        if label.startswith('the '):
            cells = []
            for q in QS:
                sd, dof, rng = pooled_sd({g: by[g]['b4'][q]['value'] for g in by})
                cells.append(f'{sd:.2f} / {rng:.1f} (dof {dof})')
            P.append(f'| {label} | B4, SAM masks | ' + ' | '.join(cells) + ' |')
    # 3. offset against B4
    P += ['', '## B4 minus FIND variant, same group (B4 quantity usable; mm; positive = B4 larger)', '',
          '| variant | quantity | n | mean | sd | RMS | max abs |', '|---|---|---:|---:|---:|---:|---:|']
    for n in names:
        for q in QS:
            x = np.array([r['b4'][q]['value'] - r['sizes'][n][q] for r in rows if not r['b4'][q]['bounds_only']], float)
            P.append(f"| {n} | {q} | {len(x)} | {x.mean():+.2f} | {x.std(ddof=1):.2f} | {np.sqrt((x ** 2).mean()):.2f} | {np.abs(x).max():.2f} |")
    open(os.path.join(a.out, 'c5_h2_sizes.md'), 'w', encoding='utf-8').write('\n'.join(L + [''] + P) + '\n')
    if a.public_report:
        open(a.public_report, 'w', encoding='utf-8').write('\n'.join(['# C5 H2: spec-v2.4 sizes of the contour-term meshes (pooled)', ''] + P) + '\n')
    print('\n'.join(L + [''] + P))


if __name__ == '__main__':
    main()
