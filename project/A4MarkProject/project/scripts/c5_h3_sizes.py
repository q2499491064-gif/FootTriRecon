"""FL / FW (spec v2.4) of the H3 sampling-seed-1 meshes against the official seed-10 meshes (c5_locked_final_meshes), per group.

    python scripts/c5_h3_sizes.py --data <FootTriRecon-data> --out <dir> [--public-report <file.md>]

Reads `derived/c5/h3/c5_locked_sampling1_final_meshes.zip` and `derived/c5/sizes/c5_sizes.json` (locked rows, made by c5_sizes.py); per-group numbers
go to `<out>/c5_h3_sizes.md` / `.json` (private), the pooled numbers to the public report.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_sizes import QUANTITIES, foot_id, measure_archive  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--public-report', default=None)
    a = ap.parse_args()
    c5 = os.path.join(a.data, 'derived', 'c5')
    ref = {r['group']: r for r in json.load(open(os.path.join(c5, 'sizes', 'c5_sizes.json'))) if r['source'] == 'locked'}
    runs = [dict(group=g, footedness=r['footedness']) for g, r in sorted(ref.items())]
    with tempfile.TemporaryDirectory() as tmp:
        new = measure_archive(os.path.join(c5, 'h3', 'c5_locked_sampling1_final_meshes.zip'), 'c5_locked_sampling1', runs, tmp)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for g in sorted(ref):
        if g not in new:
            continue
        rows.append(dict(group=g, footedness=ref[g]['footedness'], c5_flags=ref[g]['c5_flags'], seed10={q: ref[g]['sizes'][q] for q in QUANTITIES},
                         seed1={q: new[g][q] for q in QUANTITIES}, spec_flags_seed1=new[g]['spec_flags']))
    json.dump(rows, open(os.path.join(a.out, 'c5_h3_sizes.json'), 'w'), indent=1)
    L = ['# C5 H3: spec-v2.4 sizes of the sampling-seed-1 meshes against the official seed-10 meshes (mm)', '',
         '| group | FL seed 10 | FL seed 1 | FL diff | FW seed 10 | FW seed 1 | FW diff |', '|---|---:|---:|---:|---:|---:|---:|']
    d = {q: np.array([r['seed1'][q] - r['seed10'][q] for r in rows]) for q in ('FL', 'FW', 'BG', 'IG_GB', 'IH', 'HPH')}
    for r in rows:
        L.append(f"| {r['group']} | {r['seed10']['FL']:.1f} | {r['seed1']['FL']:.1f} | {r['seed1']['FL'] - r['seed10']['FL']:+.1f} | "
                 f"{r['seed10']['FW']:.1f} | {r['seed1']['FW']:.1f} | {r['seed1']['FW'] - r['seed10']['FW']:+.1f} |")
    pooled = ['', '## Pooled (12 groups)', '', '| quantity | mean diff | sd of diff | RMS | median abs | max abs | groups with |diff| >= 3 mm |', '|---|---:|---:|---:|---:|---:|---:|']
    for q, x in d.items():
        x = x[np.isfinite(x)]
        pooled.append(f"| {q} | {x.mean():+.2f} | {x.std(ddof=1):.2f} | {np.sqrt((x ** 2).mean()):.2f} | {np.median(np.abs(x)):.2f} | {np.abs(x).max():.2f} | {int((np.abs(x) >= 3).sum())} |")
    # per foot: seed spread of the two seeds
    feet = {}
    for r in rows:
        feet.setdefault(foot_id(r['group']), []).append(r)
    sd = {q: float(np.sqrt(np.mean([(r['seed1'][q] - r['seed10'][q]) ** 2 / 2.0 for r in rows]))) for q in ('FL', 'FW')}
    pooled += ['', f"Seed SD of one group (two seeds: RMS of diff / sqrt 2): FL {sd['FL']:.2f} mm, FW {sd['FW']:.2f} mm.",
               'For comparison the same-foot SD between different captures of the FIND chain is FL 4.7 / FW 3.0 mm (C5_尺寸与组内重复性.md): the seed instability alone '
               f"is {sd['FL'] ** 2 / 4.73 ** 2 * 100:.0f} % (FL) and {sd['FW'] ** 2 / 3.00 ** 2 * 100:.0f} % (FW) of that variance (the capture-to-capture spread contains the seed instability)."]
    open(os.path.join(a.out, 'c5_h3_sizes.md'), 'w', encoding='utf-8').write('\n'.join(L + pooled) + '\n')
    if a.public_report:
        open(a.public_report, 'w', encoding='utf-8').write('\n'.join(['# C5 H3: spec-v2.4 sizes, seed 1 minus seed 10 (pooled)'] + pooled) + '\n')
    print('\n'.join(L + pooled))


if __name__ == '__main__':
    main()
