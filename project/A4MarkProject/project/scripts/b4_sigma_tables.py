"""Sigma components of the B4 direct measurement on the C5 groups for several focal-length uncertainties (median over the groups, mm).

    python scripts/b4_sigma_tables.py "formal (0.22 / 0.41 %)=<run dir>" "0.5 %=<run dir>" "1 %=<run dir>" [--out table.md]

Every run dir is a `b4_run_c5.py` output. Shared = focal length + camera pose + paper height + block scale (the part that a fit made with
the same calibration shares with B4); non-shared = contour + mask threshold (+ the height prior of the widest points for FW). The total of
the Monte Carlo with all noise sources at once is the last column.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='label=dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    L = ['| focal sd | quantity | focal | pose | paper height | block scale | **shared total** | contour | mask | width height prior | **non-shared total** | all noise sources at once |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for spec in a.runs:
        label, d = spec.split('=', 1)
        b = json.load(open(os.path.join(d, 'direct_measurements.json')))
        for q in ('FL', 'FW'):
            cs = [b[g]['direct'][q]['sigma_components'] for g in b]

            def md(grp, name):
                return float(np.nanmedian([c[grp].get(name, np.nan) for c in cs]))
            tot = float(np.nanmedian([b[g]['direct'][q]['sigma_all_components'] for g in b]))
            L.append(f"| {label} | {q} | {md('shared', 'focal'):.2f} | {md('shared', 'pose'):.2f} | {md('shared', 'plane'):.2f} | {md('shared', 'block_scale'):.2f} | **{md('shared', 'rss'):.2f}** | "
                     f"{md('nonshared', 'contour'):.2f} | {md('nonshared', 'mask'):.2f} | {md('nonshared', 'height'):.2f} | **{md('nonshared', 'rss'):.2f}** | {tot:.2f} |")
    text = '\n'.join(L) + '\n'
    print(text)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text)


if __name__ == '__main__':
    main()
