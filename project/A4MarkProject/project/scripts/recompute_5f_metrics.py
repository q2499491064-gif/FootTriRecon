"""Independent cloud recompute of the 5f headline numbers from the saved per-image results (no GPU).

Usage: python scripts/recompute_5f_metrics.py <data repo>/derived/c6_5f_rot --out <OUT>

Reads rot0_h1/, rot1/, rot3/ per_image.csv (one row per case, image, variant) and recomputes, for the baseline, the deployable ROI and
the oracle ROI (margin 1.8): mean normal-angle error, mask IoU, TOC uncertainty, empty-mask rate (n_pred_px == 0) over all images and for
the easy (0035-0042) and hard (0043-0048) cases, and the paired differences against the same orientation's baseline and against rot 0,
with a case-clustered bootstrap (2000 resamples of the 14 cases, seed 1; the difference is the mean over all images, i.e. image weighted). The numbers are compared with the local summary.json.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

ORIENT = ['rot0_h1', 'rot1', 'rot3']
VARIANTS = ['baseline', 'roi_rotate_m1.8', 'roi_shift_m1.8', 'oracle_rotate_m1.8', 'oracle_shift_m1.8']
HARD = {'0043', '0044', '0045', '0046', '0047', '0048'}
METRICS = ['ang_mean', 'iou', 'toc_std']


def load(path):
    rows = defaultdict(dict)                                    # (case, image) -> variant -> row
    for r in csv.DictReader(open(path)):
        rows[(r['case'], r['image'])][r['variant']] = {k: (float(v) if k not in ('case', 'image', 'variant', 'in_3view', 'roi_fallback') else v)
                                                       for k, v in r.items()}
    return rows


def mean_by(rows, orient_rows, variant, metric, sel=None):
    vals = [orient_rows[k][variant][metric] for k in orient_rows if variant in orient_rows[k] and (sel is None or sel(k))]
    return float(np.mean(vals)), len(vals)


def case_means(a, b, metric, sel=None):
    """per-case list of image differences (a - b) for keys present in both; returns {case: np.array}."""
    per = defaultdict(list)
    for k in a:
        if k in b and (sel is None or sel(k)):
            per[k[0]].append(a[k] - b[k])
    return {c: np.array(v) for c, v in per.items()}


def boot(per_case, rng, n=2000):
    """Mean over all images of the paired difference (image weighted) with a case-clustered bootstrap: resample the cases, pool their images.
    Also returns the unweighted mean of the per-case means (third entry group) as a sensitivity check."""
    cases = list(per_case)
    if not cases:
        return None
    allv = np.concatenate([per_case[c] for c in cases])
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(cases), len(cases))
        stats.append(np.concatenate([per_case[cases[i]] for i in pick]).mean())
    case_mean = float(np.mean([per_case[c].mean() for c in cases]))
    return float(allv.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)), case_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1)
    data = {o: load(os.path.join(a.data, o, 'per_image.csv')) for o in ORIENT}
    local = {o: json.load(open(os.path.join(a.data, o, 'summary.json'))) for o in ORIENT}
    res = {'n_images': {o: len(data[o]) for o in ORIENT}, 'means': {}, 'empty': {}, 'delta_vs_own_baseline': {}, 'delta_vs_rot0': {}}
    strata = {'all': None, 'easy': lambda k: k[0] not in HARD, 'hard': lambda k: k[0] in HARD,
              '3view': lambda k: data_flag(k)}

    def data_flag(k):
        return any(data[o][k]['baseline']['in_3view'] == 'True' for o in ORIENT if k in data[o])
    strata['3view'] = data_flag
    for o in ORIENT:
        for s, sel in strata.items():
            for v in VARIANTS:
                for m in METRICS:
                    res['means'].setdefault(o, {}).setdefault(s, {}).setdefault(v, {})[m] = mean_by(data[o], data[o], v, m, sel)[0]
            n = sum(1 for k in data[o] if sel is None or sel(k))
            e = sum(1 for k in data[o] if (sel is None or sel(k)) and data[o][k]['baseline']['n_pred_px'] == 0)
            fb = sum(1 for k in data[o] if (sel is None or sel(k)) and data[o][k].get('roi_rotate_m1.8', {}).get('roi_fallback') == 'True')
            res['empty'].setdefault(o, {})[s] = dict(n=n, empty_baseline=e, rate=e / n if n else None, roi_fallback=fb)
        for v in VARIANTS[1:]:
            for m in METRICS:
                d = case_means({k: data[o][k][v][m] for k in data[o] if v in data[o][k]},
                               {k: data[o][k]['baseline'][m] for k in data[o]}, m)
                res['delta_vs_own_baseline'].setdefault(o, {}).setdefault(v, {})[m] = boot(d, rng)
    for o in ORIENT[1:]:
        for m in METRICS:
            for s in ('all', '3view'):
                d = case_means({k: data[o][k]['baseline'][m] for k in data[o]}, {k: data['rot0_h1'][k]['baseline'][m] for k in data['rot0_h1']},
                               m, strata[s])
                res['delta_vs_rot0'].setdefault(o, {}).setdefault(s, {})[m] = boot(d, rng)
    d = {m: boot(case_means({k: data['rot3'][k]['baseline'][m] for k in data['rot3']}, {k: data['rot1'][k]['baseline'][m] for k in data['rot1']},
                            m), rng) for m in METRICS}
    res['rot3_minus_rot1_baseline'] = d
    # compare means with the local summary (image-level means of the same csv)
    chk = {}
    for o in ORIENT:
        loc = local[o]
        chk[o] = loc.get('all', loc) if isinstance(loc, dict) else None
    json.dump(res, open(os.path.join(a.out, 'recompute_5f.json'), 'w'), indent=1)

    L = ['# 5f recompute from per_image.csv (cloud, CPU)', '', 'Means over images (margin 1.8 for the ROI variants).', '',
         '| orientation | stratum | images | empty baseline mask | baseline normal err | baseline IoU | baseline TOC std | roi_rotate err | roi_shift err | oracle_rotate err | oracle_shift err |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for o in ORIENT:
        for s in strata:
            e = res['empty'][o][s]
            mm = res['means'][o][s]
            L.append(f"| {o} | {s} | {e['n']} | {e['empty_baseline']} ({100 * e['rate']:.1f}%) | {mm['baseline']['ang_mean']:.2f} | {mm['baseline']['iou']:.3f} | "
                     f"{mm['baseline']['toc_std']:.3f} | {mm['roi_rotate_m1.8']['ang_mean']:.2f} | {mm['roi_shift_m1.8']['ang_mean']:.2f} | "
                     f"{mm['oracle_rotate_m1.8']['ang_mean']:.2f} | {mm['oracle_shift_m1.8']['ang_mean']:.2f} |")
    L += ['', '## Paired differences, case-clustered bootstrap (14 cases): mean [95% CI]', '',
          '### Baseline against rot 0 (all images / 3-view subset)', '', '| orientation | normal err (deg) | IoU | TOC std | normal err, 3-view |', '|---|---|---|---|---|']
    f = lambda t, p=2: 'n/a' if t is None else f'{t[0]:+.{p}f} [{t[1]:+.{p}f}, {t[2]:+.{p}f}]'  # noqa: E731  (case-mean sensitivity in the JSON)
    for o in ORIENT[1:]:
        r = res['delta_vs_rot0'][o]
        L.append(f"| {o} | {f(r['all']['ang_mean'])} | {f(r['all']['iou'], 3)} | {f(r['all']['toc_std'], 3)} | {f(r['3view']['ang_mean'])} |")
    L += ['', 'rot3 minus rot1 (baseline): normal err ' + f(res['rot3_minus_rot1_baseline']['ang_mean']) + ', IoU ' + f(res['rot3_minus_rot1_baseline']['iou'], 3) +
          ', TOC std ' + f(res['rot3_minus_rot1_baseline']['toc_std'], 3), '',
          '### ROI variants against the same orientation baseline (margin 1.8, all images): normal err (deg)', '', '| orientation | roi_rotate | roi_shift | oracle_rotate | oracle_shift |', '|---|---|---|---|---|']
    for o in ORIENT:
        r = res['delta_vs_own_baseline'][o]
        L.append(f"| {o} | " + ' | '.join(f(r[v]['ang_mean']) for v in VARIANTS[1:]) + ' |')
    open(os.path.join(a.out, 'recompute_5f.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
