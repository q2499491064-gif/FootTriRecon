"""C5, before and after the signed-distance remap: the same B4 runs with `--sd-mode legacy` (the stored v1 records) and `--sd-mode remap`, three edge-bias settings (none, scalar b, ends only b_end).

    python scripts/sd_remap_c5_compare.py --legacy base=<dir> scalar=<dir> ends=<dir> --remap base=<dir> scalar=<dir> ends=<dir> --out <json> [--md <md>]

Each folder holds the per-group records of `b4_run_c5.py` (`<person>__<foot>__<group>.json`).  Reported, per setting and mode, over the groups that have a point estimate (bounds-only groups out):
  * displacement of FL, FW against the same mode's run without edge bias, and the share of the nominal shift that arrives (scalar b: 2 b of FW; ends: 2 |b_end| of FL),
  * the point estimate without edge bias, bit for bit between the modes,
  * the Monte-Carlo sd of FL, FW (the mask term enters through the hull margin of each draw) and the hull bounds FL_upper / FW_upper (the 2 sigma_px dilation of the hull),
  * the within-foot sd (pooled over the feet of C5), the view-support shares of the quality check and the flag sets.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(folder):
    out = {}
    for f in sorted(Path(folder).glob('*.json')):
        if f.name == 'direct_measurements.json':
            continue
        d = json.loads(f.read_text())
        out[d['group']] = d
    return out


def feet(groups):
    """C5 feet: person / left or right."""
    return {g: '/'.join(g.split('/')[:2]) for g in groups}


def pooled_sd(values, foot_of):
    ss, dof = 0.0, 0
    for foot in sorted(set(foot_of.values())):
        x = np.array([values[g] for g in values if foot_of[g] == foot])
        if len(x) > 1:
            ss += float(((x - x.mean()) ** 2).sum())
            dof += len(x) - 1
    return float(np.sqrt(ss / dof)) if dof else float('nan'), dof


def table(legacy, remap, b_mm, b_end_mm):
    groups = sorted(set(legacy['base']) & set(remap['base']))
    usable = [g for g in groups if all(not m[s][g]['direct'][q]['bounds_only'] for m in (legacy, remap) for s in ('base', 'scalar', 'ends') for q in ('FL', 'FW'))]
    foot_of = feet(usable)
    rec = dict(groups=usable, bounds_only=[g for g in groups if g not in usable], nominal=dict(scalar_FW_mm=-2 * b_mm, scalar_FL_mm=-2 * b_mm, ends_FL_mm=-2 * b_end_mm, ends_FW_mm=0.0))
    for mode, runs in (('legacy', legacy), ('remap', remap)):
        m = {}
        for s in ('base', 'scalar', 'ends'):
            for q in ('FL', 'FW'):
                est = np.array([runs[s][g]['direct'][q]['raw_estimate'] for g in usable])
                base = np.array([runs['base'][g]['direct'][q]['raw_estimate'] for g in usable])
                sig = np.array([runs[s][g]['direct'][q]['sigma_mc'] for g in usable])
                up = np.array([runs[s][g]['direct'][q]['hull_upper'] for g in usable])
                upper = np.array([runs[s][g]['direct'][q]['upper'] for g in usable])
                d = est - base
                m[f'{s}/{q}'] = dict(mean_estimate=float(est.mean()), shift_vs_base_mean=float(d.mean()), shift_vs_base_se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'),
                                     shift_vs_base_min=float(d.min()), shift_vs_base_max=float(d.max()),
                                     sigma_mc_mean=float(sig.mean()), hull_upper_mean=float(up.mean()), interval_upper_mean=float(upper.mean()),
                                     within_foot_sd=pooled_sd(dict(zip(usable, est)), foot_of)[0], within_foot_dof=pooled_sd(dict(zip(usable, est)), foot_of)[1])
        rec[mode] = m
    # remap against legacy, group by group
    cmp_ = {}
    for s in ('base', 'scalar', 'ends'):
        for q in ('FL', 'FW'):
            a = np.array([legacy[s][g]['direct'][q] ['raw_estimate'] for g in usable])
            b = np.array([remap[s][g]['direct'][q]['raw_estimate'] for g in usable])
            sa = np.array([legacy[s][g]['direct'][q]['sigma_mc'] for g in usable])
            sb = np.array([remap[s][g]['direct'][q]['sigma_mc'] for g in usable])
            ua = np.array([legacy[s][g]['direct'][q]['hull_upper'] for g in usable])
            ub = np.array([remap[s][g]['direct'][q]['hull_upper'] for g in usable])
            cmp_[f'{s}/{q}'] = dict(estimate_identical=bool(np.array_equal(a, b)), estimate_diff_mean=float((b - a).mean()), estimate_diff_min=float((b - a).min()), estimate_diff_max=float((b - a).max()),
                                    sigma_ratio_mean=float((sb / sa).mean()), sigma_ratio_min=float((sb / sa).min()), sigma_ratio_max=float((sb / sa).max()),
                                    hull_upper_diff_mean=float((ub - ua).mean()), hull_upper_diff_min=float((ub - ua).min()), hull_upper_diff_max=float((ub - ua).max()))
    rec['remap_minus_legacy'] = cmp_
    unsup = {}
    for s in ('base', 'ends'):
        for v in ('top', 'medial', 'lateral'):
            a = np.array([legacy[s][g]['direct']['qc']['view_unsupported'][v] for g in usable], float)
            b = np.array([remap[s][g]['direct']['qc']['view_unsupported'][v] for g in usable], float)
            unsup[f'{s}/{v}'] = dict(legacy_mean=float(np.nanmean(a)), remap_mean=float(np.nanmean(b)), legacy_max=float(np.nanmax(a)), remap_max=float(np.nanmax(b)))
    rec['view_unsupported'] = unsup
    flags = {}
    for s in ('base', 'scalar', 'ends'):
        changed = [g for g in usable if sorted(legacy[s][g]['direct']['qc']['flags']) != sorted(remap[s][g]['direct']['qc']['flags'])]
        flags[s] = {g: dict(legacy=sorted(legacy[s][g]['direct']['qc']['flags']), remap=sorted(remap[s][g]['direct']['qc']['flags'])) for g in changed}
    rec['flags_changed'] = flags
    return rec


def markdown(rec):
    nom = rec['nominal']
    L = [f"C5 {len(rec['groups'])} groups with a point estimate ({', '.join(rec['bounds_only']) or 'none'} bounds only).  mm.", '']
    L += ['| setting | quantity | nominal shift | legacy: shift (SE) | share | remap: shift (SE) | share | remap - legacy (min..max) |', '|---|---|---:|---|---:|---|---:|---|']
    for s, q, n in (('scalar', 'FL', nom['scalar_FL_mm']), ('scalar', 'FW', nom['scalar_FW_mm']), ('ends', 'FL', nom['ends_FL_mm']), ('ends', 'FW', nom['ends_FW_mm'])):
        a, b = rec['legacy'][f'{s}/{q}'], rec['remap'][f'{s}/{q}']
        d = rec['remap_minus_legacy'][f'{s}/{q}']
        sh = lambda x: f"{x:+.2f}%" if False else ''
        share = lambda x: f"{100 * x['shift_vs_base_mean'] / n:.0f} %" if abs(n) > 1e-9 else '-'
        L.append(f"| {s} | {q} | {n:+.2f} | {a['shift_vs_base_mean']:+.2f} ({a['shift_vs_base_se']:.2f}) | {share(a)} | {b['shift_vs_base_mean']:+.2f} ({b['shift_vs_base_se']:.2f}) | {share(b)} | {d['estimate_diff_mean']:+.2f} ({d['estimate_diff_min']:+.2f}..{d['estimate_diff_max']:+.2f}) |")
    L += ['', 'Without edge bias the point estimates are ' + ('identical bit for bit' if all(rec['remap_minus_legacy'][f'base/{q}']['estimate_identical'] for q in ('FL', 'FW')) else 'NOT identical') + ' between the modes.', '']
    L += ['| setting | quantity | MC sd legacy | MC sd remap | ratio mean (min..max) | FL/FW_upper (hull) legacy | remap | diff mean (min..max) | within-foot sd legacy | remap |', '|---|---|---:|---:|---|---:|---:|---|---:|---:|']
    for s in ('base', 'scalar', 'ends'):
        for q in ('FL', 'FW'):
            a, b, d = rec['legacy'][f'{s}/{q}'], rec['remap'][f'{s}/{q}'], rec['remap_minus_legacy'][f'{s}/{q}']
            L.append(f"| {s} | {q} | {a['sigma_mc_mean']:.3f} | {b['sigma_mc_mean']:.3f} | {d['sigma_ratio_mean']:.2f} ({d['sigma_ratio_min']:.2f}..{d['sigma_ratio_max']:.2f}) | {a['hull_upper_mean']:.2f} | {b['hull_upper_mean']:.2f} | "
                     f"{d['hull_upper_diff_mean']:+.2f} ({d['hull_upper_diff_min']:+.2f}..{d['hull_upper_diff_max']:+.2f}) | {a['within_foot_sd']:.2f} | {b['within_foot_sd']:.2f} |")
    L += ['', '| view | unsupported share, legacy (mean / max) | remap |', '|---|---|---|']
    for k, v in rec['view_unsupported'].items():
        L.append(f"| {k} | {v['legacy_mean']:.3f} / {v['legacy_max']:.3f} | {v['remap_mean']:.3f} / {v['remap_max']:.3f} |")
    L += ['', 'Flag sets that differ: ' + (json.dumps(rec['flags_changed'], ensure_ascii=False) if any(rec['flags_changed'].values()) else 'none')]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--legacy', nargs=3, required=True, help='base=<dir> scalar=<dir> ends=<dir>')
    ap.add_argument('--remap', nargs=3, required=True)
    ap.add_argument('--b-mm', type=float, default=0.183)
    ap.add_argument('--b-end-mm', type=float, default=-0.80)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--md', type=Path, default=None)
    a = ap.parse_args()
    parse = lambda items: {k: load(v) for k, v in (it.split('=', 1) for it in items)}
    rec = table(parse(a.legacy), parse(a.remap), a.b_mm, a.b_end_mm)
    a.out.write_text(json.dumps(rec, indent=1, default=float))
    md = markdown(rec)
    if a.md:
        a.md.write_text(md)
    print(md)


if __name__ == '__main__':
    main()
