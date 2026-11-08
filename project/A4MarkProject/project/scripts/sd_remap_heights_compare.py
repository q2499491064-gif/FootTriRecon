"""Height block and heel width, before and after the signed-distance remap: the same B4 runs with `--heights` (and, for the mask component, without `--no-components`) in `--sd-mode legacy` and `--sd-mode remap`.

    python scripts/sd_remap_heights_compare.py --legacy <dir> --remap <dir> --out <json> [--md <md>]

Per group and quantity (H_D, IH, BH, H_IGGB, and the heel width of the regression block): the point estimate (the dilation by the margin is in the Monte-Carlo draws and the upper bound only, so the estimate is
unchanged), the Monte-Carlo sd (all sources), the mask component alone (`components.mask`, the one-source-at-a-time Monte Carlo; only when the runs were made with components), and the upper bound (`upper`: the bound the output carries, the hull dilated by hull_margin_k * sigma_px).
The mask component and the total sd are compared as ratios remap / legacy; the upper bound as a difference in mm.
"""
import argparse
import json
from pathlib import Path

import numpy as np

QUANTITIES = ('H_D', 'IH', 'BH', 'H_IGGB')


def load(folder):
    out = {}
    for f in sorted(Path(folder).glob('*.json')):
        if f.name == 'direct_measurements.json':
            continue
        d = json.loads(f.read_text())
        out[d['group']] = d['direct']
    return out


def fields(rec, q):
    if q == 'heel_width':
        r = rec['heel_width']
        c = r.get('direct_components') or {}
        return dict(estimate=r['direct'], sigma_mc=r['direct_sigma_mc'], mask=c.get('mask'), upper=r['upper'])
    r = rec['heights'][q]
    c = r.get('components') or {}
    return dict(estimate=r['estimate'], sigma_mc=r['sigma_mc'], mask=c.get('mask'), upper=r['upper'])


def compare(legacy, remap):
    groups = sorted(set(legacy) & set(remap))
    res = dict(groups=groups, quantities={})
    for q in QUANTITIES + ('heel_width',):
        rows = {}
        for g in groups:
            a, b = fields(legacy[g], q), fields(remap[g], q)
            rows[g] = dict(legacy=a, remap=b)
        ratio = lambda key: [r['remap'][key] / r['legacy'][key] for r in rows.values() if r['legacy'].get(key) and r['remap'].get(key) is not None]
        diff = lambda key: [r['remap'][key] - r['legacy'][key] for r in rows.values() if r['legacy'].get(key) is not None and r['remap'].get(key) is not None]
        stat = lambda x: dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x))) if len(x) else None
        res['quantities'][q] = dict(per_group=rows, estimate_diff=stat(diff('estimate')), sigma_mc_ratio=stat(ratio('sigma_mc')), mask_component_ratio=stat(ratio('mask')),
                                    mask_component_legacy_mean=float(np.mean([r['legacy']['mask'] for r in rows.values() if r['legacy']['mask'] is not None])) if any(r['legacy']['mask'] is not None for r in rows.values()) else None,
                                    mask_component_remap_mean=float(np.mean([r['remap']['mask'] for r in rows.values() if r['remap']['mask'] is not None])) if any(r['remap']['mask'] is not None for r in rows.values()) else None,
                                    upper_diff_mm=stat(diff('upper')))
    return res


def markdown(res):
    f = lambda s, k='mean': '-' if s is None else f'{s[k]:.2f}'
    rng = lambda s: '-' if s is None else f"{s['mean']:.2f} ({s['min']:.2f}..{s['max']:.2f})"
    L = [f"groups: {', '.join(res['groups'])}", '', '| quantity | estimate diff (mm, max abs) | MC sd ratio remap/legacy | mask component legacy -> remap (mm, mean) | mask component ratio | upper bound diff (mm) |', '|---|---:|---|---|---|---|']
    for q, r in res['quantities'].items():
        ed = r['estimate_diff']
        L.append(f"| {q} | {max(abs(ed['min']), abs(ed['max'])):.3f} | {rng(r['sigma_mc_ratio'])} | "
                 + ('-' if r['mask_component_legacy_mean'] is None else f"{r['mask_component_legacy_mean']:.3f} -> {r['mask_component_remap_mean']:.3f}")
                 + f" | {rng(r['mask_component_ratio'])} | {rng(r['upper_diff_mm'])} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--legacy', required=True)
    ap.add_argument('--remap', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--md', type=Path, default=None)
    a = ap.parse_args()
    res = compare(load(a.legacy), load(a.remap))
    a.out.write_text(json.dumps(res, indent=1, default=float))
    md = markdown(res)
    if a.md:
        a.md.write_text(md)
    print(md)


if __name__ == '__main__':
    main()
