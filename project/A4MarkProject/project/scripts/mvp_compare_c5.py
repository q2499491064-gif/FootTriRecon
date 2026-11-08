"""Within-foot repeatability of FL and FW on C5: the main locked runs (``c5_sizes.json``, source ``locked``) against the MVP result (CPU, light).

    python scripts/mvp_compare_c5.py --sizes <data>/derived/c5/sizes/c5_sizes.json --mvp <data>/derived/c5/mvp/tight/summary.json --output <data>/derived/c5/mvp/tight/repeatability.md
"""
import argparse
import json
import statistics
from pathlib import Path

SIZES = ('FL', 'FW')


def spread(values):
    return {'n': len(values), 'sd': statistics.stdev(values) if len(values) > 1 else float('nan'), 'range': max(values) - min(values) if values else float('nan')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', type=Path, required=True)
    parser.add_argument('--mvp', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', default='tight')
    args = parser.parse_args()
    before = {row['group']: row['sizes'] for row in json.loads(args.sizes.read_text(encoding='utf-8')) if row.get('source') == 'locked'}
    summary = json.loads(args.mvp.read_text(encoding='utf-8'))
    after = {g['group'].replace('__', '/'): g for g in summary['groups']}
    feet = {}
    for group in sorted(after):
        feet.setdefault('/'.join(group.split('/')[:2]), []).append(group)
    lines = [f"# Within-foot repeatability of FL / FW on C5, configuration {args.config}", '',
             'Before = main locked run (`derived/c5/sizes/c5_sizes.json`, source `locked`, spec v2.4); after = selected MVP mesh (spec v2.4 measure of the fit). '
             '`people1/leftfoot/leftfoot2` has bounds-only B4 (no point estimate), so it is shown but left out of the "constrained" spread. '
             'The three zoom-1.2068 groups (people1 leftfoot3, leftfoot4, rightfoot3) are v1-based here and are rerun on v2 inputs later.', '',
             '| foot | group | FL before | FL MVP | FW before | FW MVP | selected | flags |', '|---|---|---:|---:|---:|---:|---|---|']
    stats = {}
    for foot, groups in feet.items():
        for group in groups:
            a, b = after[group], before[group]
            lines.append(f"| {foot} | {group.split('/')[-1]} | {b['FL']:.2f} | {a['measurement']['FL']:.2f} | {b['FW']:.2f} | {a['measurement']['FW']:.2f} | {a['selected']} | {', '.join(a['flags'])} |")
        usable = [g for g in groups if not any(f.startswith('mvp_b4_bounds_only') for f in after[g]['flags'])]
        stats[foot] = {size: {'before_all': spread([before[g][size] for g in groups]), 'before_usable': spread([before[g][size] for g in usable]),
                              'mvp_usable': spread([after[g]['measurement'][size] for g in usable]), 'mvp_all': spread([after[g]['measurement'][size] for g in groups])} for size in SIZES}
    lines += ['', '## Spread per foot (SD with n - 1, range; mm)', '', '| foot | size | n | before (same groups) SD / range | MVP SD / range |', '|---|---|---:|---|---|']
    pooled = {size: {'before': [], 'mvp': []} for size in SIZES}
    for foot, st in stats.items():
        for size in SIZES:
            s = st[size]
            if s['mvp_usable']['n'] > 1:
                lines.append(f"| {foot} | {size} | {s['mvp_usable']['n']} | {s['before_usable']['sd']:.2f} / {s['before_usable']['range']:.2f} | {s['mvp_usable']['sd']:.2f} / {s['mvp_usable']['range']:.2f} |")
                pooled[size]['before'].append((s['before_usable']['sd'] ** 2, s['before_usable']['n'] - 1))
                pooled[size]['mvp'].append((s['mvp_usable']['sd'] ** 2, s['mvp_usable']['n'] - 1))
    lines += ['', '## Pooled within-foot SD (mm, df-weighted over the feet above)', '', '| size | before | MVP |', '|---|---:|---:|']
    for size in SIZES:
        def pool(items):
            return (sum(v * d for v, d in items) / sum(d for _, d in items)) ** 0.5
        lines.append(f"| {size} | {pool(pooled[size]['before']):.2f} | {pool(pooled[size]['mvp']):.2f} |")
    args.output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
