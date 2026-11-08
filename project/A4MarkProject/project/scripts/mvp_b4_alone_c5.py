"""C5: per-group FL / FW of B4 alone next to the main locked run and the MVP result, and the within-foot SD of the three on the same groups (CPU, light).

B4 alone = ``m_hat_raw`` of ``mvp_direct_measurements.json`` (``m_hat`` is null where the size is bounds only; ``m_hat_raw`` is always the estimate). ``truth_dev`` is not read.
The three zoom-1.2068 groups (people1 leftfoot3, leftfoot4, rightfoot3) still carry B4 entries of the v1 chain until the cloud recomputes them on v2.

    python scripts/mvp_b4_alone_c5.py --b4-file <data>/derived/b4_mvp/mvp_direct_measurements.json --sizes <data>/derived/c5/sizes/c5_sizes.json \
        --mvp <data>/derived/c5/mvp/tight/summary.json --output <data>/derived/c5/mvp/tight/b4_alone
"""
import argparse
import json
import statistics
from pathlib import Path

SIZES = ('FL', 'FW')
CLOUD_9 = ('people1/leftfoot/leftfoot3', 'people1/leftfoot/leftfoot4', 'people1/rightfoot/rightfoot1', 'people1/rightfoot/rightfoot3', 'people2/leftfoot/leftfoot3',
           'people2/rightfoot/rightfoot1', 'people2/rightfoot/rightfoot2', 'people2/rightfoot/rightfoot4', 'people2/rightfoot/rightfoot5')
V1_CHAIN = ('people1/leftfoot/leftfoot3', 'people1/leftfoot/leftfoot4', 'people1/rightfoot/rightfoot3')


def pooled_sd(by_foot):
    """df-weighted pooled within-foot SD over the feet with at least two values."""
    num = den = 0.0
    for values in by_foot.values():
        if len(values) > 1:
            num += statistics.variance(values) * (len(values) - 1)
            den += len(values) - 1
    return (num / den) ** 0.5 if den else float('nan'), int(den)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--b4-file', type=Path, required=True)
    parser.add_argument('--sizes', type=Path, required=True)
    parser.add_argument('--mvp', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='stem of the .json and .md files')
    args = parser.parse_args()
    cases = json.loads(args.b4_file.read_text(encoding='utf-8'))['cases']
    locked = {r['group']: r['sizes'] for r in json.loads(args.sizes.read_text(encoding='utf-8')) if r.get('source') == 'locked'}
    mvp = {g['group'].replace('__', '/'): g for g in json.loads(args.mvp.read_text(encoding='utf-8'))['groups']}
    groups = sorted(mvp)
    rows = {}
    for g in groups:
        case = cases['c5/' + g]
        rows[g] = {'chain': 'v1 (zoom 1.2068, rerun on v2 pending)' if g in V1_CHAIN else 'v1 = v2 (unchanged)',
                   'foot': '/'.join(g.split('/')[:2]),
                   'locked': {k: locked[g][k] for k in SIZES}, 'mvp': {k: mvp[g]['measurement'][k] for k in SIZES},
                   'b4_alone': {k: case[k]['m_hat_raw'] for k in SIZES},
                   'b4_point_estimate': {k: case[k]['m_hat'] is not None for k in SIZES},
                   'b4_interval': {k: [case[k]['L'], case[k]['U']] for k in SIZES}, 'b4_flags': {k: case[k]['flags'] for k in SIZES}, 'qc_flags': case['qc']['flags']}
    scopes = {'all 12 groups (bounds-only group with its raw estimate)': groups,
              '11 groups with a point estimate': [g for g in groups if all(rows[g]['b4_point_estimate'].values())],
              '9 groups without the three v1-chain groups': [g for g in groups if g not in V1_CHAIN],
              'the three v1-chain groups only': list(V1_CHAIN),
              'cloud 9-group set (people1 leftfoot3, leftfoot4, rightfoot1, rightfoot3; people2 leftfoot3, rightfoot1, rightfoot2, rightfoot4, rightfoot5; derived/c5/b4/sam/b4_c5_repeatability.json)':
                  [g for g in groups if g in CLOUD_9]}
    result = {}
    for name, members in scopes.items():
        result[name] = {'groups': members}
        for source in ('locked', 'b4_alone', 'mvp'):
            for k in SIZES:
                by_foot = {}
                for g in members:
                    by_foot.setdefault(rows[g]['foot'], []).append(rows[g][source][k])
                sd, df = pooled_sd(by_foot)
                result[name].setdefault(source, {})[k] = {'pooled_sd': sd, 'df': df}
    args.output.with_suffix('.json').write_text(json.dumps({'groups': rows, 'scopes': result}, indent=1), encoding='utf-8')
    lines = ['# C5: B4 alone, main locked run and MVP (tight), per group and within-foot SD', '',
             'B4 alone = `m_hat_raw` of `derived/b4_mvp/mvp_direct_measurements.json` (the estimate even where the size is bounds only). Locked = main locked run (`c5_sizes.json`, spec v2.4). '
             'MVP = `meshes/` of this folder. Private: per-person numbers. The three zoom-1.2068 groups (marked v1) are v1-chain based in all three columns until the cloud recomputes B4 on v2.', '',
             '| group | chain | B4 FL | B4 FW | locked FL | locked FW | MVP FL | MVP FW | B4 FL interval | B4 flags |', '|---|---|---:|---:|---:|---:|---:|---:|---|---|']
    for g in groups:
        r = rows[g]
        flags = ' '.join(sorted({f for k in SIZES for f in r['b4_flags'][k]}))
        lines.append(f"| {g} | {'v1' if g in V1_CHAIN else '-'} | {r['b4_alone']['FL']:.2f} | {r['b4_alone']['FW']:.2f} | {r['locked']['FL']:.2f} | {r['locked']['FW']:.2f} | "
                     f"{r['mvp']['FL']:.2f} | {r['mvp']['FW']:.2f} | [{r['b4_interval']['FL'][0]:.1f}, {r['b4_interval']['FL'][1]:.1f}] | {flags} |")
    lines += ['', '## Pooled within-foot SD (mm; df-weighted over the feet with at least two groups in the scope; df = pooled degrees of freedom)', '',
              '| scope | df | FL locked | FL B4 alone | FL MVP | FW locked | FW B4 alone | FW MVP |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, entry in result.items():
        df = entry['b4_alone']['FL']['df']
        cells = [f"{entry[s][k]['pooled_sd']:.2f}" for k in SIZES for s in ('locked', 'b4_alone', 'mvp')]
        lines.append(f"| {name} | {df} | " + ' | '.join(cells) + ' |')
    lines += ['', '## Group sets of the scopes above', '']
    for name, members in scopes.items():
        lines.append(f"* {name}: " + ', '.join(m.replace('people', 'p').replace('/leftfoot/', '/L/').replace('/rightfoot/', '/R/') for m in members))
    args.output.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
