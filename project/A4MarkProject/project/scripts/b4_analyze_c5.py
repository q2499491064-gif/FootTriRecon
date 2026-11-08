"""Same-foot repeatability of the B4 direct measurement on the 12 C5 groups, against the FIND chain (the C5 meshes of the locked calibration).

    python scripts/b4_analyze_c5.py --res <b4_run_c5 output dir> --data <FootTriRecon-data> --out <dir> [--public-report <file.md>]

A "foot" is one person and side; the groups of one foot are repeated captures of the same foot, so the spread contains the change of posture and
placement between captures: an upper bound of the measurement noise of either method. Scopes (as in c5_sizes.py): `all` = every group,
`converged` = without `optimizer_not_converged` (FIND chain only), `clean` = without any C5 flag; for B4 also `usable` = the quantity is not
flagged underconstrained (bounds only) and `usable, no pose-uncertain view` = additionally no `view_pose_uncertain` view. Per-foot rows and
per-group sizes stay in the private data repository; the public report has the pooled numbers only.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from c5_sizes import foot_id, stats  # noqa: E402

QS = ('FL', 'FW')
SCOPES = {
    'all': lambda r: True,
    'converged': lambda r: 'optimizer_not_converged' not in r['c5_flags'],
    'clean': lambda r: not r['c5_flags'],
    'no pose-uncertain view': lambda r: not r['pose_views'],
}


def repeatability(rows, scope, q, quantity_usable=False):
    keep = [r for r in rows if SCOPES[scope](r) and (not quantity_usable or not r['bounds_only'][q])]
    feet = {}
    for r in keep:
        feet.setdefault(foot_id(r['group']), []).append(r['sizes'][q])
    per = {f: stats(v) for f, v in feet.items() if np.isfinite(v).sum() >= 2}
    dof = sum(s['n'] - 1 for s in per.values())
    pooled = float(np.sqrt(sum((s['n'] - 1) * s['sd'] ** 2 for s in per.values()) / dof)) if dof else float('nan')
    rng = [s['range'] for s in per.values()]
    return dict(per_foot=per, pooled_sd=pooled, dof=dof, max_range=float(max(rng)) if rng else float('nan'), n_runs=len(keep), n_feet=len(per))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True, help='b4_run_c5 output (the main B4 source: SAM foot + ankle + lower-leg masks)')
    ap.add_argument('--res-focus', default=None, help='b4_run_c5 output with the FOCUS predictor masks (comparison: these cut the heel and the ankle)')
    ap.add_argument('--res-mesh', default=None, help='b4_run_c5 --mesh-masks output (diagnostic: silhouettes of the FIND meshes)')
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--public-report', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b4 = json.load(open(os.path.join(a.res, 'direct_measurements.json')))
    find = {r['group']: r for r in json.load(open(os.path.join(a.data, 'derived', 'c5', 'sizes', 'c5_sizes.json'))) if r['source'] == 'locked'}
    groups = sorted(b4)
    kind = next(iter(b4.values()))['mask_source']
    sources = {{'sam_leg': 'B4, SAM masks', 'sam_leg_refined': 'B4, SAM masks, edge refined', 'focus_predictor': 'B4, FOCUS masks'}.get(kind, 'B4, ' + kind): b4}
    if a.res_focus:
        sources['B4, FOCUS masks (comparison)'] = json.load(open(os.path.join(a.res_focus, 'direct_measurements.json')))
    if a.res_mesh:
        sources['B4, FIND-mesh silhouettes (diagnostic)'] = json.load(open(os.path.join(a.res_mesh, 'direct_measurements.json')))
    methods = {}
    for label, b in sources.items():
        methods[label] = [dict(group=g, sizes={q: b[g]['direct'][q]['raw_estimate'] for q in QS}, c5_flags=find[g]['c5_flags'], pose_views=b4[g]['view_pose_uncertain'],
                               bounds_only={q: bool(b[g]['direct'][q]['bounds_only']) for q in QS}) for g in groups]
    methods['FIND chain (C5 meshes)'] = [dict(group=g, sizes={q: find[g]['sizes'][q] for q in QS}, c5_flags=find[g]['c5_flags'], pose_views=b4[g]['view_pose_uncertain'],
                                              bounds_only={q: False for q in QS}) for g in groups]

    out = {}
    L = ['# B4 direct measurement on the C5 groups: same-foot repeatability', '',
         f'{len(groups)} groups, locked calibration (pooled intrinsics, rigid board), main source: {kind} masks; 4 feet with 2-4 groups each.', '',
         '## Pooled within-foot sd / largest range of a foot (mm)', '',
         '| method | scope | runs | FL | FW |', '|---|---|---:|---|---|']
    for label, rows in methods.items():
        scopes = [(s, False) for s in ('all', 'converged', 'clean', 'no pose-uncertain view')]
        if label.startswith('B4'):
            scopes = [('all', False), ('all', True), ('no pose-uncertain view', True)]
        for scope, usable in scopes:
            rf, rw = repeatability(rows, scope, 'FL', usable), repeatability(rows, scope, 'FW', usable)
            name = scope + (', usable quantities only' if usable else '')
            out[f'{label} | {name}'] = dict(FL={k: v for k, v in rf.items() if k != 'per_foot'}, FW={k: v for k, v in rw.items() if k != 'per_foot'})
            L.append(f"| {label} | {name} | {rf['n_runs']} / {rw['n_runs']} | {rf['pooled_sd']:.2f} / {rf['max_range']:.1f} (dof {rf['dof']}) | {rw['pooled_sd']:.2f} / {rw['max_range']:.1f} (dof {rw['dof']}) |")
    # matched comparison: the same groups for both methods (B4 quantity usable, FIND converged)
    main = next(iter(sources))
    fr = {r['group']: r for r in methods['FIND chain (C5 meshes)']}
    common = [r['group'] for r in methods[main] if not r['bounds_only']['FL'] and not r['bounds_only']['FW'] and 'optimizer_not_converged' not in fr[r['group']]['c5_flags']]
    L += ['', f'## Same groups for both methods ({len(common)} groups: B4 FL and FW usable, FIND converged)', '', '| method | runs | FL sd / range | FW sd / range |', '|---|---:|---|---|']
    for label in (main, 'FIND chain (C5 meshes)'):
        rows = [r for r in methods[label] if r['group'] in common]
        rf, rw = repeatability(rows, 'all', 'FL'), repeatability(rows, 'all', 'FW')
        out[f'{label} | common groups'] = dict(FL={k: v for k, v in rf.items() if k != 'per_foot'}, FW={k: v for k, v in rw.items() if k != 'per_foot'}, groups=common)
        L.append(f"| {label} | {rf['n_runs']} | {rf['pooled_sd']:.2f} / {rf['max_range']:.1f} (dof {rf['dof']}) | {rw['pooled_sd']:.2f} / {rw['max_range']:.1f} (dof {rw['dof']}) |")
    public = L[:]
    diff = ['', '## B4 minus FIND chain per group (mm; positive = B4 larger)', '',
            '| method | quantity | n | mean | sd | RMS | max abs |', '|---|---|---:|---:|---:|---:|---:|']
    for label in sources:
        for q in QS:
            x = np.array([methods[label][i]['sizes'][q] - methods['FIND chain (C5 meshes)'][i]['sizes'][q] for i in range(len(groups))])
            diff.append(f"| {label} | {q} | {len(x)} | {x.mean():+.2f} | {x.std(ddof=1):.2f} | {np.sqrt((x ** 2).mean()):.2f} | {np.abs(x).max():.2f} |")
    comp = ['', '## Sigma components per quantity (median over the groups, mm; uncalibrated: no model-error term, the width has the height prior instead)', '',
            '| source | quantity | focal | pose | plane | block scale | shared total | contour | mask | height prior | non-shared MC total | sigma (all MC components) |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, b in sources.items():
        for q in QS:
            cs = [b[g]['direct'][q]['sigma_components'] for g in groups]
            md = lambda grp, name: float(np.median([c[grp].get(name, float('nan')) for c in cs]))           # noqa: E731
            comp.append(f"| {label} | {q} | {md('shared', 'focal'):.2f} | {md('shared', 'pose'):.2f} | {md('shared', 'plane'):.2f} | {md('shared', 'block_scale'):.2f} | {md('shared', 'rss'):.2f} | "
                        f"{md('nonshared', 'contour'):.2f} | {md('nonshared', 'mask'):.2f} | {md('nonshared', 'height'):.2f} | {md('nonshared', 'rss'):.2f} | "
                        f"{float(np.median([b[g]['direct'][q]['sigma_all_components'] for g in groups])):.2f} |")
    comp.append('')
    fr_used = '; '.join(f"{label}: {', '.join(f'{x:g} %' for x in sorted({round(100 * r['f_rel_sigma'], 2) for r in b.values()}))}" for label, b in sources.items())
    comp.append(f"Relative sd of the focal-length draw per source: {fr_used} (the formal sd of the pooled fit of the zoom class is 0.22 % / 0.41 %, the out-of-fold dispersion of fx 0.8-1.0 % / 2.7-3.2 %); "
                'the focal terms scale linearly with it (`scripts/b4_sigma_tables.py` lists them for several values).')
    L += comp
    public = public + comp + diff
    L += diff
    L += ['', '## Per group (private)', '',
          '| group | foot | pose-uncertain views | B4 FL raw / corrected / sigma / shared / non-shared / bounds | B4 FW raw / corrected / sigma / shared / non-shared / bounds | FIND FL / FW | flags |',
          '|---|---|---|---|---|---|---|']
    for g in groups:
        d = b4[g]['direct']

        def cell(q):
            o = d[q]
            raw = o.get('raw_estimate', o['estimate'])
            return (f"{raw:.1f} / {o['estimate']:.1f} / {o['sigma']:.2f} / {o.get('sigma_shared', float('nan')):.2f} / {o.get('sigma_nonshared', float('nan')):.2f} / "
                    f"[{o['lower']:.1f}, {o['upper']:.1f}]" + (' (bounds only)' if o['bounds_only'] else ''))
        L.append(f"| {g} | {b4[g]['footedness']} | {','.join(b4[g]['view_pose_uncertain']) or '-'} | {cell('FL')} | {cell('FW')} | "
                 f"{find[g]['sizes']['FL']:.1f} / {find[g]['sizes']['FW']:.1f} | {','.join(d['qc']['flags'])} |")
    L += ['', '## Per foot (private)', '']
    for label, rows in methods.items():
        L.append(f'{label}:')
        for q in QS:
            r = repeatability(rows, 'all', q)
            L.append(f"- {q}: " + '; '.join(f"{f} n={s['n']} mean {s['mean']:.1f} sd {s['sd']:.2f} range {s['range']:.1f}" for f, s in r['per_foot'].items()))
        L.append('')
    open(os.path.join(a.out, 'b4_c5_report.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(out, open(os.path.join(a.out, 'b4_c5_repeatability.json'), 'w'), indent=1, default=float)
    if a.public_report:
        open(a.public_report, 'w', encoding='utf-8').write('\n'.join(public) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
