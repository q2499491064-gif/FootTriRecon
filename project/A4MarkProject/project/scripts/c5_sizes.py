"""Spec-v2.4 sizes of the C5 meshes and the within-foot repeatability (CPU, per-person numbers stay in the private data repository).

    python scripts/c5_sizes.py --data <FootTriRecon-data> --out <dir> [--public-report <file.md>]

Reads ``derived/c5/summary.json`` (one record per run, with the C5 QC flags) and the mesh archives next to it, measures every mesh
with ``measurement.foot_measure.measure_foot`` (mm, z = 0 on the paper, the sole is on z = 0) and writes

  c5_sizes.json                  per run: FL, FW, BG, IG_GB, IH, HPH, floor offset z_c, spec flags, C5 flags
  c5_sizes.md                    per-run table, per-foot repeatability, paired differences locked - group (private)
  [--public-report] pooled numbers only (no per-person rows)

A "foot" is one person and side (the groups of one foot are repeated captures of the same foot, so the spread between them contains the
posture / placement change between captures and not only the reconstruction noise: it is an upper bound of the latter).

Scopes: ``all`` = every run; ``converged`` = without the runs flagged optimizer_not_converged; ``clean`` = without any C5 flag.
The spec flags of ``measure_foot`` (second-toe and axis diagnostics) are listed per run, not used as a scope: too few runs are left.
"""
import argparse
import json
import os
import sys
import zipfile
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

QUANTITIES = ('FL', 'FW', 'BG', 'IG_GB', 'IH', 'HPH')
SOURCES = (('locked', 'c5_locked_final_meshes.zip', 'c5_locked'), ('group', 'c5_group_final_meshes.zip', 'c5_group'))
VARIANTS = (('locked_a20', 'c5_locked_normal_term_meshes.zip', 'c5_locked_final_a20'),
            ('locked_all', 'c5_locked_normal_term_meshes.zip', 'c5_locked_final_all'))
SCOPES = {
    'all': lambda r: True,
    'converged': lambda r: 'optimizer_not_converged' not in r['c5_flags'],
    'clean': lambda r: not r['c5_flags'],
}


def foot_id(group):
    person, side, _ = group.split('/')
    return f'{person}/{side}'


def measure_archive(zpath, folder, runs, tmp):
    out = {}
    with zipfile.ZipFile(zpath) as z:
        for r in runs:
            name = f"{folder}/{r['group'].replace('/', '__')}/candidate_mm.obj"
            if name not in z.namelist():
                continue
            path = z.extract(name, tmp)
            V, F = load_obj(path)
            m = measure_foot(V, F, {'L': 'left', 'R': 'right'}[r['footedness']])
            out[r['group']] = dict(**{q: float(m[q]) for q in QUANTITIES}, floor_offset_mm=float(m['qc']['floor_offset']),
                                   spec_flags=list(m['qc']['flags']))
    return out


def stats(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]                       # a size can be undefined (e.g. HPH when the heel band is open)
    return dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else float('nan'), range=float(np.ptp(v)))


def repeatability(rows, source, scope, q):
    """Per-foot spread and the pooled within-foot sd (dof-weighted) of one quantity."""
    keep = [r for r in rows if r['source'] == source and SCOPES[scope](r)]
    feet = {}
    for r in keep:
        feet.setdefault(foot_id(r['group']), []).append(r['sizes'][q])
    per = {f: stats(v) for f, v in feet.items() if np.isfinite(v).sum() >= 2}
    dof = sum(s['n'] - 1 for s in per.values())
    pooled = float(np.sqrt(sum((s['n'] - 1) * s['sd'] ** 2 for s in per.values()) / dof)) if dof else float('nan')
    rng = [s['range'] for s in per.values()]
    return dict(per_foot=per, pooled_sd=pooled, dof=dof, max_range=float(max(rng)) if rng else float('nan'),
                n_runs=len(keep), n_feet=len(per))


def paired(rows, scope, q, a='locked', b='group'):
    d = {}
    for r in rows:
        d.setdefault(r['group'], {})[r['source']] = r
    diffs = [v[a]['sizes'][q] - v[b]['sizes'][q] for v in d.values() if a in v and b in v and SCOPES[scope](v[a]) and SCOPES[scope](v[b])]
    x = np.array(diffs, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else float('nan'), rms=float(np.sqrt((x ** 2).mean())),
                max_abs=float(np.abs(x).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--public-report', default=None)
    a = ap.parse_args()
    c5 = os.path.join(a.data, 'derived', 'c5')
    summary = json.load(open(os.path.join(c5, 'summary.json'), encoding='utf-8'))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for source, archive, folder in SOURCES + VARIANTS:
            base = 'locked' if source.startswith('locked') else source
            runs = [dict(group=r['group'], footedness=r['footedness'], c5_flags=r['qc_flags'], legacy=r['legacy_gate_rejected_then_completed'])
                    for r in summary if r['source'] == base]
            meas = measure_archive(os.path.join(c5, archive), folder, runs, tmp)
            for r in runs:
                if r['group'] in meas:
                    m = meas[r['group']]
                    rows.append(dict(source=source, group=r['group'], footedness=r['footedness'], c5_flags=r['c5_flags'],
                                     spec_flags=m.pop('spec_flags'), sizes=m))
            print(source, len(meas), 'meshes', flush=True)
    json.dump(rows, open(os.path.join(a.out, 'c5_sizes.json'), 'w'), indent=1)

    main_rows = [r for r in rows if r['source'] in ('locked', 'group')]
    summary_out = {}
    for s in ('locked', 'group'):
        for sc in SCOPES:
            for q in QUANTITIES:
                summary_out.setdefault(s, {}).setdefault(sc, {})[q] = repeatability(main_rows, s, sc, q)
    pair_out = {sc: {q: paired(main_rows, sc, q) for q in QUANTITIES} for sc in SCOPES}
    variant_out = {}
    base_locked = {r['group']: r for r in rows if r['source'] == 'locked'}
    for v in ('locked_a20', 'locked_all'):
        variant_out[v] = {q: [r['sizes'][q] - base_locked[r['group']]['sizes'][q] for r in rows if r['source'] == v and r['group'] in base_locked]
                          for q in QUANTITIES}
    json.dump(dict(repeatability=summary_out, paired=pair_out), open(os.path.join(a.out, 'c5_sizes_summary.json'), 'w'), indent=1)

    fmt = lambda x, p=2: 'n/a' if x is None or not np.isfinite(x) else f'{x:.{p}f}'
    L = ['# C5 sizes (spec-v2.4) and within-foot repeatability', '',
         'Private: per-person numbers. Mesh frame mm, sole on z = 0; sizes by `measure_foot` (spec-v2.4), no correction. C5 flags from `derived/c5/summary.json`.', '',
         '## Per run', '', '| source | group | C5 flags | FL | FW | BG | IG_GB | IH | HPH | floor offset | spec flags |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in sorted(main_rows, key=lambda r: (r['source'], r['group'])):
        s = r['sizes']
        L.append(f"| {r['source']} | {r['group']} | {' '.join(r['c5_flags']) or '-'} | {s['FL']:.2f} | {s['FW']:.2f} | {s['BG']:.2f} | {s['IG_GB']:.2f} | "
                 f"{s['IH']:.2f} | {s['HPH']:.2f} | {s['floor_offset_mm']:.2f} | {' '.join(r['spec_flags']) or '-'} |")
    L += ['', '## Per foot (groups of one person and side)', '', '| source | scope | foot | n | FL mean | FL sd | FL range | FW mean | FW sd | FW range |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in ('locked', 'group'):
        for sc in SCOPES:
            for f, st in summary_out[s][sc]['FL']['per_foot'].items():
                w = summary_out[s][sc]['FW']['per_foot'][f]
                L.append(f"| {s} | {sc} | {f} | {st['n']} | {st['mean']:.2f} | {fmt(st['sd'])} | {st['range']:.2f} | {w['mean']:.2f} | {fmt(w['sd'])} | {w['range']:.2f} |")
    L += ['', '## Pooled within-foot sd and largest range (mm)', '', '| source | scope | runs | feet with >= 2 | ' + ' | '.join(f'{q} sd / max range' for q in QUANTITIES) + ' |',
          '|---|---|---:|---:|' + '---|' * len(QUANTITIES)]
    for s in ('locked', 'group'):
        for sc in SCOPES:
            x = summary_out[s][sc]
            L.append(f"| {s} | {sc} | {x['FL']['n_runs']} | {x['FL']['n_feet']} | " + ' | '.join(f"{fmt(x[q]['pooled_sd'])} / {fmt(x[q]['max_range'])}" for q in QUANTITIES) + ' |')
    L += ['', '## Locked - group (same group, difference of the two calibrations), mm', '', '| scope | quantity | n | mean | sd | rms | max abs |', '|---|---|---:|---:|---:|---:|---:|']
    for sc in SCOPES:
        for q in QUANTITIES:
            p = pair_out[sc][q]
            if p:
                L.append(f"| {sc} | {q} | {p['n']} | {p['mean']:+.2f} | {fmt(p['sd'])} | {p['rms']:.2f} | {p['max_abs']:.2f} |")
    L += ['', '## Locked with the normal term minus locked (same groups), mm', '', '| variant | quantity | n | mean | sd | max abs |', '|---|---|---:|---:|---:|---:|']
    for v, d in variant_out.items():
        for q in QUANTITIES:
            x = np.array(d[q])
            if len(x):
                L.append(f"| {v} | {q} | {len(x)} | {x.mean():+.2f} | {fmt(x.std(ddof=1) if len(x) > 1 else float('nan'))} | {np.abs(x).max():.2f} |")
    open(os.path.join(a.out, 'c5_sizes.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))

    if a.public_report:
        P = ['# C5 sizes: pooled numbers (no per-person rows)', '',
             f"{len(main_rows)} meshes ({sum(r['source'] == 'locked' for r in main_rows)} locked-calibration, {sum(r['source'] == 'group' for r in main_rows)} own-group "
             'calibration), spec-v2.4, no correction. Pooled within-foot sd over the feet that have two or more groups (repeated captures of one foot: the spread contains '
             'the placement change between captures).', '', '| source | scope | runs | FL sd / max range | FW sd / max range |', '|---|---|---:|---|---|']
        for s in ('locked', 'group'):
            for sc in SCOPES:
                x = summary_out[s][sc]
                P.append(f"| {s} | {sc} | {x['FL']['n_runs']} | {fmt(x['FL']['pooled_sd'])} / {fmt(x['FL']['max_range'])} | {fmt(x['FW']['pooled_sd'])} / {fmt(x['FW']['max_range'])} |")
        P += ['', '| scope | quantity | n | locked - group: mean / rms / max abs |', '|---|---|---:|---|']
        for sc in SCOPES:
            for q in ('FL', 'FW'):
                p = pair_out[sc][q]
                if p:
                    P.append(f"| {sc} | {q} | {p['n']} | {p['mean']:+.2f} / {p['rms']:.2f} / {p['max_abs']:.2f} |")
        open(a.public_report, 'w', encoding='utf-8').write('\n'.join(P) + '\n')


if __name__ == '__main__':
    main()
