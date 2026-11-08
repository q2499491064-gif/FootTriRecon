"""Pool the per-group JSONs of `scripts/region_deviation.py` by foot and by person into the per-zone error input of the shoe-cavity simulation (sigma_r).

The person is the unit: groups -> foot (mean over its photo groups) -> person (mean of the two feet) -> pooled (mean over persons, every person the same weight).
Spread is split by the law of total variance, so the parts add up:
    sd_surface          point-to-point scatter inside one group (pooled within-group SD)
    sd_between_groups   how the zone bias moves between photo groups of the same person
    sd_between_persons  how the zone bias moves between persons
    sd_total            sqrt of the three variances summed: the scatter of a point deviation around the pooled bias
corr_length_mm: spatial correlation length of the point scatter (`measurement/region_deviation.py`, correlogram 1/e distance), mean over groups with the same
weights; it belongs to sd_surface only (the bias parts are constant over a zone).  Row `whole` = the whole compared foot.
The noise floor is the same pooling over the `--kind scan_repeat` runs (scan against a second scan of the same foot) and is listed beside, never mixed in.
`sd_total_minus_floor` = sqrt(max(sd_total^2 - floor sd_total^2, 0)) is the spread left once the scan's own repeatability is taken out.

Outputs (in --out):
    region_sigma_r.json    pooled numbers only (no per-person rows): may leave the local machine; the input for the shoe-cavity simulation
    region_sigma_r.md      the same as a table
    region_sigma_r_local.json, region_strip.png   per group / foot / person: local only

    python scripts/region_deviation_summary.py --runs <dir or glob of group JSONs> --out <dir> [--mode r0] [--direction scan_to_mesh] [--png]
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement import region_deviation as rd  # noqa: E402

ALL_ZONES = rd.ZONES + rd.EXTRA_ZONES
ROWS = ALL_ZONES + ('whole',)
ZONE_CN = dict(toe='趾区', forefoot='前掌', dorsum='脚背', waist_medial='腰窝内侧', waist_lateral='腰窝外侧', heel='后跟', mth1='第一跖骨头', whole='全足')


def load_runs(spec):
    paths = sorted(Path(spec).glob('*.json')) if Path(spec).is_dir() else sorted(Path(p) for p in glob.glob(spec))
    runs = []
    for p in paths:
        r = json.loads(p.read_text(encoding='utf-8'))
        if 'modes' in r and 'person' in r:
            runs.append(r)
    return runs


def group_row(run, mode, direction, zone):
    m = run['modes'][mode]
    s = (m['whole'] if zone == 'whole' else m['zones'][zone])[direction]
    return None if not s.get('n') else dict(bias=s['mean'], sd=s['sd'], p95_abs=s['p95_abs'], far_frac=s['far_frac'], n=s['n'], corr=s.get('corr_length_mm'))


def pool(runs, mode, direction):
    """dict(zone -> dict(per_person, pooled)) with the variance split described in the module docstring."""
    by_person = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by_person[r['person']][r['side']].append(r)
    out = {}
    for z in ROWS:
        persons = {}
        for pid, feet in sorted(by_person.items()):
            feet_rows = {}
            for side, rs in sorted(feet.items()):
                g = [x for x in (group_row(r, mode, direction, z) for r in rs) if x]
                if g:
                    feet_rows[side] = g
            if not feet_rows:
                continue
            groups = [x for g in feet_rows.values() for x in g]
            # each foot the same weight, each group the same weight within its foot
            w = np.concatenate([np.full(len(g), 1.0 / (len(g) * len(feet_rows))) for g in feet_rows.values()])
            b = np.array([x['bias'] for x in groups])
            bias = float(w @ b)
            cl = [(wi, x['corr']) for wi, x in zip(w, groups) if x['corr'] is not None]
            persons[pid] = dict(corr_length_mm=float(sum(wi * c for wi, c in cl) / sum(wi for wi, _ in cl)) if cl else None, bias=bias, var_surface=float(w @ np.array([x['sd'] ** 2 for x in groups])), var_groups=float(w @ (b - bias) ** 2),
                                p95_abs=float(w @ np.array([x['p95_abs'] for x in groups])), far_frac=float(w @ np.array([x['far_frac'] for x in groups])),
                                n_groups=len(groups), feet={s: dict(bias=float(np.mean([x['bias'] for x in g])), n_groups=len(g),
                                                                    groups=[x['bias'] for x in g]) for s, g in feet_rows.items()})
        if not persons:
            out[z] = dict(per_person={}, pooled=dict(n_persons=0))
            continue
        P = list(persons.values())
        bias = float(np.mean([p['bias'] for p in P]))
        vs, vg = float(np.mean([p['var_surface'] for p in P])), float(np.mean([p['var_groups'] for p in P]))
        vp = float(np.mean([(p['bias'] - bias) ** 2 for p in P]))
        out[z] = dict(per_person=persons, pooled=dict(
            bias=bias, sd_surface=vs ** 0.5, sd_between_groups=vg ** 0.5, sd_between_persons=vp ** 0.5, sd_total=(vs + vg + vp) ** 0.5,
            p95_abs=float(np.mean([p['p95_abs'] for p in P])), p95_abs_worst_person=float(np.max([p['p95_abs'] for p in P])),
            far_frac=float(np.mean([p['far_frac'] for p in P])),
            corr_length_mm=float(np.mean([p['corr_length_mm'] for p in P if p['corr_length_mm'] is not None])) if any(p['corr_length_mm'] is not None for p in P) else None,
            n_persons=len(P), n_feet=int(sum(len(p['feet']) for p in P)),
            n_groups=int(sum(p['n_groups'] for p in P))))
    return out


def strip_plot(photo, floor, path, mode):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    persons = sorted({pid for z in ALL_ZONES for pid in photo[z]['per_person']})
    colors = dict(zip(persons, plt.get_cmap('tab10').colors))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, z in enumerate(ALL_ZONES):
        fl = floor.get(z, {}).get('pooled', {})
        if fl.get('n_persons'):
            ax.add_patch(plt.Rectangle((i - 0.4, fl['bias'] - fl['sd_total']), 0.8, 2 * fl['sd_total'], color='0.88', zorder=0))
        for k, pid in enumerate(persons):
            p = photo[z]['per_person'].get(pid)
            if not p:
                continue
            x0 = i + (k - (len(persons) - 1) / 2) * 0.14
            for side, f in p['feet'].items():
                ax.scatter(np.full(len(f['groups']), x0 + (0.03 if side == 'R' else -0.03)), f['groups'], s=14, color=colors[pid],
                           marker='o' if side == 'L' else 's', alpha=0.6, linewidths=0)
            ax.plot([x0 - 0.06, x0 + 0.06], [p['bias']] * 2, color=colors[pid], lw=2)
        pl = photo[z]['pooled']
        if pl.get('n_persons'):
            ax.plot([i - 0.38, i + 0.38], [pl['bias']] * 2, color='k', lw=1)
    ax.axhline(0, color='0.5', lw=0.6)
    ax.set_xticks(range(len(ALL_ZONES)), [ZONE_CN[z] for z in ALL_ZONES])
    ax.set_ylabel(f'分区平均带符号偏差 (mm)，{mode}；+ = 照片网格在扫描外侧')
    handles = [plt.Line2D([], [], color=colors[p], marker='o', ls='', label=p) for p in persons]
    handles += [plt.Line2D([], [], color='0.4', marker='o', ls='', label='左脚组'), plt.Line2D([], [], color='0.4', marker='s', ls='', label='右脚组'),
                plt.Rectangle((0, 0), 1, 1, color='0.88', label='扫描重复性 ±1 SD')]
    ax.legend(handles=handles, fontsize=8, ncol=4, loc='upper right')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True, help='directory of group JSONs, or a glob')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='r0')
    ap.add_argument('--direction', default='scan_to_mesh', choices=['scan_to_mesh', 'mesh_to_scan'])
    ap.add_argument('--png', action='store_true', help='zone strip plot (local only: it shows every person)')
    a = ap.parse_args()
    runs = load_runs(a.runs)
    if not runs:
        sys.exit(f'no group JSONs with a person id under {a.runs}')
    photo = pool([r for r in runs if r.get('kind', 'photo_mesh') == 'photo_mesh'], a.mode, a.direction)
    floor = pool([r for r in runs if r.get('kind') == 'scan_repeat'], a.mode, a.direction)
    pooled = {}
    for z in ROWS:
        row = dict(photo[z]['pooled'])
        fl = floor[z]['pooled']
        if row.get('n_persons') and fl.get('n_persons'):
            row['sd_total_minus_floor'] = max(row['sd_total'] ** 2 - fl['sd_total'] ** 2, 0.0) ** 0.5
        pooled[z] = row
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = dict(version=rd.VERSION, mode=a.mode, direction=a.direction, units='mm', sign='+ = reconstructed mesh outside the scan (too big), - = inside',
                zones_cn=ZONE_CN, params=runs[0]['params'] if runs else None,
                n_runs=dict(photo_mesh=sum(r.get('kind', 'photo_mesh') == 'photo_mesh' for r in runs), scan_repeat=sum(r.get('kind') == 'scan_repeat' for r in runs)))
    share = dict(head, sigma_r=pooled, noise_floor={z: floor[z]['pooled'] for z in ROWS})
    (out / 'region_sigma_r.json').write_text(json.dumps(share, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    (out / 'region_sigma_r_local.json').write_text(json.dumps(dict(head, photo_mesh=photo, scan_repeat=floor), indent=1, ensure_ascii=False, default=float),
                                                   encoding='utf-8')
    f = lambda v: '' if v is None else f'{v:+.2f}' if isinstance(v, float) else str(v)  # noqa: E731
    lines = [f'# 分区偏差 σ_r（{a.mode}，{a.direction}；以人为单位合并；单位 mm；+ = 照片网格在扫描外侧）', '',
             '| 分区 | 人 / 脚 / 组 | 平均偏差 | sd_surface | sd_组间 | sd_人间 | sd_total | P95 abs（最差人） | 远点比例 | 相关长度 | 扫描重复性 sd_total | 扣噪声底后 sd |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for z in ROWS:
        r, fl = pooled[z], floor[z]['pooled']
        if not r.get('n_persons'):
            lines.append(f'| {ZONE_CN[z]} | 0 | | | | | | | | | | |')
            continue
        lines.append(f"| {ZONE_CN[z]} | {r['n_persons']} / {r['n_feet']} / {r['n_groups']} | {f(r['bias'])} | {r['sd_surface']:.2f} | {r['sd_between_groups']:.2f} | "
                     f"{r['sd_between_persons']:.2f} | {r['sd_total']:.2f} | {r['p95_abs']:.2f}（{r['p95_abs_worst_person']:.2f}） | {r['far_frac']:.3f} | "
                     + ('—' if r['corr_length_mm'] is None else f"{r['corr_length_mm']:.1f}") + ' | '
                     + (f"{fl['sd_total']:.2f} | {r['sd_total_minus_floor']:.2f} |" if fl.get('n_persons') else '— | — |'))
    (out / 'region_sigma_r.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if a.png:
        strip_plot(photo, floor, out / 'region_strip.png', a.mode)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
