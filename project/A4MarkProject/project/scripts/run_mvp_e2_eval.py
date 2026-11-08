"""E2 of the MVP (plan A, spec section 4): within-foot repeatability of FL and FW on the C5 development groups (new photos, no truth).

    python scripts/run_mvp_e2_eval.py --data <FootTriRecon-data> --tiers tight [recommended] [--out <dir>] [--report <md>]

Columns (per tier): A = current chain (main locked run, `derived/c5/sizes/c5_sizes.json`, source `locked`), B = MVP (`derived/c5/mvp/<tier>/summary.json`, spec-v2.4 sizes of the selected mesh),
C = B4 alone (`m_hat`, and `m_hat_raw` for the groups whose B4 is bounds-only; `derived/b4_mvp/mvp_direct_measurements.json`).  The ablation columns D of the specification (k = 0.5 / 2, hard bounds only,
FL only, all sigma) exist only when the local thread has run them; the tiers given here are what is evaluated.

Within-foot SD: the sample SD (n - 1) of the groups of one foot (a person's left or right foot), pooled over the feet with at least two groups in the scope by their degrees of freedom.  Scopes:
  all             all 12 groups (the bounds-only group with its raw B4 estimate in C; its MVP size is unconstrained)
  no_unconverged  without the groups whose main locked run has `optimizer_not_converged` (the "converged" reading of the specification: the 10 groups behind the 3.7 / 2.8 mm of the C5 report)
  point_only      no_unconverged and without the bounds-only group (every group has a B4 point estimate)
  ... each of them also without people1/leftfoot4 (reported separately: the group whose main run moves most under the constraint) and, as a separate line, the three zoom-1.2068 groups that are
  still on the v1 chain inputs.
The acceptance line of the specification is FL, FW <= 2.0 mm (target 1.5) on `no_unconverged`.
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

import numpy as np
from scipy.stats import chi2

SPEC_LINE = 2.0
SPEC_TARGET = 1.5
V1_CHAIN = ('people1/leftfoot/leftfoot3', 'people1/leftfoot/leftfoot4', 'people1/rightfoot/rightfoot3')
SEPARATE = 'people1/leftfoot/leftfoot4'
SIZES = ('FL', 'FW')


def foot_of(group):
    p, side, _ = group.split('/')
    return f'{p}/{side}'


def pooled(values, groups):
    """values: {group: x}.  Returns dict(sd, df, n_groups, n_feet, range_mean, range_max, per_foot) pooled over the feet with >= 2 groups of `groups`."""
    feet = OrderedDict()
    for g in groups:
        if g in values and values[g] is not None and np.isfinite(values[g]):
            feet.setdefault(foot_of(g), []).append(values[g])
    per = {f: dict(n=len(v), sd=float(np.std(v, ddof=1)), range=float(np.ptp(v))) for f, v in feet.items() if len(v) >= 2}
    df = sum(r['n'] - 1 for r in per.values())
    if not df:
        return dict(sd=float('nan'), df=0, n_groups=0, n_feet=0, range_mean=float('nan'), range_max=float('nan'), per_foot=per)
    sd = float(np.sqrt(sum((r['n'] - 1) * r['sd'] ** 2 for r in per.values()) / df))
    rg = [r['range'] for r in per.values()]
    return dict(sd=sd, df=int(df), n_groups=int(sum(r['n'] for r in per.values())), n_feet=len(per), range_mean=float(np.mean(rg)), range_max=float(np.max(rg)), per_foot=per)


def load(data, tiers):
    sizes = {r['group']: r for r in json.load(open(f'{data}/derived/c5/sizes/c5_sizes.json')) if r['source'] == 'locked'}
    b4 = json.load(open(f'{data}/derived/b4_mvp/mvp_direct_measurements.json'))['cases']
    groups = list(sizes)
    col = {'A': {}, 'C': {}}
    for g in groups:
        col['A'][g] = {k: float(sizes[g]['sizes'][k]) for k in SIZES}
        rec = b4[f'c5/{g}']
        col['C'][g] = {k: float(rec[k]['m_hat'] if rec[k].get('m_hat') is not None else rec[k]['m_hat_raw']) for k in SIZES}
    tier = OrderedDict()
    for t in tiers:
        s = json.load(open(f'{data}/derived/c5/mvp/{t}/summary.json'))['groups']
        tier[t] = {r['group'].replace('__', '/'): r for r in s}
    info = {g: dict(unconverged_locked='optimizer_not_converged' in (sizes[g]['c5_flags'] or []), bounds_only=bool(b4[f'c5/{g}']['FL'].get('bounds_only') or b4[f'c5/{g}']['FW'].get('bounds_only')),
                    v1_chain=g in V1_CHAIN) for g in groups}
    return groups, col, tier, info


def scopes(groups, info):
    allg = list(groups)
    noun = [g for g in allg if not info[g]['unconverged_locked']]
    pt = [g for g in noun if not info[g]['bounds_only']]
    S = OrderedDict()
    S['all'] = allg
    S['no_unconverged'] = noun
    S['point_only'] = pt
    for k in list(S):
        S[k + ' / without leftfoot4'] = [g for g in S[k] if g != SEPARATE]
    S['v1-chain groups only'] = [g for g in allg if info[g]['v1_chain']]
    return S


def evaluate(data, tiers):
    groups, col, tier, info = load(data, tiers)
    S = scopes(groups, info)
    res = dict(groups=groups, info=info, scopes={k: v for k, v in S.items()}, columns={}, mvp={})
    for t, recs in tier.items():
        col[f'B:{t}'] = {g: {k: float(recs[g]['measurement'][k]) for k in SIZES} for g in groups if g in recs}
    for c, vals in col.items():
        res['columns'][c] = {}
        for sc, gs in S.items():
            res['columns'][c][sc] = {k: pooled({g: v[k] for g, v in vals.items()}, gs) for k in SIZES}
    for t, recs in tier.items():
        rows = {}
        for g in groups:
            if g not in recs:
                continue
            r = recs[g]
            rows[g] = dict(selected=r['selected'], flags=r['flags'], converged=bool(r['converged']), outer_iters=r['outer_iters'],
                           unmet=[f for f in r['flags'] if f.startswith('mvp_constraint_unmet')],
                           constraints={k: dict(mode=r['constraints'][k]['mode'], active=bool(r['constraints'][k]['active']), violation=r['constraints'][k]['violation'], slack=r['constraints'][k]['slack'],
                                                clipped=r['constraints'][k].get('clipped_by_mc_interval'), kappa=r['constraints'][k].get('kappa')) for k in SIZES},
                           FL=r['measurement']['FL'], FW=r['measurement']['FW'])
        n = len(rows)
        cons = [(g, k) for g in rows for k in SIZES if rows[g]['constraints'][k]['mode'] != 'bounds']
        res['mvp'][t] = dict(rows=rows, n=n, n_converged=sum(r['converged'] for r in rows.values()), n_unmet=sum(bool(r['unmet']) for r in rows.values()),
                             active_share=float(np.mean([rows[g]['constraints'][k]['active'] for g, k in cons])) if cons else float('nan'), n_constraints=len(cons))
        conv = [g for g in groups if g in rows and rows[g]['converged']]
        res['mvp'][t]['converged_groups'] = conv
        res['columns'][f'B:{t}']['MVP-converged groups'] = {k: pooled({g: rows[g][k] for g in rows}, conv) for k in SIZES}
        res['columns']['A']['MVP-converged groups'] = {k: pooled({g: col['A'][g][k] for g in groups}, conv) for k in SIZES}
        res['columns']['C']['MVP-converged groups'] = {k: pooled({g: col['C'][g][k] for g in groups}, conv) for k in SIZES}
    return res, col


def sd_interval(sd, df, conf=0.95):
    """Confidence interval of a pooled SD with df degrees of freedom (chi-square)."""
    if not df:
        return float('nan'), float('nan')
    a = (1 - conf) / 2
    return float(sd * np.sqrt(df / chi2.ppf(1 - a, df))), float(sd * np.sqrt(df / chi2.ppf(a, df)))


def cell(p):
    return f"{p['sd']:.2f} / {p['range_mean']:.2f}" if p['df'] else '-'


def markdown(res, col, per_group=True):
    tiers = list(res['mvp'])
    names = [('A', 'A 现链路（主运行）'), ('C', 'C B4 单独')] + [(f'B:{t}', f'B MVP {t}') for t in tiers]
    sc_names = list(res['scopes']) + ['MVP-converged groups']
    L = ['# E2：C5 开发组同脚重复性（新照片，无真值）', '',
         '同脚组内 SD（n−1，按自由度合并，单位 mm）/ 组内极差均值。对照 A 现链路主运行（规格 v2.4）、C B4 单独（m̂，B4 只有界的那一组用 m̂_raw）、B MVP（所选网格的规格 v2.4 精确值）；'
         '规格 D 列的消融（k = 0.5 / 2、只用硬界、只约束 FL、κ 用全部 σ）本机没跑的不在表里。', '']
    for k in SIZES:
        L += [f'## {k}：同脚组内 SD / 极差均值', '', '| 口径 | 范围内组数；合并用组数 / 脚数 / 自由度 | ' + ' | '.join(n for _, n in names) + ' |', '|---|---|' + '---|' * len(names)]
        for sc in sc_names:
            ref = res['columns']['A'].get(sc, {}).get(k)
            if ref is None:
                continue
            L.append(f"| {sc} | {len(res['scopes'].get(sc, res['mvp'][tiers[0]]['converged_groups']))}；{ref['n_groups']} / {ref['n_feet']} / {ref['df']} | " + ' | '.join(cell(res['columns'][c][sc][k]) for c, _ in names if sc in res['columns'][c]) + ' |')
        L.append('')
    nu = {t: res['columns'][f'B:{t}']['no_unconverged'] for t in tiers}
    L += ['## 验收（规格第 4 节：新照片同脚组内 SD，去掉未收敛，FL、FW ≤ 2.0 mm，目标 1.5 mm）', '',
          '“去掉未收敛”读作去掉主运行 `optimizer_not_converged` 的两组（C5 报告 3.7 / 2.8 mm 的口径）；MVP 自己的 `converged` 只有 4 组，凑不出两组以上的脚，见表末一行。括号是按自由度的 95 % 区间（χ²）。', '',
          '| 档 | 口径 | FL SD（95 %） | FW SD（95 %） | 判定（≤ 2.0） | 判定（≤ 1.5） |', '|---|---|---|---|---|---|']
    for t in tiers:
        for sc in ('no_unconverged', 'point_only'):
            f1, f2 = res['columns'][f'B:{t}'][sc]['FL'], res['columns'][f'B:{t}'][sc]['FW']
            lo1, hi1 = sd_interval(f1['sd'], f1['df'])
            lo2, hi2 = sd_interval(f2['sd'], f2['df'])
            L.append(f"| {t} | {sc} | {f1['sd']:.2f}（{lo1:.2f}–{hi1:.2f}） | {f2['sd']:.2f}（{lo2:.2f}–{hi2:.2f}） | {'过' if f1['sd'] <= SPEC_LINE and f2['sd'] <= SPEC_LINE else '不过'} | {'过' if f1['sd'] <= SPEC_TARGET and f2['sd'] <= SPEC_TARGET else '不过'} |")
    L += ['', 'B4 单独在同口径下：FL %.2f、FW %.2f；现链路：FL %.2f、FW %.2f。' % (res['columns']['C']['no_unconverged']['FL']['sd'], res['columns']['C']['no_unconverged']['FW']['sd'],
                                                                                    res['columns']['A']['no_unconverged']['FL']['sd'], res['columns']['A']['no_unconverged']['FW']['sd']), '']
    for t in tiers:
        m = res['mvp'][t]
        L += [f'## 约束与收敛（{t}）', '', f"- 运行 {m['n']} 组；MVP 自己的 `converged`（f_shape 相对变化 < 1e-3）{m['n_converged']} 组；`mvp_constraint_unmet` {m['n_unmet']} 组（线：≤ 10 %）。",
              f"- 有点估计的约束（{m['n_constraints']} 个）里在边界上起作用的占 {100 * m['active_share']:.0f} %。", '']
    if per_group:
        L += ['## 逐组（私有，逐人数字；mm）', '', '| 组 | 未收敛(主运行) | 只有界 | v1 链 | ' + ' | '.join(f'{n} FL | {n} FW' for _, n in names) + ' |', '|---|---|---|---|' + '---|---|' * len(names)]
        for g in res['groups']:
            i = res['info'][g]
            vals = []
            for c, _ in names:
                v = col[c].get(g)
                vals += [f"{v['FL']:.2f}", f"{v['FW']:.2f}"] if v else ['-', '-']
            L.append(f"| {g} | {'是' if i['unconverged_locked'] else ''} | {'是' if i['bounds_only'] else ''} | {'是' if i['v1_chain'] else ''} | " + ' | '.join(vals) + ' |')
        L.append('')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--tiers', nargs='+', default=['tight'])
    ap.add_argument('--out')
    ap.add_argument('--report')
    ap.add_argument('--no-per-group', action='store_true', help='leave the per-group (per-person) table out of the report')
    a = ap.parse_args()
    res, col = evaluate(a.data, a.tiers)
    md = markdown(res, col, per_group=not a.no_per_group)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, 'e2_results.json'), 'w'), indent=1)
        open(os.path.join(a.out, 'e2_report.md'), 'w').write(md)
    if a.report:
        open(a.report, 'w').write(md)
    print(md)


if __name__ == '__main__':
    sys.exit(main())
