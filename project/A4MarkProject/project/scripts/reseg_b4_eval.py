"""Evaluation of the low-score re-segmentation on B4 (C5 v1, C5 v2 chain, Foot3D Multiview): the three gates of the decision thread.

Inputs are the runs of the rule folders `derived/c5/b4/reseg/out/{c5,c5_v2,foot3d}/rule_{A,B,A_all,B_all}`:

    c5_b4_fl_views.py --inputs <folder> --full-only --out <S>/c5_<rule>          point estimates of the 12 groups (reproduce raw_estimate of derived/c5/b4/sam exactly)
    c5_b4_fl_views.py --inputs <folder> --out <S>/lovo_<rule>                   the same plus leave-one-view-out
    b4_run_c5.py --masks sam --mc 40 --no-components --inputs <folder>          full B4 entries (bounds_only, flags, interval): <S>/full_c5_<rule>, <S>/full_c5_v2_<rule>
    b4_eval_foot3d.py --kinds sam --mc 4 --no-components --inputs <folder>      <S>/f3d_<rule>/<case>_sam.json  (+ <S>/f3d_A_scoreonly: rule A without the anomaly-triggered view)

Gates (decision thread, 2026-10-17 10:16), all three must hold for rule A:
  1. within-foot SD of FL over the 11 point groups of the baseline <= 0.8 x baseline (2.12 -> 1.70);
  2. within-foot SD of FW rises by <= 10 %;
  3. Foot3D, 14 cases: the median absolute error of FL and of FW against the scan truth rises by <= 0.3 mm.
Rule B and the controls (A_all, B_all) are reported, not judged.

    python scripts/reseg_b4_eval.py --data <data> --runs <S> --out-json <file> --report <file>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_b4_fl_variance import foot_of, sd_ci, within  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
RULES = ('A', 'B', 'A_all', 'B_all')
GATE_FL, GATE_FW, GATE_ERR = 0.20, 0.10, 0.3
LOW = 0.8


def jl(path):
    return json.load(open(path))


def sd_of(groups, getter):
    sd, df, dev = within(groups, getter)
    lo, hi = sd_ci(sd, df)
    return dict(sd=sd, df=df, ci=[lo, hi], dev=dev)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float('nan')


def view_table(data, sub, rules):
    """Per view: current score and trigger, and the score under each rule (from masks_sam_leg_views.json of the rule folders)."""
    base = jl(os.path.join(data, {'c5': 'derived/c5/b4_inputs', 'c5_v2': 'derived/c5/v2/b4_inputs', 'foot3d': 'derived/c2_foot3d/b4_inputs'}[sub], 'masks_sam_leg_views.json'))
    pool = jl(os.path.join(data, 'derived/c5/b4/reseg/out', sub, 'pool.json'))
    out = {}
    for v, p in pool.items():
        if not p.get('triggers'):
            continue
        row = dict(trigger=p['triggers'], current_score=base[v]['sam_score'], unsupported_share=p['unsupported_share'])
        for r in rules:
            m = jl(os.path.join(data, 'derived/c5/b4/reseg/out', sub, f'rule_{r}', 'masks_sam_leg_views.json'))[v]
            row[r] = dict(score=m['sam_score'], config=m.get('reseg', {}).get('config'), changed=m.get('reseg', {}).get('changed'))
        out[v] = row
    return out


def group_of(v):
    return v.rsplit('/', 1)[0]


# ------------------------------------------------------------------------------------------------------ C5
def c5_section(data, runs, sub, prefix, base_dm):
    """`prefix` = 'c5' or 'v2' (fast-path folders), `sub` = reseg sub folder."""
    fast = {k: jl(os.path.join(runs, f'{prefix}_{k}', 'views.json')) for k in ('base',) + RULES}
    full = {'base': base_dm}
    for k in ('A', 'B'):
        for folder in (f'full_{sub}_{k}', f'comp_v2_{k}' if sub == 'c5_v2' else None):          # c5_v2: the runs with the Monte-Carlo components (mc 40) are the ones used
            if folder and os.path.exists(os.path.join(runs, folder, 'direct_measurements.json')):
                full[k] = jl(os.path.join(runs, folder, 'direct_measurements.json'))
                if folder.startswith('comp_'):
                    break
    groups = sorted(fast['base'])
    pg = [g for g in groups if not base_dm[g]['direct']['FL']['bounds_only']]
    res = dict(groups=groups, point_groups=pg, variants={})
    for k, F in fast.items():
        FL = {g: F[g]['runs']['full']['FL'] for g in groups}
        FW = {g: F[g]['runs']['full']['FW'] for g in groups}
        res['variants'][k] = dict(FL=FL, FW=FW, fl=sd_of(pg, lambda g: FL[g]), fw=sd_of(pg, lambda g: FW[g]),
                                  flags={g: F[g]['runs']['full']['flags'] for g in groups})
        if k in full:
            ent = {g: full[k][g]['direct'] for g in groups}
            res['variants'][k]['bounds_only'] = {g: bool(e['FL']['bounds_only']) for g, e in ent.items()}
            res['variants'][k]['entry_flags'] = {g: list(e['FL']['flags']) for g, e in ent.items()}
            res['variants'][k]['entry_raw'] = {g: [e['FL']['raw_estimate'], e['FW']['raw_estimate']] for g, e in ent.items()}
            res['variants'][k]['interval_FL'] = {g: [e['FL'].get('lower'), e['FL'].get('upper')] for g, e in ent.items()}
            res['variants'][k]['interval_FW'] = {g: [e['FW'].get('lower'), e['FW'].get('upper')] for g, e in ent.items()}
            pg_k = [g for g in groups if not ent[g]['FL']['bounds_only']]
            res['variants'][k]['pg_own'] = pg_k
            res['variants'][k]['fl_own'] = sd_of(pg_k, lambda g: ent[g]['FL']['raw_estimate'])
            res['variants'][k]['fw_own'] = sd_of(pg_k, lambda g: ent[g]['FW']['raw_estimate'])
    return res


def gates_c5(res):
    b = res['variants']['base']
    out = {}
    for k in RULES:
        v = res['variants'][k]
        out[k] = dict(fl_sd=v['fl']['sd'], fl_ratio=v['fl']['sd'] / b['fl']['sd'], fw_sd=v['fw']['sd'], fw_ratio=v['fw']['sd'] / b['fw']['sd'],
                      gate1=bool(v['fl']['sd'] <= (1 - GATE_FL) * b['fl']['sd']), gate2=bool(v['fw']['sd'] <= (1 + GATE_FW) * b['fw']['sd']))
    return out


def lovo_section(runs, groups_pg):
    """Pull of each view on FL (full - without_view), SD of the pull and its within-foot correlation with the FL deviation, per variant."""
    out = {}
    for k in ('base',) + RULES:
        p = os.path.join(runs, f'lovo_{k}', 'views.json')
        if not os.path.exists(p):
            continue
        V = jl(p)
        FL = {g: V[g]['runs']['full']['FL'] for g in groups_pg}
        _, _, dev = within(groups_pg, lambda g: FL[g])
        rec = {}
        for v in VIEWS:
            pull = {g: V[g]['runs']['full']['FL'] - V[g]['runs'][f'without_{v}']['FL'] for g in groups_pg}
            gs = [g for g in groups_pg if g in dev]
            # within-foot centred pull
            feet = {}
            for g in gs:
                feet.setdefault(foot_of(g), []).append(g)
            pc = {}
            for f, ggs in feet.items():
                m = np.mean([pull[g] for g in ggs])
                for g in ggs:
                    pc[g] = pull[g] - m
            rec[v] = dict(mean=float(np.mean(list(pull.values()))), sd=float(np.std(list(pull.values()), ddof=1)), corr_within=corr([pc[g] for g in gs], [dev[g] for g in gs]),
                          within_sd=within(groups_pg, lambda g: pull[g])[0])
        hull = within(groups_pg, lambda g: V[g]['runs']['full']['hull_FL'])[0]
        rec['hull_fl_within_sd'] = float(hull)
        under = {v: int(sum(any('underconstrained' in x for x in V[g]['runs'][f'without_{v}']['flags']) for g in groups_pg)) for v in VIEWS}
        rec['underconstrained_without'] = under
        out[k] = rec
    return out


def lowcount_regression(res, vt, rule, pg):
    """The clue of the spread report: within-foot regression of FL on the number of low-score views of the group (before: baseline counts; after rule: counts under the rule)."""
    from c5_b4_fl_variance import within_regression
    cnt_b = {g: sum(1 for v, r in vt.items() if group_of(v) == g and r['current_score'] < LOW) for g in pg}
    out = {}
    FL = res['variants']['base']['FL']
    out['before'] = within_regression(pg, lambda g: FL[g], lambda g: cnt_b[g])
    return out



def c5_extra(c5, vt):
    """Trigger gap (do the groups without a triggered view stay the longest of their foot?), leave-one-group-out SDs, rescued views."""
    from c5_b4_fl_variance import within_regression
    pg = c5['point_groups']
    trig = {g: [v.rsplit('/', 1)[1] for v in vt if group_of(v) == g] for g in c5['groups']}
    ind = {g: float(len(trig[g]) > 0) for g in pg}
    out = dict(rescued={}, gap={}, slope={}, loo={})
    for r in ('A', 'B'):
        ok = [v for v, row in vt.items() if row[r]['score'] >= LOW]
        out['rescued'][r] = dict(n=len(ok), of=len(vt), views=ok)
    feet = {}
    for g in pg:
        feet.setdefault(foot_of(g), []).append(g)
    for k in ('base', 'A', 'B', 'A_all', 'B_all'):
        v = c5['variants'][k]
        gap = {}
        for f, gs in feet.items():
            nt = [g for g in gs if not trig[g]]
            tt = [g for g in gs if trig[g]]
            if nt and tt:
                gap[f] = dict(FL=float(np.mean([v['FL'][g] for g in nt]) - np.mean([v['FL'][g] for g in tt])), FW=float(np.mean([v['FW'][g] for g in nt]) - np.mean([v['FW'][g] for g in tt])))
        out['gap'][k] = gap
        if any(ind.values()) and not all(ind.values()):
            out['slope'][k] = {q: within_regression(pg, lambda g, q=q: v[q][g], lambda g: ind[g]) for q in ('FL', 'FW')}
    for k in ('A', 'B', 'A_all'):
        rows = {}
        for drop in pg:
            rest = [g for g in pg if g != drop]
            b = c5['variants']['base']
            vk = c5['variants'][k]
            rows[drop] = dict(fl_base=within(rest, lambda g: b['FL'][g])[0], fl=within(rest, lambda g: vk['FL'][g])[0],
                              fw_base=within(rest, lambda g: b['FW'][g])[0], fw=within(rest, lambda g: vk['FW'][g])[0])
        out['loo'][k] = rows
    return out

# ------------------------------------------------------------------------------------------------------ Foot3D
def f3d_section(runs, data):
    names = ['base', 'A', 'A_scoreonly', 'B', 'A_all', 'B_all']
    recs = {}
    for k in names:
        d = os.path.join(runs, f'f3d_{k}')
        if not os.path.isdir(d):
            continue
        recs[k] = {}
        for f in sorted(os.listdir(d)):
            if f.endswith('_sam.json'):
                r = jl(os.path.join(d, f))
                if 'error' not in r:
                    recs[k][r['sid']] = r
    sids = sorted(recs['base'])
    changed = {}
    mv = jl(os.path.join(data, 'derived/c5/b4/reseg/out/foot3d/rule_A/masks_sam_leg_views.json'))
    for v, m in mv.items():
        if m.get('reseg', {}).get('changed'):
            changed.setdefault(v.split('/')[0], []).append(v.split('/')[1])
    out = dict(sids=sids, changed_views_A=changed, variants={})

    def usable(r, q):
        d = r['direct'][q]
        # a case with the B4 `mask_anomaly` QC flag is not a usable point estimate either (the QC denies it; 0042 gives a nonsense length when only its bounds flags change)
        return bool(np.isfinite(d['raw_estimate']) and not d['bounds_only'] and 'mask_anomaly' not in r['direct']['qc']['flags'])
    use = {k: {q: {s for s in sids if s in R and usable(R[s], q)} for q in ('FL', 'FW')} for k, R in recs.items()}
    common = {k: {q: sorted(use['base'][q] & use[k][q]) for q in ('FL', 'FW')} for k in recs}
    for k, R in recs.items():
        e = {q: {s: (R[s]['direct'][q]['raw_estimate'] - R[s]['truth'][q]) if s in use[k][q] else float('nan') for s in sids if s in R} for q in ('FL', 'FW')}
        ent = {s: dict(bounds_only=[q for q in ('FL', 'FW') if s not in use[k][q]], flags=sorted(set(R[s]['direct']['FL']['flags']) | set(R[s]['direct']['FW']['flags']) | (set(R[s]['direct']['qc']['flags']) - {'uncalibrated'})),
                       raw=[R[s]['direct']['FL']['raw_estimate'], R[s]['direct']['FW']['raw_estimate']]) for s in sids if s in R}
        row = dict(err=e, entry=ent, usable={q: sorted(use[k][q]) for q in use[k]}, common_with_base=common[k])
        for q in ('FL', 'FW'):
            for lab, ss in (('use', sorted(use[k][q])), ('common', common[k][q]), ('changed', [s for s in common[k][q] if s in changed]),
                            ('inf14', sids), ('inf14_changed', [s for s in sids if s in changed])):
                x = np.array([abs(e[q][s]) if (s in e[q] and np.isfinite(e[q][s])) else np.inf for s in ss])
                xs = np.array([e[q][s] for s in ss if s in e[q] and np.isfinite(e[q][s])])
                row[f'{q}_{lab}'] = dict(n=int(len(ss)), n_usable=int(len(xs)), median_abs=float(np.median(x)) if len(x) else float('nan'), mean=float(xs.mean()) if len(xs) else float('nan'),
                                          sd=float(xs.std(ddof=1)) if len(xs) > 1 else float('nan'), rms=float(np.sqrt((xs ** 2).mean())) if len(xs) else float('nan'),
                                          within2=int((np.abs(xs) <= 2).sum()))
        out['variants'][k] = row
    b = out['variants']['base']
    for k in out['variants']:
        if k == 'base':
            continue
        o = out['variants'][k]
        o['delta_median_abs'] = {}
        for q in ('FL', 'FW'):
            o['delta_median_abs'][f'{q}_common'] = o[f'{q}_common']['median_abs'] - float(np.median([abs(b['err'][q][s]) for s in common[k][q]])) if common[k][q] else float('nan')
            o['delta_median_abs'][f'{q}_own'] = o[f'{q}_use']['median_abs'] - b[f'{q}_use']['median_abs']
            o['delta_median_abs'][f'{q}_inf14'] = o[f'{q}_inf14']['median_abs'] - b[f'{q}_inf14']['median_abs']
            cs = [s for s in common[k][q] if s in changed]
            o['delta_median_abs'][f'{q}_changed'] = (float(np.median([abs(o['err'][q][s]) for s in cs])) - float(np.median([abs(b['err'][q][s]) for s in cs]))) if cs else float('nan')
        # gate 3: like-for-like (cases with a point estimate in both), both quantities
        o['gate3'] = bool(all(o['delta_median_abs'][f'{q}_common'] <= GATE_ERR for q in ('FL', 'FW')))
        o['gate3_alt'] = bool(all(o['delta_median_abs'][f'{q}_own'] <= GATE_ERR and o['delta_median_abs'][f'{q}_inf14'] <= GATE_ERR for q in ('FL', 'FW')))
        o['case_delta'] = {q: {s: (abs(o['err'][q][s]) - abs(b['err'][q][s])) for s in common[k][q]} for q in ('FL', 'FW')}
    return out


# ------------------------------------------------------------------------------------------------------ report
def fmt(x, n=2):
    return f'{x:.{n}f}'


def tables(c5, c5v2, lov, f3, vt, vt2, vt3, g):
    L = []
    pg = c5['point_groups']
    B = c5['variants']['base']
    L += ['## C5 v1：11 个点估计组的组内 SD（足长、足宽）', '', f'基线 = 现行 SAM 掩膜（`derived/c5/b4/sam`，本次重算与存档 raw_estimate 逐组一致）；df = {B["fl"]["df"]}，95% 区间用卡方。', '',
          '| 读法 | FL 组内 SD | 95% 区间 | 比基线 | FW 组内 SD | 比基线 | 门槛 1（FL ≤ 0.8×基线） | 门槛 2（FW ≤ 1.1×基线） |', '|---|---|---|---|---|---|---|---|']
    for k, lab in (('base', '基线'), ('A', '规则 A（判）'), ('B', '规则 B（只报）'), ('A_all', 'A_all（对照）'), ('B_all', 'B_all（对照）')):
        v = c5['variants'][k]
        gg = g.get(k)
        L.append(f"| {lab} | {fmt(v['fl']['sd'])} | {fmt(v['fl']['ci'][0])}–{fmt(v['fl']['ci'][1])} | {v['fl']['sd'] / B['fl']['sd'] - 1:+.0%} | {fmt(v['fw']['sd'])} | {v['fw']['sd'] / B['fw']['sd'] - 1:+.0%} | "
                 + (f"{'过' if gg['gate1'] else '不过'} | {'过' if gg['gate2'] else '不过'} |" if gg else '— | — |'))
    L += ['']
    # per group
    L += ['### 逐组（规则 A 对基线）', '', '| 组 | 触发视图（分数：现行 → A） | FL 基线 | FL A | ΔFL | FW 基线 | FW A | ΔFW |', '|---|---|---|---|---|---|---|---|']
    A = c5['variants']['A']
    for gname in c5['groups']:
        trig = [f"{v.rsplit('/', 1)[1]} {r['current_score']:.2f}→{r['A']['score']:.2f}" for v, r in vt.items() if group_of(v) == gname]
        mark = '' if gname in pg else '（基线仅区间）'
        L.append(f"| {gname}{mark} | {'；'.join(trig) or '—'} | {fmt(B['FL'][gname], 1)} | {fmt(A['FL'][gname], 1)} | {A['FL'][gname] - B['FL'][gname]:+.2f} | {fmt(B['FW'][gname], 1)} | {fmt(A['FW'][gname], 1)} | {A['FW'][gname] - B['FW'][gname]:+.2f} |")
    L += ['']
    if 'bounds_only' in A:
        L += ['### 完整 B4 条目（含 QC）下的状态', '', '| 读法 | 点估计组数 | 仅区间组 | FL SD（自身点估计组） | FW SD |', '|---|---|---|---|---|']
        bo = [g_ for g_ in c5['groups'] if g_ not in pg]
        L.append(f"| 基线 | {len(pg)} | {', '.join(bo) or '—'} | {fmt(B['fl']['sd'])} | {fmt(B['fw']['sd'])} |")
        for k in ('A', 'B'):
            v = c5['variants'][k]
            if 'bounds_only' in v:
                L.append(f"| {k} | {len(v['pg_own'])} | {', '.join(g_ for g_ in c5['groups'] if v['bounds_only'][g_]) or '—'} | {fmt(v['fl_own']['sd'])} | {fmt(v['fw_own']['sd'])} |")
        L += ['']
    # lovo
    if lov:
        L += ['### 各视图对 FL 的拉动（全视图 − 去该视图）', '', '| 读法 | 视图 | 拉动均值 | 拉动 SD | 与 FL 偏差的组内相关 | 视觉外壳 FL 组内 SD |', '|---|---|---|---|---|---|']
        for k, lab in (('base', '基线'), ('A', 'A'), ('B', 'B'), ('A_all', 'A_all'), ('B_all', 'B_all')):
            if k not in lov:
                continue
            for i, v in enumerate(VIEWS):
                r = lov[k][v]
                L.append(f"| {lab if i == 0 else ''} | {v} | {r['mean']:+.2f} | {fmt(r['sd'])} | {r['corr_within']:+.2f} | {fmt(lov[k]['hull_fl_within_sd']) if i == 0 else ''} |")
        L += ['']
    # v2
    L += ['## C5 v2 链的三组（B4 完整条目，OpenCV 4.10，Monte Carlo N = 40）', '', '| 组 | 读法 | FL m_hat [L, U] | FW m_hat [L, U] | 仅区间 | 标志 |', '|---|---|---|---|---|---|']
    for gname in c5v2['groups']:
        for k in ('base', 'A', 'B'):
            v = c5v2['variants'][k]
            bo = v.get('bounds_only', {}).get(gname)
            iv, iw = v.get('interval_FL', {}).get(gname), v.get('interval_FW', {}).get(gname)
            L.append(f"| {gname} | {k} | {fmt(v['FL'][gname], 2)}{' [%.1f, %.1f]' % tuple(iv) if iv and iv[0] is not None else ''} | {fmt(v['FW'][gname], 2)}{' [%.1f, %.1f]' % tuple(iw) if iw and iw[0] is not None else ''} | "
                     f"{'—' if bo is None else ('是' if bo else '否')} | {', '.join(v.get('entry_flags', {}).get(gname, v['flags'][gname])) or '—'} |")
    L += ['']
    # extra
    ex = c5['extra']
    L += ['### 无触发视图的组是否仍是该脚最长', '', '各脚内：无触发视图的组的 FL（FW）均值 − 有触发视图的组均值，mm。', '', '| 脚 | 基线 FL | A FL | B FL | A_all FL | 基线 FW | A FW | B FW | A_all FW |', '|---|---|---|---|---|---|---|---|---|']
    feet = sorted(ex['gap']['base'])
    for f in feet:
        L.append(f"| {f} | " + ' | '.join(f"{ex['gap'][k][f]['FL']:+.2f}" for k in ('base', 'A', 'B', 'A_all')) + ' | ' + ' | '.join(f"{ex['gap'][k][f]['FW']:+.2f}" for k in ('base', 'A', 'B', 'A_all')) + ' |')
    L += ['', '组内回归（FL 对"该组有触发视图"的 0/1 指示，脚内中心化）：', '', '| 读法 | 斜率 mm | 脚内残差 SD | 解释方差 | 排列 p |', '|---|---|---|---|---|']
    for k in ex['slope']:
        r = ex['slope'][k]['FL']
        L.append(f"| {k} | {r['slope']:+.2f} | {r['resid_sd']:.2f} | {r['explained']:.0%} | {r['p']:.3f} |")
    L += ['', f"被救回的触发视图（新分数 ≥ 0.8）：A {ex['rescued']['A']['n']}/{ex['rescued']['A']['of']}，B {ex['rescued']['B']['n']}/{ex['rescued']['B']['of']}。", '',
          '### 留一组敏感性（去掉一组后的组内 SD，mm）', '', '| 去掉的组 | FL 基线 | FL A | FW 基线 | FW A |', '|---|---|---|---|---|']
    for g_, r in ex['loo']['A'].items():
        L.append(f"| {g_} | {r['fl_base']:.2f} | {r['fl']:.2f} | {r['fw_base']:.2f} | {r['fw']:.2f} |")
    L += ['']
    # f3d
    names = (('base', '基线'), ('A', '规则 A（含异常触发视图）'), ('A_scoreonly', '规则 A，仅重分割分数 <0.8 的视图'), ('B', '规则 B（只报）'), ('A_all', 'A_all（对照）'), ('B_all', 'B_all（对照）'))
    L += ['## Foot3D 14 例：对扫描真值的误差', '', '基线只有部分例有点估计（其余 B4 只给区间），门槛 3 在"基线与该读法都有点估计的例"上逐例同口径比（主口径）；另给"各自点估计例"和"无点估计按无穷大误差计入 14 例"两个口径。', '',
          '| 读法 | 点估计例数（FL / FW） | 同口径 FL 中位 | ΔFL | 同口径 FW 中位 | ΔFW | 各自例 ΔFL / ΔFW | 14 例口径 ΔFL / ΔFW | 门槛 3（主口径两量升 ≤ 0.3） |', '|---|---|---|---|---|---|---|---|---|']
    for k, lab in names:
        if k not in f3['variants']:
            continue
        v = f3['variants'][k]
        d = v.get('delta_median_abs')
        L.append(f"| {lab} | {v['FL_use']['n']} / {v['FW_use']['n']} | {fmt(v['FL_common']['median_abs'])}（{v['FL_common']['n']} 例） | {'—' if d is None else format(d['FL_common'], '+.2f')} | {fmt(v['FW_common']['median_abs'])}（{v['FW_common']['n']} 例） | {'—' if d is None else format(d['FW_common'], '+.2f')} | "
                 f"{'—' if d is None else format(d['FL_own'], '+.2f') + ' / ' + format(d['FW_own'], '+.2f')} | {'—' if d is None else format(d['FL_inf14'], '+.2f') + ' / ' + format(d['FW_inf14'], '+.2f')} | {'—' if d is None else ('过' if v['gate3'] else '不过')} |")
    L += ['', '带符号误差的均值与 RMS（各自点估计例，估计 − 真值，mm）：', '', '| 读法 | FL 均值 | FL RMS | FW 均值 | FW RMS |', '|---|---|---|---|---|']
    for k, lab in names:
        if k in f3['variants']:
            v = f3['variants'][k]
            L.append(f"| {lab} | {v['FL_use']['mean']:+.2f} | {v['FL_use']['rms']:.2f} | {v['FW_use']['mean']:+.2f} | {v['FW_use']['rms']:.2f} |")
    L += ['', '只看被规则 A 改动视图所在、且基线有点估计的例（同口径）：', '', '| 读法 | FL 例数 | ΔFL（中位） | FW 例数 | ΔFW（中位） |', '|---|---|---|---|---|']
    for k, lab in names:
        if k not in f3['variants'] or k == 'base':
            continue
        v = f3['variants'][k]
        d = v['delta_median_abs']
        L.append(f"| {lab} | {v['FL_changed']['n']} | {d['FL_changed']:+.2f} | {v['FW_changed']['n']} | {d['FW_changed']:+.2f} |")
    L += ['', '各读法下的"仅区间"例（FL / FW）：', '', '| 读法 | 仅区间的例 |', '|---|---|']
    for k, lab in names:
        if k in f3['variants']:
            v = f3['variants'][k]
            L.append(f"| {lab} | {', '.join(s_ + '(' + '/'.join(e['bounds_only']) + ')' for s_, e in v['entry'].items() if e['bounds_only']) or '—'} |")
    L += ['', '### 逐例（规则 A 对基线，带符号误差 = 估计 − 真值，mm）', '', '| 例 | 改动视图 | 基线 FL | A FL | 基线 FW | A FW |', '|---|---|---|---|---|---|']
    bv, av = f3['variants']['base'], f3['variants']['A']
    for s_ in f3['sids']:
        ch = ', '.join(f3['changed_views_A'].get(s_, [])) or '—'
        def f_(x):
            return '无点估计' if not np.isfinite(x) else format(x, '+.2f')
        L.append(f"| {s_} | {ch} | {f_(bv['err']['FL'][s_])} | {f_(av['err']['FL'][s_])} | {f_(bv['err']['FW'][s_])} | {f_(av['err']['FW'][s_])} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--runs', required=True, help='folder with the run outputs (see the module docstring)')
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--report', required=True)
    a = ap.parse_args()
    base_dm = jl(os.path.join(a.data, 'derived/c5/b4/sam/direct_measurements.json'))
    base_dm2 = jl(os.path.join(a.data, 'derived/c5/v2/b4/sam/direct_measurements.json'))
    vt0 = view_table(a.data, 'c5', RULES)
    c5 = c5_section(a.data, a.runs, 'c5', 'c5', base_dm)
    c5v2 = c5_section(a.data, a.runs, 'c5_v2', 'v2', base_dm2)
    g = gates_c5(c5)
    c5['extra'] = c5_extra(c5, vt0)
    lov = lovo_section(a.runs, c5['point_groups'])
    f3 = f3d_section(a.runs, a.data)
    vt = view_table(a.data, 'c5', RULES)
    vt2 = view_table(a.data, 'c5_v2', RULES)
    vt3 = view_table(a.data, 'foot3d', RULES)
    json.dump(dict(c5=c5, c5_v2=c5v2, gates_c5=g, lovo=lov, foot3d=f3, views_c5=vt, views_c5_v2=vt2, views_foot3d=vt3), open(a.out_json, 'w'), default=float, indent=1)
    L = tables(c5, c5v2, lov, f3, vt, vt2, vt3, g)
    open(a.report, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
