"""Decision table of the pinned tier (v2 item 4, kappa_pin = 0.25 mm half width for FL and FW, development sets only: Foot3D 14 / 13 cases and C5) against the recommended tier, by the five conditions fixed
before the runs (decision thread, 2026-10-19).  P01 is not part of it (post-hoc diagnostic only), P03 is sealed.

    python scripts/run_mvp_e1_eval.py --data <data> --out <dir> --tiers recommended pin            # Foot3D: sizes and Chamfer of both tiers (meshes in derived/c2_foot3d/mvp/<tier>/)
    python scripts/mvp_kappa_pin_decision.py --data <data> --e1 <dir>/e1_results.json --out <dir>/kappa_pin_decision.md [--base recommended] [--pin pin] [--c5-base recommended] [--c5-pin pin]

The C5 part reads `derived/c5/mvp/<tier>/summary.json` through `run_mvp_e2_eval.evaluate`; with a tier missing the C5 conditions are 'open' and the verdict is 'open' too.

Conditions (the pinned tier is adopted only if all hold):
  1  Foot3D, 14 cases: the number of cases with FL and FW both within 2 mm is not less than the recommended tier's (a fit stopped by the output check counts as a failure)
  2  Foot3D, cases with a mesh in both tiers: the median absolute error of FL and of FW is not worse than the recommended tier's by more than 0.3 mm
  3  Foot3D, 13 cases (0042 out, as in E1 / E1 v2): Chamfer (point-to-surface mean) increase of the pinned tier over the recommended one, paired mean, at most 0.3 mm
  4  C5, scope `no_unconverged` (the acceptance scope of E2): the pooled same-foot SD of FL and of FW is at most 1.1 times the recommended tier's each (C5 has about 6 degrees of freedom, so the sampling
     spread of an SD is 20-30 %: without the 10 % margin the noise would decide; the same 10 % as the criterion of b).  The scope `all` is listed beside it
  5  constraint-unmet (`mvp_constraint_unmet`) + dropped (`mvp_interval_conflict`: the point interval and the geometric bounds do not meet, the size falls back to the bounds) at most 10 % of the fits,
     in Foot3D (14) and in C5 (12) each.  Fits stopped by the output check are reported beside it (0042 is stopped in both tiers); they are not part of this share.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_mvp_e1_eval as E1  # noqa: E402
import run_mvp_e2_eval as E2  # noqa: E402

CASES = E1.CASES
C13 = [c for c in CASES if c != '0042']
SIZES = ('FL', 'FW')
MEDIAN_MAX_WORSE_MM = 0.3
CHAMFER_MAX_INCREASE_MM = E1.CHAMFER_MAX_INCREASE
UNMET_MAX = 0.10
SD_MAX_RATIO = 1.1
UNMET_PREFIXES = ('mvp_constraint_unmet', 'mvp_interval_conflict')


def merge_e1(paths):
    """rows of one or more `e1_results.json` (the tier columns `B_<tier>` of later files are added to the cases of the first)."""
    rows = None
    for p in paths:
        r = json.load(open(p, encoding='utf-8'))['rows']
        if rows is None:
            rows = r
            continue
        for c, row in r.items():
            rows.setdefault(c, row)
            rows[c].update({k: v for k, v in row.items() if k.startswith('B_')})
    return rows


def flagged(flags):
    return any(str(f).startswith(UNMET_PREFIXES) for f in flags)


def foot3d_tier(rows, tier, cases):
    """Counts of one tier on a set of cases: pass count, stopped fits, unmet / dropped fits, sizes errors."""
    k = f'B_{tier}'
    E = E1.errors(rows, k, None)
    return dict(n=len(cases), n_pass=int(sum(E1.pass_both(E[c]) for c in cases)), stopped=[c for c in cases if rows[c][k]['sizes'] is None],
                unmet=[c for c in cases if flagged(rows[c][k]['flags'])], E=E)


def foot3d_conditions(rows, base, pin):
    kb, kp = f'B_{base}', f'B_{pin}'
    for k in (kb, kp):
        missing = [c for c in CASES if k not in rows[c]]
        if missing:
            raise ValueError(f'tier column {k} is missing in the E1 results for {missing}')
    b14, p14 = foot3d_tier(rows, base, CASES), foot3d_tier(rows, pin, CASES)
    both = [c for c in CASES if rows[c][kb]['sizes'] is not None and rows[c][kp]['sizes'] is not None]
    med = {}
    for tier, t in ((base, b14), (pin, p14)):
        s = E1.col_stats([t['E'][c] for c in both])
        med[tier] = {q: s[q]['median_abs'] for q in SIZES}
    c13 = [c for c in C13 if E1.p2s(rows[c][kb]) is not None and E1.p2s(rows[c][kp]) is not None]
    d = [E1.p2s(rows[c][kp]) - E1.p2s(rows[c][kb]) for c in c13]
    dA = [E1.p2s(rows[c][kp]) - E1.p2s(rows[c]['A']) for c in c13 if rows[c].get('A') and rows[c]['A'].get('chamfer')]
    return dict(base=base, pin=pin, n_cases=len(CASES), pass_base=b14['n_pass'], pass_pin=p14['n_pass'], stopped_base=b14['stopped'], stopped_pin=p14['stopped'],
                unmet_base=b14['unmet'], unmet_pin=p14['unmet'], n_common=len(both), median_base=med[base], median_pin=med[pin],
                n_chamfer=len(c13), chamfer_mean_base=float(np.mean([E1.p2s(rows[c][kb]) for c in c13])) if c13 else None,
                chamfer_mean_pin=float(np.mean([E1.p2s(rows[c][kp]) for c in c13])) if c13 else None,
                chamfer_diff_mean=float(np.mean(d)) if d else None, chamfer_diff_median=float(np.median(d)) if d else None, chamfer_worse_than_0_3=int(np.sum(np.array(d) > CHAMFER_MAX_INCREASE_MM)) if d else 0,
                chamfer_diff_vs_A=float(np.mean(dA)) if dA else None)


def c5_conditions(res, base, pin):
    """From `run_mvp_e2_eval.evaluate` (or a dict of its shape)."""
    out = dict(base=base, pin=pin, scopes={})
    for sc in ('no_unconverged', 'all'):
        out['scopes'][sc] = {t: {q: res['columns'][f'B:{t}'][sc][q] for q in SIZES} for t in (base, pin)}
    for t in (base, pin):
        rows = res['mvp'][t]['rows']
        out[f'n_{t}'] = len(rows)
        out[f'unmet_{t}'] = [g for g, r in rows.items() if flagged(r['flags'])]
        out[f'stopped_{t}'] = [g for g, r in rows.items() if (r.get('output_check') or {}).get('implausible')]
    return out


def verdict(f3, c5):
    """List of (number, text, passed or None) and the overall verdict (True adopt, False not adopt, None open)."""
    L = []
    L.append((1, 'Foot3D 14 例：FL、FW 同时 ≤ 2 mm 的例数不少于推荐档', f"推荐 {f3['pass_base']} / {f3['n_cases']}，pin {f3['pass_pin']} / {f3['n_cases']}", f3['pass_pin'] >= f3['pass_base']))
    worse = {q: f3['median_pin'][q] - f3['median_base'][q] for q in SIZES}
    L.append((2, f"Foot3D 两档都有网格的 {f3['n_common']} 例：FL、FW 误差绝对值中位数比推荐档差不超过 {MEDIAN_MAX_WORSE_MM} mm",
              '；'.join(f"{q} {f3['median_base'][q]:.2f} → {f3['median_pin'][q]:.2f}（{worse[q]:+.2f}）" for q in SIZES), all(worse[q] <= MEDIAN_MAX_WORSE_MM for q in SIZES)))
    dm = f3['chamfer_diff_mean']
    L.append((3, f"Foot3D 13 例：Chamfer（点到面均值）比推荐档增加不超过 {CHAMFER_MAX_INCREASE_MM} mm（配对均值）",
              'Chamfer 缺' if dm is None else f"{f3['chamfer_mean_base']:.2f} → {f3['chamfer_mean_pin']:.2f}，配对差均值 {dm:+.2f}，中位 {f3['chamfer_diff_median']:+.2f}，变差 > 0.3 的例数 {f3['chamfer_worse_than_0_3']}",
              None if dm is None else dm <= CHAMFER_MAX_INCREASE_MM))
    if c5 is None:
        L.append((4, f'C5 `no_unconverged`：同脚组内 SD（FL、FW）各自不超过推荐档的 {SD_MAX_RATIO} 倍', 'C5 没有两档的结果', None))
        share_c5 = None
    else:
        sc = c5['scopes']['no_unconverged']
        ok = all(sc[c5['pin']][q]['sd'] <= SD_MAX_RATIO * sc[c5['base']][q]['sd'] for q in SIZES)
        L.append((4, f'C5 `no_unconverged`：同脚组内 SD（FL、FW）各自不超过推荐档的 {SD_MAX_RATIO} 倍',
                  '；'.join(f"{q} {sc[c5['base']][q]['sd']:.2f} → {sc[c5['pin']][q]['sd']:.2f}（{sc[c5['pin']][q]['sd'] / sc[c5['base']][q]['sd']:.2f} 倍）" for q in SIZES), ok))
        share_c5 = len(c5['unmet_' + c5['pin']]) / max(c5['n_' + c5['pin']], 1)
    share_f3 = len(f3['unmet_pin']) / f3['n_cases']
    txt = f"Foot3D pin {len(f3['unmet_pin'])} / {f3['n_cases']}（推荐 {len(f3['unmet_base'])}）"
    ok5 = share_f3 <= UNMET_MAX
    if c5 is not None:
        bt, pt = c5['base'], c5['pin']
        txt += f"；C5 pin {len(c5['unmet_' + pt])} / {c5['n_' + pt]}（推荐 {len(c5['unmet_' + bt])}）"
        ok5 = ok5 and share_c5 <= UNMET_MAX
    else:
        ok5 = None if share_f3 <= UNMET_MAX else False
    L.append((5, '约束未满足 + 约束丢弃（区间与几何界不相交）的拟合占比 ≤ 10 %（Foot3D、C5 各自）', txt, ok5))
    vals = [x[3] for x in L]
    return L, (False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True))


def markdown(f3, c5, L, ok):
    word = {True: '过', False: '不过', None: '待定'}
    head = {True: '采用 pin 档', False: '不采用 pin 档（保持推荐档）', None: '待定（缺数据）'}[ok]
    M = ['# κ_pin 判定表（v2 第 4 项，开发集）', '',
         f"对比：pin 档（FL、FW 的点区间半宽固定 0.25 mm）对推荐档。条件在跑之前由决策线程定下；P01 只作事后诊断，不进判定；P03 封存。", '',
         '| # | 条件 | 数字 | 结论 |', '|---|---|---|---|'] + [f'| {n} | {t} | {v} | {word[p]} |' for n, t, v, p in L] + ['', f'**判定：{head}。**', '',
         '## 补充', '',
         f"* Foot3D 被输出检查拦下（无网格，算失败）：推荐 {f3['stopped_base'] or '无'}；pin {f3['stopped_pin'] or '无'}。",
         f"* Foot3D 约束未满足或丢弃的例：推荐 {f3['unmet_base'] or '无'}；pin {f3['unmet_pin'] or '无'}。"]
    if f3['chamfer_diff_vs_A'] is not None:
        M.append(f"* Foot3D pin 档的 Chamfer 对现链路 A 的配对差均值 {f3['chamfer_diff_vs_A']:+.2f} mm（13 例，参考，不进条件）。")
    if c5 is not None:
        M += ['', '## C5 同脚组内 SD（mm，按自由度合并）', '', '| 口径 | 档 | FL SD（95 %） | FW SD（95 %） |', '|---|---|---|---|']
        for sc, d in c5['scopes'].items():
            for t, v in d.items():
                cells = []
                for q in SIZES:
                    lo, hi = E2.sd_interval(v[q]['sd'], v[q]['df'])
                    cells.append(f"{v[q]['sd']:.2f}（{lo:.2f}–{hi:.2f}）" if v[q]['df'] else '-')
                M.append(f"| {sc} | {t} | {cells[0]} | {cells[1]} |")
        bt, pt = c5['base'], c5['pin']
        M += ['', f"* C5 约束未满足或丢弃的组：推荐 {c5['unmet_' + bt] or '无'}；pin {c5['unmet_' + pt] or '无'}。",
              f"* C5 被输出检查拦下：推荐 {c5['stopped_' + bt] or '无'}；pin {c5['stopped_' + pt] or '无'}。"]
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--e1', nargs='+', required=True, help='e1_results.json of run_mvp_e1_eval.py (the tier columns of several files are merged)')
    ap.add_argument('--base', default='recommended')
    ap.add_argument('--pin', default='pin')
    ap.add_argument('--c5-base', default=None)
    ap.add_argument('--c5-pin', default=None)
    ap.add_argument('--out')
    a = ap.parse_args()
    f3 = foot3d_conditions(merge_e1(a.e1), a.base, a.pin)
    cb, cp = a.c5_base or a.base, a.c5_pin or a.pin
    try:
        c5 = c5_conditions(E2.evaluate(a.data, [cb, cp])[0], cb, cp)
    except (FileNotFoundError, KeyError) as e:
        print(f'C5 tiers {cb} / {cp} not available: {e!r}')
        c5 = None
    L, ok = verdict(f3, c5)
    text = '\n'.join(markdown(f3, c5, L, ok)) + '\n'
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text)
    print(text)


if __name__ == '__main__':
    main()
