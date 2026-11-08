"""E1 of the plan-A MVP (spec `方案A最小可行版_MVP规格`, section 4): MVP fits on the 14 Foot3D Multiview scenes against the current chain and B4 alone, sizes and Chamfer.

    python scripts/run_mvp_e1_eval.py --data <FootTriRecon-data> --out <dir> [--tiers tight recommended] [--n 40000]

Columns:  A = FOCUS_O_3v_multistart of the C2 report (the current chain: C9 multi-start + FOCUS-O, no constraint; same three views);
          B = MVP fit of a tier (`derived/c2_foot3d/mvp/<tier>/meshes/<case>.obj`, metres, dataset frame), sized here with the current measurement code (the local run used the v2.4 prototype);
          C = B4 alone (`derived/b4_mvp/mvp_direct_measurements.json`, point estimate m_hat; empty where B4 gave bounds only).
Truth: the GT scans of Foot3D Multiview, sized by the same code (C2 report's `GT`).  Chamfer: C2 protocol (z <= 100 mm, no sole faces, n samples per side, unaligned; point-to-surface mean as the main
number, ICP-aligned beside it).  Pre-set rule for the default tier (acceptance analysis plan): number of cases with FL and FW both within 2 mm, then the median error; the tiers must add at most 0.3 mm
Chamfer and leave at most 10 % of the fits with an unmet constraint.  14 cases are the primary set; 13 cases (without 0042, whose B4 has a mask anomaly and whose selected mesh is not a foot) beside it.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_c3_eval as c3  # noqa: E402
from measurement.chamfer import chamfer  # noqa: E402
from measurement.mvp_qc import output_check  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CASES = [f'{i:04d}' for i in range(35, 49)]
PASS_MM = 2.0
CHAMFER_MAX_INCREASE = 0.3
UNMET_MAX = 0.10
KEYS = ('FL', 'FW', 'BG', 'IG', 'IH')


def load_mm(path, scale):
    V, F = load_obj(path)
    return V * scale, F


def one(args):
    data, tier, case, side, n = args
    path = f'{data}/derived/c2_foot3d/mvp/{tier}/meshes/{case}.obj'
    if not os.path.exists(path):                      # a fit stopped by the output check (`mvp_output_implausible`) at packaging gives no mesh: a failure, nothing to size or measure
        return dict(case=case, tier=tier, sizes=None, flags=['mesh_missing'], chamfer=None, chamfer_icp=None, extent_mm=None)
    Vg, Fg = load_mm(f'{gt_root(data)}/{case}/mesh.obj', 1000.0)
    V, F = load_mm(path, 1000.0)
    rec = c3.process_mesh(V, F, side, False)
    return dict(case=case, tier=tier, sizes=rec['sizes'], flags=rec.get('flags', []), chamfer=chamfer(V, F, Vg, Fg, n=n, align=False), chamfer_icp=chamfer(V, F, Vg, Fg, n=n, align=True),
                extent_mm=[float(x) for x in np.ptp(V, axis=0)])


def p2s(rec, key='chamfer'):
    """Point-to-surface mean Chamfer of a result record, None when the fit gave no mesh."""
    return None if not rec or not rec.get(key) else rec[key]['p2s']['mean']


def pass_both(e):
    return e is not None and e.get('FL') is not None and e.get('FW') is not None and abs(e['FL']) <= PASS_MM and abs(e['FW']) <= PASS_MM


def col_stats(errs):
    """errs: list of dict(FL, FW) signed errors or None.  Returns count of cases with both within 2 mm, n, bias / median |e| / MAE / max |e| of FL and FW."""
    ok = [e for e in errs if e is not None and e.get('FL') is not None and e.get('FW') is not None]
    out = dict(n=len(ok), n_pass=int(sum(pass_both(e) for e in ok)))
    for k in ('FL', 'FW'):
        a = np.array([e[k] for e in ok], float)
        out[k] = dict(bias=float(a.mean()), median_abs=float(np.median(np.abs(a))), mae=float(np.abs(a).mean()), max_abs=float(np.abs(a).max())) if len(a) else None
    return out


def build(data, c2_path, tiers, n, workers):
    c2 = {r['sid']: r for r in json.load(open(c2_path))['rows']}
    b4 = json.load(open(f'{data}/derived/b4_mvp/mvp_direct_measurements.json'))
    rows = {c: dict(case=c, GT=c2[c]['GT']) for c in CASES}
    for c in CASES:
        r = c2[c]
        rows[c]['side'] = r['footedness_inferred']
        rows[c]['A'] = dict(sizes=r['FOCUS_O_3v_multistart'], chamfer=r['FOCUS_O_3v_multistart_chamfer'], chamfer_icp=r['FOCUS_O_3v_multistart_chamfer_icp'], flags=r.get('FOCUS_O_3v_multistart_flags', []))
    for tier in tiers:
        jobs = [(data, tier, c, rows[c]['side'], n) for c in CASES]
        with Pool(workers) as pool:
            res = pool.map(one, jobs)
        summ = json.load(open(f'{data}/derived/c2_foot3d/mvp/{tier}/summary.json'))
        g = {x['group']: x for x in summ['groups']}
        for r in res:
            row = rows[r['case']]
            row['B_' + tier] = dict(sizes=r['sizes'], chamfer=r['chamfer'], chamfer_icp=r['chamfer_icp'], flags=r['flags'] + g[r['case']]['flags'], extent_mm=r['extent_mm'], selected=g[r['case']]['selected'],
                                    converged=g[r['case']]['converged'], start_passed=next((x['passed'] for x in g[r['case']].get('starts', []) if x['name'] == g[r['case']]['selected']), None), constraints={k: {kk: v.get(kk) for kk in ('mode', 'm_hat', 'kappa', 'lo', 'hi', 'active', 'slack', 'violation', 'M_initial', 'M_final')}
                                                                                        for k, v in g[r['case']].get('constraints', {}).items()})
    return rows, b4


def b4_point(b4, case):
    """{FL, FW} point estimates (m_hat) of B4 alone for a Foot3D case; a size with bounds only is left out."""
    r = b4['cases'].get(f'foot3d/{case}')
    return {} if r is None else {k: r[k]['m_hat'] for k in ('FL', 'FW') if r.get(k) and r[k].get('m_hat') is not None}


def errors(rows, tier_key, b4):
    out = {}
    for c, r in rows.items():
        gt = r['GT']
        if tier_key == 'C':
            p = b4_point(b4, c) or {}
            out[c] = {k: p[k] - gt[k] for k in ('FL', 'FW') if p.get(k) is not None} or None
            if out[c] is not None and len(out[c]) < 2:
                out[c] = None
        else:
            s = r[tier_key]['sizes']
            out[c] = None if s is None else {k: s[k] - gt[k] for k in KEYS if k in s and k in gt}
    return out


def start_violation(row):
    """Largest FL / FW violation (mm, > 0 outside the interval) of the selected start of a result row, None where the row has no constraint record."""
    values = [c.get('violation') for k, c in (row.get('constraints') or {}).items() if k in ('FL', 'FW') and c.get('mode') in ('point', 'bounds') and c.get('violation') is not None]
    return max(values) if values else None


def output_check_section(rows, tier, E, b4):
    """Results with the output check (`mvp_output_implausible`, a method change after E1: beside the originals, which stay the main result).  A stopped fit gives no mesh: it is a failure (not within 2 mm) and has
    no error or Chamfer to average."""
    k = f'B_{tier}'
    chk = {c: (output_check(rows[c][k]['sizes'], rows[c][k].get('start_passed'), b4['cases'].get(f'foot3d/{c}'), start_violation_mm=start_violation(rows[c][k])) if rows[c][k]['sizes'] is not None else dict(implausible=True, reasons=['no_mesh'])) for c in CASES}
    stopped = [c for c in CASES if chk[c]['implausible']]
    L = [f'## 输出检查（`mvp_output_implausible`，事后改动，单列；{tier} 档）', '',
         '检查：FL、FW、FW/FL 超出成人足范围（UQ 极值放宽约 10%）；FL 或 FW 超过 B4 外壳上界 2 mm 以上（外壳可靠时）；选中起点未满足约束。任一项不过则不输出网格，按失败处理。', '',
         '被拦下的例：' + (', '.join(f"{c}（{'、'.join(chk[c]['reasons'])}）" for c in stopped) if stopped else '无'), '',
         '| 范围 | 通过（FL、FW 同时 ≤ 2 mm） | FL 中位 abs | FW 中位 abs | Chamfer p2s 均值 | 与 A 配对差均值 / 中位 / 变差 >0.3 的例数 |', '|---|---|---:|---:|---:|---|']
    for label, cases in (('14 例', CASES), ('13 例（去 0042）', [c for c in CASES if c != '0042'])):
        use = [c for c in cases if c not in stopped]
        s = col_stats([E[k][c] for c in use])
        npass = sum(pass_both(E[k][c]) for c in use)
        ch = [p2s(rows[c][k]) for c in use]
        d = [p2s(rows[c][k]) - p2s(rows[c]['A']) for c in use]
        L.append(f"| {label}（{len(cases) - len(use)} 例被拦，算失败） | {npass} / {len(cases)} | {s['FL']['median_abs']:.2f} | {s['FW']['median_abs']:.2f} | {np.mean(ch):.2f}（{len(use)} 例） | "
                 f"{np.mean(d):+.2f} / {np.median(d):+.2f} / {int(np.sum(np.array(d) > CHAMFER_MAX_INCREASE))} |")
    return L + ['']


def markdown(rows, tiers, b4):
    cols = ['A'] + [f'B_{t}' for t in tiers] + ['C']
    names = {'A': 'A 现链路（FOCUS-O 3 视图多起点）', 'C': 'C B4 单独'}
    names.update({f'B_{t}': f'B MVP {t}' for t in tiers})
    E = {k: errors(rows, k, b4) for k in cols}
    L = ['# E1：MVP 对现链路与 B4 单独（Foot3D 3 视图，14 例）', '',
         '尺寸误差 = 估计 − 扫描真值（mm），真值与 A、B 的尺寸都用当前测量代码量；Chamfer 照 C2 口径（z ≤ 100 mm、去鞋底面、每侧 40000 点、不对齐，点到面均值为主）。C 为 B4 直出点估计，B4 只给界的例子为空。', '']
    nine = [c for c in CASES if E['C'][c]]
    for label, cases in (('14 例（主）', CASES), ('13 例（去 0042）', [c for c in CASES if c != '0042']), (f'{len(nine)} 例（B4 单独有点估计的例子，三列同一批）', nine)):
        L += [f'## {label}', '', '| 列 | FL、FW 同时 ≤ 2 mm | FL 偏差 | FL 中位 abs | FL MAE | FL 最大 | FW 偏差 | FW 中位 abs | FW MAE | FW 最大 | Chamfer p2s 均值 | Chamfer 对齐后 | 与 A 配对差均值 / 中位 / 变差 >0.3 的例数（p2s） |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for k in cols:
            s = col_stats([E[k][c] for c in cases])
            ch = [p2s(rows[c][k]) for c in cases if k != 'C' and p2s(rows[c].get(k)) is not None]
            chi = [p2s(rows[c][k], 'chamfer_icp') for c in cases if k != 'C' and p2s(rows[c].get(k), 'chamfer_icp') is not None]
            d = [p2s(rows[c][k]) - p2s(rows[c]['A']) for c in cases if k not in ('A', 'C') and p2s(rows[c].get(k)) is not None]
            f = lambda x, key: f"{s[x][key]:+.2f}" if s[x] and key == 'bias' else (f"{s[x][key]:.2f}" if s[x] else '-')
            L.append(f"| {names[k]} | {s['n_pass']} / {s['n']} | {f('FL', 'bias')} | {f('FL', 'median_abs')} | {f('FL', 'mae')} | {f('FL', 'max_abs')} | {f('FW', 'bias')} | {f('FW', 'median_abs')} | {f('FW', 'mae')} | "
                     f"{f('FW', 'max_abs')} | {np.mean(ch):.2f} | {np.mean(chi):.2f} | {('%+.2f / %+.2f / %d' % (np.mean(d), np.median(d), int(np.sum(np.array(d) > CHAMFER_MAX_INCREASE)))) if d else '-'} |" if ch else
                     f"| {names[k]} | {s['n_pass']} / {s['n']} | {f('FL', 'bias')} | {f('FL', 'median_abs')} | {f('FL', 'mae')} | {f('FL', 'max_abs')} | {f('FW', 'bias')} | {f('FW', 'median_abs')} | {f('FW', 'mae')} | {f('FW', 'max_abs')} | - | - | - |")
        L.append('')
    for t in tiers:
        L += output_check_section(rows, t, E, b4)
    L += ['## 逐例（FL、FW 误差 mm；Chamfer 点到面均值 mm）', '', '| 例 | ' + ' | '.join(f'{names[k]} FL / FW' for k in cols) + ' | ' + ' | '.join(f'Chamfer {k}' for k in cols if k != 'C') + ' |',
          '|---|' + '---|' * (len(cols) + len(cols) - 1)]
    for c in CASES:
        cells = [f"{E[k][c]['FL']:+.2f} / {E[k][c]['FW']:+.2f}" if E[k][c] else '-' for k in cols]
        chs = [f"{p2s(rows[c][k]):.2f}" if p2s(rows[c].get(k)) is not None else '-' for k in cols if k != 'C']
        L.append(f'| {c} | ' + ' | '.join(cells) + ' | ' + ' | '.join(chs) + ' |')
    L += ['', '## 约束', '', '| 例 | 档 | 选中起点 | 收敛 | FL 约束作用 / 松弛 | FW 约束作用 / 松弛 | 标志 |', '|---|---|---|:---:|---|---|---|']
    for t in tiers:
        for c in CASES:
            b = rows[c]['B_' + t]
            cc = b['constraints']
            f = lambda k: (f"{'是' if cc[k]['active'] else '否'} / {cc[k]['slack']:+.2f}" if k in cc and cc[k].get('slack') is not None else '-')
            L.append(f"| {c} | {t} | {b['selected']} | {'是' if b['converged'] else '否'} | {f('FL')} | {f('FW')} | {', '.join(b['flags']) or '-'} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tiers', nargs='+', default=['tight'])
    ap.add_argument('--c2', default=os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json'))
    ap.add_argument('--n', type=int, default=40000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--report-only', action='store_true', help='rebuild the markdown from e1_results.json in --out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.report_only:
        saved = json.load(open(os.path.join(a.out, 'e1_results.json')))
        rows, a.tiers = saved['rows'], saved['tiers']
        for t in a.tiers:                                       # results saved before the output check carry no start record: read it from the summary
            g = {x['group']: x for x in json.load(open(f'{a.data}/derived/c2_foot3d/mvp/{t}/summary.json'))['groups']}
            for c in CASES:
                rows[c][f'B_{t}'].setdefault('start_passed', next((x['passed'] for x in g[c].get('starts', []) if x['name'] == g[c]['selected']), None))
        b4 = json.load(open(f'{a.data}/derived/b4_mvp/mvp_direct_measurements.json'))
    else:
        rows, b4 = build(a.data, a.c2, a.tiers, a.n, a.workers)
        json.dump(dict(tiers=a.tiers, n=a.n, rows=rows), open(os.path.join(a.out, 'e1_results.json'), 'w'), indent=1, default=float)
    L = markdown(rows, a.tiers, b4)
    open(os.path.join(a.out, 'e1_report.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
