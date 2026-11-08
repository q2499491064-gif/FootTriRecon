"""E1 of the MVP second version (spec section 9.4): the fits with the soft girth constraint on BG and IG_GB (`mvp/<v2 tier>`), Foot3D Multiview, same 14 cases, views and grounding as E1 of the first version.

    python scripts/run_mvp_v2_e1_eval.py --data <FootTriRecon-data> --out <dir> [--v1 tight] [--v2 v2_girth] [--reuse-e1 <e1_results.json>] [--workers 2] [--n 40000]

Columns (spec 9.4; the names of the spec):
  A   FIND alone         `FOCUS_O_3v_multistart` of the C2 report (the current chain, no constraint)
  B   MVP first version  `mvp/<v1>/meshes` (FL, FW constrained)
  B2  MVP second version `mvp/<v2>/meshes` (FL, FW and the soft girth constraints)
  C   regression centre G_hat alone (`derived/b4_mvp/mvp_girth_targets.json`: UQ fBW m1 with the B4 widths and heights; a girth number, no mesh)
Girth truth: the Foot3D scan with the 6.2a rule (`rule`, main for IG_GB and IG) and as measured on the open mesh (`orig`); BG as measured.  Two groundings of the same numbers:
  contact  the fit is lowered by its own contact height z_c before it is measured (the sheet of the real scene), truth in the f3d_eval frame (lowered by FLOOR); the main table;
  scene    fit and scan as they are in the dataset frame (the fits sink below z = 0 and are cut by it), truth the scan as it is; beside it.
Criteria of 9.4 (all must hold for B2 to enter the chain): BG and IG_GB RMS about 6 mm or less and clearly better than A (reported as the drop against A); IG_GB |bias| <= 3 mm (rule column); FL, FW MAE and
pass count not worse than B; Chamfer not more than 0.3 mm above B (13 cases, 0042 excluded: recorded deviation of the first version); `mvp_girth_dropped` and unmet constraints together <= 10 %.
Beside them: B2 against C (a v2 girth worse than the regression centre alone, spec 9.5), and the contract sigma by the rule of 9.3: max(sqrt(RMS_E1^2 + shared^2), sigma_G).
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import mvp_girth_offline_eval as G  # noqa: E402
import run_mvp_e1_eval as E1  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.mvp_qc import output_check  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from p0_girth_grounding import read_obj_bytes  # noqa: E402

CASES = E1.CASES
C13 = [c for c in CASES if c != '0042']
PLANES3 = ('BG', 'IG_GB', 'IG')
SHARED_MM = {'BG': 0.4 * 2.0, 'IG_GB': 0.4 * 1.9}               # spec 9.3: sigma_plane 0.4 mm times the coefficient of 6.4 (BG 2.0, IG_GB 1.9)
RMS_MAX, BIAS_MAX, CHAMFER_MAX, UNMET_MAX = 6.0, 3.0, 0.3, 0.10


def source(data, tier, case):
    """Where the fit of a column is: ('obj', path) or ('zip', archive, member); tier None = FIND alone (the C2 multistart selection, the E1 column A)."""
    if tier is None:
        return ('zip', f'{data}/derived/c2_foot3d/meshes_multistart_selected.zip', f'multistart_selected/{case}/mesh.obj')
    return ('obj', f'{data}/derived/c2_foot3d/mvp/{tier}/meshes/{case}.obj')


def load_source(src):
    """Vertices (mm), faces; None when the file is not there."""
    if src[0] == 'obj':
        if not os.path.exists(src[1]):
            return None
        V, F = load_obj(src[1])
    else:
        with zipfile.ZipFile(src[1]) as z:
            if src[2] not in z.namelist():
                return None
            V, F = read_obj_bytes(z.read(src[2]))
    return V * 1000.0, F


def girth_job(args):
    """Girths of one case: truth in both groundings (rule / orig), and of every source mesh in both groundings."""
    data, case, side, sources = args
    try:
        Vg, Fg = load_obj(f'{gt_root(data)}/{case}/mesh.obj')
        Vg = Vg * 1000.0
        out = dict(case=case, truth={}, fits={})
        for conv, shift in (('contact', G.FLOOR), ('scene', 0.0)):
            m = measure_foot(Vg - np.array([0.0, 0.0, shift]), Fg, footedness=side, open_bottom='auto')
            ob = m.get('open_bottom') or {}
            rim = ob.get('girth_rim') or {}
            out['truth'][conv] = {n: dict(rule=float(m[n]), orig=float(rim[n]) if n in rim else float(m[n])) for n in PLANES3}
        for name, src in sources.items():
            vf = load_source(src)
            if vf is None:
                out['fits'][name] = dict(error='no mesh')
                continue
            V, F = vf
            try:
                c = G.measure_fit(V, F, side)
                ms = measure_foot(V, F, footedness=side)
                out['fits'][name] = dict(contact={n: c[n] for n in PLANES3}, scene={n: float(ms[n]) for n in PLANES3}, FL=c['FL'], FW=c['FW'], z_c=c['z_c'])
            except Exception as e:                                                   # noqa: BLE001 - a mesh that cannot be measured is a failed case
                out['fits'][name] = dict(error=f'{type(e).__name__}: {e}'[:200])
        return out
    except Exception:                                                                # noqa: BLE001
        import traceback
        return dict(case=case, error=traceback.format_exc())


def stat(vals, truth, cases):
    return G.stat(vals, truth, cases)


def fm(s, k, signed=False):
    return '-' if not s.get('n') else (f'{s[k]:+.2f}' if signed else f'{s[k]:.2f}')


def build(data, out, v1, v2, n, workers, reuse):
    c2 = os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json')
    side = {r['sid']: r['footedness_inferred'] for r in json.load(open(c2))['rows']}
    tiers = [v1] + ([v2] if v2 != v1 else [])
    rows, b4 = None, None
    if reuse:
        saved = json.load(open(reuse))
        rows = saved['rows']
        have = set(saved['tiers'])
        todo = [t for t in tiers if t not in have]
        if todo:
            new_rows, b4 = E1.build(data, c2, todo, n, workers)
            for c in CASES:
                for t in todo:
                    rows[c][f'B_{t}'] = new_rows[c][f'B_{t}']
        else:
            b4 = json.load(open(f'{data}/derived/b4_mvp/mvp_direct_measurements.json'))
    else:
        rows, b4 = E1.build(data, c2, tiers, n, workers)
    json.dump(dict(tiers=tiers, n=n, rows=rows), open(os.path.join(out, 'e1_results.json'), 'w'), indent=1, default=float)
    # girths of the three meshes per case
    jobs = [(data, c, side[c], {'A': source(data, None, c), 'B': source(data, v1, c), 'B2': source(data, v2, c)}) for c in CASES]
    with Pool(workers) as pool:
        res = pool.map(girth_job, jobs)
    bad = [r for r in res if 'error' in r]
    for r in bad:
        print(r['case'], 'ERROR', r['error'][-400:])
    if bad:
        raise SystemExit(1)
    json.dump(res, open(os.path.join(out, 'girth_cases.json'), 'w'), indent=1)
    return rows, b4, res, tiers


def targets(data):
    return json.load(open(f'{data}/derived/b4_mvp/mvp_girth_targets.json'))


def estimates(res, tg):
    """column -> convention -> plane -> case -> value."""
    est = {}
    for r in res:
        c = r['case']
        for col in ('A', 'B', 'B2'):
            f = r['fits'][col]
            for conv in ('contact', 'scene'):
                for n in PLANES3:
                    est.setdefault(col, {}).setdefault(conv, {}).setdefault(n, {})[c] = None if 'error' in f else f[conv][n]
        for conv in ('contact', 'scene'):                          # C is a number in the f3d_eval frame: contact convention only
            for n in G.PLANES:
                p = tg['cases'][f'foot3d/{c}']['planes'][n]
                est.setdefault('C', {}).setdefault(conv, {}).setdefault(n, {})[c] = p['G_hat'] if conv == 'contact' else None
    return est


def truth_conv(res, conv, n, which):
    return {r['case']: r['truth'][conv][n][which] for r in res}


def girth_table(res, est, conv, cases, title, cols=('A', 'B', 'B2', 'C')):
    names = {'A': 'A FIND 单独', 'B': 'B MVP 第一版', 'B2': 'B2 MVP 第二版', 'C': 'C 回归中心 Ĝ 单独'}
    L = [f'**{title}**', '', '| 列 | 例数 | BG 偏差 | BG SD | BG RMS | IG_GB 偏差（规则后） | SD | RMS | IG_GB 偏差（原值） | RMS（原值） | IG 偏差（规则后） | RMS |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in cols:
        if c not in est or conv not in est[c] or not any(v is not None for v in est[c][conv]['BG'].values()):
            continue
        sb = stat(est[c][conv]['BG'], truth_conv(res, conv, 'BG', 'rule'), cases)
        sr = stat(est[c][conv]['IG_GB'], truth_conv(res, conv, 'IG_GB', 'rule'), cases)
        so = stat(est[c][conv]['IG_GB'], truth_conv(res, conv, 'IG_GB', 'orig'), cases)
        if 'IG' in est[c][conv] and any(v is not None for v in est[c][conv]['IG'].values()):
            si = stat(est[c][conv]['IG'], truth_conv(res, conv, 'IG', 'rule'), cases)
            ig = f"{fm(si, 'bias', True)} | {fm(si, 'rmse')}"
        else:
            ig = '- | -'
        L.append(f"| {names[c]} | {sb['n']} | {fm(sb, 'bias', True)} | {fm(sb, 'sd')} | {fm(sb, 'rmse')} | {fm(sr, 'bias', True)} | {fm(sr, 'sd')} | {fm(sr, 'rmse')} | {fm(so, 'bias', True)} | {fm(so, 'rmse')} | {ig} |")
    return L + ['']


def size_chamfer_tables(rows, b4, v1, v2, cases_sets):
    k1, k2 = f'B_{v1}', f'B_{v2}'
    cols = ['A', k1] + ([k2] if v2 != v1 else [])
    names = {'A': 'A FIND 单独', k1: f'B MVP 第一版（{v1}）', k2: f'B2 MVP 第二版（{v2}）'}
    E = {k: E1.errors(rows, k, b4) for k in cols}
    L = []
    for label, cs in cases_sets:
        L += [f'**{label}**', '', '| 列 | FL、FW 同时 ≤ 2 mm | FL 偏差 | FL MAE | FW 偏差 | FW MAE | Chamfer p2s 均值 | 与 B 配对差：均值 / 中位 / 变差 >0.3 的例数 |', '|---|---|---:|---:|---:|---:|---:|---|']
        for k in cols:
            s = E1.col_stats([E[k][c] for c in cs])
            ch = [rows[c][k]['chamfer']['p2s']['mean'] for c in cs]
            if k in (k2,) and v2 != v1:
                d = [rows[c][k2]['chamfer']['p2s']['mean'] - rows[c][k1]['chamfer']['p2s']['mean'] for c in cs]
                dtxt = '%+.2f / %+.2f / %d' % (np.mean(d), np.median(d), int(np.sum(np.array(d) > E1.CHAMFER_MAX_INCREASE)))
            else:
                dtxt = '-'
            L.append(f"| {names[k]} | {s['n_pass']} / {s['n']} | {s['FL']['bias']:+.2f} | {s['FL']['mae']:.2f} | {s['FW']['bias']:+.2f} | {s['FW']['mae']:.2f} | {np.mean(ch):.2f} | {dtxt} |")
        L.append('')
    return L, E


CONV_FLAG_MM = 1.0


def convention_table(res, col='B2', planes=('BG', 'IG_GB')):
    """Contact-surface minus scene value of the fit's own girths per case (the fit sinks below z = 0 and is cut by it: how much the grounding convention moves the number); flagged when it exceeds 1 mm
    (decision thread).  Returns the markdown lines and the number of flagged case-planes."""
    L = ['| 例 | 接触面 z_c（mm） | ' + ' | '.join(f'{n}：接触面 − 场景' for n in planes) + ' | 标志 |', '|---|---:|' + '---:|' * len(planes) + '---|']
    nflag = 0
    for r in res:
        f = r['fits'][col]
        if 'error' in f:
            L.append(f"| {r['case']} | - | " + ' | '.join('-' for _ in planes) + ' | 网格量不出 |')
            continue
        d = {n: f['contact'][n] - f['scene'][n] for n in planes}
        flag = [n for n in planes if abs(d[n]) > CONV_FLAG_MM]
        nflag += len(flag)
        L.append(f"| {r['case']} | {f['z_c']:+.1f} | " + ' | '.join(f'{d[n]:+.2f}' for n in planes) + f" | {'接地口径差 > 1 mm：' + '、'.join(flag) if flag else '-'} |")
    return L, nflag


def constraint_lines(rows, v2):
    k = f'B_{v2}'
    L = ['| 例 | 选中起点 | 收敛 | 围度约束 BG：作用 / 松弛 | IG_GB：作用 / 松弛 | FL / FW 约束作用 | 标志 |', '|---|---|:---:|---|---|---|---|']
    dropped = unmet = 0
    for c in CASES:
        b = rows[c][k]
        cc = b['constraints']
        f = lambda n: (f"{'是' if cc[n]['active'] else '否'} / {cc[n]['slack']:+.2f}" if n in cc and cc[n].get('slack') is not None else '-')
        fl = ', '.join(f"{n}:{'是' if cc[n]['active'] else '否'}" for n in ('FL', 'FW') if n in cc) or '-'
        has_drop = any(x.startswith('mvp_girth_dropped') for x in b['flags'])
        has_unmet = any(x.startswith('mvp_constraint_unmet') for x in b['flags'])
        dropped += has_drop
        unmet += has_unmet
        L.append(f"| {c} | {b['selected']} | {'是' if b['converged'] else '否'} | {f('BG')} | {f('IG_GB')} | {fl} | {', '.join(b['flags']) or '-'} |")
    return L, dropped, unmet


def markdown(rows, b4, res, tiers, tg, v1, v2):
    est = estimates(res, tg)
    L = ['# E1（第二版）：MVP 加围度软约束 对 FIND 单独、第一版、回归中心单独（Foot3D 3 视图）', '',
         f'B = 第一版（`{v1}`），B2 = 第二版（`{v2}`）。误差 = 估计 − 扫描真值（mm）。围度真值：BG 按实测；IG_GB、IG 取规则后（规格 v2.5 6.2a）为主栏，原值（开口网格 v2.4）并列。'
         '围度两种接地口径：接触面（拟合按自己的接触高度下降再量；真值在 f3d_eval 帧）为主表，场景（原样，拟合下沉被地面截）并列。C 只有接触面口径（它是一个围度数）。', '']
    sets = (('14 例（主）', CASES), ('13 例（去 0042）', C13))
    for label, cs in sets:
        L += [f'## {label}', '']
        L += girth_table(res, est, 'contact', cs, '围度，接触面口径（主）')
        L += girth_table(res, est, 'scene', cs, '围度，场景口径（并列；C 不适用）', cols=('A', 'B', 'B2'))
    L += ['## FL、FW 与 Chamfer', '']
    tl, E = size_chamfer_tables(rows, b4, v1, v2, sets)
    L += tl
    # output check of B and B2
    stopped = {}
    for t in tiers:
        chk = {c: output_check(rows[c][f'B_{t}']['sizes'], rows[c][f'B_{t}'].get('start_passed'), b4['cases'].get(f'foot3d/{c}')) for c in CASES}
        stopped[t] = [c for c in CASES if chk[c]['implausible']]
    L += ['`mvp_output_implausible` 拦下的例：' + '；'.join(f"{t}：{', '.join(stopped[t]) or '无'}" for t in tiers), '']
    ct, nflag = convention_table(res)
    L += ['## 接地口径差（第二版网格自己的围度：接触面 − 场景）', '', f'拟合网格没有地面项，比数据集地面低几毫米（接触高度 z_c），按 z = 0 量会被地面截；接触面口径把网格抬到自己的足底线再量。两个口径的差超过 {CONV_FLAG_MM:.0f} mm 打标志：{nflag} / {2 * len(CASES)} 个（例，平面）。', ''] + ct + ['']
    # constraint records
    cl, dropped, unmet = constraint_lines(rows, v2)
    L += ['## 约束与收敛（第二版）', '', f'`mvp_girth_dropped` {dropped} 例，`mvp_constraint_unmet` {unmet} 例，合计 {dropped + unmet} / {len(CASES)}（线：≤ 10 %，两项按例并集计会更少，这里按例数相加偏保守）。', ''] + cl + ['']
    # criteria on 13 cases
    k1, k2 = f'B_{v1}', f'B_{v2}'
    tr = {n: truth_conv(res, 'contact', n, 'rule') for n in G.PLANES}
    sB2 = {n: stat(est['B2']['contact'][n], tr[n], C13) for n in G.PLANES}
    sA = {n: stat(est['A']['contact'][n], tr[n], C13) for n in G.PLANES}
    sC = {n: stat(est['C']['contact'][n], tr[n], C13) for n in G.PLANES}
    sB = {n: stat(est['B']['contact'][n], tr[n], C13) for n in G.PLANES}
    e_b, e_b2 = E1.col_stats([E[k1][c] for c in C13]), E1.col_stats([E[k2][c] for c in C13])
    d = [rows[c][k2]['chamfer']['p2s']['mean'] - rows[c][k1]['chamfer']['p2s']['mean'] for c in C13]
    rms_ok = all(sB2[n]['rmse'] <= RMS_MAX for n in G.PLANES)
    drop = {n: 100 * (1 - sB2[n]['rmse'] / sA[n]['rmse']) for n in G.PLANES}
    bias_ok = abs(sB2['IG_GB']['bias']) <= BIAS_MAX
    size_ok = e_b2['n_pass'] >= e_b['n_pass'] and e_b2['FL']['mae'] <= e_b['FL']['mae'] + 1e-9 and e_b2['FW']['mae'] <= e_b['FW']['mae'] + 1e-9
    ch_ok = float(np.mean(d)) <= CHAMFER_MAX
    ur_ok = (dropped + unmet) / len(CASES) <= UNMET_MAX
    allok = rms_ok and bias_ok and size_ok and ch_ok and ur_ok
    L += ['## 接入判据（规格 9.4；13 例，围度接触面口径、规则后真值）', '', '| 判据 | 要求 | B2 | 结果 |', '|---|---|---|---|',
          f"| BG RMS | 约 6 mm 或更小，明显好于 A | {sB2['BG']['rmse']:.2f}（A {sA['BG']['rmse']:.2f}，降 {drop['BG']:.0f} %） | {'通过' if sB2['BG']['rmse'] <= RMS_MAX else '不通过'}（降幅参照：围度方案 2.4 的“降一半”） |",
          f"| IG_GB RMS | 同上 | {sB2['IG_GB']['rmse']:.2f}（A {sA['IG_GB']['rmse']:.2f}，降 {drop['IG_GB']:.0f} %） | {'通过' if sB2['IG_GB']['rmse'] <= RMS_MAX else '不通过'} |",
          f"| IG_GB 偏差 | 绝对值 ≤ 3 mm | {sB2['IG_GB']['bias']:+.2f} | {'通过' if bias_ok else '不通过'} |",
          f"| FL、FW 不劣于 B | 通过数、FL MAE、FW MAE | 通过 {e_b2['n_pass']}（B {e_b['n_pass']}），FL MAE {e_b2['FL']['mae']:.2f}（B {e_b['FL']['mae']:.2f}），FW MAE {e_b2['FW']['mae']:.2f}（B {e_b['FW']['mae']:.2f}） | {'通过' if size_ok else '不通过'} |",
          f"| Chamfer | 比 B 增加 ≤ 0.3 mm（13 例） | 配对差均值 {np.mean(d):+.2f}，中位 {np.median(d):+.2f} | {'通过' if ch_ok else '不通过'} |",
          f"| 丢弃与未满足 | 合计 ≤ 10 % | {dropped + unmet} / {len(CASES)} | {'通过' if ur_ok else '不通过'} |", '',
          f"**{'五条都满足：B2 可以接进流程。' if allok else '至少一条不满足：按规格 9.4，B2 不接进流程，围度仍只报精度。'}**", '',
          '## B2 对回归中心单独（规格 9.5 末条）', '', '| 平面 | B2 RMS / 偏差 | C RMS / 偏差 | B RMS / 偏差 | A RMS / 偏差 |', '|---|---|---|---|---|']
    for n in G.PLANES:
        L.append(f"| {n} | {sB2[n]['rmse']:.2f} / {sB2[n]['bias']:+.2f} | {sC[n]['rmse']:.2f} / {sC[n]['bias']:+.2f} | {sB[n]['rmse']:.2f} / {sB[n]['bias']:+.2f} | {sA[n]['rmse']:.2f} / {sA[n]['bias']:+.2f} |")
    worse = [n for n in G.PLANES if sB2[n]['rmse'] > sC[n]['rmse']]
    L += ['', ('B2 的围度 RMS 比 C 差的平面：' + '、'.join(worse) + '。决策线程的答复：契约围度必须与网格截面一致，不能简单“围度取回归”；改成与 FL、FW 一样用窄约束把网格围度贴到 Ĝ，再从网格量契约值（等本表出来再定）。') if worse else 'B2 在两个平面都不比 C 差。', '']
    # contract sigma by 9.3
    L += ['## 契约围度 σ（规格 9.3，E1 之后）', '', 'σ_契约 = max(√(RMS_E1² + 共享项²), σ_G)；RMS_E1 取 B2 的 13 例误差 RMS（规则后真值，围度接触面口径），共享项 = σ_plane 0.4 mm × 系数（BG 2.0，IG_GB 1.9）。偏差并入 σ（bias_mode = sigma），不写进 bias。', '',
          '| 平面 | RMS_E1 | 共享项 | σ_G | σ_契约 | E1 偏差 |', '|---|---:|---:|---:|---:|---:|']
    for n in G.PLANES:
        sg = tg['regression'][n]['sigma_G']
        sc = max(float(np.hypot(sB2[n]['rmse'], SHARED_MM[n])), sg)
        L.append(f"| {n} | {sB2[n]['rmse']:.2f} | {SHARED_MM[n]:.2f} | {sg:.2f} | {sc:.2f} | {sB2[n]['bias']:+.2f} |")
    return L + [''], dict(allok=allok, rms_ok=rms_ok, bias_ok=bias_ok, size_ok=size_ok, ch_ok=ch_ok, ur_ok=ur_ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--v1', default='tight')
    ap.add_argument('--v2', default='v2_girth')
    ap.add_argument('--reuse-e1', default=None, help='e1_results.json of a previous E1 run (tiers already in it are not recomputed)')
    ap.add_argument('--n', type=int, default=40000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--report')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, b4, res, tiers = build(a.data, a.out, a.v1, a.v2, a.n, a.workers, a.reuse_e1)
    L, verdict = markdown(rows, b4, res, tiers, targets(a.data), a.v1, a.v2)
    json.dump(verdict, open(os.path.join(a.out, 'verdict.json'), 'w'), indent=1)
    text = '\n'.join(L) + '\n'
    open(a.report or os.path.join(a.out, 'e1_v2_report.md'), 'w', encoding='utf-8').write(text)
    print(text)


if __name__ == '__main__':
    main()
