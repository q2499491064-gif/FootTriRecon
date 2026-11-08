"""MVP second version (girth soft constraints on BG and IG_GB), E1 on the 14 Foot3D Multiview cases against the first version: the admission criteria of spec section 9.4 (cloud, CPU, no fit is run).

    python scripts/mvp_v2_girth_e1_eval.py --data <FootTriRecon-data> --out <dir> [--report <md>] [--workers 2] [--n 40000]
    python scripts/mvp_v2_girth_e1_eval.py --data <FootTriRecon-data> --out <dir> --report <md> --report-only        # tables again from <dir>/*.json

Columns (spec 9.4, same 14 cases, same views, same grounding convention as the E1 of the first version):
  A0  FIND alone          the current chain (`meshes_multistart_selected`)
  B   first version       MVP tier `recommended` (FL, FW constraints only; the default tier)
  B2  second version      MVP tier `v2_girth` (the same plus the soft constraints on BG and IG_GB)
  C   regression centre   G_hat = a + b W + c H' (UQ fBW, model m1) with the W and H' that B4 measures on the SAM masks (the target of the constraint, `mvp_girth_targets.json`)
Girth (BG, IG_GB): the mesh in the contact-surface convention of the fit (lowered by its own plantar contact height, then measured as a closed mesh, `mvp_girth_offline_eval.measure_fit`), minus the scan in the
f3d_eval frame (lowered by 4.5 mm): BG as measured; IG_GB by the rule of spec 6.2a (main) and as measured on the open mesh (`girth_rim`, original), side by side.
FL, FW, Chamfer: `run_mvp_e1_eval` (sizes of the mesh in the dataset frame by the current measurement code, Chamfer C2 protocol: z <= 100 mm, point to surface, 40000 samples per side, unaligned), the
differences B2 - B paired per case.  `mvp_girth_dropped` and `mvp_constraint_unmet` are the flags of the local run (`summary.json` of the tier).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import mvp_girth_offline_eval as ofe  # noqa: E402
import run_mvp_e1_eval as e1  # noqa: E402
from girth_regression_r2 import load_multiview  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CASES = ofe.CASES
PLANES = ofe.PLANES
TIERS = ('recommended', 'v2_girth')
GIRTH_SOURCES = {'A0': ofe.SOURCES['A0'], 'B': ('obj', 'mvp/recommended/meshes', None), 'B2': ('obj', 'mvp/v2_girth/meshes', None)}
ofe.SOURCES.update(GIRTH_SOURCES)                  # `ofe.load_fit` reads the sources from the module of the offline evaluation
LABEL = {'A0': 'A0 FIND 单独（现链路）', 'B': 'B 第一版（推荐档，只约束 FL、FW）', 'B2': 'B2 第二版（加 BG、IG_GB 软约束）', 'C': 'C 回归中心 Ĝ 单独'}
RMS_MAX = 6.0                      # spec 9.4: girth RMS about 6 mm or less (an order of magnitude criterion)
BIAS_MAX = 3.0                     # spec 9.4: IG_GB |bias| (rule truth)
CHAMFER_MAX = 0.3                  # spec 9.4: Chamfer increase over B
DROP_MAX = 0.10                    # spec 9.4: mvp_girth_dropped and unmet together
SUNK_MM = 10.0                     # diagnostic: a v2 mesh whose plantar contact lies more than this much lower than that of the first version's mesh of the same case


def girth_job(args):
    data, sid, side = args
    try:
        V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
        V = V * 1000.0
        rec = dict(sid=sid, side=side, truth={}, fits={})
        m = measure_foot(V - np.array([0.0, 0.0, ofe.FLOOR]), F, footedness=side, open_bottom='auto')
        ob = m.get('open_bottom') or {}
        rim = ob.get('girth_rim') or {}
        rec['truth'] = {n: dict(rule=float(m[n]), orig=float(rim[n]) if n in rim else float(m[n])) for n in ('BG', 'IG', 'IG_GB')}
        rec['truth_size'] = dict(FL=float(m['FL']), FW=float(m['FW']))
        for src in GIRTH_SOURCES:
            lf = ofe.load_fit(data, src, sid)
            if lf is None:
                rec['fits'][src] = dict(error='no mesh')
                continue
            try:
                rec['fits'][src] = ofe.measure_fit(lf[0], lf[1], side)
            except Exception as e:                                                # noqa: BLE001 - a mesh that cannot be measured is a failed case, kept in the table
                rec['fits'][src] = dict(error=f'{type(e).__name__}: {e}'[:200])
        return rec
    except Exception:                                                             # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


def regression_centre(data):
    """G_hat of the regression on the B4 inputs of the SAM masks, per plane and case, and kappa per plane (spec 9.2): recomputed here, the targets of the local run are compared with it."""
    coef, _ = ofe.uq_coef(data)
    sig = ofe.sigma_reg(data)
    e3 = json.load(open(os.path.join(data, 'derived', 'b4_heights', 'height_e3.json')))
    mv = load_multiview(f'{data}/derived/b4_heights/f3d_eval', e3, 'default')
    est = {n: {x['sid']: float(coef[n] @ np.array([1.0, x['W'], x['Hp']])) for x in mv['sam'][n]} for n in PLANES}
    return est, {n: float(ofe.kappa(sig, n)[0]) for n in PLANES}


def local_targets(data):
    """The constraint records of the v2_girth run: G_hat, kappa, final girth of the fit's own operator, activity / slack, flags per case."""
    s = json.load(open(f'{data}/derived/c2_foot3d/mvp/v2_girth/summary.json'))
    out = {}
    for g in s['groups']:
        c = g['constraints']
        out[g['group']] = dict(flags=list(g['flags']), converged=bool(g['converged']), selected=g['selected'], seconds=g.get('seconds'), contact_shift_mm=(g.get('girth') or {}).get('contact_shift_mm'),
                               scene_floor=(g.get('girth') or {}).get('scene_floor'),
                               cons={k: {kk: c[k].get(kk) for kk in ('m_hat', 'kappa', 'lo', 'hi', 'M_initial', 'M_final', 'violation', 'active', 'slack')} for k in c})
    return out


def stats(vals, truth, cases):
    return ofe.stat(vals, truth, cases)


def fmt(v, signed=False):
    return ofe.f2(v, signed)


def evaluate(data, girth_recs, e1rows, loc, est, kappa):
    """Everything the report needs, as plain data."""
    cols = {}                                                                      # column -> plane -> sid -> value
    for src in GIRTH_SOURCES:
        for n in PLANES:
            cols.setdefault(src, {})[n] = {r['sid']: (None if 'error' in r['fits'][src] else r['fits'][src][n]) for r in girth_recs}
    for n in PLANES:
        cols.setdefault('C', {})[n] = {sid: est[n].get(sid) for sid in CASES}
    truth = {n: {w: {r['sid']: r['truth'][n][w] for r in girth_recs} for w in ('rule', 'orig')} for n in PLANES}
    out = dict(cols=cols, truth=truth, kappa=kappa)
    c13 = [c for c in CASES if c != '0042']
    out['girth_stats'] = {}
    for label, cases in (('13', c13), ('14', list(CASES))):
        out['girth_stats'][label] = {col: {n: dict(rule=stats(cols[col][n], truth[n]['rule'], cases), orig=stats(cols[col][n], truth[n]['orig'], cases)) for n in PLANES} for col in cols}
    # FL, FW, Chamfer
    E = {k: e1.errors(e1rows, k, None) for k in ('A', 'B_recommended', 'B_v2_girth')}
    out['fl_fw'] = {}
    for label, cases in (('13', c13), ('14', list(CASES))):
        out['fl_fw'][label] = {k: e1.col_stats([E[k][c] for c in cases]) for k in E}
    pairs = [(c, e1.p2s(e1rows[c]['B_v2_girth']) - e1.p2s(e1rows[c]['B_recommended'])) for c in CASES if e1.p2s(e1rows[c]['B_v2_girth']) is not None and e1.p2s(e1rows[c]['B_recommended']) is not None]
    d = np.array([x for _, x in pairs])
    out['chamfer'] = dict(n=len(d), mean=float(d.mean()), median=float(np.median(d)), n_over=int((d > CHAMFER_MAX).sum()), pairs=dict(pairs),
                          mean_B=float(np.mean([e1.p2s(e1rows[c]['B_recommended']) for c, _ in pairs])), mean_B2=float(np.mean([e1.p2s(e1rows[c]['B_v2_girth']) for c, _ in pairs])))
    # FL, FW in the contact-surface convention (the mesh lowered by its own plantar contact height, as for the girth), against the scan in the f3d_eval frame
    ct = {src: {r['sid']: (None if 'error' in r['fits'][src] else dict(FL=r['fits'][src]['FL'] - r['truth_size']['FL'], FW=r['fits'][src]['FW'] - r['truth_size']['FW'])) for r in girth_recs} for src in GIRTH_SOURCES}
    out['fl_fw_contact'] = {label: {src: e1.col_stats([ct[src][c] for c in cases]) for src in ct} for label, cases in (('13', c13), ('14', list(CASES)))}
    out['fl_fw_contact_cases'] = ct
    # Chamfer after ICP alignment (shape without the position), and the contact height of every mesh
    pi = [(c, e1.p2s(e1rows[c]['B_v2_girth'], 'chamfer_icp') - e1.p2s(e1rows[c]['B_recommended'], 'chamfer_icp')) for c in CASES
          if e1.p2s(e1rows[c]['B_v2_girth'], 'chamfer_icp') is not None and e1.p2s(e1rows[c]['B_recommended'], 'chamfer_icp') is not None]
    di = np.array([x for _, x in pi])
    out['chamfer_icp'] = dict(n=len(di), mean=float(di.mean()), median=float(np.median(di)), n_over=int((di > CHAMFER_MAX).sum()), pairs=dict(pi),
                              mean_B=float(np.mean([e1.p2s(e1rows[c]['B_recommended'], 'chamfer_icp') for c, _ in pi])), mean_B2=float(np.mean([e1.p2s(e1rows[c]['B_v2_girth'], 'chamfer_icp') for c, _ in pi])))
    zc = {r['sid']: {src: (None if 'error' in r['fits'][src] else r['fits'][src]['z_c']) for src in GIRTH_SOURCES} for r in girth_recs}
    out['z_c'] = zc
    out['sunk'] = [c for c in c13 if zc[c]['B2'] is not None and zc[c]['B'] is not None and zc[c]['B2'] < zc[c]['B'] - SUNK_MM]
    # flags: dropped and unmet
    flags = {sid: loc[f'{sid}']['flags'] for sid in CASES}
    out['dropped'] = [c for c in CASES if any(f == 'mvp_girth_dropped' for f in flags[c])]
    out['unmet'] = {c: [f.split(':')[1] for f in flags[c] if f.startswith('mvp_constraint_unmet')] for c in CASES if any(f.startswith('mvp_constraint_unmet') for f in flags[c])}
    out['drop_unmet_cases'] = sorted(set(out['dropped']) | set(out['unmet']))
    return out


def fit_vs_interval(girth_recs, loc, est, kappa):
    """Does the fitted mesh, measured here, lie in [G_hat - kappa, G_hat + kappa]?  And what the constraint asked of the fit (B clipped to the interval minus B) against what the fit did (B2 - B)."""
    rows = []
    for r in girth_recs:
        sid = r['sid']
        row = dict(sid=sid)
        for n in PLANES:
            gh = est[n].get(sid)
            b, b2 = (None if 'error' in r['fits'][x] else r['fits'][x][n] for x in ('B', 'B2'))
            lo = hi = None
            if gh is not None:
                lo, hi = gh - kappa[n], gh + kappa[n]
            asked = None if (b is None or gh is None) else float(np.clip(b, lo, hi) - b)
            did = None if (b is None or b2 is None) else float(b2 - b)
            local_final = (loc[sid]['cons'].get(n) or {}).get('M_final')
            row[n] = dict(G_hat=gh, lo=lo, hi=hi, B=b, B2=b2, asked=asked, did=did, inside=None if (b2 is None or gh is None) else bool(lo <= b2 <= hi),
                          excess=None if (b2 is None or gh is None) else float(max(lo - b2, b2 - hi, 0.0)), local_final=local_final,
                          cloud_minus_local=None if (b2 is None or local_final is None) else float(b2 - local_final))
        rows.append(row)
    return rows


def report(data, ev, fiv, e1rows, loc):
    c13 = [c for c in CASES if c != '0042']
    gs, ff = ev['girth_stats'], ev['fl_fw']
    L = ['# MVP 第二版（围度软约束）E1：Foot3D 3 视图 14 例，规格 9.4 的接入判据', '',
         '云端（CPU，不跑拟合），对象是本机 2026-10-19 跑完的 `derived/c2_foot3d/mvp/v2_girth/`（`local/mvp` 2152fe7，打包 a67c0fd，推荐档设置加 BG、IG_GB 软约束，10 轮）与第一版推荐档 `recommended/`、FIND 单独、'
         '回归中心 Ĝ 单独。口径同 E1 与围度离线评估：围度用接触面口径（网格先按自己的接触高度下降，再按闭合网格量），真值是 f3d_eval 帧（下降 4.5 mm）的扫描，BG 按实测，IG_GB 按 6.2a 规则后（主）与原值（并列）；'
         'FL、FW、Chamfer 用 `run_mvp_e1_eval.py` 的口径（当前测量代码，Chamfer 照 C2：z ≤ 100 mm、点到面、每侧 40000 点、不对齐）。', '']
    # --- criteria
    def g(col, n, label='13', which='rule'):
        return gs[label][col][n][which]
    crit = []
    rb, ri = g('B2', 'BG'), g('B2', 'IG_GB')
    a0b, a0i = g('A0', 'BG'), g('A0', 'IG_GB')
    crit.append(('BG、IG_GB 误差 RMS 约 6 mm 或更小，并明显好于 A（8–9 mm）', f"BG {rb['rmse']:.2f}、IG_GB {ri['rmse']:.2f}（A0：{a0b['rmse']:.2f}、{a0i['rmse']:.2f}）", rb['rmse'] <= RMS_MAX and ri['rmse'] <= RMS_MAX and rb['rmse'] < a0b['rmse'] and ri['rmse'] < a0i['rmse']))
    crit.append(('IG_GB 偏差 \\|bias\\| ≤ 3 mm（规则后真值）', f"{ri['bias']:+.2f}", abs(ri['bias']) <= BIAS_MAX))
    fb, fb2 = ff['13']['B_recommended'], ff['13']['B_v2_girth']
    mae_ok = fb2['FL']['mae'] <= fb['FL']['mae'] and fb2['FW']['mae'] <= fb['FW']['mae']
    crit.append(('FL、FW 的 MAE 和通过数不劣于 B（13 例）', f"通过数 {fb2['n_pass']} / {fb2['n']}（B：{fb['n_pass']} / {fb['n']}）；FL MAE {fb2['FL']['mae']:.2f}（B {fb['FL']['mae']:.2f}），FW MAE {fb2['FW']['mae']:.2f}（B {fb['FW']['mae']:.2f}）", mae_ok and fb2['n_pass'] >= fb['n_pass']))
    ch = ev['chamfer']
    crit.append(('Chamfer 比 B 增加 ≤ 0.3 mm（点到面均值，配对）', f"配对差均值 {ch['mean']:+.2f}、中位 {ch['median']:+.2f}，变差 > 0.3 的 {ch['n_over']} / {ch['n']} 例（B {ch['mean_B']:.2f} → B2 {ch['mean_B2']:.2f}）", ch['mean'] <= CHAMFER_MAX))
    nd = len(ev['drop_unmet_cases'])
    crit.append(('`mvp_girth_dropped` 与约束未满足合计 ≤ 10%', f"{nd} / 14 例（{', '.join(ev['drop_unmet_cases'])}；放掉 {len(ev['dropped'])}，未满足 {len(ev['unmet'])}）", nd <= DROP_MAX * 14))
    allok = all(c[2] for c in crit)
    L += ['## 1 结论', '', f"**按规格 9.4，第二版{'满足全部五条，可接入' if allok else '不满足全部五条，不接入；围度仍只报精度'}（{sum(c[2] for c in crit)} / 5 条通过）。**", '',
          '| 判据（规格 9.4） | 实测 | 结果 |', '|---|---|---|']
    for name, val, ok in crit:
        L.append(f"| {name} | {val} | {'通过' if ok else '**不通过**'} |")
    cb, cc = g('B2', 'BG'), g('C', 'BG')
    L += ['', f"对照回归中心 Ĝ 单独（规格 9.5 末条：B2 比 C 还差时，结论写“围度取回归、网格只管形状”）：BG RMS B2 {rb['rmse']:.2f} 对 C {cc['rmse']:.2f}；IG_GB RMS B2 {ri['rmse']:.2f} 对 C {g('C', 'IG_GB')['rmse']:.2f}；"
          f"IG_GB 偏差 B2 {ri['bias']:+.2f} 对 C {g('C', 'IG_GB')['bias']:+.2f}。", '']
    ci_, zc_ = ev['chamfer_icp'], ev['sunk']
    L += ['**读法**：', '',
          f"- 围度本身：B2 比 A0 和 B 准（BG RMS {rb['rmse']:.2f} 对 {g('B', 'BG')['rmse']:.2f}、IG_GB {ri['rmse']:.2f} 对 {g('B', 'IG_GB')['rmse']:.2f}），两条围度判据都过；但回归中心 Ĝ 单独更准（{cc['rmse']:.2f} / {g('C', 'IG_GB')['rmse']:.2f}），即拟合没有把围度做得比它的目标更好。",
          f"- 代价在网格：{len(zc_)} / 13 例的 B2 网格整体沉到地面以下 10 mm 以上（接触高度比 B 低 {min(ev['z_c'][c]['B'] - ev['z_c'][c]['B2'] for c in zc_):.0f}…{max(ev['z_c'][c]['B'] - ev['z_c'][c]['B2'] for c in zc_):.0f} mm；B 与 A0 都在 −3…−10 mm），"
          f"Chamfer（未对齐）从 {ch['mean_B']:.2f} 升到 {ch['mean_B2']:.2f}；ICP 对齐后仍从 {ci_['mean_B']:.2f} 升到 {ci_['mean_B2']:.2f}，所以不只是位置，形状也变差；FL 偏差从 {fb['FL']['bias']:+.2f} 变成 {fb2['FL']['bias']:+.2f} mm。",
          '- 为什么沉下去没有在这里验证（推断：围度算子按网格自己的接触面定位，对整体竖直平移没有恢复力，射线项没有把它拉住）；FL、FW 的数值用接触面口径量，与是否下沉无关（第 3 节第二张 FL、FW 表与数据集帧的结果相同）。', '']
    # --- girth tables
    for label, title in (('13', '13 例（去 0042，主表）'), ('14', '14 例（0042 的网格被输出检查拦下，B 与 B2 无值，不算入）')):
        L += [f'## 2 围度对扫描：{title}', '', '误差 = 估计 − 扫描真值（mm）。', '',
              '| 列 | 例数 | BG 偏差 | BG SD | BG RMS | IG_GB 偏差（规则后） | SD | RMS | IG_GB 偏差（原值） | RMS（原值） |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for col in ('A0', 'B', 'B2', 'C'):
            sb, sr, so = gs[label][col]['BG']['rule'], gs[label][col]['IG_GB']['rule'], gs[label][col]['IG_GB']['orig']
            L.append(f"| {LABEL[col]} | {sb['n']} | {fmt(sb.get('bias'), True)} | {fmt(sb.get('sd'))} | {fmt(sb.get('rmse'))} | {fmt(sr.get('bias'), True)} | {fmt(sr.get('sd'))} | {fmt(sr.get('rmse'))} | {fmt(so.get('bias'), True)} | {fmt(so.get('rmse'))} |")
        L.append('')
    # --- FL/FW/Chamfer
    L += ['## 3 FL、FW 与 Chamfer（对第一版）', '', '尺寸误差 = 估计 − 扫描真值（mm，当前测量代码，数据集帧）。通过 = FL、FW 同时 ≤ 2 mm；0042 无网格算失败。', '',
          '| 范围 | 列 | FL、FW 同时 ≤ 2 mm | FL 偏差 | FL 中位 abs | FL MAE | FW 偏差 | FW 中位 abs | FW MAE |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for label, rng in (('13', '13 例'), ('14', '14 例')):
        for k, nm in (('A', 'A0 FIND 单独'), ('B_recommended', 'B 第一版'), ('B_v2_girth', 'B2 第二版')):
            s = ff[label][k]
            L.append(f"| {rng} | {nm} | {s['n_pass']} / {s['n']} | {s['FL']['bias']:+.2f} | {s['FL']['median_abs']:.2f} | {s['FL']['mae']:.2f} | {s['FW']['bias']:+.2f} | {s['FW']['median_abs']:.2f} | {s['FW']['mae']:.2f} |")
    ci = ev['chamfer_icp']
    L += ['', f"Chamfer（点到面均值，{ch['n']} 例配对）：B {ch['mean_B']:.2f} → B2 {ch['mean_B2']:.2f}，配对差均值 {ch['mean']:+.2f}、中位 {ch['median']:+.2f}，变差 > 0.3 mm 的 {ch['n_over']} 例。"
          f"ICP 对齐后（形状，不含位置）：B {ci['mean_B']:.2f} → B2 {ci['mean_B2']:.2f}，配对差均值 {ci['mean']:+.2f}、中位 {ci['median']:+.2f}，变差 > 0.3 mm 的 {ci['n_over']} / {ci['n']} 例。", '',
          '**网格的竖直位置**（诊断）：各网格按自己的接触高度 z_c 量（数据集帧，z = 0 是扫描时的地面，扫描自己的 z_c 约 +1…+3）。第一版与 FIND 的 z_c 在 −3…−10 mm（下沉几毫米，离线评估里就是这样）；第二版有些例整体沉下去了：', '',
          '| 例 | z_c：A0 FIND | B 第一版 | B2 第二版 | B2 − B | Chamfer 差（未对齐 / ICP 后） |', '|---|---:|---:|---:|---:|---|']
    for c in CASES:
        z = ev['z_c'][c]
        dz = None if z['B2'] is None or z['B'] is None else z['B2'] - z['B']
        L.append(f"| {c} | {fmt(z['A0'], True)} | {fmt(z['B'], True)} | {fmt(z['B2'], True)} | {fmt(dz, True)} | {fmt(ch['pairs'].get(c), True)} / {fmt(ci['pairs'].get(c), True)} |")
    L += ['', f"B2 的 z_c 比 B 低 {SUNK_MM:.0f} mm 以上的有 {len(ev['sunk'])} / 13 例（{', '.join(ev['sunk'])}）。", '',
          '**FL、FW 按接触面口径量**（网格先按自己的接触高度下降，与围度同口径；真值是 f3d_eval 帧的扫描），13 例：', '',
          '| 列 | FL、FW 同时 ≤ 2 mm | FL 偏差 | FL 中位 abs | FL MAE | FW 偏差 | FW 中位 abs | FW MAE |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for src, nm in (('A0', 'A0 FIND 单独'), ('B', 'B 第一版'), ('B2', 'B2 第二版')):
        s_ = ev['fl_fw_contact']['13'][src]
        L.append(f"| {nm} | {s_['n_pass']} / {s_['n']} | {s_['FL']['bias']:+.2f} | {s_['FL']['median_abs']:.2f} | {s_['FL']['mae']:.2f} | {s_['FW']['bias']:+.2f} | {s_['FW']['median_abs']:.2f} | {s_['FW']['mae']:.2f} |")
    L += ['',
          '逐例 FL / FW 误差与 Chamfer（B → B2）：', '', '| 例 | B FL / FW | B2 FL / FW | Chamfer B | Chamfer B2 | 差 |', '|---|---|---|---:|---:|---:|']
    EB, EB2 = e1.errors(e1rows, 'B_recommended', None), e1.errors(e1rows, 'B_v2_girth', None)
    for c in CASES:
        cb_, cb2 = e1.p2s(e1rows[c]['B_recommended']), e1.p2s(e1rows[c]['B_v2_girth'])
        f = lambda e: f"{e['FL']:+.2f} / {e['FW']:+.2f}" if e else '无网格'
        L.append(f"| {c} | {f(EB[c])} | {f(EB2[c])} | {fmt(cb_)} | {fmt(cb2)} | {fmt(None if cb_ is None or cb2 is None else cb2 - cb_, True)} |")
    # --- constraints
    L += ['', '## 4 约束兑现', '',
          f"本机标志：`mvp_constraint_unmet` {len(ev['unmet'])} / 14 例（{'；'.join(f'{c}：' + '、'.join(v) for c, v in ev['unmet'].items())}），`mvp_girth_dropped` {len(ev['dropped'])} 例（{', '.join(ev['dropped']) or '无'}）。", '',
          '拟合出的网格（云端按接触面口径量）是否在 [Ĝ − κ, Ĝ + κ] 内，约束要求的改变量（B 的围度截进区间减 B）与实际改变量（B2 − B）：', '',
          '| 例 | BG：Ĝ ± κ | B | B2 | 要求 / 实际 | 区间内 | IG_GB：Ĝ ± κ | B | B2 | 要求 / 实际 | 区间内 |', '|---|---|---:|---:|---|:---:|---|---:|---:|---|:---:|']
    for row in fiv:
        cells = [row['sid']]
        for n in PLANES:
            x = row[n]
            if x['G_hat'] is None:
                cells += ['无目标', fmt(x['B']), fmt(x['B2']), '-', '-']
                continue
            cells += [f"{x['G_hat']:.1f} ± {ev['kappa'][n]:.1f}", fmt(x['B']), fmt(x['B2']), f"{fmt(x['asked'], True)} / {fmt(x['did'], True)}", ('是' if x['inside'] else f"否（差 {x['excess']:.1f}）") if x['inside'] is not None else '-']
        L.append('| ' + ' | '.join(cells) + ' |')
    ins = {n: [r[n]['inside'] for r in fiv if r[n]['inside'] is not None] for n in PLANES}
    asked = {n: np.array([r[n]['asked'] for r in fiv if r[n]['asked'] is not None and r['sid'] != '0042']) for n in PLANES}
    did = {n: np.array([r[n]['did'] for r in fiv if r[n]['asked'] is not None and r[n]['did'] is not None and r['sid'] != '0042']) for n in PLANES}
    L += ['', '| 平面 | 在区间内的例数 | 被要求改变的例数（> 0.05 mm） | 要求量绝对值平均 | 实际改变量绝对值平均 | 要求与实际同号的例数（被要求改变者） |', '|---|---|---|---:|---:|---|']
    for n in PLANES:
        ch_ = np.abs(asked[n]) > 0.05
        same = int(np.sum(np.sign(asked[n][ch_]) == np.sign(did[n][ch_]))) if ch_.any() else 0
        L.append(f"| {n} | {sum(ins[n])} / {len(ins[n])} | {int(ch_.sum())} / {len(asked[n])} | {np.abs(asked[n]).mean():.2f} | {np.abs(did[n]).mean():.2f} | {same} / {int(ch_.sum())} |")
    cl = np.array([abs(r[n]['cloud_minus_local']) for r in fiv for n in PLANES if r[n]['cloud_minus_local'] is not None])
    L += ['', f"核对：云端量出的 B2 围度与本机拟合自带算子的最终围度（`constraints.<平面>.M_final`）之差，绝对值平均 {cl.mean():.2f}、最大 {cl.max():.2f} mm（{len(cl)} 个值）。"
          '两者口径相同（接触面、闭合网格），差来自本机用可微算子的精确测量与这里的 `measure_foot` 实现之别。', '']
    L += ['## 5 局限', '',
          '- 13 例，判据中的“约 6 mm”是量级判据；各行 SD 的不确定度约 ±20 %。',
          '- Foot3D 没有纸：网格的竖直位置只由射线项定，围度按各自的接触高度量；真实链路里纸面起这个作用。本机 `girth.contact_shift_mm` 与 `scene_floor` 并列在 `groups/<例>/fit_mvp.json`。',
          '- 真值列是开口网格的规则修正（σ_open 2.8 mm），IG_GB 的“规则后”偏差不是实测。',
          '- E2（C5 同脚各组的 BG、IG_GB 组内 SD）要等本机在 C5 上跑 v2，这里没有。', '',
          '## 6 复现', '', '```', 'python scripts/mvp_v2_girth_e1_eval.py --data <FootTriRecon-data> --out <dir> --report <md> [--workers 2]', '```', '',
          '依赖：`derived/c2_foot3d/{meshes_multistart_selected.zip,mvp/recommended,mvp/v2_girth}`、`derived/b4_heights/{f3d_eval,height_e3.json,addviews_5d/analysis_uq_g_f3d.json}`、`derived/uq_foot/truth.json`、`reports/c2_foot3d/results_c2.json`。', '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--n', type=int, default=40000)
    ap.add_argument('--c2', default=os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json'))
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--reuse-e1', action='store_true', help='keep <out>/e1_results.json (sizes and Chamfer of run_mvp_e1_eval) and measure only the girth again')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gpath, epath = os.path.join(a.out, 'girth_cases.json'), os.path.join(a.out, 'e1_results.json')
    if a.report_only:
        girth_recs = json.load(open(gpath))
        e1rows = json.load(open(epath))['rows']
    else:
        side = {r['sid']: r['footedness_inferred'] for r in json.load(open(a.c2))['rows']}
        with Pool(a.workers) as pool:
            girth_recs = pool.map(girth_job, [(a.data, s, side[s]) for s in CASES])
        bad = [r for r in girth_recs if 'error' in r]
        for r in bad:
            print(r['sid'], 'ERROR', r['error'][-400:])
        if bad:
            raise SystemExit(1)
        json.dump(girth_recs, open(gpath, 'w'), indent=1)
        if a.reuse_e1 and os.path.exists(epath):
            e1rows = json.load(open(epath))['rows']
        else:
            e1rows, _ = e1.build(a.data, a.c2, list(TIERS), a.n, a.workers)
            json.dump(dict(tiers=list(TIERS), n=a.n, rows=e1rows), open(epath, 'w'), indent=1, default=float)
    est, kappa = regression_centre(a.data)
    loc = {k.split('/')[-1]: v for k, v in local_targets(a.data).items()}
    ev = evaluate(a.data, girth_recs, e1rows, loc, est, kappa)
    fiv = fit_vs_interval(girth_recs, loc, est, kappa)
    json.dump(dict(evaluation=ev, fit_vs_interval=fiv), open(os.path.join(a.out, 'evaluation.json'), 'w'), indent=1, default=float)
    if a.report:
        text = report(a.data, ev, fiv, e1rows, loc)
        open(a.report, 'w', encoding='utf-8').write(text)
        print(text)


if __name__ == '__main__':
    main()
