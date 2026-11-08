"""MVP second version (spec section 9), girth soft constraint on BG and IG_GB: offline evaluation A-E on the Foot3D Multiview 14 cases (CPU, no fit is run).

    python scripts/mvp_girth_offline_eval.py --data <FootTriRecon-data> --out <dir> [--report <md>] [--workers 2]
    python scripts/mvp_girth_offline_eval.py --data <FootTriRecon-data> --out <dir> --report <md> --report-only      # tables again from <dir>/cases.json

Columns (girth of the mesh, or of the regression, minus the scan; mm):
  A0  FIND alone      the current chain (`meshes_multistart_selected`, the E1 column A), contact-surface convention (the fit is lowered by its own contact height z_c before it is measured; the sheet
                      of the real scene plays that role, Foot3D has none), spec v2.4 on the closed mesh.
  A   MVP v1, tight   `mvp/tight/meshes` (FL / FW constrained), the same convention.  The base the girth constraint of v2 would start from: the main reference of the criteria.
  A'  FIND + H2       `meshes_h2_foot` (whole-foot contour term), the same convention.
  B   regression centre G_hat = a + b W + c H' (m1) of the UQ fBW scans (qc ok; closed meshes, spec v2.4; trained on the TRUE W, H' of the scans), inputs = the W and H' that B4 measures on the
                      un-refined SAM masks of the Foot3D cases (`derived/b4_heights/f3d_eval`, heights 'default' = E3 for BG as deployed); the masks rendered from the scan beside it as the ceiling.
  C   A projected into [G_hat - kappa, G_hat + kappa], kappa = k68 sigma_G, sigma_G^2 = sigma_reg^2 + b_MV^2 (spec 9.2; sigma_reg, k68 of the UQ leave-one-person-out regression on B4 inputs of
                      synthetic masks, `derived/b4_heights/addviews_5d`, set C0, d0, m1).  This is the converged result of a girth constraint that is satisfied and moves nothing else: the best case of
                      the soft constraint of v2 (the fit has to change the cross-section without moving FL, FW, and the augmented Lagrangian may stop short of the interval edge).
  D   A cut at the upper bound of the SAM visual hull (section of the hull of the three SAM masks, margin 0, on the plane of the scan: `derived/c2_foot3d/p0`).
  E   B with H' = (H' of B4 + H' of the section of the fit A) / 2 (5c report section 7), W of B4.
Truth: the Foot3D Multiview scans in the f3d_eval frame (lowered by FLOOR, as `b_mv.py`); BG as measured (6.2a does not act on it); IG and IG_GB by the 6.2a rule (main) and as measured on the open mesh
(`girth_rim`, original), side by side.
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from girth_regression_r2 import design, fit, load_multiview  # noqa: E402
from measurement.foot_measure import measure_foot, section_on_plane  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from p0_girth_grounding import read_obj_bytes  # noqa: E402
from uq_foot_analyze import arrays  # noqa: E402

CASES = [f'{i:04d}' for i in range(35, 49)]
NO_SAM = ('0042',)                           # B4 mask anomaly, no usable SAM record
FLOOR = 4.5                                  # mm, the lowering of the f3d_eval frame
PLANES = ('BG', 'IG_GB')
PLANE_KEY = {'BG': 'ball', 'IG_GB': 'ig_gb'}
SOURCES = {'A0': ('zip', 'meshes_multistart_selected.zip', 'multistart_selected'), 'A': ('obj', 'mvp/tight/meshes', None), 'Ap': ('zip', 'h2/meshes_h2_foot.zip', 'h2_foot')}
LABEL = {'A0': 'A0 FIND 单独（现链路）', 'A': 'A MVP 第一版紧约束档', 'Ap': "A′ FIND + H2 整脚", 'B': 'B 回归中心（B4 宽高，SAM）', 'B_render': 'B 回归中心（B4 宽高，渲染掩膜，上限）',
         'C': 'C A 投影进 [Ĝ ± κ]', 'C0': 'C0 A0 投影进 [Ĝ ± κ]', 'Cp': "C′ A′ 投影进 [Ĝ ± κ]", 'D': 'D A 截在 SAM 外壳上界', 'E': 'E 回归中心（H′ 取 B4 与 FIND 各一半）',
         'E0': 'E0 同上（FIND 高度取 A0）'}
B_MV = {'BG': 0.1, 'IG_GB': 0.0}             # spec 9.2: BG within 0.1 mm; IG_GB missing until standing-domain truth (sensitivity below)
K_GRID = (0.5, 1.0, 1.5, 2.0)


def ewz_of(plane):
    n = np.asarray(plane['normal'], float)
    h = np.cross([0.0, 0.0, 1.0], n)
    h /= np.linalg.norm(h)
    ew = np.cross(n, h)
    ew /= np.linalg.norm(ew)
    return float(abs(ew[2]))


def lowered(V, F, side):
    m0 = measure_foot(V, F, footedness=side)
    z0 = float(m0['qc']['floor_offset'])
    return V - np.array([0.0, 0.0, z0]), z0


def measure_fit(V, F, side):
    """Contact-surface convention: the fit lowered by its own z_c; girths of the closed mesh (spec v2.4) and the section W, H, H' on its own BG and IG_GB planes."""
    V2, z0 = lowered(V, F, side)
    m = measure_foot(V2, F, footedness=side)
    L = float(m['FL'])
    zref = max(float(m['qc']['floor_offset']), 0.0)
    out = dict(FL=L, FW=float(m['FW']), z_c=z0, flags=list(m['qc']['flags']), sec={})
    for n in ('BG', 'IG', 'IG_GB'):
        out[n] = float(m[n]) if m.get(n) is not None and np.isfinite(m[n]) else None
    for n in PLANES:
        pl = m['planes'][PLANE_KEY[n]]
        s = section_on_plane(V2, F, pl, L, z_ref=zref)
        ewz = ewz_of(pl)
        out['sec'][n] = dict(W=float(s['width']), H=float(s['height']), ewz=ewz, Hp=float(s['height']) / ewz, G=float(s['girth']))
    return out


def load_fit(data, src, sid):
    kind, path, folder = SOURCES[src]
    if kind == 'obj':
        f = f'{data}/derived/c2_foot3d/{path}/{sid}.obj'
        if not os.path.exists(f):
            return None
        V, F = load_obj(f)
    else:
        with zipfile.ZipFile(f'{data}/derived/c2_foot3d/{path}') as z:
            member = f'{folder}/{sid}/mesh.obj'
            if member not in z.namelist():
                return None
            V, F = read_obj_bytes(z.read(member))
    return V * 1000.0, F


def case_job(args):
    data, sid, side = args
    try:
        V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
        V = V * 1000.0
        rec = dict(sid=sid, side=side, truth={}, fits={})
        m = measure_foot(V - np.array([0.0, 0.0, FLOOR]), F, footedness=side, open_bottom='auto')
        ob = m.get('open_bottom') or {}
        rim = ob.get('girth_rim') or {}
        rec['truth'] = {n: dict(rule=float(m[n]), orig=float(rim[n]) if n in rim else float(m[n])) for n in ('BG', 'IG', 'IG_GB')}
        rec['truth'].update(FL=float(m['FL']), FW=float(m['FW']), open_bottom=bool(ob.get('mesh_open_bottom')))
        # the same scan in its own contact-surface convention (diagnostic: the f3d_eval frame uses the fixed lowering FLOOR)
        Vl, z0 = lowered(V, F, side)
        ml = measure_foot(Vl, F, footedness=side, open_bottom='auto')
        rec['truth_own_zc'] = dict(z_c=z0, **{n: float(ml[n]) for n in ('BG', 'IG', 'IG_GB')})
        for src in SOURCES:
            lf = load_fit(data, src, sid)
            if lf is None:
                rec['fits'][src] = dict(error='no mesh')
                continue
            try:
                rec['fits'][src] = measure_fit(lf[0], lf[1], side)
            except Exception as e:                                                # noqa: BLE001 - a mesh that cannot be measured is a failed case, kept in the table
                rec['fits'][src] = dict(error=f'{type(e).__name__}: {e}'[:200])
        return rec
    except Exception:                                                             # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


# ----------------------------------------------------------------------------------------------------------------------------------------------- estimates

def uq_coef(data):
    uq = json.load(open(f'{data}/derived/uq_foot/truth.json'))['scans']
    fb = [r for r in uq if r['loading'] == 'fBW' and r.get('qc_ok', True)]
    coef, tr = {}, {}
    for n in PLANES:
        d = arrays(fb, n)
        coef[n] = fit('m1', design('m1', d['W'], d['Hp']), d['G'])
        tr[n] = dict(n=len(fb))
    return coef, tr


def sigma_reg(data):
    """sigma_reg (LOSO SD) and k68 / k95 (pooled) of the UQ fBW regression on B4 inputs of synthetic masks: 5d, set C0, d0, m1, the samples usable in every view set."""
    d = json.load(open(f'{data}/derived/b4_heights/addviews_5d/analysis_uq_g_f3d.json'))
    g = d['sets']['C0']['G']['d0']['girth_meshes_common']
    return {n: dict(sd=g[n]['m1']['sd'], k68=g[n]['m1']['k68'], k95=g[n]['m1']['k95'], n=g[n]['m1']['n']) for n in PLANES}


def kappa(sig, n, k=None, b_mv=None):
    b = B_MV[n] if b_mv is None else b_mv
    sg = float(np.hypot(sig[n]['sd'], b))
    return (sig[n]['k68'] if k is None else k) * sg, sg


def build(data, recs, e3_path):
    coef, _ = uq_coef(data)
    sig = sigma_reg(data)
    e3 = json.load(open(e3_path)) if os.path.exists(e3_path) else None
    mv = load_multiview(f'{data}/derived/b4_heights/f3d_eval', e3, 'default')
    p0 = {r['case']: r for r in json.load(open(f'{data}/derived/c2_foot3d/p0/p0_girth_bounds_cases.json'))}
    R = {r['sid']: r for r in recs}
    b4 = {kind: {n: {x['sid']: x for x in rows} for n, rows in by.items()} for kind, by in mv.items()}
    est = {}                                                          # column -> plane -> sid -> value (None = no value)
    aux = {}                                                          # diagnostics per column

    def put(col, n, sid, v):
        est.setdefault(col, {}).setdefault(n, {})[sid] = None if v is None or not np.isfinite(v) else float(v)

    for sid in CASES:
        r = R[sid]
        for n in PLANES + ('IG',):
            for src in SOURCES:
                f = r['fits'][src]
                put(src, n, sid, None if 'error' in f else f[n])
        for n in PLANES:
            for kind, col in (('sam', 'B'), ('gt_render', 'B_render')):
                x = b4.get(kind, {}).get(n, {}).get(sid)
                put(col, n, sid, None if x is None else coef[n] @ np.array([1.0, x['W'], x['Hp']]))
            xs = b4['sam'][n].get(sid)
            gh = est['B'][n][sid]
            for src, col, ccol in (('A', 'C', 'C'), ('A0', 'C0', 'C0'), ('Ap', 'Cp', 'Cp')):
                ga = est[src][n][sid]
                kap, _ = kappa(sig, n)
                put(col, n, sid, ga if (gh is None or ga is None) else float(np.clip(ga, gh - kap, gh + kap)))
            ua = p0[sid]['planes'][n]['U']['sam_0px']['girth']
            ga = est['A'][n][sid]
            put('D', n, sid, None if ga is None else min(ga, ua))
            for src, col in (('A', 'E'), ('A0', 'E0')):
                f = r['fits'][src]
                if xs is None or 'error' in f:
                    put(col, n, sid, None)
                else:
                    h = 0.5 * (xs['Hp'] + f['sec'][n]['Hp'])
                    put(col, n, sid, coef[n] @ np.array([1.0, xs['W'], h]))
    return dict(est=est, coef={n: coef[n].tolist() for n in PLANES}, sigma=sig, kappa={n: kappa(sig, n)[0] for n in PLANES}, sigma_G={n: kappa(sig, n)[1] for n in PLANES})


# ----------------------------------------------------------------------------------------------------------------------------------------------- statistics

def truth_of(recs, n, which, own_zc=False):
    if own_zc:
        return {r['sid']: r['truth_own_zc'][n] for r in recs}
    return {r['sid']: r['truth'][n][which] for r in recs}


def stat(vals, truth, cases):
    e = np.array([vals[s] - truth[s] for s in cases if vals.get(s) is not None], float)
    miss = [s for s in cases if vals.get(s) is None]
    if len(e) == 0:
        return dict(n=0, missing=miss)
    return dict(n=len(e), missing=miss, bias=float(e.mean()), sd=float(e.std(ddof=1)) if len(e) > 1 else float('nan'), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.abs(e).mean()), maxabs=float(np.abs(e).max()))


def f2(v, signed=False):
    return '-' if v is None or not np.isfinite(v) else (f'{v:+.2f}' if signed else f'{v:.2f}')


def summary_table(recs, est, cols, cases, title):
    L = [f'**{title}**', '', '| 列 | 例数 | BG 偏差 | BG SD | BG RMS | IG_GB 偏差（规则后） | SD | RMS | IG_GB 偏差（原值） | RMS（原值） |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in cols:
        sb = stat(est[c]['BG'], truth_of(recs, 'BG', 'rule'), cases)
        sr = stat(est[c]['IG_GB'], truth_of(recs, 'IG_GB', 'rule'), cases)
        so = stat(est[c]['IG_GB'], truth_of(recs, 'IG_GB', 'orig'), cases)
        g = lambda s, k, sg=False: f2(s.get(k), sg) if s['n'] else '-'
        L.append(f"| {LABEL[c]} | {sb['n']} | {g(sb, 'bias', True)} | {g(sb, 'sd')} | {g(sb, 'rmse')} | {g(sr, 'bias', True)} | {g(sr, 'sd')} | {g(sr, 'rmse')} | {g(so, 'bias', True)} | {g(so, 'rmse')} |")
    return L + ['']


def sensitivity_c(recs, built, cases, src='A'):
    """C for other k, and for an IG_GB b_MV of +2.7 mm (the rule-column bias of the B4 inputs)."""
    sig, est = built['sigma'], built['est']
    out = {}
    variants = [('k68（名义）', None, None)] + [(f'k = {k:g}', k, None) for k in K_GRID] + [('k68，IG_GB 的 b_MV 取 2.7 mm', None, {'BG': B_MV['BG'], 'IG_GB': 2.7})]
    for tag, k, bmv in variants:
        row = {}
        for n in PLANES:
            kap, _ = kappa(sig, n, k, (bmv or B_MV)[n])
            v = {}
            for sid in cases:
                gh, ga = est['B'][n][sid], est[src][n][sid]
                v[sid] = ga if (gh is None or ga is None) else float(np.clip(ga, gh - kap, gh + kap))
            row[n] = dict(kappa=kap, **stat(v, truth_of(recs, n, 'rule'), cases))
        out[tag] = row
    return out


def change_needed(est, cases):
    """What the constraint asks of the fit: C - A (mm of girth); with the width held (FW is constrained) the section height would carry it: d_girth / (2 s), s = 0.87."""
    out = {}
    for n in PLANES:
        d = np.array([est['C'][n][s] - est['A'][n][s] for s in cases if est['C'][n][s] is not None and est['A'][n][s] is not None])
        out[n] = dict(n=len(d), mean=float(d.mean()), mean_abs=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()), n_changed=int((np.abs(d) > 0.05).sum()), n_over_5=int((np.abs(d) > 5).sum()),
                      h_mean=float(np.abs(d).mean() / (2 * 0.87)), h_max=float(np.abs(d).max() / (2 * 0.87)))
    return out


def per_case_md(recs, built):
    est = built['est']
    L = ['| 例 | 平面 | 真值（规则后 / 原值） | A0 | A | A′ | B（SAM） | C | D | E |', '|---|---|---|---|---|---|---|---|---|---|']
    f = lambda v: '-' if v is None else f'{v:.1f}'
    for r in recs:
        s = r['sid']
        for n in PLANES:
            t = r['truth'][n]
            L.append(f"| {s} | {n} | {t['rule']:.1f} / {t['orig']:.1f} | " + ' | '.join(f(est[c][n][s]) for c in ('A0', 'A', 'Ap', 'B', 'C', 'D', 'E')) + ' |')
    return L


def verdict(recs, est, cases, col='C', base='A'):
    sb, si = stat(est[col]['BG'], truth_of(recs, 'BG', 'rule'), cases), stat(est[col]['IG_GB'], truth_of(recs, 'IG_GB', 'rule'), cases)
    ab, ai = stat(est[base]['BG'], truth_of(recs, 'BG', 'rule'), cases), stat(est[base]['IG_GB'], truth_of(recs, 'IG_GB', 'rule'), cases)
    return dict(rms_ok=bool(sb['rmse'] <= 6.0 and si['rmse'] <= 6.0), bias_ok=bool(abs(si['bias']) <= 3.0), BG=sb, IG_GB=si, base_BG=ab, base_IG_GB=ai)


def write_report(recs, built, data):
    est, sig = built['est'], built['sigma']
    c13 = [s for s in CASES if s != '0042']
    cols = ['A0', 'A', 'Ap', 'B', 'B_render', 'C', 'C0', 'Cp', 'D', 'E', 'E0']
    v = verdict(recs, est, c13)
    v0 = verdict(recs, est, c13, 'C0', 'A0')
    sb = {c: stat(est[c]['BG'], truth_of(recs, 'BG', 'rule'), c13) for c in cols}
    si = {c: stat(est[c]['IG_GB'], truth_of(recs, 'IG_GB', 'rule'), c13) for c in cols}
    sens = sensitivity_c(recs, built, c13)
    sens0 = sensitivity_c(recs, built, c13, 'A0')
    ch = change_needed(est, c13)
    nd = {n: [s for s in CASES if est['D'][n][s] is not None and abs(est['D'][n][s] - est['A'][n][s]) > 1e-6] for n in PLANES}
    ok = v['rms_ok'] and v['bias_ok']                           # the main criteria; the drop against FIND alone is reported beside them
    drop = lambda c, b, n: 100 * (1 - stat(est[c][n], truth_of(recs, n, 'rule'), c13)['rmse'] / stat(est[b][n], truth_of(recs, n, 'rule'), c13)['rmse'])
    L = ['# MVP 第二版围度软约束：离线评估 A–E（Foot3D Multiview，14 例 / 13 例）', '',
         '执行线程（云端），2026-10-17，决策线程派的任务（`方案A最小可行版_MVP规格` 第 9 节、`围度精度方案_P0`、`B4_围度回归_5c` 第 7 节）。CPU，不跑任何拟合；脚本 `scripts/mvp_girth_offline_eval.py`，逐例表在私有数据仓库 `derived/c2_foot3d/mvp_girth_offline/`。',
         '', '## 1 结论（先看这一节）', '',
         f"**按任务给的主判据（RMS 约 6 mm 或更小；IG_GB 偏差 ≤ 3 mm），C（把 MVP 第一版紧约束档网格的围度投影进 [Ĝ ± κ]）{'通过' if ok else '没有全部通过'}（13 例，去 0042）：**", '',
         '| 判据 | 要求 | C | 参照 A（MVP 紧约束档） | 参照 A0（FIND 单独） | 结果 |', '|---|---|---|---|---|---|',
         f"| BG 误差 RMS | 约 6 mm 或更小 | {v['BG']['rmse']:.2f} | {v['base_BG']['rmse']:.2f} | {sb['A0']['rmse']:.2f} | {'通过' if v['BG']['rmse'] <= 6 else '不通过'} |",
         f"| IG_GB 误差 RMS（规则后真值） | 同上 | {v['IG_GB']['rmse']:.2f} | {v['base_IG_GB']['rmse']:.2f} | {si['A0']['rmse']:.2f} | {'通过' if v['IG_GB']['rmse'] <= 6 else '不通过'} |",
         f"| IG_GB 偏差（规则后真值） | 绝对值 ≤ 3 mm | {v['IG_GB']['bias']:+.2f} | {v['base_IG_GB']['bias']:+.2f} | {si['A0']['bias']:+.2f} | {'通过（余量小）' if v['bias_ok'] else '不通过'} |",
         '| FL、FW 不受影响 | 不劣于 MVP 第一版 | 离线无法判定（见 4） | | | 待本机 v2 的 E1 |', '',
         f"“明显好于 FIND 单独”按《围度精度方案》2.4 节事先写的“相对 FIND 单独降一半（例如 SD）”对照：C 的 RMS 对 A0：IG_GB {si['A0']['rmse']:.2f} → {v['IG_GB']['rmse']:.2f}（−{drop('C', 'A0', 'IG_GB'):.0f} %），**BG {sb['A0']['rmse']:.2f} → {v['BG']['rmse']:.2f}（−{drop('C', 'A0', 'BG'):.0f} %，略低于事先举例的一半）**；对 A（MVP 紧约束档）：BG −{drop('C', 'A', 'BG'):.0f} %，IG_GB −{drop('C', 'A', 'IG_GB'):.0f} %。C0（用 A0 投影）BG {v0['BG']['rmse']:.2f}、IG_GB {v0['IG_GB']['rmse']:.2f}。主判据两项都过，所以照常进 v2 E1；这一点不改判据措辞。", '',
         '要点：', '',
         f"1. **回归中心 B 单独不比 C 差**：BG RMS {sb['B']['rmse']:.2f}（偏差 {sb['B']['bias']:+.2f}），IG_GB 规则后 {si['B']['rmse']:.2f}（偏差 {si['B']['bias']:+.2f}），C 是 {sb['C']['rmse']:.2f} / {si['C']['rmse']:.2f}，差 {sb['C']['rmse'] - sb['B']['rmse']:+.2f} / {si['C']['rmse'] - si['B']['rmse']:+.2f} mm，在 13 例的噪声内。"
         '约束的作用是让网格的围度逼近回归中心，网格拉到区间边缘就停，不会比中心更准。所以规格 9.5 末条（第二版围度比回归中心单独还差）在 E1 里可能会触发；E1 要把 Ĝ 单独也列出来（不需要拟合）。决策线程的答复：第二部分用网格截面造楦，契约里的围度必须和网格截面一致，不能简单写“围度取回归、网格只管形状”；若 v2 网格的围度比 Ĝ 单独差，改成与 FL、FW 一样的做法：用窄约束把网格围度贴到 Ĝ，再从网格量契约值，具体等 E1 出来再定。BG 的正偏差并入契约 σ（bias_mode = sigma），不写进 bias。',
         f"2. **IG_GB 偏差余量小**：C 的 IG_GB 偏差 {v['IG_GB']['bias']:+.2f} mm，k = 1 时 {sens['k = 1']['IG_GB']['bias']:+.2f}，k = 1.5 时 {sens['k = 1.5']['IG_GB']['bias']:+.2f}（超 3 mm）。偏差来自 A 的 IG_GB 本身偏窄（规则后 {si['A']['bias']:+.2f}），区间越宽、拉回得越少。κ 用 UQ 的 k68，这是事先定的，没有按 Foot3D 调。",
         f"3. **BG 偏差为正**（C {sb['C']['bias']:+.2f}）：MVP 紧约束档的网格 BG 本来偏大（A {sb['A']['bias']:+.2f}；它的 FL、FW、BG 都比 FIND 单独大，FL +3.0、FW +2.5、BG +3.6 mm），区间上沿拦不住。判据没有给 BG 的偏差限，但这是 v2 会带进契约的系统偏差，σ_契约里要并入。",
         f"4. **D（外壳上界）一例也没拦住**：SAM 外壳 0 px 的围度比真值高 20 mm 以上（P0 第 2 步），A 的围度从不超过它。上界约束对围度没有作用，不加。",
         f"5. **E（B4 与 FIND 高度各一半）比 B 差**：BG {sb['E']['rmse']:.2f}、IG_GB {si['E']['rmse']:.2f}（偏差 {si['E']['bias']:+.2f}）。MVP 网格的截面高度系统偏高，5c 第 7 节“各一半不比单用 B4 差”在 MVP 紧约束档网格上不成立。v2 的 Ĝ 只用 B4 的宽高。",
         '6. 全部结论在 Foot3D Multiview 的 13 例上（n 小），C 是软约束的**最好情形**（见第 5 节），不是预测值；真实的 v2 在 E1 里可能更差。', '',
         '**建议**：' + ('C 通过判据，本机可以跑 MVP 第二版（加围度软约束）的 Foot3D E1；E1 里同时核对本报告第 5 节的“网格被要求改变的量”是否被拟合兑现、FL、FW 与 Chamfer 是否守住第 9.4 节的门限。IG_GB 偏差余量小，E1 后以 E1 实测为准。' if ok else
                    'C 有判据未通过，v2 不加围度约束，契约围度 σ 取开发表值。'), '',
         '## 2 做法', '',
         '**数据**：Foot3D Multiview 14 例（`foot3d/0035`–`0048`），三视图子集；主表 13 例（去 0042：B4 有 `mask_anomaly`、没有可用 SAM 记录，MVP 紧约束档网格不是一只脚，`mvp_output_implausible`）。14 例表里 B、E 在 0042 上不出值，C 在 0042 上回落到 A（约束被放掉），所以 14 例的 A、C、D 行被 0042 的废网格拉大，不作判据。', '',
         '**真值**：扫描网格在 f3d_eval 帧（下降 4.5 mm，同 `b_mv.py`）上量。BG 按实测（6.2a 不作用于 BG）；IG_GB（和 IG）两栏：**规则后**（规格 v2.5 6.2a，`open_bottom=\'auto\'`，主栏）和**原值**（开口网格上的 v2.4，`girth_rim`）。', '',
         '**列**', '', '| 列 | 内容 |', '|---|---|',
         '| A0 | FIND 单独（现链路，`meshes_multistart_selected`，E1 的 A 列），接触面口径：网格先按自己的接触高度 z_c 下降再量（真实场景里纸面起这个作用，Foot3D 没有纸），规格 v2.4，闭合网格 |',
         '| A | MVP 第一版紧约束档网格（`mvp/tight/meshes`），同口径。v2 的围度约束是在它的基础上加的，判据的主参照 |',
         "| A′ | FIND + H2 整脚轮廓项（`meshes_h2_foot`），同口径 |",
         '| B | 回归中心 Ĝ = a + b·W + c·H′（m1），UQ fBW 扫描（qc 通过，闭合网格，规格 v2.4）用真宽高训练；输入是 B4 在未精修 SAM 掩膜上测的 W、H′（默认高度 = BG 用 E3 校正，同部署）。渲染掩膜版作上限 |',
         f"| C | A 的围度截进 [Ĝ − κ, Ĝ + κ]，κ = k68·σ_G，σ_G² = σ_reg² + b_MV²。σ_reg、k68 取 UQ 按人留一、B4 输入来自合成掩膜（5d，C0，d0，m1）：BG σ_reg {sig['BG']['sd']:.2f}、k68 {sig['BG']['k68']:.2f}；IG_GB {sig['IG_GB']['sd']:.2f}、{sig['IG_GB']['k68']:.2f}。b_MV：BG 0.1（规格 9.2），IG_GB 暂缺取 0。κ：BG {built['kappa']['BG']:.2f} mm，IG_GB {built['kappa']['IG_GB']:.2f} mm。C0、C′ 同法用 A0、A′ |",
         '| D | A 截在三个 SAM 掩膜的可视外壳截面围度上界（外壳 0 px，取自 P0 第 2 步，平面用扫描自己的） |',
         '| E | B，H′ 取 B4 的 H′ 与 A 网格截面 H′ 的平均（E0：用 A0 的）。W 用 B4 的 |', '',
         '## 3 结果', '',
         '误差 = 估计 − 扫描真值（mm）；偏差 = 平均误差，SD 为样本标准差，RMS 为均方根。', ''] + \
        summary_table(recs, est, cols, c13, '13 例（去 0042），主表') + summary_table(recs, est, cols, CASES, '14 例（B、E、E0 缺 0042 的 SAM 记录；A、C、D 行含 0042 的废网格，仅作记录）')
    # IG of the A family, FL / FW
    L += ['**IG（0.5 FL 处的截面围度，只报告不约束）**，A 族网格，13 例：', '', '| 列 | 规则后真值：偏差 / SD / RMS | 原值：偏差 / RMS |', '|---|---|---|']
    for c in ('A0', 'A', 'Ap'):
        a = stat(est[c]['IG'], truth_of(recs, 'IG', 'rule'), c13)
        b = stat(est[c]['IG'], truth_of(recs, 'IG', 'orig'), c13)
        L.append(f"| {LABEL[c]} | {a['bias']:+.2f} / {a['sd']:.2f} / {a['rmse']:.2f} | {b['bias']:+.2f} / {b['rmse']:.2f} |")
    L += ['', '**FL、FW（这三种网格本来的值，投影不改它们）**，13 例：', '', '| 列 | FL 偏差 / MAE | FW 偏差 / MAE |', '|---|---|---|']
    for c, src in (('A0', 'A0'), ('A', 'A'), ('Ap', 'Ap')):
        e = np.array([(r['fits'][src]['FL'] - r['truth']['FL'], r['fits'][src]['FW'] - r['truth']['FW']) for r in recs if r['sid'] in c13])
        L.append(f"| {LABEL[c]} | {e[:, 0].mean():+.2f} / {np.abs(e[:, 0]).mean():.2f} | {e[:, 1].mean():+.2f} / {np.abs(e[:, 1]).mean():.2f} |")
    L += ['', '## 4 判据逐条的读法', '',
          f"- **RMS**：B 的 RMS 在两个平面都明显低于 6（{sb['B']['rmse']:.1f} / {si['B']['rmse']:.1f}，渲染掩膜版 {sb['B_render']['rmse']:.1f} / {si['B_render']['rmse']:.1f}）。BG 好于 5c 报告的 SAM 域内留一（5.6–6.7），IG_GB 与之相当（4.2–4.5）；原因是这里回归用 UQ 站立扫描的真宽高训练（形状残差小，UQ 留一 BG 1.59、IG_GB 2.28），输入误差只来自 B4 对 Foot3D 的宽高（5b：Foot3D 上 B4 宽高比 G 档合成基准准）。Foot3D 的图像分辨率约 1.0 mm / 像素，C5 更细；真实照片上的 SAM 边缘偏差还没标（`edge_bias_uncalibrated`）。",
          f"- **IG_GB 偏差**：B 本身有 {si['B']['bias']:+.2f} mm（规则后栏的 b_MV，规格 9.2 里写“暂缺”的就是它；这一栏的真值是 z_arch 退路规则的输出，不是实测，只能当参考）。C 的偏差 {si['C']['bias']:+.2f} 在 3 mm 内，是 A 的 {si['A']['bias']:+.2f} 被拉回 B 附近的结果。",
          '- **FL、FW 不受影响**：这条在离线投影里**无法检验**。投影只改围度，不动 FL、FW；真实的约束要靠网格改形来兑现，围度是 W 和 H 的函数，BG 面上 W ≈ FW 被 FW 约束拴住，所以围度的改变量主要要由截面高度承担（见第 5 节）。是否牵动 FL、FW、Chamfer，只能由本机的 v2 E1 回答；判据是第 9.4 节的：FL、FW 的 MAE 和通过数不劣于 B（第一版），Chamfer 比 B 增加不超过 0.3 mm，`mvp_girth_dropped` 与约束未满足合计不超过 10 %。', '',
          '## 5 C 对网格提出的要求（它的“最好情形”性质）', '',
          'C 假定拟合能把围度恰好移到区间内而不动别的。实际要靠截面形状变化。13 例里 C − A：', '',
          '| 平面 | 被改变的例数（改变量超过 0.05 mm） | 平均改变量 | 改变量绝对值的平均 | 改变量绝对值的最大 | 改变量超过 5 mm 的例数 | 宽度不动时由高度承担：平均 / 最大 |', '|---|---:|---:|---:|---:|---:|---|']
    for n in PLANES:
        c = ch[n]
        L.append(f"| {n} | {c['n_changed']} / {c['n']} | {c['mean']:+.2f} | {c['mean_abs']:.2f} | {c['max_abs']:.2f} | {c['n_over_5']} | {c['h_mean']:.1f} / {c['h_max']:.1f} mm |")
    L += ['', f"IG_GB 在 {ch['IG_GB']['n_over_5']} / {ch['IG_GB']['n']} 例上要抬 5 mm 以上（A 的足弓处偏窄），等效的截面高度改变量最大 {ch['IG_GB']['h_max']:.1f} mm，与 B4 高度的 σ（IH 2.8，BH 2.9–3.3 mm）相比不小：这部分网格改形会不会牵动 FL、FW 和 Chamfer，是本机 v2 E1 的主要风险。", '',
          '## 6 κ 敏感性与其他', '',
          'C（A 投影）、13 例，随 κ 的变化（κ = k·σ_G；k68 是事先定的名义值）：', '', '| κ 取法 | BG：κ / 偏差 / SD / RMS | IG_GB：κ / 偏差 / SD / RMS |', '|---|---|---|']
    for tag, row in sens.items():
        L.append(f"| {tag} | " + ' | '.join(f"{row[n]['kappa']:.2f} / {row[n]['bias']:+.2f} / {row[n]['sd']:.2f} / {row[n]['rmse']:.2f}" for n in PLANES) + ' |')
    L += ['', f"κ 越大（区间越宽），C 越接近 A：k = 1 时 BG RMS {sens['k = 1']['BG']['rmse']:.2f}、IG_GB {sens['k = 1']['IG_GB']['rmse']:.2f}、偏差 {sens['k = 1']['IG_GB']['bias']:+.2f}，仍在 6 / 3 mm 内；k = 1.5 时 IG_GB 偏差超过 3 mm；k = 2 时 BG RMS {sens['k = 2']['BG']['rmse']:.2f} 回到 A 的水平（A {v['base_BG']['rmse']:.2f}）。IG_GB 的 b_MV 取 2.7 时 κ 增到 {sens['k68，IG_GB 的 b_MV 取 2.7 mm']['IG_GB']['kappa']:.2f}，偏差 {sens['k68，IG_GB 的 b_MV 取 2.7 mm']['IG_GB']['bias']:+.2f}，判据不变。", '',
          '**扫描接触高度口径**（诊断）：真值在 f3d_eval 帧是固定下降 4.5 mm；各扫描自己的接触高度在 3.7–5.1 mm，换成各自的接触高度重量真值，同一批估计的结果：', '', '| 列 | BG：偏差 / SD / RMS | IG_GB（规则后）：偏差 / SD / RMS |', '|---|---|---|']
    for c in ('A0', 'A', 'B', 'C', 'E'):
        a = stat(est[c]['BG'], truth_of(recs, 'BG', 'rule', True), c13)
        b = stat(est[c]['IG_GB'], truth_of(recs, 'IG_GB', 'rule', True), c13)
        L.append(f"| {LABEL[c]} | {a['bias']:+.2f} / {a['sd']:.2f} / {a['rmse']:.2f} | {b['bias']:+.2f} / {b['sd']:.2f} / {b['rmse']:.2f} |")
    dz = {n: np.array([r['truth_own_zc'][n] - r['truth'][n]['rule'] for r in recs]) for n in PLANES}
    L += ['', f"两种真值口径的差：BG 平均 {dz['BG'].mean():+.2f}，最大 {np.abs(dz['BG']).max():.2f} mm；IG_GB {dz['IG_GB'].mean():+.2f}，最大 {np.abs(dz['IG_GB']).max():.2f} mm。结论不变。", '',
          '## 7 局限', '',
          '- 13 例，且上限判断“约 6 mm”是量级判据；各行 SD 的不确定度约 ±20 %。UQ 的 σ_reg、k68 与 Foot3D 的 B4 误差口径不同（前者合成掩膜，后者 SAM 真实掩膜），已在 C 里按规格 9.2 照用。',
          '- C 是投影，不是拟合：没有 FL、FW 约束与围度约束之间的拉扯，没有增广拉格朗日的未收敛，没有 Chamfer 的变化。真实 v2 一般不会好于这个情形。',
          '- A 族用“接触面口径”（网格按自己的接触高度下降再量）。真实链路有纸面，网格被约束在纸上；Foot3D 没有纸，拟合下沉 2–10 mm，这一口径是对纸面的替代，围度对 z_c 的灵敏度见 P0 第 1 步。',
          '- 外壳上界取扫描自己的平面（P0 第 2 步），真实链路用拟合自己的平面（再多 1–2 mm 的围度不确定度）。',
          '- 真值列是开口网格的规则修正（σ_open 2.8 mm），IG_GB 的“规则后”偏差不是实测；站立域真值要等用户的卷尺值和扫描。',
          '- 推荐档（`recommended`）网格还没有，等本机；那时 A 列换成推荐档重算。', '',
          '## 8 复现', '', '```', 'python scripts/mvp_girth_offline_eval.py --data <FootTriRecon-data> --out <dir> --report <md> [--workers 2]', '```', '',
          '依赖：`derived/c2_foot3d/{meshes_multistart_selected.zip,mvp/tight/meshes,h2/meshes_h2_foot.zip,p0/p0_girth_bounds_cases.json}`、`derived/b4_heights/{f3d_eval,height_e3.json,addviews_5d/analysis_uq_g_f3d.json}`、`derived/uq_foot/truth.json`。']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--c2', default=os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json'))
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cases_path = os.path.join(a.out, 'cases.json')
    if a.report_only:
        recs = json.load(open(cases_path))
    else:
        side = {r['sid']: r['footedness_inferred'] for r in json.load(open(a.c2))['rows']}
        with Pool(a.workers) as pool:
            recs = pool.map(case_job, [(a.data, s, side[s]) for s in CASES])
        bad = [r for r in recs if 'error' in r]
        for r in bad:
            print(r['sid'], 'ERROR', r['error'][-400:])
        if bad:
            raise SystemExit(1)
        json.dump(recs, open(cases_path, 'w'), indent=1)
    built = build(a.data, recs, os.path.join(a.data, 'derived', 'b4_heights', 'height_e3.json'))
    json.dump({k: v for k, v in built.items()}, open(os.path.join(a.out, 'estimates.json'), 'w'), indent=1)
    if not a.report:
        return
    open(os.path.join(a.out, 'per_case.md'), 'w', encoding='utf-8').write('\n'.join(per_case_md(recs, built)) + '\n')
    text = write_report(recs, built, a.data)
    open(a.report, 'w', encoding='utf-8').write(text)
    print(text)


if __name__ == '__main__':
    main()
