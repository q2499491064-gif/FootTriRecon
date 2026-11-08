"""b_MV of the MVP second version (spec section 9.2): the hold-out bias of the UQ fBW girth regression on the Foot3D Multiview 14, with the widths and heights that B4 measures.

    python scripts/b_mv.py --data <FootTriRecon-data> [--out-json b_mv.json] [--report b_mv.md]

Regression: m1, G = a + b W + c H' on the UQ fBW scans (qc ok), BG and IG_GB (the fit of `uq_foot_analyze.py`).  Hold-out = G_hat - G on the Multiview cases:
  inputs  - the TRUE W, H' of the GT scan sections, or the B4 W, H' of `derived/b4_heights/f3d_eval` (mask type gt_render = masks rendered from the scan, or sam = SAM masks; heights 'default' =
            E3-corrected BG as deployed, or 'E1'); 0042 has no usable SAM record.
  truth G - as stored in the f3d_eval records (spec v2.4 on the bottom-open GT mesh = the `girth_rim` of `measure_foot`), and with the 6.2a fallback (`measure_foot(open_bottom='auto')`, z_arch rule) of
            the GT mesh, the two columns of the v2.5 validation report 5.2 (original / after the rule).  The GT meshes are measured in the frame of the f3d_eval records (z lowered by FLOOR = 4.5 mm, as in
            `b4_height_eval_foot3d.load_case`); without it the contact band sits at the wrong height and every girth of the open mesh changes by several mm.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from girth_regression_r2 import design, fit, load_multiview  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from uq_foot_analyze import arrays  # noqa: E402

PLANES = ('BG', 'IG_GB')
FLOOR = 4.5


def stats(e):
    e = np.asarray(e, float)
    return dict(n=len(e), bias=float(e.mean()), sd=float(e.std(ddof=1)) if len(e) > 1 else float('nan'), rmse=float(np.sqrt(np.mean(e ** 2))), maxabs=float(np.abs(e).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-json')
    ap.add_argument('--report')
    a = ap.parse_args()
    uq = json.load(open(f'{a.data}/derived/uq_foot/truth.json'))['scans']
    fb = [r for r in uq if r['loading'] == 'fBW' and r.get('qc_ok', True)]
    coef = {}
    for n in PLANES:
        d = arrays(fb, n)
        coef[n] = fit('m1', design('m1', d['W'], d['Hp']), d['G'])
    f3d = f'{a.data}/derived/b4_heights/f3d_eval'
    e3 = json.load(open(f'{a.data}/derived/b4_heights/height_e3.json'))
    # GT of the Multiview cases with the 6.2a fallback
    side = {r['sid']: r['footedness_inferred'] for r in json.load(open(os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json')))['rows']}
    g62 = {}
    for sid, sd in side.items():
        V, F = load_obj(f'{gt_root(a.data)}/{sid}/mesh.obj')
        V = V * 1000.0
        V[:, 2] -= FLOOR
        m = measure_foot(V, F, footedness=sd, open_bottom='auto')
        ob = m.get('open_bottom') or {}
        g62[sid] = {n: float(m[n]) for n in PLANES}
        g62[sid]['rim'] = {n: float(ob['girth_rim'][n]) for n in PLANES} if ob.get('girth_rim') else None
        g62[sid]['open_bottom'] = bool(ob.get('mesh_open_bottom'))
    out = dict(coef_fbw_m1={n: coef[n].tolist() for n in PLANES}, rows={}, summary={})
    # true inputs
    true_rows = []
    for f in sorted(glob.glob(f'{f3d}/*_gt_render.json')):
        r = json.load(open(f))
        true_rows.append(dict(sid=r['sid'], **{n: r['truth']['planes'][n] for n in PLANES}))
    for n in PLANES:
        pred = np.array([coef[n] @ np.array([1.0, t[n]['W'], t[n]['Hp']]) for t in true_rows])
        out['summary'][f'true inputs / {n}'] = dict(vs_stored=stats(pred - np.array([t[n]['G'] for t in true_rows])), vs_6_2a=stats(pred - np.array([g62[t['sid']][n] for t in true_rows])))
    for scheme in ('default', 'E1'):
        mv = load_multiview(f3d, e3, scheme)
        for kind, byplane in mv.items():
            for n in PLANES:
                rows = byplane.get(n, [])
                if not rows:
                    continue
                pred = np.array([coef[n] @ np.array([1.0, x['W'], x['Hp']]) for x in rows])
                tag = f'B4 inputs, {kind} masks, heights {scheme} / {n}'
                out['summary'][tag] = dict(vs_stored=stats(pred - np.array([x['G'] for x in rows])), vs_6_2a=stats(pred - np.array([g62[x['sid']][n] for x in rows])),
                                           input_error=dict(W=stats([x['W'] - x['W_true'] for x in rows]), Hp=stats([x['Hp'] - x['Hp_true'] for x in rows])))
                out['rows'][tag] = [dict(sid=x['sid'], G_hat=float(p), G_stored=x['G'], G_6_2a=g62[x['sid']][n], W=x['W'], Hp=x['Hp']) for x, p in zip(rows, pred)]
    out['g62'] = g62
    L = ['# b_MV：UQ fBW 围度回归（m1）在 Foot3D Multiview 14 上的留出偏差', '',
         'G_hat − G（mm）；回归系数来自 UQ 站立（fBW）qc 通过的脚；Multiview 真值 G 取两栏：原值（规格 v2.4，开口 GT 网格，即 f3d_eval 记录里的值和 `girth_rim`），规则后（规格 v2.5 6.2a 退路，z_arch）。'
         '两栏对应《开口网格围度验证_v2.5》第 5.2 节的两栏。', '',
         '| 输入 | 平面 | n | 偏差，规则后（v2.5） | SD | RMSE | 偏差，原值（v2.4） | SD |', '|---|---|---|---|---|---|---|---|']
    for tag, v in out['summary'].items():
        n_ = tag.split(' / ')[1]
        L.append(f"| {tag.split(' / ')[0]} | {n_} | {v['vs_6_2a']['n']} | {v['vs_6_2a']['bias']:+.2f} | {v['vs_6_2a']['sd']:.2f} | {v['vs_6_2a']['rmse']:.2f} | {v['vs_stored']['bias']:+.2f} | {v['vs_stored']['sd']:.2f} |")
    L += ['', '规则后 − 原值 的 Multiview GT 围度（mm）：']
    for n in PLANES:
        d = [g62[t['sid']][n] - t[n]['G'] for t in true_rows]
        L.append(f'- {n}：平均 {np.mean(d):+.2f}，SD {np.std(d, ddof=1):.2f}，范围 {min(d):+.2f} … {max(d):+.2f}；GT 网格被判为开口的 {sum(g62[t["sid"]]["open_bottom"] for t in true_rows)} / {len(true_rows)}')
    L += ['', '读法：',
          '- BG 过球围平面，不触发开口规则（两栏相同）。b_MV(BG)：真值宽高下 +0.55 mm；B4 的宽高（默认高度）下 +0.08（渲染掩膜）/ −0.01（SAM），都在 ±0.6 mm 以内。SD 3.1–3.9 mm 是 B4 宽高误差带来的离散'
          '（UQ 留一 σ_reg 1.59 之外），应进 σ_reg 的 R2 口径，不属于 b_MV。E1 高度口径下 BG 偏差 +5.0 / +5.2 mm，不是部署口径（部署用默认的 E3 校正高度）。',
          '- IG_GB：原值栏 −5.64 mm 是开口 GT 网格里足弓被填到地面的域偏差（规则后 − 原值 平均 −6.11 mm，14/14 触发）；规则后栏真值宽高下 +0.46 mm（SD 2.18），退路规则把这个域偏差去掉了。'
          '但这一栏的真值本身是 z_arch 退路规则的输出（σ_open 2.8 mm，扁平足会偏小），不是独立实测，只能当“修正后的留出参考”，不能当 b_MV 的无偏估计。'
          'B4 的宽高下规则后栏 +2.92 / +2.67 mm：B4 的高度 H′ 偏大把偏差推到正侧，这是 B4 高度偏差的下游效应，不是回归偏差。',
          '- 与《开口网格围度验证_v2.5》第 5.2 节的数字（BG +0.45、IG_GB 原值 −5.88 / 规则后 +0.23）对不上的 0.1–0.25 mm 来自 UQ 训练真值的口径：验证脚本的训练 G 用 `closed_girth`（4 mm 接触带，网格先减 floor_offset），比 truth.json 的 G 平均低 0.2 mm'
          '（BG −0.22，IG_GB −0.21，SD 0.3–0.5）；本脚本的训练和 Multiview 真值都取 truth.json / f3d_eval 同一套 `plane_truths`，口径一致，数字以本脚本为准，两者差别约 0.2 mm，远小于 UQ 留一 σ_reg 1.59 mm。']
    if a.out_json:
        json.dump(out, open(a.out_json, 'w'), indent=1)
    if a.report:
        open(a.report, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
