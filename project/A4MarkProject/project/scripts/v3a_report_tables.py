"""v3 part A: the tables of the report from the result files of `v3a_analyze.py`, `v3a_toe_analyze.py`, `v3a_w2_analyze.py`, `v3a_toe_diag.py` and `v3a_real_check.py` (numbers only, no text).

    python scripts/v3a_report_tables.py --res <v3a_analyze out> --toe <v3a_toe_analyze out> --w2 <v3a_w2_analyze out> --real <dir of real_check_*.json> --out tables.md
"""
import argparse
import json
import os

import numpy as np

CRIT_BIAS, CRIT_SD = 0.3, 0.8
TIERS = (('frame', '480×640'), ('rect', '矫正图 1080×1920'))
SETS = (('uq_fBW', 'UQ fBW（主集）'), ('uq_mBW', 'UQ mBW'), ('f3d_A', 'Foot3D 姿态 A'), ('f3d_mv', 'Foot3D Multiview'))


def f(x, nd=2, plus=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '—'
    return f'{x:+.{nd}f}' if plus else f'{x:.{nd}f}'


def ci(d, key, nd=2):
    v = d.get(key)
    return '' if not v else f' [{v[0]:.{nd}f}, {v[1]:.{nd}f}]'


def passes(d):
    return d.get('n', 0) >= 3 and abs(d['bias']) <= CRIT_BIAS and d['sd'] <= CRIT_SD


def mark(d):
    return '过' if passes(d) else '未过'


def load(p):
    return json.load(open(p))


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] + ['---:'] * (len(head) - 1)) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def heel_main(summ):
    out = []
    for tier, tn in TIERS:
        S = summ[f'uq_fBW/{tier}']['summary']
        rows = []
        for m, mn in (('sphere', '切线球（现行 B4）'), ('shell', '外壳按规格高度（已失败的对照）'), ('c1', '候选 1（PPCA 先验 + 条件化）'), ('ridge', '候选 2 岭回归'), ('gp', '候选 2 高斯过程')):
            d = S[m]
            rows.append([mn, d['n'], f(d['bias'], 2, True) + ci(d, 'bias_ci95'), f(d['sd']) + ci(d, 'sd_ci95'), f(d['mae']), f(d['max_abs'], 1), f'{d["loa_lo"]:+.2f} … {d["loa_hi"]:+.2f}',
                         f(d['coverage90'], 3), f(d['coverage95'], 3), f(d['width90_median'], 1), mark(d)])
        out.append(f'**{tn}**（UQ fBW，{summ[f"uq_fBW/{tier}"]["n_runs"]} 次渲染 / {summ[f"uq_fBW/{tier}"]["n_subjects"]} 人）\n\n' + table(
            ['方法', 'n', '偏差 [95% CI]', 'SD [95% CI]', 'MAE', '最大', '95% 一致性界', '90% 覆盖', '95% 覆盖', '90% 区间中位宽', '判据'], rows))
        c = S['c1']
        out.append(f'候选 1：k 选择 {c["k_counts"]}，后验 SD 中位 {c["posterior_sd_median"]:.2f}，后验 95% 区间的实际覆盖 {c["posterior_cover95"]:.3f}。')
    return '\n\n'.join(out)


def heel_sets(summ):
    rows = []
    for kind, kn in SETS:
        for tier, tn in TIERS:
            k = f'{kind}/{tier}'
            if k not in summ:
                continue
            S = summ[k]['summary']
            rows.append([kn, tn, summ[k]['n_runs'], summ[k]['n_subjects']] + [f'{f(S[m]["bias"], 2, True)} / {f(S[m]["sd"])}' for m in ('sphere', 'shell', 'c1', 'ridge', 'gp')])
    return table(['集', '分辨率', 'n', '人数', '切线球 偏差/SD', '外壳 偏差/SD', '候选 1 偏差/SD', '岭回归 偏差/SD', 'GP 偏差/SD'], rows)


def cross(cd):
    rows = []
    for key, v in cd.items():
        name, tier = key.rsplit('/', 1)
        rows.append([name, dict(TIERS)[tier], v['k'], v['n_train'], v['n_test']] + [f'{f(v[m]["bias"], 2, True)} / {f(v[m]["sd"])}' for m in ('cand1', 'sphere', 'shell', 'ridge_alpha10')])
    return table(['训练 → 测试', '分辨率', 'k', '训练次数', '测试次数', '候选 1', '切线球', '外壳', '岭回归'], rows)


def ablations(ab):
    out = []
    names = (('baseline', '基线（候选 1，k 取 UQ fBW 的众数）'), ('seg8', '剪影边缘段 8 mm（基线 15）'), ('seg25', '剪影边缘段 25 mm'), ('ground_off', '地面约束关'), ('top_on', '俯视图开'),
             ('no_cap_top', '不用后跟帽顶（≥ 帽顶高度的切线）'), ('noise_model_0.5', '模型噪声 0.5 px（渲染仍 1 px）'), ('noise_model_2', '模型噪声 2 px（渲染仍 1 px）'), ('thin_x2', '观测抽稀 ×2'), ('thin_half', '观测抽稀 ×0.5'))
    rows = []
    for nm, label in names:
        r = [label]
        for tier, _ in TIERS:
            d = ab.get(f'{tier}/{nm}', {})
            r += [f(d.get('bias'), 2, True), f(d.get('sd'))]
        rows.append(r)
    out.append('**分析端的变体**（主渲染集，平凡留一，k 固定；同一批渲染）\n\n' + table(['变体', '480×640 偏差', '480×640 SD', '矫正图 偏差', '矫正图 SD'], rows))
    rows = []
    for tag, lab in (('abl_noise0.5', '渲染边缘噪声 0.5 px'), ('abl_noise2', '渲染边缘噪声 2 px'), ('abl_cone', '渲染加小腿圆锥（俯视关）'), ('abl_cone+top', '渲染加小腿圆锥（俯视开）'), ('abl_corr3.75', '渲染噪声相关长度 3.75 px（模型核仍 15 px）')):
        r = [lab]
        for tier, _ in TIERS:
            v, b = ab.get(f'{tag}/{tier}/variant'), ab.get(f'{tag}/{tier}/main_same_scans')
            if v is None:
                r += ['—', '—', '—', '—']
                continue
            r += [f'{f(v["bias"], 2, True)} / {f(v["sd"])}', f'{f(b["bias"], 2, True)} / {f(b["sd"])}']
        rows.append(r)
    out.append('**渲染端的变体**（34 人子集；同一批人的主渲染作对照，平凡留一）\n\n' + table(['变体', '480×640 变体 偏差/SD', '480×640 同人主渲染 偏差/SD', '矫正图 变体 偏差/SD', '矫正图 同人主渲染 偏差/SD'], rows))
    return '\n\n'.join(out)


def a3(a):
    out = []
    rows = []
    for kind, kn in SETS:
        d = a[kind]
        rows.append([kn, d['n_renders'], f(d['z_median']['median'], 1), f'{d["z_median"]["q25"]:.1f} … {d["z_median"]["q75"]:.1f}', f(d['z_p10']['median'], 1), f(d['z_min']['median'], 1), f(d['share_median_in_18_35'], 3),
                     f(d['pternion_z_median'], 1), f(d['pternion_on_edge_view'], 3), f(d['pternion_on_edge_any_view'], 3), f(d['edge_dist_mm_median'], 2), f(d['spearman_z_median_vs_delta']['rho'], 2)])
    out.append(table(['集', '渲染数', '生成点高度中位（mm）', '四分位', 'P10', '最小', '中位落在 18–35 mm 的比例', 'pternion 高度中位', 'pternion 在某视图边缘上（视图）', '（任一视图）', 'pternion 到边缘中位距离', '高度中位与 Δ 的 Spearman'], rows))
    d = a['uq_fBW']
    rows = []
    for k, v in d['by_delta'].items():
        lo, hi = k.split('..')
        lab = f'{lo} … {hi}'.replace('-1e+09', '−∞').replace('1e+09', '+∞')
        rows.append([lab, v['n'], f(v['z_median_median'], 1), f(v['z_p10_median'], 1), f(v['z_min_median'], 1), f(v['on_edge'], 3), f(v['angle_median'], 1)])
    out.append('相机沿足轴相对后跟的位置 Δ（UQ fBW，视图单位；Δ > 0：相机在后跟前方）：\n\n' + table(['Δ（mm）', '视图数', '生成点高度中位', 'P10 中位', '最小中位', 'pternion 在边缘上', '视线与 pternion 外法向夹角中位（°，> 90 背向相机）'], rows))
    return '\n\n'.join(out)


def toe_main(st):
    out = []
    for tier, tn in TIERS:
        S = st[f'uq_fBW/{tier}']['summary']
        rows = []
        for m, mn in (('sphere', '现行趾球（B4 切线球）'), ('shell', '外壳按规格（趾端）'), ('c1', 'A4b 趾端支撑函数先验'), ('t1', 'A4c T1 局部趾尖拟合'), ('ridge', '候选 2 岭回归（趾端版）'), ('gp', '候选 2 GP（趾端版）')):
            d = S[m]
            rows.append([mn, d['n'], f(d['bias'], 2, True) + ci(d, 'bias_ci95'), f(d['sd']) + ci(d, 'sd_ci95'), f(d['mae']), f(d['max_abs'], 1), f'{d["loa_lo"]:+.2f} … {d["loa_hi"]:+.2f}',
                         f(d.get('coverage90'), 3) if m != 't1' else '—', mark(d)])
        out.append(f'**{tn}**（UQ fBW，{st[f"uq_fBW/{tier}"]["n_runs"]} 次渲染 / {st[f"uq_fBW/{tier}"]["n_subjects"]} 人；趾端误差用“向前为正”：正 = 估计的趾端比真值靠前，FL 偏长）\n\n'
                   + table(['方法', 'n', '偏差 [95% CI]', 'SD [95% CI]', 'MAE', '最大', '95% 一致性界', '90% 覆盖', '判据'], rows))
        out.append(f'A4b：k 选择 {S["c1"]["k_counts"]}，后验 SD 中位 {S["c1"]["posterior_sd_median"]:.2f}，后验 95% 覆盖 {S["c1"]["posterior_cover95"]:.3f}。')
    return '\n\n'.join(out)


def toe_sets(st):
    rows = []
    for kind, kn in SETS:
        for tier, tn in TIERS:
            k = f'{kind}/{tier}'
            if k not in st:
                continue
            S = st[k]['summary']
            rows.append([kn, tn, st[k]['n_runs'], st[k]['n_subjects']] + [f'{f(S[m]["bias"], 2, True)} / {f(S[m]["sd"])}' for m in ('sphere', 'shell', 'c1', 't1', 'ridge', 'gp')])
    return table(['集', '分辨率', 'n', '人数', '现行趾球', '外壳', 'A4b', 'T1', '岭回归', 'GP'], rows)


def toe_diag(dg):
    rows = []
    for k, v in dg.items():
        rows.append([k, v['n'], f(v['bias'], 2, True), f(v['sd']), f(v['robust_sd']), v['n_abs_gt_3']])
    return table(['设定（分辨率/训练集/k[/评价对象]）', 'n', '偏差', 'SD', '稳健 SD（MAD×1.4826）', '|误差| > 3 mm 的次数'], rows)


def fl_both(fl):
    rows = []
    names = (('sphere', '现行：两端切线球'), ('heel_c1_toe_sphere', '后跟候选 1 + 趾端现行球'), ('heel_c1_toe_t1', '后跟候选 1 + 趾端 T1'), ('heel_sphere_toe_c1', '后跟现行球 + 趾端 A4b'), ('c1', '两端都用先验（候选 1 + A4b）'),
             ('ridge', '两端候选 2 岭回归'), ('gp', '两端候选 2 GP'), ('toe_t1_only', '后跟现行球 + 趾端 T1'))
    for kind, kn in SETS:
        for tier, tn in TIERS:
            d = fl.get(f'{kind}/{tier}')
            if not d:
                continue
            rows.append([kn, tn, d['n']] + [f'{f(d[m]["bias"], 2, True)} / {f(d[m]["sd"])}' if m in d else '—' for m, _ in names])
    return table(['集', '分辨率', 'n'] + [n for _, n in names], rows)


def w2(w):
    out = []
    rows = []
    for kind, kn in SETS:
        d = w[kind]
        tr = d['truth']
        rows.append([kn, d['n_scans'], f'{tr["mean"][0]:.2f} / {tr["mean"][1]:.2f}', f'{tr["sd"][0]:.2f} / {tr["sd"][1]:.2f}'] + [f'{f(d[m]["M1"]["sd"])} / {f(d[m]["M5"]["sd"])}' for m in ('population', 'train_mean', 'ridge', 'gp', 'hull_extreme')])
    out.append('最宽点高度（M1 / M5，mm）的真值分布与各预测的留一残差 SD（按扫描留一）：\n\n' + table(
        ['集', '扫描数', '真值均值 M1 / M5', '真值 SD M1 / M5', '人群常数 12.63 / 8.18', '训练均值', '岭回归', 'GP', '剪影下缘最值（W1 型）'], rows))
    rows = []
    for kind, kn in SETS:
        d = w[kind]
        rows.append([kn, f(d['FW']['b4_at_constants']['bias'], 2, True), f(d['FW']['b4_at_constants']['sd']), f(d['FW']['profile_at_true_heights']['sd'])] +
                    [f'{f(d[m]["FW_height_term"]["bias"], 2, True)} / {f(d[m]["FW_height_term"]["sd"])}' for m in ('population', 'train_mean', 'ridge', 'gp')])
    out.append('足宽：渲染上的总误差和“高度项”（= 用预测高度取的足宽 − 用真高度取的足宽，偏差 / SD）：\n\n' + table(
        ['集', 'B4 足宽总误差 偏差', 'B4 足宽总误差 SD', '外壳轮廓在真高度处的足宽误差 SD', '高度项：人群常数', '训练均值', '岭回归', 'GP'], rows))
    return '\n\n'.join(out)


def toecheck(tc):
    rows = []
    for kind, kn in SETS:
        x = tc[kind]
        rows.append([kn, x['n_renders'], f(x['gap_at_apex']['share_le_1mm'], 3), f(x['gap_at_apex']['share_le_2mm'], 3), f(x['gap_at_apex']['max'], 1), f(x['same_rank'], 3),
                     f'{x["scan_longest_toe_rank"]["hallux_side"]:.3f} / {x["scan_longest_toe_rank"]["second"]:.3f} / {x["scan_longest_toe_rank"]["lateral"]:.3f}',
                     f'{x["b4_apex_rank"]["hallux_side"]:.3f} / {x["b4_apex_rank"]["second"]:.3f} / {x["b4_apex_rank"]["lateral"]:.3f}',
                     f'{f(x["toe_front_minus_scan_front_axial"]["bias"], 2, True)} / {f(x["toe_front_minus_scan_front_axial"]["sd"])}'])
    return table(['集', '渲染数', 'B4 顶点落在最长趾上（间隙 ≤ 1 mm）', '≤ 2 mm', '最大间隙（mm）', 'B4 顶点所在趾与扫描最长趾同侧', '扫描最长趾：拇趾侧 / 第二趾 / 外侧',
                  'B4 顶点所在趾：拇趾侧 / 第二趾 / 外侧', '趾球前端 − 扫描最前点（偏差 / SD）'], rows)


def real(rd):
    out = []
    for name, lab in (('p1scan', 'P01 新批'), ('p2scan', 'P02'), ('c5', 'C5 旧批（people1 / people2；不同拍摄批次，补充）')):
        p = os.path.join(rd, f'real_check_{name}.json')
        if not os.path.exists(p):
            continue
        j = load(p)
        rows = []
        for g, r in j['groups'].items():
            t = r.get('toe', {})
            rows.append([g, f(r.get('FL_b4_sphere'), 1), f(r.get('c1_t_x'), 2, True), f(r.get('c1_sd_tx')), f(t.get('toe_t_x'), 2, True), f(t.get('toe_sd_tx')), f(t.get('toe_t1_t_x'), 2, True), ','.join(r.get('flags', [])) or '—'])
        out.append(f'**{lab}**\n\n' + table(['组', 'B4 球端 FL', '后跟 t_x（>0：后跟比球端靠前，FL 偏短）', '后跟后验 SD', '趾端 t_x（A4b；>0：趾端比球端靠后，FL 偏短）', '趾端后验 SD', '趾端 T1 t_x', 'B4 标志'], rows))
    return '\n\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--toe', required=True)
    ap.add_argument('--w2', required=True)
    ap.add_argument('--real', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    summ, cd, ab = load(os.path.join(a.res, 'summary_main.json')), load(os.path.join(a.res, 'cross_domain.json')), load(os.path.join(a.res, 'ablations.json'))
    a3s = load(os.path.join(a.res, 'a3_summary.json'))
    st, fl, dg = load(os.path.join(a.toe, 'summary_toe.json')), load(os.path.join(a.toe, 'fl_both_ends.json')), load(os.path.join(a.toe, 'toe_diag.json'))
    w, tc = load(os.path.join(a.w2, 'w2_summary.json')), load(os.path.join(a.w2, 'toe_check_summary.json'))
    parts = [('T1 后跟：UQ fBW 主集（判据集），两档分辨率分开', heel_main(summ)), ('T2 后跟：其余集（只作报告）', heel_sets(summ)), ('T3 后跟：跨域（k 取训练域的众数）', cross(cd)),
             ('T4 后跟消融', ablations(ab)), ('T5 A3 几何佐证', a3(a3s)), ('T6 趾端：UQ fBW 主集（判据集）', toe_main(st)), ('T7 趾端：其余集（只作报告）', toe_sets(st)),
             ('T8 趾端 A4b 诊断：训练集翻倍与 k 扫描（只作报告）', toe_diag(dg)), ('T9 两端合成的足长（FL 误差：偏差 / SD）', fl_both(fl)), ('T10 W2 最宽点高度', w2(w)), ('T11 最长趾实证', toecheck(tc)),
             ('T12 真人掩膜探针（只要相机，不含扫描）', real(a.real))]
    open(a.out, 'w').write('\n\n'.join(f'### {t}\n\n{b}' for t, b in parts) + '\n')


if __name__ == '__main__':
    main()
