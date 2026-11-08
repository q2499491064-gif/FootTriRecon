"""Evaluation of the quality flag `mask_area_ratio`: SAM mask area more than 10 % larger than the FOCUS mask of the same view (decision thread, 2026-10-17).

The threshold 1.10 comes from the rigid-object data (shadows and reflections that SAM merged into the mask), it is fixed here and not tuned on C5 or Foot3D.  The flag is only
evaluated, it triggers nothing.  The masks are the ones B4 uses (`masks_sam_leg.zip`: SAM foot + ankle + lower leg, prompted by the FOCUS mask); the area fractions of both masks are
in `masks_sam_leg_views.json` of the B4 input folders.  The FOCUS mask is cut at the ankle and the SAM mask is not, so a ratio above 1.10 is the normal case on feet: the flag is
evaluated as written, and the continuous ratio is evaluated as well, to see whether the flag carries information at all.

Two questions (decision thread): do flagged views go with larger FL / FW errors or larger within-foot deviations, and how much does the flag overlap `sam_low_score`.

    python scripts/mask_area_flag_eval.py --data <FootTriRecon-data> --out-json <file> --report <file>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from c5_b4_fl_variance import foot_of, point_groups, spearman, within, within_regression  # noqa: E402

THRESH = 1.10
VIEWS = ('top', 'medial', 'lateral')
RESEG = 'derived/c5/b4/reseg/b4'


def jl(*p):
    return json.load(open(os.path.join(*p)))


def ratio_of(v):
    f = v.get('focus_area_fraction') or 0.0
    return float(v['sam_area_fraction'] / f) if f > 0 else float('nan')


def q(x, p):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return float(np.percentile(x, p)) if len(x) else float('nan')


def view_table(mv, keys):
    """One row per view key: ratio, flagged, low score, SAM score."""
    rows = {}
    for k in keys:
        v = mv[k]
        r = ratio_of(v)
        rows[k] = dict(ratio=r, flag=bool(np.isfinite(r) and r > THRESH), low='sam_low_score' in v['flags'], score=float(v['sam_score']), focus=float(v['focus_area_fraction']),
                       sam=float(v['sam_area_fraction']))
    return rows


def overlap(rows):
    keys = [k for k in rows if np.isfinite(rows[k]['ratio'])]
    both = sum(rows[k]['flag'] and rows[k]['low'] for k in keys)
    only_flag = sum(rows[k]['flag'] and not rows[k]['low'] for k in keys)
    only_low = sum((not rows[k]['flag']) and rows[k]['low'] for k in keys)
    neither = len(keys) - both - only_flag - only_low
    rs = spearman([rows[k]['ratio'] for k in keys], [rows[k]['score'] for k in keys])
    return dict(n=len(keys), both=both, flag_only=only_flag, low_only=only_low, neither=neither, n_flag=both + only_flag, n_low=both + only_low,
                spearman_ratio_score=rs[0], p=rs[1])


def c5_section(data, mv, direct, lovo):
    """C5: view level (|pull| of the leave-one-view-out FL) and group level (within-foot deviation of FL, FW against flagged views / mean ratio)."""
    keys = [f'{g}/{v}' for g in direct for v in VIEWS]
    rows = view_table(mv, keys)
    out = dict(views=overlap(rows), ratio=dict(median=q([r['ratio'] for r in rows.values()], 50), p10=q([r['ratio'] for r in rows.values()], 10),
                                               p90=q([r['ratio'] for r in rows.values()], 90), min=q([r['ratio'] for r in rows.values()], 0), max=q([r['ratio'] for r in rows.values()], 100)))
    for qn in ('FL', 'FW'):
        pg = point_groups(direct, qn)
        grp = {g: dict(n_flag=sum(rows[f'{g}/{v}']['flag'] for v in VIEWS), mean_ratio=float(np.mean([rows[f'{g}/{v}']['ratio'] for v in VIEWS])),
                       max_ratio=float(np.max([rows[f'{g}/{v}']['ratio'] for v in VIEWS]))) for g in pg}
        val = lambda g, qn=qn: direct[g]['direct'][qn]['raw_estimate']  # noqa: E731
        sd, df, dev = within(pg, val)
        res = dict(n_groups=len(pg), within_sd=sd, df=df)
        for nm in ('n_flag', 'mean_ratio', 'max_ratio'):
            if len(set(round(grp[g][nm], 9) for g in pg)) > 1:
                res[nm] = within_regression(pg, val, lambda g, nm=nm: grp[g][nm])
        res['groups_by_n_flag'] = {int(n): sum(grp[g]['n_flag'] == n for g in pg) for n in sorted(set(grp[g]['n_flag'] for g in pg))}
        out[qn] = res
    pgs = point_groups(direct, 'FL')
    pull = [(f'{g}/{v}', abs(lovo[g]['runs']['full']['FL'] - lovo[g]['runs'][f'without_{v}']['FL'])) for g in pgs for v in VIEWS]
    fl = [p for k, p in pull if rows[k]['flag']]
    nf = [p for k, p in pull if not rows[k]['flag']]
    sp = spearman([rows[k]['ratio'] for k, _ in pull], [p for _, p in pull])
    lowp = [p for k, p in pull if rows[k]['low']]
    othp = [p for k, p in pull if not rows[k]['low']]
    out['pull'] = dict(n=len(pull), flagged_n=len(fl), flagged_median=float(np.median(fl)) if fl else float('nan'), unflagged_n=len(nf),
                       unflagged_median=float(np.median(nf)) if nf else float('nan'), unflagged_max=float(max(nf)) if nf else float('nan'), spearman_ratio_abspull=sp[0], p=sp[1],
                       low_n=len(lowp), low_median=float(np.median(lowp)) if lowp else float('nan'), other_n=len(othp), other_median=float(np.median(othp)) if othp else float('nan'))
    out['rows'] = rows
    return out


def f3d_section(data, mv, recs):
    """Foot3D: views of the 14 cases (the three of the B4 record); case level |error| of FL, FW against the number of flagged views and the mean ratio."""
    keys = [f"{r['sid']}/{v}" for r in recs for v in r['views']]
    rows = view_table(mv, keys)
    out = dict(views=overlap(rows), ratio=dict(median=q([r['ratio'] for r in rows.values()], 50), p10=q([r['ratio'] for r in rows.values()], 10),
                                               p90=q([r['ratio'] for r in rows.values()], 90), min=q([r['ratio'] for r in rows.values()], 0), max=q([r['ratio'] for r in rows.values()], 100)))
    for qn in ('FL', 'FW'):
        use = []
        for r in recs:
            d = r['direct'][qn]
            if d['bounds_only'] or not np.isfinite(d['raw_estimate']) or 'mask_anomaly' in r['direct']['qc']['flags']:
                continue
            ks = [f"{r['sid']}/{v}" for v in r['views']]
            use.append(dict(sid=r['sid'], err=float(d['raw_estimate'] - r['truth'][qn]), n_flag=sum(rows[k]['flag'] for k in ks), mean_ratio=float(np.nanmean([rows[k]['ratio'] for k in ks])),
                            max_ratio=float(np.nanmax([rows[k]['ratio'] for k in ks])), n_low=sum(rows[k]['low'] for k in ks)))
        res = dict(n=len(use), cases=use, median_abs_err=float(np.median([abs(u['err']) for u in use])), bias=float(np.mean([u['err'] for u in use])))
        for nm in ('n_flag', 'mean_ratio', 'max_ratio', 'n_low'):
            xs = [u[nm] for u in use]
            if len(set(xs)) > 1:
                a = spearman(xs, [abs(u['err']) for u in use])
                b = spearman(xs, [u['err'] for u in use])
                res[nm] = dict(rho_abs=a[0], p_abs=a[1], rho_signed=b[0], p_signed=b[1])
        out[qn] = res
    out['views']['undefined'] = sum(not np.isfinite(r['ratio']) for r in rows.values())
    out['rows'] = rows
    return out


def rigid_section(data):
    """The source of the threshold: the 27 rigid-object views, SAM mask area against the colour-threshold coarse mask that prompts it (the stand-in for the FOCUS mask there)."""
    coarse = jl(data, 'derived/rigid/eval/rigid_eval_coarse.json')['groups']
    sam = jl(data, 'derived/rigid/eval/rigid_eval_sam.json')['groups']
    rows = []
    for g in sam:
        for v, sv in sam[g]['fit']['views'].items():
            rows.append(dict(view=f'{g}/{v}', ratio=sv['area_px'] / coarse[g]['fit']['views'][v]['area_px'], delta_mm=sv['delta_mm'], extra_area_frac=sv['extra_area_frac']))
    flagged = [r for r in rows if r['ratio'] > THRESH]
    return dict(n=len(rows), n_flag=len(flagged), flagged=flagged, ratio_median=float(np.median([r['ratio'] for r in rows])), ratio_p90=q([r['ratio'] for r in rows], 90),
                ratio_max=max(r['ratio'] for r in rows), failures=[r for r in rows if r['extra_area_frac'] >= 0.01])


def rigid_mask_check(data):
    """B4's own geometric mask check (`direct_measure.qc.mask_check`, same search box as the foot chain) on the 9 rigid groups with SAM masks: does it see the shadow merges?"""
    import zipfile
    import cv2
    from b4_run_c5 import BOX, camera_from_entry
    from direct_measure.hull import Silhouette, VisualHull
    from direct_measure.qc import mask_check
    cams_json = jl(data, 'derived/rigid/b4_inputs/cameras.json')['cameras']
    z = zipfile.ZipFile(os.path.join(data, 'derived/rigid/sam/masks_sam.zip'))
    out = {}
    for g in sorted(cams_json):
        cams = [camera_from_entry(cams_json[g][v]) for v in VIEWS]
        masks = [(cv2.imdecode(np.frombuffer(z.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255 for v in VIEWS]
        flags, u = mask_check(cams, VisualHull(cams, [Silhouette(m, pad=60) for m in masks]), BOX)
        out[g] = dict(flags=flags, unsupported=[float(x) if np.isfinite(x) else None for x in u])
    return out


def fmt(x, n=2):
    return 'nan' if x is None or not np.isfinite(x) else f'{x:.{n}f}'


def report(R):
    L = ['# 质量标志 `mask_area_ratio`（SAM 掩膜面积比 FOCUS 掩膜大 > 10%）评估', '',
         '阈值 10%（比值 1.10）来自刚性物体这批独立数据，已定死，没有在 C5、Foot3D 上调。只评估、不触发任何处理。', '']
    g = R['rigid']
    L += ['## 刚性物体（阈值的来源，27 视图；颜色阈值掩膜代替 FOCUS 掩膜）', '',
          f"* 比值（SAM／阈值掩膜面积）：中位 {fmt(g['ratio_median'], 3)}，90% 分位 {fmt(g['ratio_p90'], 3)}，最大 {fmt(g['ratio_max'], 3)}。",
          f"* 比值 > 1.10 的视图 **{g['n_flag']} / {g['n']}**：" + '；'.join(f"{r['view']}（比值 {r['ratio']:.2f}，SAM 偏移 {r['delta_mm']:+.2f} mm，模型之外多出 {r['extra_area_frac'] * 100:.1f}% 面积）" for r in g['flagged']) + '。',
          '* 模型之外多出 ≥ 1% 面积的“失败视图”共 ' + str(len(g['failures'])) + ' 个：' + '；'.join(f"{r['view']}（比值 {r['ratio']:.2f}，SAM 偏移 {r['delta_mm']:+.2f} mm）" for r in g['failures']) + '。', '']
    mc = R['rigid_mask_check']
    L += ['### B4 自带的几何一致性检查（`mask_anomaly`）在刚性物体上', '',
          f"* {len(mc)} 组 SAM 掩膜里 `mask_anomaly` 的组数：**{sum('mask_anomaly' in v['flags'] for v in mc.values())}**；三视图无支持像素份额的最大值 {max((x or 0.0) for v in mc.values() for x in v['unsupported']):.3f}"
          f"（阴影并入的两组 pentagon_bg1、pentagon_bg2：{mc['pentagon_bg1']['unsupported']}、{mc['pentagon_bg2']['unsupported']}）。", '']
    for ds, label in (('c5', 'C5（12 组 36 视图；FL 11 组、FW 点估计组数见表）'), ('f3d', 'Foot3D Multiview（14 例，B4 用的 3 个视图，共 42 视图）')):
        r = R[ds]
        v = r['views']
        L += [f'## {label}', '',
              f"* 比值（SAM／FOCUS 面积）：中位 {fmt(r['ratio']['median'])}，10%–90% 分位 {fmt(r['ratio']['p10'])}–{fmt(r['ratio']['p90'])}，最小 {fmt(r['ratio']['min'])}，最大 {fmt(r['ratio']['max'])}。",
              f"* 按字面规则（比值 > 1.10）被标的视图：**{v['n_flag']} / {v['n']}**" + (f"（另有 {v['undefined']} 个视图的 FOCUS 掩膜为空，比值不可算，不计入）" if v.get('undefined') else '') + '。',
              f"* 与 `sam_low_score`（SAM 分数 < 0.8）的重合：同时 {v['both']}，只被面积标 {v['flag_only']}，只低分 {v['low_only']}，都不是 {v['neither']}；"
              f"比值与 SAM 分数的 Spearman {fmt(v['spearman_ratio_score'])}（p = {fmt(v['p'], 3)}）。", '']
    c = R['c5']
    L += ['### C5：被标视图是否对应更大的组内偏离', '']
    for qn in ('FL', 'FW'):
        r = c[qn]
        L += [f"**{qn}**（{r['n_groups']} 组；组内 SD {fmt(r['within_sd'])} mm，df = {r['df']}；各组被标视图数的分布 {r['groups_by_n_flag']}）", '',
              '| 自变量（每组，脚内中心化） | 斜率（mm／单位） | 解释的组内方差 | 置换 p |', '|---|---|---|---|']
        for nm, lab in (('n_flag', '被标视图数'), ('mean_ratio', '三视图平均比值'), ('max_ratio', '三视图最大比值')):
            if nm in r:
                s = r[nm]
                L.append(f"| {lab} | {s['slope']:+.2f} | {s['explained'] * 100:.0f}% | {s['p']:.3f} |")
            else:
                L.append(f'| {lab} | 无变化，不可算 | | |')
        L.append('')
    p = c['pull']
    L += ['视图层面（FL 的留一视图变化 |pull|，11 组 × 3 视图）：', '',
          f"* 被面积标的视图 {p['flagged_n']} 个，|pull| 中位 {fmt(p['flagged_median'])} mm；未被标 {p['unflagged_n']} 个，中位 {fmt(p['unflagged_median'])} mm（最大 {fmt(p['unflagged_max'])}）。",
          f"* 比值与 |pull| 的 Spearman {fmt(p['spearman_ratio_abspull'])}（p = {fmt(p['p'], 3)}）。",
          f"* 作对照：`sam_low_score` 视图 {p['low_n']} 个，|pull| 中位 {fmt(p['low_median'])} mm；其他 {p['other_n']} 个，{fmt(p['other_median'])} mm。", '']
    f = R['f3d']
    L += ['### Foot3D：被标视图是否对应更大的误差', '']
    for qn in ('FL', 'FW'):
        r = f[qn]
        L += [f"**{qn}**（可用 {r['n']} 例：点估计、非仅区间、无 `mask_anomaly`；中位 |误差| {fmt(r['median_abs_err'])} mm，偏差 {r['bias']:+.2f} mm）", '',
              '| 自变量（每例） | ρ（|误差|） | p | ρ（带符号误差） | p |', '|---|---|---|---|---|']
        for nm, lab in (('n_flag', '3 个视图中被标的个数'), ('mean_ratio', '三视图平均比值'), ('max_ratio', '三视图最大比值'), ('n_low', '低分视图个数（对照）')):
            if nm in r:
                s = r[nm]
                L.append(f"| {lab} | {s['rho_abs']:+.2f} | {s['p_abs']:.2f} | {s['rho_signed']:+.2f} | {s['p_signed']:.2f} |")
            else:
                L.append(f'| {lab} | 无变化，不可算 | | | |')
        L.append('')
    return '\n'.join(L) + '\n'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-json', default=None)
    ap.add_argument('--report', default=None)
    a = ap.parse_args()
    d = a.data
    mv5 = jl(d, 'derived/c5/b4_inputs/masks_sam_leg_views.json')
    direct = jl(d, 'derived/c5/b4/sam/direct_measurements.json')
    lovo = jl(d, RESEG, 'c5/views_base.json')
    c5 = c5_section(d, mv5, direct, lovo)
    mv3 = jl(d, 'derived/c2_foot3d/b4_inputs/masks_sam_leg_views.json')
    recs = [jl(d, RESEG, 'foot3d/base', f) for f in sorted(os.listdir(os.path.join(d, RESEG, 'foot3d/base'))) if f.endswith('_sam.json')]
    f3 = f3d_section(d, mv3, recs)
    R = dict(threshold=THRESH, rigid=rigid_section(d), rigid_mask_check=rigid_mask_check(d), c5=c5, f3d=f3)
    if a.out_json:
        json.dump(R, open(a.out_json, 'w'), indent=1, default=float)
    txt = report(R)
    if a.report:
        open(a.report, 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
