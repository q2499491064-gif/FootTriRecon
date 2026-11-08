"""`mask_area_ratio` with both masks cut at the same height (option A of the decision thread, 2026-10-17): one re-evaluation, threshold fixed at 1.10.

The first evaluation (`mask_area_flag_eval.py`) found the flag saturated on feet: the FOCUS mask stops at the ankle, the SAM mask used by B4 runs on into the lower leg.  Here both masks are limited to the
part of the image that shows the foot below z = Z_CUT (100 mm, the height of the Foot3D scan silhouettes and of the lower-leg cut of the B4 hull): region R_v = projection of the points of the B4 visual
hull (built from the SAM masks, as B4 does) with 0 <= z <= Z_CUT into view v, closed and filled, grown by MARGIN_PX so that edge differences between the two masks (the thing the flag is after) are
inside it.  ratio_trunc = |SAM and R_v| / |FOCUS and R_v|, flag = ratio_trunc > 1.10.  The area fractions of `masks_sam_leg_views.json` are replaced by the truncated ones and the evaluation of
`mask_area_flag_eval.py` is run unchanged.

Decision rule fixed before the run: the option is dropped (the ratio stays a record-only quantity) if the flag is still saturated on feet (more than 50 % of the views flagged on C5 or on Foot3D),
or if neither FL nor FW shows an association with the flag that has the same sign in both data sets and p < 0.10 in at least one of them.  MARGIN_PX = 6 is the value of the main run; 0 and 15 px are
reported as a sensitivity, they do not decide.

    python scripts/mask_area_flag_trunc.py --data <FootTriRecon-data> --out-json <file> --report <file>
"""
import argparse
import json
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mask_area_flag_eval as ev  # noqa: E402
from b4_height_eval_foot3d import load_case  # noqa: E402
from b4_run_c5 import BOX as BOX_C5, camera_from_entry  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull, grid_points  # noqa: E402

Z_CUT = 100.0
MARGIN_PX = 6
SENSITIVITY_PX = (0, 15)
STEP_MM = 2.0
BOX_F3D = ((-140.0, 350.0), (-140.0, 440.0))
FLOOR_F3D = 4.5
SATURATED = 0.5


def rd(z, name):
    return (cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE) > 0)


def foot_region(hull, cam, box, z_cut=Z_CUT, step=STEP_MM):
    """Region (bool image) of view `cam` onto which the hull points 0 <= z <= z_cut project, closed and holes filled (before the margin)."""
    (x0, x1), (y0, y1) = box
    G, _ = grid_points((x0, y0, 0.0), (x1, y1, z_cut), step)
    P = G[hull.inside(G)]
    W, H = cam.size
    img = np.zeros((H, W), np.uint8)
    if len(P) == 0:
        return img.astype(bool), 0
    uv, depth = cam.project(P)
    ok = depth > 1.0
    ij = np.round(uv[ok]).astype(int)
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)]
    img[ij[:, 1], ij[:, 0]] = 255
    c0, _ = cam.project(P[:1])
    c1, _ = cam.project(P[:1] + np.array([10.0, 0.0, 0.0]))
    c2, _ = cam.project(P[:1] + np.array([0.0, 10.0, 0.0]))
    px_per_mm = max(np.linalg.norm(c1 - c0), np.linalg.norm(c2 - c0)) / 10.0
    r = int(np.ceil(1.5 * step * px_per_mm)) + 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
    cnt, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(img)
    cv2.fillPoly(out, cnt, 255)
    return out > 0, len(P)


def grown(region, px):
    if px <= 0:
        return region
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(region.astype(np.uint8), k) > 0


def truncated_fractions(region, sam, focus, margins):
    """Area fractions of the two masks inside the grown region, per margin."""
    n = float(sam.size)
    return {m: dict(sam=float((sam & grown(region, m)).sum() / n), focus=float((focus & grown(region, m)).sum() / n), region=float(grown(region, m).sum() / n)) for m in margins}


def c5_views(data, margins):
    b4 = os.path.join(data, 'derived/c5/b4_inputs')
    cams_json = json.load(open(os.path.join(b4, 'cameras.json')))['cameras']
    zs, zf = zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')), zipfile.ZipFile(os.path.join(b4, 'masks_focus.zip'))
    out = {}
    for g in sorted(cams_json):
        cams = [camera_from_entry(cams_json[g][v]) for v in ev.VIEWS]
        sam = [rd(zs, f'{g}/{v}.png') for v in ev.VIEWS]
        foc = [rd(zf, f'{g}/{v}.png') for v in ev.VIEWS]
        hull = VisualHull(cams, [Silhouette(m.astype(np.uint8) * 255, pad=60) for m in sam])
        for i, v in enumerate(ev.VIEWS):
            reg, npt = foot_region(hull, cams[i], BOX_C5)
            out[f'{g}/{v}'] = dict(n_hull_points=npt, frac=truncated_fractions(reg, sam[i], foc[i], margins))
    return out


def f3d_views(data, recs, margins):
    b4 = os.path.join(data, 'derived/c2_foot3d/b4_inputs')
    zf = zipfile.ZipFile(os.path.join(b4, 'masks_focus_rot3.zip'))
    out = {}
    for r in recs:
        sid = r['sid']
        cams, sam_u8, _, _, views, _ = load_case(data, sid, 'sam', FLOOR_F3D)
        sam = [m > 0 for m in sam_u8]
        hull = VisualHull(cams, [Silhouette(m, pad=60) for m in sam_u8])
        for i, vid in enumerate(views):
            foc = rd(zf, f'{sid}/{vid}.png')
            reg, npt = foot_region(hull, cams[i], BOX_F3D)
            out[f'{sid}/{vid}'] = dict(n_hull_points=npt, frac=truncated_fractions(reg, sam[i], foc, margins))
    return out


def with_truncated(mv, trunc, margin):
    """mv of `masks_sam_leg_views.json` with the area fractions replaced by the truncated ones."""
    out = {}
    for k, v in mv.items():
        if k in trunc:
            f = trunc[k]['frac'][margin]
            out[k] = dict(v, sam_area_fraction=f['sam'], focus_area_fraction=f['focus'])
        else:
            out[k] = v
    return out


def evaluate(data, margin, c5t, f3t, mv5, mv3, direct, lovo, recs):
    return dict(c5=ev.c5_section(data, with_truncated(mv5, c5t, margin), direct, lovo), f3d=ev.f3d_section(data, with_truncated(mv3, f3t, margin), recs))


def decision(R):
    """The rule of the docstring on the main-run result R = evaluate(...)."""
    sat = {ds: R[ds]['views']['n_flag'] / R[ds]['views']['n'] for ds in ('c5', 'f3d')}
    assoc = {}
    for qn in ('FL', 'FW'):
        c5 = R['c5'][qn].get('n_flag')
        f3 = R['f3d'][qn].get('n_flag')
        s5 = c5['slope'] if c5 else float('nan')
        s3 = f3['rho_abs'] if f3 else float('nan')
        assoc[qn] = dict(c5_slope=s5, c5_p=(c5 or {}).get('p', float('nan')), f3d_rho=s3, f3d_p=(f3 or {}).get('p_abs', float('nan')),
                         same_sign=bool(np.isfinite(s5) and np.isfinite(s3) and s5 * s3 > 0), any_p=bool(min((c5 or {}).get('p', 1.0), (f3 or {}).get('p_abs', 1.0)) < 0.10))
    saturated = any(v > SATURATED for v in sat.values())
    stable = any(a['same_sign'] and a['any_p'] for a in assoc.values())
    return dict(share_flagged=sat, saturated=bool(saturated), association=assoc, stable_relation=bool(stable), keep=bool((not saturated) and stable))


def fmt(x, n=2):
    return 'nan' if x is None or not np.isfinite(x) else f'{x:.{n}f}'


def report(R, dec, sens, trunc_stats):
    L = ['# `mask_area_ratio`，两个掩膜截在同一高度（选项 A，一次重评）', '',
         f'决策线程 12:44 的处置：SAM 与 FOCUS 掩膜都只取 B4 可视外壳 z ≤ {Z_CUT:g} mm 部分重投影到该视图的区域（外扩 {MARGIN_PX} px，让两个掩膜边缘的差落在区域内），再比面积；阈值仍是 10%（比值 1.10，不重调）。'
         '先定的取舍规则：任一数据集上被标视图超过 50 % 视为仍然饱和；FL、FW 里没有一个量在 C5 与 Foot3D 上方向一致且至少一边 p < 0.10 视为没有稳定关系。饱和或没有稳定关系就放弃，比值只作记录量。', '']
    L += ['## 1 结论', '',
          f"- 被标视图占比（截断后）：C5 {100 * dec['share_flagged']['c5']:.0f} %（{R['c5']['views']['n_flag']} / {R['c5']['views']['n']}），Foot3D {100 * dec['share_flagged']['f3d']:.0f} %（{R['f3d']['views']['n_flag']} / {R['f3d']['views']['n']}）；"
          f"整幅掩膜时是 89 % 和 39 / 40。{'仍然饱和' if dec['saturated'] else '不再饱和'}。",
          '- 与误差的关系（被标视图数，主运行）：' + '；'.join(f"{qn}：C5 斜率 {fmt(a['c5_slope'])}（p = {fmt(a['c5_p'])}），Foot3D ρ(|误差|) {fmt(a['f3d_rho'])}（p = {fmt(a['f3d_p'])}）" for qn, a in dec['association'].items()) +
          f"。按规则 {'有' if dec['stable_relation'] else '没有'}稳定关系。",
          f"- **取舍：{'保留，可作质量标志的候选' if dec['keep'] else '放弃，比值保留为记录量，不进质量标志集'}。**", '']
    for ds, lab in (('c5', 'C5（12 组 36 视图）'), ('f3d', 'Foot3D Multiview（14 例，B4 用的视图）')):
        r = R[ds]
        v = r['views']
        L += [f'## 2.{1 if ds == "c5" else 2} {lab}', '',
              f"- 截断后比值：中位 {fmt(r['ratio']['median'])}，10%–90% 分位 {fmt(r['ratio']['p10'])}–{fmt(r['ratio']['p90'])}，最小 {fmt(r['ratio']['min'])}，最大 {fmt(r['ratio']['max'])}；被标 {v['n_flag']} / {v['n']}" + (f"（另有 {v['undefined']} 个视图的 FOCUS 掩膜在区域内面积为 0，比值不可算，不计入）" if v.get('undefined') else '') + '。',
              f"- 与 `sam_low_score`：同时 {v['both']}，只被面积标 {v['flag_only']}，只低分 {v['low_only']}，都不是 {v['neither']}；比值与 SAM 分数的 Spearman {fmt(v['spearman_ratio_score'])}（p = {fmt(v['p'], 3)}）。"]
        if ds == 'c5':
            for qn in ('FL', 'FW'):
                q = r[qn]
                L += ['', f"**{qn}**（{q['n_groups']} 组，组内 SD {fmt(q['within_sd'])} mm，df = {q['df']}；各组被标视图数的分布 {q['groups_by_n_flag']}）", '', '| 自变量 | 斜率 | 解释的组内方差 | 置换 p |', '|---|---|---|---|']
                for nm, lb in (('n_flag', '被标视图数'), ('mean_ratio', '三视图平均比值'), ('max_ratio', '三视图最大比值')):
                    L.append(f"| {lb} | {q[nm]['slope']:+.2f} | {q[nm]['explained'] * 100:.0f}% | {q[nm]['p']:.3f} |" if nm in q else f'| {lb} | 无变化，不可算 | | |')
            p = r['pull']
            L += ['', f"视图层面（FL 的 |pull|）：被标 {p['flagged_n']} 个中位 {fmt(p['flagged_median'])} mm，未被标 {p['unflagged_n']} 个中位 {fmt(p['unflagged_median'])} mm；比值与 |pull| 的 Spearman {fmt(p['spearman_ratio_abspull'])}（p = {fmt(p['p'], 3)}）。"]
        else:
            for qn in ('FL', 'FW'):
                q = r[qn]
                L += ['', f"**{qn}**（可用 {q['n']} 例；中位 |误差| {fmt(q['median_abs_err'])} mm，偏差 {q['bias']:+.2f} mm）", '', '| 自变量 | ρ(绝对误差) | p | ρ(带符号误差) | p |', '|---|---|---|---|---|']
                for nm, lb in (('n_flag', '被标视图个数'), ('mean_ratio', '三视图平均比值'), ('max_ratio', '三视图最大比值')):
                    L.append(f"| {lb} | {q[nm]['rho_abs']:+.2f} | {q[nm]['p_abs']:.2f} | {q[nm]['rho_signed']:+.2f} | {q[nm]['p_signed']:.2f} |" if nm in q else f'| {lb} | 无变化，不可算 | | | |')
        L.append('')
    L += ['## 3 外扩宽度的敏感性（不参与取舍）', '', '| 外扩 px | C5 被标 | Foot3D 被标 | C5 比值中位 | Foot3D 比值中位 |', '|---|---|---|---|---|']
    for m, S in sens.items():
        L.append(f"| {m} | {S['c5']['views']['n_flag']} / {S['c5']['views']['n']} | {S['f3d']['views']['n_flag']} / {S['f3d']['views']['n']} | {fmt(S['c5']['ratio']['median'])} | {fmt(S['f3d']['ratio']['median'])} |")
    L += ['', '读法：截断之后比值中位仍有 1.15–1.20，仍然饱和。余下的超出量来自哪里没有查（可能是 FOCUS 掩膜在踝以下就截断、截断高度因视图而异，也可能是 SAM 把袜口或阴影并进了脚面），这里不追。视图层面 |pull| 与比值的 Spearman 为负（比值大的视图 |pull| 反而小），不能当作“被标视图更不可靠”的证据。', '', f"区域本身：C5 外壳点数中位 {fmt(trunc_stats['c5_points_median'], 0)}，Foot3D {fmt(trunc_stats['f3d_points_median'], 0)}；外壳为空的视图 C5 {trunc_stats['c5_empty']}，Foot3D {trunc_stats['f3d_empty']}。", '']
    return '\n'.join(L)


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-json')
    ap.add_argument('--report')
    a = ap.parse_args()
    d = a.data
    margins = (MARGIN_PX,) + SENSITIVITY_PX
    mv5 = ev.jl(d, 'derived/c5/b4_inputs/masks_sam_leg_views.json')
    direct = ev.jl(d, 'derived/c5/b4/sam/direct_measurements.json')
    lovo = ev.jl(d, ev.RESEG, 'c5/views_base.json')
    mv3 = ev.jl(d, 'derived/c2_foot3d/b4_inputs/masks_sam_leg_views.json')
    recs = [ev.jl(d, ev.RESEG, 'foot3d/base', f) for f in sorted(os.listdir(os.path.join(d, ev.RESEG, 'foot3d/base'))) if f.endswith('_sam.json')]
    c5t = c5_views(d, margins)
    f3t = f3d_views(d, recs, margins)
    main_run = evaluate(d, MARGIN_PX, c5t, f3t, mv5, mv3, direct, lovo, recs)
    sens = {m: evaluate(d, m, c5t, f3t, mv5, mv3, direct, lovo, recs) for m in (MARGIN_PX,) + SENSITIVITY_PX}
    dec = decision(main_run)
    stats = dict(c5_points_median=float(np.median([v['n_hull_points'] for v in c5t.values()])), f3d_points_median=float(np.median([v['n_hull_points'] for v in f3t.values()])),
                 c5_empty=sum(v['n_hull_points'] == 0 for v in c5t.values()), f3d_empty=sum(v['n_hull_points'] == 0 for v in f3t.values()))
    txt = report(main_run, dec, sens, stats)
    if a.out_json:
        json.dump(dict(threshold=ev.THRESH, z_cut=Z_CUT, margin_px=MARGIN_PX, main=main_run, decision=dec, c5_views=c5t, f3d_views=f3t, stats=stats), open(a.out_json, 'w'), indent=1, default=float)
    if a.report:
        open(a.report, 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
