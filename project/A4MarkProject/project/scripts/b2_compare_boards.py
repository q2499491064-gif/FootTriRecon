"""Side-by-side comparison of the board models of one ``b2_locked_calibration.py`` run (rigid / block-free / block-free + prior).

Per board model and zoom: selected model, status, fx and its formal std, held-out RMS (leave-one-diamond-out) of every
candidate model, in-sample RMS, block offsets; the zoom-ratio check (physical consistency: fx scales with the digital zoom);
how many single-group calibrations are distinguishable / need the fallback; spread of the single-group fx around the pooled
fx. With ``--perturbed`` (a second run of the same code with ``--perturb jitter`` or ``reverse``, or another machine) the
cross-run consistency of every board model is added: pooled model / status identical, pooled fx difference, locked camera
centres.

    python scripts/b2_compare_boards.py --run <run dir> [--perturbed <run dir> ...] --out <report.md>
"""
import argparse
import json
from pathlib import Path

import numpy as np

BOARDS = ('rigid', 'block_free', 'block_free_prior')
NAMES = dict(rigid='刚性板', block_free='自由（3 mm / 1.5°）', block_free_prior='自由 + 先验（0.5 mm / 0.3°）')
ZOOM_TOL_SIGMA = 2.0


def load(run, board):
    d = Path(run) / board
    return dict(pooled=json.loads((d / 'pooled.json').read_text(encoding='utf-8')),
                zoom=json.loads((d / 'zoom_check.json').read_text(encoding='utf-8')),
                intr=json.loads((d / 'locked_intrinsics.json').read_text(encoding='utf-8')),
                groups=json.loads((d / 'groups.json').read_text(encoding='utf-8')),
                extr=json.loads((d / 'locked_extrinsics.json').read_text(encoding='utf-8')))


def heldout_of_selected(p):
    h = p.get('heldout_by_model') or {}
    return h.get(p['selected'])


def summarise(run):
    out = {}
    for board in BOARDS:
        if not (Path(run) / board / 'pooled.json').exists():
            continue
        out[board] = load(run, board)
    return out


def fmt_pooled(rows):
    lines = ['## 合并标定（主结果）', '',
             '| 板模型 | zoom | 视图 | 选中模型 | 状态 | fx | fx 形式 std | RMS px | 选中模型留出 RMS | 各模型留出 RMS |',
             '|---|---|---:|---|---|---:|---:|---:|---:|---|']
    for board, r in rows.items():
        for zoom, p in r['pooled'].items():
            fit = p['fit']
            held = ' / '.join(f'{m} {v:.2f}' for m, v in (p.get('heldout_by_model') or {}).items())
            hs = heldout_of_selected(p)
            lines.append(f"| {NAMES[board]} | {zoom} | {p['n_views']} | {p['selected']} | {p['status']} | {fit['fx']:.1f} | "
                         f"{fit['parameter_std']['fx']:.1f} ({100 * fit['parameter_std']['fx'] / fit['fx']:.2f}%) | {fit['rms_px']:.2f} | "
                         f"{'' if hs is None else format(hs, '.2f')} | {held} |")
    return lines


def fmt_zoom(rows):
    lines = ['', '## 变焦比检验（物理一致性：同手机 fx 与数字变焦成正比）', '',
             '判据：|偏差| ≤ 2σ（σ 为两个合并 fx 形式标准差的合成）。“选中模型”按各自模型选择的结果；“同模型”是两档用同一畸变模型。', '',
             '| 板模型 | 配对 | fx 比 | 期望 | 偏差 | σ | 偏差/σ | 通过 |', '|---|---|---:|---:|---:|---:|---:|---|']
    verdict = {}
    for board, r in rows.items():
        zc = r['zoom']
        if not zc:
            continue
        s = zc['selected']
        verdict[board] = s['passed']
        lines.append(f"| {NAMES[board]} | 选中 {s['models'][1]} / {s['models'][0]} | {s['ratio']:.4f} | {zc['expected_ratio']:.4f} | "
                     f"{100 * s['deviation']:+.2f}% | {100 * s['sigma']:.2f}% | {s['sigmas']:+.1f} | {'是' if s['passed'] else '**否**'} |")
        for m, v in zc['same_model'].items():
            lines.append(f"| {NAMES[board]} | 同模型 {m} | {v['ratio']:.4f} | {zc['expected_ratio']:.4f} | {100 * v['deviation']:+.2f}% | "
                         f"{100 * v['sigma']:.2f}% | {v['sigmas']:+.1f} | {'是' if v['passed'] else '否'} |")
    return lines, verdict


def fmt_groups(rows):
    lines = ['', '## 单组标定（对照）：状态与 fx 偏离合并值', '',
             '| 板模型 | 单组标定数 | 可分辨 | 不可分辨（回退） | 回退用先验 | 单组 fx 偏离合并值：中位 | 最大 |', '|---|---:|---:|---:|---:|---:|---:|']
    for board, r in rows.items():
        sel = [g for g in r['groups'].values() if g.get('selection')]
        dist = [g for g in sel if g['selection']['status'] == 'distinguishable']
        indist = [g for g in sel if g['selection']['status'] == 'indistinguishable']
        prior = [g for g in indist if g['selection'].get('fallback_prior_used')]
        diffs = [abs(g['locked']['fx_single_vs_pooled']) for g in sel if g.get('locked') and 'fx_single_vs_pooled' in g['locked']]
        lines.append(f"| {NAMES[board]} | {len(sel)} | {len(dist)} | {len(indist)} | {len(prior)} | "
                     f"{100 * float(np.median(diffs)):.2f}% | {100 * max(diffs):.2f}% |")
    return lines


def fmt_blocks(rows):
    lines = ['', '## 块偏移（板内刚体，相对 TL 块；自由模式）', '',
             '| 板模型 | zoom | TR dx,dy mm / dθ° | BL | BR |', '|---|---|---|---|---|']
    for board, r in rows.items():
        if board == 'rigid':
            continue
        for zoom, intr in r['intr'].items():
            b = intr.get('block_offsets')
            if not b:
                continue
            cells = [f"{x['dx_mm']:+.2f}, {x['dy_mm']:+.2f} / {x['dtheta_deg']:+.2f}" for x in b]
            lines.append(f'| {NAMES[board]} | {zoom} | ' + ' | '.join(cells) + ' |')
    return lines


def compare_runs(a, b, label):
    """Cross-run consistency of every board model between two runs."""
    lines = [f'## 跨运行一致性：{label}', '',
             '| 板模型 | 合并模型一致 | 合并 fx 最大差 | 单组选择一致 / 总数 | 单组 fx 最大差 | 锁定相机中心最大差 mm | RMS 最大差 px | 判定 |',
             '|---|---|---:|---|---:|---:|---:|---|']
    verdict = {}
    for board in BOARDS:
        if board not in a or board not in b:
            continue
        x, y = a[board], b[board]
        same_pooled = all(x['intr'][z]['model'] == y['intr'][z]['model'] and x['intr'][z]['selection_status'] == y['intr'][z]['selection_status']
                          for z in set(x['intr']) & set(y['intr']))
        fx_d = max(abs(y['intr'][z]['K'][0][0] / x['intr'][z]['K'][0][0] - 1) for z in set(x['intr']) & set(y['intr']))
        same_g, n_g, fx_g = 0, 0, 0.0
        for gid in set(x['groups']) & set(y['groups']):
            sa, sb = x['groups'][gid].get('selection'), y['groups'][gid].get('selection')
            if not sa or not sb:
                continue
            n_g += 1
            ok = x['groups'][gid]['selected'] == y['groups'][gid]['selected'] and sa['status'] == sb['status']
            same_g += ok
            fx_g = max(fx_g, abs(y['groups'][gid]['selected_fit']['fx'] / x['groups'][gid]['selected_fit']['fx'] - 1))
        worst_c, worst_r = 0.0, 0.0
        for gid in set(x['extr']) & set(y['extr']):
            va = {v['view']: v for v in x['extr'][gid]['views']}
            vb = {v['view']: v for v in y['extr'][gid]['views']}
            for view in set(va) & set(vb):
                worst_c = max(worst_c, float(np.linalg.norm(np.array(vb[view]['camera_center_mm']) - np.array(va[view]['camera_center_mm']))))
                worst_r = max(worst_r, abs(vb[view]['rms_px'] - va[view]['rms_px']))
        ok = same_pooled and fx_d <= 0.002 and same_g == n_g and fx_g <= 0.002 and worst_c <= 0.1 and worst_r <= 0.01
        verdict[board] = ok
        lines.append(f"| {NAMES[board]} | {'是' if same_pooled else '**否**'} | {100 * fx_d:.4f}% | {same_g} / {n_g} | {100 * fx_g:.4f}% | "
                     f"{worst_c:.4f} | {worst_r:.4f} | {'通过' if ok else '**未通过**'} |")
    return lines, verdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--perturbed', type=Path, nargs='*', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = summarise(args.run)
    lines = ['# B2 板模型并列：刚性 / 块间自由 / 块间自由 + 先验', '', f'运行：`{args.run}`', '']
    env = args.run / 'environment.json'
    if env.exists():
        lines += [f'环境：{json.dumps(json.loads(env.read_text()), ensure_ascii=False)}', '']
    lines += fmt_pooled(base)
    zl, zoom_verdict = fmt_zoom(base)
    lines += zl
    lines += fmt_groups(base)
    lines += fmt_blocks(base)
    cross = {}
    for p in args.perturbed:
        pl, v = compare_runs(base, summarise(p), f'`{p.name}` 对比基准运行')
        lines += [''] + pl
        env = p / 'environment.json'
        if env.exists():
            lines.append(f'\n该运行环境：{json.dumps(json.loads(env.read_text()), ensure_ascii=False)}')
        for board, ok in v.items():
            cross.setdefault(board, []).append(ok)
    lines += ['', '## 汇总（默认模式须通过变焦比检验与跨运行一致性）', '',
              '| 板模型 | 变焦比检验 | 跨运行一致性 |', '|---|---|---|']
    for board in base:
        lines.append(f"| {NAMES[board]} | {'通过' if zoom_verdict.get(board) else '**未通过**'} | "
                     f"{('通过' if all(cross[board]) else '**未通过**') if board in cross else '未测'} |")
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
