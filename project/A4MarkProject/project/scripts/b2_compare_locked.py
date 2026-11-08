"""Compare two runs of ``b2_locked_calibration.py`` (e.g. local machine vs cloud), per board model.

Acceptance (B2 cross-environment): in every pooled calibration and every single-group calibration the selected model and
the selection status agree and fx differs by <= 0.2 %; the locked per-view poses agree (camera centre <= 0.1 mm, RMS
<= 0.01 px); the pooled K and distortion agree (fx, fy <= 0.2 %, cx, cy <= 1 px).

    python scripts/b2_compare_locked.py --a <run A dir> --b <run B dir> --out <report.md>
"""
import argparse
import json
from pathlib import Path

import numpy as np

FX_TOL = 0.002
CENTRE_TOL_MM = 0.1
RMS_TOL_PX = 0.01
PP_TOL_PX = 1.0


def load(directory, board):
    d = Path(directory) / board
    return dict(pooled=json.loads((d / 'pooled.json').read_text(encoding='utf-8')),
                groups=json.loads((d / 'groups.json').read_text(encoding='utf-8')),
                intr=json.loads((d / 'locked_intrinsics.json').read_text(encoding='utf-8')),
                extr=json.loads((d / 'locked_extrinsics.json').read_text(encoding='utf-8')))


def compare_board(a, b, label):
    lines = [f'## 板模型：{label}', '', '### 合并标定（主结果）', '',
             '| zoom | 模型 A / B | 状态 A / B | fx A | fx B | fx 差 | fy 差 | cx 差 px | cy 差 px | k1 差 |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    bad = []
    for zoom in sorted(set(a['intr']) & set(b['intr'])):
        x, y = a['intr'][zoom], b['intr'][zoom]
        ka, kb = np.array(x['K']), np.array(y['K'])
        fx_d = kb[0, 0] / ka[0, 0] - 1
        fy_d = kb[1, 1] / ka[1, 1] - 1
        cx_d, cy_d = kb[0, 2] - ka[0, 2], kb[1, 2] - ka[1, 2]
        k1_d = y['distortion_k1_k2_p1_p2'][0] - x['distortion_k1_k2_p1_p2'][0]
        ok = (x['model'] == y['model'] and x['selection_status'] == y['selection_status'] and abs(fx_d) <= FX_TOL
              and abs(fy_d) <= FX_TOL and abs(cx_d) <= PP_TOL_PX and abs(cy_d) <= PP_TOL_PX)
        if not ok:
            bad.append(f'pooled {zoom}')
        lines.append(f"| {zoom} | {x['model']} / {y['model']} | {x['selection_status']} / {y['selection_status']} | {ka[0, 0]:.2f} | "
                     f"{kb[0, 0]:.2f} | {fx_d * 100:+.4f}% | {fy_d * 100:+.4f}% | {cx_d:+.3f} | {cy_d:+.3f} | {k1_d:+.5f} |" + ('' if ok else ' **不一致**'))
    lines += ['', '### 单组标定（对照结果）', '',
              '| 组 | 模型 A / B | 状态 A / B | fx A | fx B | fx 差 |', '|---|---|---|---:|---:|---:|']
    n_group = 0
    for gid in sorted(set(a['groups']) & set(b['groups'])):
        ga, gb = a['groups'][gid], b['groups'][gid]
        sa, sb = ga.get('selection'), gb.get('selection')
        if not sa or not sb:
            continue
        n_group += 1
        fa, fb = ga['selected_fit']['fx'], gb['selected_fit']['fx']
        ok = ga['selected'] == gb['selected'] and sa['status'] == sb['status'] and abs(fb / fa - 1) <= FX_TOL
        if not ok:
            bad.append(f'group {gid}')
        lines.append(f"| {gid} | {ga['selected']} / {gb['selected']} | {sa['status']} / {sb['status']} | {fa:.2f} | {fb:.2f} | "
                     f"{(fb / fa - 1) * 100:+.4f}% |" + ('' if ok else ' **不一致**'))
    lines += ['', '### 锁定外参（合并内参固定后的逐视图位姿）', '',
              '| 组 | 视图 | 相机中心差 mm | RMS 差 px | 高度差 mm |', '|---|---|---:|---:|---:|']
    worst_c, worst_r, n_view = 0.0, 0.0, 0
    for gid in sorted(set(a['extr']) & set(b['extr'])):
        va = {v['view']: v for v in a['extr'][gid]['views']}
        vb = {v['view']: v for v in b['extr'][gid]['views']}
        for view in sorted(set(va) & set(vb)):
            dc = float(np.linalg.norm(np.array(vb[view]['camera_center_mm']) - np.array(va[view]['camera_center_mm'])))
            dr = abs(vb[view]['rms_px'] - va[view]['rms_px'])
            dh = vb[view]['camera_height_mm'] - va[view]['camera_height_mm']
            n_view += 1
            worst_c, worst_r = max(worst_c, dc), max(worst_r, dr)
            if dc > CENTRE_TOL_MM or dr > RMS_TOL_PX:
                bad.append(f'pose {gid}:{view}')
                lines.append(f'| {gid} | {view} | {dc:.4f} **超** | {dr:.4f} | {dh:+.4f} |')
    lines.append(f'共 {n_view} 个视图；相机中心差最大 {worst_c:.4f} mm，RMS 差最大 {worst_r:.4f} px（只列出超限项）。')
    only = sorted(set(a['groups']) ^ set(b['groups']))
    if only:
        lines.append(f'只在一侧出现的组：{only}')
    n_compared = len(set(a['intr']) & set(b['intr'])) + n_group + n_view
    if n_compared == 0:
        bad.append('no comparable item')
    lines += ['', f"{label}：比较了合并标定 {len(set(a['intr']) & set(b['intr']))} 个、单组标定 {n_group} 个、视图 {n_view} 个；不一致项 {len(bad)} 个 {bad if bad else ''}。", '']
    return lines, bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--a', type=Path, required=True)
    parser.add_argument('--b', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--boards', nargs='*', default=['rigid', 'block_free', 'block_free_prior'])
    args = parser.parse_args()
    lines = ['# B2 锁定标定：两次运行的逐项比较', '',
             f"A：`{args.a}`　B：`{args.b}`", '']
    for name, d in (('A', args.a), ('B', args.b)):
        env = d / 'environment.json'
        if env.exists():
            lines.append(f'环境 {name}：{json.dumps(json.loads(env.read_text()), ensure_ascii=False)}')
    lines.append('')
    total_bad, compared = [], []
    for board in args.boards:
        if not (args.a / board).exists() or not (args.b / board).exists():
            lines.append(f'板模型 {board}：A 或 B 目录里没有这个板模型的结果，未比较。')
            continue
        more, bad = compare_board(load(args.a, board), load(args.b, board), board)
        lines += more
        total_bad += bad
        compared.append(board)
    if not compared:                         # nothing to compare is not a pass
        lines.append('验收：无法判定（A、B 目录里没有任何共有的板模型结果）')
        args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print('\n'.join(lines))
        raise SystemExit('no board model has results in both directories: nothing was compared')
    lines.append(f"验收（模型与状态一致，fx 差 ≤ 0.2%，相机中心差 ≤ {CENTRE_TOL_MM} mm；已比较的板模型：{', '.join(compared)}）：{'通过' if not total_bad else '未通过'}")
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
