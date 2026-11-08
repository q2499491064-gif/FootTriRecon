"""Turn outputs of detect_new_board_batch.py into a Markdown table (B1 report)."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.summary.read_text(encoding='utf-8'))
    lines = []

    def block(title, subset):
        n = len(subset)
        ok = [r for r in subset if r['status'] == 'ok']
        lines.append(f'| {title} | {n} | {len(ok)} | {100.0 * len(ok) / max(n, 1):.0f}% | '
                     f'{np.median([r["n_points"] for r in subset if r.get("n_points") is not None] or [0]):.0f} | '
                     f'{np.median([r["rms_px"] for r in ok if r.get("rms_px") is not None] or [float("nan")]):.2f} |')

    lines += ['| 子集 | 图像数 | 成功（≥2 块 diamond、≥12 点） | 成功率 | 中位点数/图（满 80） | 中位单应残差 RMS (px) |',
              '|---|---:|---:|---:|---:|---:|']
    primary = [r for r in rows if r['role'] == 'primary']
    robust = [r for r in rows if r['role'] == 'robustness_only']
    dup = [r for r in rows if r['role'] == 'duplicate']
    block('可用组（split=dev）（role=primary）', primary)
    block('压缩/分辨率混用组（robustness_only）', robust)
    block('重复组（duplicate，不计入统计）', dup)
    block('全部 51 张', rows)
    for view in ('top', 'medial', 'lateral'):
        block(f'可用组（split=dev） · {view}', [r for r in primary if r['view'] == view])

    lines += ['', '### 失败与降级明细', '', '| 组 | 视图 | 状态 | 角点数 | 原因 |', '|---|---|---|---:|---|']
    bad = [r for r in rows if r['status'] != 'ok']
    for r in bad:
        lines.append(f"| {r['group_id']} | {r['view']} | {r['status']} | {r.get('n_points')} | {r.get('reason') or r.get('error')} |")
    if not bad:
        lines.append('| — | — | — | — | 无 |')

    lines += ['', '### 每张图明细', '',
              '| 组 | 视图 | 分辨率 | role | 状态 | marker 数 | 鞍点数 | 总点数 | 可见 diamond | 引导解码补回 | RMS(px) | px/mm |',
              '|---|---|---|---|---|---:|---:|---:|---|---|---:|---:|']
    for r in rows:
        lines.append(
            f"| {r['group_id']} | {r['view']} | {r['width']}×{r['height']} | {r['role']} | {r['status']} | "
            f"{r.get('n_markers')} | {r.get('n_saddles')} | {r.get('n_points')} | "
            f"{','.join(r.get('visible_diamonds') or [])} | {','.join(map(str, r.get('guided') or []))} | "
            f"{'' if r.get('rms_px') is None else format(r['rms_px'], '.2f')} | "
            f"{'' if r.get('px_per_mm') is None else format(r['px_per_mm'], '.1f')} |")
    args.output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote', args.output)


if __name__ == '__main__':
    main()
