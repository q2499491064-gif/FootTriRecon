"""H3 analysis (CPU): seed-to-seed spread of the bounding-box extents per stage, next to the locked-versus-own-group difference.

Reads the finished runs ``<c5>/locked/<group>`` (seed 20261010), ``<c5>/group/<group>`` and the seed reruns
``<h3>/seeds/<seed>/<group>`` and, if present, the per-view pose variants ``<run>/final_vp_free``, ``final_vp_prior``.
Extents are the paper-axis bounding box of the mesh of a stage (base / contact / final); y is the foot's long direction in
all these runs. They are not foot length (the size spec defines FL), only a quick measure of how much a stage moves.

    python scripts/c5_h3_analyze.py --c5 outputs/c5 --h3 outputs/c5_h3 --output outputs/c5_h3_analysis
"""
import argparse
import json
from pathlib import Path

import numpy as np

STAGES = {'base': 'base/result.json', 'contact': 'contact/result.json', 'final': 'final/result.json'}


def extent(run, stage):
    path = Path(run) / STAGES[stage]
    return None if not path.exists() else np.array(json.loads(path.read_text())['diagnostic_extent_mm'])


def toc_residual(run):
    path = Path(run) / 'base/focus_runtime/multistart.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data['starts'][data['selected']]['toc_residual_px']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--c5', type=Path, required=True)
    parser.add_argument('--h3', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folder', default='seeds', help="'sampling' for the --matching-seed runs ('seeds' = bit-identical reruns)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = sorted(p.name for p in (args.c5 / 'locked').iterdir() if p.is_dir() and '_killed' not in p.name)
    seeds = sorted(p.name for p in (args.h3 / args.folder).iterdir() if p.is_dir()) if (args.h3 / args.folder).exists() else []
    rows, lines = {}, ['| 组 | 阶段 | y 向范围：种子 20261010 / ' + ' / '.join(seeds) + ' (mm) | 种子间 SD | 主-单组标定差 |', '|---|---|---|---:|---:|']
    sd_by_stage = {s: [] for s in STAGES}
    calibration_diff = {s: [] for s in STAGES}
    for group in groups:
        runs = [args.c5 / 'locked' / group] + [args.h3 / args.folder / seed / group for seed in seeds]
        for stage in STAGES:
            values = [extent(run, stage) for run in runs]
            y = [None if v is None else float(v[1]) for v in values]
            usable = [v for v in y if v is not None]
            sd = float(np.std(usable, ddof=1)) if len(usable) > 1 else None
            own = extent(args.c5 / 'group' / group, stage)
            diff = None if own is None or y[0] is None else float(own[1] - y[0])
            rows.setdefault(group, {})[stage] = dict(y_extents=y, seed_sd=sd, group_minus_locked=diff)
            if sd is not None:
                sd_by_stage[stage].append(sd)
            if diff is not None:
                calibration_diff[stage].append(diff)
            lines.append(f"| {group.replace('__', '/')} | {stage} | {' / '.join('' if v is None else f'{v:.1f}' for v in y)} | "
                         f"{'' if sd is None else f'{sd:.1f}'} | {'' if diff is None else f'{diff:+.1f}'} |")
    summary = {s: dict(mean_seed_sd=float(np.mean(v)) if v else None, rms_seed_sd=float(np.sqrt(np.mean(np.square(v)))) if v else None,
                       n_groups=len(v), sd_of_calibration_difference=float(np.std(calibration_diff[s], ddof=1)) if len(calibration_diff[s]) > 1 else None,
                       rms_calibration_difference=float(np.sqrt(np.mean(np.square(calibration_diff[s])))) if calibration_diff[s] else None)
               for s, v in sd_by_stage.items()}
    (args.output / 'h3_seed_stability.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=1), encoding='utf-8')
    lines += ['', '| 阶段 | 种子间 SD 的 RMS (mm，各组) | 两种标定 y 向差的 RMS (mm) |', '|---|---:|---:|']
    for stage, s in summary.items():
        lines.append(f"| {stage} | {s['rms_seed_sd']:.2f} | {s['rms_calibration_difference']:.2f} |" if s['rms_seed_sd'] is not None
                     else f'| {stage} | | |')
    # per-view pose variants
    vp_lines = ['| 变体 | 标定 | 组 | 精拟合 y 向范围 | 对照 final | 视图平移 mm (medial, lateral) | 视图旋转 deg |', '|---|---|---|---:|---:|---|---|']
    vp_rows = []
    for source in ('locked', 'group'):
        for group in groups:
            run = args.c5 / source / group
            control = extent(run, 'final')
            for variant in ('vp_free', 'vp_prior'):
                path = run / f'final_{variant}/result.json'
                if not path.exists():
                    continue
                result = json.loads(path.read_text())
                y = result['diagnostic_extent_mm'][1]
                poses = result['view_poses']
                translation = [round(float(np.linalg.norm(t)), 2) for t in poses['translation_mm']]
                rotation = [round(float(np.linalg.norm(r)), 2) for r in poses['rotation_deg']]
                vp_rows.append(dict(variant=variant, source=source, group=group, y=y, control=None if control is None else float(control[1]),
                                    translation_norm_mm=translation, rotation_norm_deg=rotation,
                                    data_loss=result['history'][-1]['data_loss_mm2']))
                vp_lines.append(f"| {variant} | {source} | {group.replace('__', '/')} | {y:.1f} | "
                                f"{'' if control is None else f'{control[1]:.1f}'} | {translation} | {rotation} |")
    if vp_rows:
        (args.output / 'h3_view_poses.json').write_text(json.dumps(vp_rows, indent=1), encoding='utf-8')
    (args.output / 'h3_tables.md').write_text('\n'.join(lines) + '\n\n' + '\n'.join(vp_lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[-6:]))


if __name__ == '__main__':
    main()
