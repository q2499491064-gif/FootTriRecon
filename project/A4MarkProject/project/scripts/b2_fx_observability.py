"""Why the per-group focal length wanders (B2): observability of the intrinsics and what priors do to it.

For every primary group with three usable views the pooled model of its zoom is refitted (rigid board, no held-out
folds) in five variants and the spread of fx within each zoom setting is compared with the pooled value:

* free     : fx, fy, cx, cy, distortion all free;
* exif     : + focal-length prior from the EXIF 35 mm equivalent (sigma 1.8 %, the rounding of the integer EXIF value);
* pp       : + principal-point prior at the leave-one-group-out pooled value of the same zoom (sigma 25 px);
* exif_pp  : both;
* pooled   : the fallback of the locked pipeline: fx (1 %), principal point (25 px) and distortion (sigma 0.05) priors from
  the leave-one-group-out pooled fit of the same model.

Also reported for the free fit: relative formal fx standard deviation, the largest |correlation| of fx with another
intrinsic parameter, and the condition numbers (``observability`` of calibrate.py).

    python scripts/b2_fx_observability.py --detections <b1 dir> --manifest <manifest.json> --out <result.json> [--jobs 4]
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import b2_locked_calibration as locked  # noqa: E402
from calibrate_new_board_batch import LANDSCAPE_SIZE  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv, environment_stamp  # noqa: E402

SENSOR_DIAG_35MM = 43.267
FULL_FRAME_DIAG_PX = float(np.hypot(5712, 4284))        # the EXIF image size of the 4:3 sensor the 16:9 photos are cropped from
EXIF_REL_SIGMA = 0.018
PP_SIGMA_PX = 25.0
VARIANTS = ('free', 'exif', 'pp', 'exif_pp', 'pooled')
STATE = {}


def exif_fx(f35):
    return f35 / SENSOR_DIAG_35MM * FULL_FRAME_DIAG_PX


def one_group(gid):
    prep, pools, models = STATE['prep'], STATE['pools'], STATE['models']
    e = prep[gid]
    zoom = e['zoom']
    model = models[zoom]
    others = [g for g in pools[zoom] if g != gid]
    logo = cal.calibrate(locked.tagged(prep, others), LANDSCAPE_SIZE, model=model, heldout=False)
    prior = cal.intrinsics_prior(logo, **locked.PRIOR_SIGMAS)
    f35 = STATE['f35'][gid]
    obs = [o for o in e['obs'] if not o.get('orientation_ambiguous')]
    variants = dict(free={}, exif=dict(fx_prior=(exif_fx(f35), EXIF_REL_SIGMA)),
                    pp=dict(pp_prior=(logo['cx'], logo['cy'], PP_SIGMA_PX)),
                    exif_pp=dict(fx_prior=(exif_fx(f35), EXIF_REL_SIGMA), pp_prior=(logo['cx'], logo['cy'], PP_SIGMA_PX)),
                    pooled=prior)
    row = dict(group=gid, zoom=list(zoom), f35=f35, model=model, fx_exif=exif_fx(f35), fx_logo=logo['fx'], n_views=len(obs))
    for name, extra in variants.items():
        fit = cal.calibrate(obs, LANDSCAPE_SIZE, model=model, heldout=False, **extra)
        row[name] = dict(fx=fit['fx'], cx=fit['cx'], cy=fit['cy'], k1=fit['distortion'][0], rms_px=fit['rms_px'],
                         fx_rel_std=fit['parameter_std']['fx'] / fit['fx'], converged=fit['converged'])
        if name == 'free':
            row['observability'] = fit['observability']
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--detections', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--locked', type=Path, required=True, help='rigid/ folder of a b2_locked_calibration.py run (pooled models)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--allow-other-opencv', action='store_true')
    args = parser.parse_args()
    check_opencv(strict=not args.allow_other_opencv)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    prep = locked.prepare(args.detections, manifest)
    pools = locked.pooled_sets(prep)
    pooled = json.loads((args.locked / 'pooled.json').read_text(encoding='utf-8'))
    models = {zoom: pooled[str(zoom)]['selected'] for zoom in pools}
    f35 = {}
    for group in manifest['groups']:
        values = sorted({v for v in group['focal_35mm_by_view'].values() if v})
        if values:
            f35[group['group_id']] = values[0]
    gids = [g for zoom, gs in pools.items() for g in gs
            if sum(1 for o in prep[g]['obs'] if not o.get('orientation_ambiguous')) >= 3 and g in f35]
    STATE.update(prep=prep, pools=pools, models=models, f35=f35)
    with Pool(args.jobs, maxtasksperchild=1) as pool:
        rows = pool.map(one_group, gids, chunksize=1)
    for r in rows:
        print(r['group'], r['model'], {n: round(r[n]['fx'], 1) for n in VARIANTS}, flush=True)

    summary = {}
    for zoom in sorted({str(r['zoom']) for r in rows}):
        sel = [r for r in rows if str(r['zoom']) == zoom]
        if len(sel) < 2:
            continue
        pooled_fx = pooled[str(tuple(sel[0]['zoom']))]['fit']['fx']
        summary[zoom] = dict(n=len(sel), model=sel[0]['model'], pooled_fx=pooled_fx, fx_exif=float(np.mean([r['fx_exif'] for r in sel])))
        for name in VARIANTS:
            fx = np.array([r[name]['fx'] for r in sel])
            summary[zoom][name] = dict(mean=float(fx.mean()), std_rel=float(fx.std(ddof=1) / fx.mean()),
                                       worst_vs_pooled_rel=float(np.max(np.abs(fx / pooled_fx - 1))),
                                       mean_formal_rel_std=float(np.mean([r[name]['fx_rel_std'] for r in sel])),
                                       mean_rms=float(np.mean([r[name]['rms_px'] for r in sel])))
    obs_rows = [r['observability'] for r in rows]
    result = dict(environment=environment_stamp(), exif_rel_sigma=EXIF_REL_SIGMA, pp_sigma_px=PP_SIGMA_PX,
                  prior_sigmas=locked.PRIOR_SIGMAS, rows=rows, summary=summary,
                  observability=dict(n=len(obs_rows), fx_rel_std_median=float(np.median([o['fx_rel_std'] for o in obs_rows])),
                                     max_abs_corr_fx_median=float(np.median([o['max_abs_corr_fx'] for o in obs_rows])),
                                     corr_cond_median=float(np.median([o['corr_cond'] for o in obs_rows])),
                                     jac_cond_median=float(np.median([o['jac_cond'] for o in obs_rows]))))
    args.out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    lines = ['| zoom | 组数 | 模型 | 变体 | fx 均值 | 组间 std | 最差偏离合并值 | 平均形式 std(fx) | 平均 RMS px |',
             '|---|---:|---|---|---:|---:|---:|---:|---:|']
    for zoom, s in summary.items():
        for name in VARIANTS:
            v = s[name]
            lines.append(f"| {zoom} | {s['n']} | {s['model']} | {name} | {v['mean']:.1f} | {v['std_rel'] * 100:.2f}% | "
                         f"{v['worst_vs_pooled_rel'] * 100:.2f}% | {v['mean_formal_rel_std'] * 100:.2f}% | {v['mean_rms']:.3f} |")
        lines.append(f"| {zoom} | | | 合并 / EXIF 值 | {s['pooled_fx']:.1f} / {s['fx_exif']:.1f} | | | | |")
    o = result['observability']
    lines += ['', f"自由拟合的可观测性（{o['n']} 组中位数）：fx 形式相对 std {o['fx_rel_std_median'] * 100:.2f}%，"
              f"fx 与其他内参的最大绝对相关 {o['max_abs_corr_fx_median']:.3f}，相关矩阵条件数 {o['corr_cond_median']:.1f}，"
              f"列归一化雅可比条件数 {o['jac_cond_median']:.1f}。"]
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
