"""Does the B2 calibration depend on numerics? Rerun the per-group model selection under perturbations that mimic another machine.

Variants (each in its own process, so thread settings really differ):

* base      : OMP / OPENBLAS / MKL threads = 1;
* threads4  : 4 BLAS threads (another summation order in the linear algebra);
* jitter    : every landmark moved by N(0, 1e-3 px) (far below the detection noise, far above float round-off);
* reversed  : views in reverse order (changes the order of the parameters and residuals);
* tolerance : solver tolerances 10 x tighter (xtol = ftol = gtol = 1e-9).

For every group the selected model, the selection status and fx of every candidate (full fit and the four held-out folds)
are compared with ``base``.

    python scripts/b2_determinism_check.py --detections <b1 dir> --manifest <manifest.json> --out <result.json> \
        --groups people1/leftfoot/leftfoot2 people1/rightfoot/rightfoot3 [--jobs 4]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('base', 'threads4', 'jitter', 'reversed', 'tolerance')


def worker(args):
    """Run one (group, variant) in the current process (called through --worker)."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'scripts'))
    import numpy as np
    from calibrate_new_board_batch import load_group
    import b2_locked_calibration as locked
    from reconstruction.marked_a4_v2 import calibrate as cal

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    group = next(g for g in manifest['groups'] if g['group_id'] == args.group)
    prep = locked.prepare(Path(args.detections), manifest)
    obs = prep[args.group]['obs']
    size = prep[args.group]['size_wh']
    kwargs = {}
    if args.variant == 'jitter':
        rng = np.random.default_rng(12345)
        obs = [dict(o, points=[dict(p, image_px=[p['image_px'][0] + rng.normal(0, 1e-3), p['image_px'][1] + rng.normal(0, 1e-3)])
                               for p in o['points']]) for o in obs]
    elif args.variant == 'reversed':
        obs = obs[::-1]
    elif args.variant == 'tolerance':
        kwargs['solver'] = dict(xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=20000)
    sel = cal.select_model(obs, size, block_free=args.block_free, **kwargs)
    out = dict(group=args.group, variant=args.variant, selected=sel['selected'], status=sel['status'],
               rule_choice=sel.get('rule_choice'), heldout_by_model=sel['heldout_by_model'],
               fits={m: dict(fx=f['fx'], cx=f['cx'], cy=f['cy'], converged=f['converged'], nfev=f['nfev'],
                             fold_fx=sorted(x['fx'] for x in f['heldout']['folds']),
                             fold_converged=[x['converged'] for x in sorted(f['heldout']['folds'], key=lambda x: x['diamond'])],
                             fold_dispersion=f['heldout']['fx_dispersion'])
                     for m, f in sel['fits'].items() if 'heldout' in f})
    Path(args.result).write_text(json.dumps(out), encoding='utf-8')


def main():
    sys.path.insert(0, str(ROOT))
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    parser = argparse.ArgumentParser()
    parser.add_argument('--detections', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--groups', nargs='*', default=[])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--block-free', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--group')
    parser.add_argument('--variant')
    parser.add_argument('--result')
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    tmp = args.out.with_suffix('.parts')
    tmp.mkdir(parents=True, exist_ok=True)
    running, results = [], []
    jobs = [(g, v) for g in args.groups for v in VARIANTS]
    while jobs or running:
        while jobs and len(running) < args.jobs:
            group, variant = jobs.pop(0)
            result = tmp / (group.replace('/', '__') + f'__{variant}.json')
            env = dict(os.environ)
            threads = '4' if variant == 'threads4' else '1'
            for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                env[var] = threads
            cmd = [sys.executable, __file__, '--worker', '--detections', str(args.detections), '--manifest', str(args.manifest),
                   '--group', group, '--variant', variant, '--result', str(result)] + (['--block-free'] if args.block_free else [])
            running.append((subprocess.Popen(cmd, env=env), result, group, variant))
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                if item[0].returncode != 0:
                    raise SystemExit(f'worker failed: {item[2]} {item[3]}')
                results.append(json.loads(item[1].read_text()))
                print('done', item[2], item[3], flush=True)
        if running:
            time.sleep(1.0)
    by = {(r['group'], r['variant']): r for r in results}
    lines = ['| 组 | 变体 | 选中 | 状态 | 与 base 相同 | 全拟合 fx 最大相对差 | 留出折 fx 最大相对差 | 折全部收敛 |', '|---|---|---|---|---|---:|---:|---|']
    summary = []
    for g in args.groups:
        base = by[(g, 'base')]
        for v in VARIANTS:
            r = by[(g, v)]
            fx_d = max(abs(r['fits'][m]['fx'] / base['fits'][m]['fx'] - 1) for m in base['fits'])
            fold_d = max(abs(a / b - 1) for m in base['fits'] for a, b in zip(r['fits'][m]['fold_fx'], base['fits'][m]['fold_fx']))
            conv = all(all(r['fits'][m]['fold_converged']) and r['fits'][m]['converged'] for m in r['fits'])
            same = r['selected'] == base['selected'] and r['status'] == base['status']
            summary.append(dict(group=g, variant=v, same=same, fx_diff=fx_d, fold_fx_diff=fold_d, all_converged=conv))
            lines.append(f"| {g} | {v} | {r['selected']} | {r['status']} | {'是' if same else '**否**'} | {fx_d * 100:.4f}% | "
                         f"{fold_d * 100:.3f}% | {'是' if conv else '否'} |")
    args.out.write_text(json.dumps(dict(results=results, summary=summary), indent=1), encoding='utf-8')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
