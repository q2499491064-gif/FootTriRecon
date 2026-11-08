"""H3 follow-up: does a larger number of FOCUS-O matching samples per view make the base fit stable? (GPU, base stage only)

The official matcher samples 100 pixels per view; the base fit of some C5 groups moves by 10-20 mm in the paper-y extent when only the
sampled pixels change (``--matching-seed``). Here the base stage of selected locked runs is repeated with 500 and 2000 samples per view
(``--num-samples-per-view``) and the matcher seeds ``official`` (the fixed official seed 10: no ``--matching-seed``), 1 and 2, from the
existing predictions. Output ``<output>/n<samples>/<seed>/<group>`` (base stage only); ``analyze`` prints the spread per setting.

    python scripts/run_with_memory_guard.py -- python scripts/c5_h3_samples.py run --runs outputs/c5/locked --output outputs/c5_h3_samples ...
    python scripts/c5_h3_samples.py analyze --output outputs/c5_h3_samples --reference-runs outputs/c5/locked --sampling-runs outputs/c5_h3/sampling/1
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ['people2/rightfoot/rightfoot5', 'people2/rightfoot/rightfoot2', 'people2/rightfoot/rightfoot4']


def run_subprocess(command, log_path):
    with Path(log_path).open('w', encoding='utf-8') as log:
        return subprocess.run([sys.executable, '-B', *map(str, command)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def setting(k, n):
    return f'n{n}' if k == 1000 else f'k{k}_n{n}'


def run(args):
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    # N = 100 with the official seed and seed 1 exist already (c5/locked and c5_h3/sampling/1): only seed 2 is new there
    jobs = [(k, n, seed, group) for k in args.correspondences for n in args.samples for seed in args.seeds for group in args.groups
            if not (k == 1000 and n == 100 and seed in ('official', '1'))]
    for k, n, seed, group in jobs:
        tag = group.replace('/', '__')
        out = args.output / setting(k, n) / str(seed) / tag
        if (out / 'base/candidate_mm.obj').exists() or (out / 'FAILED').exists():
            continue
        if out.exists():
            k = 0
            while out.with_name(f'{out.name}_killed{k}').exists():
                k += 1
            out.rename(out.with_name(f'{out.name}_killed{k}'))
        out.parent.mkdir(parents=True, exist_ok=True)
        command = ['scripts/run_marked_a4_v2_chain.py', '--manifest', args.manifest, '--group-id', group, '--locked-dir', args.locked,
                   '--calibration-source', 'locked', '--reuse-predictor', args.runs / tag / 'base/predictor', '--output-dir', out,
                   '--base-only', '--num-samples-per-view', n]
        if k != 1000:
            command += ['--match-correspondences', k]
        if seed != 'official':
            command += ['--matching-seed', seed]
        t0 = time.time()
        code = run_subprocess(command, args.output / f'{setting(k, n)}_{seed}__{tag}.log')
        print(f'k={k} n={n} seed={seed} {group}: exit {code}, {time.time() - t0:.0f}s (total {time.time() - started:.0f}s)', flush=True)
        if code:
            out.mkdir(parents=True, exist_ok=True)
            (out / 'FAILED').write_text(f'exit {code}')


def extent(run_dir):
    path = Path(run_dir) / 'base/result.json'
    return None if not path.exists() else np.array(json.loads(path.read_text())['diagnostic_extent_mm'])


def analyze(args):
    rows, lines = {}, ['| 组 | 采样数 | 种子 official / 1 / 2 的 y 向范围 (mm) | 种子 SD | 最大-最小 |', '|---|---:|---|---:|---:|']
    pooled = {}
    for group in args.groups:
        tag = group.replace('/', '__')
        for k, n in [(k, n) for k in args.correspondences for n in args.samples]:
            values = {}
            for seed in args.seeds:
                if k == 1000 and n == 100 and seed == 'official':
                    e = extent(args.reference_runs / tag)
                elif k == 1000 and n == 100 and seed == '1':
                    e = extent(args.sampling_runs / tag)
                else:
                    e = extent(args.output / setting(k, n) / seed / tag)
                if e is not None:
                    values[seed] = float(e[1])
            y = list(values.values())
            sd = float(np.std(y, ddof=1)) if len(y) > 1 else None
            rows.setdefault(group, {})[setting(k, n)] = dict(y=values, sd=sd, spread=(max(y) - min(y)) if y else None)
            if sd is not None:
                pooled.setdefault(setting(k, n), []).append(sd)
            lines.append(f"| {group} | {setting(k, n)} | {' / '.join(f'{values[s]:.1f}' if s in values else '-' for s in args.seeds)} | "
                         f"{'' if sd is None else f'{sd:.1f}'} | {'' if not y else f'{max(y) - min(y):.1f}'} |")
    lines += ['', '| 设置 | 各组种子 SD 的 RMS (mm) | 最大种子 SD (mm) |', '|---|---:|---:|']
    for n, sds in sorted(pooled.items()):
        lines.append(f'| {n} | {np.sqrt(np.mean(np.square(sds))):.2f} | {max(sds):.2f} |')
    text = '\n'.join(lines)
    (args.output / 'samples_table.md').write_text(text + '\n', encoding='utf-8')
    (args.output / 'samples_summary.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(text)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='task', required=True)
    for name in ('run', 'analyze'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--groups', nargs='+', default=GROUPS)
        p.add_argument('--samples', type=int, nargs='+', default=[2000, 500, 100], help='FOCUS-O loss samples per view')
        p.add_argument('--correspondences', type=int, nargs='+', default=[1000], help='cross-view matches of the official start registration')
        p.add_argument('--seeds', nargs='+', default=['official', '1', '2'])
    r = sub.choices['run']
    r.add_argument('--runs', type=Path, required=True)
    r.add_argument('--manifest', type=Path, required=True)
    r.add_argument('--locked', type=Path, required=True)
    a = sub.choices['analyze']
    a.add_argument('--reference-runs', type=Path, required=True)
    a.add_argument('--sampling-runs', type=Path, required=True)
    args = parser.parse_args()
    {'run': run, 'analyze': analyze}[args.task](args)


if __name__ == '__main__':
    main()
