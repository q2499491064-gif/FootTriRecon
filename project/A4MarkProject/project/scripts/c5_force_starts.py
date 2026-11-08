"""C5: run the chain from the *other* start of the multistart registration, to compare start solutions (GPU).

The multistart base stage fits three starts (official Procrustes, prior_flip0, prior_flip1) and the later stages (contact, FIND refit, QC)
run on the start with the smallest TOC residual only. For the start-selection question the other plausible starts get the same chain:
for every finished locked run, each start whose TOC residual is below ``--max-residual`` px and that was not selected is fitted alone
(``--force-start``, same predictions, calibration, seeds as the original) and run through contact / refit / QC into ``<output>/<start>/<group>``.

    python scripts/run_with_memory_guard.py -- python scripts/c5_force_starts.py --runs outputs/c5/locked --output outputs/c5_starts \
        --manifest <manifest.json> --locked <FootTriRecon-data>/derived/b1_b2_locked
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_subprocess(command, log_path):
    with Path(log_path).open('w', encoding='utf-8') as log:
        return subprocess.run([sys.executable, '-B', *map(str, command)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--locked', type=Path, required=True)
    parser.add_argument('--max-residual', type=float, default=30.0)
    args = parser.parse_args()
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for run in sorted(p for p in args.runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name):
        multistart = json.loads((run / 'base/focus_runtime/multistart.json').read_text(encoding='utf-8'))
        for start, info in multistart['starts'].items():
            if start != multistart['selected'] and info['toc_residual_px'] < args.max_residual:
                jobs.append((run, start))
    for run, start in jobs:
        out = args.output / start / run.name
        if (out / 'final/candidate_mm.obj').exists() or (out / 'FAILED').exists():
            continue
        if out.exists():
            k = 0
            while out.with_name(f'{out.name}_killed{k}').exists():
                k += 1
            out.rename(out.with_name(f'{out.name}_killed{k}'))
        out.parent.mkdir(parents=True, exist_ok=True)
        code = run_subprocess(['scripts/run_marked_a4_v2_chain.py', '--manifest', args.manifest, '--group-id', run.name.replace('__', '/'),
                               '--locked-dir', args.locked, '--calibration-source', 'locked', '--reuse-predictor', run / 'base/predictor',
                               '--force-start', start, '--output-dir', out], args.output / f'{start}__{run.name}.log')
        print(f'{start} {run.name}: exit {code}, {time.time() - started:.0f}s', flush=True)
        if code:
            out.mkdir(parents=True, exist_ok=True)
            (out / 'FAILED').write_text(f'exit {code}')
    print('done', len(jobs), 'jobs')


if __name__ == '__main__':
    main()
