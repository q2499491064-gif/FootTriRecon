"""H2 on the C5 runs: FIND refit with the heel contour term, from the existing base / contact of every finished locked run (GPU).

For each run directory ``<runs>/<group>`` (final mesh present) the refit stage is repeated with ``--heel-masks`` (SAM foot + ankle + leg masks,
``derived/c5/b4_inputs/masks_sam_leg.zip``) and ``--heel-balance`` into ``<output>/<variant>/<group>``; ``--control`` repeats it without the term (to
verify that the refit script reproduces the original final mesh). Everything else (seed, learning rate, iterations, data and physical terms) is the
chain's.

    python scripts/run_with_memory_guard.py -- python scripts/c5_h2_runs.py --runs outputs/c5/locked --output outputs/c5_h2 \
        --heel-masks <data>/derived/c5/b4_inputs/masks_sam_leg.zip --balances 0.5
"""
import argparse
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
    parser.add_argument('--heel-masks', type=Path, required=True)
    parser.add_argument('--balances', type=float, nargs='*', default=[0.5])
    parser.add_argument('--region', choices=['heel', 'foot'], default='heel')
    parser.add_argument('--control', action='store_true', help='also run the refit without the heel term')
    parser.add_argument('--groups', nargs='*', default=None, help='run folder names (people1__leftfoot__leftfoot2), default: all')
    parser.add_argument('--iterations', type=int, default=1000)
    args = parser.parse_args()
    started = time.time()
    prefix = 'heel' if args.region == 'heel' else 'foot'
    variants = ([('control', None)] if args.control else []) + [(f'{prefix}_b{b:g}', b) for b in args.balances]
    runs = sorted(p for p in args.runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name)
    for variant, balance in variants:
        for run in runs:
            if args.groups and run.name not in args.groups:
                continue
            out = args.output / variant / run.name
            if (out / 'candidate_mm.obj').exists() or (out / 'FAILED').exists():
                continue
            if out.exists():
                k = 0
                while out.with_name(f'{out.name}_killed{k}').exists():
                    k += 1
                out.rename(out.with_name(f'{out.name}_killed{k}'))
            out.parent.mkdir(parents=True, exist_ok=True)
            command = ['scripts/refit_marked_a4_v2_find.py', '--base-run', run / 'base', '--contact-run', run / 'contact', '--output-dir', out,
                       '--iterations', args.iterations]
            if balance is not None:
                command += ['--heel-masks', args.heel_masks, '--heel-balance', balance, '--heel-region', args.region]
            code = run_subprocess(command, args.output / f'{variant}__{run.name}.log')
            print(f'{variant} {run.name}: exit {code}, {time.time() - started:.0f}s', flush=True)
            if code:
                out.mkdir(parents=True, exist_ok=True)
                (out / 'FAILED').write_text(f'exit {code}')
    print('done')


if __name__ == '__main__':
    main()
