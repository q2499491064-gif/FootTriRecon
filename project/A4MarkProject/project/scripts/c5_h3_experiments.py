"""H3 on the C5 runs: (a) FOCUS-O sampling-seed stability with a fixed calibration, (b) per-view foot pose degrees of freedom.

(a) ``seeds``: for every finished locked run the chain is run again from the existing predictions
    (``--reuse-predictor``) with other FOCUS-O seeds into ``<output>/seeds/<seed>/<group>``. This alone changes nothing: the official
    matcher re-seeds torch with a fixed 10 before sampling the pixels (FOCUS/matching/match.py), the runs are bit-identical.
    With ``--sampling`` the seed goes to the matcher's pixel sampling (``--matching-seed``) instead, into
    ``<output>/sampling/<seed>/<group>``: this is the real stability test of the optimiser.
(b) ``view-poses``: the refit stage is re-run on the existing ``base`` / ``contact`` of every locked and own-group run with an
    own 6-degree-of-freedom foot pose for the medial and the lateral view, without prior (``vp_free``) and with the prior
    sigma = 1 mm, 0.5 degrees (``vp_prior``), into ``<run>/final_<variant>``. ``final`` (no per-view poses) is the control.

    python scripts/run_with_memory_guard.py -- python scripts/c5_h3_experiments.py seeds --runs outputs/c5/locked ...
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


def seeds(args):
    started = time.time()
    for seed in args.seeds:
        for run in sorted(p for p in args.runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name):
            out = args.output / ('sampling' if args.sampling else 'seeds') / str(seed) / run.name
            if (out / 'final/candidate_mm.obj').exists() or (out / 'FAILED').exists():
                continue
            if out.exists():
                n = 0
                while out.with_name(f'{out.name}_killed{n}').exists():
                    n += 1
                out.rename(out.with_name(f'{out.name}_killed{n}'))
            out.parent.mkdir(parents=True, exist_ok=True)
            group = run.name.replace('__', '/')
            code = run_subprocess(['scripts/run_marked_a4_v2_chain.py', '--manifest', args.manifest, '--group-id', group,
                                   '--locked-dir', args.locked, '--calibration-source', 'locked', '--optimization-seed', seed,
                                   '--reuse-predictor', run / 'base/predictor', '--output-dir', out] +
                                  (['--matching-seed', seed] if args.sampling else []),
                                  args.output / ('sampling' if args.sampling else 'seeds') / f'{seed}__{run.name}.log')
            print(f'seed {seed} {group}: exit {code}, {time.time() - started:.0f}s', flush=True)
            if code:
                out.mkdir(parents=True, exist_ok=True)
                (out / 'FAILED').write_text(f'exit {code}')


def view_poses(args):
    started = time.time()
    variants = {'vp_free': ['--view-poses', 'free'], 'vp_prior': ['--view-poses', 'prior', '--pose-sigma-mm', 1.0, '--pose-sigma-deg', 0.5]}
    for runs in args.runs_list:
        for run in sorted(p for p in runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name):
            for name, extra in variants.items():
                out = run / f'final_{name}'
                if (out / 'candidate_mm.obj').exists() or (run / f'refit_{name}.FAILED').exists():
                    continue
                if out.exists():
                    n = 0
                    while (run / f'final_{name}_killed{n}').exists():
                        n += 1
                    out.rename(run / f'final_{name}_killed{n}')
                code = run_subprocess(['scripts/refit_marked_a4_v2_find.py', '--base-run', run / 'base', '--contact-run', run / 'contact',
                                       '--output-dir', out, '--iterations', 1000, *extra], run / f'refit_{name}.log')
                print(f'{runs.name}/{run.name} {name}: exit {code}, {time.time() - started:.0f}s', flush=True)
                if code:
                    (run / f'refit_{name}.FAILED').write_text(f'exit {code}')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='task', required=True)
    a = sub.add_parser('seeds')
    a.add_argument('--runs', type=Path, required=True, help='finished locked runs (outputs/c5/locked)')
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--manifest', type=Path, required=True)
    a.add_argument('--locked', type=Path, required=True)
    a.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    a.add_argument('--sampling', action='store_true', help='vary the matcher pixel-sampling seed (the real test)')
    b = sub.add_parser('view-poses')
    b.add_argument('--runs-list', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    (seeds if args.task == 'seeds' else view_poses)(args)
    print('done')


if __name__ == '__main__':
    main()
