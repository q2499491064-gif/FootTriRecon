"""C5 ablation: FIND refit with and without the normal term, on the finished locked C5 runs.

Re-uses ``base`` and ``contact`` of each finished run (``<runs>/<group>/``) and runs only the refit stage with different
normal-term settings into ``<runs>/<group>/final_<variant>/``:

  control        --normal-weight 0 (must reproduce ``final`` of the chain: same code path, same seed)
  a20 / a25      normal term on the pixels with predicted normal uncertainty < 20 / 25 degrees (the decision-thread rule)
  all            normal term on every pixel of the predicted foot mask (alpha < 180)

The normal weight is set at the start of every fit so that its gradient is ``--balance`` (default 0.5) of the data + physical
gradient (a stated value, not tuned on any reference size). One process at a
time (each refit is a separate subprocess); finished variants are skipped.

    python scripts/run_with_memory_guard.py -- python scripts/c5_normal_ablation.py --runs outputs/c5/locked
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {'control': (0.0, 20.0), 'a20': (None, 20.0), 'a25': (None, 25.0), 'all': (None, 181.0)}   # (weight or None, alpha_max)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--balance', type=float, default=0.5,
                        help='normal gradient / (data + physical) gradient at the start of the fit (a stated value, not tuned on any '
                             'reference size)')
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--variants', nargs='*', default=list(VARIANTS))
    parser.add_argument('--groups', nargs='*', default=None, help='run directory names, e.g. people1__leftfoot__leftfoot2')
    args = parser.parse_args()
    runs = sorted(p for p in args.runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name)
    if args.groups:
        runs = [p for p in runs if p.name in args.groups]
    started = time.time()
    for run in runs:
        for name in args.variants:
            weight, alpha = VARIANTS[name]
            balance = 0.0 if weight == 0.0 else args.balance       # the weight itself is set by the gradient balance
            weight = 0.0
            out = run / f'final_{name}'
            if (out / 'candidate_mm.obj').exists():
                continue
            if out.exists():
                n = 0
                while (run / f'final_{name}_killed{n}').exists():
                    n += 1
                out.rename(run / f'final_{name}_killed{n}')
            command = [sys.executable, '-B', str(ROOT / 'scripts/refit_marked_a4_v2_find.py'), '--base-run', str(run / 'base'),
                       '--contact-run', str(run / 'contact'), '--output-dir', str(out), '--iterations', str(args.iterations),
                       '--normal-weight', str(weight), '--normal-balance', str(balance), '--alpha-max', str(alpha)]
            with (run / f'refit_{name}.log').open('w', encoding='utf-8') as log:
                done = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(f'{run.name} {name}: exit {done.returncode}, {time.time() - started:.0f}s', flush=True)
            if done.returncode:
                (run / f'refit_{name}.FAILED').write_text(f'exit {done.returncode}')
                if done.returncode in (98, 99):
                    sys.exit(done.returncode)
    print('done', f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()
