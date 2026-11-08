"""MVP on all finished C5 locked runs, one group after the other (GPU, resumable): calls ``mvp_run_group.py`` per group; finished groups are skipped.

    python scripts/run_with_memory_guard.py -- python scripts/mvp_run_c5.py --runs outputs/c5/locked --starts-dir outputs/c5_starts \
        --b4-file <data>/derived/b4_mvp/mvp_direct_measurements.json --output outputs/c5_mvp
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--starts-dir', type=Path, required=True)
    parser.add_argument('--b4-file', type=Path, default=None, help='all-case B4 file; without it every group runs unconstrained (the plain C5 refit per start)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kappa-source', choices=['nonshared', 'with_pose', 'with_model'], default='nonshared')
    parser.add_argument('--interval-mode', choices=['mc', 'geo'], default='mc')
    parser.add_argument('--min-half-width', type=float, default=0.75)
    parser.add_argument('--k', type=float, default=1.0)
    parser.add_argument('--outer-max', type=int, default=5)
    parser.add_argument('--inner-iterations', type=int, default=1000)
    parser.add_argument('--groups', nargs='*', default=None, help='run folder names, default all')
    parser.add_argument('--starts-from', type=Path, default=None, help='H1: folder of an earlier MVP run; per group only the start its selection.json selected is fitted (single-start screening)')
    parser.add_argument('--heel-pin-file', type=Path, default=None, help='H1 V3-1: mvp_heel_pin/1 file (see reconstruction/mvp/heel_pin.py)')
    parser.add_argument('--heel-toc-scale', type=float, default=1.0, help='H1 V3-4: sigma multiplier of the TOC correspondences in the heel region (template rear 15 %%)')
    parser.add_argument('--core-projection', action='store_true', help='H1: final feasibility projection of FL and FW (see mvp_fit.py)')
    args = parser.parse_args()
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = sorted(p for p in args.runs.iterdir() if (p / 'final/candidate_mm.obj').exists() and '_killed' not in p.name)
    for run in runs:
        if args.groups and run.name not in args.groups:
            continue
        if (args.output / run.name / 'fit_mvp.json').exists():
            continue
        command = [sys.executable, '-B', str(ROOT / 'scripts/mvp_run_group.py'), '--run', str(run), '--starts-dir', str(args.starts_dir), '--output', str(args.output),
                   '--kappa-source', args.kappa_source, '--interval-mode', args.interval_mode, '--min-half-width', str(args.min_half_width), '--k', str(args.k), '--outer-max', str(args.outer_max), '--inner-iterations', str(args.inner_iterations)]
        if args.b4_file:
            command += ['--b4-file', str(args.b4_file)]
        if args.starts_from:
            command += ['--starts', json.loads((args.starts_from / run.name / 'selection.json').read_text(encoding='utf-8'))['selected']]
        if args.heel_pin_file:
            command += ['--heel-pin-file', str(args.heel_pin_file)]
        if args.heel_toc_scale != 1.0:
            command += ['--heel-toc-scale', str(args.heel_toc_scale)]
        if args.core_projection:
            command += ['--core-projection']
        code = subprocess.run(command, cwd=ROOT).returncode
        print(f'{run.name}: exit {code}, {time.time() - started:.0f}s', flush=True)
        if code:
            raise SystemExit(code)
    print('done', flush=True)


if __name__ == '__main__':
    main()
