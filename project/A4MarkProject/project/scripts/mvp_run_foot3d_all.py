"""MVP on all Foot3D cases of the B4 file, one after the other (GPU, resumable): calls ``mvp_run_foot3d.py`` per case; finished cases are skipped.
Before every case the driver waits while the file ``<tempdir>/footrecon_mvp_hold`` exists (another GPU job can be run between two cases by creating it and
removing it afterwards).

    python scripts/run_with_memory_guard.py -- python scripts/mvp_run_foot3d_all.py --h2 outputs/h2_foot3d --subsets <b4_inputs>/three_view_subsets.json \
        --b4-file <data>/derived/b4_mvp/mvp_direct_measurements.json --start-names <data>/derived/c2_foot3d/start_names_foot3d.json --output outputs/foot3d_mvp_tight
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOLD = Path(tempfile.gettempdir()) / 'footrecon_mvp_hold'          # while this file exists no new case is started (lets another GPU job go in between)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--h2', type=Path, required=True)
    parser.add_argument('--subsets', type=Path, required=True)
    parser.add_argument('--b4-file', type=Path, required=True)
    parser.add_argument('--start-names', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kappa-source', choices=['nonshared', 'with_pose', 'with_model'], default='nonshared')
    parser.add_argument('--interval-mode', choices=['mc', 'geo'], default='mc')
    parser.add_argument('--min-half-width', type=float, default=0.75)
    parser.add_argument('--k', type=float, default=1.0)
    parser.add_argument('--outer-max', type=int, default=5)
    parser.add_argument('--girth-targets', type=Path, default=None, help='second version (spec 9): mvp_girth_targets.json')
    parser.add_argument('--heel-pin-file', type=Path, default=None, help='H1 V3-1: mvp_heel_pin/1 file with the cases foot3d/<case>')
    parser.add_argument('--core-projection', action='store_true', help='H1: final feasibility projection of FL and FW')
    parser.add_argument('--inner-iterations', type=int, default=1000)
    parser.add_argument('--cases', nargs='*', default=None, help='case ids, default all Foot3D cases of the B4 file')
    args = parser.parse_args()
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    keys = sorted(k for k in json.loads(args.b4_file.read_text(encoding='utf-8'))['cases'] if k.startswith('foot3d/'))
    for key in keys:
        case = key.split('/')[1]
        if args.cases and case not in args.cases:
            continue
        if (args.output / case / 'fit_mvp.json').exists():
            continue
        while HOLD.exists():
            print(f'hold file {HOLD} present: waiting before case {case}', flush=True)
            time.sleep(30)
        command = [sys.executable, '-B', str(ROOT / 'scripts/mvp_run_foot3d.py'), '--case', case, '--h2', str(args.h2), '--subsets', str(args.subsets), '--b4-file', str(args.b4_file),
                   '--start-names', str(args.start_names), '--output', str(args.output), '--kappa-source', args.kappa_source, '--interval-mode', args.interval_mode,
                   '--min-half-width', str(args.min_half_width), '--k', str(args.k), '--outer-max', str(args.outer_max), '--inner-iterations', str(args.inner_iterations)]
        if args.girth_targets:
            command += ['--girth-targets', str(args.girth_targets)]
        if args.heel_pin_file:
            command += ['--heel-pin-file', str(args.heel_pin_file)]
        if args.core_projection:
            command += ['--core-projection']
        code = subprocess.run(command, cwd=ROOT).returncode
        print(f'{case}: exit {code}, {time.time() - started:.0f}s', flush=True)
        if code:
            raise SystemExit(code)
    print('done', flush=True)


if __name__ == '__main__':
    main()
