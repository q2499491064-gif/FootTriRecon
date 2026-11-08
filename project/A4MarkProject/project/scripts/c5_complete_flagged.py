"""Complete C5 runs that the legacy contact gate rejected: contact (flagging version) -> FIND refit -> QC -> sensitivity.

For each run directory whose ``contact`` stage failed (no ``final``): the failed ``contact`` is kept as
``contact_gate_rejected`` and the later stages are run on the existing ``base`` (same inputs, seeds and code as the chain).

    python scripts/run_with_memory_guard.py -- python scripts/c5_complete_flagged.py --runs outputs/c5/locked outputs/c5/group
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name, run_dir, script, arguments):
    command = [sys.executable, '-B', str(ROOT / 'scripts' / script), *map(str, arguments)]
    (run_dir / f'{name}_command.txt').write_text(subprocess.list2cmdline(command), encoding='utf-8')
    with (run_dir / f'{name}.log').open('w', encoding='utf-8') as log:
        return subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--iterations', type=int, default=1000)
    args = parser.parse_args()
    started = time.time()
    for runs in args.runs:
        for run_dir in sorted(p for p in runs.iterdir() if p.is_dir() and '_killed' not in p.name):
            if (run_dir / 'final/candidate_mm.obj').exists() or not (run_dir / 'base/candidate_mm.obj').exists():
                continue
            if (run_dir / 'contact').exists() and not (run_dir / 'contact_gate_rejected').exists():
                (run_dir / 'contact').rename(run_dir / 'contact_gate_rejected')
            elif (run_dir / 'contact').exists():
                continue                                  # a previous completion attempt exists: do not redo silently
            calibration = run_dir / 'calibration/calibration_hypotheses.json'
            steps = [('contact', 'refine_marked_a4_v2_contact.py', ['--run-dir', run_dir / 'base', '--output-dir', run_dir / 'contact']),
                     ('find_refit', 'refit_marked_a4_find.py', ['--base-run', run_dir / 'base', '--contact-run', run_dir / 'contact',
                                                                '--output-dir', run_dir / 'final', '--iterations', args.iterations]),
                     ('qc', 'audit_marked_a4_reconstruction.py', [run_dir / 'final']),
                     ('sensitivity', 'check_marked_a4_calibration_sensitivity.py',
                      [calibration, run_dir / 'final', run_dir / 'calibration_sensitivity.json'])]
            for name, script, arguments in steps:
                code = run(name, run_dir, script, arguments)
                print(f'{run_dir.parent.name}/{run_dir.name} {name}: exit {code}, {time.time() - started:.0f}s', flush=True)
                if code:
                    (run_dir / 'FAILED').write_text(f'{name} exit {code}')
                    break
            else:
                if (run_dir / 'FAILED').exists():
                    (run_dir / 'FAILED').rename(run_dir / 'FAILED_before_completion')
    print('done', f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()
