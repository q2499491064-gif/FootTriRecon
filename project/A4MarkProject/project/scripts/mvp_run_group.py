"""MVP (scheme A) for one C5 group: every start of the start set is fitted with the B4 interval constraints and the two-level selection picks one (GPU).

Start set (spec 2.4): ``official`` and ``prior_fwd`` when the visual hull is reliable (three usable views, no hull fallback), plus ``prior_rev`` when it is
not. ``prior_fwd`` / ``prior_rev`` are the physical names (``scripts/start_toe_side_rule.py``); the chain stores them as ``prior_flip0`` / ``prior_flip1``. Each
start needs its own base and contact stage: the selected start of the original C5 run is ``<run>/base`` + ``<run>/contact``, the others come from
``scripts/c5_force_starts.py`` (``<starts-dir>/<old name>/<group>``). Per start ``mvp_fit.py`` runs in its own process; then ``select_start`` chooses.

Output ``<output>/<group>/``: ``<start>/`` (one ``mvp_fit.py`` output each), ``selection.json`` (table of all starts, rule, flags), ``fit_mvp.json`` (the selected
start's, with the selection and the merged flags) and ``candidate_mm.obj`` (its mesh).

    python scripts/mvp_run_group.py --run outputs/c5/locked/<group> --starts-dir outputs/c5_starts --b4 <direct_measurements.json> --output outputs/c5_mvp
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruction.mvp.b4_io import parse_b4  # noqa: E402
from reconstruction.mvp.mesh_check import remeasure  # noqa: E402
from reconstruction.mvp.selection import select_start, start_set  # noqa: E402


def physical_names(run):
    """{'prior_fwd': old name, 'prior_rev': old name} of a C5 run from the toe-side rule of its hull."""
    # the rule needs cv2, scipy and the hull code (about 400 MB resident): done in a short subprocess so that this driver stays small while the fits run
    code = ('import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from start_toe_side_rule import c5_forward_start; print(c5_forward_start(Path(sys.argv[2])))')
    fwd = subprocess.run([sys.executable, '-B', '-c', code, str(Path(__file__).resolve().parent), str(run)], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return {'prior_fwd': fwd, 'prior_rev': 'prior_flip1' if fwd == 'prior_flip0' else 'prior_flip0', 'official': 'official'}


def start_dirs(run, starts_dir, old, selected_old):
    """base and contact folders of the start ``old``."""
    if old == selected_old:
        return run / 'base', run / 'contact'
    folder = starts_dir / old / run.name
    if not (folder / 'contact/result.json').exists():
        raise FileNotFoundError(f'no base / contact stage for start {old} of {run.name}: run scripts/c5_force_starts.py ({folder})')
    return folder / 'base', folder / 'contact'


def main():
    pause = Path(tempfile.gettempdir()) / 'footrecon_mvp_pause'          # another job can go in between two groups (the file is created and removed by hand)
    while pause.exists():
        print(f'pause file {pause} present: waiting before the group starts', flush=True)
        time.sleep(20)
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='finished locked C5 run folder')
    parser.add_argument('--starts-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--b4', type=Path, default=None, help='direct_measurements.json of the group (missing = no constraints)')
    parser.add_argument('--b4-file', type=Path, default=None, help='mvp_direct_measurements.json with all cases; the entry c5/<group id> is used')
    parser.add_argument('--kappa-source', choices=['nonshared', 'with_pose', 'with_model'], default='nonshared')
    parser.add_argument('--interval-mode', choices=['mc', 'geo'], default='mc')
    parser.add_argument('--min-half-width', type=float, default=0.75)
    parser.add_argument('--k', type=float, default=1.0)
    parser.add_argument('--prototype', type=Path, default=None)
    parser.add_argument('--inner-iterations', type=int, default=1000)
    parser.add_argument('--outer-max', type=int, default=5)
    parser.add_argument('--starts', nargs='*', default=None, help='override the start set (new names)')
    parser.add_argument('--heel-pin-file', type=Path, default=None, help='H1 V3-1: mvp_heel_pin/1 file with all cases; the entry c5/<group id> becomes the heel pin of every start of the group')
    parser.add_argument('--heel-toc-scale', type=float, default=1.0, help='H1 V3-4: sigma multiplier of the TOC correspondences in the heel region')
    parser.add_argument('--heel-toc-fraction', type=float, default=0.15)
    parser.add_argument('--core-projection', action='store_true', help='H1: final feasibility projection of FL and FW (see mvp_fit.py)')
    args = parser.parse_args()
    hold = Path(tempfile.gettempdir()) / 'footrecon_mvp_hold_outputs'      # output folders listed in this file (one per line) wait: another job goes first (the file is edited by hand)
    while hold.exists() and args.output.name in hold.read_text(encoding='utf-8').split():
        print(f'{args.output.name} is on hold ({hold}): waiting', flush=True)
        time.sleep(30)
    run = args.run.resolve()
    group_out = args.output / run.name
    group_out.mkdir(parents=True, exist_ok=True)               # resumable: finished starts are reused, interrupted ones renamed *_killedN
    ms = json.loads((run / 'base/focus_runtime/multistart.json').read_text(encoding='utf-8'))
    reliable = ms['prior']['usable_views'] >= 3 and not ms.get('hull_fallback')
    names = physical_names(run)
    starts = args.starts or start_set(reliable)
    if args.b4_file:
        entry = dict(json.loads(args.b4_file.read_text(encoding='utf-8'))['cases']['c5/' + run.name.replace('__', '/')])
        entry.pop('truth_dev', None)                      # development evaluation field: never an input
        args.b4 = group_out / 'b4_case.json'
        args.b4.write_text(json.dumps(entry, indent=1), encoding='utf-8')
    b4_data = json.loads(args.b4.read_text(encoding='utf-8')) if args.b4 else None
    constraints = parse_b4(b4_data, args.k, kappa_source=args.kappa_source, interval_mode=args.interval_mode, min_half_width=args.min_half_width)
    heel_case = None
    if args.heel_pin_file:
        heel_entry = (json.loads(args.heel_pin_file.read_text(encoding='utf-8')).get('cases') or {}).get('c5/' + run.name.replace('__', '/'))
        if heel_entry is not None:
            heel_case = group_out / 'heel_pin_case.json'
            heel_case.write_text(json.dumps(heel_entry, indent=1), encoding='utf-8')
    results = {}
    for start in starts:
        old = names[start]
        base, contact = start_dirs(run, args.starts_dir.resolve(), old, ms['selected'])
        out = group_out / start
        if (out / 'fit_mvp.json').exists():
            results[start] = json.loads((out / 'fit_mvp.json').read_text(encoding='utf-8'))
            continue
        if out.exists():
            k = 0
            while out.with_name(f'{out.name}_killed{k}').exists():
                k += 1
            out.rename(out.with_name(f'{out.name}_killed{k}'))
        command = [sys.executable, '-B', str(ROOT / 'scripts/mvp_fit.py'), '--base-run', str(base), '--contact-run', str(contact), '--output-dir', str(out),
                   '--start-id', start, '--k', str(args.k), '--kappa-source', args.kappa_source, '--interval-mode', args.interval_mode, '--min-half-width', str(args.min_half_width), '--inner-iterations', str(args.inner_iterations), '--outer-max', str(args.outer_max),
                   '--footedness', {'L': 'left', 'R': 'right'}[ms['footedness']]]
        if args.b4:
            command += ['--b4', str(args.b4)]
        if args.prototype:
            command += ['--prototype', str(args.prototype)]
        if heel_case is not None:
            command += ['--heel-pin', str(heel_case)]
        if args.heel_toc_scale != 1.0:
            command += ['--heel-toc-scale', str(args.heel_toc_scale), '--heel-toc-fraction', str(args.heel_toc_fraction)]
        if args.core_projection:
            command += ['--core-projection']
        with (group_out / f'{start}.log').open('w', encoding='utf-8') as log:
            code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f'{run.name} {start}: exit {code}', flush=True)
        if code:
            raise RuntimeError(f'mvp_fit failed for {start} of {run.name}; see {group_out / (start + ".log")}')
        results[start] = json.loads((out / 'fit_mvp.json').read_text(encoding='utf-8'))
    candidates = [dict(name=s, toc_residual_px=ms['starts'][names[s]]['toc_residual_px'],
                       M=dict(FL=results[s]['measurement']['FL'], FW=results[s]['measurement']['FW']), converged=results[s]['solver']['converged'],
                       M_check=remeasure(group_out / s / 'candidate_mm.obj', {'L': 'left', 'R': 'right'}[ms['footedness']]))
                  for s in starts]
    selection = select_start(candidates, constraints)
    selection.update(hull_reliable=reliable, start_set=starts, old_names={s: names[s] for s in starts}, b4_status=constraints['status'])
    (group_out / 'selection.json').write_text(json.dumps(selection, indent=1), encoding='utf-8')
    chosen = results[selection['selected']]
    chosen['selection'] = dict(selected=selection['selected'], rule=selection['rule'], table=selection['table'], hull_reliable=reliable)
    chosen['flags'] = sorted(set(chosen['flags']) | set(selection['flags']) | set(constraints['flags']))
    (group_out / 'fit_mvp.json').write_text(json.dumps(chosen, indent=1), encoding='utf-8')
    shutil.copy2(group_out / selection['selected'] / 'candidate_mm.obj', group_out / 'candidate_mm.obj')
    print(f'{run.name}: selected {selection["selected"]} ({selection["rule"]}) flags {chosen["flags"]}', flush=True)


if __name__ == '__main__':
    main()
