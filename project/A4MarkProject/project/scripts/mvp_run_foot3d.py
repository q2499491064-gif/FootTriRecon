"""MVP (scheme A) for Foot3D Multiview cases (E1): every start of the B4 start set is fitted with the interval constraints, the two-level selection picks one (GPU).

Uses the prediction folders and the FOCUS-O multistart fits of ``h2_foot3d.py`` (``<h2>/pred/<case>``, ``<h2>/focus/<case>`` with the latents of the start with the smallest
TOC residual and ``multistart.json`` with the residuals of all starts). Starts with another latent set are fitted on demand with ``focus_multistart.py --force-start``
(``<h2>/starts/<case>/<old name>``). ``starts_to_run`` of the B4 file (``official`` + ``prior_fwd``, plus ``prior_rev`` where the hull is not reliable) is the start set;
``prior_fwd`` / ``prior_rev`` map to the chain names through ``start_names_foot3d.json``. Output ``<output>/<case>/``: ``<start>/`` (``mvp_fit_foot3d.py`` outputs),
``selection.json``, ``fit_mvp.json`` and ``mesh.obj`` (metres, dataset world frame) of the selected start. Ground truth (``truth_dev``) is never read.

    python scripts/mvp_run_foot3d.py --case 0035 --h2 outputs/h2_foot3d --subsets <b4_inputs>/three_view_subsets.json --b4-file <b4_mvp>/mvp_direct_measurements.json \
        --start-names <c2_foot3d>/start_names_foot3d.json --output outputs/foot3d_mvp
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
from reconstruction.mvp.b4_io import parse_b4  # noqa: E402
from reconstruction.mvp.mesh_check import remeasure  # noqa: E402
from reconstruction.mvp.selection import select_start  # noqa: E402

FOCUS = ROOT / 'third_party/FOCUS/FOCUS-runtime'


def chain_name(new, names):
    """Start name inside the focus runtime folders (``official``, ``prior_flip0`` or ``prior_flip1``)."""
    if new == 'official':
        return 'official'
    return names[new].replace('_s1', '')


def start_runtime(h2, case, old, selected_old, force_log_dir):
    """Runtime folder (latents) of the start ``old``; fitted on demand with --force-start when it is not the selected one."""
    if old == selected_old:
        return h2 / 'focus' / case
    folder = h2 / 'starts' / case / old
    if (folder / 'artifact_manifest.json').exists():
        return folder
    if folder.exists():
        k = 0
        while folder.with_name(f'{folder.name}_killed{k}').exists():
            k += 1
        folder.rename(folder.with_name(f'{folder.name}_killed{k}'))
    folder.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-B', str(ROOT / 'reconstruction/marked_a4_v2_chain/focus_multistart.py'), '--focus-root', str(FOCUS), '--prediction-dir',
               str(h2 / 'pred' / case), '--output-dir', str(folder), '--half-width', '0.3', '--half-length', '0.3', '--hull-height', '0.12', '--step', '0.004',
               '--force-start', old]
    force_log_dir.mkdir(parents=True, exist_ok=True)
    with (force_log_dir / f'force_{case}_{old}.log').open('w', encoding='utf-8') as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f'forced start {old} of {case} failed; see {force_log_dir}')
    return folder


def fit_without_girth(command, out, case_out, start, reason):
    """Spec 9.2: when FL and FW cannot be satisfied together with the girth constraints the girths are dropped: the start is fitted again without them (the record with the girths stays in
    ``<start>_with_girth``), flag ``mvp_girth_dropped:<reason>``."""
    kept = out.with_name(f'{out.name}_with_girth')
    k = 0
    while kept.exists():
        k += 1
        kept = out.with_name(f'{out.name}_with_girth{k}')
    out.rename(kept)
    (case_out / f'{start}.log').rename(case_out / f'{start}_with_girth.log')
    with (case_out / f'{start}.log').open('w', encoding='utf-8') as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f'{case_out.name} {start}: girth dropped ({reason}), refit exit {code}', flush=True)
    if not code:
        fit = json.loads((out / 'fit_mvp.json').read_text(encoding='utf-8'))
        fit['flags'] = sorted(set(fit['flags']) | {'mvp_girth_dropped', f'mvp_girth_dropped:{reason}'})
        (out / 'fit_mvp.json').write_text(json.dumps(fit, indent=1), encoding='utf-8')
    return code


def main():
    pause = Path(tempfile.gettempdir()) / 'footrecon_mvp_pause'          # another GPU job can go in between two cases (the file is created and removed by hand)
    while pause.exists():
        print(f'pause file {pause} present: waiting before the case starts', flush=True)
        time.sleep(20)
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--h2', type=Path, required=True)
    parser.add_argument('--subsets', type=Path, required=True)
    parser.add_argument('--b4-file', type=Path, required=True)
    parser.add_argument('--start-names', type=Path, required=True)
    parser.add_argument('--girth-targets', type=Path, default=None, help='second version (spec 9): mvp_girth_targets.json; the case entry adds BG / IG_GB interval constraints')
    parser.add_argument('--heel-pin-file', type=Path, default=None, help='H1 V3-1: mvp_heel_pin/1 file with the cases foot3d/<case> (s_hat in the dataset world frame); the case entry becomes the heel pin of every start')
    parser.add_argument('--core-projection', action='store_true', help='H1: final feasibility projection of FL and FW (see mvp_fit_foot3d.py)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k', type=float, default=1.0)
    parser.add_argument('--kappa-source', choices=['nonshared', 'with_pose', 'with_model'], default='nonshared')
    parser.add_argument('--interval-mode', choices=['mc', 'geo'], default='mc')
    parser.add_argument('--min-half-width', type=float, default=0.75)
    parser.add_argument('--prototype', type=Path, default=None)
    parser.add_argument('--inner-iterations', type=int, default=1000)
    parser.add_argument('--outer-max', type=int, default=5)
    args = parser.parse_args()
    h2 = args.h2.resolve()
    case_out = args.output / args.case
    case_out.mkdir(parents=True, exist_ok=True)                     # resumable
    views = json.loads(args.subsets.read_text(encoding='utf-8'))[args.case]['requested']
    entry = dict(json.loads(args.b4_file.read_text(encoding='utf-8'))['cases']['foot3d/' + args.case])
    entry.pop('truth_dev', None)                                      # development evaluation field: never an input
    b4_path = case_out / 'b4_case.json'
    b4_path.write_text(json.dumps(entry, indent=1), encoding='utf-8')
    girth_path = None
    if args.girth_targets:
        girth_case = json.loads(args.girth_targets.read_text(encoding='utf-8'))['cases'].get('foot3d/' + args.case) or {}
        girth_path = case_out / 'girth_case.json'
        girth_path.write_text(json.dumps(girth_case, indent=1), encoding='utf-8')
    heel_path = None
    if args.heel_pin_file:
        heel_entry = (json.loads(args.heel_pin_file.read_text(encoding='utf-8')).get('cases') or {}).get('foot3d/' + args.case)
        if heel_entry is not None:
            heel_path = case_out / 'heel_pin_case.json'
            heel_path.write_text(json.dumps(heel_entry, indent=1), encoding='utf-8')
    constraints = parse_b4(entry, args.k, kappa_source=args.kappa_source, interval_mode=args.interval_mode, min_half_width=args.min_half_width)
    names = json.loads(args.start_names.read_text(encoding='utf-8'))[args.case]
    ms = json.loads((h2 / 'focus' / args.case / 'multistart.json').read_text(encoding='utf-8'))
    selected_old = ms['selected']
    side = {'L': 'left', 'R': 'right', 'left': 'left', 'right': 'right'}[entry['footedness']]
    starts = entry['starts_to_run']
    results, failed = {}, {}
    for start in starts:
        old = chain_name(start, names)
        out = case_out / start
        if (out / 'fit_mvp.json').exists():
            results[start] = json.loads((out / 'fit_mvp.json').read_text(encoding='utf-8'))
            continue
        if out.exists():
            k = 0
            while out.with_name(f'{out.name}_killed{k}').exists():
                k += 1
            out.rename(out.with_name(f'{out.name}_killed{k}'))
        runtime = start_runtime(h2, args.case, old, selected_old, h2 / 'logs')
        command = [sys.executable, '-B', str(ROOT / 'scripts/mvp_fit_foot3d.py'), '--runtime', str(runtime), '--pred', str(h2 / 'pred' / args.case), '--views', *views,
                   '--footedness', side, '--output-dir', str(out), '--b4', str(b4_path), '--start-id', start, '--k', str(args.k), '--kappa-source', args.kappa_source, '--interval-mode', args.interval_mode, '--min-half-width', str(args.min_half_width),
                   '--inner-iterations', str(args.inner_iterations), '--outer-max', str(args.outer_max)]
        if args.prototype:
            command += ['--prototype', str(args.prototype)]
        if heel_path is not None:
            command += ['--heel-pin', str(heel_path)]
        if args.core_projection:
            command += ['--core-projection']
        with (case_out / f'{start}.log').open('w', encoding='utf-8') as log:
            code = subprocess.run(command + (['--girth-targets', str(girth_path)] if girth_path else []), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f'{args.case} {start} ({old}): exit {code}', flush=True)
        if code and girth_path and 'Implausible footprint extent' not in (case_out / f'{start}.log').read_text(encoding='utf-8', errors='replace'):
            code = fit_without_girth(command, out, case_out, start, 'girth fit failed')           # a crash with the girth constraints: fall back to the first version for this start
            if code:
                raise RuntimeError(f'mvp_fit_foot3d failed for {start} of {args.case}; see {case_out / (start + ".log")}')
        elif not code and girth_path:
            fit = json.loads((out / 'fit_mvp.json').read_text(encoding='utf-8'))
            if any(f in fit['flags'] for f in ('mvp_constraint_unmet:FL', 'mvp_constraint_unmet:FW')) and fit.get('constraints', {}).get('BG', fit.get('constraints', {}).get('IG_GB')):
                code = fit_without_girth(command, out, case_out, start, 'FL / FW not satisfiable together with the girths')   # spec 9.2: the girths give way first
        if code:
            log_text = (case_out / f'{start}.log').read_text(encoding='utf-8', errors='replace')
            if 'Implausible footprint extent' in log_text:                  # the start's initial mesh is not a foot (hull-unreliable cases): the start is dropped, recorded and flagged
                failed[start] = log_text.strip().splitlines()[-1]
                print(f'{args.case} {start}: dropped, {failed[start]}', flush=True)
                continue
            raise RuntimeError(f'mvp_fit_foot3d failed for {start} of {args.case}; see {case_out / (start + ".log")}')
        results[start] = json.loads((out / 'fit_mvp.json').read_text(encoding='utf-8'))
    if not results:                                                       # no usable start: record it, the driver of all cases goes on
        record = dict(failed=True, failed_starts=failed, flags=['mvp_all_starts_failed'], start_set=starts, hull_reliable=entry['qc']['hull_reliable'])
        (case_out / 'selection.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
        (case_out / 'fit_mvp.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
        print(f'{args.case}: no usable start {failed}', flush=True)
        return
    candidates = [dict(name=s, toc_residual_px=ms['starts'][chain_name(s, names)]['toc_residual_px'],
                       M=dict(FL=results[s]['measurement']['FL'], FW=results[s]['measurement']['FW']), converged=results[s]['solver']['converged'],
                       M_check=remeasure(case_out / s / 'candidate_mm.obj', side)) for s in starts if s in results]
    selection = select_start(candidates, constraints)
    selection.update(hull_reliable=entry['qc']['hull_reliable'], start_set=starts, old_names={s: chain_name(s, names) for s in starts}, b4_status=constraints['status'], failed_starts=failed)
    (case_out / 'selection.json').write_text(json.dumps(selection, indent=1), encoding='utf-8')
    chosen = results[selection['selected']]
    chosen['selection'] = dict(selected=selection['selected'], rule=selection['rule'], table=selection['table'], hull_reliable=selection['hull_reliable'])
    chosen['flags'] = sorted(set(chosen['flags']) | set(selection['flags']) | set(constraints['flags']) | {f'mvp_start_dropped:{k}' for k in failed})
    (case_out / 'fit_mvp.json').write_text(json.dumps(chosen, indent=1), encoding='utf-8')
    shutil.copy2(case_out / selection['selected'] / 'mesh.obj', case_out / 'mesh.obj')
    print(f'{args.case}: selected {selection["selected"]} ({selection["rule"]}) flags {chosen["flags"]}', flush=True)


if __name__ == '__main__':
    main()
