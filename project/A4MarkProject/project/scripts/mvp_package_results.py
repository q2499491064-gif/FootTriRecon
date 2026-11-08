"""Package the results of ``mvp_run_c5.py`` / ``mvp_run_foot3d.py`` for the data repository (no GPU, light).

Reads ``<runs>/<name>/{selection.json, fit_mvp.json, candidate_mm.obj, b4_case.json}`` and writes into ``--output``:

* ``meshes/<name>.obj``: the selected mesh (C5: ``candidate_mm.obj``, mm, A4-centre world; Foot3D: ``mesh.obj``, metres, dataset world)
* ``meshes_all_starts.zip``: the mesh of every start of every group (``<name>/<start>.obj``)
* ``groups/<name>/{fit_mvp.json, selection.json}``: local absolute paths replaced by file names
* ``summary.json`` / ``summary.md``: per group the selected start, flags, the feasible interval per size (lo, hi, L, U, m_hat, kappa, clipped by the MC interval),
  the final exact size, the constraint activity (violation, active, slack), the per-start table (M_j, TOC residual, pass) and the other spec measures

    python scripts/mvp_package_results.py --runs outputs/c5_mvp --config tight --scene c5 --output <data>/derived/c5/mvp/tight

Output check (``mvp_output_implausible``, decision thread 2026-10-17): with ``--b4-file`` (the B4 file of the fits; ``truth_dev`` is not read) every group is checked by ``measurement.mvp_qc.output_check`` (sizes out of the adult
range, FL / FW above the B4 hull bound by more than 2 mm, selected start did not satisfy the constraints, no size); a group that fails is flagged, counted as a failure and gets no mesh.

For Foot3D, ``--truth-b4 <mvp_direct_measurements.json>`` adds the development evaluation (signed FL / FW errors of the fit and of B4 alone against the scan, the count of cases
with both within 2 mm, medians of the absolute errors, the share of ``mvp_constraint_unmet``); ``truth_dev`` is read here only, never by the fits.
"""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measurement import mvp_qc  # noqa: E402   (output check of the decision thread; the copy of cloud commit 970adbd until the pull request is merged)

MVP_QC_SOURCE = '970adbd (measurement/mvp_qc.py of the cloud branch, copied until the pull request is merged)'

MESH = {'c5': 'candidate_mm.obj', 'foot3d': 'mesh.obj'}
ABSOLUTE = re.compile(r'[A-Za-z]:[\\/][^"]*?([^\\/"]+)(?=")')
SIZES = ('FL', 'FW')
GIRTHS = ('BG', 'IG_GB')                                          # second version (spec 9): girth constraints


def clean_paths(text):
    """Replace local absolute paths by the file or folder name."""
    return ABSOLUTE.sub(lambda m: m.group(1), text.replace('\\\\', '/'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def row(name, fit, selection):
    if fit.get('failed'):                                           # no usable start (Foot3D, hull-unreliable cases)
        return {'group': name, 'failed': True, 'selected': None, 'flags': fit.get('flags', []), 'failed_starts': fit.get('failed_starts'), 'constraints': {}, 'starts': [], 'measurement': {}}
    constraints = fit.get('constraints') or {}
    entry = {'group': name, 'selected': selection['selected'], 'rule': selection.get('rule'), 'flags': list(dict.fromkeys(fit.get('flags', []) + selection.get('flags', []))),
             'b4_status': fit.get('b4_status'), 'hull_reliable': selection.get('hull_reliable'), 'start_set': selection.get('start_set'),
             'outer_iters': (fit.get('solver') or {}).get('outer_iters'), 'converged': (fit.get('solver') or {}).get('converged'),
             'returned_round': (fit.get('solver') or {}).get('returned_round'), 'seconds': (fit.get('solver') or {}).get('seconds'),
             'measurement': {k: v for k, v in (fit.get('measurement') or {}).items() if k not in ('flags',)}, 'constraints': {}}
    for size in SIZES + GIRTHS:
        c = constraints.get(size)
        if c:
            entry['constraints'][size] = {k: c.get(k) for k in ('mode', 'm_hat', 'kappa', 'half_width', 'lo', 'hi', 'L', 'U', 'clipped_by_mc_interval',
                                                               'M_initial', 'M_final', 'violation', 'active', 'slack', 'flags')}
    if fit.get('girth'):
        entry['girth'] = fit['girth']                              # grounding, scene-floor values and the difference
    entry['starts'] = [{'name': t['name'], 'toc_residual_px': t.get('toc_residual_px'), 'FL': (t.get('M') or {}).get('FL'), 'FW': (t.get('M') or {}).get('FW'),
                        'normalised_violation': t.get('normalised_violation'), 'passed': t.get('passed'), 'converged': t.get('converged')} for t in selection.get('table', [])]
    return entry


def evaluate(groups, cases):
    """Signed errors (fit - scan, mm) of FL and FW per case, B4 alone (m_hat - scan; none where the size is bounds only), and the summary numbers of the default-configuration rule."""
    import statistics
    rows = {}
    for g in groups:
        case = cases['foot3d/' + g['group']]
        truth = case['truth_dev']
        failed = bool(g.get('failed') or g.get('implausible'))
        rows[g['group']] = {'fit': {k: None if failed else g['measurement'][k] - truth[k] for k in SIZES}, 'failed': failed,
                            'fit_raw': None if g.get('failed') else {k: g['measurement'][k] - truth[k] for k in SIZES}, 'b4_alone': {k: None if case[k].get('m_hat') is None else case[k]['m_hat'] - truth[k] for k in SIZES},
                            'flags': g['flags'], 'constraint_unmet': any(f.startswith('mvp_constraint_unmet') for f in g['flags']),
                            'b4_bounds_only': any(f.startswith('mvp_b4_bounds_only') or f == 'mvp_b4_unavailable' for f in g['flags'])}

    def stats(key):
        err = [r[key] for r in rows.values()]
        usable = [e for e in err if all(e[k] is not None for k in SIZES)]                  # B4 alone can lack an estimate (bounds only)
        return {'both_within_2mm': sum(all(abs(e[k]) <= 2.0 for k in SIZES) for e in usable), 'n_usable': len(usable), 'n_total': len(err),
                **{f'median_abs_{k}': statistics.median(abs(e[k]) for e in usable) for k in SIZES}, **{f'mean_signed_{k}': statistics.mean(e[k] for e in usable) for k in SIZES}}
    return {'cases': rows, 'n': len(rows), 'n_failed': sum(r['failed'] for r in rows.values()), 'fit': stats('fit'), 'b4_alone': stats('b4_alone'),
            'constraint_unmet_share': sum(r['constraint_unmet'] for r in rows.values()) / max(len(rows), 1)}


def markdown(summary):
    lines = [f"# MVP results, scene {summary['scene']}, configuration {summary['config']}", '',
             '| group | selected | FL (mm) | FL interval | FW (mm) | FW interval | FW clipped by MC | flags |', '|---|---|---:|---|---:|---|:---:|---|']
    for g in summary['groups']:
        fl, fw = g['constraints'].get('FL'), g['constraints'].get('FW')

        def interval(c):
            return f"[{c['lo']:.2f}, {c['hi']:.2f}]" if c and c.get('lo') is not None else '-'
        lines.append(f"| {g['group']} | {g['selected']} | {g['measurement'].get('FL', float('nan')):.2f} | {interval(fl)} | {g['measurement'].get('FW', float('nan')):.2f} | {interval(fw)} | "
                     f"{'yes' if fw and fw.get('clipped_by_mc_interval') else ''} | {', '.join(g['flags'])} |")
    lines += ['', '## Per start', '', '| group | start | TOC residual (px) | FL | FW | normalised violation | passed | selected |', '|---|---|---:|---:|---:|---:|:---:|:---:|']
    for g in summary['groups']:
        for t in g['starts']:
            lines.append(f"| {g['group']} | {t['name']} | {t['toc_residual_px']:.2f} | {t['FL']:.2f} | {t['FW']:.2f} | {t['normalised_violation']:+.3f} | "
                         f"{'yes' if t['passed'] else 'no'} | {'x' if t['name'] == g['selected'] else ''} |")
    girth_rows = [g for g in summary['groups'] if g.get('girth') or any(k in g.get('constraints', {}) for k in GIRTHS)]
    if girth_rows:
        lines += ['', '## Girths (second version; contact-plane grounding, scene-floor value of the same mesh beside)', '', '| group | BG interval | BG | BG scene floor | IG_GB interval | IG_GB | IG_GB scene floor | flags |', '|---|---|---:|---:|---|---:|---:|---|']
        for g in girth_rows:
            cells = []
            for n in GIRTHS:
                c = g['constraints'].get(n)
                scene = ((g.get('girth') or {}).get('scene_floor') or {}).get(n)
                cells += [f"[{c['lo']:.1f}, {c['hi']:.1f}]" if c else '-', f"{g['measurement'].get(n, float('nan')):.1f}", '-' if scene is None else f'{scene:.1f}']
            lines.append(f"| {g['group']} | " + ' | '.join(cells) + f" | {', '.join(f for f in g['flags'] if 'girth' in f)} |")
    ev = summary.get('evaluation')
    if ev:
        lines += ['', '## Development evaluation against the scan (signed error fit - scan, mm)', '', '| case | FL fit | FW fit | FL B4 alone | FW B4 alone | flags |', '|---|---:|---:|---:|---:|---|']
        for case, r in ev['cases'].items():
            b4 = {k: ('-' if r['b4_alone'][k] is None else f"{r['b4_alone'][k]:+.2f}") for k in ('FL', 'FW')}
            fit = {k: ('-' if r['fit'][k] is None else f"{r['fit'][k]:+.2f}") for k in ('FL', 'FW')}
            lines.append(f"| {case} | {fit['FL']} | {fit['FW']} | {b4['FL']} | {b4['FW']} | {', '.join(r['flags'])} |")
        lines += ['', '| | cases with FL and FW within 2 mm | median abs FL | median abs FW | mean signed FL | mean signed FW |', '|---|---:|---:|---:|---:|---:|']
        for label, name in (('fit', 'MVP fit'), ('b4_alone', 'B4 alone')):
            s = ev[label]
            lines.append(f"| {name} | {s['both_within_2mm']} / {s['n_total'] if label == 'fit' else s['n_usable']} | {s['median_abs_FL']:.2f} | {s['median_abs_FW']:.2f} | {s['mean_signed_FL']:+.2f} | {s['mean_signed_FW']:+.2f} |")
        lines += ['', f"cases counted as failures (no usable start or `mvp_output_implausible`): {ev['n_failed']}; share of cases with `mvp_constraint_unmet`: {ev['constraint_unmet_share']:.1%}"]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--config', required=True, help='label written into the summary (tight, recommended)')
    parser.add_argument('--scene', required=True, choices=['c5', 'foot3d'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', nargs='*', default=None)
    parser.add_argument('--b4-file', type=Path, default=None, help='B4 file of the fits (all cases): enables the output check with the hull bounds')
    parser.add_argument('--truth-b4', type=Path, default=None, help='Foot3D only: B4 file with truth_dev, for the development evaluation')
    args = parser.parse_args()
    mesh = MESH[args.scene]
    b4_cases = read(args.b4_file)['cases'] if args.b4_file else {}
    prefix = 'c5/' if args.scene == 'c5' else 'foot3d/'
    (args.output / 'meshes').mkdir(parents=True, exist_ok=True)
    groups = []
    with zipfile.ZipFile(args.output / 'meshes_all_starts.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for run in sorted(p for p in args.runs.iterdir() if (p / 'fit_mvp.json').exists() and '_killed' not in p.name):
            if args.groups and run.name not in args.groups:
                continue
            fit, selection = read(run / 'fit_mvp.json'), read(run / 'selection.json')
            entry = row(run.name, fit, selection)
            selected_row = next((t for t in entry['starts'] if t['name'] == entry['selected']), None)
            sizes = None if fit.get('failed') else {k: entry['measurement'].get(k) for k in SIZES}
            violations = [c.get('violation') for k, c in entry['constraints'].items() if k in SIZES and c.get('mode') in ('point', 'bounds') and c.get('violation') is not None]
            check = mvp_qc.output_check(sizes, None if selected_row is None else selected_row['passed'], b4_cases.get(prefix + run.name.replace('__', '/')) if args.scene == 'c5' else b4_cases.get(prefix + run.name), b4_status=entry.get('b4_status'),
                                        start_violation_mm=max(violations) if violations else None)
            entry['output_check'] = check
            if check['implausible']:
                entry['implausible'] = True
                entry['flags'] = list(dict.fromkeys(entry['flags'] + check['flags']))
            groups.append(entry)
            no_mesh = bool(fit.get('failed') or check['implausible'])          # a failed group gives no mesh (records are kept)
            if no_mesh:
                print(f'{run.name}: no mesh output ({entry["flags"]})')
            else:
                (args.output / 'meshes' / f'{run.name}.obj').write_bytes((run / mesh).read_bytes())
            target = args.output / 'groups' / run.name
            target.mkdir(parents=True, exist_ok=True)
            for name in ('fit_mvp.json', 'selection.json'):
                (target / name).write_text(clean_paths((run / name).read_text(encoding='utf-8')), encoding='utf-8')
            for start in sorted(p for p in run.iterdir() if p.is_dir() and '_killed' not in p.name and (p / mesh).exists() and not no_mesh):
                archive.write(start / mesh, f'{run.name}/{start.name}.obj')
    summary = {'schema': 'mvp_results/1', 'scene': args.scene, 'config': args.config, 'output_check': {'source': MVP_QC_SOURCE, 'with_b4_hull_bounds': bool(args.b4_file), 'population': mvp_qc.POPULATION, 'hull_tol_mm': mvp_qc.HULL_TOL_MM, 'start_tol_mm': mvp_qc.START_TOL_MM},
               'groups': groups}
    if args.truth_b4 and args.scene == 'foot3d':
        summary['evaluation'] = evaluate(groups, read(args.truth_b4)['cases'])
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    (args.output / 'summary.md').write_text(markdown(summary), encoding='utf-8')
    print(f'{len(groups)} groups packaged into {args.output}')


if __name__ == '__main__':
    main()
