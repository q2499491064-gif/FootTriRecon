"""Plan 5.1 judgement of MVP tiers against the scans (same rule and outputs as `b4_columns_judge.py`): FL / FW of the spec-v2.5 contract export (`foot_input/<tier>/<group>/foot_measure.json`); a fit whose B4 input
was bounds only for a size (`mvp_b4_bounds_only:FL` / `:FW` in the fit flags) has no point estimate for it (counted as not passed, left out of the means); convergence per group and column.  Errors only.

    python scripts/mvp_columns_judge.py --reference ref.json --out <json> --md <md> --col <name>=<set>:<photo compare dir>:<tier>[,...] [--col ...] [--no-spec-qc]     (first --col = baseline)

Spec-version QC (decision thread 2026-10-24, `measurement/spec_version_qc.py`): every scored mesh (`foot_mm.obj` of the export) is also measured with spec-v2.4, the version the MVP pins with; a group whose FL or FW
differs by more than 0.5 mm between the two versions carries `spec_version_mismatch`.  The verdict stays on the spec-v2.5 numbers of `foot_measure.json`; a flagged group is marked, never dropped.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from measurement import spec_version_qc as qc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--reference', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--md', required=True)
ap.add_argument('--tol', type=float, default=0.1)
ap.add_argument('--near', type=float, default=0.5, help='distance to a pass line marked "near the line / within jitter"')
ap.add_argument('--no-spec-qc', action='store_true', help='skip the spec-v2.4 / v2.5 comparison (quick looks only; a scoring for the freeze or the acceptance runs with it)')
ap.add_argument('--col', action='append', required=True)
a = ap.parse_args()
ref = json.load(open(a.reference, encoding='utf-8'))
cols = {}
for c in a.col:
    name, specs = c.split('=', 1)
    recs = {}
    for sp in specs.split(','):
        st, pc, tier = sp.split(':', 2) if sp.count(':') == 2 else (sp.split(':')[0], ':'.join(sp.split(':')[1:-1]), sp.split(':')[-1])
        pc = Path(pc)
        for gd in sorted((pc / 'foot_input' / tier).iterdir()):
            if not gd.is_dir():
                continue
            side = 'left' if gd.name.startswith('left') else 'right'
            key = f'{st}/{side}foot/{gd.name}'
            fm = json.load(open(gd / 'foot_measure.json', encoding='utf-8'))
            fit = json.load(open(pc / tier / 'groups' / f'{st}__{side}foot__{gd.name}' / 'fit_mvp.json', encoding='utf-8'))
            fl_flags = fit.get('flags') or []
            sol = fit.get('solver', {})
            spec = None
            if not a.no_spec_qc:
                c = qc.check_export(gd, side)
                spec = dict(flags=c['flags'], dFL=c['dFL'], dFW=c['dFW'], v24=c['v24'], json_matches_v25=c['json_matches_v25'], errors=c['errors'])
            recs[key] = dict(FL=None if 'mvp_b4_bounds_only:FL' in fl_flags else fm['FL'], FW=None if 'mvp_b4_bounds_only:FW' in fl_flags else fm['FW'],
                             converged=sol.get('converged'), rounds=len(sol.get('history') or []) or sol.get('outer_iters'), returned=sol.get('returned_round'), flags=fl_flags, spec_qc=spec)
    cols[name] = recs
names = list(cols)
groups = sorted(set().union(*[set(r) for r in cols.values()]))
rows, apart = {}, []
for g in groups:
    r = ref.get(g)
    if r is None:
        apart.append(g); continue
    row = {}
    fwlim = min(2.0, 0.02 * r['FW'])
    for n in names:
        v = cols[n].get(g, {})
        fl = None if v.get('FL') is None else v['FL'] - r['FL']
        fw = None if v.get('FW') is None else v['FW'] - r['FW']
        passed = bool(fl is not None and fw is not None and abs(fl) <= 5.0 and abs(fw) <= fwlim)
        near = bool(fl is not None and fw is not None and (abs(abs(fl) - 5.0) <= a.near or abs(abs(fw) - fwlim) <= a.near))
        row[n] = dict(FL_err=fl, FW_err=fw, passed=passed, near_line=near, converged=v.get('converged'), rounds=v.get('rounds'), returned=v.get('returned'), flags=v.get('flags'), spec_qc=v.get('spec_qc'))
    rows[g] = row
matched = [g for g, row in rows.items() if all(row[n]['FL_err'] is not None and row[n]['FW_err'] is not None for n in names)]
summ = {}
for scope, pref in (('all', ''), ('P01', 'p1scan'), ('P02', 'p2scan')):
    gs = [g for g in rows if g.startswith(pref)]; ms = [g for g in matched if g.startswith(pref)]
    summ[scope] = {n: dict(n_passed=sum(rows[g][n]['passed'] for g in gs), n_groups=len(gs), mean_abs_FL=float(np.mean([abs(rows[g][n]['FL_err']) for g in ms])),
                           mean_abs_FW=float(np.mean([abs(rows[g][n]['FW_err']) for g in ms])), mean_FL=float(np.mean([rows[g][n]['FL_err'] for g in ms]))) for n in names}
base = names[0]
verdict = {}
for n in names[1:]:
    s, b = summ['all'][n], summ['all'][base]
    for lab, t in (('strict', 0.0), (f'tol_{a.tol}', a.tol)):
        v = dict(pass_count_ok=s['n_passed'] >= b['n_passed'], mean_abs_FL_ok=s['mean_abs_FL'] <= b['mean_abs_FL'] + t, mean_abs_FW_ok=s['mean_abs_FW'] <= b['mean_abs_FW'] + t)
        v['not_worse'] = all(v.values())
        verdict.setdefault(n, {})[lab] = v
notes = [f'{g}: point estimate only in ' + ', '.join(n for n in names if rows[g][n]['FL_err'] is not None) for g in rows if g not in matched and any(rows[g][n]['FL_err'] is not None for n in names)]
flagged = {n: [g for g in rows if qc.FLAG_MISMATCH in ((rows[g][n].get('spec_qc') or {}).get('flags') or [])] for n in names}
unmeasurable = {n: [g for g in rows if qc.FLAG_UNMEASURABLE in ((rows[g][n].get('spec_qc') or {}).get('flags') or [])] for n in names}
out = dict(columns={c.split('=', 1)[0]: c.split('=', 1)[1] for c in a.col}, per_group=rows, listed_apart=apart, matched_groups=matched, summary=summ, verdict=verdict, notes=notes,
           spec_version_mismatch=None if a.no_spec_qc else dict(threshold_mm=qc.THRESHOLD_MM, flagged=flagged, unmeasurable=unmeasurable, verdict_uses='spec-v2.5'),
           rule=dict(FL_tol_mm=5.0, FW_tol_mm=2.0, FW_tol_fraction=0.02, not_worse_tolerance_mm=a.tol, near_line_mm=a.near))
Path(a.out).write_text(json.dumps(out, indent=1), encoding='utf-8')
f = lambda x: '-' if x is None else f'{x:+.2f}'
cv = lambda x: f"{'conv' if x['converged'] else 'not conv'} {x['rounds']}/{x['returned']}"
def sv(x):
    s = x.get('spec_qc') or {}
    if not s.get('flags'):
        return ''
    d = f" dFL {s['dFL']:+.2f} dFW {s['dFW']:+.2f}" if s.get('dFL') is not None else ''
    return ' [' + ', '.join(s['flags']) + d + ']'

L = ['| group | ' + ' | '.join(f'{n}: FL / FW err, pass, convergence' for n in names) + ' |', '|---|' + '---|' * len(names)]
for g, row in rows.items():
    L.append(f'| {g} | ' + ' | '.join(f"{f(row[n]['FL_err'])} / {f(row[n]['FW_err'])}, {'pass' if row[n]['passed'] else 'fail'}{' (near line)' if row[n]['near_line'] else ''}, {cv(row[n])}{sv(row[n])}" for n in names) + ' |')
L += ['', '| scope | column | passed | mean abs FL | mean abs FW | mean FL |', '|---|---|---:|---:|---:|---:|']
for scope, s in summ.items():
    for n in names:
        L.append(f"| {scope} | {n} | {s[n]['n_passed']} / {s[n]['n_groups']} | {s[n]['mean_abs_FL']:.2f} | {s[n]['mean_abs_FW']:.3f} | {s[n]['mean_FL']:+.2f} |")
L += ['', f'Means over the {len(matched)} groups with a point estimate in every column.', '']
for n, v in verdict.items():
    L.append(f'{n} not worse than {base}: ' + '; '.join(f"{k}: **{x['not_worse']}** (pass {x['pass_count_ok']}, FL {x['mean_abs_FL_ok']}, FW {x['mean_abs_FW_ok']})" for k, x in v.items()))
if not a.no_spec_qc:
    L += [''] + [f'{n}: ' + qc.summary_line(flagged[n]) + ('' if not unmeasurable[n] else f' (not measurable by one version: {", ".join(unmeasurable[n])})') for n in names]
L += [''] + [f'Note: {x}' for x in notes]
Path(a.md).write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
