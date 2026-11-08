"""Scan comparison of an MVP tier (plan 5.1 bottom line) beside B4 alone: per group FL / FW error against the pairing-rule reference, pass (|FL| <= 5 mm and |FW| <= min(2 mm, 2 % of the reference FW)),
convergence state of the fit; pass counts and mean |errors| per column; "not worse" of MVP against B4 strict and with the 0.1 mm tolerance.  Errors only are written (no reference value).

    python scripts/mvp_judge.py --reference ref.json --out <json> --md <md> [--no-spec-qc] <set>=<photo compare dir>=<mvp tier dir name>=<b4 dir name> [...]
    e.g.  p1scan=<data>/derived/p1scan_photo_compare=mvp_recommended=b4   p2scan=<data>/derived/p2scan_photo_compare=mvp_V0=b4_plain

Spec-version QC (decision thread 2026-10-24, `measurement/spec_version_qc.py`): the exported mesh of every group is also measured with spec-v2.4 (the version the MVP pins with); FL or FW more than 0.5 mm
apart from the spec-v2.5 reading gives `spec_version_mismatch` (marked only: the pass counts and means stay on spec-v2.5, no group is dropped).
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
ap.add_argument('--no-spec-qc', action='store_true', help='skip the spec-v2.4 / v2.5 comparison (quick looks only)')
ap.add_argument('sets', nargs='+')
a = ap.parse_args()
ref = json.load(open(a.reference, encoding='utf-8'))


def passes(fl, fw, rfw):
    return fl is not None and fw is not None and abs(fl) <= 5.0 and abs(fw) <= min(2.0, 0.02 * rfw)


rows = []
for spec in a.sets:
    st, pc, tier, b4dir = spec.split('=')
    pc = Path(pc)
    for g in sorted((pc / 'foot_input' / tier).iterdir()):
        if not g.is_dir():
            continue
        side = 'left' if g.name.startswith('left') else 'right'
        key = f'{st}/{side}foot/{g.name}'
        r = ref.get(key)
        fm = json.load(open(g / 'foot_measure.json', encoding='utf-8'))
        fit = json.load(open(pc / tier / 'groups' / f'{st}__{side}foot__{g.name}' / 'fit_mvp.json', encoding='utf-8'))
        sol = fit.get('solver', {})
        b4 = json.load(open(pc / b4dir / f'{st}__{side}foot__{g.name}.json', encoding='utf-8'))['direct']
        b4fl = None if b4.get('FL', {}).get('bounds_only') else b4.get('FL', {}).get('estimate')
        b4fw = None if b4.get('FW', {}).get('bounds_only') else b4.get('FW', {}).get('estimate')
        spec = None
        if not a.no_spec_qc:
            c = qc.check_export(g, side)
            spec = dict(flags=c['flags'], dFL=c['dFL'], dFW=c['dFW'], v24=c['v24'], json_matches_v25=c['json_matches_v25'], errors=c['errors'])
        row = dict(group=key, spec_qc=spec, reference_scans=None if r is None else r.get('source_scans'),
                   converged=sol.get('converged'), outer_rounds=len(sol.get('history') or []) or sol.get('outer_iters'), returned_round=sol.get('returned_round'), start=sol.get('start_id'),
                   mvp_flags=fit.get('flags'))
        if r is None:
            row['note'] = 'no reference (listed apart)'
        else:
            row.update(mvp_FL_err=fm['FL'] - r['FL'], mvp_FW_err=fm['FW'] - r['FW'],
                       b4_FL_err=None if b4fl is None else b4fl - r['FL'], b4_FW_err=None if b4fw is None else b4fw - r['FW'])
            row['mvp_pass'] = passes(row['mvp_FL_err'], row['mvp_FW_err'], r['FW'])
            row['b4_pass'] = passes(row['b4_FL_err'], row['b4_FW_err'], r['FW'])
        rows.append(row)
judged = [x for x in rows if 'mvp_pass' in x]
both = [x for x in judged if x['b4_FL_err'] is not None]


def col(c, sel):
    fl = [abs(x[f'{c}_FL_err']) for x in sel]; fw = [abs(x[f'{c}_FW_err']) for x in sel]
    return dict(n_passed=int(sum(x[f'{c}_pass'] for x in judged)), n_groups=len(judged), mean_abs_FL=float(np.mean(fl)), mean_abs_FW=float(np.mean(fw)), mean_FL=float(np.mean([x[f'{c}_FL_err'] for x in sel])))


summary = {}
for name, sel in (('all', judged), ('P01', [x for x in judged if x['group'].startswith('p1scan')]), ('P02', [x for x in judged if x['group'].startswith('p2scan')])):
    selb = [x for x in sel if x['b4_FL_err'] is not None]
    summary[name] = dict(mvp=dict(col('mvp', selb), n_passed=int(sum(x['mvp_pass'] for x in sel)), n_groups=len(sel)), b4=dict(col('b4', selb), n_passed=int(sum(x['b4_pass'] for x in sel)), n_groups=len(sel)))
m, b = summary['all']['mvp'], summary['all']['b4']
verdict = {}
for lab, t in (('strict', 0.0), (f'tol_{a.tol}', a.tol)):
    verdict[lab] = dict(pass_count_ok=m['n_passed'] >= b['n_passed'], mean_abs_FL_ok=m['mean_abs_FL'] <= b['mean_abs_FL'] + t, mean_abs_FW_ok=m['mean_abs_FW'] <= b['mean_abs_FW'] + t)
    verdict[lab]['mvp_not_worse_than_b4'] = all(verdict[lab].values())
flagged = [x['group'] for x in rows if qc.FLAG_MISMATCH in ((x.get('spec_qc') or {}).get('flags') or [])]
out = dict(rows=rows, summary=summary, verdict_mvp_vs_b4=verdict, spec_version_mismatch=None if a.no_spec_qc else dict(threshold_mm=qc.THRESHOLD_MM, flagged=flagged, verdict_uses='spec-v2.5'), rule=dict(FL_tol_mm=5.0, FW_tol_mm=2.0, FW_tol_fraction=0.02, means_over='groups with a B4 point estimate'), sets=a.sets)
Path(a.out).write_text(json.dumps(out, indent=1), encoding='utf-8')
f = lambda x: '-' if x is None else f'{x:+.2f}'
L = ['| group | ref scans | MVP FL / FW err | MVP pass | B4 FL / FW err | B4 pass | converged (rounds, returned) | start | MVP flags |', '|---|---|---|---|---|---|---|---|---|']
for x in rows:
    if 'note' in x:
        L.append(f"| {x['group']} | none | - | - | - | - | {x['converged']} ({x['outer_rounds']}, {x['returned_round']}) | {x['start']} | {', '.join((x['mvp_flags'] or []) + ((x.get('spec_qc') or {}).get('flags') or []))} |"); continue
    L.append(f"| {x['group']} | {','.join(x['reference_scans'])} | {f(x['mvp_FL_err'])} / {f(x['mvp_FW_err'])} | {x['mvp_pass']} | {f(x['b4_FL_err'])} / {f(x['b4_FW_err'])} | {x['b4_pass']} | "
             f"{x['converged']} ({x['outer_rounds']}, {x['returned_round']}) | {x['start']} | {', '.join((x['mvp_flags'] or []) + ((x.get('spec_qc') or {}).get('flags') or []))} |")
L += ['', '| scope | column | passed | mean abs FL | mean abs FW | mean FL |', '|---|---|---:|---:|---:|---:|']
for name, s in summary.items():
    for c in ('b4', 'mvp'):
        L.append(f"| {name} | {c} | {s[c]['n_passed']} / {s[c]['n_groups']} | {s[c]['mean_abs_FL']:.2f} | {s[c]['mean_abs_FW']:.2f} | {s[c]['mean_FL']:+.2f} |")
if not a.no_spec_qc:
    L += ['', qc.summary_line(flagged)]
L += ['', 'MVP not worse than B4 alone: ' + '; '.join(f"{k}: {v['mvp_not_worse_than_b4']} (pass {v['pass_count_ok']}, FL {v['mean_abs_FL_ok']}, FW {v['mean_abs_FW_ok']})" for k, v in verdict.items())]
Path(a.md).write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
