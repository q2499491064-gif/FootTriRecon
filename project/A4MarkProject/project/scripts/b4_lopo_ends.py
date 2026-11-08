"""Leave-one-person-out check of the B4 "ends only" edge correction (decision thread 2026-10-22, plan 5.1).

Three readings of the same photos, the same B4 settings (SAM leg masks, N = 40 Monte Carlo, no component split), differing only in the edge-bias option:
  plain   no edge bias,
  pooled  b_end of both persons pooled (-0.907 mm, `edge_bias_b_end_pooled_P01P02.json`),
  lopo    b_end of the other person: P01 groups -1.09 (the P02 value), P02 groups -0.80 (the P01 value).
Sets: P01 new batch (`derived/p1scan_photo_compare/b4_inputs`, fx-rel 0.0019, 7 groups) and P02 (`derived/p2scan_photo_compare/b4_inputs`, fx-rel 0.0019, 4 groups).

    python scripts/b4_lopo_ends.py files --pooled <edge_bias_b_end_pooled_P01P02.json> --out <dir>
    python scripts/b4_lopo_ends.py run --data <data repo> --bias-dir <dir> --out <runs> [--workers 2]
    python scripts/b4_lopo_ends.py compare <run dir A> <run dir B>          # FL / FW of two runs, group by group
    python scripts/b4_lopo_ends.py table --runs <runs> --out <json> [--md <md>]   # FL / FW of the three columns, group by group (no reference needed)
    python scripts/b4_lopo_ends.py judge --runs <runs> --reference <json> [--out <json>] [--md <md>]

`judge` follows plan 5.1: a group passes when |FL error| <= 5 mm and |FW error| <= min(2 mm, 2 % of the reference FW), both at once; a group without a point estimate (bounds only) does not pass.
Error = B4 minus reference.  Reference = `{group: {"FL": mm, "FW": mm}}` (null or missing = no reference value: the group is listed apart and left out of every column); it is the scan reference of the main
analysis (A7, ring mode, spec-v2.5) and is NOT in the data repository.  A candidate (pooled, lopo) is "not worse" than plain when its pass count is at least that of plain and its mean |FL error| and mean |FW error|
are each at most those of plain plus TOLERANCE_MM = 0.1 mm (the tolerance of the decision thread, 2026-10-22 09:07, restored 12:15; `--tolerance-mm 0` for none; the pass count has none); the strict reading (tolerance 0) is always given beside it in the same run (`verdict_strict`, `lopo_changes_verdict_strict`); the means run over the groups that have a point estimate in all three columns.  Also reported: whether the verdict of lopo differs from that of pooled.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SETS = {
    'p01new': dict(inputs='derived/p1scan_photo_compare/b4_inputs', fx_rel='0.0019', person='P01', lopo_b_end=-1.09),
    'p02': dict(inputs='derived/p2scan_photo_compare/b4_inputs', fx_rel='0.0019', person='P02', lopo_b_end=-0.80),
}
COLUMNS = ('plain', 'pooled', 'lopo')
FL_TOL_MM = 5.0
FW_TOL_MM = 2.0
FW_TOL_FRACTION = 0.02
TOLERANCE_MM = 0.1                                # 'not worse': a mean absolute error may exceed that of the baseline by this much (decision thread 2026-10-22)


def bias_file_name(b_end):
    return f'edge_bias_b_end_{b_end:+.2f}.json'


def make_files(pooled, out):
    """The pooled file with only b_end_mm (and the note of the source) replaced; sigma_edge, registration and the foot decisions stay."""
    base = json.loads(Path(pooled).read_text(encoding='utf-8'))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for s in SETS.values():
        d = json.loads(json.dumps(base))
        d['b_end_mm'] = s['lopo_b_end']
        d['source'] = dict(base['source'], b_end=f"leave-one-person-out: the b_end of the other person ({s['lopo_b_end']:+.2f} mm) for the {s['person']} groups; "
                           f"everything else is the pooled file ({Path(pooled).name})")
        p = out / bias_file_name(s['lopo_b_end'])
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding='utf-8')
        written.append(p)
    return written


def run(data, bias_dir, pooled, out, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    for name, s in SETS.items():
        for col in COLUMNS:
            extra = []
            if col == 'pooled':
                extra = ['--edge-bias', str(pooled), '--edge-bias-mode', 'ends']
            elif col == 'lopo':
                extra = ['--edge-bias', str(Path(bias_dir) / bias_file_name(s['lopo_b_end'])), '--edge-bias-mode', 'ends']
            dest = out / f'{name}_{col}'
            cmd = [sys.executable, str(here / 'b4_run_c5.py'), '--data', str(data), '--inputs', s['inputs'], '--out', str(dest), '--masks', 'sam', '--mc', '40',
                   '--fx-rel', s['fx_rel'], '--no-components', '--workers', str(workers)] + extra
            print(' '.join(cmd), flush=True)
            with open(out / f'{name}_{col}.log', 'w') as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def load(folder):
    return json.loads((Path(folder) / 'direct_measurements.json').read_text(encoding='utf-8'))


def compare(a, b):
    ra, rb = load(a), load(b)
    rows, worst = [], 0.0
    for g in sorted(set(ra) & set(rb)):
        row = {'group': g}
        for q in ('FL', 'FW'):
            x, y = ra[g]['direct'][q], rb[g]['direct'][q]
            row[q] = (x['raw_estimate'], y['raw_estimate'], x['bounds_only'], y['bounds_only'])
            if not (x['bounds_only'] or y['bounds_only']):
                worst = max(worst, abs(x['raw_estimate'] - y['raw_estimate']))
        rows.append(row)
    return rows, worst, sorted(set(ra) ^ set(rb))


def estimates(runs):
    """{set: {column: {group: {FL, FW, bounds_only}}}}"""
    out = {}
    for name in SETS:
        out[name] = {}
        for col in COLUMNS:
            d = load(Path(runs) / f'{name}_{col}')
            out[name][col] = {g: {q: (None if r['direct'][q]['bounds_only'] else float(r['direct'][q]['raw_estimate'])) for q in ('FL', 'FW')} for g, r in d.items()}
    return out


def table(runs):
    """FL / FW of the three columns per group with the bounds-only marks: the photo side only, no reference value."""
    rows = []
    for name, s in SETS.items():
        recs = {col: load(Path(runs) / f'{name}_{col}') for col in COLUMNS}
        for g in sorted(recs['plain']):
            row = dict(group=g, person=s['person'], lopo_b_end_mm=s['lopo_b_end'])
            for col in COLUMNS:
                d = recs[col][g]['direct']
                row[col] = {q: dict(value=float(d[q]['raw_estimate']), bounds_only=bool(d[q]['bounds_only']), sigma_mc=float(d[q]['sigma_mc']), flags=list(d[q]['flags'])) for q in ('FL', 'FW')}
            rows.append(row)
    return rows


def table_markdown(rows):
    cell = lambda r: f"{r['value']:.2f}{'*' if r['bounds_only'] else ''}"
    L = ['| group | b_end lopo | plain FL / FW | pooled (-0.907) FL / FW | lopo FL / FW |', '|---|---:|---|---|---|']
    for r in rows:
        L.append(f"| {r['group']} | {r['lopo_b_end_mm']:+.2f} | " + ' | '.join(f"{cell(r[c]['FL'])} / {cell(r[c]['FW'])}" for c in COLUMNS) + ' |')
    L.append('')
    L.append('A star marks a bounds-only quantity (no valid point estimate).')
    return '\n'.join(L) + '\n'


def passes(fl_err, fw_err, fw_ref):
    if fl_err is None or fw_err is None:
        return False
    return abs(fl_err) <= FL_TOL_MM and abs(fw_err) <= min(FW_TOL_MM, FW_TOL_FRACTION * fw_ref)


def judge(runs, reference, tolerance_mm=TOLERANCE_MM):
    est = estimates(runs)
    groups = [g for name in SETS for g in sorted(est[name]['plain'])]
    set_of = {g: name for name in SETS for g in est[name]['plain']}
    listed_apart = [g for g in groups if not (reference.get(g) and reference[g].get('FL') is not None and reference[g].get('FW') is not None)]
    used = [g for g in groups if g not in listed_apart]
    per_group = {}
    for g in used:
        ref = reference[g]
        per_group[g] = {}
        for col in COLUMNS:
            e = est[set_of[g]][col][g]
            fl = None if e['FL'] is None else e['FL'] - ref['FL']
            fw = None if e['FW'] is None else e['FW'] - ref['FW']
            per_group[g][col] = dict(FL_err=fl, FW_err=fw, passed=passes(fl, fw, ref['FW']))
    matched = [g for g in used if all(per_group[g][c][k] is not None for c in COLUMNS for k in ('FL_err', 'FW_err'))]

    def summary(subset):
        res = {}
        for col in COLUMNS:
            fl = np.array([per_group[g][col]['FL_err'] for g in subset if per_group[g][col]['FL_err'] is not None], float)
            fw = np.array([per_group[g][col]['FW_err'] for g in subset if per_group[g][col]['FW_err'] is not None], float)
            res[col] = dict(n_groups=len(subset), n_passed=int(sum(per_group[g][col]['passed'] for g in subset)),
                            n_with_estimate=int(len(fl)), mean_abs_FL=float(np.abs(fl).mean()) if len(fl) else None, mean_abs_FW=float(np.abs(fw).mean()) if len(fw) else None,
                            mean_FL=float(fl.mean()) if len(fl) else None, mean_FW=float(fw.mean()) if len(fw) else None)
        return res

    total = summary(used)
    matched_summary = summary(matched)
    by_person = {SETS[n]['person']: summary([g for g in used if set_of[g] == n]) for n in SETS}
    def verdicts(tol):
        verdict = {}
        for cand in ('pooled', 'lopo'):
            t, m, p = total[cand], matched_summary[cand], total['plain']
            mp = matched_summary['plain']
            verdict[cand] = dict(pass_count_ok=t['n_passed'] >= p['n_passed'], mean_abs_FL_ok=m['mean_abs_FL'] <= mp['mean_abs_FL'] + tol, mean_abs_FW_ok=m['mean_abs_FW'] <= mp['mean_abs_FW'] + tol,
                                 mean_abs_FL_diff=m['mean_abs_FL'] - mp['mean_abs_FL'], mean_abs_FW_diff=m['mean_abs_FW'] - mp['mean_abs_FW'])
            verdict[cand]['not_worse'] = bool(verdict[cand]['pass_count_ok'] and verdict[cand]['mean_abs_FL_ok'] and verdict[cand]['mean_abs_FW_ok'])
        flags = lambda v: (v['pass_count_ok'], v['mean_abs_FL_ok'], v['mean_abs_FW_ok'], v['not_worse'])
        return verdict, bool(flags(verdict['lopo']) != flags(verdict['pooled']))
    verdict, changes = verdicts(tolerance_mm)
    verdict_strict, changes_strict = verdicts(0.0)                  # the strict reading (no tolerance) is always given beside the one with the tolerance
    return dict(groups_used=used, listed_apart=listed_apart, matched_groups=matched, per_group=per_group, total=total, matched=matched_summary, by_person=by_person,
                verdict=verdict, lopo_changes_verdict=changes, verdict_strict=verdict_strict, lopo_changes_verdict_strict=changes_strict,
                rule=dict(FL_tol_mm=FL_TOL_MM, FW_tol_mm=FW_TOL_MM, FW_tol_fraction=FW_TOL_FRACTION, not_worse_tolerance_mm=tolerance_mm))


def markdown(res):
    f = lambda x: '-' if x is None else f'{x:.2f}'
    L = [f"Groups judged: {len(res['groups_used'])}  (listed apart, no reference: {', '.join(res['listed_apart']) or 'none'}); with a point estimate in all three columns: {len(res['matched_groups'])}", '']
    L += ['| column | groups passed | with estimate | mean abs FL err | mean abs FW err | mean FL err | mean FW err |', '|---|---:|---:|---:|---:|---:|---:|']
    for col in COLUMNS:
        t, m = res['total'][col], res['matched'][col]
        L.append(f"| {col} | {t['n_passed']} / {t['n_groups']} | {t['n_with_estimate']} | {f(m['mean_abs_FL'])} | {f(m['mean_abs_FW'])} | {f(m['mean_FL'])} | {f(m['mean_FW'])} |")
    L += ['', '(means over the groups that have a point estimate in all columns)', '', '| person | column | groups passed | mean abs FL err | mean abs FW err |', '|---|---|---:|---:|---:|']
    for p, s in res['by_person'].items():
        for col in COLUMNS:
            L.append(f"| {p} | {col} | {s[col]['n_passed']} / {s[col]['n_groups']} | {f(s[col]['mean_abs_FL'])} | {f(s[col]['mean_abs_FW'])} |")
    tol = res['rule']['not_worse_tolerance_mm']
    for title, key, ck, t in ((f'tolerance {tol} mm', 'verdict', 'lopo_changes_verdict', tol), ('strict (tolerance 0)', 'verdict_strict', 'lopo_changes_verdict_strict', 0.0)):
        L += ['', f'**{title}**', '', f'| candidate | pass count >= plain | mean abs FL <= plain + {t} (diff) | mean abs FW <= plain + {t} (diff) | not worse |', '|---|---|---|---|---|']
        for c, v in res[key].items():
            L.append(f"| {c} | {v['pass_count_ok']} | {v['mean_abs_FL_ok']} ({v['mean_abs_FL_diff']:+.2f}) | {v['mean_abs_FW_ok']} ({v['mean_abs_FW_diff']:+.2f}) | **{v['not_worse']}** |")
        L += ['', f"Verdict of lopo differs from pooled ({title}): **{res[ck]}**"]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('files')
    p.add_argument('--pooled', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--data', required=True)
    p.add_argument('--bias-dir', required=True)
    p.add_argument('--pooled', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=2)
    p = sub.add_parser('compare')
    p.add_argument('a')
    p.add_argument('b')
    p = sub.add_parser('table')
    p.add_argument('--runs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--md', default=None)
    p = sub.add_parser('judge')
    p.add_argument('--runs', required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--out', default=None)
    p.add_argument('--md', default=None)
    p.add_argument('--tolerance-mm', type=float, default=TOLERANCE_MM)
    a = ap.parse_args()
    if a.cmd == 'files':
        for f in make_files(a.pooled, a.out):
            print(f)
    elif a.cmd == 'run':
        run(a.data, a.bias_dir, a.pooled, a.out, a.workers)
    elif a.cmd == 'compare':
        rows, worst, only = compare(a.a, a.b)
        for r in rows:
            print(r['group'], *(f"{q} {r[q][0]:.4f} {r[q][1]:.4f}" + (' (bounds only)' if r[q][2] or r[q][3] else '') for q in ('FL', 'FW')))
        print(f'largest |difference| over the point estimates: {worst:.6g} mm;', 'groups in one run only: ' + (', '.join(only) or 'none'))
    elif a.cmd == 'table':
        rows = table(a.runs)
        Path(a.out).write_text(json.dumps(rows, indent=1))
        md = table_markdown(rows)
        if a.md:
            Path(a.md).write_text(md)
        print(md)
    else:
        ref = json.loads(Path(a.reference).read_text(encoding='utf-8'))
        res = judge(a.runs, ref, a.tolerance_mm)
        md = markdown(res)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1, default=float))
        if a.md:
            Path(a.md).write_text(md)
        print(md)


if __name__ == '__main__':
    main()
