"""The two guard readings of plan 5.1 for a candidate set of masks (here: A2 "ends only", 60 mm tier): the same-foot SD of C5 and the Foot3D RMSE.  Point estimates and MC sd of B4 runs only; no scan value.

    python scripts/a2_ends_guard.py c5 --base <dir> --cand <dir> --out <json> [--md <md>]
    python scripts/a2_ends_guard.py foot3d --base <dir> --cand label=<dir> [label=<dir> ...] --out <json> [--md <md>]

`c5`: folders of the per-group records of `b4_run_c5.py` (`<person>__<foot>__<group>.json`).  Over the groups that have a point estimate (not bounds only) in both runs: displacement of FL, FW against the base run (mean, SE,
min..max), the within-foot SD (pooled over the feet of C5, as `sd_remap_c5_compare.py`) of both runs and their ratio against `SD_RATIO_LIMIT` (the candidate may not exceed 1.1 times the base), the mean MC sd, the flag sets that differ.
`foot3d`: folders of the per-case records of `b4_eval_foot3d.py --kinds sam` (`<case>_sam.json`, with the scan truth of the dataset in `truth`).  Over the cases that have a point estimate in all runs: bias, mean abs error and
RMSE of FL and FW against the truth, the RMSE change of every candidate against the base against `RMSE_GUARD_MM` (a candidate whose RMSE is more than 1 mm worse is blocked), the number of cases with both errors <= 2 mm,
the displacement against the base, the 95 % interval of the RMSE change (bootstrap by case, `N_BOOT` draws, seed `SEED`) and the share of draws beyond the guard, the error of every case.  The thresholds are the numbers of plan 5.1 as given to the cloud thread; the verdict flags only compare the numbers with them.
`foot3d --ref-views <ref_split_views.json>` adds a second reading next to the guard, never instead of it: the FL error against the scan length plus the toe gap of the dataset (the photographs show the toe 2.7 mm outside the
scan outline, `foot3d_ref_split.py`): per case (case mean of the photo toe position) and the mean of the 14 cases, bias / MAE / RMSE and the RMSE change against the base.  The verdict flags stay those of the plain error.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SD_RATIO_LIMIT = 1.1
RMSE_GUARD_MM = 1.0
BOTH_WITHIN_MM = 2.0
N_BOOT = 10000
SEED = 0
QUANTITIES = ('FL', 'FW')


def load(folder, pattern='*.json'):
    out = {}
    for f in sorted(Path(folder).glob(pattern)):
        if f.name == 'direct_measurements.json':
            continue
        d = json.loads(f.read_text())
        out[d.get('group') or d['sid']] = d
    return out


def estimate(rec, q):
    """raw point estimate, or None when the quantity is bounds only"""
    r = rec['direct'][q]
    return None if r.get('bounds_only') else float(r['raw_estimate'])


def pooled_sd(values, foot_of):
    """(SD, dof, {foot: (n, SD)}) of the values around the mean of their foot"""
    ss, dof, per = 0.0, 0, {}
    for foot in sorted(set(foot_of.values())):
        x = np.array([values[g] for g in values if foot_of[g] == foot])
        if len(x) > 1:
            s = float(((x - x.mean()) ** 2).sum())
            ss += s
            dof += len(x) - 1
            per[foot] = (int(len(x)), float(np.sqrt(s / (len(x) - 1))))
    return (float(np.sqrt(ss / dof)) if dof else float('nan')), dof, per


def c5_compare(base, cand):
    """base, cand: {group: record}.  Groups with a point estimate in both runs for FL and FW."""
    groups = sorted(set(base) & set(cand))
    usable = [g for g in groups if all(estimate(m[g], q) is not None for m in (base, cand) for q in QUANTITIES)]
    foot_of = {g: '/'.join(g.split('/')[:2]) for g in usable}
    rec = dict(groups=usable, excluded=[g for g in groups if g not in usable], sd_ratio_limit=SD_RATIO_LIMIT)
    for q in QUANTITIES:
        b = {g: estimate(base[g], q) for g in usable}
        c = {g: estimate(cand[g], q) for g in usable}
        d = np.array([c[g] - b[g] for g in usable])
        sd_b, dof, per_b = pooled_sd(b, foot_of)
        sd_c, _, per_c = pooled_sd(c, foot_of)
        rec[q] = dict(shift_mean=float(d.mean()), shift_se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'), shift_min=float(d.min()), shift_max=float(d.max()),
                      within_foot_sd_base=sd_b, within_foot_sd_cand=sd_c, within_foot_dof=dof, sd_ratio=sd_c / sd_b if sd_b > 0 else float('nan'), sd_ok=bool(sd_c <= SD_RATIO_LIMIT * sd_b),
                      per_foot={f: dict(n=per_b[f][0], sd_base=per_b[f][1], sd_cand=per_c[f][1]) for f in per_b},
                      sigma_mc_base=float(np.mean([base[g]['direct'][q]['sigma_mc'] for g in usable])), sigma_mc_cand=float(np.mean([cand[g]['direct'][q]['sigma_mc'] for g in usable])))
    rec['flags_changed'] = {g: dict(base=sorted(base[g]['direct']['qc']['flags']), cand=sorted(cand[g]['direct']['qc']['flags'])) for g in usable
                            if sorted(base[g]['direct']['qc']['flags']) != sorted(cand[g]['direct']['qc']['flags'])}
    return rec


def errors(run, cases, q):
    return np.array([estimate(run[s], q) - run[s]['truth'][q] for s in cases])


def ref_gap_reading(runs, usable, toe_gap):
    """FL error against FL_truth + gap (gap per case, or the mean of all cases of `toe_gap`) for every run; the second reading next to the guard"""
    mean_gap = float(np.mean(list(toe_gap.values())))
    out = {}
    for mode, gap in (('case_gap', {s: toe_gap[s] for s in usable}), ('mean_gap', {s: mean_gap for s in usable})):
        rows = {}
        for label, run in runs.items():
            e = np.array([estimate(run[s], 'FL') - run[s]['truth']['FL'] - gap[s] for s in usable])
            rows[label] = dict(bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), sd=float(e.std(ddof=1)), n_within=int(np.sum(np.abs(e) <= BOTH_WITHIN_MM)))
        for label in rows:
            if label != 'base':
                rows[label]['rmse_change'] = rows[label]['rmse'] - rows['base']['rmse']
        out[mode] = dict(gap_mean_of_used_cases=float(np.mean([gap[s] for s in usable])), runs=rows)
    out['toe_gap_mean_all_cases'] = mean_gap
    out['toe_gap_case'] = {s: float(toe_gap[s]) for s in usable}
    return out


def foot3d_compare(base, cands, toe_gap=None):
    """base: {case: record}; cands: {label: {case: record}}.  Cases with a point estimate in every run for FL and FW.  toe_gap {case: mm}: add the reading against the length reference plus the toe gap."""
    runs = {'base': base, **cands}
    cases = sorted(set.intersection(*(set(r) for r in runs.values())))
    usable = [s for s in cases if all(estimate(r[s], q) is not None for r in runs.values() for q in QUANTITIES)]
    rec = dict(cases=usable, excluded=[s for s in cases if s not in usable], rmse_guard_mm=RMSE_GUARD_MM, n_boot=N_BOOT, seed=SEED, runs={})
    draw = np.random.default_rng(SEED).integers(0, len(usable), (N_BOOT, len(usable)))
    base_err = {q: errors(base, usable, q) for q in QUANTITIES}
    for label, run in runs.items():
        e = {q: errors(run, usable, q) for q in QUANTITIES}
        m = {q: dict(bias=float(e[q].mean()), mae=float(np.abs(e[q]).mean()), rmse=float(np.sqrt((e[q] ** 2).mean())), sd=float(e[q].std(ddof=1))) for q in QUANTITIES}
        m['n_both_within'] = int(np.sum((np.abs(e['FL']) <= BOTH_WITHIN_MM) & (np.abs(e['FW']) <= BOTH_WITHIN_MM)))
        m['errors'] = {q: {s: float(x) for s, x in zip(usable, e[q])} for q in QUANTITIES}
        if label != 'base':
            for q in QUANTITIES:
                d = np.array([estimate(run[s], q) - estimate(base[s], q) for s in usable])
                m[q].update(shift_mean=float(d.mean()), shift_min=float(d.min()), shift_max=float(d.max()), rmse_change=m[q]['rmse'] - rec['runs']['base'][q]['rmse'], blocked=bool(m[q]['rmse'] - rec['runs']['base'][q]['rmse'] > RMSE_GUARD_MM))
                ch = np.sqrt((e[q][draw] ** 2).mean(1)) - np.sqrt((base_err[q][draw] ** 2).mean(1))
                m[q].update(rmse_change_ci95=[float(np.percentile(ch, 2.5)), float(np.percentile(ch, 97.5))], share_boot_change_beyond_guard=float((ch > RMSE_GUARD_MM).mean()))
            m['flags_changed'] = {s: dict(base=sorted(base[s]['direct']['qc']['flags']), cand=sorted(run[s]['direct']['qc']['flags'])) for s in usable
                                  if sorted(base[s]['direct']['qc']['flags']) != sorted(run[s]['direct']['qc']['flags'])}
        rec['runs'][label] = m
    if toe_gap is not None:
        rec['reference_gap_reading'] = ref_gap_reading(runs, usable, toe_gap)
    return rec


def markdown_c5(rec):
    L = [f"C5, {len(rec['groups'])} groups with a point estimate in both runs" + (f" (out: {', '.join(rec['excluded'])})" if rec['excluded'] else '') + '.  mm.', '',
         '| quantity | shift of the candidate against the base, mean (SE), min..max | within-foot SD base | candidate | ratio | <= %.1f | MC sd base | candidate |' % rec['sd_ratio_limit'], '|---|---|---:|---:|---:|---|---:|---:|']
    for q in QUANTITIES:
        r = rec[q]
        L.append(f"| {q} | {r['shift_mean']:+.2f} ({r['shift_se']:.2f}), {r['shift_min']:+.2f}..{r['shift_max']:+.2f} | {r['within_foot_sd_base']:.3f} | {r['within_foot_sd_cand']:.3f} | {r['sd_ratio']:.3f} | {'yes' if r['sd_ok'] else 'NO'} | {r['sigma_mc_base']:.3f} | {r['sigma_mc_cand']:.3f} |")
    L += ['', f"Within-foot SD pooled over the feet with more than one group ({rec['FL']['within_foot_dof']} degrees of freedom).  Flag sets that differ: " + (json.dumps(rec['flags_changed'], ensure_ascii=False) if rec['flags_changed'] else 'none')]
    return '\n'.join(L) + '\n'


def markdown_foot3d(rec):
    L = [f"Foot3D, {len(rec['cases'])} cases with a point estimate in every run" + (f" (out: {', '.join(rec['excluded'])})" if rec['excluded'] else '') + ".  Error = estimate - truth of the dataset scan, mm.", '',
         '| run | FL bias | FL MAE | FL RMSE | RMSE change (95%% CI by case) | blocked (> %.1f mm) | FW bias | FW MAE | FW RMSE | RMSE change (95%% CI by case) | blocked | both errors <= 2 mm | displacement FL mean (min..max) | FW |' % rec['rmse_guard_mm'], '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|---|']
    for label, m in rec['runs'].items():
        fl, fw = m['FL'], m['FW']
        ch = lambda x: f"{x['rmse_change']:+.2f} ({x['rmse_change_ci95'][0]:+.2f}..{x['rmse_change_ci95'][1]:+.2f}; {100 * x['share_boot_change_beyond_guard']:.0f} % of draws > {rec['rmse_guard_mm']:.1f})" if 'rmse_change' in x else '-'
        bl = lambda x: ('YES' if x['blocked'] else 'no') if 'blocked' in x else '-'
        dis = lambda x: f"{x['shift_mean']:+.2f} ({x['shift_min']:+.2f}..{x['shift_max']:+.2f})" if 'shift_mean' in x else '-'
        L.append(f"| {label} | {fl['bias']:+.2f} | {fl['mae']:.2f} | {fl['rmse']:.2f} | {ch(fl)} | {bl(fl)} | {fw['bias']:+.2f} | {fw['mae']:.2f} | {fw['rmse']:.2f} | {ch(fw)} | {bl(fw)} | {m['n_both_within']}/{len(rec['cases'])} | {dis(fl)} | {dis(fw)} |")
    if 'reference_gap_reading' in rec:
        g = rec['reference_gap_reading']
        L += ['', f"FL against the scan length plus the toe gap of the dataset photographs (second reading, not the guard; mean gap of the 14 cases {g['toe_gap_mean_all_cases']:+.2f} mm):", '',
              '| reference | run | FL bias | FL MAE | FL RMSE | RMSE change | FL errors <= 2 mm |', '|---|---|---:|---:|---:|---:|---:|']
        for mode, name in (('case_gap', 'scan + gap of the case'), ('mean_gap', 'scan + mean gap')):
            for label, m in g[mode]['runs'].items():
                L.append(f"| {name} | {label} | {m['bias']:+.2f} | {m['mae']:.2f} | {m['rmse']:.2f} | {('%+.2f' % m['rmse_change']) if 'rmse_change' in m else '-'} | {m['n_within']}/{len(rec['cases'])} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('c5')
    c.add_argument('--base', required=True)
    c.add_argument('--cand', required=True)
    f = sub.add_parser('foot3d')
    f.add_argument('--base', required=True)
    f.add_argument('--cand', nargs='+', required=True, help='label=<dir>')
    f.add_argument('--ref-views', type=Path, default=None, help='ref_split_views.json of foot3d_ref_split.py: add the FL reading against the scan length plus the toe gap (second reading, not the guard)')
    for p in (c, f):
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--md', type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == 'c5':
        rec = c5_compare(load(a.base), load(a.cand))
        md = markdown_c5(rec)
    else:
        gap = None
        if a.ref_views:
            from foot3d_ref_split import case_means
            gap = case_means(json.loads(a.ref_views.read_text()), 'photo', 'toe')
        rec = foot3d_compare(load(a.base, '*_sam.json'), {x.split('=', 1)[0]: load(x.split('=', 1)[1], '*_sam.json') for x in a.cand}, gap)
        md = markdown_foot3d(rec)
    a.out.write_text(json.dumps(rec, indent=1))
    if a.md:
        a.md.write_text(md)
    print(md)


if __name__ == '__main__':
    main()
