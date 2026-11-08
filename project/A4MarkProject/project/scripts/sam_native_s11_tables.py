"""S1.1: the SAM native / crop evaluations (`sam_native_eval.py`, `sam_native_ends.py`) minus the control floor (`derived/sam_native/control_*`: the base masks linearly resampled into the new frame, no new edge
information).  CPU.

Reads `eval_<folder>.json` (and `ends_<c5 folder>.json`) of a run directory and the two control `eval.json`; writes `s11_tables.json` and `s11_tables.md`.
  rigid  per usable view, real - control of the edge offset delta (mm per side, negative = mask thin) for the mask brought back into the 480 x 640 frame (new480) and in its own frame (hi), all edges and the
         left-right / top-bottom edges separately, paired over the views with the 95 % t interval; also the change against the base masks.
  c5     per group, B4 FL / FW change against the base masks (real, control, real - control); the groups that move by more than 2 mm; the within-foot SD (df-weighted, 11 groups) with all groups and without the groups
         that moved.
  ends   displacement of the mask edge at the heel end, the toe end and the sides (+ = new mask larger), with and without the views whose mean displacement exceeds 3 mm (changed segmentations); the control is 0
         (its new480 masks are the base masks).

    python scripts/sam_native_s11_tables.py --run <dir with eval_*.json, ends_*.json> --control <derived/sam_native> --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c5_b4_fl_variance import sd_ci, within  # noqa: E402

MOVED_MM = 2.0
RIGID = ['rigid_native', 'rigid_native_crop']
C5 = ['c5_native', 'c5_native_crop']


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, s = float(x.mean()), float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * s / np.sqrt(n))
    return dict(n=n, mean=m, sd=s, ci95=[m - h, m + h])


def rigid_block(ev, ctl):
    rows, crows = ev['rows'], ctl['rows']
    keys = [k for k in rows if k not in set(ev['summary']['failures']) and k in crows]
    out = dict(n_views=len(keys), area_edge_shift_new480_mean=ev['summary']['edge_shift_new480']['mean'], area_edge_shift_new480_sd=ev['summary']['edge_shift_new480']['sd'])
    for var in ('new480', 'hi'):
        blk = {}
        for what in ('delta_mm', 'lr', 'tb'):
            def col(r, v):
                return np.array([r[k][v][what] for k in keys], float)
            real, ctrl, base = col(rows, var), col(crows, var), col(rows, 'base')
            ok = np.isfinite(real) & np.isfinite(ctrl) & np.isfinite(base)
            blk[what] = dict(n=int(ok.sum()), base=float(base[ok].mean()), real=float(real[ok].mean()), control=float(ctrl[ok].mean()), real_minus_control=tci(real[ok] - ctrl[ok]),
                             real_minus_base=tci(real[ok] - base[ok]))
        out[var] = blk
    return out


def c5_block(ev, ctl):
    runs, cruns = ev['res']['runs'], ctl['res']['runs']
    out = {}
    for q in ('FL', 'FW'):
        groups = ev['summary'][q]['groups']
        per = {g: {v: runs[g][v][q] - runs[g]['base'][q] for v in ('new480', 'hi')} for g in groups}
        for g in groups:
            per[g].update({'c_' + v: cruns[g][v][q] - cruns[g]['base'][q] for v in ('new480', 'hi')})
            per[g].update({'net_' + v: per[g][v] - per[g]['c_' + v] for v in ('new480', 'hi')})
        blk = dict(per_group=per, sd={}, moved={})
        for v in ('base', 'new480', 'hi'):
            sd, df, _ = within(groups, lambda g, v=v: runs[g][v][q])
            lo, hi = sd_ci(sd, df)
            blk['sd'][v] = dict(sd=sd, df=df, ci95=[lo, hi])
            csd, cdf, _ = within(groups, lambda g, v=v: cruns[g][v][q])
            blk['sd'][v]['control_sd'] = csd
        for v in ('new480', 'hi'):
            moved = [g for g in groups if abs(per[g]['net_' + v]) > MOVED_MM]
            blk['moved'][v] = moved
            keep = [g for g in groups if g not in moved]
            sd, df, _ = within(keep, lambda g, v=v: runs[g][v][q])
            sdb, dfb, _ = within(keep, lambda g: runs[g]['base'][q])
            blk['sd'][v]['without_moved'] = dict(n_groups=len(keep), sd=sd, df=df, base_sd_same_groups=sdb, ratio=sd / sdb if sdb else None)
        net = {v: np.array([per[g]['net_' + v] for g in groups]) for v in ('new480', 'hi')}
        blk['net_change'] = {v: dict(mean=float(a.mean()), median=float(np.median(a)), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max())) for v, a in net.items()}
        out[q] = blk
    return out


def md_rigid(name, r):
    L = [f'**{name}** ({r["n_views"]} usable views; area-method edge shift of new480 against base {r["area_edge_shift_new480_mean"]:+.2f} mm, SD {r["area_edge_shift_new480_sd"]:.2f})', '',
         '| mask | edges | base | real | control | real - control (95 %) | real - base (95 %) |', '|---|---|---|---|---|---|---|']
    for var, vn in (('new480', 'brought back to 480 x 640'), ('hi', 'own frame')):
        for what, wn in (('delta_mm', 'all'), ('lr', 'left-right'), ('tb', 'top-bottom')):
            b = r[var][what]
            a, c = b['real_minus_control'], b['real_minus_base']
            L.append(f"| {vn} | {wn} | {b['base']:+.2f} | {b['real']:+.2f} | {b['control']:+.2f} | {a['mean']:+.2f} ({a['ci95'][0]:+.2f}..{a['ci95'][1]:+.2f}) | {c['mean']:+.2f} ({c['ci95'][0]:+.2f}..{c['ci95'][1]:+.2f}) |")
    return L + ['']


def md_c5(name, r):
    L = [f'**{name}**', '']
    for q in ('FL', 'FW'):
        b = r[q]
        L += [f'{q}: change of the B4 point estimate against the base masks, real - control (mm), 11 groups: ' + ', '.join(f"{v} mean {b['net_change'][v]['mean']:+.2f}, median {b['net_change'][v]['median']:+.2f}, range {b['net_change'][v]['min']:+.2f}..{b['net_change'][v]['max']:+.2f}" for v in ('new480', 'hi')) + '.', '',
              '| masks | within-foot SD (95 %), df | control SD | groups moving by more than 2 mm (net) | SD without them (same groups in base) |', '|---|---|---|---|---|']
        for v in ('base', 'new480', 'hi'):
            s = b['sd'][v]
            wm = b['sd'][v].get('without_moved')
            L.append(f"| {v} | {s['sd']:.2f} ({s['ci95'][0]:.2f}..{s['ci95'][1]:.2f}), {s['df']} | {s['control_sd']:.2f} | " + (f"{', '.join(b['moved'][v]) or 'none'} | {wm['sd']:.2f} ({wm['base_sd_same_groups']:.2f}), {wm['n_groups']} groups |" if wm else '- | - |'))
        L.append('')
    return L


def md_ends(name, e):
    s = e['summary']
    L = [f'**{name}**: axis within 30 deg of the long image side in {s["axis_angle_to_long_side_deg"]["within_30"]} of {s["axis_angle_to_long_side_deg"]["n"]} views (median {s["axis_angle_to_long_side_deg"]["median"]:.1f} deg).  Displacement of the mask edge, + = new mask larger (control: 0):', '',
         '| edge | views | mean (all) | median | SD (all) | views > 3 mm | mean without them | SD without | abs median without |', '|---|---|---|---|---|---|---|---|---|']
    for k, kn in (('heel', 'heel end'), ('toe', 'toe end'), ('side', 'sides')):
        v = s[k]
        w = v['without_outliers']
        L.append(f"| {kn} | {v['n_views']} | {v['mean_all']:+.2f} | {v['median']:+.2f} | {v['sd_all']:.2f} | " + (', '.join(f"{o['view'].split('/', 1)[1]} ({o['mean_mm']:+.1f})" for o in v['outliers']) or 'none') +
                 f" | {w['mean']:+.2f} (n {w['n_views']}) | {w['sd']:.2f} | {w['abs_median']:.2f} |")
    return L + ['']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--control', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run, ctl, out = Path(a.run), Path(a.control), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(rigid={}, c5={}, ends={})
    L = ['# S1.1: SAM native / crop masks minus the control floor', '']
    cr = json.loads((ctl / 'control_rigid/eval.json').read_text())
    cc = json.loads((ctl / 'control_c5/eval.json').read_text())
    L += ['## Rigid objects', '']
    for n in RIGID:
        res['rigid'][n] = rigid_block(json.loads((run / f'eval_{n}.json').read_text()), cr)
        L += md_rigid(n, res['rigid'][n])
    L += ['## C5', '']
    for n in C5:
        res['c5'][n] = c5_block(json.loads((run / f'eval_{n}.json').read_text()), cc)
        L += md_c5(n, res['c5'][n])
    L += ['## Ends and sides (C5)', '']
    for n in C5:
        e = json.loads((run / f'ends_{n}.json').read_text())
        res['ends'][n] = e['summary']
        L += md_ends(n, e)
    (out / 's11_tables.json').write_text(json.dumps(res, indent=1))
    (out / 's11_tables.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
