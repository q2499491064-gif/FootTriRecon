"""Pre-set rules of plan A (decision thread 2026-10-22): weight chosen on Foot3D only, adoption judged on P01 + P02 (post hoc).

    python scripts/prior_a/judge.py next   --base <f3d base.json> --tried b0.1=<f3d b0.1.json>
    python scripts/prior_a/judge.py select --base <f3d base.json> --tried b0.1=<json> b0.3=<json> --e1 <e1_results.json> --base-tier recommended --out <selection.json>
    python scripts/prior_a/judge.py decide --base <p base.json> --cand <p cand.json> --sizes <sizes.json> --selection <selection.json> --out <decision.json>
    python scripts/prior_a/judge.py c5     --decision <decision.json> --sd <c5_sd.json> --out <final.json>

The .json shape files come from `shape_eval.py`; `e1_results.json` from `run_mvp_e1_eval.py --tiers <base> prior_a_b<beta> ...`.

Weight (balance beta, Foot3D Multiview, 13 cases without 0042; never P01/P02):
  1. run beta 0.1; if its median s2m_mean is below the baseline's, run 0.3, otherwise 0.03 (`next` prints which);
  2. beta* = the tried value with the smallest median s2m_mean (a failed case counts as infinitely bad; within 0.02 mm the smaller beta);
  3. guard of every tried value: mean unaligned Chamfer (p2s, E1 protocol) at most 0.3 mm above the baseline, FL and FW RMSE against the scan at most
     1 mm above the baseline (5.1); a beta* that fails its guard gives way to the other tried value if that passes; none passes: plan A stops.
Adoption (P01 + P02 same-station scan-photo pairs, the tier chosen by V0-V3 as the baseline, beta* fixed):
  S1  median over the pairs of s2m_mean lower than the baseline's (aligned scan-to-mesh distance improves);
  S2  median toe-region distance (`toe_all`, u >= 0.8) not above the baseline's + TOE_TOL;
  S3  FL, FW (5.1): pairs passing the bottom line (FW <= 2 mm and <= 2 %, FL <= 5 mm) not fewer; mean |FL| and mean |FW| error not above
      the baseline's + SIZE_TOL;
  S4  the Foot3D guard of beta* passed.
All four hold: go on to C5 (decision thread 2026-10-22: last, and only then):
  S5  C5 same-foot within-group SD of FL and FW with beta* at most 1.1 times the baseline tier's (`c5` command).
S1-S5 all hold: adopted as the v2 shape candidate (post hoc, development set). Any earlier rule failing: stop, C5 is not run.
TOE_TOL and SIZE_TOL (0.1 mm, the numeric reading of "not worse") were confirmed by the decision thread on 2026-10-22 before any run.
"""
import argparse
import json

import numpy as np

FIRST, UP, DOWN = 0.1, 0.3, 0.03
TIE_MM = 0.02
CHAMFER_GUARD_MM = 0.3
RMSE_GUARD_MM = 1.0
TOE_TOL = 0.1
SIZE_TOL = 0.1
FOOT3D_CASES = [f'{i:04d}' for i in range(35, 49) if i != 42]


def load_shape(path):
    return {r['pair']: r for r in json.load(open(path, encoding='utf-8'))['rows']}


def med(rows, keys, get):
    vals = [get(rows[k]) if k in rows and rows[k].get('ok') else np.inf for k in keys]
    return float(np.median(vals)), int(np.sum(np.isinf(vals)))


def s2m(r):
    return r['s2m_mean']


def toe(r):
    return r['regions'].get('toe_all', {}).get('absd', np.inf)


def tried_arg(items):
    out = {}
    for t in items:
        name, path = t.split('=', 1)
        out[float(name.lstrip('b'))] = path
    return out


def cmd_next(a):
    base = load_shape(a.base)
    tried = tried_arg(a.tried)
    if FIRST not in tried:
        print(FIRST)
        return
    m0, _ = med(base, FOOT3D_CASES, s2m)
    m1, _ = med(load_shape(tried[FIRST]), FOOT3D_CASES, s2m)
    print(UP if m1 < m0 else DOWN)


def e1_guard(e1, base_tier, tier):
    rows = e1['rows']
    keys = [c for c in FOOT3D_CASES if c in rows]
    def p2s(c, t):
        rec = rows[c].get('B_' + t) or {}
        ch = rec.get('chamfer')
        return None if not ch else ch['p2s']['mean']
    def rmse(t, k):
        e = []
        for c in keys:
            s = (rows[c].get('B_' + t) or {}).get('sizes')
            e.append(np.inf if not s or s.get(k) is None else s[k] - rows[c]['GT'][k])
        return float(np.sqrt(np.mean(np.square(e))))
    pb = [p2s(c, base_tier) for c in keys]
    pc = [p2s(c, tier) for c in keys]
    if any(x is None for x in pc):
        dch = np.inf
    else:
        dch = float(np.mean(pc) - np.mean([x for x in pb if x is not None]))
    out = dict(chamfer_increase=dch, **{f'{k}_rmse_increase': rmse(tier, k) - rmse(base_tier, k) for k in ('FL', 'FW')})
    out['passed'] = bool(dch <= CHAMFER_GUARD_MM and out['FL_rmse_increase'] <= RMSE_GUARD_MM and out['FW_rmse_increase'] <= RMSE_GUARD_MM)
    return out


def cmd_select(a):
    base = load_shape(a.base)
    tried = tried_arg(a.tried)
    e1 = json.load(open(a.e1, encoding='utf-8'))
    m0, f0 = med(base, FOOT3D_CASES, s2m)
    table = {}
    for beta, path in sorted(tried.items()):
        m, f = med(load_shape(path), FOOT3D_CASES, s2m)
        table[beta] = dict(median_s2m=m, failed=f, guard=e1_guard(e1, a.base_tier, f'prior_a_b{beta:g}'))
    order = sorted(table, key=lambda b: (table[b]['median_s2m'], b))
    best = order[0]
    for b in order[1:]:                                       # ties within TIE_MM go to the smaller beta
        if b < best and table[b]['median_s2m'] - table[best]['median_s2m'] <= TIE_MM:
            best = b
    chosen = best if table[best]['guard']['passed'] else next((b for b in order if b != best and table[b]['guard']['passed']), None)
    res = dict(baseline=dict(tier=a.base_tier, median_s2m=m0, failed=f0), tried=table, beta_star=chosen, guard_passed=chosen is not None,
               rule=__doc__.split('Adoption')[0].strip())
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != 'rule'}, indent=1))


def bottom_line(e):
    return abs(e['FW']) <= 2.0 and abs(e['FW']) <= 0.02 * e['FW_true'] and abs(e['FL']) <= 5.0 if e else False


def cmd_decide(a):
    base, cand = load_shape(a.base), load_shape(a.cand)
    sel = json.load(open(a.selection, encoding='utf-8'))
    pairs = sorted(set(base) | set(cand))
    mb, fb = med(base, pairs, s2m)
    mc, fc = med(cand, pairs, s2m)
    tb, _ = med(base, pairs, toe)
    tc, _ = med(cand, pairs, toe)
    sizes = {r['pair']: r for r in json.load(open(a.sizes, encoding='utf-8'))}
    def errs(which):
        out = {}
        for p in pairs:
            r = sizes.get(p, {})
            s = r.get(which)
            out[p] = None if not s else dict(FL=s['FL'] - r['FL_true'], FW=s['FW'] - r['FW_true'], FW_true=r['FW_true'])
        return out
    eb, ec = errs('base'), errs('cand')
    npass = lambda E: int(sum(bottom_line(E[p]) for p in pairs))
    mae = lambda E, k: float(np.mean([abs(E[p][k]) if E[p] else np.inf for p in pairs]))
    S = dict(
        S1=dict(passed=mc < mb, base=mb, cand=mc, failed_base=fb, failed_cand=fc,
                improved_pairs=int(sum(1 for p in pairs if p in base and p in cand and base[p].get('ok') and cand[p].get('ok') and s2m(cand[p]) < s2m(base[p])))),
        S2=dict(passed=tc <= tb + TOE_TOL, base=tb, cand=tc, tol=TOE_TOL),
        S3=dict(passed=npass(ec) >= npass(eb) and all(mae(ec, k) <= mae(eb, k) + SIZE_TOL for k in ('FL', 'FW')),
                pass_base=npass(eb), pass_cand=npass(ec), **{f'mae_{k}_{w}': mae(E, k) for k in ('FL', 'FW') for w, E in (('base', eb), ('cand', ec))}, tol=SIZE_TOL),
        S4=dict(passed=bool(sel.get('guard_passed')), beta_star=sel.get('beta_star')))
    ok = all(v['passed'] for v in S.values())
    res = dict(pairs=pairs, criteria=S, run_c5=ok, adopted=False if not ok else None,
               note='S1-S4 hold: run C5 next (judge.py c5)' if ok else 'a rule failed: plan A stops, C5 is not run',
               label='post hoc, development set (P01 + P02)')
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


C5_SD_RATIO = 1.1


def cmd_c5(a):
    """c5_sd.json: {"base": {"FL": sd, "FW": sd}, "cand": {"FL": sd, "FW": sd}} (C5 same-foot within-group SD in mm, baseline tier and beta*)."""
    dec = json.load(open(a.decision, encoding='utf-8'))
    if not dec.get('run_c5'):
        raise SystemExit('S1-S4 did not all hold: C5 is not run (decision thread rule)')
    sd = json.load(open(a.sd, encoding='utf-8'))
    ratio = {k: sd['cand'][k] / sd['base'][k] for k in ('FL', 'FW')}
    dec['criteria']['S5'] = dict(passed=all(r <= C5_SD_RATIO for r in ratio.values()), ratio=ratio, limit=C5_SD_RATIO, **sd)
    dec['adopted'] = dec['criteria']['S5']['passed']
    dec['note'] = 'adopted as the v2 shape candidate' if dec['adopted'] else 'C5 SD above 1.1 x: not adopted'
    json.dump(dec, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(dec['criteria']['S5'], indent=1), dec['note'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('next')
    n.add_argument('--base', required=True)
    n.add_argument('--tried', nargs='*', default=[])
    s = sub.add_parser('select')
    s.add_argument('--base', required=True)
    s.add_argument('--tried', nargs='+', required=True)
    s.add_argument('--e1', required=True)
    s.add_argument('--base-tier', default='recommended')
    s.add_argument('--out', required=True)
    d = sub.add_parser('decide')
    d.add_argument('--base', required=True)
    d.add_argument('--cand', required=True)
    d.add_argument('--sizes', required=True)
    d.add_argument('--selection', required=True)
    d.add_argument('--out', required=True)
    c = sub.add_parser('c5')
    c.add_argument('--decision', required=True)
    c.add_argument('--sd', required=True)
    c.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    dict(next=cmd_next, select=cmd_select, decide=cmd_decide, c5=cmd_c5)[a.cmd](a)


if __name__ == '__main__':
    main()
