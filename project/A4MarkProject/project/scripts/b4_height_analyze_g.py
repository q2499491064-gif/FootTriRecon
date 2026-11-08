"""Analysis of the synthetic G tier of the B4 height measurement (`b4_height_synth.py`): errors of E0 (hull), E1 (arc) and E2 (conic) against the truth of the plane,
as a function of the effective depression angle beta of the roof lines, the width error, and how often the hull is below the truth.

Two variants per sample: `b4` = the stations come from the B4 result of the sample (samples whose B4 FL / FW failed are dropped: the heights then do not
test the height method), `oracle` = the stations come from the truth axis / pternion / FL (all samples; separates the height method from the FL / axis error).

    python scripts/b4_height_analyze_g.py --g <dir of samples> [--out report.md] [--max-fl-err 6]
"""
import argparse
import glob
import json

import numpy as np

PLANES = ('IG', 'D', 'BG', 'IG_GB')
BINS = ((0, 15), (15, 25), (25, 35), (35, 90))


def load(g, max_fl_err=6.0, max_fw_err=8.0):
    recs, bad = [], []
    for f in sorted(glob.glob(f'{g}/*.json')):
        r = json.load(open(f))
        if 'error' in r:
            bad.append((f, 'error'))
            continue
        if abs(r['B4']['FL'] - r['truth']['FL']) > max_fl_err or abs(r['B4']['FW'] - r['truth']['FW']) > max_fw_err:
            bad.append((f, 'b4_failed'))
            continue
        recs.append(r)
    return recs, bad


def roof_beta(h):
    """Largest effective depression angle of the two roof lines of a plane record (None when there is no pair)."""
    rv, bd = h.get('roof_views'), h.get('beta_deg')
    if not rv or not bd:
        return None
    b = [bd.get(str(v), bd.get(v)) for v in (rv['left'], rv['right']) if v is not None and v >= 0]
    b = [x for x in b if x is not None and np.isfinite(x)]
    return max(b) if b else None


def rows(recs, key='heights'):
    out = []
    for r in recs:
        for n in PLANES:
            h = r.get(key, {}).get(n)
            t = r['truth']['planes'][n]
            if not h or 'H_hull' not in h:
                continue
            e = dict(sid=r['sid'], k=r['k'], plane=n, beta=roof_beta(h), truth=t['H'], W_true=t['W'], R_true=t['R_top'],
                     hull=h['H_hull'] - t['H'], E1=(h['E1']['H'] - t['H']) if h.get('E1') else np.nan,
                     E2=(h['E2']['H'] - t['H']) if h.get('E2') and 'H' in h['E2'] else np.nan,
                     W=(h.get('W', np.nan) - t['W']), W_hull=(h.get('W_hull', np.nan) - t['W']), flags=h['flags'],
                     steep='height_steep_view' in h['flags'], single='height_single_side' in h['flags'])
            out.append(e)
    return out


def stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return 'n=%d' % len(x)
    return f'n={len(x)} bias {x.mean():+.2f} sd {x.std(ddof=1):.2f} med|e| {np.median(np.abs(x)):.2f} p95|e| {np.quantile(np.abs(x), .95):.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--max-fl-err', type=float, default=6.0)
    a = ap.parse_args()
    recs, bad = load(a.g, a.max_fl_err)
    allrecs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.g}/*.json'))]
    allrecs = [r for r in allrecs if 'error' not in r]
    L = [f'samples: {len(allrecs)} total; b4 variant: {len(recs)} usable, {len(bad)} dropped (B4 FL error > {a.max_fl_err} mm or FW error > 8 mm or error)', '']
    for label, rr, key in (('b4 stations (gated)', recs, 'heights'), ('oracle stations (truth axis / pternion / FL, all samples)', allrecs, 'heights_oracle')):
        L.extend(report(rows(rr, key), label))
    txt = '\n'.join(L)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)


def report(R, label):
    L = [f'#### {label}', '']
    for n in PLANES:
        Rn = [e for e in R if e['plane'] == n]
        L.append(f'== {n}')
        for m in ('hull', 'E1', 'E2', 'W', 'W_hull'):
            L.append(f'  {m:6s} {stats([e[m] for e in Rn])}')
        L.append(f'  hull below truth: {sum(1 for e in Rn if e["hull"] < 0)} / {len(Rn)}')
        for lo, hi in BINS:
            sel = [e for e in Rn if e['beta'] is not None and lo <= e['beta'] < hi]
            L.append(f'    beta {lo:2d}-{hi:2d}: hull {stats([e["hull"] for e in sel])} | E1 {stats([e["E1"] for e in sel])} | E2 {stats([e["E2"] for e in sel])}')
        L.append('')
    return L


if __name__ == '__main__':
    main()
