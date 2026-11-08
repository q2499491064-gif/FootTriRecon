"""The photo-side census of the toe-tip contact band (analysis plan "A2 两端延伸到趾尖贴地带", 2.1) and the per-view table of an A2-TC run, from the `toe_band.json` of `a2_feet_masks.py --toe-contact`.

Per group and view: the band samples (conditions 1-3, no black square), their profile classes (single transition / double transition: n0 and n1 >= 1.0 mm apart / dark edge: the outside is darker than the inside but
still skin-like in chroma), the share of nail-edge candidates, and - when the run has them - the shifts of tc and n0 against M2, the double-and-captured share, the flags.  Pooled over the views of one kind
(top / medial / lateral): the sample-weighted class shares, the share of views with more than half of the band samples double or dark edge (prediction 1 of the analysis plan), the share with a nail-edge majority
(the reading of section 5: "普查以甲缘候选为主" means the main mechanism is not the shadow).  Photo side only; no scan; not a criterion.

    python scripts/a2_toe_census.py label=<toe_band.json> [label=<toe_band.json> ...] [--exclude label=<key substring>,<key substring>] --out <dir>

`--exclude` adds, next to the pooled table of `label`, a second pooled table `label (excluded ...)` without the views whose key contains one of the substrings (the analysis plan's parallel column: pairs flagged
`photo_length_implausible`, P01 right 1 and right 2: `--exclude P01=rightfoot/rightfoot1,rightfoot/rightfoot2`).  The census itself is photo side only and does not depend on the registration, the column only shows it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MIN_BAND = 20            # a view with fewer band samples than this is listed but not pooled into the shares of views (a few samples say nothing about the mechanism)


def fmt(x, spec='{:.2f}'):
    return '-' if x is None else spec.format(x)


def view_rows(label, band):
    rows = []
    for key, v in band['views'].items():
        if not v.get('ok'):
            rows.append(dict(set=label, key=key, ok=False, reason=v.get('reason')))
            continue
        c = v['census']
        tc = (v.get('tc_minus_m2_mm') or {}).get('median')
        n0 = (v.get('n0_minus_m2_mm') or {}).get('median')
        rows.append(dict(set=label, key=key, ok=True, kind=key.split('/')[-1], n_band=v['n_band'], n_block=v['n_cond1'], single=c['single'], double=c['double'], dark_edge=c['dark_edge'], double_or_dark=c['double_or_dark'],
                         nail=c['nail_candidate'], dc=v.get('double_captured_share'), weak=v.get('weak_share'), dark_px=v.get('dark_pixel_share'), tc_m2=tc, n0_m2=n0, marker=v['toe_band_marker_near'],
                         flags=v.get('flags', []), m2_equal=v.get('m2_equal_stored')))
    return rows


def pooled(rows):
    out = {}
    for kind in ('top', 'medial', 'lateral'):
        rs = [r for r in rows if r['ok'] and r['kind'] == kind and r['n_band'] >= MIN_BAND]
        allr = [r for r in rows if r['ok'] and r['kind'] == kind]
        if not rs:
            out[kind] = dict(n_views=len(allr), n_with_band=0)
            continue
        n = np.array([r['n_band'] for r in rs], float)

        def wmean(k):
            return float(np.sum(np.array([r[k] for r in rs]) * n) / n.sum())
        out[kind] = dict(n_views=len(allr), n_with_band=len(rs), n_samples=int(n.sum()), single=wmean('single'), double=wmean('double'), dark_edge=wmean('dark_edge'), double_or_dark=wmean('double_or_dark'), nail=wmean('nail'),
                         views_double_or_dark_majority=int(sum(r['double_or_dark'] > 0.5 for r in rs)), views_nail_majority=int(sum(r['nail'] > 0.5 for r in rs)),
                         tc_m2_median_of_views=float(np.median([r['tc_m2'] for r in rs if r['tc_m2'] is not None])) if any(r['tc_m2'] is not None for r in rs) else None,
                         n0_m2_median_of_views=float(np.median([r['n0_m2'] for r in rs if r['n0_m2'] is not None])) if any(r['n0_m2'] is not None for r in rs) else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bands', nargs='+', help='label=path of a toe_band.json')
    ap.add_argument('--exclude', action='append', default=[], help='label=substring,substring: pooled table without the views whose key contains one of them (parallel column)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    excl = {}
    for item in a.exclude:
        label, subs = item.split('=', 1)
        excl[label] = [x for x in subs.split(',') if x]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, pools = [], {}
    for item in a.bands:
        label, path = item.split('=', 1)
        band = json.loads(Path(path).read_text())
        r = view_rows(label, band)
        rows += r
        pools[label] = pooled(r)
        if label in excl:
            pools[f"{label} (excluded: {', '.join(excl[label])})"] = pooled([x for x in r if not any(sub in x['key'] for sub in excl[label])])
    L = ['# Toe-tip contact band: census and per-view table', '', 'Band samples = conditions 1-3 of the analysis plan (toe end block, 0.5 mm from the convex hull, dark strip outside), no black square.  Shares are of the band samples.  Photo side only.', '']
    for label in pools:
        if label not in {x['set'] for x in rows}:
            L += [f'## {label}', '', 'Pooled over the views that remain (no per-view table; see the full set above):', '', '| kind | views (with band) | samples | single | double | dark edge | double or dark | nail cand. | views double-or-dark > 0.5 | views nail > 0.5 | tc - M2 (median of views) | n0 - M2 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for kind, p in pools[label].items():
                if not p.get('n_with_band'):
                    L.append(f"| {kind} | {p['n_views']} (0) | | | | | | | | | | |")
                    continue
                L.append(f"| {kind} | {p['n_views']} ({p['n_with_band']}) | {p['n_samples']} | {p['single']:.2f} | {p['double']:.2f} | {p['dark_edge']:.2f} | {p['double_or_dark']:.2f} | {p['nail']:.2f} | "
                         f"{p['views_double_or_dark_majority']} / {p['n_with_band']} | {p['views_nail_majority']} / {p['n_with_band']} | {fmt(p['tc_m2_median_of_views'], '{:+.2f}')} | {fmt(p['n0_m2_median_of_views'], '{:+.2f}')} |")
            L.append('')
            continue
        L += [f'## {label}', '', '| view | band / block samples | single | double | dark edge | double or dark | nail cand. | double and captured | weak | dark px | tc - M2 median (mm) | n0 - M2 median (mm) | marker near | flags |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in [x for x in rows if x['set'] == label]:
            if not r['ok']:
                L.append(f"| {r['key']} | failed: {r['reason']} | | | | | | | | | | | | |")
                continue
            L.append(f"| {r['key']} | {r['n_band']} / {r['n_block']} | {r['single']:.2f} | {r['double']:.2f} | {r['dark_edge']:.2f} | {r['double_or_dark']:.2f} | {r['nail']:.2f} | {fmt(r['dc'])} | {fmt(r['weak'])} | {fmt(r['dark_px'])} | "
                     f"{fmt(r['tc_m2'], '{:+.2f}')} | {fmt(r['n0_m2'], '{:+.2f}')} | {r['marker']} | {', '.join(r['flags']) or '-'} |")
        L += ['', f'Pooled over the views with at least {MIN_BAND} band samples (sample-weighted shares):', '', '| kind | views (with band) | samples | single | double | dark edge | double or dark | nail cand. | views double-or-dark > 0.5 | views nail > 0.5 | tc - M2 (median of views) | n0 - M2 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for kind, p in pools[label].items():
            if not p.get('n_with_band'):
                L.append(f"| {kind} | {p['n_views']} (0) | | | | | | | | | | |")
                continue
            L.append(f"| {kind} | {p['n_views']} ({p['n_with_band']}) | {p['n_samples']} | {p['single']:.2f} | {p['double']:.2f} | {p['dark_edge']:.2f} | {p['double_or_dark']:.2f} | {p['nail']:.2f} | "
                     f"{p['views_double_or_dark_majority']} / {p['n_with_band']} | {p['views_nail_majority']} / {p['n_with_band']} | {fmt(p['tc_m2_median_of_views'], '{:+.2f}')} | {fmt(p['n0_m2_median_of_views'], '{:+.2f}')} |")
        L.append('')
    (out / 'census.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (out / 'census.json').write_text(json.dumps(dict(rows=rows, pooled=pools, min_band=MIN_BAND), indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
