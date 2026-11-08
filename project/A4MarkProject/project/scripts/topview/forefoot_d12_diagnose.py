"""Why D12 fails on the photo groups: a diagnosis of the output of `acceptance_forefoot_items.py --stage score` (its forefoot_items.json), nothing re-measured, no method changed.

    python scripts/topview/forefoot_d12_diagnose.py --scored <out>/forefoot_items.json --out <md> [--match-mm 5]

Per group (registration ok, not left out):
    tips        the toe tips of the photo, the main reference (scan rendered with the top camera) and the ortho scan: (t across, s along the axis), medial first
    code        every photo tip is matched to the nearest main-reference tip across (|dt| <= --match-mm).  `second_is_third`: the photo's second tip sits on the main reference's third
                tip (the hallux - second toe cleft closed in the photo mask, so the third toe passes for the second); `hallux_shifted`: the photo's first tip is not the main reference's
                first; `second_unmatched`: no main-reference tip near the photo's second; `ok`; `no_value`: no photo D12
    ds          for matched tips, photo s - main s (mm), the hallux and the second toe separately: the part of the D12 error that is the perspective / the mask edge, not the identification
    cleft       depth (mm) of the hallux - second toe cleft of the main reference, read on the anterior profile (largest s per 1 mm across) of the photo outline and of the main-reference
                outline at the main reference's two tip positions; a photo cleft below 1.5 mm (the valley rule) merges the two tips.  Read on the stored outline (1 mm steps), so a narrow
                cleft reads shallower than on the measuring outline - the photo and the reference alike
    no value    the photo flags that explain a missing D12 (toe_peaks_missing: fewer than two tips in the mask, D12_leg_occluded: the outline chain was cut before the toe region, ...)
    alignment   IoU of the whole silhouettes against the forefoot outline RMS (s >= 0.70 FL): whether a low IoU is the forefoot or the leg / ankle part of the silhouette
The report gives the codes per group and only aggregates of the numbers; it stays on the local machine with the scored file, only the codes and the aggregates go out.
"""
import argparse
import json
from collections import Counter

import numpy as np

VALLEY_MM = 1.5             # toe_valley of measurement.topview_forefoot (spec v2.5)


def tips(r):
    return [(p['t'], p['s']) for p in (r.get('toe_peaks') or [])]


def fin(v):
    return v is not None and np.isfinite(v)


def match(photo, ref, tol):
    """For each photo tip the index of the nearest reference tip across (None when farther than tol)."""
    out = []
    for t, _ in photo:
        if not ref:
            out.append(None)
            continue
        d = [abs(t - u) for u, _ in ref]
        k = int(np.argmin(d))
        out.append(k if d[k] <= tol else None)
    return out


def cleft_depth(outline, ta, tb, bin_mm=1.0):
    """Depth of the anterior profile (largest s per `bin_mm` across) between the positions ta and tb: min(profile at ta, at tb) - lowest profile between them."""
    P = np.asarray(outline or [], float)
    if len(P) < 3:
        return None
    lo, hi = min(ta, tb), max(ta, tb)
    edges = np.arange(lo - bin_mm / 2, hi + bin_mm, bin_mm)
    prof = np.full(len(edges) - 1, np.nan)
    for i in range(len(prof)):
        sel = (P[:, 1] >= edges[i]) & (P[:, 1] < edges[i + 1])
        if sel.any():
            prof[i] = P[sel, 0].max()
    ok = np.isfinite(prof)
    if ok.sum() < 2:
        return None
    prof = np.interp(np.arange(len(prof)), np.flatnonzero(ok), prof[ok])
    return float(min(prof[0], prof[-1]) - prof.min())


def diagnose(g, tol):
    ph, mn, ot = tips(g['photo']), tips(g['main']), tips(g['ortho'])
    m = match(ph, mn, tol)
    e = g['errors'].get('D12')
    d = dict(group=g['group'], n_tips=dict(photo=len(ph), main=len(mn), ortho=len(ot)), error=e, tilt=g.get('top_tilt_deg'),
             flags=[f for f in g['photo'].get('flags', []) if f not in ('hv_no_notch', 'qv_no_notch')],
             left_out=bool(g['scan_toes_merged'] or g['reference_unavailable']), outline_rms=g.get('outline_rms_main'), iou=g.get('silhouette_iou'))
    if len(mn) >= 2:
        d['cleft_main'] = cleft_depth(g['main'].get('outline'), mn[0][0], mn[1][0])
        d['cleft_photo'] = cleft_depth(g['photo'].get('outline'), mn[0][0], mn[1][0])
    d['main_second_minus_third_s'] = mn[1][1] - mn[2][1] if len(mn) >= 3 else None
    if e is None:
        d['code'] = 'no_value' if not fin(g['photo'].get('D12')) else 'reference_missing'
        return d
    if m[0] != 0:
        d['code'] = 'hallux_shifted'
    elif m[1] == 2:
        d['code'] = 'second_is_third'
    elif m[1] == 1:
        d['code'] = 'ok'
    else:
        d['code'] = 'second_unmatched'
    d['ds'] = {name: ph[i][1] - mn[m[i]][1] for name, i in (('hallux', 0), ('second', 1)) if m[i] is not None}
    return d


def _st(v):
    v = [x for x in v if fin(x)]
    return dict(n=len(v), mean=float(np.mean(v)) if v else None, sd=float(np.std(v, ddof=1)) if len(v) > 1 else None)


def summarize(rows):
    judged = [r for r in rows if not r['left_out']]
    codes = Counter(r['code'] for r in judged)
    ok = [r for r in judged if r['code'] == 'ok']
    bad = [r for r in judged if r['code'] in ('second_is_third', 'hallux_shifted', 'second_unmatched')]
    has_cleft = [r for r in judged if fin(r.get('cleft_main')) and fin(r.get('cleft_photo'))]
    return dict(judged=len(judged), codes=dict(codes), groups_by_code={c: [r['group'] for r in judged if r['code'] == c] for c in codes},
                error_ok=_st([r['error'] for r in ok]), error_misidentified=_st([r['error'] for r in bad]),
                ds_hallux_ok=_st([r['ds']['hallux'] for r in ok if 'hallux' in r.get('ds', {})]), ds_second_ok=_st([r['ds']['second'] for r in ok if 'second' in r.get('ds', {})]),
                second_minus_third_main=_st([r['main_second_minus_third_s'] for r in judged]),
                cleft_main=_st([r['cleft_main'] for r in has_cleft]), cleft_photo=_st([r['cleft_photo'] for r in has_cleft]),
                cleft_photo_below_rule=sum(r['cleft_photo'] < VALLEY_MM for r in has_cleft), cleft_main_below_rule=sum(r['cleft_main'] < VALLEY_MM for r in has_cleft), cleft_n=len(has_cleft),
                no_value_flags=dict(Counter(f for r in judged if r['code'] == 'no_value' for f in r['flags'])),
                no_value_tips=[r['n_tips']['photo'] for r in judged if r['code'] == 'no_value'],
                tilt_no_value=_st([r['tilt'] for r in judged if r['code'] == 'no_value']), tilt_with_value=_st([r['tilt'] for r in judged if r['code'] != 'no_value']),
                tips_photo_minus_main=_st([r['n_tips']['photo'] - r['n_tips']['main'] for r in judged]),
                iou_vs_outline_rms=float(np.corrcoef([r['iou'] for r in judged if fin(r['iou']) and fin(r['outline_rms'])],
                                                     [r['outline_rms'] for r in judged if fin(r['iou']) and fin(r['outline_rms'])])[0, 1])
                if sum(fin(r['iou']) and fin(r['outline_rms']) for r in judged) > 2 else None)


def _f(x, fmt='{:+.2f}'):
    return '-' if not fin(x) else fmt.format(x)


def report(rows, s):
    st = lambda k: f"mean {_f(s[k]['mean'])}, SD {_f(s[k]['sd'], '{:.2f}')} (n {s[k]['n']})"         # noqa: E731
    L = ['# D12 on the photo groups: diagnosis (local, private)', '', f"Judged groups {s['judged']}.", '', '| code | groups |', '|---|---|']
    L += [f"| {c} | {', '.join(g)} |" for c, g in s['groups_by_code'].items()]
    L += ['',
          f"- D12 error, tips identified correctly: {st('error_ok')}; misidentified: {st('error_misidentified')}.",
          f"- Correctly identified, photo s - main s: hallux {st('ds_hallux_ok')}; second toe {st('ds_second_ok')}.",
          f"- Main reference, second minus third tip along the axis: {st('second_minus_third_main')} (what the error becomes when the third toe passes for the second).",
          f"- Hallux - second toe cleft depth at the main reference's tips: main {st('cleft_main')}, photo {st('cleft_photo')}; below {VALLEY_MM} mm: photo {s['cleft_photo_below_rule']} / "
          f"main {s['cleft_main_below_rule']} of {s['cleft_n']}.",
          f"- No photo D12: flags {s['no_value_flags'] or '-'}, photo tips found {s['no_value_tips'] or '-'}; tilt {st('tilt_no_value')} against {st('tilt_with_value')} with a value.",
          f"- Photo tips minus main-reference tips: {st('tips_photo_minus_main')}.  Correlation IoU - outline RMS: {_f(s['iou_vs_outline_rms'])}.",
          '', '| group | code | tilt | tips photo / main / ortho | cleft main / photo | flags | IoU | outline RMS |', '|---|---|---:|---|---|---|---:|---:|']
    for r in rows:
        if r['left_out']:
            continue
        n = r['n_tips']
        L.append(f"| {r['group']} | {r['code']} | {_f(r['tilt'], '{:.1f}')} | {n['photo']} / {n['main']} / {n['ortho']} | {_f(r.get('cleft_main'), '{:.1f}')} / "
                 f"{_f(r.get('cleft_photo'), '{:.1f}')} | {', '.join(r['flags']) or '-'} | {_f(r['iou'], '{:.2f}')} | {_f(r['outline_rms'], '{:.2f}')} |")
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scored', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--match-mm', type=float, default=5.0)
    a = ap.parse_args(argv)
    with open(a.scored, encoding='utf-8') as fh:
        doc = json.load(fh)
    rows = [diagnose(g, a.match_mm) for g in doc['groups'] if g['registration_ok']]
    s = summarize(rows)
    md = report(rows, s)
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write(md)
    print(md)
    return s


if __name__ == '__main__':
    main()
