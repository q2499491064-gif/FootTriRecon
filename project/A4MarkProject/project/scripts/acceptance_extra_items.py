"""Extra acceptance items W50, IH, BG (judged) and BH, TH, HW, IG, IG_GB, H_D (report only) of the photo groups against the scan reference (acceptance analysis plan section 4,
`measurement/extra_items.py`).  They do not enter the part-1 verdict, which is FL and FW only.

    python scripts/acceptance_extra_items.py --pairs <pairs.json> --out <dir> [--label <text>]

pairs.json:  {"groups": [{"group": "<id>",
                          "b4": "<B4 record json of the group (direct_measurements record with heights / sections / heel_width)>",
                          "mvp_sizes": {...} | "mvp_mesh": "<obj>", "side": "left|right", "mvp_mesh_scale": 1.0,
                          "girth_estimates": {...} | "foot_measure": "<foot_measure.json with the girth_estimates block>",
                          "reference": {"mean": {item: value}, "sd": {item: same-station SD}, "sigma_open": {"BG": ...}} | "reference_file": "<A7 reference json (mean, sd)>"}]}
Paths are relative to the pairs file.  A missing source is allowed (the group fails the items whose main source it is).  Writes <out>/extra_items.json (per group: private,
per-person numbers, not for the code repository) and <out>/extra_items.md (summary first, then per group).
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement.extra_items import ITEMS, REPORT_ONLY, item_values, judge_group, summarize  # noqa: E402


def _load(base, v):
    if isinstance(v, str):
        with open(os.path.join(base, v), encoding='utf-8') as f:
            return json.load(f)
    return v


def mvp_sizes(base, g):
    if 'mvp_sizes' in g:
        return g['mvp_sizes']
    if not g.get('mvp_mesh'):
        return None
    from measurement.foot_measure import measure_foot
    from measurement.objio import load_obj
    V, F = load_obj(os.path.join(base, g['mvp_mesh']))
    m = measure_foot(V * float(g.get('mvp_mesh_scale', 1.0)), F, footedness=g['side'])
    return {k: m[k] for k in list(ITEMS) + list(REPORT_ONLY) if k in m}


def build(pairs_path):
    base = os.path.dirname(os.path.abspath(pairs_path))
    with open(pairs_path, encoding='utf-8') as f:
        pairs = json.load(f)
    rows = []
    for g in pairs['groups']:
        ge = _load(base, g['girth_estimates']) if 'girth_estimates' in g else (_load(base, g['foot_measure']).get('girth_estimates') if g.get('foot_measure') else None)
        src = dict(b4=_load(base, g['b4']) if g.get('b4') else None, mvp_sizes=mvp_sizes(base, g), girth_estimates=ge)
        ref = _load(base, g['reference']) if 'reference' in g else _load(base, g['reference_file'])
        rows.append(dict(group=g['group'], items=judge_group(item_values(src), ref)))
    return rows, summarize(rows)


def _f(x, fmt='{:+.2f}'):
    return '-' if x is None else fmt.format(x)


def markdown(rows, summ, label):
    L = [f'# Extra acceptance items{" — " + label if label else ""}', '',
         'Judged per photo group; not part of the part-1 verdict (FL, FW only).  Failed groups count as not passed.  Error = photo - reference (mm).', '',
         '| item | main source | line | passed / n | Wilson 95 % | extra lines | failed (reason: n) | main bias / SD / RMSE | parallel source bias / SD / RMSE | near the line (1.96 sigma_ref) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for item, cfg in ITEMS.items():
        s = summ[item]
        line = f'<= {cfg["abs_mm"]:g} mm' + (f' and <= {cfg["rel"]:.0%}' if cfg['rel'] else '')
        lo, hi = s['wilson95']
        m, p = s['main'], s['parallel']
        L.append(f'| {item} | {cfg["main"]} | {line} | {s["passed"]} / {s["n"]} | {_f(lo, "{:.2f}")}-{_f(hi, "{:.2f}")} | '
                 + ', '.join(f'{k}: {v}' for k, v in s['extra'].items()) + ' | ' + (', '.join(f'{k}: {v}' for k, v in s['failed'].items()) or '-') + ' | '
                 + f'{_f(m.get("bias"))} / {_f(m.get("sd"), "{:.2f}")} / {_f(m.get("rmse"), "{:.2f}")} | {p["source"]} {_f(p.get("bias"))} / {_f(p.get("sd"), "{:.2f}")} / {_f(p.get("rmse"), "{:.2f}")} | {s["near_line"]} |')
    L += ['', 'BG `7mm_one_type_unverified`: one shoe width type of GB/T 3293.1-1998 (replaced by GB/T 43293-2022, not checked against it): information only, not a line.', '',
          '## Report only', '', '| item | n | source: bias / SD / RMSE |', '|---|---|---|']
    for item in REPORT_ONLY:
        s = summ[item]
        L.append(f'| {item} | {s["n"]} | ' + '; '.join(f'{src}: {_f(v.get("bias"))} / {_f(v.get("sd"), "{:.2f}")} / {_f(v.get("rmse"), "{:.2f}")}' for src, v in s['sources'].items()) + ' |')
    L += ['', '## Per group (private)', '', '| group | ' + ' | '.join(ITEMS) + ' |', '|---|' + '---|' * len(ITEMS)]
    for r in rows:
        cells = []
        for item in ITEMS:
            e = r['items'][item]
            if e['status'] == 'no_reference':
                cells.append('no reference')
            elif e['status'] == 'failed':
                cells.append(f'fail ({e["reason"]})')
            else:
                err = e['sources'][ITEMS[item]['main']]['error']
                cells.append(f'{err:+.2f} {"pass" if e["passed"] else "FAIL"} (sigma_ref {e["sigma_ref"]:.2f})')
        L.append(f'| {r["group"]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    rows, summ = build(a.pairs)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'extra_items.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(label=a.label, summary=summ, groups=rows), f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, 'extra_items.md'), 'w', encoding='utf-8') as f:
        f.write(markdown(rows, summ, a.label))
    for item in ITEMS:
        s = summ[item]
        print(f'{item}: {s["passed"]} / {s["n"]} passed')


if __name__ == '__main__':
    main()
