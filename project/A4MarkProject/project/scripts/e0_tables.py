"""Tables of the E0 experiment from the per-case records of `e0_observability.py` (`<dir>/cases/*.json`): observability (part 1) and the depth upper bound (part 2).

    python scripts/e0_tables.py --cases <dir>/cases --out <dir> [--title '...']

Writes `e0_summary.json` and `e0_tables.md`.  Heel / toe errors are along the true axis, in mm: heel_d > 0 = the reading lies on the toe side of the true pternion; toe_d < 0 = behind the true acropodion; FL error = toe_d - heel_d.
"""
import argparse
import glob
import json
import os

import numpy as np

REAR_AZ_DEG = 110.0     # a camera with |azimuth| above this (0 = in front of the toes, 180 = behind the heel) looks at the back of the heel


def load(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, '*.json'))):
        r = json.load(open(p))
        if 'error' in r:
            raise RuntimeError(f"{p}: {r['error'][-300:]}")
        out[r['sid']] = r
    return out


def stats(x):
    x = np.array([v for v in x if v is not None], float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), mad_abs_median=float(np.median(np.abs(x))), abs_mean=float(np.abs(x).mean()), abs_max=float(np.abs(x).max()),
                rmse=float(np.sqrt((x ** 2).mean())), n_within_0p5=int((np.abs(x) <= 0.5).sum()), n_within_1=int((np.abs(x) <= 1.0).sum()), n_within_2=int((np.abs(x) <= 2.0).sum()))


def pooled(cases, variant, key):
    vals = []
    for r in cases.values():
        v = r['part2'][variant]
        if 'seeds' in v:
            vals += [s[key] for s in v['seeds']]
        else:
            vals.append(v[key])
    return vals


def f(x, nd=2):
    return '-' if x is None else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='E0')
    a = ap.parse_args()
    cases = load(a.cases)
    sids = sorted(cases)
    summ = dict(n_cases=len(sids), cases=sids)
    L = [f'# {a.title}', '', f'{len(sids)} cases: ' + ', '.join(sids) + '.  Mesh = truth; silhouettes and depth are rendered from it with the real cameras.', '']

    # ------------------------------------------------------------ part 1
    L += ['## Part 1: observability', '',
          'Seen = the ray from the camera centre reaches the true end point with the first surface hit within 0.5 mm; frontal < 80 deg, grazing 80-90 deg between viewing ray and surface normal.  `edge` = the edge-generating curve of the silhouette (surface points with the normal perpendicular to the ray, seen and on the silhouette boundary) '
          'reaches the true end to within 1 mm along the axis.  Cap = surface within 5 mm of the end along the axis and below 40 mm (area-weighted).  az = azimuth of the camera about the foot (0 in front of the toes, +-90 beside, 180 behind the heel).', '']
    for end in ('heel', 'toe'):
        L += [f'**{end}**', '', '| case | az of the 3 views (deg) | seen (of 3) | seen 2 mm | frontal | grazing | edge reaches | cap seen >=1 | cap seen >=2 | cap frontal >=1 | end height |', '|---|---|---|---|---|---|---|---|---|---|---|']
        rows = []
        for s in sids:
            p1 = cases[s]['part1']
            e = p1['ends'][end]
            az = ', '.join(f"{v['azimuth_deg']:+.0f}" for v in p1['views'])
            rows.append(e)
            L.append(f"| {s} | {az} | {e['n_views_visible']} | {e['n_views_visible_2mm']} | {e['n_views_frontal']} | {e['n_views_grazing']} | {e['n_views_edge_reaches_end']} | {e['cap']['seen_ge1']:.2f} | {e['cap']['seen_ge2']:.2f} | {e['cap']['frontal_ge1']:.2f} | {e['end_height_mm']:.1f} |")
        cnt = lambda k, th: int(sum(r[k] >= th for r in rows))
        sm = dict(cases_seen_ge1=cnt('n_views_visible', 1), cases_seen_ge2=cnt('n_views_visible', 2), cases_seen_2mm_ge1=cnt('n_views_visible_2mm', 1), cases_seen_2mm_ge2=cnt('n_views_visible_2mm', 2),
                  cases_frontal_ge1=cnt('n_views_frontal', 1), cases_edge_ge1=cnt('n_views_edge_reaches_end', 1), cases_edge_ge2=cnt('n_views_edge_reaches_end', 2),
                  cases_seen_or_edge_ge1=int(sum((r['n_views_visible'] >= 1) or (r['n_views_edge_reaches_end'] >= 1) for r in rows)),
                  cap_seen_ge1_median=float(np.median([r['cap']['seen_ge1'] for r in rows])), cap_seen_ge2_median=float(np.median([r['cap']['seen_ge2'] for r in rows])),
                  cap_frontal_ge1_median=float(np.median([r['cap']['frontal_ge1'] for r in rows])),
                  views_seen=int(sum(r['n_views_visible'] for r in rows)), views_frontal=int(sum(r['n_views_frontal'] for r in rows)), views_grazing=int(sum(r['n_views_grazing'] for r in rows)),
                  views_total=int(3 * len(rows)))
        sign = 1.0 if end == 'heel' else -1.0     # gen_extreme_minus_end_mm is along heel -> toe; 'short' > 0: the generating curve stops short of the end, < 0: it overshoots
        shorts = {s: [sign * v['gen_extreme_minus_end_mm'] for v in cases[s]['part1']['ends'][end]['views'] if v['gen_extreme_minus_end_mm'] is not None] for s in sids}
        allv = [g for gs in shorts.values() for g in gs]
        best = [min(gs, key=abs) for gs in shorts.values() if gs]
        dz_best = []
        for s_ in sids:
            vv = [v for v in cases[s_]['part1']['ends'][end]['views'] if v['gen_extreme_minus_end_mm'] is not None]
            if vv:
                b_ = min(vv, key=lambda v: abs(v['gen_extreme_minus_end_mm']))
                dz_best.append(b_['gen_extreme_z_mm'] - cases[s_]['part1']['ends'][end]['end_height_mm'])
        sm['generator_best_view_height_minus_end_height_mm'] = dict(median=float(np.median(dz_best)), median_abs=float(np.median(np.abs(dz_best))), n_abs_gt_2=int((np.abs(dz_best) > 2).sum()), n=len(dz_best))
        sm['generator_extreme_short_of_end_mm'] = dict(per_view_median=float(np.median(allv)), per_view_max=float(np.max(allv)), best_view_median=float(np.median(best)),
                                                         best_view_max_abs=float(np.max(np.abs(best))), best_view_median_abs=float(np.median(np.abs(best))))
        summ[f'part1_{end}'] = sm
        L += ['', f"Cases with the true {end} point seen in >= 1 view: {sm['cases_seen_ge1']} / {len(rows)}, in >= 2 views: {sm['cases_seen_ge2']}; (2 mm tolerance: {sm['cases_seen_2mm_ge1']} / {sm['cases_seen_2mm_ge2']}); frontal in >= 1 view: {sm['cases_frontal_ge1']}; "
              f"edge-generating curve reaches the end in >= 1 view: {sm['cases_edge_ge1']}, in >= 2: {sm['cases_edge_ge2']}.  View-wise: seen {sm['views_seen']} of {sm['views_total']}, of which frontal {sm['views_frontal']}, grazing {sm['views_grazing']}.  "
              f"Cap seen by >= 1 view (median) {sm['cap_seen_ge1_median']:.2f}, by >= 2 views {sm['cap_seen_ge2_median']:.2f}, frontally by >= 1 view {sm['cap_frontal_ge1_median']:.2f}.  "
              f"Edge-generating curve stops short of the true end by (per view, median) {sm['generator_extreme_short_of_end_mm']['per_view_median']:.2f} mm; best view of each case (closest to the end): median {sm['generator_extreme_short_of_end_mm']['best_view_median']:.2f} (median abs {sm['generator_extreme_short_of_end_mm']['best_view_median_abs']:.2f}), worst case {sm['generator_extreme_short_of_end_mm']['best_view_max_abs']:.2f} mm (positive: short of the end, negative: overshoots it).  The generating point of that best view sits {sm['generator_best_view_height_minus_end_height_mm']['median']:+.2f} mm (median; abs median {sm['generator_best_view_height_minus_end_height_mm']['median_abs']:.2f}) above the end's own height, more than 2 mm off in {sm['generator_best_view_height_minus_end_height_mm']['n_abs_gt_2']} of {sm['generator_best_view_height_minus_end_height_mm']['n']} cases.", '']

    # ------------------------------------------------------------ part 2
    L += ['## Part 2: end points read on hulls and surface, true axis', '',
          'a = visual hull of the rendered silhouettes; b_min = hull carved with the true depth (footprint minimum, conservative); b = carved with the pixel-centre depth (tau = 1 mm); c = b with correlated depth noise '
          '(10 px; sigma_d; tau = 1 mm, or 1 mm + 2 sigma_d); vis = rearmost / frontmost point of the surface seen by >= 1 view (dense samples); vis_c = vis with the depth error moving the seen points along their rays; vis_px = the same rule on the depth map itself (pixel centres of the true depth back-projected), vis_px_c = with the depth noise; '
          'truth_op = the same reading rule on all the surface points (operator check); b4_sphere = the B4 default reading (tangent spheres) on the same silhouettes.  '
          'Pooled over cases and noise draws for c and vis_c.', '']
    variants = ['a', 'b_min', 'b', 'vis', 'truth_op', 'b4_sphere']
    sigmas = sorted({float(k.split('_s')[1].split('_')[0]) for r in cases.values() for k in r['part2'] if k.startswith('c_s')})
    for sg in sigmas:
        for tn in ('tau1', 'tau1p2s'):
            variants.append(f'c_s{sg:g}_{tn}')
    variants += [f'vis_c_s{sg:g}' for sg in sigmas]
    variants.insert(variants.index('truth_op'), 'vis_px')
    variants += [f'vis_px_c_s{sg:g}' for sg in sigmas]
    tab = {}
    for key, lab in (('heel_d', 'heel_d'), ('toe_d', 'toe_d'), ('FL_err', 'FL error')):
        L += [f'**{lab}** (mm)', '', '| variant | n | mean (bias) | median | median abs | mean abs | max abs | rmse | <= 0.5 mm | <= 1 mm | <= 2 mm |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for v in variants:
            if v not in next(iter(cases.values()))['part2']:
                continue
            st = stats(pooled(cases, v, key))
            tab.setdefault(v, {})[key] = st
            if st['n'] == 0:
                continue
            L.append(f"| {v} | {st['n']} | {st['mean']:+.2f} | {st['median']:+.2f} | {st['mad_abs_median']:.2f} | {st['abs_mean']:.2f} | {st['abs_max']:.2f} | {st['rmse']:.2f} | {st['n_within_0p5']} | {st['n_within_1']} | {st['n_within_2']} |")
        L.append('')
    summ['part2'] = tab

    # per case
    L += ['**Per case, deterministic variants** (heel_d / toe_d, mm; heights of the reading in brackets)', '', '| case | rear-view az max | a heel | b_min heel | b heel | vis heel | b4 sphere heel | a toe | b_min toe | b toe | vis toe | b4 sphere toe |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in sids:
        p2 = cases[s]['part2']
        azmax = max(abs(v['azimuth_deg']) for v in cases[s]['part1']['views'])
        c = lambda v, k: f(p2[v][k]) if v in p2 and p2[v].get(k) is not None else '-'
        L.append(f"| {s} | {azmax:.0f} | {c('a', 'heel_d')} | {c('b_min', 'heel_d')} | {c('b', 'heel_d')} | {c('vis', 'heel_d')} | {c('b4_sphere', 'heel_d')} | {c('a', 'toe_d')} | {c('b_min', 'toe_d')} | {c('b', 'toe_d')} | {c('vis', 'toe_d')} | {c('b4_sphere', 'toe_d')} |")
    L.append('')

    # by the presence of a camera behind the foot
    rear = [s for s in sids if max(abs(v['azimuth_deg']) for v in cases[s]['part1']['views']) >= REAR_AZ_DEG]
    front = [s for s in sids if s not in rear]
    summ['rear_cases'], summ['no_rear_cases'] = rear, front
    L += [f'**By camera geometry**: cases with a camera behind the heel (|az| >= {REAR_AZ_DEG:.0f} deg): {", ".join(rear) or "none"}; without: {", ".join(front)}.', '', '| variant | rear camera: median abs heel_d | no rear camera: median abs heel_d | rear: median abs FL err | no rear: median abs FL err |', '|---|---|---|---|---|']
    byg = {}
    p2keys = next(iter(cases.values()))['part2']
    for v in ('a', 'b_min', 'b', 'vis', 'b4_sphere') + tuple(k for k in p2keys if k.startswith(('c_s', 'vis_c_s'))):
        if v not in p2keys:
            continue
        row = []
        for grp in (rear, front):
            sub = {s: cases[s] for s in grp}
            row.append((stats(pooled(sub, v, 'heel_d')), stats(pooled(sub, v, 'FL_err'))))
        byg[v] = dict(rear=dict(heel=row[0][0], FL=row[0][1]), no_rear=dict(heel=row[1][0], FL=row[1][1]))
        L.append(f"| {v} | {f(row[0][0].get('mad_abs_median'))} | {f(row[1][0].get('mad_abs_median'))} | {f(row[0][1].get('mad_abs_median'))} | {f(row[1][1].get('mad_abs_median'))} |")
    summ['by_geometry'] = byg
    L.append('')

    # observability bracket of the heel and toe
    br = []
    for s in sids:
        p2 = cases[s]['part2']
        br.append((s, p2['b_min']['heel_d'], p2['vis']['heel_d'], p2['b_min']['toe_d'], p2['vis']['toe_d']))
    L += ['**Bracket of the true end between the carved hull (conservative upper bound of the extent) and the seen surface (lower bound)**: width = vis - b_min (heel; toe: b_min - vis), mm', '', '| case | heel: b_min | heel: vis | heel width | toe: b_min | toe: vis | toe width |', '|---|---|---|---|---|---|---|']
    wh, wt = [], []
    for s, hb, hv, tb, tv in br:
        wh.append(hv - hb)
        wt.append(tb - tv)
        L.append(f'| {s} | {hb:+.2f} | {hv:+.2f} | {hv - hb:.2f} | {tb:+.2f} | {tv:+.2f} | {tb - tv:.2f} |')
    summ['bracket'] = dict(heel_width=stats(wh), toe_width=stats(wt))
    L += ['', f"Bracket width: heel median {np.median(wh):.2f} mm (max {np.max(wh):.2f}), toe median {np.median(wt):.2f} mm (max {np.max(wt):.2f}).", '']

    # decision numbers
    b_heel = stats(pooled(cases, 'b', 'heel_d'))['mad_abs_median']
    bm_heel = stats(pooled(cases, 'b_min', 'heel_d'))['mad_abs_median']
    L += ['## Decision numbers (pre-set in the third-round specification)', '',
          f"* Heel median abs error with the true depth: b {b_heel:.2f} mm, b_min {bm_heel:.2f} mm (criterion: <= 0.5 mm in some variant of b, otherwise the back of the heel near the floor is not observable by depth).",
          f"* Largest sigma_d with median abs FL error <= 1 mm (only meaningful if b rescues the heel): see the c rows of the FL error table."]
    summ['decision'] = dict(b_heel_median_abs=b_heel, b_min_heel_median_abs=bm_heel)
    os.makedirs(a.out, exist_ok=True)
    json.dump(summ, open(os.path.join(a.out, 'e0_summary.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'e0_tables.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
