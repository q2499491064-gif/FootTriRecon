"""Which start of the C2 multistart run is closer to the scan: spec-v2.4 FL / FW of the mesh of every start (official, prior_flip0_s1,
prior_flip1_s1) against the scan, per case, with the TOC residual of every start (`multistart_runs.jsonl`).

    python scripts/c2_start_sizes.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--workers 2]

The meshes are read from the three `meshes_multistart_<start>.zip` of `derived/c2_foot3d/` (metres, dataset world frame, the same 3 views per
case), measured with the code and protocol of the C2/C3 evaluation (`run_c3_eval.process_mesh`, scene frame, footedness inferred on the scan);
the truth is the scan of `results_c2.json` measured with the same code.
"""
import argparse
import json
import os
import sys
import tempfile
import zipfile
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_c3_eval as c3  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

STARTS = (('official', 'official'), ('prior_flip0', 'prior_flip0_s1'), ('prior_flip1', 'prior_flip1_s1'))
QS = ('FL', 'FW')


def measure(args):
    zpath, member, side = args
    with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory() as tmp:
        V, F = load_obj(z.extract(member, tmp))
    rec = c3.process_mesh(V * 1000.0, F, side, False)
    return rec['sizes'], rec.get('flags', [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--c2', required=True, help='results_c2.json (scan sizes and inferred footedness)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--reuse', action='store_true', help='read start_sizes.json of --out instead of measuring the meshes again')
    ap.add_argument('--b4', default=None, help='direct_measurements_foot3d.json of b4_analyze_foot3d.py: apply the first level of the two-level start selection of the MVP spec (2.4)')
    ap.add_argument('--b4-kinds', nargs='*', default=['gt_render', 'sam'])
    ap.add_argument('--k', type=float, default=1.0, help='kappa = min(tau, k * sigma_nonshared)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = os.path.join(a.data, 'derived', 'c2_foot3d')
    rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    runs = {r['case']: r for r in (json.loads(line) for line in open(os.path.join(d, 'multistart_runs.jsonl'), encoding='utf-8') if line.strip())}
    sids = sorted(rows)
    path = os.path.join(a.out, 'start_sizes.json')
    if a.reuse and os.path.exists(path):
        out = json.load(open(path))
    else:
        jobs, keys = [], []
        for s in sids:
            for name, rname in STARTS:
                zpath = os.path.join(d, f'meshes_multistart_{name}.zip')
                with zipfile.ZipFile(zpath) as z:
                    member = next(n for n in z.namelist() if n.endswith(f'/{s}/mesh.obj'))
                jobs.append((zpath, member, rows[s]['footedness_inferred']))
                keys.append((s, name))
        with Pool(a.workers) as pool:
            res = dict(zip(keys, pool.map(measure, jobs)))
        out = {}
        for s in sids:
            rec = dict(GT={q: rows[s]['GT'][q] for q in QS}, selected=runs[s]['selected'])
            for name, rname in STARTS:
                sizes, flags = res[(s, name)]
                rec[name] = dict(toc_residual_px=runs[s]['starts'][rname]['toc_residual_px'], flags=flags, **({q: sizes[q] for q in QS} if sizes else {q: float('nan') for q in QS}))
            out[s] = rec
        json.dump(out, open(os.path.join(a.out, 'start_sizes.json'), 'w'), indent=1, default=float)

    names = [n for n, _ in STARTS]
    err = {n: {q: np.array([out[s][n][q] - out[s]['GT'][q] for s in sids]) for q in QS} for n in names}
    sel_name = {s: next(n for n, r in STARTS if r == out[s]['selected']) for s in sids}
    err['selected (smallest TOC residual)'] = {q: np.array([out[s][sel_name[s]][q] - out[s]['GT'][q] for s in sids]) for q in QS}
    best = {q: np.array([min((out[s][n][q] - out[s]['GT'][q] for n in names), key=abs) for s in sids]) for q in QS}
    err['best of the three (oracle)'] = best
    L = ['# C2 multistart: size error of every start (spec v2.4, mm; error = mesh - scan)', '',
         'Per case: error of FL / FW and TOC residual (px) of the three starts; * = the start the TOC residual selects; nan = the mesh could not be measured (no foot found by the spec algorithm).', '',
         '| case | official FL / FW (TOC) | prior_flip0 FL / FW (TOC) | prior_flip1 FL / FW (TOC) | FL gap official - prior_flip0 |', '|---|---|---|---|---:|']
    for s in sids:
        cells = []
        for n in names:
            o = out[s][n]
            cells.append(f"{o['FL'] - out[s]['GT']['FL']:+.1f} / {o['FW'] - out[s]['GT']['FW']:+.1f} ({o['toc_residual_px']:.1f}){'*' if sel_name[s] == n else ''}")
        gap = abs(out[s]['official']['FL'] - out[s]['prior_flip0']['FL'])
        L.append(f"| {s} | " + ' | '.join(cells) + f" | {'n/a' if not np.isfinite(gap) else format(gap, '.1f')} |")
    L += ['', '## Summary over the 14 cases', '', '| start | FL: mean / median abs / p90 abs / max abs | FW: mean / median abs / p90 abs / max abs | FL and FW both within 2 mm | FL within 2 mm |', '|---|---|---|---|---:|']

    def row(x):
        return f'{np.nanmean(x):+.2f} / {np.nanmedian(np.abs(x)):.2f} / {np.nanquantile(np.abs(x), .9):.2f} / {np.nanmax(np.abs(x)):.2f}'
    for n, e in err.items():
        L.append(f"| {n} | {row(e['FL'])} | {row(e['FW'])} | {int(((np.abs(e['FL']) <= 2) & (np.abs(e['FW']) <= 2)).sum())} of {len(sids)} | {int((np.abs(e['FL']) <= 2).sum())} of {len(sids)} |")
    L += ['', '## Which start is closer, case by case', '']
    for q in QS:
        for x, y in (('official', 'prior_flip0'), ('official', 'prior_flip1'), ('prior_flip0', 'prior_flip1')):
            both = [(s, a1, a2) for s, a1, a2 in zip(sids, err[x][q], err[y][q]) if np.isfinite(a1) and np.isfinite(a2)]
            closer = [s for s, a1, a2 in both if abs(a1) < abs(a2)]
            L.append(f"- {q}: {x} closer than {y} in {len(closer)} of {len(both)} cases with both measured (cases {', '.join(closer) or 'none'}); median |{x}| - |{y}| = {np.median([abs(a1) - abs(a2) for _, a1, a2 in both]):+.2f} mm")
    if a.b4:
        b4 = json.load(open(a.b4))
        tau = dict(FL=2.76, FW=1.11)                          # sigma_req of C8 (FW: the BW value as a proxy), MVP spec 2.1
        L += ['', '## First level of the two-level selection applied to the start meshes (MVP spec 2.4)', '',
              'Normalised violation of a start = max over FL, FW of |M - m_hat| / kappa, plus the excess over the interval [L, U] in units of kappa, with '
              f'kappa = min(tau, {a.k:g} * sigma_nonshared), tau = 2.76 / 1.11 mm (FL / FW; the FW value is the BW proxy), m_hat the leave-one-case-out calibrated B4 value. '
              'A start passes with violation <= 1. B4 pick = the start that passes with the smallest TOC residual, none passes: the smallest violation. '
              'Closest = smaller |FL error| + |FW error|. These are the unconstrained start meshes of the C2 run (no constrained refit), so a pass is rare by construction; '
              'the question here is whether B4 ranks the starts as the truth does.', '']
        for kind in a.b4_kinds:
            L += [f'B4 on {kind}:', '', '| case | violation official / prior_flip0 / prior_flip1 | pass | B4 pick | TOC pick | closest to the scan |', '|---|---|---|---|---|---|']
            picks = dict(b4=[], toc=[])
            for s in sids:
                d = b4[s][kind]['direct']
                kap = {q: min(tau[q], a.k * d[q]['sigma_nonshared']) for q in QS}
                viol = {}
                for n in names:
                    m = {q: out[s][n][q] for q in QS}
                    if not all(np.isfinite(m[q]) for q in QS):
                        viol[n] = float('inf')
                        continue
                    v = 0.0
                    for q in QS:
                        o = d[q]
                        ex = max(o['lower'] - m[q], m[q] - o['upper'], 0.0) / kap[q]
                        v = max(v, ex if o['bounds_only'] else max(abs(m[q] - o['estimate']) / kap[q], ex))
                    viol[n] = v
                toc = {n: out[s][n]['toc_residual_px'] for n in names}
                ok = [n for n in names if viol[n] <= 1.0]
                b4_pick = min(ok, key=toc.get) if ok else min(names, key=viol.get)
                tot = {n: abs(out[s][n]['FL'] - out[s]['GT']['FL']) + abs(out[s][n]['FW'] - out[s]['GT']['FW']) if np.isfinite(out[s][n]['FL']) and np.isfinite(out[s][n]['FW']) else float('inf') for n in names}
                best = min(names, key=tot.get)
                toc_pick = sel_name[s]
                picks['b4'].append(b4_pick)
                picks['toc'].append(toc_pick)
                L.append(f"| {s} | " + ' / '.join('inf' if not np.isfinite(viol[n]) else f'{viol[n]:.1f}' for n in names) + f" | {', '.join(ok) or '-'} | {b4_pick} | {toc_pick} | {best} |")
            same = sum(x == y for x, y in zip(picks['b4'], picks['toc']))
            for lab in ('b4', 'toc'):
                e = {q: np.array([out[s][c][q] - out[s]['GT'][q] for s, c in zip(sids, picks[lab])]) for q in QS}
                L.append('')
                L.append(f"- {'B4 pick' if lab == 'b4' else 'TOC pick'}: FL {row(e['FL'])}, FW {row(e['FW'])} (mean / median abs / p90 / max; the case where a start mesh could not be measured counts as missing)")
            L += [f'- B4 pick equals TOC pick in {same} of {len(sids)} cases.', '']
    # does the TOC residual order the starts correctly?
    right = 0
    lines = []
    for s in sids:
        toc = {n: out[s][n]['toc_residual_px'] for n in names}
        fl = {n: abs(out[s][n]['FL'] - out[s]['GT']['FL']) for n in names}
        right += min(toc, key=toc.get) == min(fl, key=fl.get)
        two = sorted(names, key=toc.get)[:2]
        lines.append((s, abs(toc[two[0]] - toc[two[1]]), abs(out[s][two[0]]['FL'] - out[s][two[1]]['FL']), two))
    L += ['', f'The start with the smallest TOC residual is also the one with the smallest FL error in {right} of {len(sids)} cases.', '',
          'The two best starts by TOC residual: residual gap (px) against FL gap (mm) between them:', '', '| case | pair | TOC gap | FL gap |', '|---|---|---:|---:|']
    for s, g, f, two in lines:
        L.append(f'| {s} | {two[0]} / {two[1]} | {g:.2f} | {f:.1f} |')
    open(os.path.join(a.out, 'start_sizes.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
