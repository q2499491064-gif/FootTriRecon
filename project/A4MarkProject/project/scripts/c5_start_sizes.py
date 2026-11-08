"""C5 multistart: FL / FW (spec v2.4) of the mesh of every start of every group against the B4 direct measurement of the same group.

    python scripts/c5_start_sizes.py --data <FootTriRecon-data> --b4 <b4_run_c5 dir> --out <dir> [--workers 2] [--public-report <file.md>]

The C5 groups have no scan, so the reference is B4 (SAM foot + leg masks, raw estimate: no bias correction; the Foot3D calibration is a different
domain). Meshes: `derived/c5/multistart/meshes_{final,base}_<start>.zip` (final = after the contact and refit stages; the prior_rev start has base meshes
only because its TOC residual is 70-90 px). Names: official, prior_fwd (template toe end toward the footprint's toe side), prior_rev (opposite); the old
names are in `start_names_c5.json`.

First level of the two-level start selection of the MVP spec (2.4): the normalised violation of a start is max over FL, FW of |M - m_hat| / kappa plus the
excess over the B4 interval [L, U] in units of kappa, kappa = min(tau, k * sigma_nonshared), tau = 2.76 / 1.11 mm (FL / FW; FW: the BW value as a proxy), sigma_nonshared
= hypot(contour, mask, height prior, model) with the model term of the Foot3D SAM calibration (`--sigma-model`, default FL 1.40 / FW 1.35 mm) unless `--no-model`.
A start passes with violation <= 1; B4 pick = the passing start with the smallest TOC residual, none passes: the smallest violation. The second level (TOC
residual) is the pick of the chain.

`--bias` subtracts a bias from the B4 raw estimate (the Foot3D SAM intercepts FL +2.67 / FW +1.35 mm are the candidates; a cross-domain correction, so it is only a
sensitivity row).
"""
import argparse
import json
import os
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_sizes import foot_id, measure_archive  # noqa: E402

QS = ('FL', 'FW')
TAU = dict(FL=2.76, FW=1.11)
STARTS = (('official', 'final'), ('prior_fwd', 'final'), ('prior_rev', 'base'))


def measure(args):
    """{group: {FL, FW, spec_flags}} of the meshes of one archive; a mesh the spec algorithm cannot measure (no foot found: the start fell on its side) is not in the result."""
    zpath, folder, runs = args
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for r in runs:
            try:
                out.update(measure_archive(zpath, folder, [r], tmp))
            except ValueError as e:
                print('cannot measure', folder, r['group'], e, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--b4', required=True, help='b4_run_c5 output directory with direct_measurements.json (main B4 source)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--k', type=float, default=1.0)
    ap.add_argument('--sigma-model', nargs=2, type=float, default=[1.40, 1.35], help='model-error sigma added to the non-shared sigma (FL FW, mm); Foot3D SAM calibration')
    ap.add_argument('--no-model', action='store_true')
    ap.add_argument('--bias', nargs=2, type=float, default=[0.0, 0.0], help='subtracted from the B4 raw FL FW (mm)')
    ap.add_argument('--public-report', default=None)
    ap.add_argument('--reuse', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ms = os.path.join(a.data, 'derived', 'c5', 'multistart')
    runs_all = json.load(open(os.path.join(ms, 'multistart_runs.json')))
    groups = sorted(runs_all)
    runs = [dict(group=g, footedness=runs_all[g]['footedness']) for g in groups]
    b4 = json.load(open(os.path.join(a.b4, 'direct_measurements.json')))
    path = os.path.join(a.out, 'start_sizes.json')
    if a.reuse and os.path.exists(path):
        sizes = json.load(open(path))
    else:
        jobs = [(os.path.join(ms, f'meshes_{lvl}_{s}.zip'), f'{lvl}_{s}', runs) for s, lvl in STARTS]
        with Pool(a.workers) as pool:
            res = pool.map(measure, jobs)
        sizes = {s: {g: {q: res[i][g][q] for q in QS} | dict(flags=res[i][g]['spec_flags']) for g in res[i]} for i, (s, _) in enumerate(STARTS)}
        json.dump(sizes, open(path, 'w'), indent=1)
    names = [s for s, _ in STARTS]
    sm = dict(FL=0.0, FW=0.0) if a.no_model else dict(zip(QS, a.sigma_model))
    bias = dict(zip(QS, a.bias))
    rows = []
    for g in groups:
        d = b4[g]['direct']
        toc = {s: runs_all[g]['starts'][s]['toc_residual_px'] for s in names}
        chain_pick = runs_all[g]['selected']
        row = dict(group=g, foot=foot_id(g), footedness=runs_all[g]['footedness'], toc=toc, chain_pick=chain_pick, b4={}, starts={}, flags=d['qc']['flags'])
        kap = {}
        for q in QS:
            o = d[q]
            m_hat = o['raw_estimate'] - bias[q]
            sig_ns = float(np.hypot(o['sigma_nonshared'], sm[q]))
            kap[q] = min(TAU[q], a.k * sig_ns)
            row['b4'][q] = dict(m_hat=m_hat, lower=o['lower'] - bias[q], upper=o['upper'], hull_upper=o['hull_upper'], sigma_all=o['sigma_all_components'], sigma_nonshared=sig_ns,
                                kappa=kap[q], bounds_only=bool(o['bounds_only']), flags=o['flags'])
        for s in names:
            if g not in sizes[s]:
                continue
            m = {q: sizes[s][g][q] for q in QS}
            viol = 0.0
            for q in QS:
                o = row['b4'][q]
                ex = max(o['lower'] - m[q], m[q] - o['upper'], 0.0) / kap[q]
                viol = max(viol, ex if o['bounds_only'] else max(abs(m[q] - o['m_hat']) / kap[q], ex))
            row['starts'][s] = dict(FL=m['FL'], FW=m['FW'], dFL=m['FL'] - row['b4']['FL']['m_hat'], dFW=m['FW'] - row['b4']['FW']['m_hat'], violation=viol,
                                    in_interval={q: bool(row['b4'][q]['lower'] <= m[q] <= row['b4'][q]['upper']) for q in QS}, flags=sizes[s][g]['flags'])
        ok = [s for s in names if s in row['starts'] and row['starts'][s]['violation'] <= 1.0]
        row['b4_pick'] = min(ok, key=toc.get) if ok else min((s for s in names if s in row['starts']), key=lambda s: row['starts'][s]['violation'])
        row['passes'] = ok
        rows.append(row)
    json.dump(rows, open(os.path.join(a.out, 'c5_start_sizes.json'), 'w'), indent=1, default=float)

    # ---- private per-group table
    L = ['# C5 multistart: size of every start against B4 (SAM masks), per group (private)', '',
         f'B4 reference = raw estimate minus bias ({bias["FL"]:+.2f} / {bias["FW"]:+.2f} mm), kappa = min(tau, {a.k:g} * hypot(sigma_nonshared, sigma_model {sm["FL"]:.2f} / {sm["FW"]:.2f})). '
         'dFL / dFW = start mesh - B4; * in a start cell: pass (violation <= 1); TOC = residual in px.', '',
         '| group | B4 FL / FW [flags] | kappa FL / FW | official dFL / dFW (viol, TOC) | prior_fwd dFL / dFW (viol, TOC) | prior_rev dFL / dFW (viol, TOC) | chain pick | B4 pick |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        cells = []
        for s in names:
            o = r['starts'].get(s)
            cells.append('-' if o is None else f"{o['dFL']:+.1f} / {o['dFW']:+.1f} ({o['violation']:.1f}{'*' if s in r['passes'] else ''}, {r['toc'][s]:.1f})")
        b = r['b4']
        L.append(f"| {r['group']} | {b['FL']['m_hat']:.1f}{' (bounds)' if b['FL']['bounds_only'] else ''} / {b['FW']['m_hat']:.1f}{' (bounds)' if b['FW']['bounds_only'] else ''} "
                 f"[{', '.join(f for f in r['flags'] if not f.startswith('view_pose')) or '-'}] | {b['FL']['kappa']:.2f} / {b['FW']['kappa']:.2f} | " + ' | '.join(cells) + f" | {r['chain_pick']} | {r['b4_pick']} |")
    open(os.path.join(a.out, 'c5_start_sizes.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')

    # ---- pooled (public) numbers
    P = ['# C5 multistart against B4 (pooled over the 12 groups)', '',
         f'B4 = SAM foot + leg masks, raw estimate minus bias {bias["FL"]:+.2f} / {bias["FW"]:+.2f} mm; model sigma {sm["FL"]:.2f} / {sm["FW"]:.2f} mm in kappa; k = {a.k:g}.', '']
    usable = [r for r in rows if not r['b4']['FL']['bounds_only'] and not r['b4']['FW']['bounds_only'] and 'mask_anomaly' not in r['flags']]
    P += [f'Groups with both B4 quantities usable and no mask anomaly: {len(usable)} of {len(rows)}.', '',
          '## Start minus B4 (mm), usable groups', '', '| start | n | FL mean / median abs / max abs | FW mean / median abs / max abs | start inside the B4 interval (FL / FW) | passes (violation <= 1) |', '|---|---:|---|---|---|---:|']
    for s in names:
        rr = [r for r in usable if s in r['starts']]
        if not rr:
            continue
        dl = np.array([r['starts'][s]['dFL'] for r in rr])
        dw = np.array([r['starts'][s]['dFW'] for r in rr])
        P.append(f"| {s} | {len(rr)} | {dl.mean():+.2f} / {np.median(np.abs(dl)):.2f} / {np.abs(dl).max():.2f} | {dw.mean():+.2f} / {np.median(np.abs(dw)):.2f} / {np.abs(dw).max():.2f} | "
                 f"{sum(r['starts'][s]['in_interval']['FL'] for r in rr)} / {sum(r['starts'][s]['in_interval']['FW'] for r in rr)} | {sum(s in r['passes'] for r in rr)} |")
    P += ['', '## Which start does each rule pick', '', '| rule | official | prior_fwd | prior_rev | agrees with the chain pick |', '|---|---:|---:|---:|---:|']
    for lab, key in (('TOC residual (chain pick)', 'chain_pick'), ('B4 first level, then TOC', 'b4_pick')):
        cnt = {s: sum(r[key] == s for r in rows) for s in names}
        P.append(f"| {lab} | {cnt['official']} | {cnt['prior_fwd']} | {cnt['prior_rev']} | {sum(r[key] == r['chain_pick'] for r in rows)} of {len(rows)} |")
    nobody = sum(not r['passes'] for r in rows)
    P += ['', f'Groups in which no start passes the first level: {nobody} of {len(rows)}.', '']
    # same-foot SD of the picks, official-only and prior_fwd-only (no truth needed)

    def foot_sd(vals_by_group, q):
        feet = {}
        for g, v in vals_by_group.items():
            feet.setdefault(foot_id(g), []).append(v[q])
        num = sum((len(v) - 1) * np.var(v, ddof=1) for v in feet.values() if len(v) > 1)
        dof = sum(len(v) - 1 for v in feet.values() if len(v) > 1)
        return float(np.sqrt(num / dof)) if dof else float('nan'), dof
    P += ['## Same-foot SD of the sizes (pooled within-foot SD, mm; no truth needed)', '', '| selection | FL | FW |', '|---|---|---|']
    cand = {'official only': {r['group']: r['starts']['official'] for r in rows}, 'prior_fwd only': {r['group']: r['starts']['prior_fwd'] for r in rows},
            'chain pick (TOC)': {r['group']: r['starts'][r['chain_pick']] for r in rows if r['chain_pick'] in r['starts']},
            'B4 pick': {r['group']: r['starts'][r['b4_pick']] for r in rows}}
    for lab, v in cand.items():
        sl, dof = foot_sd(v, 'FL')
        sw, _ = foot_sd(v, 'FW')
        P.append(f'| {lab} | {sl:.2f} (dof {dof}) | {sw:.2f} |')
    sd_b4 = {q: foot_sd({r['group']: {q: r['b4'][q]['m_hat']} for r in usable}, q)[0] for q in QS}
    P.append(f"| B4 itself (usable groups) | {sd_b4['FL']:.2f} | {sd_b4['FW']:.2f} |")
    open(os.path.join(a.out, 'c5_start_sizes_pooled.md'), 'w', encoding='utf-8').write('\n'.join(P) + '\n')
    if a.public_report:
        open(a.public_report, 'w', encoding='utf-8').write('\n'.join(P) + '\n')
    print('\n'.join(P))


if __name__ == '__main__':
    main()
