"""C3 recheck against the biased Foot3D length reference (CPU, `c3_foot3d/results_c3.json` and the per-view photo positions of `foot3d_ref_split.py`).

The dataset's photographs show the toe 2.7 mm outside the scan outline (`reports/Foot3D_参考一致性拆分.md`), so the Foot3D |FL error| carries a reference part.  The C3 rank result (Chamfer ranking against
joint-pass ranking, tau_b = -0.91) used the joint pass of |FL| <= 2 mm and |FW| <= min(2 mm, 2 %).  This script repeats `c3_rank_bootstrap.py` with other size quantities, everything else the same
(same Chamfer, same scene bootstrap, 10 000 draws, seed 0, so the first variant reproduces the old numbers):

    orig       |FL|, |FW|, max, joint pass                                        (as before)
    a_fw       |FW| and the FW pass alone (FL left out)
    a_girth    |BG|, |IG|, |IG_GB| (continuous only; exploratory on Foot3D, BG stability and the loading state of the scans are not established)
    b_case     FL error against FL_GT + the toe gap of the same case (case mean of the photo toe position, `case_means(views, 'photo', 'toe')`)
    b_mean     FL error against FL_GT + the mean of the 14 case toe gaps (re-estimated from the scenes of every bootstrap draw)
    b_case_th  as b_case with the heel gap of the case added (sensitivity: FL gap = toe gap + heel gap)

b_*: |FL'| = |FL_fit - FL_GT - gap|, max(|FL'|, |FW|), joint pass' = |FL'| <= 2 mm and the FW pass.  Per variant: tau_b and rho of the Chamfer against each quantity (each method, the three non-COLMAP methods merged,
all four merged) with 95 % scene-bootstrap intervals, the tau_b inside the methods, the method rankings (mean Chamfer against mean quantity and against pass count) with bootstrap interval, share of draws with
tau_b <= 0 and share of draws in which the Chamfer-best method is not the size-best one, Wilson intervals of the pass counts.  A sweep over a constant length offset (0 ... 3.5 mm) shows how the joint-pass ranking moves.

    python scripts/c3_rank_recheck.py --results <results_c3.json> --views <ref_split_views.json> --out-dir <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from c3_rank_bootstrap import METHODS, N_BOOT, SEED, chamfer_of, groups, pct, rho, tau_b, wilson
from foot3d_ref_split import case_means

SWEEP_MM = (0.0, 1.0, 2.0, 2.63, 3.0, 3.5)
PAIRS = [(i, j) for i in range(len(METHODS)) for j in range(i + 1, len(METHODS))]
VARIANTS = ['orig', 'a_fw', 'a_girth', 'b_case', 'b_mean', 'b_case_th']
TEXT = dict(orig='orig: FL against the scan (as in 14.1)', a_fw='(a) FW only', a_girth='(a) girths only (exploratory)', b_case='(b1) FL minus the toe gap of the case',
            b_mean='(b2) FL minus the mean toe gap', b_case_th='(b1′) FL minus toe gap + heel gap of the case')
QTEXT = dict(abs_FL='|FL error|', abs_FW='|FW error|', max_abs='max(|FL|, |FW|)', joint_pass='joint pass (0/1)', fw_pass='FW pass (0/1)', abs_BG='|BG error|', abs_IG='|IG error|', abs_IG_GB='|IG_GB error|')
QUANT = dict(orig=['abs_FL', 'abs_FW', 'max_abs', 'joint_pass'], a_fw=['abs_FW', 'fw_pass'], a_girth=['abs_BG', 'abs_IG', 'abs_IG_GB'],
             b_case=['abs_FL', 'max_abs', 'joint_pass'], b_mean=['abs_FL', 'max_abs', 'joint_pass'], b_case_th=['abs_FL', 'max_abs', 'joint_pass'])
# method rankings: (label, quantity, 'mean' = lower is better | 'pass' = more passes is better)
RANKS = dict(orig=[('|FL|', 'abs_FL', 'mean'), ('joint pass', 'joint_pass', 'pass')], a_fw=[('|FW|', 'abs_FW', 'mean'), ('FW pass', 'fw_pass', 'pass')],
             a_girth=[('|BG|', 'abs_BG', 'mean'), ('|IG|', 'abs_IG', 'mean'), ('|IG_GB|', 'abs_IG_GB', 'mean')],
             b_case=[('|FL′|', 'abs_FL', 'mean'), ('joint pass′', 'joint_pass', 'pass')], b_mean=[('|FL′|', 'abs_FL', 'mean'), ('joint pass′', 'joint_pass', 'pass')],
             b_case_th=[('|FL′|', 'abs_FL', 'mean'), ('joint pass′', 'joint_pass', 'pass')])


class Data:
    """arrays (methods, scenes) of the Chamfer and of the signed / absolute errors, the FW tolerance and the toe and heel gap of the scenes"""

    def __init__(self, rows, kind, views):
        self.sids = [r['sid'] for r in rows]
        self.C = np.array([[chamfer_of(r, m, kind) for r in rows] for m in METHODS])
        self.sFL = np.array([[r[m]['FL'] - r['GT']['FL'] for r in rows] for m in METHODS])
        self.eFW = np.array([[abs(r[m]['FW'] - r['GT']['FW']) for r in rows] for m in METHODS])
        self.eGirth = {k: np.array([[abs(r[m][k] - r['GT'][k]) for r in rows] for m in METHODS]) for k in ('BG', 'IG', 'IG_GB')}
        self.tolW = np.array([min(2.0, 0.02 * r['GT']['FW']) for r in rows])
        toe, heel = case_means(views, 'photo', 'toe'), case_means(views, 'photo', 'heel')
        self.toe = np.array([toe[s] for s in self.sids])
        self.heel_missing = [s for s in self.sids if s not in heel]            # no photo heel position in any view: the mean of the other cases stands in
        hm = float(np.mean(list(heel.values())))
        self.heel = np.array([heel.get(s, hm) for s in self.sids])

    def offset(self, mode, idx, const=None):
        """length offset of the reference, (draws, n) for the scenes idx (draws, n)"""
        if const is not None:
            return np.full(idx.shape, float(const))
        if mode == 'b_case':
            return self.toe[idx]
        if mode == 'b_case_th':
            return self.toe[idx] + self.heel[idx]
        if mode == 'b_mean':
            return np.repeat(self.toe[idx].mean(1, keepdims=True), idx.shape[1], axis=1)       # re-estimated in every draw
        return np.zeros(idx.shape)

    def quantities(self, variant, idx, const=None):
        """dict of arrays (methods, draws, n) for the scenes idx (draws, n)"""
        eFW = self.eFW[:, idx]
        tol = self.tolW[idx]
        sFL = self.sFL[:, idx] - self.offset(variant, idx, const)[None]
        eFL = np.abs(sFL)
        fw_ok = eFW <= tol[None]
        return dict(abs_FL=eFL, abs_FW=eFW, max_abs=np.maximum(eFL, eFW), joint_pass=((eFL <= 2.0) & fw_ok).astype(float), fw_pass=fw_ok.astype(float),
                    **{f'abs_{k}': v[:, idx] for k, v in self.eGirth.items()})


def chamfer_at(D, idx):
    return D.C[:, idx]


def rank_stats(Cm, Qm, how):
    """Cm (methods, draws, n), Qm same -> per draw the method means, tau_b of the rankings (Chamfer bad = high; size bad = high for 'mean', low for 'pass') and the best sets"""
    mC = Cm.mean(2).T
    s = Qm.mean(2).T if how == 'mean' else Qm.sum(2).T
    sbad = s if how == 'mean' else -s
    t = tau_b(mC, sbad)
    bestC = mC == mC.min(1, keepdims=True)
    bestS = sbad == sbad.min(1, keepdims=True)
    pair = np.stack([np.sign(mC[:, i] - mC[:, j]) * np.sign(sbad[:, i] - sbad[:, j]) for i, j in PAIRS], 1)      # +1: the two rankings order the pair alike, -1: opposite, 0: a tie on one side
    return dict(tau=t, differ=~(bestC & bestS).any(1), bestC=bestC, bestS=bestS, mC=mC, s=s, pair=pair)


def run_variant(D, variant, boot, const=None):
    n = len(D.sids)
    idx0 = np.arange(n)[None, :]
    Q0 = D.quantities(variant, idx0, const)
    Qb = D.quantities(variant, boot, const)
    out = dict(groups={}, rankings={}, pass_counts={})
    for gname, gi in groups():
        g = {}
        for qk in QUANT[variant]:
            x = np.concatenate([D.C[i][None] for i in gi], axis=1).reshape(1, -1)
            y = np.concatenate([Q0[qk][i] for i in gi], axis=1).reshape(1, -1)
            xb = np.concatenate([D.C[i][boot] for i in gi], axis=1)
            yb = np.concatenate([Qb[qk][i] for i in gi], axis=1)
            t0, r0 = float(tau_b(x, y)[0]), float(rho(x, y)[0])
            tb, rb = tau_b(xb, yb), rho(xb, yb)
            within = None
            if len(gi) > 1:
                cx = lambda z, k: (z.reshape(len(z), len(gi), k) - z.reshape(len(z), len(gi), k).mean(2, keepdims=True)).reshape(len(z), -1)
                w0 = float(tau_b(cx(x, n), cx(y, n))[0])
                wb = tau_b(cx(xb, n), cx(yb, n))
                within = dict(tau_b=None if not np.isfinite(w0) else w0, tau_b_ci95=pct(wb))
            ok = np.isfinite(tb)
            g[qk] = dict(within_method=within, tau_b=None if not np.isfinite(t0) else t0, tau_b_ci95=pct(tb), spearman=None if not np.isfinite(r0) else r0, spearman_ci95=pct(rb),
                         share_boot_tau_le_0=float((tb[ok] <= 0).mean()) if ok.any() else None)
        out['groups'][gname] = dict(n=int(len(gi) * n), quantities=g)
    for label, qk, how in RANKS[variant]:
        b0 = rank_stats(D.C[:, idx0], Q0[qk], how)
        bb = rank_stats(D.C[:, boot], Qb[qk], how)
        ok = np.isfinite(bb['tau'])
        out['rankings'][qk] = dict(label=label, how=how, mean_chamfer=b0['mC'][0].tolist(), size=b0['s'][0].tolist(), tau=None if not np.isfinite(b0['tau'][0]) else float(b0['tau'][0]),
                                   tau_ci95=pct(bb['tau']), share_boot_tau_le_0=float((bb['tau'][ok] <= 0).mean()) if ok.any() else None, share_boot_defined=float(ok.mean()),
                                   share_boot_chamfer_best_ne_size_best=float(bb['differ'].mean()), share_boot_size_best_moves=float((bb['bestS'] != b0['bestS']).any(1).mean()),
                                   share_boot_chamfer_best_moves=float((bb['bestC'] != b0['bestC']).any(1).mean()), chamfer_best_is_size_best_at_base=bool(not b0['differ'][0]),
                                   rank_chamfer=rankdata(b0['mC'][0]).tolist(), rank_size=rankdata(b0['s'][0] if how == 'mean' else -b0['s'][0]).tolist(),
                                   pairs={f'{METHODS[i]} vs {METHODS[j]}': dict(base=int(b0['pair'][0, k]), share_opposite=float((bb['pair'][:, k] < 0).mean()), share_alike=float((bb['pair'][:, k] > 0).mean()))
                                          for k, (i, j) in enumerate(PAIRS)})
    for qk in ('joint_pass', 'fw_pass'):
        if qk in Q0:
            out['pass_counts'][qk] = {m: dict(count=int(Q0[qk][i].sum()), n=n, wilson95_pct=wilson(int(Q0[qk][i].sum()), n)) for i, m in enumerate(METHODS)}
    if variant in ('b_case', 'b_mean', 'b_case_th', 'orig'):
        e = np.abs(D.sFL - D.offset(variant, idx0, const)[0][None])
        out['mean_abs_FL'] = {m: float(e[i].mean()) for i, m in enumerate(METHODS)}
        out['signed_FL'] = {m: float((D.sFL[i] - D.offset(variant, idx0, const)[0]).mean()) for i, m in enumerate(METHODS)}
        out['FL_le_2'] = {m: int((e[i] <= 2.0).sum()) for i, m in enumerate(METHODS)}
    return out


def sweep(D, boot):
    """joint-pass ranking against Chamfer for a constant length offset, bootstrap draws shared with the variants"""
    n = len(D.sids)
    idx0 = np.arange(n)[None, :]
    rows = []
    for c in SWEEP_MM:
        Q0 = D.quantities('const', idx0, c)
        Qb = D.quantities('const', boot, c)
        b0, bb = rank_stats(D.C[:, idx0], Q0['joint_pass'], 'pass'), rank_stats(D.C[:, boot], Qb['joint_pass'], 'pass')
        f0, fb = rank_stats(D.C[:, idx0], Q0['abs_FL'], 'mean'), rank_stats(D.C[:, boot], Qb['abs_FL'], 'mean')
        ok, okf = np.isfinite(bb['tau']), np.isfinite(fb['tau'])
        rows.append(dict(offset_mm=c, joint_pass=Q0['joint_pass'].sum(2)[:, 0].astype(int).tolist(), FL_le_2=(Q0['abs_FL'][:, 0] <= 2).sum(1).astype(int).tolist(), mean_abs_FL=Q0['abs_FL'].mean(2)[:, 0].tolist(),
                         tau_pass=None if not np.isfinite(b0['tau'][0]) else float(b0['tau'][0]), tau_pass_ci95=pct(bb['tau']), share_tau_pass_le_0=float((bb['tau'][ok] <= 0).mean()),
                         share_best_differs_pass=float(bb['differ'].mean()), tau_FL=None if not np.isfinite(f0['tau'][0]) else float(f0['tau'][0]), tau_FL_ci95=pct(fb['tau']),
                         share_tau_FL_le_0=float((fb['tau'][okf] <= 0).mean())))
    return rows


def md_variant(v, res, n):
    f = lambda x: 'n/a' if x is None else f'{x:+.2f}'
    ci = lambda c: 'n/a' if c[0] is None else f'{c[0]:+.2f}..{c[1]:+.2f}'
    L = [f'## {TEXT[v]}', '']
    if v != 'a_girth' and 'signed_FL' in res:
        L += ['| method | mean FL error after the offset | mean abs | FL <= 2 mm |', '|---|---|---|---|'] + [f"| {m} | {res['signed_FL'][m]:+.2f} | {res['mean_abs_FL'][m]:.2f} | {res['FL_le_2'][m]} / {n} |" for m in METHODS] + ['']
    for gname, gd in res['groups'].items():
        merged = gname.endswith('merged')
        L += [f'**{gname}** (n = {gd["n"]})', '', '| Chamfer against | tau_b | tau_b 95 % | rho | rho 95 % | boot draws with tau_b <= 0 |' + (' tau_b inside the methods (95 %) |' if merged else ''), '|---|---|---|---|---|---|' + ('---|' if merged else '')]
        for qk, q in gd['quantities'].items():
            s = q['share_boot_tau_le_0']
            L.append(f"| {QTEXT[qk]} | {f(q['tau_b'])} | {ci(q['tau_b_ci95'])} | {f(q['spearman'])} | {ci(q['spearman_ci95'])} | {'n/a' if s is None else f'{100 * s:.0f} %'} |"
                     + ((' n/a |' if q['within_method']['tau_b'] is None else f" {q['within_method']['tau_b']:+.2f} ({ci(q['within_method']['tau_b_ci95'])}) |") if q['within_method'] else ''))
        L.append('')
    L += ['**Method rankings**', '', '| method | mean Chamfer | ' + ' | '.join(f"{r['label']} ({'mean' if r['how'] == 'mean' else 'count'}) | rank" for r in res['rankings'].values()) + ' |', '|---|---|' + '---|---|' * len(res['rankings'])]
    for i, m in enumerate(METHODS):
        first = next(iter(res['rankings'].values()))
        L.append(f"| {m} | {first['mean_chamfer'][i]:.2f} | " + ' | '.join((f"{r['size'][i]:.2f}" if r['how'] == 'mean' else f"{int(r['size'][i])} / {n}") + f" | {r['rank_size'][i]:.1f}" for r in res['rankings'].values()) + ' |')
    L += ['']
    for r in res['rankings'].values():
        s = r['share_boot_tau_le_0']
        L.append(f"- Chamfer ranking against {r['label']} ranking: tau_b {f(r['tau'])} (bootstrap {ci(r['tau_ci95'])}); draws with tau_b <= 0: {'n/a' if s is None else f'{100 * s:.0f} %'} (tau_b defined in {100 * r['share_boot_defined']:.0f} % of the draws); "
                 f"Chamfer-best method is not the {r['label']}-best one in {100 * r['share_boot_chamfer_best_ne_size_best']:.0f} % of the draws (best method leaves its full-sample choice in {100 * r['share_boot_size_best_moves']:.0f} % by {r['label']}, {100 * r['share_boot_chamfer_best_moves']:.0f} % by Chamfer).")
    L += ['', 'Pairs of methods: share of the bootstrap draws in which the mean-Chamfer ordering of the pair is opposite to the size ordering / the same (the rest: a tie on one side), at the full sample in brackets (- opposite, + alike, 0 tie).', '',
          '| pair | ' + ' | '.join(r['label'] for r in res['rankings'].values()) + ' |', '|---|' + '---|' * len(res['rankings'])]
    for k in next(iter(res['rankings'].values()))['pairs']:
        L.append(f'| {k} | ' + ' | '.join(f"{100 * r['pairs'][k]['share_opposite']:.0f} % / {100 * r['pairs'][k]['share_alike']:.0f} % ({'-+'[r['pairs'][k]['base'] > 0] if r['pairs'][k]['base'] else '0'})" for r in res['rankings'].values()) + ' |')
    if res['pass_counts']:
        L += ['', '| method | ' + ' | '.join(('joint pass' if k == 'joint_pass' else 'FW pass') + ' (Wilson 95 %)' for k in res['pass_counts']) + ' |', '|---|' + '---|' * len(res['pass_counts'])]
        for m in METHODS:
            L.append(f'| {m} | ' + ' | '.join(f"{c[m]['count']} / {n} ({c[m]['wilson95_pct'][0]:.1f}-{c[m]['wilson95_pct'][1]:.1f} %)" for c in res['pass_counts'].values()) + ' |')
    return L + ['']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', required=True)
    ap.add_argument('--views', required=True, help='ref_split_views.json of foot3d_ref_split.py (photo positions per view)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--chamfer', default='icp', choices=['icp', 'plain', 'p2s'])
    a = ap.parse_args()
    rows = sorted([r for r in json.loads(Path(a.results).read_text())['rows'] if r.get('GT')], key=lambda r: r['sid'])
    D = Data(rows, a.chamfer, json.loads(Path(a.views).read_text()))
    n = len(D.sids)
    boot = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
    out = dict(chamfer=a.chamfer, n_scenes=n, sids=D.sids, n_boot=N_BOOT, seed=SEED, toe_gap_case=dict(zip(D.sids, D.toe.tolist())), heel_gap_case=dict(zip(D.sids, D.heel.tolist())),
               toe_gap_mean=float(D.toe.mean()), heel_gap_mean=float(D.heel.mean()), heel_gap_missing_cases=D.heel_missing, corr_signed_FL_vs_toe_gap={m: float(np.corrcoef(D.sFL[i], D.toe)[0, 1]) for i, m in enumerate(METHODS)}, variants={})
    for v in VARIANTS:
        out['variants'][v] = run_variant(D, v, boot)
    out['sweep'] = sweep(D, boot)
    (Path(a.out_dir) / 'rank_recheck.json').write_text(json.dumps(out, indent=1))
    L = ['# C3 recheck: Chamfer ranking against size rankings without the biased FL reference', '',
         f'{n} scenes x {len(METHODS)} methods; Chamfer {a.chamfer}; 95 % percentile intervals of {N_BOOT} scene-bootstrap draws (seed {SEED}, the same draws in every variant).  Toe gap of the 14 cases (photo toe position against the scan outline, case mean): '
         f'mean {out["toe_gap_mean"]:+.2f} mm, range {D.toe.min():+.2f}..{D.toe.max():+.2f}; heel gap mean {out["heel_gap_mean"]:+.2f} mm.  Correlation of the signed FL error with the case toe gap: '
         + ', '.join(f'{m} {c:+.2f}' for m, c in out['corr_signed_FL_vs_toe_gap'].items()) + '.', '']
    for v in VARIANTS:
        L += md_variant(v, out['variants'][v], n)
    L += ['## Sweep over a constant length offset (joint-pass ranking and |FL′| ranking against the Chamfer ranking)', '', '| offset | joint pass (FOUND/FOCUS_O/FOCUS_SFM/COLMAP) | FL′ <= 2 mm | tau_b joint pass (95 %) | draws <= 0 | Chamfer-best differs | tau_b |FL′| (95 %) | draws <= 0 |', '|---|---|---|---|---|---|---|---|']
    f = lambda x: 'n/a' if x is None else f'{x:+.2f}'
    for r in out['sweep']:
        L.append(f"| {r['offset_mm']:.2f} | {'/'.join(map(str, r['joint_pass']))} | {'/'.join(map(str, r['FL_le_2']))} | {f(r['tau_pass'])} ({f(r['tau_pass_ci95'][0])}..{f(r['tau_pass_ci95'][1])}) | {100 * r['share_tau_pass_le_0']:.0f} % | "
                 f"{100 * r['share_best_differs_pass']:.0f} % | {f(r['tau_FL'])} ({f(r['tau_FL_ci95'][0])}..{f(r['tau_FL_ci95'][1])}) | {100 * r['share_tau_FL_le_0']:.0f} % |")
    (Path(a.out_dir) / 'rank_recheck.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
