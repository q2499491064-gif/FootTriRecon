"""C3: rank correlation of the Chamfer distance with the size errors, bootstrap by scene, and flips of the method ranking (CPU, uses `c3_foot3d/results_c3.json` only).

Per mesh (14 scenes x 4 methods): Chamfer = the ICP-aligned point-to-point mean of `run_c3_eval.py` (`<method>_chamfer_icp.mean`; `--chamfer plain|p2s` for the other two), |FL error|, |FW error|,
max of the two, and the joint-pass indicator (|FL error| <= 2 mm and |FW error| <= min(2 mm, 2 % of the GT FW)).  Groups: each method (n = 14), the three non-COLMAP methods merged (n = 42),
all four merged (n = 56).  Kendall tau_b and Spearman rho of the Chamfer against each of the four quantities, with 95 % percentile intervals of a bootstrap by scene (14 scenes redrawn with
replacement, a drawn scene brings all its methods, so the merged groups stay paired; 10 000 draws, seed 0).  Method rankings (mean Chamfer, mean |FL error|, joint-pass count) with their tau_b, and in the
bootstrap the share of draws in which the Chamfer-best method is not the size-best one and the share with tau_b <= 0 between the two rankings.  Wilson intervals of the pass counts.

    python scripts/c3_rank_bootstrap.py --results <results_c3.json> --out-dir <dir> [--chamfer icp|plain|p2s]
"""
import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

METHODS = ['FOUND', 'FOCUS_O', 'FOCUS_SFM', 'COLMAP']
QUANTITIES = [('abs_FL', '|FL error|'), ('abs_FW', '|FW error|'), ('max_abs', 'max(|FL|, |FW|)'), ('joint_pass', 'joint pass (0/1)')]
N_BOOT = 10000
SEED = 0


def chamfer_of(row, meth, kind):
    if kind == 'icp':
        return row[meth + '_chamfer_icp']['mean']
    if kind == 'p2s':
        return row[meth + '_chamfer_icp']['p2s']['mean']
    return row[meth + '_chamfer']['mean']


def build(rows, kind):
    sids = [r['sid'] for r in rows]
    C = np.array([[chamfer_of(r, m, kind) for r in rows] for m in METHODS])
    eFL = np.array([[abs(r[m]['FL'] - r['GT']['FL']) for r in rows] for m in METHODS])
    eFW = np.array([[abs(r[m]['FW'] - r['GT']['FW']) for r in rows] for m in METHODS])
    tolW = np.array([min(2.0, 0.02 * r['GT']['FW']) for r in rows])
    Q = {'abs_FL': eFL, 'abs_FW': eFW, 'max_abs': np.maximum(eFL, eFW), 'joint_pass': ((eFL <= 2.0) & (eFW <= tolW)).astype(float)}
    return sids, C, Q, dict(FL=(eFL <= 2.0), FW=(eFW <= tolW))


def tau_b(x, y, chunk=500):
    """Kendall tau_b of the rows of x, y (draws, n) -> (draws,); NaN when one side is constant."""
    out = np.empty(len(x))
    for a in range(0, len(x), chunk):
        xs, ys = x[a:a + chunk], y[a:a + chunk]
        sx = np.sign(xs[:, :, None] - xs[:, None, :])
        sy = np.sign(ys[:, :, None] - ys[:, None, :])
        num = (sx * sy).sum((1, 2))
        den = np.sqrt((sx * sx).sum((1, 2)) * (sy * sy).sum((1, 2)))
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a:a + chunk] = np.where(den > 0, num / den, np.nan)
    return out


def rho(x, y):
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (rx * ry).sum(1) / den, np.nan)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))]


def pct(a):
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def groups():
    ix = {m: i for i, m in enumerate(METHODS)}
    return [(m, [ix[m]]) for m in METHODS] + [('3 non-COLMAP merged', [ix[m] for m in METHODS[:3]]), ('all 4 merged', list(range(4)))]


def rank_taus(C, Q, idx):
    """tau_b between method rankings; idx (draws, 14): scenes drawn -> (draws, 4) means -> tau of Chamfer vs |FL| and vs joint pass (bad = low pass count), plus the best-method sets."""
    mC = C[:, idx].mean(2).T
    mFL = Q['abs_FL'][:, idx].mean(2).T
    pas = Q['joint_pass'][:, idx].sum(2).T
    t_fl = tau_b(mC, mFL)
    t_pass = tau_b(mC, -pas)
    bestC = mC == mC.min(1, keepdims=True)
    bestFL = mFL == mFL.min(1, keepdims=True)
    bestPass = pas == pas.max(1, keepdims=True)
    differ_fl = ~(bestC & bestFL).any(1)
    differ_pass = ~(bestC & bestPass).any(1)
    return dict(tau_chamfer_vs_FL=t_fl, tau_chamfer_vs_pass=t_pass, differ_fl=differ_fl, differ_pass=differ_pass, bestC=bestC, bestFL=bestFL, bestPass=bestPass), (mC, mFL, pas)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--chamfer', default='icp', choices=['icp', 'plain', 'p2s'])
    ap.add_argument('--no-figure', action='store_true')
    a = ap.parse_args()
    rows = sorted([r for r in json.loads(Path(a.results).read_text())['rows'] if r.get('GT')], key=lambda r: r['sid'])
    sids, C, Q, P = build(rows, a.chamfer)
    n = len(sids)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, n, (N_BOOT, n))
    out = dict(chamfer=a.chamfer, n_scenes=n, sids=sids, n_boot=N_BOOT, seed=SEED, groups={}, rankings={}, pass_counts={})
    for gname, gi in groups():
        g = {}
        for qk, _ in QUANTITIES:
            x = C[gi].reshape(1, -1)
            y = Q[qk][gi].reshape(1, -1)
            t0, r0 = float(tau_b(x, y)[0]), float(rho(x, y)[0])
            # bootstrap by scene: the drawn scenes bring all their methods in the group
            xb = np.concatenate([C[i][boot] for i in gi], axis=1)
            yb = np.concatenate([Q[qk][i][boot] for i in gi], axis=1)
            tb, rb = tau_b(xb, yb), rho(xb, yb)
            within = None
            if len(gi) > 1:    # method means removed from both sides, redrawn scene by scene: what is left is the relation inside the methods
                cx = lambda z, k: (z.reshape(len(z), len(gi), k) - z.reshape(len(z), len(gi), k).mean(2, keepdims=True)).reshape(len(z), -1)
                w0 = float(tau_b(cx(x, n), cx(y, n))[0])
                wb = tau_b(cx(xb, n), cx(yb, n))
                within = dict(tau_b=None if not np.isfinite(w0) else w0, tau_b_ci95=pct(wb))
            g[qk] = dict(within_method=within, tau_b=None if not np.isfinite(t0) else t0, tau_b_ci95=pct(tb), spearman=None if not np.isfinite(r0) else r0, spearman_ci95=pct(rb),
                         share_boot_defined=float(np.isfinite(tb).mean()), share_boot_tau_le_0=float((tb[np.isfinite(tb)] <= 0).mean()) if np.isfinite(tb).any() else None)
        out['groups'][gname] = dict(n=int(len(gi) * n), quantities=g)
    # method rankings
    idx0 = np.arange(n)[None, :]
    base, (mC, mFL, pas) = rank_taus(C, Q, idx0)
    resb, _ = rank_taus(C, Q, boot)
    out['rankings'] = dict(methods=METHODS, mean_chamfer=mC[0].tolist(), mean_abs_FL=mFL[0].tolist(), joint_pass=pas[0].astype(int).tolist(),
                           rank_chamfer=rankdata(mC[0]).tolist(), rank_abs_FL=rankdata(mFL[0]).tolist(), rank_joint_pass=rankdata(-pas[0]).tolist(),
                           tau_chamfer_vs_FL=float(base['tau_chamfer_vs_FL'][0]), tau_chamfer_vs_pass=float(base['tau_chamfer_vs_pass'][0]),
                           boot_tau_chamfer_vs_FL_ci95=pct(resb['tau_chamfer_vs_FL']), boot_tau_chamfer_vs_pass_ci95=pct(resb['tau_chamfer_vs_pass']),
                           share_boot_chamfer_best_ne_FL_best=float(resb['differ_fl'].mean()), share_boot_chamfer_best_ne_pass_best=float(resb['differ_pass'].mean()),
                           share_boot_tau_vs_FL_le_0=float((resb['tau_chamfer_vs_FL'][np.isfinite(resb['tau_chamfer_vs_FL'])] <= 0).mean()),
                           share_boot_tau_vs_pass_le_0=float((resb['tau_chamfer_vs_pass'][np.isfinite(resb['tau_chamfer_vs_pass'])] <= 0).mean()),
                           share_boot_chamfer_best_moves=float((resb['bestC'] != base['bestC']).any(1).mean()), share_boot_FL_best_moves=float((resb['bestFL'] != base['bestFL']).any(1).mean()),
                           share_boot_pass_best_moves=float((resb['bestPass'] != base['bestPass']).any(1).mean()),
                           chamfer_best_is_size_best_at_base=dict(FL=bool(not base['differ_fl'][0]), pass_count=bool(not base['differ_pass'][0])))
    for i, m in enumerate(METHODS):
        out['pass_counts'][m] = {k: dict(count=int(v[i].sum()), n=n, wilson95_pct=wilson(int(v[i].sum()), n))
                                 for k, v in (('FL_le_2', P['FL']), ('FW_le_min2_2pct', P['FW']), ('both', P['FL'] & P['FW']))}
    (Path(a.out_dir) / 'rank_bootstrap.json').write_text(json.dumps(out, indent=1))
    L = [f'# C3: rank correlation of the Chamfer with the size errors, bootstrap by scene', '',
         f'{n} scenes x {len(METHODS)} methods from `results_c3.json`.  Chamfer: {"ICP-aligned point-to-point mean" if a.chamfer == "icp" else ("ICP-aligned point-to-surface mean" if a.chamfer == "p2s" else "unaligned point-to-point mean")}.  '
         f'tau_b: Kendall (ties corrected); rho: Spearman; intervals: 95 % percentile of {N_BOOT} bootstrap draws by scene (seed {SEED}; merged groups keep the scenes paired).  A cell "n/a": one side constant.', '']
    for gname, gd in out['groups'].items():
        L += [f'**{gname}** (n = {gd["n"]})', '', '| Chamfer against | tau_b | tau_b 95 % | rho | rho 95 % | boot draws with tau_b <= 0 |' + (' tau_b inside the methods (95 %) |' if gname.endswith('merged') else ''), '|---|---|---|---|---|---|' + ('---|' if gname.endswith('merged') else '')]
        for qk, ql in QUANTITIES:
            q = gd['quantities'][qk]
            f = lambda v: 'n/a' if v is None else f'{v:+.2f}'
            ci = lambda c: 'n/a' if c[0] is None else f'{c[0]:+.2f}..{c[1]:+.2f}'
            s = q['share_boot_tau_le_0']
            L.append(f"| {ql} | {f(q['tau_b'])} | {ci(q['tau_b_ci95'])} | {f(q['spearman'])} | {ci(q['spearman_ci95'])} | {'n/a' if s is None else f'{100 * s:.0f} %'} |" + ((' n/a |' if q['within_method']['tau_b'] is None else f" {q['within_method']['tau_b']:+.2f} ({ci(q['within_method']['tau_b_ci95'])}) |") if q['within_method'] else ''))
        L.append('')
    rk = out['rankings']
    L += ['**Method rankings**', '', '| method | mean Chamfer | rank | mean abs FL error | rank | joint pass | rank |', '|---|---|---|---|---|---|---|']
    for i, m in enumerate(METHODS):
        L.append(f"| {m} | {rk['mean_chamfer'][i]:.2f} | {rk['rank_chamfer'][i]:.0f} | {rk['mean_abs_FL'][i]:.2f} | {rk['rank_abs_FL'][i]:.0f} | {rk['joint_pass'][i]} / {n} | {rk['rank_joint_pass'][i]:.1f} |")
    L += ['', f"tau_b between the Chamfer ranking and the |FL| ranking {rk['tau_chamfer_vs_FL']:+.2f} (bootstrap {rk['boot_tau_chamfer_vs_FL_ci95'][0]:+.2f}..{rk['boot_tau_chamfer_vs_FL_ci95'][1]:+.2f}); with the joint-pass ranking {rk['tau_chamfer_vs_pass']:+.2f} "
          f"({rk['boot_tau_chamfer_vs_pass_ci95'][0]:+.2f}..{rk['boot_tau_chamfer_vs_pass_ci95'][1]:+.2f}).  Bootstrap draws in which the Chamfer-best method is not the |FL|-best one: {100 * rk['share_boot_chamfer_best_ne_FL_best']:.0f} %, not the joint-pass-best one: "
          f"{100 * rk['share_boot_chamfer_best_ne_pass_best']:.0f} %; draws with tau_b <= 0: {100 * rk['share_boot_tau_vs_FL_le_0']:.0f} % (|FL|), {100 * rk['share_boot_tau_vs_pass_le_0']:.0f} % (joint pass).  "
          f"For scale, the share of draws in which the best method moves away from its full-sample choice: by Chamfer {100 * rk['share_boot_chamfer_best_moves']:.0f} %, by |FL| {100 * rk['share_boot_FL_best_moves']:.0f} %, by joint-pass count {100 * rk['share_boot_pass_best_moves']:.0f} %.", '',
          '**Pass counts with Wilson 95 % intervals** (percent of the 14 scenes)', '', '| method | FL <= 2 mm | FW <= min(2 mm, 2 %) | both |', '|---|---|---|---|']
    for m in METHODS:
        c = out['pass_counts'][m]
        L.append(f'| {m} | ' + ' | '.join(f"{c[k]['count']} / {n} ({c[k]['wilson95_pct'][0]:.1f}-{c[k]['wilson95_pct'][1]:.1f} %)" for k in ('FL_le_2', 'FW_le_min2_2pct', 'both')) + ' |')
    (Path(a.out_dir) / 'rank_bootstrap.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not a.no_figure:
        figure(out, C, Q, METHODS, Path(a.out_dir) / 'fig_rank_scatter.png', n)


def figure(out, C, Q, methods, path, n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = {'FOUND': '#1f77b4', 'FOCUS_O': '#d95f02', 'FOCUS_SFM': '#2ca02c', 'COLMAP': '#7b3294'}
    marks = {'FOUND': 'o', 'FOCUS_O': 's', 'FOCUS_SFM': '^', 'COLMAP': 'D'}
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for i, m in enumerate(methods):
        ax.scatter(C[i], Q['max_abs'][i], s=34, c=cols[m], marker=marks[m], alpha=0.85, label=m, edgecolor='white', linewidth=0.5)
    ax.set_xlabel('Chamfer distance, ICP-aligned point-to-point (mm)')
    ax.set_ylabel('max(|FL error|, |FW error|) (mm)')
    ax.axhline(2.0, color='0.6', lw=0.8, ls='--')
    ax.text(ax.get_xlim()[1], 2.0, ' 2 mm', va='bottom', ha='right', fontsize=7, color='0.4')
    ax.grid(alpha=0.25)
    txt = []
    for gname in [m for m in methods] + ['3 non-COLMAP merged']:
        q = out['groups'][gname]['quantities']['max_abs']
        ci = q['tau_b_ci95']
        txt.append(f"{gname}: tau_b {q['tau_b']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]" if q['tau_b'] is not None else f'{gname}: n/a')
    ax.text(0.02, 0.98, 'Kendall tau_b (95 % bootstrap by scene)\n' + '\n'.join(txt), transform=ax.transAxes, va='top', ha='left', fontsize=7.5, bbox=dict(boxstyle='round', fc='white', ec='0.8', alpha=0.9))
    ax.legend(loc='lower right', fontsize=8, frameon=False)
    ax.set_title(f'Chamfer against the larger of the two size errors ({n} scenes x 4 methods)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == '__main__':
    main()
