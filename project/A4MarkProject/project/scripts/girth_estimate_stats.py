"""Correlations of the error of the regression centre G_hat (BG, IG_GB) with each other and with the B4 errors of FL and FW -> `measurement/girth_estimate_table.json` (the table of `girth_estimate.build_block`).

    python scripts/b4_addviews_sim.py --mode uq --uq <FootTriRecon-data>/UQ_foot --out <sim dir> --loading fBW --n 3 --sets C0 --masks d0        # the raw records of 5d, about 25 min on 4 cores
    python scripts/girth_estimate_stats.py --sim <sim dir> --data <FootTriRecon-data> --out measurement/girth_estimate_table.json [--report <md>] [--boot 4000]

The samples are those of the 5d analysis (`addviews_analyze.py`) of the UQ fBW G tier, set C0 (the three phone views of the project), exact silhouettes d0: B4 (`measure_direct`, `measure_heights`) on masks rendered from
the UQ standing scans, 100 persons x 3 camera draws; the samples whose B4 FL or FW error exceeds 6 / 8 mm are not used (the gate of the regression training rows).  G_hat = a + b W + c H' (m1) with the width robustified
by the FL, FW prior and the default heights (E3 for BG), leave one person out, exactly as `girth_regression_r2.run_r2`; the residual of a sample is G - G_hat.  The 5d analysis stores no per-sample residuals; its sigma_reg
(`analysis_uq_g_f3d.json`, set C0, d0, m1, the samples usable in every view set) is compared with the one of this re-run (the gate set of C0 alone is a little larger than the set common to all view sets).

`--recipe deployed` (default `5d`: everything above, bit for bit): the residuals of the recipe that is deployed (girth method v2, `b4_export_girth_targets.py`): the coefficients of m1 fitted on the TRUE W, H' of the UQ
fBW scans (qc ok) without the held-out person, applied to the robust B4 width and the default height of the sample, in place of the 5d recipe (m1 fitted on the B4 rows of the other persons).  The previous table is kept in
the new one under `corr_5d_recipe`.

Error of G_hat = G_hat - G (measured - true, the sign convention of the contract); error of FL, FW = the direct B4 estimate - the scan value.  Pearson correlations over the samples that have both planes, with a person-cluster
bootstrap interval (persons resampled).  An entry whose interval half-width exceeds `--max-halfwidth` is replaced by the end of the interval farther from zero (the stated conservative value), and the table says so.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import addviews_analyze as AA  # noqa: E402
import girth_regression_r2 as G2  # noqa: E402

PLANES = ('BG', 'IG_GB')
PAIRS = (('BG', 'IG_GB'), ('BG', 'FL'), ('BG', 'FW'), ('IG_GB', 'FL'), ('IG_GB', 'FW'))


def fbw_truth(path, loading='fBW'):
    """The scans of one loading of the UQ truth file as a temporary file (the width prior of the 5d analysis was fitted on the fBW scans)."""
    doc = json.load(open(path, encoding='utf-8'))
    doc['scans'] = [r for r in doc['scans'] if r['loading'] == loading]
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8')
    json.dump(doc, tmp)
    tmp.close()
    return tmp.name


def deployed_residuals(scans, n, sids, W, Hp, G):
    """truth - prediction of every row with the coefficients of m1 fitted on the true W, H' of the scans of the other persons (the deployed coefficients, leave one person out)."""
    res = np.zeros(len(G))
    for p in np.unique(sids):
        te = sids == p
        tr = [r for r in scans if r['pid'] != p]
        X = np.array([[1.0, r['planes'][n]['W'], r['planes'][n]['Hp']] for r in tr])
        c = np.linalg.lstsq(X, np.array([r['planes'][n]['G'] for r in tr]), rcond=None)[0]
        res[te] = G[te] - (c[0] + c[1] * W[te] + c[2] * Hp[te])
    return res


def sample_rows(sim_dir, truth_path, recipe='5d'):
    """{plane: rows of the usable C0 / d0 samples with the robust width, the default height, the truth and the B4 FL, FW errors}.  recipe: '5d' (m1 fitted on the B4 rows) or 'deployed' (m1 on the true scan W, H')."""
    scans = [r for r in json.load(open(truth_path))['scans'] if r.get('qc_ok', True)]
    samples = AA.load_dir(sim_dir)
    rows, _ = AA.rows_of(samples)
    grp = AA.group(rows, set='C0', mask='d0')
    AA.add_e3_loso(grp)
    gate = [x for x in grp if x['ok']]
    wprior = G2.fit_w_prior(truth_path)
    out = {}
    for n in PLANES:
        R = [x for x in gate if x['plane'] == n]
        sids = np.array([x['sid'] for x in R])
        W = G2.robust_w([x['W'] for x in R], [x['FLb'] for x in R], [x['FWb'] for x in R], wprior[n])
        Hp = np.array([G2.heights_of(x, 'default') for x in R])
        G = np.array([x['G'] for x in R])
        res = G2.loso_residuals('m1', sids, W, Hp, G) if recipe == '5d' else deployed_residuals(scans, n, sids, W, Hp, G)
        out[n] = dict(keys=[(x['sid'], x['k']) for x in R], sid=sids, e_G=-res, e_FL=np.array([x['FLb'] - x['FL'] for x in R]), e_FW=np.array([x['FWb'] - x['FW'] for x in R]),
                      cls=[x['cls'] for x in R])
    return out, len(samples)


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def cluster_bootstrap(cols, pid, pairs, n_boot, seed=0):
    """Pearson correlation of `pairs` of the columns, resampling persons; returns {pair: (r, lo, hi)} with the 95 % percentile interval."""
    rng = np.random.default_rng(seed)
    persons = np.unique(pid)
    idx = {p: np.nonzero(pid == p)[0] for p in persons}
    r0 = {pr: pearson(cols[pr[0]], cols[pr[1]]) for pr in pairs}
    draws = {pr: [] for pr in pairs}
    for _ in range(n_boot):
        pick = rng.choice(persons, len(persons), replace=True)
        ii = np.concatenate([idx[p] for p in pick])
        for pr in pairs:
            a, b = cols[pr[0]][ii], cols[pr[1]][ii]
            if a.std() > 0 and b.std() > 0:
                draws[pr].append(pearson(a, b))
    return {pr: (r0[pr], float(np.quantile(draws[pr], 0.025)), float(np.quantile(draws[pr], 0.975))) for pr in pairs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sim', required=True, help='directory of the b4_addviews_sim.py records (uq, fBW, sets C0, mask d0)')
    ap.add_argument('--data', required=True, help='FootTriRecon-data (the archive of the 5d analysis, derived/uq_foot/truth.json)')
    ap.add_argument('--truth', default='derived/uq_foot/truth.json', help='UQ truth file (relative to --data); its fBW scans fit the width prior of the regression, as in the 5d UQ analysis')
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--boot', type=int, default=4000)
    ap.add_argument('--recipe', choices=['5d', 'deployed'], default='5d', help='5d (default): m1 fitted on the B4 rows of the other persons; deployed: m1 fitted on the true W, H\' of the scans of the other persons (girth method v2)')
    ap.add_argument('--max-halfwidth', type=float, default=0.20)
    ap.add_argument('--b-bg', type=float, default=0.1, help='b term of BG, mm (specification 9.2: the Multiview hold-out bias is within 0.1 mm)')
    ap.add_argument('--b-iggb', type=float, default=2.7, help='b term of IG_GB, mm (decision thread 2026-10-19: G_hat - rule-corrected truth, 13 Foot3D cases, +2.67)')
    a = ap.parse_args(argv)
    truth_tmp = fbw_truth(os.path.join(a.data, a.truth))
    try:
        rows, n_samples = sample_rows(a.sim, truth_tmp, a.recipe)
    finally:
        os.unlink(truth_tmp)
    arch = json.load(open(os.path.join(a.data, 'derived/b4_heights/addviews_5d/analysis_uq_g_f3d.json')))['sets']['C0']['G']['d0']
    # sigma_reg of this re-run against the stored one
    cmp_ = {}
    for n in PLANES:
        e = rows[n]['e_G']
        g_all, g_com = arch['girth_meshes'][n]['m1'], arch['girth_meshes_common'][n]['m1']
        cmp_[n] = dict(n=len(e), sd=float(e.std(ddof=1)), rms=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()), archive_gate=dict(n=g_all['n'], sd=g_all['sd'], rms=g_all['rms']),
                       archive_common=dict(n=g_com['n'], sd=g_com['sd'], rms=g_com['rms'], k68=g_com['k68']))
    # samples with both planes, in the same order
    common = [k for k in rows['BG']['keys'] if k in set(rows['IG_GB']['keys'])]
    pos = {n: {k: i for i, k in enumerate(rows[n]['keys'])} for n in PLANES}
    ib = np.array([pos['BG'][k] for k in common])
    ig = np.array([pos['IG_GB'][k] for k in common])
    cols = {'BG': rows['BG']['e_G'][ib], 'IG_GB': rows['IG_GB']['e_G'][ig], 'FL': rows['BG']['e_FL'][ib], 'FW': rows['BG']['e_FW'][ib]}
    pid = rows['BG']['sid'][ib]
    boot = cluster_bootstrap(cols, pid, PAIRS, a.boot)
    corr, detail, replaced = {}, {}, []
    for pr in PAIRS:
        r, lo, hi = boot[pr]
        key = ','.join(pr)
        half = 0.5 * (hi - lo)
        use = r
        if half > a.max_halfwidth:
            use = lo if abs(lo) > abs(hi) else hi
            replaced.append(key)
        corr[key] = round(float(use), 2)
        detail[key] = dict(r=round(r, 3), ci95=[round(lo, 3), round(hi, 3)], halfwidth=round(half, 3), used=corr[key], conservative=half > a.max_halfwidth)
    recipe_txt = "" if a.recipe == "5d" else " --recipe deployed; coefficients of m1 fitted on the true W, H' of the scans of the other persons, the deployed recipe (girth method v2); the earlier table (5d recipe: m1 fitted on the B4 rows) is kept under corr_5d_recipe"
    table = dict(
        schema='girth_estimate_table/1', provenance='dev_estimate', model='uq-fbw-m1',
        b_mv_mm={'BG': a.b_bg, 'IG_GB': a.b_iggb}, b_mv_sign={'BG': 0.0, 'IG_GB': 1.0},
        b_mv_source={'BG': 'specification 9.2: the Multiview hold-out bias of G_hat is within 0.1 mm (B4 widths and heights: +0.08 rendered, -0.01 SAM, 13-14 cases); sign not resolved',
                     'IG_GB': 'decision thread 2026-10-19: G_hat - the 6.2a rule-corrected truth on the 13 Foot3D cases, +2.67 mm with B4 inputs (SAM); whether it carries over to the standing domain is unknown, '
                              'so it widens sigma (bias_mode=sigma)'},
        corr=corr,
        corr_note=(f'Pearson correlation of the errors (G_hat - G; B4 FL, FW - the scan value) on {len(common)} samples of {len(np.unique(pid))} persons, UQ fBW G tier, set C0, exact silhouettes, leave one person out '
                   f'(`scripts/girth_estimate_stats.py`{recipe_txt}); the B4 errors are the proxy of the errors of FL and FW of the constrained fit'
                   + (f'; conservative value (end of the person-cluster bootstrap interval farther from zero) for {", ".join(replaced)}' if replaced else '; no entry replaced: every bootstrap interval half-width <= '
                      f'{a.max_halfwidth:g}') + '.'),
        corr_detail=detail, n=len(common), persons=int(len(np.unique(pid))), n_boot=a.boot, max_halfwidth=a.max_halfwidth,
        sigma_reg_rerun=cmp_,
        source=dict(samples='b4_addviews_sim.py --mode uq --loading fBW --n 3 --sets C0 --masks d0 (seed 0)', n_records=n_samples, gate='B4 |FL error| <= 6 mm and |FW error| <= 8 mm',
                    regression='girth_regression_r2: m1, robust width, default heights, leave one person out' if a.recipe == '5d' else
                    'deployed recipe (girth method v2): m1 on the true W, H\' of the UQ fBW scans without the held-out person, robust B4 width, default heights'))
    if a.recipe == 'deployed' and os.path.exists(a.out):
        old = json.load(open(a.out, encoding='utf-8'))
        table['corr_5d_recipe'] = old['corr_5d_recipe'] if 'corr_5d_recipe' in old else {k: old[k] for k in ('corr', 'corr_note', 'corr_detail', 'n', 'persons', 'sigma_reg_rerun') if k in old}
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(table, fh, indent=1, ensure_ascii=False)
        fh.write('\n')
    L = ['| plane | n | SD of G_hat - G | RMS | stored 5d (gate set) n / SD | stored 5d (common set) n / SD |', '|---|---:|---:|---:|---|---|']
    for n in PLANES:
        c = cmp_[n]
        L.append(f"| {n} | {c['n']} | {c['sd']:.3f} | {c['rms']:.3f} | {c['archive_gate']['n']} / {c['archive_gate']['sd']:.3f} | {c['archive_common']['n']} / {c['archive_common']['sd']:.3f} |")
    L += ['', f'correlations ({len(common)} samples, {len(np.unique(pid))} persons)', '', '| pair | r | 95 % interval | half-width | used |', '|---|---:|---|---:|---:|']
    for k, d in detail.items():
        L.append(f"| {k} | {d['r']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {d['halfwidth']:.3f} | {d['used']:+.2f}{' (conservative)' if d['conservative'] else ''} |")
    txt = '\n'.join(L)
    print(txt)
    if a.report:
        with open(a.report, 'w', encoding='utf-8') as fh:
            fh.write(txt + '\n')
    return table


if __name__ == '__main__':
    main()
