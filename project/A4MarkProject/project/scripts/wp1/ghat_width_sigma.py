"""sigma_reg of the deployed G_hat with the raw and with the robust B4 width (decision thread 2026-10-23: the contract sigma comes from the 5d analysis with the robust width, the
deployment used the raw width).  UQ synthetic records (C0, d0, B4 gate FL error <= 6, FW error <= 8 mm), leave one person out: the m1 coefficients (true W, H', G of the scans, the
deployed recipe) and the width prior (`girth_regression_r2.fit_w_prior`: W ~ FW, FL on the scans, clip +-3 sd: the rule of the 5d analysis, unchanged) are fitted without the person.
Inputs as deployed: B4 width (raw, or robust = prior + clip(W - prior, +-3 sd) with the B4 FL, FW), H' = H / ewz with the deployed E3 for BG and E1 for IG_GB.  Reference column: the 5d
recipe (m1 fitted on the B4 rows of the other persons, robust width).  Errors truth - prediction; only aggregates are printed.

    python scripts/wp1/ghat_width_sigma.py --uq-truth <derived/uq_foot/truth.json> --sim <dir> [<dir> ...] --out <json>

The samples of the 5d analysis themselves (the rows behind the contract sigma_reg: `b4_addviews_sim.py --mode uq --n 3 --sets C0 --masks d0`, seed 0, the gate, E3 leave one person out,
read exactly as `girth_estimate_stats.sample_rows`), with the width prior of the 5d analysis (all fBW scans):

    python scripts/wp1/ghat_width_sigma.py --uq-truth <derived/uq_foot/truth.json> --addviews <sim dir> --out <json>

Columns there: the 5d recipe re-run (should give the stored sigma_reg), the deployment (m1 on the true W, H' of the other persons' scans) with the raw and with the robust width, and the
B4-trained m1 with the raw width (the two halves of the gap); girth method v3 (`reports/围度_v3_W_hull_分析方案.md`): the deployment with the hull-section width W_hull and the same clip
(`deployed_hull_robust`; rows without W_hull are counted, not filled).  `--sigma-method v3 --sigma-out measurement/girth_sigma_v3.json` writes its sigma.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import girth_regression_r2 as G2  # noqa: E402
from girth_regression_r2 import robust_w  # noqa: E402
from direct_measure.height_e3 import apply_e3, load_e3  # noqa: E402
from direct_measure.height_output import DEFAULT_METHODS  # noqa: E402

PLANES = ('BG', 'IG_GB')
CLIP_K = 3.0


def w_prior(scans, n):
    """`girth_regression_r2.fit_w_prior` on a list of truth rows (same formula: W ~ a + b FW + c FL, residual sd with 3 dof, clip_k 3)."""
    W = np.array([r['planes'][n]['W'] for r in scans])
    A = np.c_[np.ones(len(W)), [r['FW'] for r in scans], [r['FL'] for r in scans]]
    c = np.linalg.lstsq(A, W, rcond=None)[0]
    return dict(coef=c.tolist(), sd=float((W - A @ c).std(ddof=3)), clip_k=CLIP_K)


def m1(scans, n):
    X = np.array([[1.0, r['planes'][n]['W'], r['planes'][n]['Hp']] for r in scans])
    return np.linalg.lstsq(X, np.array([r['planes'][n]['G'] for r in scans]), rcond=None)[0]


def rows(dirs, e3):
    out = {n: [] for n in PLANES}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, 'uq_*.json'))):
            r = json.load(open(f))
            run = r.get('runs', {}).get('C0|d0')
            if 'error' in r or run is None or 'error' in run:
                continue
            t = r['truth']
            if abs(run['B4']['FL'] - t['FL']) > 6.0 or abs(run['B4']['FW'] - t['FW']) > 8.0:
                continue
            for n in PLANES:
                h = run['heights'].get(n)
                if not h or not h.get('E1') or h.get('W') is None or not np.isfinite(h['W']):
                    continue
                H = h['E1']['H']
                if DEFAULT_METHODS[n] == 'E3':
                    e = apply_e3(h, run['cameras'], e3['planes'], n)
                    H = H if e is None else e
                out[n].append(dict(pid=r['sid'].split(':')[1], W=h['W'], Hp=H / h['ewz'], G=t['planes'][n]['G'], FL=run['B4']['FL'], FW=run['B4']['FW']))
    return out


def addviews_rows(sim_dir, truth_path):
    """{plane: rows} of the 5d samples, as `girth_estimate_stats.sample_rows` reads them (C0, d0, the gate, E3 leave one person out), with the raw width."""
    import addviews_analyze as AA
    samples = AA.load_dir(sim_dir)
    rows, _ = AA.rows_of(samples)
    grp = AA.group(rows, set='C0', mask='d0')
    AA.add_e3_loso(grp)
    gate = [x for x in grp if x['ok']]
    return {n: [dict(pid=x['sid'], W=x['W'], W_hull=x.get('W_hull', np.nan), Hp=G2.heights_of(x, 'default'), G=x['G'], FL=x['FLb'], FW=x['FWb']) for x in gate if x['plane'] == n]
            for n in PLANES}, len(samples)


def run_addviews(a, scans):
    import tempfile
    fb = json.load(open(a.uq_truth))
    fb['scans'] = [r for r in fb['scans'] if r['loading'] == 'fBW']
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(fb, tmp)
    tmp.close()
    try:
        wp_all = G2.fit_w_prior(tmp.name)                                    # the prior of the 5d analysis and of the deployment (`b4_export_girth_targets.width_prior`)
    finally:
        os.unlink(tmp.name)
    R, n_samples = addviews_rows(a.addviews, a.uq_truth)
    out = dict(n_samples=n_samples)
    for n in PLANES:
        X = R[n]
        sids = np.array([x['pid'] for x in X])
        W = np.array([x['W'] for x in X])
        Wr = robust_w(W, [x['FL'] for x in X], [x['FW'] for x in X], wp_all[n])
        Hp, G = np.array([x['Hp'] for x in X]), np.array([x['G'] for x in X])
        Wh = np.array([x['W_hull'] for x in X], float)
        has_h = np.isfinite(Wh)
        Whr = np.full(len(X), np.nan)
        Whr[has_h] = robust_w(Wh[has_h], [x['FL'] for x, k in zip(X, has_h) if k], [x['FW'] for x, k in zip(X, has_h) if k], wp_all[n])
        e = {k: np.zeros(len(X)) for k in ('5d_recipe', 'deployed_raw', 'deployed_robust', 'b4_trained_raw', 'deployed_hull_robust')}
        for p in np.unique(sids):
            te = sids == p
            c = m1([r for r in scans if r['pid'] != p], n)
            cb = np.linalg.lstsq(np.c_[np.ones((~te).sum()), Wr[~te], Hp[~te]], G[~te], rcond=None)[0]
            cbr = np.linalg.lstsq(np.c_[np.ones((~te).sum()), W[~te], Hp[~te]], G[~te], rcond=None)[0]
            e['5d_recipe'][te] = G[te] - (cb[0] + cb[1] * Wr[te] + cb[2] * Hp[te])
            e['deployed_raw'][te] = G[te] - (c[0] + c[1] * W[te] + c[2] * Hp[te])
            e['deployed_robust'][te] = G[te] - (c[0] + c[1] * Wr[te] + c[2] * Hp[te])
            e['b4_trained_raw'][te] = G[te] - (cbr[0] + cbr[1] * W[te] + cbr[2] * Hp[te])
            e['deployed_hull_robust'][te] = G[te] - (c[0] + c[1] * Whr[te] + c[2] * Hp[te])
        e['deployed_hull_robust'] = e['deployed_hull_robust'][has_h]
        cb_all = np.linalg.lstsq(np.c_[np.ones(len(X)), Wr, Hp], G, rcond=None)[0]
        out[n] = dict(persons=int(len(np.unique(sids))), rows=len(X), widths_moved=int(np.sum(np.abs(Wr - W) > 1e-9)), coef_deployed=m1(scans, n).tolist(), coef_5d_recipe_all=cb_all.tolist(),
                      rows_without_w_hull=int((~has_h).sum()), hull_widths_moved=int(np.sum(np.abs(Whr[has_h] - Wh[has_h]) > 1e-9)), persons_hull=int(len(np.unique(sids[has_h]))),
                      **{k: st(v) for k, v in e.items()})
        print(n, f"persons {out[n]['persons']} rows {len(X)} moved {out[n]['widths_moved']}", {k: (round(out[n][k]['bias'], 2), round(out[n][k]['sd'], 2), round(out[n][k]['max'], 1)) for k in e})
    if a.f3d_targets:
        # Foot3D 13 cases (B4 on SAM masks, `b4_export_girth_targets.py` file of either width): G_hat - the rule truth, deployed coefficients and the 5d-recipe coefficients
        tg = json.load(open(a.f3d_targets))['cases']
        truth = {c['sid']: c['truth'] for c in json.load(open(a.f3d_cases))}
        out['foot3d'] = {}
        for n in PLANES:
            ent = {}
            for tag, c in (('deployed', out[n]['coef_deployed']), ('5d_recipe', out[n]['coef_5d_recipe_all'])):
                ee = [c[0] + c[1] * p['W'] + c[2] * p['Hp'] - truth[k.split('/')[-1]][n]['rule'] for k, cs in sorted(tg.items()) for p in [cs['planes'][n]] if p.get('G_hat') is not None]
                ent[tag] = st(ee)
            out['foot3d'][n] = ent
            print('Foot3D', n, {k: (round(v['bias'], 2), round(v['sd'], 2), round(v['rms'], 2)) for k, v in ent.items()})
    return out


def sigma_v3(res):
    """sigma_reg of girth method v3 (`reports/围度_v3_W_hull_分析方案.md` section 2): the leave-one-person-out RMS (bias included) of the deployed recipe with the robust W_hull on the 5d samples."""
    k = 'deployed_hull_robust'
    return dict(schema='girth_sigma_v2/1', provenance='dev_estimate', girth_method='v3',
                recipe='m1 fitted on the true W, H\' of the UQ fBW scans (qc ok), B4 hull-section width W_hull with the clip of v2 (girth_regression_r2.robust_w, UQ fBW prior), default heights (E3 for BG, E1 for IG_GB)',
                samples='b4_addviews_sim.py --mode uq --n 3 --sets C0 --masks d0 --seed 0, B4 gate |FL error| <= 6, |FW error| <= 8 mm, E3 leave one person out (girth_estimate_stats.sample_rows); rows without W_hull dropped',
                statistic='sigma_reg = RMS of the leave-one-person-out residual, bias included; k68, k95 = quantiles of |residual| / sigma_reg',
                notes=['The sigma comes from synthetic leave-one-person-out and includes the bias; the true error in the target domain is to be rechecked on real-person data.',
                       'W_hull (full extent of the hull section in z >= 1 mm) has the definition of the scan W the coefficients are trained on; the v1 / v2 B4 width is read at the prior heights rho H.'],
                planes={n: dict(sigma_reg=res[n][k]['rms'], k68=res[n][k]['k68_rms'], k95=res[n][k]['k95_rms'], bias=res[n][k]['bias'], sd=res[n][k]['sd'], n=res[n][k]['n'],
                                persons=res[n]['persons_hull']) for n in PLANES})


def sigma_v2(res):
    """sigma_reg of girth method v2 (decision thread 2026-10-23, option A): the leave-one-person-out RMS (bias included) of the deployed recipe with the robust width on the 5d samples."""
    return dict(schema='girth_sigma_v2/1', provenance='dev_estimate', girth_method='v2',
                recipe='m1 fitted on the true W, H\' of the UQ fBW scans (qc ok), robust B4 width (girth_regression_r2.robust_w, UQ fBW prior), default heights (E3 for BG, E1 for IG_GB)',
                samples='b4_addviews_sim.py --mode uq --n 3 --sets C0 --masks d0 --seed 0, B4 gate |FL error| <= 6, |FW error| <= 8 mm, E3 leave one person out (girth_estimate_stats.sample_rows)',
                statistic='sigma_reg = RMS of the leave-one-person-out residual, bias included; k68, k95 = quantiles of |residual| / sigma_reg',
                notes=['The IG_GB sigma comes from synthetic leave-one-person-out and includes a systematic bias of about -6 mm (truth - prediction: G_hat too large); the true error in the target '
                       'domain is to be rechecked on real-person data in v3.',
                       'The deployed m1 is trained on the true W, H\' of the scans; the earlier contract sigma (5d: BG 6.17, IG_GB 7.46) belonged to the 5d recipe trained on B4 W, H\'.  This second '
                       'mismatch is resolved by keeping the coefficients and stating sigma as measured.'],
                planes={n: dict(sigma_reg=res[n]['deployed_robust']['rms'], k68=res[n]['deployed_robust']['k68_rms'], k95=res[n]['deployed_robust']['k95_rms'],
                                bias=res[n]['deployed_robust']['bias'], sd=res[n]['deployed_robust']['sd'], n=res[n]['deployed_robust']['n'], persons=res[n]['persons']) for n in PLANES})


def st(e):
    e = np.asarray(e, float)
    rms = float(np.sqrt(np.mean(e ** 2)))
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)), rms=rms, p95=float(np.quantile(np.abs(e), .95)), max=float(np.abs(e).max()),
                k68_rms=float(np.quantile(np.abs(e) / rms, .68)), k95_rms=float(np.quantile(np.abs(e) / rms, .95)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--uq-truth', required=True)
    ap.add_argument('--sim', nargs='+')
    ap.add_argument('--addviews', help='directory of the 5d records (b4_addviews_sim.py --mode uq --n 3 --sets C0 --masks d0)')
    ap.add_argument('--f3d-targets', help='with --addviews: a Foot3D targets file of b4_export_girth_targets.py (G_hat - truth with both coefficient sets; measured - true here)')
    ap.add_argument('--f3d-cases', help='derived/c2_foot3d/mvp_girth_offline/cases.json (truth, rule)')
    ap.add_argument('--sigma-out', help='with --addviews: write the sigma_reg of the deployed v2 recipe (measurement/girth_sigma_v2.json, read by b4_export_girth_targets.py --girth-method v2)')
    ap.add_argument('--sigma-method', choices=['v2', 'v3'], default='v2', help='the recipe of --sigma-out (v3: W_hull, measurement/girth_sigma_v3.json)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    scans = [r for r in json.load(open(a.uq_truth))['scans'] if r['loading'] == 'fBW' and r.get('qc_ok', True)]
    if a.addviews:
        res = run_addviews(a, scans)
        json.dump(res, open(a.out, 'w'), indent=1)
        if a.sigma_out:
            json.dump((sigma_v3 if a.sigma_method == 'v3' else sigma_v2)(res), open(a.sigma_out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        return
    R = rows(a.sim, load_e3())
    out = {}
    for n in PLANES:
        e = {'raw': [], 'robust': [], '5d_recipe_robust': []}
        moved = 0
        pids = sorted({x['pid'] for x in R[n]})
        for p in pids:
            tr = [r for r in scans if r['pid'] != p]
            c, wp = m1(tr, n), w_prior(tr, n)
            te = [x for x in R[n] if x['pid'] == p]
            W = np.array([x['W'] for x in te])
            Wr = robust_w(W, [x['FL'] for x in te], [x['FW'] for x in te], wp)
            moved += int(np.sum(np.abs(Wr - W) > 1e-9))
            G, Hp = np.array([x['G'] for x in te]), np.array([x['Hp'] for x in te])
            e['raw'] += list(G - (c[0] + c[1] * W + c[2] * Hp))
            e['robust'] += list(G - (c[0] + c[1] * Wr + c[2] * Hp))
            # 5d recipe: m1 on the B4 rows (robust width) of the other persons
            ot = [x for x in R[n] if x['pid'] != p]
            Wo = robust_w([x['W'] for x in ot], [x['FL'] for x in ot], [x['FW'] for x in ot], wp)
            cb = np.linalg.lstsq(np.c_[np.ones(len(ot)), Wo, [x['Hp'] for x in ot]], np.array([x['G'] for x in ot]), rcond=None)[0]
            e['5d_recipe_robust'] += list(G - (cb[0] + cb[1] * Wr + cb[2] * Hp))
        out[n] = dict(persons=len(pids), rows=len(R[n]), widths_moved=moved, **{k: st(v) for k, v in e.items()})
        print(n, f"persons {len(pids)} rows {len(R[n])} moved {moved}", {k: (round(out[n][k]['bias'], 2), round(out[n][k]['sd'], 2), round(out[n][k]['max'], 1)) for k in e})
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
