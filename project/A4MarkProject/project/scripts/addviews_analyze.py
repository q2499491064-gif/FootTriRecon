"""Task 5d analysis: what added views (L low side view, F front-oblique, R rear-oblique) do to B4 FL / FW, the heights and widths of the four planes, the heel width and the
girth regression.  Input: the records of `b4_addviews_sim.py` (--g: synthetic G tier of the Meshes, --f3d: the 14 Foot3D Multiview scans).

Two ways to read the girth:
  Meshes-trained  the regression of `girth_regression_r2.py` fitted on the G-tier rows of the same (set, mask) with leave-one-person-out residuals; applied to the Multiview
                  records as a hold-out (coefficients never refitted on them);
  in-domain       leave-one-case-out on the 14 Multiview records themselves (n = 14, indicative only).
The heights of BG use the E3 correction (`DEFAULT_METHODS`); here E3 is fitted per (set, mask) on the G-tier rows of that set (leave-one-person-out for the G-tier statistics, all
persons for the Multiview application).

    python scripts/addviews_analyze.py --g <dir> --f3d <dir> --truth meshes_truth.json [--out-json out.json] [--report out.md]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import girth_regression_r2 as G2  # noqa: E402
from direct_measure.height_e3 import FEATURES, fit_ridge, plane_features, predict  # noqa: E402
from direct_measure.height_output import DEFAULT_METHODS  # noqa: E402

PLANES = ('IG', 'D', 'BG', 'IG_GB')
GIRTH_PLANES = ('BG', 'IG_GB')
SETS = ['C0', 'L', 'F', 'R', 'LR', 'LF', 'FR', 'LFR']
LAMS = {'IG': 3.0, 'D': 3.0, 'BG': 30.0, 'IG_GB': 1.0}
SIGMA_REQ = (2.43, 2.85, 4.12)
LABEL = 'Meshes'
GIRTH_MODELS = ('m0', 'm1', 'mFWH', 'mFLFWH', 'mFL')


def st(e, keep_sign=True):
    e = np.asarray([x for x in e if x is not None and np.isfinite(x)], float)
    if len(e) < 2:
        return dict(n=len(e))
    return dict(n=len(e), bias=float(e.mean()), sd=float(e.std(ddof=1)), mae=float(np.abs(e).mean()), p95=float(np.quantile(np.abs(e), .95)), rms=float(np.sqrt(np.mean(e ** 2))),
                med=float(np.median(np.abs(e))))


def fmt(s, keys=('bias', 'sd')):
    if 'bias' not in s:
        return f"n={s.get('n', 0)}"
    return ' / '.join(f'{s[k]:+.2f}' if k == 'bias' else f'{s[k]:.2f}' for k in keys)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ loading

def load_dir(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        r = json.load(open(f))
        if 'error' not in r:
            out.append(r)
    return out


def rows_of(samples, max_fl=6.0, max_fw=8.0, shift=None):
    """One row per (sample, set, mask, plane) in the format of `girth_regression_r2` (var='b4').  `shift`: {sid: {plane: mm}} added to the girth truth G of that sample (the Multiview
    open-bottom correction, see --truth-shift)."""
    rows, b4rows = [], []
    for s in samples:
        t = s['truth']
        for key, run in s['runs'].items():
            if 'error' in run:
                continue
            sname, mask = key.split('|')
            ok = abs(run['B4']['FL'] - t['FL']) <= max_fl and abs(run['B4']['FW'] - t['FW']) <= max_fw
            cams = run['cameras']
            els = [c['elevation_deg'] for c in cams]
            b4rows.append(dict(sid=s['sid'], k=s.get('k', 0), set=sname, mask=mask, ok=ok, FL=run['B4']['FL'] - t['FL'], FW=run['B4']['FW'] - t['FW'],
                               HW=(run['hw']['HW'] - s['hw_truth']['W']) if np.isfinite(run['hw'].get('HW', np.nan)) else np.nan,
                               HW_hull=(run['hw']['HW_hull'] - s['hw_truth']['W']) if np.isfinite(run['hw'].get('HW_hull', np.nan)) else np.nan, e_low=min(els), n_views=len(cams),
                               flags=run['B4']['flags']))
            for n in PLANES:
                h = run['heights'].get(n)
                tp = t['planes'][n]
                feats = plane_features(h, cams) if h else None
                if feats is None or not h.get('E1') or h.get('W') is None or not np.isfinite(h['W']):
                    continue
                rows.append(dict(sid=s['sid'], k=s.get('k', 0), set=sname, mask=mask, plane=n, var='b4', ok=ok, feats=feats, cls=G2.cls_of(feats), W=h['W'], W_hull=np.nan if h.get('W_hull') is None else float(h['W_hull']), ewz=h['ewz'], E1=h['E1']['H'],
                                 hull=h['H_hull'], G=tp['G'] + (shift or {}).get(s['sid'], {}).get(n, 0.0), H_true=tp['H'], W_true=tp['W'], Hp_true=tp['Hp'], FL=t['FL'], FW=t['FW'], FLb=run['B4']['FL'], FWb=run['B4']['FW'],
                                 e_low=min(els), beta=feats['bmin']))
    return rows, b4rows


def add_e3_loso(rows):
    """Leave-one-person-out E3 for the rows of one (set, mask) group (G tier)."""
    for n in PLANES:
        R = [x for x in rows if x['plane'] == n]
        if len(R) < 30:
            for x in R:
                x['E3'] = x['E1']
            continue
        sids = np.array([x['sid'] for x in R])
        X = np.array([[x['feats'][k] for k in FEATURES] for x in R])
        y = np.array([x['H_true'] - x['E1'] for x in R])
        pred = np.zeros(len(R))
        for s in np.unique(sids):
            te = sids == s
            m = fit_ridge(X[~te], y[~te], LAMS[n])
            pred[te] = predict(m, [R[i]['feats'] for i in np.nonzero(te)[0]])
        for x, p in zip(R, pred):
            x['E3'] = x['E1'] + float(p)


def fit_e3_models(rows):
    out = {}
    for n in PLANES:
        R = [x for x in rows if x['plane'] == n]
        if len(R) >= 30:
            out[n] = fit_ridge(np.array([[x['feats'][k] for k in FEATURES] for x in R]), np.array([x['H_true'] - x['E1'] for x in R]), LAMS[n])
    return out


def mv_rows(rows, e3m, wprior):
    """Multiview rows in the format of `load_multiview` for one (set, mask) group: heights by the E3 models of the G tier (hold-out)."""
    mv = {}
    for x in rows:
        n = x['plane']
        H = x['E1']
        if DEFAULT_METHODS[n] == 'E3' and n in e3m:
            H = x['E1'] + float(predict(e3m[n], x['feats']))
        W = float(G2.robust_w([x['W']], [x['FLb']], [x['FWb']], wprior[n])[0])
        mv.setdefault(n, []).append(dict(sid=x['sid'], cls=x['cls'], W=W, W_raw=x['W'], Hp=H / x['ewz'], G=x['G'], FL=x['FLb'], FW=x['FWb'], W_true=x['W_true'], Hp_true=x['Hp_true'],
                                          FL_true=x['FL'], FW_true=x['FW']))
    return mv


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ main analysis

def group(rows, **kw):
    return [x for x in rows if all(x[k] == v for k, v in kw.items())]


def loo_unbiased(e):
    """Error of every case after removing the mean error of the other cases (what a calibration of the edge bias on other objects would leave)."""
    e = np.asarray(e, float)
    return np.array([e[i] - np.delete(e, i).mean() for i in range(len(e))])


def boot_diff(a, b, n=4000, seed=0):
    """Paired bootstrap over cases of RMS(b) - RMS(a) (residual vectors of the same cases): (difference, 2.5 %, 97.5 %)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = np.sqrt(np.mean(b ** 2)) - np.sqrt(np.mean(a ** 2))
    idx = rng.integers(0, len(a), (n, len(a)))
    bs = np.sqrt(np.mean(b[idx] ** 2, 1)) - np.sqrt(np.mean(a[idx] ** 2, 1))
    return float(d), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def analyse(g_samples, f_samples, truth_path, shift=None):
    g_rows, g_b4 = rows_of(g_samples)
    f_rows, f_b4 = rows_of(f_samples, max_fl=1e9, max_fw=1e9, shift=shift)                   # Multiview: no gate (all 14 are reported; the gate is a G-tier training filter)
    wprior = G2.fit_w_prior(truth_path)
    out = dict(g_n_samples=len(g_samples), f_n_cases=len(f_samples), sets={}, masks=sorted({x['mask'] for x in g_rows}), sets_order=list(SETS))
    masks_g = sorted({x['mask'] for x in g_rows})
    masks_f = sorted({x['mask'] for x in f_rows})
    r2_cache, e3_cache, common = {}, {}, {}
    for mask in masks_g:
        keysets = [set((x['sid'], x['k']) for x in g_b4 if x['set'] == sname and x['mask'] == mask and x['ok']) for sname in SETS if group(g_b4, set=sname, mask=mask)]
        common[mask] = set.intersection(*keysets) if keysets else set()
        out.setdefault('n_common', {})[mask] = len(common[mask])
        for sname in SETS:
            grp = group(g_rows, set=sname, mask=mask)
            if not grp:
                continue
            add_e3_loso(grp)
            gate = [x for x in grp if x['ok']]
            e3_cache[(sname, mask)] = fit_e3_models(gate)
            ent = out['sets'].setdefault(sname, {}).setdefault('G', {}).setdefault(mask, {})
            b4 = group(g_b4, set=sname, mask=mask)
            b4c = [x for x in b4 if (x['sid'], x['k']) in common[mask]]
            ent['b4'] = dict(n=len(b4), usable=float(np.mean([x['ok'] for x in b4])), FL=st([x['FL'] for x in b4]), FW=st([x['FW'] for x in b4]),
                             FL_ok=st([x['FL'] for x in b4 if x['ok']]), FW_ok=st([x['FW'] for x in b4 if x['ok']]), both2=float(np.mean([abs(x['FL']) <= 2 and abs(x['FW']) <= 2 for x in b4])),
                             HW=st([x['HW'] for x in b4]), HW_ok=st([x['HW'] for x in b4 if x['ok']]), HW_hull=st([x['HW_hull'] for x in b4 if x['ok']]),
                             common=dict(n=len(b4c), FL=st([x['FL'] for x in b4c]), FW=st([x['FW'] for x in b4c]), HW=st([x['HW'] for x in b4c]), HW_hull=st([x['HW_hull'] for x in b4c])))
            ent['planes'], ent['planes_common'] = {}, {}
            for n in PLANES:
                for tag, R in (('planes', [x for x in gate if x['plane'] == n]), ('planes_common', [x for x in gate if x['plane'] == n and (x['sid'], x['k']) in common[mask]])):
                    if not R:
                        continue
                    ent[tag][n] = dict(n=len(R), hull=st([x['hull'] - x['H_true'] for x in R]), E1=st([x['E1'] - x['H_true'] for x in R]), E3=st([x['E3'] - x['H_true'] for x in R]),
                                       W=st([x['W'] - x['W_true'] for x in R]), classes={c: int(sum(x['cls'] == c for x in R)) for c in ('regular', 'steep', 'single')})
            for tag, rows_ in (('girth_meshes', gate), ('girth_meshes_common', [x for x in gate if (x['sid'], x['k']) in common[mask]])):
                r2, _ = G2.run_r2(rows_, 'default', 'b4', wprior)
                if tag == 'girth_meshes_common':
                    r2_cache[(sname, mask)] = r2
                ent[tag] = {n: {m: dict(sd=v['sd_loso'], bias=v['bias_loso'], rms=v['sigma']['pooled']['rms'], k68=v['k68_pooled'], k95=v['k95_pooled'], n=v['n'], sigma=v['sigma'],
                                         coef=v['coef']) for m, v in r2[n].items()} for n in r2}
    # Multiview: hold-out of the Meshes models (trained on the common usable samples of the same mask, and of the d0 mask), in-domain leave-one-case-out
    for mask in masks_f:
        for sname in SETS:
            grp = group(f_rows, set=sname, mask=mask)
            if not grp:
                continue
            ent = out['sets'].setdefault(sname, {}).setdefault('F', {}).setdefault(mask, {})
            b4 = group(f_b4, set=sname, mask=mask)
            fl, fw = np.array([x['FL'] for x in b4]), np.array([x['FW'] for x in b4])
            flu, fwu = loo_unbiased(fl), loo_unbiased(fw)
            ent['b4'] = dict(n=len(b4), FL=st(fl), FW=st(fw), both2=int(sum(abs(a) <= 2 and abs(b) <= 2 for a, b in zip(fl, fw))), FL2=int(sum(abs(fl) <= 2)), FW2=int(sum(abs(fw) <= 2)),
                             both2_unbiased=int(sum(abs(a) <= 2 and abs(b) <= 2 for a, b in zip(flu, fwu))), FL_unbiased=st(flu), FW_unbiased=st(fwu), rms_FL=float(np.sqrt(np.mean(fl ** 2))), rms_FW=float(np.sqrt(np.mean(fw ** 2))),
                             HW=st([x['HW'] for x in b4]), HW_hull=st([x['HW_hull'] for x in b4]), per_case={x['sid']: dict(FL=x['FL'], FW=x['FW'], HW=x['HW']) for x in b4})
            e3m = e3_cache.get((sname, mask)) or e3_cache.get((sname, 'd0'), {})
            mv = mv_rows(grp, e3m, wprior)
            ent['planes'] = {}
            for n in PLANES:
                R = [x for x in grp if x['plane'] == n]
                if not R:
                    continue
                Hm = np.array([x['E1'] + (float(predict(e3m[n], x['feats'])) if n in e3m else 0.0) for x in R])
                ent['planes'][n] = dict(n=len(R), hull=st([x['hull'] - x['H_true'] for x in R]), E1=st([x['E1'] - x['H_true'] for x in R]), E3=st(Hm - np.array([x['H_true'] for x in R])),
                                        W=st([x['W'] - x['W_true'] for x in R]), classes={c: int(sum(x['cls'] == c for x in R)) for c in ('regular', 'steep', 'single')})
            r2 = r2_cache.get((sname, mask))
            r2d0 = r2_cache.get((sname, 'd0'))
            ent['girth_holdout'], ent['girth_holdout_d0models'] = {}, {}
            for tag, rr in (('girth_holdout', r2), ('girth_holdout_d0models', r2d0)):
                if rr:
                    ho, _ = G2.run_holdout(rr, {'gt_render': mv}, 'default')
                    ent[tag] = ho.get('gt_render', {})
            ind, _ = G2.run_indomain({'gt_render': mv}, r2d0 or r2)
            ent['girth_indomain'] = ind.get('gt_render', {})
            # per-case LOO residuals of the in-domain fits, for the paired bootstrap against the base set
            ent['loo_resid'] = {}
            for n in GIRTH_PLANES:
                rows_ = mv.get(n)
                if not rows_:
                    continue
                W, Hp, FL, FW, Gt = G2.arrays(rows_)
                sids = np.array([x['sid'] for x in rows_])
                ent['loo_resid'][n] = {m: dict(sids=sids.tolist(), res=G2.loso_residuals(m, sids, W, Hp, Gt, FL, FW).tolist()) for m in ('m1', 'mFLFWH', 'mFWH', 'mFL')}
    # paired bootstrap of the in-domain girth RMS against the base set
    for mask in masks_f:
        base = out['sets'].get('C0', {}).get('F', {}).get(mask)
        if not base:
            continue
        for sname in SETS:
            ent = out['sets'].get(sname, {}).get('F', {}).get(mask)
            if not ent or sname == 'C0':
                continue
            ent['girth_indomain_vs_C0'] = {}
            for n in GIRTH_PLANES:
                for m in ('m1', 'mFLFWH'):
                    a, b = base['loo_resid'].get(n, {}).get(m), ent['loo_resid'].get(n, {}).get(m)
                    if a and b and a['sids'] == b['sids']:
                        ent['girth_indomain_vs_C0'].setdefault(n, {})[m] = dict(zip(('d_rms', 'lo', 'hi'), boot_diff(a['res'], b['res'])))
    return out, g_rows, g_b4, f_rows, f_b4


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ elevation study

def elevation_study(g_rows, g_b4, mask='d0', sets=('C0', 'F', 'R', 'FR')):
    """Height / width error against the lowest camera elevation of the set, over the sets without an added low view (the lowest elevation is then the natural one of the
    base cameras, 10-45 deg uniform per side camera)."""
    for sname in sets:
        grp = group(g_rows, set=sname, mask=mask)
        if grp and 'E3' not in grp[0]:
            add_e3_loso(grp)
    bins = [(10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50)]
    out = {}
    for n in PLANES:
        R = [x for x in g_rows if x['mask'] == mask and x['plane'] == n and x['ok'] and x['set'] in sets and 'E3' in x]
        out[n] = {}
        for lo, hi in bins:
            sel = [x for x in R if lo <= x['e_low'] < hi]
            out[n][f'{lo}-{hi}'] = dict(n=len(sel), E1=st([x['E1'] - x['H_true'] for x in sel]), E3=st([x['E3'] - x['H_true'] for x in sel]), hull=st([x['hull'] - x['H_true'] for x in sel]),
                                        W=st([x['W'] - x['W_true'] for x in sel]))
    hw = {}
    B = [x for x in g_b4 if x['mask'] == mask and x['ok'] and x['set'] in sets]
    for lo, hi in bins:
        sel = [x for x in B if lo <= x['e_low'] < hi]
        hw[f'{lo}-{hi}'] = dict(n=len(sel), HW=st([x['HW'] for x in sel]), FL=st([x['FL'] for x in sel]), FW=st([x['FW'] for x in sel]))
    return out, hw


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ report

def md_tables(out, el=None, hw_el=None):
    L = []
    sets = [s for s in out['sets_order'] if s in out['sets']]
    for mask in out['masks']:
        L += [f"### G tier, mask {mask}: B4 stations and heel width (all samples; the common usable set has {out['n_common'][mask]} samples)", '',
              '| set | n | usable (FL<=6, FW<=8) | FL err bias / SD (usable) | FW err bias / SD (usable) | HW direct bias / SD (usable) | FL, FW on the common set: SD / SD | HW on the common set bias / SD |', '|---|---|---|---|---|---|---|---|']
        for s in sets:
            e = out['sets'][s]['G'].get(mask)
            if not e:
                continue
            b, c = e['b4'], e['b4']['common']
            L.append(f"| {s} | {b['n']} | {b['usable']:.2f} | {fmt(b['FL_ok'])} | {fmt(b['FW_ok'])} | {fmt(b['HW_ok'])} | {c['FL'].get('sd', float('nan')):.2f} / {c['FW'].get('sd', float('nan')):.2f} | {fmt(c['HW'])} |")
        L.append('')
        for n in PLANES:
            L += [f"**{n}**, G tier, mask {mask}, common usable samples: height error vs truth, E1 / E3 (leave one person out) / hull; width error; classes regular / steep / single", '',
                  '| set | n | E1 bias / SD | E3 bias / SD | hull bias / SD | W bias / SD | classes |', '|---|---|---|---|---|---|---|']
            for s in sets:
                e = out['sets'][s]['G'].get(mask, {}).get('planes_common', {}).get(n)
                if not e:
                    continue
                c = e['classes']
                L.append(f"| {s} | {e['n']} | {fmt(e['E1'])} | {fmt(e['E3'])} | {fmt(e['hull'])} | {fmt(e['W'])} | {c['regular']} / {c['steep']} / {c['single']} |")
            L.append('')
    for mask in sorted({m for s in sets for m in out['sets'][s].get('F', {})}):
        L += [f'### Multiview 14 cases, mask {mask}: B4 and heel width', '',
              '| set | FL bias / SD | FW bias / SD | FL, FW both <=2 | both <=2 after removing the mean error of the other cases | HW direct bias / SD | HW hull band bias / SD |', '|---|---|---|---|---|---|---|']
        for s in sets:
            e = out['sets'][s].get('F', {}).get(mask)
            if not e:
                continue
            b = e['b4']
            L.append(f"| {s} | {fmt(b['FL'])} | {fmt(b['FW'])} | {b['both2']}/{b['n']} | {b['both2_unbiased']}/{b['n']} | {fmt(b['HW'])} | {fmt(b['HW_hull'])} |")
        L.append('')
        for n in PLANES:
            L += [f'**{n}**, Multiview, mask {mask}: height error (E3 = the G-tier model of the same set, hold-out), width error', '', '| set | E1 bias / SD | E3 bias / SD | hull bias / SD | W bias / SD | classes |', '|---|---|---|---|---|---|']
            for s in sets:
                e = out['sets'][s].get('F', {}).get(mask, {}).get('planes', {}).get(n)
                if not e:
                    continue
                c = e['classes']
                L.append(f"| {s} | {fmt(e['E1'])} | {fmt(e['E3'])} | {fmt(e['hull'])} | {fmt(e['W'])} | {c['regular']} / {c['steep']} / {c['single']} |")
            L.append('')
    for n in GIRTH_PLANES:
        for mask in out['masks']:
            L += [f'### Girth {n}, {LABEL}-trained: leave-one-person-out SD (bias) on the common usable G-tier samples, mask {mask}; sigma_req ' + ' / '.join(f'{v}' for v in SIGMA_REQ), '',
                  '| set | n | ' + ' | '.join(GIRTH_MODELS) + ' |', '|---|---|' + '---|' * len(GIRTH_MODELS)]
            for s in sets:
                gm = out['sets'][s]['G'].get(mask, {}).get('girth_meshes_common', {}).get(n)
                if not gm:
                    continue
                L.append(f"| {s} | {gm['m1']['n']} | " + ' | '.join(f"{gm[m]['sd']:.2f} ({gm[m]['bias']:+.2f})" for m in GIRTH_MODELS if m in gm) + ' |')
            L.append('')
        for mask in sorted({m for s in sets for m in out['sets'][s].get('F', {})}):
            L += [f'### Girth {n}, Multiview {mask}: {LABEL} models of the same mask (hold-out) | {LABEL} d0 models | in-domain leave-one-case-out (RMS of the residual, paired bootstrap difference to C0)', '',
                  '| set | model | hold-out bias / SD | d0 models bias / SD | in-domain LOO SD (bias) | in-domain RMS minus RMS of C0 (95 % CI) |', '|---|---|---|---|---|---|']
            for s in sets:
                e = out['sets'][s].get('F', {}).get(mask)
                if not e:
                    continue
                for m in ('m1', 'mFLFWH', 'mFL') if n == 'BG' else ('m1', 'mFWH', 'mFL'):
                    ho = e['girth_holdout'].get(n, {}).get(m)
                    h0 = e['girth_holdout_d0models'].get(n, {}).get(m)
                    ind = e['girth_indomain'].get(n, {}).get(m)
                    bd = e.get('girth_indomain_vs_C0', {}).get(n, {}).get(m)
                    if not (ho or h0):
                        continue
                    L.append(f"| {s} | {m} | " + (f"{ho['bias']:+.2f} / {ho['sd']:.2f}" if ho else '') + ' | ' + (f"{h0['bias']:+.2f} / {h0['sd']:.2f}" if h0 else '') + ' | '
                             + (f"{ind['sd']:.2f} ({ind['bias']:+.2f})" if ind else '') + ' | ' + (f"{bd['d_rms']:+.2f} ({bd['lo']:+.2f}, {bd['hi']:+.2f})" if bd else '') + ' |')
            L.append('')
    if el:
        L += ['### Height error against the lowest camera elevation (G tier d0, usable stations, sets C0 / F / R / FR, i.e. without an added low view; SD of the error, mm)', '',
              '| lowest elevation | ' + ' | '.join(f'{n} E1 / E3 / hull (n)' for n in PLANES) + ' | HW direct SD / bias |', '|---|' + '---|' * (len(PLANES) + 1)]
        for b in el[PLANES[0]]:
            cells = []
            for n in PLANES:
                e = el[n][b]
                cells.append(f"{e['E1'].get('sd', float('nan')):.2f} / {e['E3'].get('sd', float('nan')):.2f} / {e['hull'].get('sd', float('nan')):.2f} ({e['n']})")
            h = hw_el[b]['HW']
            L.append(f'| {b} | ' + ' | '.join(cells) + f" | {h.get('sd', float('nan')):.2f} / {h.get('bias', float('nan')):+.2f} |")
        L.append('')
    return L


def main():
    global SETS, LABEL
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--f3d', required=True)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--sets', nargs='*', default=SETS)
    ap.add_argument('--out-json', default=None)
    ap.add_argument('--report', default=None)
    ap.add_argument('--no-elevation', action='store_true')
    ap.add_argument('--truth-shift', default=None, help="JSON {sid: {plane: mm}} added to the girth truth of the Multiview cases (open-bottom rule correction of IG_GB: cut[arch] - cut[0])")
    ap.add_argument('--label', default='Meshes', help="name of the G-tier training domain in the tables ('Meshes' or 'UQ')")
    a = ap.parse_args()
    SETS = list(a.sets)
    LABEL = a.label
    gs, fs = load_dir(a.g), load_dir(a.f3d)
    shift = json.load(open(a.truth_shift)) if a.truth_shift else None
    out, g_rows, g_b4, f_rows, f_b4 = analyse(gs, fs, a.truth, shift)
    el = hw_el = None
    if not a.no_elevation:
        el, hw_el = elevation_study(g_rows, g_b4)
        out['elevation'], out['elevation_hw'] = el, hw_el
    if a.out_json:
        json.dump(out, open(a.out_json, 'w'), default=float)
    txt = '\n'.join(md_tables(out, el, hw_el))
    print(txt)
    if a.report:
        open(a.report, 'w').write(txt)


if __name__ == '__main__':
    main()
