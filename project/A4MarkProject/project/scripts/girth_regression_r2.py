"""Girth regression G_hat = f(W, H') of the plan 'MVP second version' (围度精度方案 section 2.3): R1 on the true widths / heights of the Foot3D Meshes (pose A), R2 on the
widths / heights that B4 measures on masks rendered from the same scans (G tier), both with leave-one-person-out (LOSO) residuals, sigma_reg, and the k68 / k95 of the
standardised residuals; the Foot3D Multiview 14 cases are the hold-out (coverage only, k is not reset on them).

    python scripts/girth_regression_r2.py --truth meshes_truth.json --g <g_tier dir> --f3d <f3d_eval dir> [--e3 direct_measure/height_e3.json]
        [--out-json direct_measure/girth_regression.json] [--report report.md]

Models (per plane BG, IG_GB; IG, D as controls):
  m0   G = 2 s (W + H')                       one parameter, s = shape coefficient (the plan's simplest form)
  m1   G = a + b W + c H'                     three parameters
  m2   G = 2 (s0 + s1 H'/W) (W + H')          two parameters, the shape coefficient follows the height-to-width ratio
  mFL  G = a + b FL + c FW                    reference without any section measurement (FL, FW of the case)
  mFWH G = a + b FW + c H'                    the section width is replaced by FW (BG passes through the two extremes of FW; W / FW = 1.02 +- 0.015 at BG), so the
                                              gross errors of the hull reading of W cannot enter
  mFLFWH  G = a + b FL + c FW + d H'          the same with FL
H' = H / ewz (the in-plane height of an oblique section); training rows of R2 are the G-tier samples whose B4 stations are usable (FL error <= 6 mm and FW error <= 8 mm).
Heights are E1, or 'default' = the E3 correction for BG (as the deployed `DEFAULT_METHODS`); the E3 correction of a training row is itself leave-one-person-out.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from direct_measure.height_e3 import FEATURES, apply_e3, fit_ridge, plane_features, predict  # noqa: E402
from direct_measure.height_output import DEFAULT_METHODS  # noqa: E402

PLANES = ('BG', 'IG_GB', 'IG', 'D')
VIEWS = ('top', 'medial', 'lateral')
TAU = {'BG': 1.85, 'IG_GB': 1.94}
SIGMA_REQ = {'Δ_adj 0': 1.85, 'Δ_adj 2': 2.43, 'Δ_adj 3.5': 2.85, 'Δ_adj 8': 4.12}
MODELS = ('m0', 'm1', 'm2', 'mFWH', 'mFLFWH', 'mFL')


def design(model, W, Hp, FL=None, FW=None):
    W, Hp = np.asarray(W, float), np.asarray(Hp, float)
    if model == 'm0':
        return (2 * (W + Hp))[:, None]
    if model == 'm1':
        return np.c_[np.ones(len(W)), W, Hp]
    if model == 'm2':
        x = 2 * (W + Hp)
        return np.c_[x, x * Hp / W]
    if model == 'mFL':
        return np.c_[np.ones(len(W)), FL, FW]
    if model == 'mFWH':
        return np.c_[np.ones(len(W)), FW, Hp]
    if model == 'mFLFWH':
        return np.c_[np.ones(len(W)), FL, FW, Hp]
    raise ValueError(model)


def fit(model, X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def loso_residuals(model, sids, W, Hp, G, FL=None, FW=None):
    """Residual (truth - prediction) of every row from a fit on the other persons."""
    X = design(model, W, Hp, FL, FW)
    res = np.zeros(len(G))
    for s in np.unique(sids):
        te = sids == s
        c = fit(model, X[~te], G[~te])
        res[te] = G[te] - X[te] @ c
    return res


def stat(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if len(e) < 2:
        return f'n={len(e)}'
    return f'n={len(e)} bias {e.mean():+.2f} SD {e.std(ddof=1):.2f} RMS {np.sqrt(np.mean(e ** 2)):.2f} p95|e| {np.quantile(np.abs(e), .95):.2f} max|e| {np.abs(e).max():.2f}'


def cls_of(f):
    return 'single' if f['single'] else ('steep' if f['steep'] else 'regular')


# ----------------------------------------------------------------------------------------------------------------------------------------------- R1

def run_r1(truth_path, exclude=()):
    scans = [r for r in json.load(open(truth_path))['scans'] if r['sid'] not in exclude]
    out, L = {}, ['## R1: true W, H\' of the Meshes (pose A), leave one person out', '']
    for n in PLANES:
        sids = np.array([r['sid'] for r in scans])
        W = np.array([r['planes'][n]['W'] for r in scans])
        Hp = np.array([r['planes'][n]['Hp'] for r in scans])
        G = np.array([r['planes'][n]['G'] for r in scans])
        FL = np.array([r['FL'] for r in scans])
        FW = np.array([r['FW'] for r in scans])
        L.append(f'**{n}**  n={len(G)}  G {G.mean():.1f} +- {G.std(ddof=1):.1f} mm;  W {W.mean():.1f}, H\' {Hp.mean():.1f}')
        L += ['', '| model | LOSO residual (truth - prediction) | parameters (all persons) |', '|---|---|---|']
        out[n] = {}
        for m in MODELS:
            res = loso_residuals(m, sids, W, Hp, G, FL, FW)
            c = fit(m, design(m, W, Hp, FL, FW), G)
            out[n][m] = dict(coef=c.tolist(), sd_loso=float(res.std(ddof=1)), rms_loso=float(np.sqrt(np.mean(res ** 2))), bias_loso=float(res.mean()), p95=float(np.quantile(np.abs(res), .95)), n=len(G))
            L.append(f'| {m} | {stat(res)} | {np.array2string(c, precision=3)} |')
        L.append('')
    return out, L


# ----------------------------------------------------------------------------------------------------------------------------------------------- R2

def load_g_rows(g_dir, e3, max_fl_err=6.0, max_fw_err=8.0):
    """One row per (sample, plane) with the B4 W, E1 H, ewz, class, truth; plus 'oracle' station rows for the E3 training."""
    rows = []
    for f in sorted(glob.glob(f'{g_dir}/*.json')):
        r = json.load(open(f))
        if 'error' in r:
            continue
        ok = abs(r['B4']['FL'] - r['truth']['FL']) <= max_fl_err and abs(r['B4']['FW'] - r['truth']['FW']) <= max_fw_err
        cams = [r['cameras'][v] for v in VIEWS]
        for var, key in (('b4', 'heights'), ('oracle', 'heights_oracle')):
            if var == 'b4' and not ok:
                continue
            for n in PLANES:
                h = r[key].get(n)
                t = r['truth']['planes'][n]
                feats = plane_features(h, cams) if h else None
                if feats is None or not h.get('E1') or h.get('W') is None or not np.isfinite(h['W']):
                    continue
                rows.append(dict(sid=r['sid'], k=r['k'], var=var, plane=n, feats=feats, cls=cls_of(feats), W=h['W'], ewz=h['ewz'], E1=h['E1']['H'], hull=h['H_hull'],
                                 G=t['G'], H_true=t['H'], W_true=t['W'], FL=r['truth']['FL'], FW=r['truth']['FW'],
                                 FLb=r['B4']['FL'] if var == 'b4' else r['truth']['FL'], FWb=r['B4']['FW'] if var == 'b4' else r['truth']['FW']))
    # leave-one-person-out E3 correction (trained on the b4 + oracle rows of the other persons, as the deployed model)
    for n in PLANES:
        R = [x for x in rows if x['plane'] == n]
        sids = np.array([x['sid'] for x in R])
        X = np.array([[x['feats'][k] for k in FEATURES] for x in R])
        y = np.array([x['H_true'] - x['E1'] for x in R])
        lam = e3['planes'][n]['lam'] if e3 and n in e3['planes'] else 3.0
        pred = np.zeros(len(R))
        for s in np.unique(sids):
            te = sids == s
            m = fit_ridge(X[~te], y[~te], lam)
            pred[te] = predict(m, [R[i]['feats'] for i in np.nonzero(te)[0]])
        for x, p in zip(R, pred):
            x['E3'] = x['E1'] + float(p)
    return rows


def fit_w_prior(truth_path, exclude=(), clip_k=3.0):
    """Plane width predicted from FL and FW (Meshes truth): W ~ a + b FW + c FL with the residual sd.  BG passes through the two extremes of FW, so W is FW within
    1.3 mm; the oblique plane of IG_GB is looser (3.3 mm).  Used to keep gross errors of the hull reading of W (a leg or a far part of the hull in the section) out of the
    regression: W_rob = W_prior + clip(W - W_prior, +-clip_k sd)."""
    scans = [r for r in json.load(open(truth_path))['scans'] if r['sid'] not in exclude]
    out = {}
    for n in PLANES:
        W = np.array([r['planes'][n]['W'] for r in scans])
        A = np.c_[np.ones(len(W)), [r['FW'] for r in scans], [r['FL'] for r in scans]]
        c = np.linalg.lstsq(A, W, rcond=None)[0]
        out[n] = dict(coef=c.tolist(), sd=float((W - A @ c).std(ddof=3)), clip_k=clip_k)
    return out


def robust_w(W, FL, FW, prior):
    W, FL, FW = np.asarray(W, float), np.asarray(FL, float), np.asarray(FW, float)
    pred = prior['coef'][0] + prior['coef'][1] * FW + prior['coef'][2] * FL
    return pred + np.clip(W - pred, -prior['clip_k'] * prior['sd'], prior['clip_k'] * prior['sd'])


def heights_of(row, scheme):
    n = row['plane']
    h = row['E3'] if (scheme == 'default' and DEFAULT_METHODS[n] == 'E3') else row['E1']
    return h / row['ewz']


def sigma_by_class(res, cls, min_n=8):
    """RMS of the LOSO residual per uncertainty class (pooled RMS where a class has too few rows)."""
    pooled = float(np.sqrt(np.mean(res ** 2)))
    out = {}
    for c in ('regular', 'steep', 'single'):
        m = cls == c
        out[c] = dict(n=int(m.sum()), rms=float(np.sqrt(np.mean(res[m] ** 2))) if m.sum() >= min_n else pooled, bias=float(res[m].mean()) if m.sum() else 0.0)
    out['pooled'] = dict(n=len(res), rms=pooled, bias=float(res.mean()))
    return out


def kq(res, sig):
    z = np.abs(res) / sig
    return float(np.quantile(z, 0.68)), float(np.quantile(z, 0.95))


def run_r2(rows, scheme, var='b4', wprior=None):
    out, L = {}, []
    for n in PLANES:
        R = [x for x in rows if x['plane'] == n and x['var'] == var]
        if len(R) < 30:
            continue
        sids = np.array([x['sid'] for x in R])
        cls = np.array([x['cls'] for x in R])
        W = np.array([x['W'] for x in R])
        Hp = np.array([heights_of(x, scheme) for x in R])
        G = np.array([x['G'] for x in R])
        FL = np.array([x['FLb'] for x in R])
        FW = np.array([x['FWb'] for x in R])
        if wprior is not None:
            W = robust_w(W, FL, FW, wprior[n])
        out[n] = {}
        L += [f'**{n}** ({scheme} heights, {var} stations)  rows {len(R)}, persons {len(np.unique(sids))}; classes ' + ', '.join(f'{c} {int((cls == c).sum())}' for c in ('regular', 'steep', 'single')), '',
              '| model | LOSO residual | by class: regular / steep / single (RMS) | sigma pooled | k68 / k95 (pooled) | k68 / k95 (class sigma) |', '|---|---|---|---|---|---|']
        for m in MODELS:
            res = loso_residuals(m, sids, W, Hp, G, FL, FW)
            sc = sigma_by_class(res, cls)
            sig_row = np.array([sc[c]['rms'] for c in cls])
            kp = kq(res, sc['pooled']['rms'])
            kc = kq(res, sig_row)
            c = fit(m, design(m, W, Hp, FL, FW), G)
            out[n][m] = dict(coef=c.tolist(), sigma=sc, k68_pooled=kp[0], k95_pooled=kp[1], k68_class=kc[0], k95_class=kc[1], sd_loso=float(res.std(ddof=1)), bias_loso=float(res.mean()),
                             n=len(R), n_persons=int(len(np.unique(sids))), scheme=scheme, var=var)
            L.append(f"| {m} | {stat(res)} | {sc['regular']['rms']:.2f} / {sc['steep']['rms']:.2f} / {sc['single']['rms']:.2f} | {sc['pooled']['rms']:.2f} | {kp[0]:.2f} / {kp[1]:.2f} | {kc[0]:.2f} / {kc[1]:.2f} |")
        L.append('')
    return out, L


# ----------------------------------------------------------------------------------------------------------------------------------------------- hold-out

def load_multiview(f3d_dir, e3, scheme, exclude_sam=('0042',), wprior=None, wkey='W'):
    """Rows of the Foot3D Multiview records: B4 W, height H' (scheme), B4 FL / FW, the truth G, true W, H', FL, FW; per mask type and plane.  `wkey` 'W_hull': the hull-section width
    (full extent in z >= 1 mm, the definition of the scan W) in place of the B4 width at the prior heights (girth method v3); a plane without it has no row."""
    out = {}
    for f in sorted(glob.glob(f'{f3d_dir}/*.json')):
        r = json.load(open(f))
        if 'error' in r or (r['kind'] == 'sam' and r['sid'] in exclude_sam):
            continue
        for n in PLANES:
            h = r['heights'][n]
            feats = plane_features(h, r['cameras'])
            if feats is None or not h.get('E1') or h.get('W') is None or (wkey != 'W' and not np.isfinite(h.get(wkey) if h.get(wkey) is not None else np.nan)):
                continue
            H = h['E1']['H']
            if scheme == 'default' and DEFAULT_METHODS[n] == 'E3' and e3:
                e = apply_e3(h, r['cameras'], e3['planes'], n)
                H = H if e is None else e
            t = r['truth']['planes'][n]
            W = h[wkey] if wprior is None else float(robust_w([h[wkey]], [r['B4']['FL']], [r['B4']['FW']], wprior[n])[0])
            out.setdefault(r['kind'], {}).setdefault(n, []).append(dict(sid=r['sid'], cls=cls_of(feats), W=W, W_raw=h[wkey], Hp=H / h['ewz'], G=t['G'], FL=r['B4']['FL'], FW=r['B4']['FW'], W_true=t['W'],
                                                                         Hp_true=t['Hp'], FL_true=r['truth']['FL'], FW_true=r['truth']['FW']))
    return out


def arrays(rows, true=False):
    f = (lambda k: np.array([x[k + '_true' if true else k] for x in rows], float))
    return f('W'), f('Hp'), f('FL'), f('FW'), np.array([x['G'] for x in rows], float)


def run_holdout(r2, mv, scheme):
    """The coefficients fitted on all Meshes rows of R2 applied to the Multiview records."""
    L, out = [], {}
    for kind in ('gt_render', 'sam'):
        L += [f'### Foot3D Multiview hold-out, {kind} masks, heights: {scheme}', '']
        for n in ('BG', 'IG_GB'):
            rows = mv.get(kind, {}).get(n)
            if not rows or n not in r2:
                continue
            W, Hp, FL, FW, G = arrays(rows)
            Wt, Hpt, FLt, FWt, _ = arrays(rows, true=True)
            L += [f'**{n}**  n={len(rows)}', '', '| model | error (G_hat - truth) | within k68 sigma(class) | within k95 sigma(class) | median sigma_class | with TRUE W, H\', FL, FW as inputs |', '|---|---|---|---|---|---|']
            out.setdefault(kind, {})[n] = {}
            for m in MODELS:
                if m not in r2[n]:
                    continue
                c = np.array(r2[n][m]['coef'])
                err = design(m, W, Hp, FL, FW) @ c - G
                errt = design(m, Wt, Hpt, FLt, FWt) @ c - G
                sc = r2[n][m]['sigma']
                sig = np.array([sc[x['cls']]['rms'] for x in rows])
                c68 = float((np.abs(err) <= r2[n][m]['k68_class'] * sig).mean())
                c95 = float((np.abs(err) <= r2[n][m]['k95_class'] * sig).mean())
                out[kind][n][m] = dict(bias=float(err.mean()), sd=float(err.std(ddof=1)), mae=float(np.abs(err).mean()), maxabs=float(np.abs(err).max()), cov68=c68, cov95=c95,
                                       median_sigma=float(np.median(sig)), n=len(rows), bias_true_inputs=float(errt.mean()), sd_true_inputs=float(errt.std(ddof=1)))
                L.append(f'| {m} | {stat(err)} | {c68:.2f} | {c95:.2f} | {np.median(sig):.2f} | bias {errt.mean():+.2f} SD {errt.std(ddof=1):.2f} |')
            L.append('')
    return out, L


def run_indomain(mv, r2_meshes=None):
    """Leave-one-case-out on the Multiview records themselves (n = 14 / 13): what sigma_reg would be with in-domain training data.  `offset`: the coefficients of the
    Meshes fit with only the intercept re-fitted on the other Multiview cases."""
    L, out = [], {}
    for kind in ('gt_render', 'sam'):
        L += [f'### Foot3D Multiview, leave one CASE out on Multiview itself, {kind} masks', '']
        for n in ('BG', 'IG_GB'):
            rows = mv.get(kind, {}).get(n)
            if not rows:
                continue
            W, Hp, FL, FW, G = arrays(rows)
            sids = np.array([x['sid'] for x in rows])
            L += [f'**{n}**  n={len(rows)}', '', '| model | LOO residual with B4 inputs | LOO residual with TRUE inputs |', '|---|---|---|']
            out.setdefault(kind, {})[n] = {}
            for m in MODELS:
                res = loso_residuals(m, sids, W, Hp, G, FL, FW)
                Wt, Hpt, FLt, FWt, _ = arrays(rows, true=True)
                rest = loso_residuals(m, sids, Wt, Hpt, G, FLt, FWt)
                out[kind][n][m] = dict(sd=float(res.std(ddof=1)), bias=float(res.mean()), rms=float(np.sqrt(np.mean(res ** 2))), sd_true=float(rest.std(ddof=1)), rms_true=float(np.sqrt(np.mean(rest ** 2))), n=len(rows))
                L.append(f'| {m} | {stat(res)} | {stat(rest)} |')
            if r2_meshes and n in r2_meshes:
                for m in ('m1', 'mFWH'):
                    if m not in r2_meshes[n]:
                        continue
                    c = np.array(r2_meshes[n][m]['coef'])
                    pred = design(m, W, Hp, FL, FW) @ c
                    res = np.zeros(len(G))
                    for i in range(len(G)):
                        off = np.mean(np.delete(G - pred, i))
                        res[i] = G[i] - (pred[i] + off)
                    L.append(f'| {m} Meshes coefficients + intercept re-fitted (offset) | {stat(res)} | |')
                    out[kind][n][m + '_offset'] = dict(sd=float(res.std(ddof=1)), bias=float(res.mean()), rms=float(np.sqrt(np.mean(res ** 2))), n=len(G))
            L.append('')
    return out, L


def run_fit_height(mv, p0_path, wprior):
    """BG / IG_GB in-domain leave-one-case-out with the height from (a) B4, (b) the FOCUS-O multistart fit of the same case (scene height, P0 step 2), (c) their mean,
    the width from B4 (robust)."""
    p0 = {r['case']: r for r in json.load(open(p0_path))}
    L, out = [], {}
    for kind in ('gt_render', 'sam'):
        L += [f'### Height input from the FIND fit, in-domain leave one case out, {kind} masks, W = B4 width (robust)', '']
        for n in ('BG', 'IG_GB'):
            rows = [x for x in mv.get(kind, {}).get(n, []) if x['sid'] in p0 and p0[x['sid']]['planes'][n].get('fits', {}).get('multistart_selected')]
            if len(rows) < 8:
                continue
            ewz = np.array([x['Hp_true'] / p0[x['sid']]['planes'][n]['truth']['height'] for x in rows])      # = 1 / ewz of the plane (truth geometry, the same as B4's)
            Hfit = np.array([p0[x['sid']]['planes'][n]['fits']['multistart_selected']['height'] for x in rows]) * ewz
            W, Hb, FL, FW, G = arrays(rows)
            sids = np.array([x['sid'] for x in rows])
            L += [f'**{n}**  n={len(rows)};  fit height - truth height: ' + stat(Hfit - np.array([x['Hp_true'] for x in rows])), '', '| model | H\' from B4 | H\' from the fit | mean of the two |', '|---|---|---|---|']
            out.setdefault(kind, {})[n] = {}
            for m in ('m0', 'm1', 'm2'):
                cells = []
                for tag, H in (('b4', Hb), ('fit', Hfit), ('mean', 0.5 * (Hb + Hfit))):
                    res = loso_residuals(m, sids, W, H, G, FL, FW)
                    out[kind][n][f'{m}_{tag}'] = dict(sd=float(res.std(ddof=1)), rms=float(np.sqrt(np.mean(res ** 2))), bias=float(res.mean()), n=len(rows))
                    cells.append(f'SD {res.std(ddof=1):.2f} / RMS {np.sqrt(np.mean(res ** 2)):.2f}')
                L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
            L.append('')
    return out, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth', required=True)
    ap.add_argument('--g', required=True)
    ap.add_argument('--f3d', required=True)
    ap.add_argument('--e3', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'direct_measure', 'height_e3.json'))
    ap.add_argument('--out-json', default=None)
    ap.add_argument('--out-model', default=None, help='compact model file (coefficients, sigma by class, k68 / k95, hold-out and in-domain numbers of the models of the tag `default+robust W`)')
    ap.add_argument('--report', default=None)
    ap.add_argument('--exclude-meshes', nargs='*', default=[])
    ap.add_argument('--p0-cases', default=None, help='p0_girth_bounds_cases.json (P0 step 2): adds the comparison with the height of the FIND fit')
    a = ap.parse_args()
    e3 = json.load(open(a.e3)) if os.path.exists(a.e3) else None
    L = ['# Girth regression R1 / R2 (task 5c)', '']
    r1, l1 = run_r1(a.truth, tuple(a.exclude_meshes))
    L += l1
    rows = load_g_rows(a.g, e3)
    result = dict(r1=r1, r2={}, holdout={}, planes=list(PLANES), sigma_req=SIGMA_REQ, tau=TAU)
    wprior = fit_w_prior(a.truth, tuple(a.exclude_meshes))
    result['w_prior'] = wprior
    L += ['## Prior of the plane width from FL and FW (Meshes truth)', ''] + [f"- {n}: W = {p['coef'][0]:.2f} + {p['coef'][1]:.3f} FW + {p['coef'][2]:.3f} FL, residual sd {p['sd']:.2f} mm, clipped at +-{p['clip_k']:g} sd" for n, p in wprior.items()] + ['']
    for scheme, rob in (('E1', False), ('default', False), ('default', True)):
        tag = f'{scheme}{"+robust W" if rob else ""}'
        wp = wprior if rob else None
        L += [f'## R2: widths and heights measured by B4 on rendered masks of the Meshes (G tier), heights {tag}', '']
        r2, l2 = run_r2(rows, scheme, 'b4', wp)
        L += l2
        result['r2'][tag] = r2
        if scheme == 'default':
            L += [f'## R2 with the oracle stations (truth axis / pternion / FL; FL and FW inputs = truth), heights {tag}', '']
            r2o, l2o = run_r2(rows, scheme, 'oracle', wp)
            L += l2o
            result['r2']['oracle_' + tag] = r2o
        mv = load_multiview(a.f3d, e3, scheme, wprior=wp)
        ho, lh = run_holdout(r2, mv, tag)
        result['holdout'][tag] = ho
        L += [f'## Hold-out {tag} (coefficients fitted on the Meshes R2 rows)', ''] + lh
        ind, li = run_indomain(mv, r2)
        result.setdefault('indomain', {})[tag] = ind
        L += [f'## In-domain reference {tag} (leave one case out on the 14 / 13 Multiview cases)', ''] + li
    if a.p0_cases:
        mv = load_multiview(a.f3d, e3, 'default', wprior=wprior)
        fh, lf = run_fit_height(mv, a.p0_cases, wprior)
        result['fit_height'] = fh
        L += ['## Height from the FIND fit instead of B4 (BG, IG_GB)', ''] + lf
    # tau / sigma_req line
    L += ['## sigma_G against the task', '', 'sigma_req (GB/T 3293 chance constraint, tight eps 1 %, loose eps 10 %): ' + ', '.join(f'{k} {v:.2f}' for k, v in SIGMA_REQ.items()) + f' mm; tau BG {TAU["BG"]}, IG_GB {TAU["IG_GB"]} mm', '']
    txt = '\n'.join(L)
    print(txt)
    if a.out_model:
        tag = 'default+robust W'
        models = {}
        for n in ('BG', 'IG_GB'):
            models[n] = {}
            for m in MODELS:
                r = result['r2'][tag].get(n, {}).get(m)
                if r is None:
                    continue
                models[n][m] = dict(coef=r['coef'], sigma_by_class={c: v['rms'] for c, v in r['sigma'].items() if isinstance(v, dict)}, k68=r['k68_class'], k95=r['k95_class'],
                                    sd_loso=r['sd_loso'], bias_loso=r['bias_loso'], n_rows=r['n'], n_persons=r['n_persons'],
                                    holdout={k: result['holdout'][tag].get(k, {}).get(n, {}).get(m) for k in ('gt_render', 'sam')},
                                    indomain_loo={k: result['indomain'][tag].get(k, {}).get(n, {}).get(m) for k in ('gt_render', 'sam')})
        json.dump(dict(models=models, w_prior=wprior, design='m0: G = c0 * 2 (W + H\'); m1: G = c0 + c1 W + c2 H\'; m2: G = 2 (c0 + c1 H\'/W) (W + H\'); mFWH: c0 + c1 FW + c2 H\'; mFLFWH: c0 + c1 FL + c2 FW + c3 H\'; mFL: c0 + c1 FL + c2 FW; '
                       'H\' = H / ewz; W robust = w_prior(FL, FW) + clip(W - w_prior, +-3 sd)', training='Foot3D Meshes pose A, 33 persons, B4 inputs on rendered masks of the G tier (b4 stations), heights: E1 / E3 as DEFAULT_METHODS',
                       status='dev_estimate; Meshes pose A is out of domain for standing feet (heights lower by 10 mm, IG_GB shape index 0.74 vs 0.81 on Foot3D Multiview): the models with H or W are biased on the Multiview '
                              'hold-out, see holdout; refit in domain before use', recommended=dict(BG='mFLFWH', IG_GB='mFL')), open(a.out_model, 'w'), indent=1, default=float)
    if a.report:
        open(a.report, 'w').write(txt)
    if a.out_json:
        json.dump(result, open(a.out_json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
