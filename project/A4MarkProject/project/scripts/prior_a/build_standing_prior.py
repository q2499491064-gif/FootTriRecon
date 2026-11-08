"""Build the standing priors of plan A from the H6 frozen-FIND fits (latents x = [shape, pose]).

    python scripts/prior_a/build_standing_prior.py --fits <h6 out folder or h6_per_scan.json> [...] --variant recenter --out <prior.npz>
    python scripts/prior_a/build_standing_prior.py --fits ... --variant loading --alpha 0.8 --out <prior.npz>

Variants (decision thread 2026-10-22: main tier "re-centring", ablations beside it):
  recenter   main tier. Ningbo (both feet, weight shared: ~0.5 body weight per foot) + UQ fBW as fitted.
  loading    ablation "loading deformation". Ningbo + UQ subjects with both fits, moved from mBW (seated) towards fBW by alpha:
             x = x_mBW + alpha (x_fBW - x_mBW). UQ fBW carries about one body weight on the scanned foot, our feet about half;
             alpha = 0.8 is fixed before any run from the literature (Xiong 2009: most of the deformation is done at half weight;
             learning thread round 4), not calibrated on any data (decision thread 2026-10-22; the non-CC0 UQ repeated-scan set with a
             half-weight level is not requested). alpha 0.5 / 1.0 are reported beside it only (likelihood table).
  uq_only    ablation: UQ fBW alone (no Asian data).
  uq_shift   ablation "Asian mean shift": the covariance of uq_only, the mean moved to the Ningbo mean.

Every dataset not in the variant's training rows is scored, never used: Foot3D Multiview (`foot3d_mv`, the guard set), the development
subjects (`p01`, `p02`) and whatever UQ load level the variant does not train on. The sealed group must not be in the input (refused).
Writes <prior.npz> and <prior>.report.json: rank and noise (cross-validated), the energy E of every row (training rows leave-one-out, so
they are held-out numbers too), E at the zero latents (where FOCUS-O starts) and the energy of each dataset mean.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from reconstruction.shape_prior.standing_prior import StandingPrior, fit_cv, fit_ppca, file_sha256  # noqa: E402

SEALED = ('p03', 'p04', 'p05', 'p06')
VARIANTS = ('recenter', 'loading', 'uq_only', 'uq_shift')


def read_rows(paths):
    rows = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(glob.glob(os.path.join(p, '*.json'))):
                r = json.load(open(f, encoding='utf-8'))
                if isinstance(r, dict) and 'params' in r:
                    rows.append(r)
        else:
            d = json.load(open(p, encoding='utf-8'))
            rows += d['rows'] if isinstance(d, dict) else d
    seen, out = set(), []
    for r in rows:
        key = (r['dataset'], r['name'])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def latent(r):
    return np.r_[r['params']['shape'], r['params']['pose']]


def subject(r):
    return r['name'].split('_')[0]


def uq_pairs(rows):
    f = {subject(r): latent(r) for r in rows if r['dataset'] == 'uq_fBW'}
    m = {subject(r): latent(r) for r in rows if r['dataset'] == 'uq_mBW'}
    return {s: (m[s], f[s]) for s in sorted(set(f) & set(m))}


def training_set(rows, variant, alpha):
    """(X, labels): the rows a variant trains on; labels are (dataset, name) keys of the rows that enter as they are."""
    nb = [r for r in rows if r['dataset'] == 'ningbo']
    fb = [r for r in rows if r['dataset'] == 'uq_fBW']
    if variant == 'recenter':
        use = nb + fb
        return np.array([latent(r) for r in use]), [(r['dataset'], r['name']) for r in use]
    if variant in ('uq_only', 'uq_shift'):
        return np.array([latent(r) for r in fb]), [(r['dataset'], r['name']) for r in fb]
    if variant == 'loading':
        pairs = uq_pairs(rows)
        X = [latent(r) for r in nb] + [m + alpha * (f - m) for m, f in pairs.values()]
        return np.array(X), [(r['dataset'], r['name']) for r in nb] + [('uq_loading', s) for s in pairs]
    raise ValueError(variant)


def build(rows, variant, alpha=0.8):
    X, labels = training_set(rows, variant, alpha)
    prior = fit_cv(X)
    if variant == 'uq_shift':
        nb = np.array([latent(r) for r in rows if r['dataset'] == 'ningbo'])
        prior.meta['mean_shift'] = dict(to='ningbo mean', norm=float(np.linalg.norm(nb.mean(0) - prior.mu)), n_ningbo=len(nb))
        prior.mu = nb.mean(0)
    prior.meta.update(variant=variant, alpha=alpha if variant == 'loading' else None,
                      train={d: sum(1 for l in labels if l[0] == d) for d in sorted({l[0] for l in labels})})
    return prior, X, labels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fits', nargs='+', required=True)
    ap.add_argument('--variant', choices=VARIANTS, default='recenter')
    ap.add_argument('--alpha', type=float, default=0.8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    rows = read_rows(a.fits)
    bad = [r['name'] for r in rows if r['dataset'].lower() in SEALED or any(s in r['name'].lower() for s in SEALED)]
    if bad:
        raise SystemExit(f'sealed subjects in the input, refused: {bad[:5]}')
    prior, X, labels = build(rows, a.variant, a.alpha)
    prior.meta.update(source='frozen FIND model_v1 fits of scripts/h6 (canonical frame, L2 0.05 on the latents)',
                      latents='x = [shape(100), pose(100)]; right feet mirrored to the left FIND foot')
    prior.save(a.out)
    loo = {}
    for i, key in enumerate(labels):
        p = fit_ppca(np.delete(X, i, 0), prior.meta['k'], prior.s2)
        if a.variant == 'uq_shift':
            p.mu = prior.mu
        loo[key] = float(p.energy(X[i]))
    per = {}
    for r in rows:
        key = (r['dataset'], r['name'])
        per.setdefault(r['dataset'], []).append(loo.get(key, float(prior.energy(latent(r)))))
    if a.variant == 'loading':
        per['uq_loading'] = [v for k, v in loo.items() if k[0] == 'uq_loading']
    trained = {l[0] for l in labels}
    summary = {d: dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(np.max(v)),
                       role='train (leave-one-out)' if d in trained else 'scored only') for d, v in per.items() if v}
    means = {d: float(prior.energy(np.mean([latent(r) for r in rows if r['dataset'] == d], 0))) for d in per if d != 'uq_loading'}
    meta = {k: v for k, v in prior.meta.items() if k != 'selection'}
    meta['selection'] = {k: v for k, v in prior.meta['selection'].items() if k != 'grid'}
    report = dict(prior=os.path.basename(a.out), sha256=file_sha256(a.out), meta=meta, cv_grid=prior.meta['selection']['grid'], s2=prior.s2,
                  lam_top5=prior.lam[:5].tolist(), energy_at_zero=float(prior.energy(np.zeros(prior.D))),
                  energy_by_dataset=summary, energy_of_dataset_mean=means)
    rp = os.path.splitext(a.out)[0] + '.report.json'
    json.dump(report, open(rp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != 'cv_grid'}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
