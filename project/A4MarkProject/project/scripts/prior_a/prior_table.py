"""Shape-space ablation of plan A without any photo fit: how likely each prior variant finds the 3D-fitted latents of feet it never saw.

    python scripts/prior_a/prior_table.py --fits <h6 out folder or h6_per_scan.json> [...] --out <table.json> [--alphas 0.5 0.8 1.0]

For each variant of build_standing_prior.py (recenter; loading at each alpha; uq_only; uq_shift): mean log-likelihood per dimension and
median energy E of the H6 fits of the development subjects (p01, p02 when present), Foot3D Multiview and of every training dataset by
leave-one-subject-out. These are scan fits (the shape a perfect fit would reach), not MVP outputs; the table says which prior puts our
subjects' true shapes in a likely place. It is an evaluation on the development set (post hoc), never a choice of the main tier.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_standing_prior import SEALED, build, latent, read_rows, subject, training_set  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from reconstruction.shape_prior.standing_prior import fit_ppca, log_likelihood  # noqa: E402

TARGETS = ('p01', 'p02', 'foot3d_mv', 'ningbo', 'uq_fBW', 'uq_mBW')


def refit(rows, variant, alpha, full):
    """The variant refitted without the held-out subject, with the rank and noise the cross-validation chose on all rows (re-running the
    cross-validation for every held-out subject changes them little and costs minutes per subject)."""
    X, _ = training_set(rows, variant, alpha)
    p = fit_ppca(X, full.meta['k'], full.s2)
    if variant == 'uq_shift':
        p.mu = np.array([latent(r) for r in rows if r['dataset'] == 'ningbo']).mean(0)
    return p


def score(prior, Y):
    return dict(n=len(Y), ll_per_dim=float(np.mean(log_likelihood(prior, Y)) / prior.D), median_E=float(np.median(prior.energy(Y))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fits', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--alphas', nargs='+', type=float, default=[0.5, 0.8, 1.0])
    ap.add_argument('--only', nargs='+', default=None, help='run only these variants (recenter, loading, uq_only, uq_shift), e.g. to split the work over processes')
    a = ap.parse_args(argv)
    rows = read_rows(a.fits)
    if any(r['dataset'].lower() in SEALED for r in rows):
        raise SystemExit('sealed subjects in the input, refused')
    variants = [('recenter', None)] + [('loading', x) for x in a.alphas] + [('uq_only', None), ('uq_shift', None)]
    if a.only:
        variants = [x for x in variants if x[0] in a.only]
    table = []
    for v, alpha in variants:
        prior, X, labels = build(rows, v, alpha if alpha is not None else 0.8)
        row = dict(variant=v, alpha=alpha, k=prior.meta['k'], s2=prior.s2, train=prior.meta['train'])
        trained = {l[0] for l in labels}
        uq_trained = any(d.startswith('uq') for d in trained)
        for d in TARGETS:
            ds = [r for r in rows if r['dataset'] == d]
            if not ds:
                continue
            linked = d in trained or (d.startswith('uq') and uq_trained)
            if not linked:
                row[d] = score(prior, np.array([latent(r) for r in ds]))
                continue
            lls, es = [], []                                          # leave one subject out: every row of that subject leaves the training set
            for r in ds:
                if d.startswith('uq'):
                    rest = [q for q in rows if not (q['dataset'].startswith('uq') and subject(q) == subject(r))]
                else:
                    rest = [q for q in rows if (q['dataset'], q['name']) != (r['dataset'], r['name'])]
                p = refit(rest, v, alpha if alpha is not None else 0.8, prior)
                x = latent(r)
                lls.append(float(log_likelihood(p, x[None])[0]))
                es.append(float(p.energy(x)))
            row[d] = dict(n=len(ds), ll_per_dim=float(np.mean(lls)) / prior.D, median_E=float(np.median(es)), held_out='leave one subject out')
        table.append(row)
        print(v, alpha, {d: round(row[d]['median_E'], 3) for d in TARGETS if d in row}, flush=True)
    json.dump(dict(rows=table, note=__doc__.strip()), open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
