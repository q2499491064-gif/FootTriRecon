"""v3 part A, A4b (toe-end support-function prior) diagnostic after the pre-set result: is the poor spread of candidate 1 at the toe a matter of training-set size and of k?
Report only, nothing here enters a criterion.

Plain leave-one-scan-out (the training pool never holds the test scan) of candidate 1 on the toe records of `v3a_pass2.py`:
  fBW        100 UQ fBW scans (the pre-set training set)
  fBW+mBW    the 198 UQ scans of both sets, errors reported for the fBW scans (and for the mBW scans)
for k in 3, 5, 8, 12.  Errors in the flipped frame (estimate - truth, mm); |bias| and SD are the same in forward terms.

    python scripts/v3a_toe_diag.py --data <data repo> --toe <dir of v3a_pass2> --out toe_diag.json [--workers 4]
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_analyze as A  # noqa: E402
import v3a_models as M  # noqa: E402
import v3a_render as R  # noqa: E402
from v3a_toe_analyze import CFG  # noqa: E402

KS = (3, 5, 8, 12)


def robust_sd(e):
    e = e[np.isfinite(e)]
    return float(1.4826 * np.median(np.abs(e - np.median(e)))) if len(e) else float('nan')


def report(runs, est, mask):
    y = np.array([r['y'] for r in runs])
    e = (np.asarray(est, float) - y)[mask]
    m = A.metrics(e, np.array([r['subject'] for r in runs])[mask])
    ok = np.isfinite(e)
    m['robust_sd'] = robust_sd(e)
    m['n_abs_gt_3'] = int((np.abs(e[ok]) > 3.0).sum())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--toe', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    groups = R.load_groups(a.data)
    f, _ = M.load_runs(a.toe, 'toe', 'uq_fBW', groups)
    m, _ = M.load_runs(a.toe, 'toe', 'uq_mBW', groups)
    res = {}
    for tier in ('frame', 'rect'):
        rf = [r for r in f if r['tier'] == tier and 'h' in r['arr']]
        rm = [r for r in m if r['tier'] == tier and 'h' in r['arr']]
        for k in KS:
            out, _ = M.run_cand1(rf, groups, CFG, workers=a.workers, nested=False, k_fixed=k)
            est = [o['est'] if o else np.nan for o in out]
            res[f'{tier}/fBW/k{k}'] = report(rf, est, np.ones(len(rf), bool))
            pool = rf + rm
            out, _ = M.run_cand1(pool, groups, CFG, workers=a.workers, nested=False, k_fixed=k)
            est = [o['est'] if o else np.nan for o in out]
            is_f = np.array([i < len(rf) for i in range(len(pool))])
            res[f'{tier}/fBW+mBW/k{k}/fBW'] = report(pool, est, is_f)
            res[f'{tier}/fBW+mBW/k{k}/mBW'] = report(pool, est, ~is_f)
            for lab in (f'{tier}/fBW/k{k}', f'{tier}/fBW+mBW/k{k}/fBW'):
                d = res[lab]
                print(lab, 'n', d['n'], 'bias', round(d['bias'], 2), 'sd', round(d['sd'], 2), 'robust sd', round(d['robust_sd'], 2), '|e|>3:', d['n_abs_gt_3'], flush=True)
    json.dump(res, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
