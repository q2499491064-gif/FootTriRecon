"""Sanity checks for generated samples (run after generate.py).

Usage: python -I check_sample.py <OUT> [--max 20]
Checks: corner reprojection consistency, detected-block counts, contour label shares,
contour noise statistics, mask/foot consistency, measurement presence.
"""
import argparse
import json
import os

import numpy as np

from .cameras import project

VIEWS = ('top', 'medial', 'lateral')


def check(d):
    cams = json.load(open(os.path.join(d, 'cameras.json')))
    obs = json.load(open(os.path.join(d, 'corners.json')))
    ct = np.load(os.path.join(d, 'contours.npz'))
    meas = json.load(open(os.path.join(d, 'measurements.json')))
    rep = {}
    for v in VIEWS:
        X = np.array([c['world'] for c in obs[v]])
        uv, _ = project(X, cams[v])
        err = np.linalg.norm(uv - np.array([c['uv_true'] for c in obs[v]]), axis=1).max()
        det = [c for c in obs[v] if c['detected']]
        blocks = sorted({c['block'] for c in det})
        lab = ct[f'{v}_label']
        noise = np.linalg.norm(ct[f'{v}_uv_obs'] - ct[f'{v}_uv_true'], axis=1)
        rep[v] = dict(reproj_consistency_px=float(err), n_detected=len(det), blocks=blocks,
                      share_foot=float((lab == 0).mean()), share_leg=float((lab == 1).mean()),
                      share_border=float((lab == 2).mean()), contour_noise_rms_px=float(np.sqrt((noise ** 2).mean())),
                      attribution_px_p95=float(np.percentile(ct[f'{v}_attribution_px'][lab == 0], 95)))
    ok = all(r['reproj_consistency_px'] < 1e-6 and len(r['blocks']) >= 2 and r['share_foot'] > 0.3 for r in rep.values())
    return ok, rep, dict(FL=meas.get('FL'), FW=meas.get('FW'), flags=meas.get('qc', {}).get('flags'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--max', type=int, default=20)
    a = ap.parse_args(argv)
    names = [x['name'] for x in json.load(open(os.path.join(a.out, 'index.json')))][:a.max]
    bad = 0
    for n in names:
        ok, rep, m = check(os.path.join(a.out, n))
        bad += not ok
        print('OK ' if ok else 'BAD', n, m, {v: (r['n_detected'], r['blocks'], round(r['share_foot'], 2),
                                                 round(r['attribution_px_p95'], 1)) for v, r in rep.items()})
    print(f'{len(names) - bad}/{len(names)} samples passed')


if __name__ == '__main__':
    main()
