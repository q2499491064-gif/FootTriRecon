"""Heel point height of the specification on the UQ standing scans: the a-priori value of the held heel-sphere height of B4 (v2 candidate `Params.heel_z_fix` / `heel_z_frac`).

Every scan of the loading `fBW` (full body weight, standing; one right foot per person, `uq_foot_prepare.py`) is measured by the specification (`measure_foot`, spec-v2.5): FL, the heel point height HPH (spec 2.8, the middle of the heights at which the
posterior profile is within `hph_band` of its rearmost value: the well-conditioned height of the heel point), and the height of the pternion point itself (ill-conditioned: the profile is flat there).  Mean, sd and coefficient of
variation of the height in mm and of the ratio to FL are written; the evaluation data of B4 (Foot3D, C5, P01, P02, P03-P06) take no part in it.

    python scripts/uq_heel_height.py --meshes <FootTriRecon-data>/UQ_foot/meshes --truth <FootTriRecon-data>/derived/uq_foot/truth.json --out <dir>/uq_heel_height.json [--loading fBW] [--workers 4]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measurement.foot_measure import measure_foot  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402


def measure_one(args):
    path, sid = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    floor = float(m['qc']['floor_offset'])
    return dict(sid=sid, FL=float(m['FL']), HPH=float(m['HPH']), pternion_height=float(m['landmarks']['pternion'][2]) - floor, floor_offset=floor, flags=list(m['qc']['flags']))


def summarize(vals):
    v = np.asarray(vals, float)
    return dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)), cv=float(v.std(ddof=1) / v.mean()), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meshes', required=True)
    ap.add_argument('--truth', required=True, help='truth.json of uq_foot_prepare.py (qc_ok decides which scans are used)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--loading', default='fBW', choices=['fBW', 'mBW'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    scans = [s for s in json.load(open(a.truth, encoding='utf-8'))['scans'] if s['loading'] == a.loading]
    use = [s for s in scans if s.get('qc_ok')]
    with Pool(a.workers) as pool:
        recs = pool.map(measure_one, [(os.path.join(a.meshes, s['simplified']['file']), s['sid']) for s in use], chunksize=2)
    for r, s in zip(recs, use):
        r['HPH_over_FL'] = r['HPH'] / r['FL']
        r['pternion_height_over_FL'] = r['pternion_height'] / r['FL']
        r['FL_truth_full_scan'] = s['FL']
    ok = [r for r in recs if np.isfinite(r['HPH'])]
    out = dict(loading=a.loading, n_scans=len(scans), n_qc_ok=len(use), n_used=len(ok), spec='spec-v2.5',
               HPH_mm=summarize([r['HPH'] for r in ok]), HPH_over_FL=summarize([r['HPH_over_FL'] for r in ok]),
               pternion_height_mm=summarize([r['pternion_height'] for r in ok]), pternion_height_over_FL=summarize([r['pternion_height_over_FL'] for r in ok]),
               FL_mm=summarize([r['FL'] for r in ok]), scans=recs,
               note='meshes are the simplified ones of the repository (12000 faces); FL of the full scans is in truth.json')
    json.dump(out, open(a.out, 'w'), indent=1)
    for k in ('HPH_mm', 'HPH_over_FL', 'pternion_height_mm', 'pternion_height_over_FL', 'FL_mm'):
        print(k, {x: round(y, 4) for x, y in out[k].items()})


if __name__ == '__main__':
    main()
