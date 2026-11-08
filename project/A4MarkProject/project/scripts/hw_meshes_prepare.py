"""Foot3D Meshes (pose A = T-Pose) -> heel width HW truth and the priors of the B4 heel-width measurement.

Every pose-A scan is put on its floor (`measurement.scan_floor`), lowered by its plantar contact height so that the sole is at z = 0, measured by the
specification v2.4 (`measure_foot`) and its HW section (u = 0.16, 1 mm <= z <= 25 mm) described by `measurement.section_truth.heel_truth`: HW, the l of the
medial / lateral extremes and the heights at which they lie, the width profile W(z).  `heel_width_priors.json` holds the means and sds of the extreme
heights (what `direct_measure.heel_width.HeelParams.priors` takes) and of the width profile.

    python scripts/hw_meshes_prepare.py --data <FootTriRecon-data> --out <dir> [--exclude 0006 ...] [--workers 4]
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
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import load_obj  # noqa: E402
from measurement.scan_floor import put_on_floor  # noqa: E402
from measurement.section_truth import heel_truth  # noqa: E402


def run_scan(args):
    sid, path, side = args
    try:
        V, F = load_obj(path)
        V, info = put_on_floor(V)
        m0 = measure_foot(V, F, footedness=side)
        if 'medial_check_conflict' in m0['qc']['flags']:
            m0 = measure_foot(V, F, footedness=None)
        V = V.copy()
        V[:, 2] -= m0['qc']['floor_offset']
        m = measure_foot(V, F, footedness='right' if m0['medial_sign'] > 0 else 'left')
        t = heel_truth(V, F, m)
        return dict(sid=sid, FL=m['FL'], HW=m['HW'], truth=t)
    except Exception:                                                # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


def stat(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=int(len(x)), min=float(x.min()), max=float(x.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--prior-exclude', nargs='*', default=['0006'])
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.data, 'Foot3D/Meshes/V1/foot3d_slice.json')))['data']
    jobs = []
    for r in meta:
        if r['Scan ID'] != 'A' or r['Foot ID'] in a.exclude:
            continue
        path = os.path.join(a.data, f"Foot3D/Meshes/V1/Meshes_sliced/{r['Foot ID']}/A/{r['Foot ID']}-A.obj")
        if os.path.exists(path):
            jobs.append((r['Foot ID'], path, r['footedness'].lower()))
    with Pool(a.workers) as pool:
        recs = pool.map(run_scan, jobs)
    bad = [r for r in recs if 'error' in r]
    recs = sorted([r for r in recs if 'error' not in r], key=lambda r: r['sid'])
    json.dump(dict(scans=recs, errors=bad), open(os.path.join(a.out, 'hw_truth.json'), 'w'), indent=1)
    use = [r for r in recs if r['sid'] not in a.prior_exclude]
    T = [r['truth'] for r in use]
    zs = sorted({float(z) for r in use for z in r['truth'].get('profile', {})})
    pri = dict(h_med=stat([t.get('h_med') for t in T]), h_lat=stat([t.get('h_lat') for t in T]), W=stat([t['W'] for t in T]),
               profile={str(z): stat([r['truth']['profile'].get(str(z), r['truth']['profile'].get(z)) for r in use]) for z in zs},
               n_scans=len(use), excluded=a.prior_exclude,
               note='Foot3D Meshes pose A (T-Pose), sole at z = 0, spec v2.4 HW section (u = 0.16, 1 <= z <= 25 mm); h_med / h_lat: median height of the section points within 0.5 mm of the medial / lateral extreme')
    json.dump(pri, open(os.path.join(a.out, 'heel_width_priors.json'), 'w'), indent=1)
    print(len(recs), 'scans,', len(bad), 'errors')
    print('HW %.1f +- %.1f | h_med %.1f +- %.1f | h_lat %.1f +- %.1f' % (pri['W']['mean'], pri['W']['sd'], pri['h_med']['mean'], pri['h_med']['sd'], pri['h_lat']['mean'], pri['h_lat']['sd']))
    print('profile mean:', {z: round(v['mean'], 1) for z, v in pri['profile'].items()})


if __name__ == '__main__':
    main()
