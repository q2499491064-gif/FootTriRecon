"""Foot3D Meshes (pose A = T-Pose) -> the training table of the girth regression (P0 plan 2.3, R1) and the priors of the height measurement.

Every pose-A scan is put on its floor (`measurement.scan_floor`), lowered by its plantar contact height z_c (so the sole is at z = 0: the real foot
stands on the paper), measured by the specification v2.4 (`measure_foot`) and cut on the four measuring planes of the B4 height measurement
(IG u = 0.50, D u = 0.553, BG through M1s / M5s, IG_GB oblique).  Per plane: width W, height H (z of the highest point), in-plane height H' = H / cos(tilt),
girth G, shape index s = G / (2 (W + H')), the radius R of the circle fitted to the top (+-10 mm) and the heights of the medial / lateral widest points.
`height_priors.json` holds the means, standard deviations and the regression of R on W that `direct_measure.height.HeightParams.priors` takes.

    python scripts/girth_meshes_prepare.py --data <FootTriRecon-data> --out <dir> [--exclude 0006 ...] [--workers 4]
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
from measurement.section_truth import PLANES, plane_truths  # noqa: E402
from measurement.objio import load_obj  # noqa: E402
from measurement.scan_floor import put_on_floor  # noqa: E402


def run_scan(args):
    sid, path, side = args
    try:
        V, F = load_obj(path)
        V, info = put_on_floor(V)
        m0 = measure_foot(V, F, footedness=side)
        ambiguous = 'medial_check_conflict' in m0['qc']['flags']
        if ambiguous:
            m0 = measure_foot(V, F, footedness=None)            # the geometry decides; the scan is marked
        z_c = m0['qc']['floor_offset']
        V = V.copy()
        V[:, 2] -= z_c                                             # the sole at z = 0
        m = measure_foot(V, F, footedness='right' if m0['medial_sign'] > 0 else 'left')
        rec = dict(sid=sid, side='right' if m['medial_sign'] > 0 else 'left', side_ambiguous=bool(ambiguous), tilt_deg=info['tilt_deg'], FL=m['FL'], FW=m['FW'], BW=m['BW'], IH=m['IH'], BH=m['BH'],
                   H_D=float(m['landmarks']['tarsal_top'][2]), z_c_after=float(m['qc']['floor_offset']), flags=m['qc']['flags'])
        tr = plane_truths(V, F, m)
        rec['planes'] = {name: tr[name] for name in PLANES}
        return rec
    except Exception:                                                # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


def stat(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=int(len(x)), min=float(x.min()), max=float(x.max()))


def make_priors(recs):
    out = {}
    for name in PLANES:
        R = np.array([r['planes'][name]['R_top'] for r in recs])
        W = np.array([r['planes'][name]['W'] for r in recs])
        ok = np.isfinite(R) & np.isfinite(W)
        k, b = np.polyfit(W[ok] - W[ok].mean(), R[ok], 1)
        resid = R[ok] - (b + k * (W[ok] - W[ok].mean()))
        out[name] = dict(R=dict(mean=float(R[ok].mean()), sd=float(R[ok].std(ddof=1)), slope=float(k), sd_resid=float(resid.std(ddof=2)), w_mean=float(W[ok].mean()), n=int(ok.sum()),
                                corr_with_W=float(np.corrcoef(R[ok], W[ok])[0, 1])),
                         rho_med=stat([r['planes'][name].get('rho_med') for r in recs]), rho_lat=stat([r['planes'][name].get('rho_lat') for r in recs]),
                         h_med=stat([r['planes'][name].get('h_med') for r in recs]), h_lat=stat([r['planes'][name].get('h_lat') for r in recs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', nargs='*', default=[], help='persons left out (overlap with Multiview, see girth_meshes_overlap.py)')
    ap.add_argument('--prior-exclude', nargs='*', default=['0006'], help='scans left out of the priors only (side ambiguous)')
    ap.add_argument('--workers', type=int, default=4)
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
    json.dump(dict(scans=recs, errors=bad), open(os.path.join(a.out, 'meshes_truth.json'), 'w'), indent=1)
    pri = make_priors([r for r in recs if r['sid'] not in a.prior_exclude])
    pri['_source'] = dict(n_scans=len([r for r in recs if r['sid'] not in a.prior_exclude]), excluded=a.prior_exclude, note='Foot3D Meshes pose A (T-Pose), sole at z = 0, spec v2.4 planes; R: circle radius of the top +-10 mm (mm), regression R = mean + slope (W - w_mean)')
    json.dump(pri, open(os.path.join(a.out, 'height_priors.json'), 'w'), indent=1)
    print(len(recs), 'scans,', len(bad), 'errors')
    for name in PLANES:
        P = pri[name]
        print(name, 'R %.1f +- %.1f (slope on W %.2f, resid %.1f, corr %.2f)' % (P['R']['mean'], P['R']['sd'], P['R']['slope'], P['R']['sd_resid'], P['R']['corr_with_W']),
              '| rho_med %.2f +- %.2f rho_lat %.2f +- %.2f' % (P['rho_med']['mean'], P['rho_med']['sd'], P['rho_lat']['mean'], P['rho_lat']['sd']),
              '| h_med %.1f +- %.1f h_lat %.1f +- %.1f' % (P['h_med']['mean'], P['h_med']['sd'], P['h_lat']['mean'], P['h_lat']['sd']))


if __name__ == '__main__':
    main()
