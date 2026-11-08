"""W_rule of the UQ fBW scans: the plane width read the way B4 reads it (girth method v4, step 0 of the closed-loop route).

B4 reads the width of a girth plane on the row w = rho_med H (medial extreme) and the row w = rho_lat H (lateral extreme) of the section, with the priors rho of `direct_measure/height_priors.json`
(`direct_measure.height.analyze_plane`, `widths`): W = |medial extreme of the row at rho_med H - lateral extreme of the row at rho_lat H|, the extremes of the run of S that holds the apex l_a of
the section.  The regression m1 was trained on the scan width W (full extent in z >= 1 mm).  Here the same rule is applied to the scan section itself, with the true in-plane height H' of the scan
(B4 uses its height estimate), so that training and deployment read the same quantity.

    python scripts/wp1/ghat_b4rule_width.py --raw <original UQ scans: <id>_<fBW|mBW>_<R|Lr|L>.ply> --truth <data>/derived/uq_foot/truth.json --out <data>/derived/uq_foot/w_rule.json [--workers 3]

The scans are prepared as `uq_foot_prepare.run_scan` did for the truth file (the one unreflected left foot reflected, the sole at z = 0, `measure_foot` right foot), so the planes, W, H', G are those
of the truth file (checked per scan: `W_full`, `Hp`, `G` against the truth row; `n_mismatch` is printed).  The truth file is spec v2.4 (10-17); `measure_foot` of spec v2.5 (b4ca708, 10-17) changes the
toe-2 rule and with it FL and the plane stations of some scans (002: FL 232.6 -> 233.8, BG W 94.5 -> 92.6).  To reproduce the truth file run with `FTR_MEASURE_ROOT=<dir>` where <dir>/measurement is a
copy of `measurement/` whose `foot_measure.py` is `git show a823da4:project/A4MarkProject/project/measurement/foot_measure.py`.  One row per fBW scan with the full W, H', G next to W_rule, the heights of the two rows and the extremes.
The decimated meshes of the data repository are not used: `measure_foot` on a decimated mesh moves the landmarks, hence the planes (BG W by up to 2 mm).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
if os.environ.get('FTR_MEASURE_ROOT'):                                             # a code root whose measurement/ holds the spec-v2.4 foot_measure.py (see the docstring)
    sys.path.insert(0, os.environ['FTR_MEASURE_ROOT'])
from direct_measure.height import load_priors  # noqa: E402
from measurement.foot_measure import measure_foot, plane_section  # noqa: E402
from measurement.section_truth import plane_frame, plane_truths, planes_of  # noqa: E402
from uq_foot_prepare import read_ply_ascii  # noqa: E402

PLANES = ('BG', 'IG_GB')


def row_run(segs_lw, w, l_inside):
    """(l_min, l_max) of the section interior on the row w, of the run that holds l_inside (even-odd rule on the crossings; the run nearest to l_inside when it lies in no run)."""
    a, b = segs_lw[:, 0, :], segs_lw[:, 1, :]
    sel = (a[:, 1] > w) != (b[:, 1] > w)
    a, b = a[sel], b[sel]
    if len(a) < 2:
        return np.nan, np.nan
    t = (w - a[:, 1]) / (b[:, 1] - a[:, 1])
    x = np.sort(a[:, 0] + t * (b[:, 0] - a[:, 0]))
    if len(x) % 2:
        return np.nan, np.nan
    runs = list(zip(x[0::2], x[1::2]))
    for lo, hi in runs:
        if lo <= l_inside <= hi:
            return float(lo), float(hi)
    lo, hi = min(runs, key=lambda r: min(abs(r[0] - l_inside), abs(r[1] - l_inside)))
    return float(lo), float(hi)


def w_rule_plane(Vc, F, pl, mdir, Hp, pri):
    """W_rule of one plane of a scan: the rule of `direct_measure.height.analyze_plane` on the exact section polygon."""
    h, ew, ewz = plane_frame(pl)
    o = np.asarray(pl['origin'], float)
    segs = plane_section(Vc, F, o, np.asarray(pl['normal'], float))
    if len(segs) == 0:
        return None
    segs = segs[(segs[:, :, 2] <= 200.0).all(axis=1)]
    P = segs.reshape(-1, 3)
    l = (P - o) @ h
    w = np.clip(P[:, 2], 0.0, None) / ewz
    lw = np.stack([l, w], axis=1).reshape(-1, 2, 2)
    top = w >= w.max() - 0.15
    l_a = float(np.median(l[top]))
    h_med, h_lat = max(pri['rho_med']['mean'] * Hp, 0.3), max(pri['rho_lat']['mean'] * Hp, 0.3)
    lm, hm = row_run(lw, h_med, l_a)
    ll, hl = row_run(lw, h_lat, l_a)
    med = hm if mdir > 0 else lm
    lat = ll if mdir > 0 else hl
    W = float(abs(med - lat)) if np.isfinite(med) and np.isfinite(lat) else None
    return dict(W_rule=W, h_med=float(h_med), h_lat=float(h_lat), l_med=None if not np.isfinite(med) else float(med), l_lat=None if not np.isfinite(lat) else float(lat), l_apex=l_a)


def one(args):
    sid, path, truth_row, pri = args
    try:
        V, F = read_ply_ascii(path)
        if truth_row['kind'] == 'L':
            V = V * np.array([1.0, -1.0, 1.0])
            F = F[:, ::-1].copy()
        z_c = float(measure_foot(V, F, footedness='right')['qc']['floor_offset'])
        V = V.copy()
        V[:, 2] -= z_c
        m = measure_foot(V, F, footedness='right')
        Vc = V.copy()
        Vc[:, 2] = np.clip(Vc[:, 2], 0.0, None)
        tr = plane_truths(V, F, m)
        pls = planes_of(m)
        out = dict(sid=sid, pid=truth_row['pid'], FL=m['FL'], FW=m['FW'], planes={})
        for n in PLANES:
            e = tr[n]
            r = w_rule_plane(Vc, F, pls[n], e['medial_dir'], e['Hp'], pri[n])
            t = truth_row['planes'][n]
            out['planes'][n] = dict(W_full=e['W'], Hp=e['Hp'], ewz=e['ewz'], G=e['G'], medial_dir=e['medial_dir'], W_truth_file=t['W'], Hp_truth_file=t['Hp'], G_truth_file=t['G'],
                                    **(r or dict(W_rule=None)))
        return out
    except Exception:                                                              # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True, help='the original UQ scans (ascii ply, file names of the truth file)')
    ap.add_argument('--truth', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--priors', default=None, help='height_priors.json (default: the one of direct_measure)')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args(argv)
    pri = load_priors(a.priors)
    scans = [r for r in json.load(open(a.truth))['scans'] if r['loading'] == 'fBW' and r.get('qc_ok', True)]
    if a.limit:
        scans = scans[:a.limit]
    jobs = [(r['sid'], os.path.join(a.raw, r['file']), r, pri) for r in scans]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=1)
    bad = [r for r in res if 'error' in r]
    for r in bad:
        print(r['sid'], r['error'][-300:])
    rows = [r for r in res if 'error' not in r]
    mism = [r['sid'] for r in rows if any(abs(p['W_full'] - p['W_truth_file']) > 0.02 or abs(p['G'] - p['G_truth_file']) > 0.05 for p in r['planes'].values())]
    print('n scans', len(rows), 'n_mismatch against the truth file', len(mism), mism[:10])
    out = dict(schema='uq_w_rule/1', rule='B4 rows rho_med H\' (medial extreme) and rho_lat H\' (lateral extreme), priors of height_priors.json, true in-plane height H\' of the scan, exact section polygon',
               n_mismatch_truth=len(mism), priors={n: dict(rho_med=pri[n]['rho_med']['mean'], rho_lat=pri[n]['rho_lat']['mean']) for n in PLANES}, scans=rows, failed=[r['sid'] for r in bad])
    json.dump(out, open(a.out, 'w'), indent=1)
    for n in PLANES:
        d = np.array([[r['planes'][n]['W_rule'], r['planes'][n]['W_full']] for r in rows if r['planes'][n].get('W_rule') is not None], float)
        if len(d):
            print(n, f'n={len(d)} W_rule - W_full mean {np.mean(d[:, 0] - d[:, 1]):+.2f} sd {np.std(d[:, 0] - d[:, 1], ddof=1):.2f} min {np.min(d[:, 0] - d[:, 1]):+.2f} max {np.max(d[:, 0] - d[:, 1]):+.2f}')


if __name__ == '__main__':
    main()
