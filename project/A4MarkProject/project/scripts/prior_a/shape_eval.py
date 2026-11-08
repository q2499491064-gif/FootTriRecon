"""Shape metrics of plan A: fitted mesh against its reference scan after rigid alignment (no scale), scan side measured.

    python scripts/prior_a/shape_eval.py --manifest <pairs.json> --tier <name> --out <tier.json> [--workers 4]
    python scripts/prior_a/shape_eval.py --foot3d-data <FootTriRecon-data> --tier <mvp tier folder name> --out <tier.json>   (13 Foot3D cases, 0042 out)

pairs.json: a list of rows {"pair": id, "candidate": fitted mesh, "candidate_unit": 1 (mm) or 1000 (metres), "scan": reference mesh,
"scan_unit": 1 or 1000, "scan_mode": "mesh" | "ring" | "npz", "side": "left" | "right"}. `scan_mode` ring cleans a raw CR-Scan OBJ with
A7 (`measurement.scan_reference.process_scan(mode='ring')`, the H6 route for people1); "mesh" takes a floor-aligned mesh as it is (Foot3D
Multiview GT); "npz" a cleaned mesh saved as V, F. Rows with a missing candidate are written as failed (never dropped).

Per pair: both meshes go to the H6 canonical frame (mm, floor z = 0, heel at x = 0, toes +x, medial +y; `scripts/h6/h6lib.canonical`),
then rigid ICP moves the scan points onto a dense sample of the fitted surface (scan points: z 2-100 mm, not plantar). Numbers, all scan to
mesh, exact point-to-surface (`measurement.chamfer.point_to_surface`):
  s2m_mean, s2m_median           every scan point
  regions                        heel u < 0.15, mid 0.15-0.5, fore 0.5-0.8, toe u >= 0.8 (u along the scan length), each all / dorsum / side
  heel_d, toe_d, dFL, dFW         extents of the fit minus those of the scan in the aligned frame (z < 50 mm), as in H6
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'h6'))
from measurement.chamfer import point_to_surface, rigid_icp  # noqa: E402

REGIONS = dict(heel=(0, 0.15), mid=(0.15, 0.5), fore=(0.5, 0.8), toe=(0.8, 1.01))
N_SCAN, N_FIT = 30000, 120000
ZLO, ZHI, NZ_PLANTAR = 2.0, 100.0, -0.3


def side_word(s):
    return {'l': 'left', 'r': 'right'}.get(str(s).lower()[:1])


def load_mesh(path, unit):
    if path.endswith('.npz'):
        z = np.load(path)
        return z['V'].astype(float) * unit, z['F'].astype(int)
    import trimesh
    m = trimesh.load(path, force='mesh', process=False)
    return np.asarray(m.vertices, float) * unit, np.asarray(m.faces, int)


def load_scan(row):
    if row.get('scan_mode', 'mesh') == 'ring':
        from measurement.scan_reference import process_scan
        r = process_scan(row['scan'], side_word(row['side'])[0].upper(), mode='ring')
        if not r.get('ok'):
            raise ValueError(f"A7 ring cleaning failed: {r.get('reason')}")
        V, F = r['mesh']
        return np.asarray(V, float), np.asarray(F, int)
    return load_mesh(row['scan'], float(row.get('scan_unit', 1)))


def extents(P):
    lo = P[P[:, 2] < 50.0]
    x0, x1 = lo[:, 0].min(), lo[:, 0].max()
    u = (lo[:, 0] - x0) / (x1 - x0)
    return x0, x1, float(np.ptp(lo[(u > 0.5) & (u < 0.9), 1]))


def one(row):
    from h6lib import apply, area_sample, canonical, fix_faces
    out = dict(pair=row['pair'], ok=False)
    try:
        if not os.path.exists(row['candidate']):
            out['reason'] = 'no candidate mesh'
            return out
        side = side_word(row['side'])
        Vs, Fs = load_scan(row)
        Vf, Ff = load_mesh(row['candidate'], float(row.get('candidate_unit', 1)))
        Vf = Vf - [0, 0, Vf[:, 2].min()]                      # the fit's own sole on the floor (fits sink a little below z = 0)
        Ts, info_s = canonical(Vs, Fs, side=side)
        Tf, info_f = canonical(Vf, Ff, side=side)
        Vs, Fs = apply(Ts, Vs), fix_faces(Fs, Ts)
        Vf, Ff = apply(Tf, Vf), fix_faces(Ff, Tf)
        P, N = area_sample(Vs, Fs, N_SCAN)
        keep = (P[:, 2] >= ZLO) & (P[:, 2] <= ZHI) & (N[:, 2] > NZ_PLANTAR)
        P, N = P[keep], N[keep]
        Q, _ = area_sample(Vf, Ff, N_FIT, seed=1)
        Q = Q[Q[:, 2] <= ZHI + 30]
        R, t, rms = rigid_icp(P, Q, iters=100, tol=1e-6)
        P, N = P @ R.T + t, N @ R.T
        d = point_to_surface(P, Vf, Ff)
        xs0, xs1, fws = extents(P)
        xf0, xf1, fwf = extents(Q[(Q[:, 2] >= 0)])
        u = (P[:, 0] - xs0) / (xs1 - xs0)
        regions = {}
        for r, (a, b) in REGIONS.items():
            for part, m in (('all', np.ones(len(P), bool)), ('dorsum', N[:, 2] > 0.5), ('side', N[:, 2] <= 0.5)):
                sel = (u >= a) & (u < b) & m
                if sel.sum() > 30:
                    regions[f'{r}_{part}'] = dict(n=int(sel.sum()), absd=float(d[sel].mean()))
        out.update(ok=True, s2m_mean=float(d.mean()), s2m_median=float(np.median(d)), s2m_p95=float(np.percentile(d, 95)), regions=regions,
                   heel_d=float(xf0 - xs0), toe_d=float(xf1 - xs1), dFL=float((xf1 - xf0) - (xs1 - xs0)), dFW=float(fwf - fws),
                   icp=dict(rms=float(rms), shift_mm=float(np.linalg.norm(t)), angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))),
                   n_scan_points=int(len(P)))
    except Exception as e:                                                   # noqa: BLE001 - a pair that cannot be scored is a failed pair
        out['reason'] = f'{type(e).__name__}: {e}'[:300]
    return out


def foot3d_rows(data, tier):
    from measurement.objio import gt_root
    c2 = json.load(open(os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json')))
    side = {r['sid']: r['footedness_inferred'] for r in c2['rows']}
    return [dict(pair=c, candidate=os.path.join(data, 'derived', 'c2_foot3d', 'mvp', tier, 'meshes', f'{c}.obj'), candidate_unit=1000,
                 scan=os.path.join(gt_root(data), c, 'mesh.obj'), scan_unit=1000, scan_mode='mesh', side=side[c])
            for c in (f'{i:04d}' for i in range(35, 49)) if c != '0042']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest')
    ap.add_argument('--foot3d-data')
    ap.add_argument('--tier', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    if a.manifest:
        rows = json.load(open(a.manifest, encoding='utf-8'))
    elif a.foot3d_data:
        rows = foot3d_rows(a.foot3d_data, a.tier)
    else:
        raise SystemExit('give --manifest or --foot3d-data')
    if a.workers > 1:
        with Pool(a.workers) as pool:
            res = pool.map(one, rows)
    else:
        res = [one(r) for r in rows]
    json.dump(dict(tier=a.tier, manifest=os.path.abspath(a.manifest) if a.manifest else f'foot3d:{a.tier}', rows=res), open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    ok = [r for r in res if r['ok']]
    print(f"{a.tier}: {len(ok)}/{len(res)} scored; median s2m_mean {np.median([r['s2m_mean'] for r in ok]) if ok else float('nan'):.3f} mm")


if __name__ == '__main__':
    main()
