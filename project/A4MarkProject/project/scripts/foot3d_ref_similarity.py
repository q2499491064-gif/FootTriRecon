"""Foot3D Multiview: how much of the photo-derived foot's disagreement with the scan is a similarity (scale, rotation, translation) and how much is local?  Public data only.

The cameras of Foot3D are a COLMAP reconstruction scaled and put into the frame of the scan (dataset README, `multiview.md`), so an error of that registration moves every photo-derived result by the same
similarity.  The photo-derived meshes published by the authors (`paper_fits/{FOCUS_O,FOCUS_SFM,FOUND}`, fitted to the same photos with the same cameras; the `COLMAP` mesh of the dataset is the photogrammetry surface)
are put onto the scan by the best similarity (point-to-plane Gauss-Newton: translation, small rotation, isotropic scale about the centre of the scan's foot; the evaluation faces of the Chamfer code: z <= 100 mm,
no sole; matches farther than `--trim` mm are left out) and the signed offset (+ = the photo-derived surface is outside the scan) is reported before and after, per region of the foot (the classes of
`direct_measure/edge_bias.py`: toe u > 0.88, heel u < 0.12, medial / lateral sides, dorsal z > 50) and at the two end points of FL (along the scan's foot axis).

    python scripts/foot3d_ref_similarity.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--methods FOCUS_O FOCUS_SFM FOUND COLMAP]
    python scripts/foot3d_ref_similarity.py --from-json <dir>/similarity.json --out <dir>              (summary only)

A similarity that removes the offset at the toe is a registration error; an offset that stays is local (pose, the surface of the scan, the surface of the fit).  The fit of each method contains its own shape errors, so what the methods
share in the fitted similarity of a case is the registration part.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from measurement.chamfer import evaluation_faces  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

METHODS = ('FOCUS_O', 'FOCUS_SFM', 'FOUND', 'COLMAP')
# parameters of one Gauss-Newton step: indices into (tx, ty, tz, wx, wy, wz, s).  planar4 = the family of the dataset's own registration (FOUND paper 3.6: floors brought to z = 0, then in-plane rotation,
# in-plane translation and isotropic scale by a Chamfer loss); sim7 = all seven; trans2 / trans3 = translation only
FAMILIES = {'sim7': [0, 1, 2, 3, 4, 5, 6], 'planar4': [0, 1, 5, 6], 'planar3': [0, 1, 5], 'trans2': [0, 1], 'trans3': [0, 1, 2]}
REGIONS = ('toe', 'heel', 'side', 'dorsal')


def load_mm(path):
    V, F = load_obj(path)
    return V * 1000.0, F


def sample_with_normals(V, F, n, rng):
    Fe = evaluation_faces(V, F)
    tri = V[Fe]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(2 * area, 1e-12)[:, None]
    idx = rng.choice(len(Fe), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    t = tri[idx]
    return t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0]), nrm[idx]


def step_map(theta):
    """theta = (t(3), omega(3), s) -> (M, t): x -> c + M (x - c) + t with M = (1 + s) I + [omega]x"""
    t, w, s = theta[:3], theta[3:6], theta[6]
    W = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return (1.0 + s) * np.eye(3) + W, t


def move(P, c, A, b):
    return (P - c) @ A.T + c + b


def fit_similarity(P, Q, N, c, trim_mm=8.0, iters=12, family='sim7'):
    """Point-to-plane similarity of the points P onto the surface samples (Q, N) (matches by a KD-tree on Q, matches farther than `trim_mm` left out).  Returns (A, b, moved points) with
    moved = c + (P - c) A^T + b: the composition of the Gauss-Newton steps (each: translation, small rotation, isotropic scale about c)."""
    tree = cKDTree(Q)
    A, b = np.eye(3), np.zeros(3)
    cur = P.copy()
    mask = np.zeros(7, bool)
    mask[FAMILIES[family]] = True
    for _ in range(iters):
        d, j = tree.query(cur)
        keep = d < trim_mm
        n = N[j[keep]]
        X = cur[keep] - c
        r = np.einsum('ij,ij->i', n, cur[keep] - Q[j[keep]])                 # + = outside the scan
        A_ls = np.hstack([n, np.cross(X, n), np.einsum('ij,ij->i', n, X)[:, None]])
        sol = np.zeros(7)
        sol[mask] = np.linalg.lstsq(A_ls[:, mask], -r, rcond=None)[0]
        M, t = step_map(sol)
        A, b = M @ A, M @ b + t
        cur = move(P, c, A, b)
        if np.abs(sol[:3]).max() < 1e-3 and abs(sol[6]) < 1e-6:
            break
    return A, b, cur


def decompose(A, b, ax):
    """scale (percent), rotation vector (degrees), translation of the centre along / across the foot axis and in height"""
    sc = np.cbrt(np.linalg.det(A))
    R = A / sc
    rv = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return dict(scale_percent=float(100 * (sc - 1)), rot_deg=[float(np.degrees(x)) for x in rv], t_axial=float(b[:2] @ ax), t_lateral=float(b[:2] @ np.array([-ax[1], ax[0]])), t_z=float(b[2]))


def region_of(Q, ax, pt, FL, z):
    u = (Q[:, :2] - pt[:2]) @ ax / FL
    return dict(toe=(u > 0.88) & (z <= 40), heel=(u < 0.12) & (z <= 50), side=(u >= 0.12) & (u <= 0.88) & (z > 4) & (z <= 50), dorsal=(z > 50))


def region_means(P, tree, N, Q, ax, pt, FL, trim_mm):
    d, j = tree.query(P)
    keep = d < trim_mm
    r = np.einsum('ij,ij->i', N[j], P - Q[j])
    reg = region_of(Q[j], ax, pt, FL, Q[j][:, 2])
    return {k: (float(np.median(r[keep & m])) if (keep & m).sum() >= 50 else None) for k, m in reg.items()}, float(np.median(r[keep])), float(keep.mean())


def one(args):
    data, sid, side, methods, trim_mm, n_gt, n_est = args
    rng = np.random.default_rng(1)
    Vg, Fg = load_mm(f'{gt_root(data)}/{sid}/mesh.obj')
    mg = measure_foot(Vg, Fg, side)
    ax, pt, ac, FL = np.array(mg['axis']['direction']), np.array(mg['landmarks']['pternion']), np.array(mg['landmarks']['acropodion']), mg['FL']
    Q, N = sample_with_normals(Vg, Fg, n_gt, rng)
    c = Q[Q[:, 2] > 5].mean(0)
    tree = cKDTree(Q)
    out = dict(sid=sid, FL_gt=FL)
    for m in methods:
        path = f'{gt_root(data)}/{sid}/colmap_mesh.obj' if m == 'COLMAP' else f'{data}/paper_fits/{m}/{sid}/mesh.obj'
        V, F = load_mm(path)
        P, _ = sample_with_normals(V, F, n_est, rng)
        before, med_b, kept_b = region_means(P, tree, N, Q, ax, pt, FL, trim_mm)
        rec = dict(before=before, median_before=med_b, kept_before=kept_b)
        if m != 'COLMAP':
            r = measure_foot(V, F, side)
            e = np.array([r['landmarks']['pternion'], r['landmarks']['acropodion']])
            rec['ends_before'] = [float((e[0, :2] - pt[:2]) @ ax), float((e[1, :2] - ac[:2]) @ ax)]
        for name in FAMILIES:
            A, b, cur = fit_similarity(P, Q, N, c, trim_mm, family=name)
            after, med_a, kept_a = region_means(cur, tree, N, Q, ax, pt, FL, trim_mm)
            f = dict(**decompose(A, b, ax), after=after, median_after=med_a, kept_after=kept_a)
            if m != 'COLMAP':
                e2 = move(e, c, A, b)
                f['ends_after'] = [float((e2[0, :2] - pt[:2]) @ ax), float((e2[1, :2] - ac[:2]) @ ax)]
            rec[name] = f
        out[m] = rec
    return sid, out


def med_iqr(x):
    x = np.array([v for v in x if v is not None], float)
    return (float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75)), len(x)) if len(x) else (float('nan'),) * 3 + (0,)


def summarise(res):
    """markdown: the region offsets before the fit (median over cases, quartiles), the end-point displacements of the estimates along the scan's axis (mean, SD), and per family of similarities the fitted parameters and the same numbers after"""
    sids = sorted(res)
    methods = [m for m in METHODS if m in res[sids[0]]]
    L = [f'{len(sids)} cases.  Signed offset of the photo-derived surface against the scan, mm, + = outside the scan: median over the cases of the region median (quartiles).', '',
         '| method | toe | heel | side | dorsal | end displacement along the foot axis (+ = toward the toe): heel end, toe end, FL excess (toe - heel), mean (SD) |', '|---|---|---|---|---|---|']
    for m in methods:
        reg = ' | '.join('%+.2f (%+.2f, %+.2f)' % med_iqr([res[s][m]['before'][r] for s in sids])[:3] for r in REGIONS)
        if 'ends_before' in res[sids[0]][m]:
            e = np.array([res[s][m]['ends_before'] for s in sids])
            ends = '%+.2f (%.2f), %+.2f (%.2f), %+.2f (%.2f)' % (e[:, 0].mean(), e[:, 0].std(ddof=1), e[:, 1].mean(), e[:, 1].std(ddof=1), (e[:, 1] - e[:, 0]).mean(), (e[:, 1] - e[:, 0]).std(ddof=1))
        else:
            ends = '-'
        L.append(f'| {m} | {reg} | {ends} |')
    for fam in ('planar4', 'sim7', 'trans2'):
        L += ['', f'After the best similarity of the family `{fam}` ({", ".join(["tx ty yaw scale" if fam == "planar4" else "all seven" if fam == "sim7" else "tx ty"])}): fitted parameters (mean over cases, SD) and the numbers after the fit.', '',
              '| method | scale (%) | axial translation (mm) | lateral | toe (region median) | heel | end displacement after: heel, toe, FL excess (mean) |', '|---|---|---|---|---:|---:|---|']
        for m in methods:
            f = [res[s][m][fam] for s in sids]
            ms = lambda k: '%+.2f (%.2f)' % (np.mean([x[k] for x in f]), np.std([x[k] for x in f], ddof=1))
            toe = np.median([x['after']['toe'] for x in f if x['after']['toe'] is not None])
            heel = np.median([x['after']['heel'] for x in f if x['after']['heel'] is not None])
            if 'ends_after' in f[0]:
                e = np.array([x['ends_after'] for x in f])
                ends = '%+.2f, %+.2f, %+.2f' % (e[:, 0].mean(), e[:, 1].mean(), (e[:, 1] - e[:, 0]).mean())
            else:
                ends = '-'
            L.append(f"| {m} | {ms('scale_percent')} | {ms('t_axial')} | {ms('t_lateral')} | {toe:+.2f} | {heel:+.2f} | {ends} |")
    t = np.array([[res[s][m]['planar4']['t_axial'] for s in sids] for m in methods])
    L += ['', 'Case-by-case correlation of the fitted axial translation (`planar4`) between the methods (a registration error of the cameras would be the same in every method): ' + '; '.join(
        f'{methods[i]}-{methods[j]} {np.corrcoef(t[i], t[j])[0, 1]:+.2f}' for i in range(len(methods)) for j in range(i + 1, len(methods)))]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data')
    ap.add_argument('--c2', help='results_c2.json (footedness per case)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--from-json', default=None, help='only write the summary of an earlier similarity.json')
    ap.add_argument('--methods', nargs='*', default=list(METHODS))
    ap.add_argument('--trim', type=float, default=8.0)
    ap.add_argument('--n-gt', type=int, default=60000)
    ap.add_argument('--n-est', type=int, default=30000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cases', nargs='*', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.from_json:
        res = json.load(open(a.from_json))
    else:
        rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
        jobs = [(a.data, sid, rows[sid]['footedness_inferred'], a.methods, a.trim, a.n_gt, a.n_est) for sid in sorted(rows) if not a.cases or sid in a.cases]
        with Pool(a.workers) as pool:
            res = dict(pool.map(one, jobs))
        json.dump(res, open(os.path.join(a.out, 'similarity.json'), 'w'), indent=1)
    md = summarise(res)
    open(os.path.join(a.out, 'similarity_summary.md'), 'w').write(md)
    print(md)


if __name__ == '__main__':
    main()
