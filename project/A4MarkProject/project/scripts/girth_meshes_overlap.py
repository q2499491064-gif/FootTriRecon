"""P0 plan 2.3, step 1: do the Foot3D Meshes (training set of the girth regression) share subjects with Foot3D Multiview 0035-0048?

Metadata: the Meshes `Foot ID` is a person (left and right foot, several poses, e.g. 0003 = A left T-Pose, B right T-Pose, C/D ...); the Multiview cases
carry no metadata (no sex, age, height), so a metadata comparison can only say that the ids do not coincide (Meshes 0001-0034, Multiview 0035-0048)
and, inside the Meshes, which ids have identical sex / ethnicity / age / height.

Geometry: every Multiview scan (the ground truth mesh) against every Meshes scan that we hold (the 33 full-resolution pose-A scans and the 48 scans of
the simplified set, all poses): both are put on their floor (`scan_floor.put_on_floor` for the Meshes, the scene floor minus the plantar contact height for
the Multiview scans), restricted to the foot (heights <= --zmax above the sole; the cut of the lower leg differs between scans), aligned by a trimmed rigid
ICP (6 degrees of freedom, initial yaw from the foot axes of `measure_foot`, heel -> toe) and compared by the symmetric trimmed Chamfer distance.  The same foot
scanned twice must be close to the scanner noise; different people are at 3 mm or more.  The null distribution is the same number for pairs of different
persons inside the Meshes (pose A of every person against the others).  Opposite feet (the other side of the same person) cannot match rigidly; a mirrored
comparison of the opposite side is reported as information only.

    python scripts/girth_meshes_overlap.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--workers 4]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from measurement.scan_floor import put_on_floor  # noqa: E402

CASES = [f'{i:04d}' for i in range(35, 49)]


def foot_points(V, z_c, zmax, n=6000, seed=0):
    P = V[V[:, 2] - z_c <= zmax].copy()
    P[:, 2] -= z_c
    if len(P) > n:
        P = P[np.random.default_rng(seed).choice(len(P), n, replace=False)]
    return P


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def trimmed_icp(S, T, tree_T, R0, t0, keep=0.8, iters=50):
    R, t = R0, t0
    for _ in range(iters):
        X = S @ R.T + t
        d, j = tree_T.query(X)
        sel = d <= np.quantile(d, keep)
        R1, t1 = kabsch(S[sel], T[j[sel]])
        if np.abs(R1 - R).max() < 1e-7 and np.abs(t1 - t).max() < 1e-5:
            R, t = R1, t1
            break
        R, t = R1, t1
    return R, t


def chamfer(S, T, R, t, trim=0.9):
    X = S @ R.T + t
    d1, _ = cKDTree(T).query(X)
    d2, _ = cKDTree(X).query(T)
    f = lambda d: float(d[d <= np.quantile(d, trim)].mean())     # noqa: E731
    return 0.5 * (f(d1) + f(d2)), f(d1), f(d2)


def yaw(ax):
    a = np.arctan2(ax[1], ax[0])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def prepare(args):
    """Foot points on the floor, axis, FL, FW, side of one scan."""
    key, path, side, kind, zmax = args
    V, F = load_obj(path)
    if kind == 'meshes':
        V, _ = put_on_floor(V)
    else:
        V = V * 1000.0
    m = measure_foot(V, F, footedness=side)
    z_c = m['qc']['floor_offset']
    P = foot_points(V, z_c, zmax)
    return key, dict(P=P, axis=np.array(m['axis']['direction']), FL=m['FL'], FW=m['FW'], side=side, pternion=np.array(m['landmarks']['pternion']) - np.array([0, 0, z_c]), flags=m['qc']['flags'], z_c=z_c)


def align_pair(a, b, mirror=False):
    """Chamfer of scan a (moved) against scan b; mirror: a is reflected (x -> -x) first. Returns (chamfer, d_ab, d_ba)."""
    A = a['P'].copy()
    ax = a['axis'].copy()
    pt = a['pternion'].copy()
    if mirror:
        A[:, 0] *= -1
        ax[0] *= -1
        pt[0] *= -1
    ax = ax / np.linalg.norm(ax)
    R0 = yaw(b['axis']) @ yaw(ax).T
    mask_a = A[:, 2] <= 30.0
    mask_b = b['P'][:, 2] <= 30.0
    t0 = b['P'][mask_b].mean(0) - R0 @ A[mask_a].mean(0)
    tree = cKDTree(b['P'])
    best = None
    for dyaw in (0.0, 3.0, -3.0):                              # a few starts for the yaw: the foot axis differs by pose
        c, s = np.cos(np.radians(dyaw)), np.sin(np.radians(dyaw))
        Rj = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R0
        tj = b['P'][mask_b].mean(0) - Rj @ A[mask_a].mean(0)
        R, t = trimmed_icp(A, b['P'], tree, Rj, tj)
        ch = chamfer(A, b['P'], R, t)
        if best is None or ch[0] < best[0]:
            best = ch
    return best


def pair_job(args):
    ka, kb, mirror = args
    return ka, kb, mirror, align_pair(SCANS[ka], SCANS[kb], mirror)


SCANS = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--c2', required=True, help='results_c2.json (inferred footedness of the Multiview cases)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--zmax', type=float, default=80.0, help='heights above the sole used in the comparison (mm)')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.data, 'Foot3D/Meshes/V1/foot3d_slice.json')))['data']
    base = os.path.join(a.data, 'Foot3D/Meshes/V1')
    jobs = []
    for r in meta:
        sid, sc = r['Foot ID'], r['Scan ID']
        full = f'{base}/Meshes_sliced/{sid}/{sc}/{sid}-{sc}.obj'
        simp = f'{base}/Meshes_sliced_simplified/{sid}/{sc}/{sid}-{sc}.obj'
        side = r['footedness'].lower()
        if os.path.exists(simp):
            jobs.append((f'm:{sid}-{sc}:simplified', simp, side, 'meshes', a.zmax))
        if os.path.exists(full):
            jobs.append((f'm:{sid}-{sc}:full', full, side, 'meshes', a.zmax))
    sides = {r['sid']: r['footedness_inferred'] for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    for sid in CASES:
        jobs.append((f'v:{sid}', f'{gt_root(a.data)}/{sid}/mesh.obj', sides[sid], 'multiview', a.zmax))
    with Pool(a.workers) as pool:
        for k, d in pool.imap_unordered(prepare, jobs):
            SCANS[k] = d
    print(len(SCANS), 'scans prepared', flush=True)
    # the full-resolution A scans stand for pose A; the simplified A scan of the same person is skipped in the comparison (same mesh, fewer vertices)
    meshes = sorted(k for k in SCANS if k.startswith('m:') and not (k.endswith(':simplified') and f'{k[:-11]}:full' in SCANS))
    persons = {k: k.split(':')[1].split('-')[0] for k in meshes}
    # Multiview vs Meshes
    pj = []
    for v in (f'v:{s}' for s in CASES):
        for k in meshes:
            same = SCANS[v]['side'] == SCANS[k]['side']
            if abs(SCANS[v]['FL'] - SCANS[k]['FL']) > 0.12 * SCANS[v]['FL'] or abs(SCANS[v]['FW'] - SCANS[k]['FW']) > 0.15 * SCANS[v]['FW']:
                continue
            pj.append((v, k, not same))
    # null: pose A of different persons, same side
    ak = [k for k in meshes if k.split(':')[1].endswith('-A')]
    nj = [(x, y, False) for i, x in enumerate(ak) for y in ak[i + 1:]]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(pair_job, pj + nj, chunksize=4))
    mv = {}
    for ka, kb, mirror, ch in res:
        if ka.startswith('v:'):
            mv.setdefault(ka, []).append(dict(scan=kb, person=persons[kb], mirrored=bool(mirror), chamfer=ch[0], d_ab=ch[1], d_ba=ch[2], side_scan=SCANS[kb]['side']))
    null = [ch[0] for ka, kb, mirror, ch in res if ka.startswith('m:')]
    out = dict(zmax=a.zmax, null_pose_A_different_persons=dict(n=len(null), min=float(np.min(null)), p5=float(np.quantile(null, 0.05)), median=float(np.median(null)), values=sorted(float(x) for x in null)),
               multiview={k: sorted(v, key=lambda r: r['chamfer']) for k, v in mv.items()},
               scans={k: dict(FL=d['FL'], FW=d['FW'], side=d['side'], flags=d['flags'], z_c=d['z_c']) for k, d in SCANS.items()})
    json.dump(out, open(os.path.join(a.out, 'overlap.json'), 'w'), indent=1)
    print('null (different persons, pose A): n=%d min %.2f p5 %.2f median %.2f' % (len(null), np.min(null), np.quantile(null, 0.05), np.median(null)))
    for k in sorted(mv):
        r = mv[k][0]
        rig = [x for x in mv[k] if not x['mirrored']]
        print(k, 'best rigid %.2f (%s)' % (rig[0]['chamfer'], rig[0]['scan']) if rig else 'no rigid candidate', '| best mirrored %.2f' % min([x['chamfer'] for x in mv[k] if x['mirrored']] or [np.nan]))


if __name__ == '__main__':
    main()
