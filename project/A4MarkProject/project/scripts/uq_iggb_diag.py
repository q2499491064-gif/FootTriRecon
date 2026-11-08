"""Why does a girth fit on the UQ standing scans predict the Foot3D Multiview GT meshes 4-6 mm too small on the planes that cross the arch (IG, D, IG_GB) and not on the ball (BG)?

    python scripts/uq_iggb_diag.py --data <FootTriRecon-data> --out <dir> [--loading fBW] [--workers 2]

Per scan (UQ simplified meshes of `UQ_foot/`, qc_ok; Foot3D Multiview GT meshes, frame of `b4_height_eval_foot3d`: z - 4.5 mm) the sections of BG and IG_GB are cut by the plane of
`measure_foot` and the girth rule of `section_metrics` is repeated step by step: the section points, the contact points (z <= z_footprint, projected to the floor line), the
convex hull; the hull edge on the floor (the 'floor chord'), the girth for z_footprint = 0.5 ... 8 mm.  Output: `diag.json` (per scan), `report.md` (means, the UQ-fit -> Multiview
bias per plane and per z_footprint) and `sections.png` (IG_GB sections of four UQ and four Multiview scans: the Multiview meshes have no plantar surface, they are open at the bottom).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measurement.foot_measure import DEFAULTS, _components, measure_foot, plane_section  # noqa: E402
from measurement.objio import load_obj  # noqa: E402
from measurement.section_truth import plane_frame, planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402

P = DEFAULTS
FOOTPRINTS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
SIDE = {}


def section_points(V, F, plane, L, z_ref):
    origin, normal = np.asarray(plane['origin'], float), np.asarray(plane['normal'], float)
    segs = plane_section(V, F, origin, normal)
    z_cap = z_ref + P['z_cap_frac'] * L
    segs = segs[segs[:, :, 2].min(1) <= z_cap]
    lab = _components(segs)
    keep = np.ones(len(segs), bool)
    for c in np.unique(lab):
        sel = lab == c
        if segs[sel][:, :, 2].min() > z_ref + P['leg_component_zmin_frac'] * L:
            keep[sel] = False
    segs = segs[keep]
    h, ew, ewz = plane_frame(plane)
    pts = segs.reshape(-1, 3)
    pts = pts[pts[:, 2] <= z_cap]
    l = (pts - origin) @ h
    zs = np.clip(pts[:, 2], 0, None)
    return segs, l, zs, zs / ewz, ewz, origin, h


def hull_girth(l, zs, w, fp, z_ref=0.0):
    cf = zs <= max(z_ref, 0.0) + fp
    q = np.vstack([np.c_[l, w], np.c_[l[cf], np.zeros(int(cf.sum()))]])
    hull = ConvexHull(q)
    hv = q[hull.vertices]
    floor_edge = sum(np.linalg.norm(hv[i] - hv[(i + 1) % len(hv)]) for i in range(len(hv)) if hv[i][1] < 0.3 and hv[(i + 1) % len(hv)][1] < 0.3)
    return float(hull.area), float(floor_edge), int(cf.sum())


def measure(V, F, side):
    m = measure_foot(V, F, footedness=side)
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    return V, measure_foot(V, F, footedness=side)


def one(args):
    kind, name, path, side = args
    if kind == 'uq':
        V, F = read_ply_binary(path)
    else:
        V, F = load_obj(path)
        V = V * 1000.0
        V[:, 2] -= 4.5
    V, m = measure(V, F, side)
    out = dict(kind=kind, name=name, FL=m['FL'], H_D=float(m['landmarks']['tarsal_top'][2]))
    for n, pl in planes_of(m).items():
        segs, l, zs, w, ewz, origin, h = section_points(V, F, pl, m['FL'], 0.0)
        up = zs >= P['width_z_min']
        d = dict(W=float(np.ptp(l[up])), H=float(zs.max()), ewz=float(ewz), tilt=float(np.degrees(np.arccos(ewz))), Gfp={}, floor_edge={}, n_contact={})
        for fp in FOOTPRINTS:
            g, fe, nc = hull_girth(l, zs, w, fp)
            d['Gfp'][str(fp)], d['floor_edge'][str(fp)], d['n_contact'][str(fp)] = g, fe, nc
        out[n] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--loading', default='fBW')
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == a.loading and r['qc_ok']]
    jobs = [('uq', r['pid'], os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), 'right') for r in man]
    for sid in sorted(os.listdir(os.path.join(a.data, 'Foot3D/Multiview'))):
        ev = os.path.join(a.data, 'derived/b4_heights/f3d_eval', f'{sid}_gt_render.json')
        if os.path.exists(ev):
            jobs.append(('mv', sid, os.path.join(a.data, 'Foot3D/Multiview', sid, 'mesh.obj'), json.load(open(ev))['side']))
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs)
    json.dump(res, open(os.path.join(a.out, 'diag.json'), 'w'))
    uq, mv = [r for r in res if r['kind'] == 'uq'], [r for r in res if r['kind'] == 'mv']

    def col(rs, n, k, fp=None):
        return np.array([r[n][k][fp] if fp else r[n][k] for r in rs])
    L = ['# UQ vs Multiview GT: girth rule step by step', '', f'UQ {a.loading}: {len(uq)} scans; Multiview GT: {len(mv)} cases; `z_footprint` of the rule = {P["z_footprint"]} mm.', '']
    L += ['| plane | quantity | UQ | Multiview |', '|---|---|---|---|']
    for n in ('BG', 'IG_GB'):
        for k, lab in (('W', 'W mm'), ('H', 'H mm'), ('tilt', 'plane tilt deg')):
            L.append(f'| {n} | {lab} | {col(uq, n, k).mean():.2f} ± {col(uq, n, k).std(ddof=1):.2f} | {col(mv, n, k).mean():.2f} ± {col(mv, n, k).std(ddof=1):.2f} |')
        for k, lab in (('floor_edge', 'hull edge on the floor (floor chord) mm'), ('n_contact', 'contact points')):
            fp = str(P['z_footprint'])
            L.append(f'| {n} | {lab} | {col(uq, n, k, fp).mean():.1f} ± {col(uq, n, k, fp).std(ddof=1):.1f} | {col(mv, n, k, fp).mean():.1f} ± {col(mv, n, k, fp).std(ddof=1):.1f} |')
    L.append(f'| - | H_D / FL | {np.mean([r["H_D"] / r["FL"] for r in uq]):.3f} | {np.mean([r["H_D"] / r["FL"] for r in mv]):.3f} |')
    L += ['', 'UQ fit G = a + b W + c H\' (H\' = H / cos tilt) -> Multiview, bias / SD of G_hat - G (mm), by contact band z_footprint:', '', '| plane | ' + ' | '.join(f'{fp} mm' for fp in FOOTPRINTS) + ' |', '|---|' + '---|' * len(FOOTPRINTS)]
    out_tab = {}
    for n in ('BG', 'IG_GB'):
        cells = []
        for fp in FOOTPRINTS:
            f = str(fp)
            Xu = np.c_[np.ones(len(uq)), col(uq, n, 'W'), col(uq, n, 'H') / col(uq, n, 'ewz')]
            Xm = np.c_[np.ones(len(mv)), col(mv, n, 'W'), col(mv, n, 'H') / col(mv, n, 'ewz')]
            c = np.linalg.lstsq(Xu, col(uq, n, 'Gfp', f), rcond=None)[0]
            e = Xm @ c - col(mv, n, 'Gfp', f)
            cells.append(f'{e.mean():+.2f} / {e.std(ddof=1):.2f}')
            out_tab.setdefault(n, {})[f] = [float(e.mean()), float(e.std(ddof=1))]
        L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    json.dump(out_tab, open(os.path.join(a.out, 'bias_by_footprint.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pick = [('uq', x['pid']) for x in man[:4]] + [('mv', r['name']) for r in mv[:4]]
    fig, axs = plt.subplots(2, 4, figsize=(20, 8))
    for ax, (kind, name) in zip(axs.flat, pick):
        job = [j for j in jobs if j[0] == kind and j[1] == name][0]
        V, F = read_ply_binary(job[2]) if kind == 'uq' else load_obj(job[2])
        if kind == 'mv':
            V = V * 1000.0
            V[:, 2] -= 4.5
        V, m = measure(V, F, job[3])
        segs, l, zs, w, ewz, origin, h = section_points(V, F, planes_of(m)['IG_GB'], m['FL'], 0.0)
        for s in segs:
            ax.plot([(s[0] - origin) @ h, (s[1] - origin) @ h], [s[0, 2], s[1, 2]], 'k-', lw=0.7)
        ax.axhline(0, color='r', lw=0.5)
        ax.axhline(P['z_footprint'], color='b', lw=0.5, ls=':')
        ax.set_title(f'{kind} {name}: IG_GB section (l, z)')
        ax.set_aspect('equal')
        ax.set_ylim(-3, 90)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, 'sections.png'), dpi=50)


if __name__ == '__main__':
    main()
