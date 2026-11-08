"""Where does the FOUND fitting-stage reproduction differ from the authors' fits? (C2, foot-length bias)

FIND meshes of one template share their topology, so a vertex of our fit and the same vertex of the authors' fit can be compared
directly. Per scene this reports, for the authors' fit, our all-view fit and our 3-view fit against the GT scan: the FL error and the
position of the heel (pternion) and toe tip (acropodion) along the GT foot axis, the sink below the floor; and between our all-view fit
and the authors' fit: the per-axis scale (slope of our coordinate against theirs along the foot axis, across it and in height; vertices
with 0 <= z <= zmax of the authors' mesh), the mean vertex displacement and the displacement of the two extreme vertices.

    python scripts/run_c2_eval.py ... (meshes in <meshes>/found_all, found_three)
    python scripts/c2_found_fl_diag.py --data <FootTriRecon-data> --meshes <meshes> --out <dir>
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import run_c2_eval as c2  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402

SETS = ('GT', 'authors', 'ours_all', 'ours_3v')


def paths(data, meshes, sid):
    return {'GT': f'{c2.gt_root(data)}/{sid}/mesh.obj', 'authors': f'{data}/paper_fits/FOUND/{sid}/mesh.obj',
            'ours_all': f'{meshes}/found_all/{sid}/mesh.obj', 'ours_3v': f'{meshes}/found_three/{sid}/mesh.obj'}


def slopes(Va, Vo, ax, zmax):
    """Slope of our coordinate against the authors' one, per axis (foot axis, across, height), over 0 <= z <= zmax."""
    perp = np.array([-ax[1], ax[0]])
    m = (Va[:, 2] >= 0) & (Va[:, 2] <= zmax)
    A = np.c_[Va[m][:, :2] @ ax, Va[m][:, :2] @ perp, Va[m][:, 2]]
    B = np.c_[Vo[m][:, :2] @ ax, Vo[m][:, :2] @ perp, Vo[m][:, 2]]
    return [float(np.polyfit(A[:, k], B[:, k], 1)[0]) for k in range(3)], A, B


def one(args):
    data, meshes, sid, side = args
    out = {}
    meshes_ = {}
    for name, path in paths(data, meshes, sid).items():
        V, F = c2.load_mm(path)
        meshes_[name] = (V, F)
        r = measure_foot(V, F, side)
        out[name] = dict(FL=r['FL'], FW=r['FW'], pternion=r['landmarks']['pternion'], acropodion=r['landmarks']['acropodion'],
                         axis=r['axis']['direction'], floor_offset=r['qc']['floor_offset'], max_penetration=r['qc']['max_penetration'],
                         n_vertices=len(V))
    ax = np.array(out['GT']['axis'])
    Va, Fa = meshes_['authors']
    Vo, Fo = meshes_['ours_all']
    out['same_topology'] = bool(len(Va) == len(Vo) and (Fa == Fo).all())
    for zmax in (100, 60):
        s, A, B = slopes(Va, Vo, ax, zmax)
        out[f'slope_z{zmax}'] = s
    m = (Va[:, 2] >= 0) & (Va[:, 2] <= 100)
    sa, so = Va[m][:, :2] @ ax, Vo[m][:, :2] @ ax
    out['heel_vertex_disp'] = float(so[np.argmin(sa)] - sa[np.argmin(sa)])
    out['toe_vertex_disp'] = float(so[np.argmax(sa)] - sa[np.argmax(sa)])
    D = (Vo - Va)[Va[:, 2] >= 0]
    out['mean_disp_L_W_Z'] = [float((D[:, :2] @ ax).mean()), float((D[:, :2] @ np.array([-ax[1], ax[0]])).mean()), float(D[:, 2].mean())]
    return sid, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--meshes', required=True, help='folder with found_all/ and found_three/')
    ap.add_argument('--c2', required=True, help='results_c2.json (footedness per scene)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    jobs = [(a.data, a.meshes, sid, rows[sid]['footedness_inferred']) for sid in sorted(rows)]
    with Pool(a.workers) as pool:
        res = dict(pool.map(one, jobs))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'found_fl_diag.json'), 'w'), indent=1)

    def proj(p, ax):
        return float(np.array(p[:2]) @ np.array(ax))

    lines = ['# FOUND fitting stage: our fit against the authors\' fit (per scene)', '',
             'Positions along the GT foot axis relative to the GT scan (mm): heel < 0 = further back, toe > 0 = further forward; both make FL longer. '
             'sink = depth of the lowest vertex below the scene floor. Scale = slope of our coordinate against the authors\' for the same vertex '
             '(vertices with 0 <= z <= 100 mm).', '',
             '| scene | FL error: authors / ours all / ours 3v | heel: authors / ours all | toe: authors / ours all | sink: authors / ours all | scale along / across / height | extreme vertices: heel / toe moved |',
             '|---|---|---|---|---|---|---|']
    cols = {k: [] for k in ('dFL_a', 'dFL_o', 'dFL_3', 'h_a', 'h_o', 't_a', 't_o', 'sink_a', 'sink_o', 'sL', 'sW', 'sZ', 'hv', 'tv')}
    for sid, r in sorted(res.items()):
        g = r['GT']
        ax = g['axis']
        v = {}
        for nm in ('authors', 'ours_all', 'ours_3v'):
            x = r[nm]
            v[nm] = (x['FL'] - g['FL'], proj(x['pternion'], ax) - proj(g['pternion'], ax), proj(x['acropodion'], ax) - proj(g['acropodion'], ax),
                     x['max_penetration'])
        sl = r['slope_z100']
        lines.append(f"| {sid} | {v['authors'][0]:+.1f} / {v['ours_all'][0]:+.1f} / {v['ours_3v'][0]:+.1f} | {v['authors'][1]:+.1f} / {v['ours_all'][1]:+.1f} | "
                     f"{v['authors'][2]:+.1f} / {v['ours_all'][2]:+.1f} | {v['authors'][3]:.1f} / {v['ours_all'][3]:.1f} | "
                     f"{sl[0]:.4f} / {sl[1]:.4f} / {sl[2]:.4f} | {r['heel_vertex_disp']:+.1f} / {r['toe_vertex_disp']:+.1f} |")
        for k, val in zip(cols, (v['authors'][0], v['ours_all'][0], v['ours_3v'][0], v['authors'][1], v['ours_all'][1], v['authors'][2],
                                 v['ours_all'][2], v['authors'][3], v['ours_all'][3], sl[0], sl[1], sl[2], r['heel_vertex_disp'], r['toe_vertex_disp'])):
            cols[k].append(val)
    mean = {k: float(np.mean(v)) for k, v in cols.items()}
    lines.append(f"| mean | {mean['dFL_a']:+.1f} / {mean['dFL_o']:+.1f} / {mean['dFL_3']:+.1f} | {mean['h_a']:+.1f} / {mean['h_o']:+.1f} | "
                 f"{mean['t_a']:+.1f} / {mean['t_o']:+.1f} | {mean['sink_a']:.1f} / {mean['sink_o']:.1f} | "
                 f"{mean['sL']:.4f} / {mean['sW']:.4f} / {mean['sZ']:.4f} | {mean['hv']:+.1f} / {mean['tv']:+.1f} |")
    n_long = sum(1 for x in cols['sL'] if x > 1.0)
    lines += ['', f"Same topology (vertex-to-vertex comparison valid): {sum(r['same_topology'] for r in res.values())} of {len(res)} scenes.",
              f"Scale along the foot axis above 1 in {n_long} of {len(res)} scenes (min {min(cols['sL']):.4f}, max {max(cols['sL']):.4f}); "
              f"mean displacement of the vertices along / across / up: {np.mean([r['mean_disp_L_W_Z'][0] for r in res.values()]):+.2f} / "
              f"{np.mean([r['mean_disp_L_W_Z'][1] for r in res.values()]):+.2f} / {np.mean([r['mean_disp_L_W_Z'][2] for r in res.values()]):+.2f} mm."]
    open(os.path.join(a.out, 'found_fl_diag.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
