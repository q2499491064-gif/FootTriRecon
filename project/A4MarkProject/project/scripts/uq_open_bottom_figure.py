"""Figure for the open-bottom validation: IG section of one closed UQ scan and of two Foot3D Multiview GT meshes (open bottom), the convex hull with the contact rule of v2.4
and after the exploratory cut of the medial arch-zone points below z_arch.

    python scripts/uq_open_bottom_figure.py --data <FootTriRecon-data> --out fig.png [--z-arch 8.9]
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measurement.foot_measure import DEFAULTS, measure_foot  # noqa: E402
from measurement.objio import load_obj  # noqa: E402
from measurement.section_truth import planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_iggb_diag import section_points  # noqa: E402
from uq_open_bottom_validate import medial_dir_of  # noqa: E402


def hull_xy(l, zs, w, fp=4.0):
    cf = zs <= fp
    q = np.vstack([np.c_[l, w], np.c_[l[cf], np.zeros(int(cf.sum()))]])
    h = ConvexHull(q)
    return q[np.r_[h.vertices, h.vertices[0]]], float(h.area)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--z-arch', type=float, default=8.9)
    ap.add_argument('--plane', default='IG')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok']]
    jobs = [('UQ fBW %s (closed)' % man[0]['pid'], os.path.join(a.data, 'UQ_foot/meshes', man[0]['mesh']), 'right', False)]
    for sid in ('0035', '0039'):
        side = json.load(open(os.path.join(a.data, 'derived/b4_heights/f3d_eval', f'{sid}_gt_render.json')))['side']
        jobs.append((f'Multiview GT {sid} (open bottom)', os.path.join(a.data, 'Foot3D/Multiview', sid, 'mesh.obj'), side, True))
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (title, path, side, mv) in zip(axs, jobs):
        if mv:
            V, F = load_obj(path)
            V = V * 1000.0
            V[:, 2] -= 4.5
        else:
            V, F = read_ply_binary(path)
        m = measure_foot(V, F, footedness=side)
        V = V.copy()
        V[:, 2] -= m['qc']['floor_offset']
        m = measure_foot(V, F, footedness=side)
        pl = planes_of(m)[a.plane]
        md = medial_dir_of(pl, m)
        segs, l, zs, w, ewz, origin, h = section_points(V, F, pl, m['FL'], 0.0)
        for s in segs:
            ax.plot([(s[0] - origin) @ h, (s[1] - origin) @ h], [s[0, 2], s[1, 2]], 'k-', lw=0.8)
        q0, g0 = hull_xy(l, zs, w)
        mid = 0.5 * (l.min() + l.max())
        k = ~((md * (l - mid) > 0) & (zs < a.z_arch))
        q1, g1 = hull_xy(l[k], zs[k], w[k])
        ax.plot(q0[:, 0], q0[:, 1], 'r-', lw=1.2, label=f'hull, rule v2.4: {g0:.1f} mm')
        if mv:
            ax.plot(q1[:, 0], q1[:, 1], 'b--', lw=1.2, label=f'after cutting the medial points below {a.z_arch:g} mm: {g1:.1f} mm')
            ax.axhline(a.z_arch, color='b', lw=0.5, ls=':')
        ax.axhline(0, color='gray', lw=0.5)
        ax.set_aspect('equal')
        ax.set_ylim(-3, 45)
        ax.set_title(f'{title}: {a.plane} section (l, w); medial side {"+" if md > 0 else "-"}l')
        ax.legend(loc='upper center', fontsize=8)
    plt.tight_layout()
    plt.savefig(a.out, dpi=70)


if __name__ == '__main__':
    main()
