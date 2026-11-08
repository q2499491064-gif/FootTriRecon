"""Regional signed deviation of one reconstructed foot mesh against its reference scan (`measurement/region_deviation.py`); one JSON per photo group.

The scan must already be in the frame of the mesh.  P01-P06: put it there by the paper sheet with `scripts/e0_register_scan.py` (ring-mode scan, sheet registration
R, t, then S1 -> B4 world), which is registration r0; the mesh is `candidate_mm.obj` of the group.  The noise floor is the same command with a second scan of the same
station as `--mesh` (`--kind scan_repeat`).  Real meshes, scans and the `--samples` file stay on the local machine; the JSON holds summary numbers only.

    python scripts/region_deviation.py --scan <registered scan.obj> --mesh <candidate_mm.obj> --side L|R --out <group.json>
        [--modes r0,planar,rigid] [--n 40000] [--scale 1.0] [--kind photo_mesh|scan_repeat] [--person P01] [--label <group id>] [--samples <group.npz>] [--png <group.png>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement import region_deviation as rd  # noqa: E402
from measurement.objio import load_obj  # noqa: E402


def render(samples, frame, path, title, lim=5.0):
    """Three views of the scan samples coloured by the signed deviation (scan_to_mesh): top, medial, lateral.  Grey = scan surface not compared."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    ax, med = np.asarray(frame['axis']), np.asarray(frame['medial'])
    P, d = samples['scan_points'], samples['scan_d']
    s, m, z = P[:, :2] @ ax - frame['s0'], P[:, :2] @ med, P[:, 2]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1, 1.6, 1.6]))
    views = (('俯视', m, s, z), ('内侧', s, z, m), ('外侧', -s, z, -m))
    for a, (name, x, y, depth) in zip(axs, views):
        o = np.argsort(depth)                                  # far side first, the near side drawn over it
        sc = a.scatter(x[o], y[o], c=d[o], cmap='RdBu_r', vmin=-lim, vmax=lim, s=1.2, linewidths=0)
        a.set_aspect('equal')
        a.set_title(name)
        a.axis('off')
    cb = fig.colorbar(sc, ax=axs, orientation='horizontal', fraction=0.05, pad=0.04, extend='both')
    cb.set_label('网格相对扫描的带符号距离 (mm)：红 = 网格在扫描外侧，蓝 = 内侧；色标截在 ±5 mm')
    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scan', required=True, help='reference scan OBJ, already in the frame of the mesh (floor z = 0)')
    ap.add_argument('--mesh', required=True, help='reconstructed mesh OBJ (or a second scan for the noise floor)')
    ap.add_argument('--side', required=True, choices=['L', 'R'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--modes', default='r0,planar,rigid')
    ap.add_argument('--n', type=int, default=rd.DEFAULTS['n'])
    ap.add_argument('--seed', type=int, default=rd.DEFAULTS['seed'])
    ap.add_argument('--scale', type=float, default=1.0, help='multiply both meshes (1000 for Foot3D metres)')
    ap.add_argument('--kind', default='photo_mesh', choices=['photo_mesh', 'scan_repeat'])
    ap.add_argument('--person', default='', help='person id; the summary (scripts/region_deviation_summary.py) pools by person')
    ap.add_argument('--label', default='')
    ap.add_argument('--samples', default='', help='npz with the per-point deviations (local only: it holds the geometry)')
    ap.add_argument('--png', default='', help='three-view deviation map (local only)')
    a = ap.parse_args()
    for f in (a.out, a.samples, a.png):
        if f:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
    Vs, Fs = load_obj(a.scan)
    Vm, Fm = load_obj(a.mesh)
    keep = bool(a.samples or a.png)
    res = rd.evaluate(Vs * a.scale, Fs, Vm * a.scale, Fm, a.side, modes=tuple(a.modes.split(',')), params=dict(n=a.n, seed=a.seed), keep_samples=keep)
    res.update(kind=a.kind, person=a.person, label=a.label, side=a.side, scan_file=Path(a.scan).name, mesh_file=Path(a.mesh).name)
    if keep:
        smp = res['modes']['r0' if 'r0' in res['modes'] else next(iter(res['modes']))]['samples']
        if a.samples:
            np.savez_compressed(a.samples, **smp)
        if a.png:
            render(smp, res['frame'], a.png, a.label or Path(a.mesh).name)
        for m in res['modes'].values():
            m.pop('samples', None)
    res['sigma_r'] = rd.sigma_r_block(res, 'r0' if 'r0' in res['modes'] else next(iter(res['modes'])))
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    w = res['modes'].get('r0', next(iter(res['modes'].values())))
    print(a.out, ' '.join(f"{z}={v['scan_to_mesh'].get('mean', float('nan')):+.2f}" for z, v in w['zones'].items()))


if __name__ == '__main__':
    main()
