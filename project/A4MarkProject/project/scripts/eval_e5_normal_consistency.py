"""E5: are the FOCUS predicted normals consistent with the FOCUS-O fitted mesh (and how far is either from the truth)?

For every view of every case the normals of three meshes are rendered into the dataset camera by dense point
splatting with a z-buffer (GPU, no PyTorch3D needed): the scan (ground truth), the FOCUS-O mesh fitted on all views
and the one fitted on the 3-view subset. They are compared with the FOCUS normal prediction (as saved by
``run_c2_foot3d.py --save-normals``, original frame) inside the predicted foot mask:

  pred_vs_fit    angle(prediction, rendered fitted mesh)     "is the normal head consistent with the fitted shape?"
  pred_vs_gt     angle(prediction, norm_gt)                  the normal head's own error (5b / 5e number)
  fit_vs_gt      angle(rendered fitted mesh, norm_gt)        how good the fitted shape's normals are

all stratified by the predicted normal uncertainty alpha (degrees). The axis convention of the rendered normals is
calibrated once on the scan against ``norm_gt`` (48 signed permutations, best mean angle) and then fixed.

    python scripts/eval_e5_normal_consistency.py --data-root outputs/data/foot3d_multiview \
        --c2-output outputs/c2_foot3d --output outputs/c2_foot3d_e5
"""
import argparse
import importlib
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
f3d = importlib.import_module('eval_roi_ablation_foot3d')
from reconstruction.foot_seg.geometry import Pt3dCamera, sample_surface  # noqa: E402

ALPHA_EDGES = [0, 10, 20, 30, 45, 181]
VARIANTS = ['focus_o_all', 'focus_o_three']


def load_obj(path):
    vertices, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('v '):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                faces.append([int(p.split('/')[0]) - 1 for p in line.split()[1:4]])
    return np.array(vertices), np.array(faces)


def surface_with_normals(vertices, faces, n, seed=0):
    """Area-weighted surface samples and their (outward) face normals."""
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(faces), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = 1 - s, s * (1 - r2), s * r2
    t = tri[pick]
    points = a[:, None] * t[:, 0] + b[:, None] * t[:, 1] + c[:, None] * t[:, 2]
    normals = cross[pick] / np.maximum(2 * area[pick], 1e-12)[:, None]
    return points, normals


@torch.no_grad()
def render_normals(points, normals, cam, device):
    """Nearest-layer point splat: (H, W, 3) camera-frame normals (PyTorch3D axes) and the coverage mask."""
    w, h = cam.size_wh
    pts = torch.from_numpy(points).to(device)
    nrm = torch.from_numpy(normals).to(device)
    rot = torch.from_numpy(cam.R).to(device)
    xc = pts @ rot.T + torch.from_numpy(cam.T).to(device)
    z = xc[:, 2]
    u = cam.cx - cam.f * xc[:, 0] / z
    v = cam.cy - cam.f * xc[:, 1] / z
    ui, vi = torch.round(u).long(), torch.round(v).long()
    ok = (z > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    flat, z, nc = (vi * w + ui)[ok], z[ok], (nrm @ rot.T)[ok]
    depth = torch.full((h * w,), float('inf'), device=device, dtype=z.dtype)
    depth.scatter_reduce_(0, flat, z, reduce='amin', include_self=True)
    near = z <= depth[flat] + 1e-4
    acc = torch.zeros((h * w, 3), device=device, dtype=z.dtype)
    cnt = torch.zeros(h * w, device=device, dtype=z.dtype)
    acc.index_add_(0, flat[near], nc[near])
    cnt.index_add_(0, flat[near], torch.ones_like(z[near]))
    covered = cnt > 0
    acc[covered] /= torch.linalg.norm(acc[covered], dim=1, keepdim=True).clamp_min(1e-12)
    return acc.view(h, w, 3).cpu().numpy(), covered.view(h, w).cpu().numpy()


def angle(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def signed_permutations():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                m[row, col] = sign
            yield m


def calibrate_axes(gt_points, gt_normals, cams, gts, device):
    """Signed axis permutation taking rendered camera-frame normals to the norm_gt convention (scan vs norm_gt)."""
    renders = [render_normals(gt_points, gt_normals, cam, device) for cam in cams]
    best, best_err, table = None, 1e9, []
    for m in signed_permutations():
        errs = []
        for (normals, covered), (valid, xyz) in zip(renders, gts):
            sel = covered & valid
            errs.append(angle(normals[sel] @ m.T, xyz[sel]).mean())
        err = float(np.mean(errs))
        table.append((err, m.astype(int).tolist()))
        if err < best_err:
            best, best_err = m, err
    table.sort(key=lambda t: t[0])
    return best, best_err, table[:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--c2-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rot', type=int, default=3)
    parser.add_argument('--samples', type=int, default=2_000_000)
    parser.add_argument('--cases', nargs='*', default=None)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    device = torch.device('cuda')
    cases = sorted(p.name for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    pred_dir = args.c2_output / f'preds_rot{args.rot}'
    axes, started, calibration = None, time.time(), None
    n_bins = len(ALPHA_EDGES) - 1
    acc = {(v, k): np.zeros((n_bins, 2)) for v in VARIANTS for k in ('pred_vs_fit', 'fit_vs_gt', 'pred_vs_gt')}
    per_case = {}
    for case in cases:
        root = args.data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        images = colmap['images']
        cams = [Pt3dCamera.from_colmap(colmap['camera'], im) for im in images]
        keys = [f3d.os.path.splitext(im['pth'])[0] for im in images]
        gts = [f3d.gt_for(root, k) for k in keys]
        gv, gf = load_obj(root / 'mesh.obj')
        gt_points, gt_normals = surface_with_normals(gv, gf, args.samples)
        if axes is None:
            pick = list(range(0, len(keys), max(1, len(keys) // 6)))[:6]
            axes, err, top = calibrate_axes(gt_points, gt_normals, [cams[i] for i in pick], [gts[i] for i in pick], device)
            calibration = dict(case=case, views=pick, mean_angle_deg=err, matrix=axes.astype(int).tolist(), best3=top)
            print('axis calibration (scan vs norm_gt):', json.dumps(calibration), flush=True)
        fits = {}
        for variant in VARIANTS:
            path = args.c2_output / 'meshes' / variant / case / 'mesh.obj'
            if path.exists():
                fv, ff = load_obj(path)
                fits[variant] = surface_with_normals(fv, ff, args.samples)
        for i, key in enumerate(keys):
            vfolder = pred_dir / case / key
            if not (vfolder / 'normals.npz').exists():
                continue
            data = np.load(vfolder / 'normals.npz')
            pred = data['norm_xyz'].astype(np.float32).transpose(1, 2, 0)
            pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-9)
            alpha = data['alpha'][0].astype(np.float32)
            mask = cv2.imread(str(vfolder / 'mask.png'), cv2.IMREAD_UNCHANGED)
            mask = (mask[..., 0] if mask.ndim == 3 else mask) > 0
            valid, gxyz = gts[i]
            for variant, (points, normals) in fits.items():
                rendered, covered = render_normals(points, normals, cams[i], device)
                rendered = rendered @ axes.T
                sel = mask & covered & valid
                if not sel.any():
                    continue
                bins = np.digitize(alpha[sel], ALPHA_EDGES) - 1
                for name, a, b in (('pred_vs_fit', pred, rendered), ('fit_vs_gt', rendered, gxyz),
                                   ('pred_vs_gt', pred, gxyz)):
                    ang = angle(a[sel], b[sel])
                    for k in range(n_bins):
                        in_bin = bins == k
                        acc[(variant, name)][k] += (in_bin.sum(), ang[in_bin].sum())
        print(f'case {case}: {time.time() - started:.0f}s', flush=True)
    summary = dict(alpha_edges=ALPHA_EDGES, calibration=calibration, rows={})
    lines = ['| 变体 | α 分档(°) | 像素占比 | 预测↔拟合网格 平均角(°) | 拟合网格↔真值 平均角(°) | 预测↔真值 平均角(°) |', '|---|---|---:|---:|---:|---:|']
    for variant in VARIANTS:
        total = acc[(variant, 'pred_vs_fit')][:, 0].sum()
        if total == 0:
            continue
        for k in range(n_bins):
            n = acc[(variant, 'pred_vs_fit')][k, 0]
            if n == 0:
                continue
            row = {name: acc[(variant, name)][k, 1] / acc[(variant, name)][k, 0] for name in
                   ('pred_vs_fit', 'fit_vs_gt', 'pred_vs_gt')}
            row['share'] = n / total
            summary['rows'][f'{variant}/{ALPHA_EDGES[k]}-{ALPHA_EDGES[k + 1]}'] = row
            lines.append(f"| {variant} | {ALPHA_EDGES[k]}–{min(ALPHA_EDGES[k + 1], 180)} | {100 * row['share']:.1f}% | "
                         f"{row['pred_vs_fit']:.1f} | {row['fit_vs_gt']:.1f} | {row['pred_vs_gt']:.1f} |")
        tot = {name: acc[(variant, name)][:, 1].sum() / acc[(variant, name)][:, 0].sum() for name in
               ('pred_vs_fit', 'fit_vs_gt', 'pred_vs_gt')}
        summary['rows'][f'{variant}/all'] = tot
        lines.append(f"| {variant} | 全部 | 100% | {tot['pred_vs_fit']:.1f} | {tot['fit_vs_gt']:.1f} | {tot['pred_vs_gt']:.1f} |")
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('wrote', args.output, f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()
