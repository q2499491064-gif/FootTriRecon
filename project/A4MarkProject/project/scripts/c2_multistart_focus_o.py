"""Multi-start FOCUS-O with a strong prior initialisation (follow-up of the C2 3-view failures).

The official FOCUS-O registers the FIND template by a Procrustes fit to a few hundred triangulated TOC matches; with 3
views this is noisy and the optimisation then stays in a poor minimum. Here the initial registration comes from a
prior that only needs the masks and the cameras:

  * the foot stands on the floor: translation puts the template sole on z = 0, centred on the visual hull of the masks
    (hull restricted to z <= --hull-height, inside the cube --half-extent around the world origin);
  * yaw: the main axis of the hull footprint, both senses (toe forward / backward) are tried;
  * scale: hull length divided by the template length (``--scales`` multiplies it).

Every start is run through the unmodified official optimisation; the winner is the one with the smallest TOC
reprojection residual (median pixel distance between the TOC-matched template vertex of sampled mask pixels and the
pixel), which needs no ground truth. The official start (Procrustes) is run as an extra candidate.

    python scripts/run_with_memory_guard.py -- python scripts/c2_multistart_focus_o.py --data-root outputs/data/foot3d_multiview \
        --c2-output outputs/c2_foot3d --output outputs/c2_multistart --cases 0039 0040 0042 0043
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
c2 = importlib.import_module('run_c2_foot3d')
from reconstruction.foot_seg.geometry import Pt3dCamera, carve_hull  # noqa: E402

CURRENT = {'start': None}                  # read by the replacement registration
TEMPLATE_LENGTH = 0.264186                 # m, x extent of the FIND template (long axis x, toe +x, up z, sole at z = -0.054)
TEMPLATE_SOLE_Z = -0.053607
TEMPLATE_CENTROID_XY = np.array([-1.686e-05, -1.621e-03])


def read_mask(folder):
    mask = cv2.imread(str(folder / 'mask.png'), cv2.IMREAD_UNCHANGED)
    return (mask[..., 0] if mask.ndim == 3 else mask) > 0


def hull_prior(pred_dir, case, keys, colmap, half_extent, hull_height, step=0.004):
    images = {c2.stem(im['pth']): im for im in colmap['images']}
    cams = [Pt3dCamera.from_colmap(colmap['camera'], images[k]) for k in keys]
    masks = [read_mask(pred_dir / case / k) for k in keys]
    keep = [i for i, m in enumerate(masks) if m.mean() >= 0.02]      # the official loader drops views below 2 %
    cams, masks = [cams[i] for i in keep], [masks[i] for i in keep]
    bounds = ((-half_extent, half_extent), (-half_extent, half_extent), (0.0, hull_height))
    need = len(cams)
    voxels = carve_hull(cams, masks, bounds, step=step, min_views=need)
    if len(voxels) < 50 and need > 2:                                  # one inconsistent mask must not empty the hull
        need -= 1
        voxels = carve_hull(cams, masks, bounds, step=step, min_views=need)
    if len(voxels) < 50:
        raise ValueError('visual hull is empty')
    xy = voxels[:, :2]
    centre = xy.mean(0)
    u, s, vt = np.linalg.svd(xy - centre, full_matrices=False)
    axis = vt[0]
    along = (xy - centre) @ axis
    length = np.percentile(along, 99.5) - np.percentile(along, 0.5)
    return dict(centre_xy=centre, yaw=float(np.arctan2(axis[1], axis[0])), length=float(length), n_voxels=int(len(voxels)),
                n_views=len(cams), hull_min_views=need)


def make_start(prior, flip, scale_factor):
    from pytorch3d.transforms import matrix_to_euler_angles
    yaw = prior['yaw'] + (np.pi if flip else 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])               # template +x -> world direction (cos yaw, sin yaw)
    scale = prior['length'] / TEMPLATE_LENGTH * scale_factor
    rotation_row = rz.T                                                # Transform3d applies points @ R
    euler = matrix_to_euler_angles(torch.from_numpy(rotation_row).float(), 'XYZ').numpy()
    centroid_world_xy = (np.array([*TEMPLATE_CENTROID_XY, 0.0]) * scale) @ rotation_row
    translate = np.array([prior['centre_xy'][0] - centroid_world_xy[0], prior['centre_xy'][1] - centroid_world_xy[1],
                          -TEMPLATE_SOLE_Z * scale])
    return dict(translate=translate, scale=np.full(3, scale), euler=euler)


def install_registration(official_register):
    """Replace the official registration by ``CURRENT['start']`` (None = the official Procrustes start)."""
    from FOCUS.optim import optim

    def register(views, cameras, template_verts):
        if CURRENT['start'] is None:
            return official_register(views, cameras, template_verts)
        return CURRENT['start']

    optim._register = register


def toc_residual(mesh_path, pred_dir, case, keys, colmap, template, bounds, n_samples=3000, seed=0):
    """Median pixel distance between sampled mask pixels and the projection of their TOC-matched mesh vertex."""
    from scipy.spatial import cKDTree
    vertices = c2_load_vertices(mesh_path)
    tree = cKDTree(template)
    rng = np.random.default_rng(seed)
    images = {c2.stem(im['pth']): im for im in colmap['images']}
    errors = []
    for key in keys:
        folder = pred_dir / case / key
        mask = read_mask(folder)
        if mask.mean() < 0.02:
            continue
        toc = cv2.cvtColor(cv2.imread(str(folder / 'toc.png')), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        ys, xs = np.nonzero(mask)
        pick = rng.choice(len(xs), min(n_samples, len(xs)), replace=False)
        ys, xs = ys[pick], xs[pick]
        template_points = toc[ys, xs] * (bounds[1] - bounds[0]) + bounds[0]
        _, index = tree.query(template_points)
        cam = Pt3dCamera.from_colmap(colmap['camera'], images[key])
        u, v, z = cam.project(vertices[index])
        errors.append(np.hypot(u - xs, v - ys)[z > 0])
    return float(np.median(np.concatenate(errors))) if errors else float('inf')


def c2_load_vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith('v ')])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--c2-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rot', type=int, default=3)
    parser.add_argument('--cases', nargs='*', required=True)
    parser.add_argument('--subset', choices=['three', 'all'], default='three')
    parser.add_argument('--half-extent', type=float, default=0.3)
    parser.add_argument('--hull-height', type=float, default=0.12)
    parser.add_argument('--scales', nargs='*', type=float, default=[1.0])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pred_dir = args.c2_output / f'preds_rot{args.rot}'
    from FOCUS.optim import optim
    official = optim._register
    c2.free_memory_without_changing_results()                              # wraps optim._register (memory only)
    install_registration(optim._register)
    sys.path.insert(0, str(c2.FOCUS_RT))
    with c2.chdir(c2.FOCUS_RT):
        from FOCUS.utils.FOUND.FOUND.model import FIND
        find = FIND('data/find')
        template = find.model.template_verts[0].detach().numpy()
    bounds = np.stack([template.min(0), template.max(0)])
    log = args.output / 'runs.jsonl'
    started = time.time()
    for case in args.cases:
        colmap = json.loads((args.data_root / case / 'colmap.json').read_text())
        # the views requested (before the 2 % drop) are needed for the hull: all C2 views of that subset
        requested = c2_requested_views(args.c2_output, args.data_root, case, args.subset)
        prior = hull_prior(pred_dir, case, requested, colmap, args.half_extent, args.hull_height)
        starts = {'official': None}
        for flip in (False, True):
            for scale in args.scales:
                starts[f'prior_flip{int(flip)}_s{scale:g}'] = make_start(prior, flip, scale)
        results = {}
        for name, start in starts.items():
            CURRENT['start'] = start
            mesh_out = args.output / 'meshes' / name / case / 'mesh.obj'
            info = c2.run_focus_o(pred_dir, case, requested, args.output / 'work' / name / case, mesh_out)
            if info is None:
                continue
            residual = toc_residual(mesh_out, pred_dir, case, requested, colmap, template, bounds)
            results[name] = dict(info, toc_residual_px=residual)
            print(f'{case} {name}: TOC residual {residual:.1f} px, {info["seconds"]:.0f}s, {time.time() - started:.0f}s total',
                  flush=True)
        best = min(results, key=lambda n: results[n]['toc_residual_px']) if results else None
        record = dict(case=case, subset=args.subset, requested=requested, prior={k: (v.tolist() if hasattr(v, 'tolist') else v)
                                                                            for k, v in prior.items()},
                      starts=results, selected=best)
        with log.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record) + chr(10))
        if best:
            selected = args.output / 'meshes' / 'selected' / case / 'mesh.obj'
            selected.parent.mkdir(parents=True, exist_ok=True)
            selected.write_bytes((args.output / 'meshes' / best / case / 'mesh.obj').read_bytes())
        c2.gc.collect()


def c2_requested_views(c2_output, data_root, case, subset):
    """The views C2 asked for (all of them for 'all'; the 3-view rule's choice for 'three')."""
    colmap = json.loads((data_root / case / 'colmap.json').read_text())
    keys = [c2.stem(im['pth']) for im in colmap['images']]
    if subset == 'all':
        return keys
    chosen, _ = c2.f3d.three_view_subset(colmap['images'])
    return [keys[i] for i in chosen]


if __name__ == '__main__':
    main()
