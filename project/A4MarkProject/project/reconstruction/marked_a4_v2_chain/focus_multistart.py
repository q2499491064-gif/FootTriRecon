"""Isolated FOCUS-O with a metric-prior multi-start registration (C5 base reconstruction).

Replaces only the *initial registration* of the official FOCUS-O (a Procrustes fit to a few hundred triangulated TOC
matches, noisy with three views). The optimisation itself is the unmodified official ``FOCUS.optim.optim.optim``.

Prior (needs only the masks and the calibrated cameras; units are those of the cameras, here A4-long-side = 1):
  * the foot stands on the paper: the template sole goes to z = 0, centred on the visual hull of the masks (hull inside
    the sheet rectangle and below ``hull_height``);
  * yaw: main axis of the hull footprint, both senses are tried;
  * scale: hull length / FIND template length.
Every start (the official one included) is optimised; the start with the smallest TOC reprojection residual wins (median
pixel distance between sampled mask pixels and the projection of their TOC-matched template vertex, no ground truth).
The chosen start serialises the same artifact as ``focus_runtime`` so every later stage is unchanged.

Fallbacks are recorded, never silent: ``hull_min_views`` < number of usable views (one inconsistent mask would have
emptied the hull) and ``selected == 'official'`` are written to ``multistart.json``.
"""
from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _os
from pathlib import Path as _Path
_os.environ['TORCH_HOME'] = str(_Path(__file__).resolve().parents[2] / 'pretrained/torch')

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# FIND template (metres): long axis x, toe +x, up z, sole at z = -0.0536 (data/find/template.obj)
TEMPLATE_LENGTH = 0.264186
TEMPLATE_SOLE_Z = -0.053607
TEMPLATE_CENTROID_XY = np.array([-1.686e-05, -1.621e-03])


def read_mask(folder):
    mask = cv2.imread(str(Path(folder) / 'mask.png'), cv2.IMREAD_UNCHANGED)
    return (mask[..., 0] if mask.ndim == 3 else mask) > 0


def view_cameras(prediction_dir, keys):
    from reconstruction.foot_seg.geometry import Pt3dCamera
    cams = []
    for key in keys:
        payload = json.loads((Path(prediction_dir) / key / 'colmap.json').read_text())
        cams.append(Pt3dCamera.from_colmap(payload, payload))
    return cams


def hull_prior(prediction_dir, keys, bounds, step, min_mask_fraction=0.02):
    """Visual-hull footprint prior. Returns centre (xy), yaw (rad), length and how many views the hull needed."""
    from reconstruction.foot_seg.geometry import carve_hull
    cams = view_cameras(prediction_dir, keys)
    masks = [read_mask(Path(prediction_dir) / k) for k in keys]
    keep = [i for i, m in enumerate(masks) if m.mean() >= min_mask_fraction]   # the official loader drops the others
    cams, masks = [cams[i] for i in keep], [masks[i] for i in keep]
    if len(cams) < 2:
        raise ValueError('fewer than two usable masks')
    need = len(cams)
    voxels = carve_hull(cams, masks, bounds, step=step, min_views=need)
    if len(voxels) < 50 and need > 2:
        need -= 1
        voxels = carve_hull(cams, masks, bounds, step=step, min_views=need)
    if len(voxels) < 50:
        raise ValueError('visual hull is empty')
    xy = voxels[:, :2]
    centre = xy.mean(0)
    axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    along = (xy - centre) @ axis
    return dict(centre_xy=centre, yaw=float(np.arctan2(axis[1], axis[0])),
                length=float(np.percentile(along, 99.5) - np.percentile(along, 0.5)), n_voxels=int(len(voxels)),
                usable_views=len(cams), hull_min_views=need, hull_fallback=need < len(cams))


def footedness(prediction_dir, keys):
    """Majority vote of the predictor's per-view footedness ('L' / 'R')."""
    votes = [json.loads((Path(prediction_dir) / k / 'extra_preds.json').read_text())['footedness'] for k in keys]
    return 'R' if votes.count('R') > votes.count('L') else 'L'


def make_start(prior, flip, scale_factor=1.0, mirrored=False):
    """FIND is a left-foot model: a right foot mirrors the template across its sagittal (y) plane, like the official
    Procrustes start with reflection does."""
    import torch
    from pytorch3d.transforms import matrix_to_euler_angles
    yaw = prior['yaw'] + (np.pi if flip else 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    scale = prior['length'] / TEMPLATE_LENGTH * scale_factor
    scale_vector = np.array([scale, -scale if mirrored else scale, scale])
    rotation_row = rz.T                                        # Transform3d applies points @ R
    euler = matrix_to_euler_angles(torch.from_numpy(rotation_row).float(), 'XYZ').numpy()
    centroid = (np.array([*TEMPLATE_CENTROID_XY, 0.0]) * scale_vector) @ rotation_row
    translate = np.array([prior['centre_xy'][0] - centroid[0], prior['centre_xy'][1] - centroid[1], -TEMPLATE_SOLE_Z * scale])
    return dict(translate=translate, scale=scale_vector, euler=euler)


def toc_residual(mesh_path, prediction_dir, keys, template, bounds, n_samples=3000, seed=0):
    """Median pixel distance between sampled mask pixels and the projection of their TOC-matched mesh vertex."""
    from scipy.spatial import cKDTree
    vertices = np.array([[float(x) for x in line.split()[1:4]] for line in open(mesh_path) if line.startswith('v ')])
    tree = cKDTree(template)
    rng = np.random.default_rng(seed)
    cams = view_cameras(prediction_dir, keys)
    errors = []
    for key, cam in zip(keys, cams):
        folder = Path(prediction_dir) / key
        mask = read_mask(folder)
        if mask.mean() < 0.02:
            continue
        toc = cv2.cvtColor(cv2.imread(str(folder / 'toc.png')), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        ys, xs = np.nonzero(mask)
        pick = rng.choice(len(xs), min(n_samples, len(xs)), replace=False)
        ys, xs = ys[pick], xs[pick]
        _, index = tree.query(toc[ys, xs] * (bounds[1] - bounds[0]) + bounds[0])
        u, v, z = cam.project(vertices[index])
        errors.append(np.hypot(u - xs, v - ys)[z > 0])
    return float(np.median(np.concatenate(errors))) if errors else float('inf')


def run_multistart(args):
    from reconstruction.focus_find.focus_runtime import serialize_runtime_artifact
    focus_root = args.focus_root.resolve()
    runtime_dir = args.output_dir.resolve()
    if runtime_dir.exists() and any(runtime_dir.iterdir()):
        raise RuntimeError(f'output must be empty: {runtime_dir}')
    runtime_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = runtime_dir / 'prediction'
    shutil.copytree(args.prediction_dir.resolve(), prediction_dir)
    os.chdir(focus_root)
    sys.path.insert(0, str(focus_root))
    import torch
    from FOCUS.data.dataset import load_views
    from FOCUS.optim import optim as optim_module
    from FOCUS.optim.hyperparameters import OptimHyperparameters

    if args.matching_seed is not None:
        # Stability studies only. The official matcher re-seeds torch with a fixed 10 before it samples the pixels of every view
        # (FOCUS/matching/match.py, "TODO: add seed to hyperparameters"), so --optimization-seed alone never changes which pixels are
        # sampled and the fit is bit-identical. Here the matcher's reference to torch becomes a proxy whose manual_seed uses the
        # requested seed; loss, network and checkpoints are untouched. Default (None) keeps the official seed.
        from FOCUS.matching import match as match_module

        class TorchWithMatchingSeed:
            manual_seed = staticmethod(lambda seed: torch.manual_seed(args.matching_seed))

            def __getattr__(self, name):
                return getattr(torch, name)

        match_module.torch = TorchWithMatchingSeed()

    if args.match_correspondences is not None:
        # Stability studies only. The official start registers the template with a Procrustes fit on 1000 cross-view matches (FOCUS/optim/
        # optim.py::_register, hard-coded num_correspondences=1000, i.e. 333 sampled pixels per view); --num-samples-per-view only changes the
        # pixels of the later loss. Here the matcher call of _register gets ``--match-correspondences`` instead of 1000. Default (None): official.
        real_match = optim_module.match

        class MatchWithCorrespondences:
            @staticmethod
            def find_matches(views, num_correspondences, **kwargs):
                return real_match.find_matches(views, args.match_correspondences if num_correspondences == 1000 else num_correspondences, **kwargs)

            def __getattr__(self, name):
                return getattr(real_match, name)

        optim_module.match = MatchWithCorrespondences()

    started = time.time()
    keys = sorted(p.name for p in prediction_dir.iterdir() if p.is_dir())
    prior = hull_prior(prediction_dir, keys, args.bounds, args.step)
    probe = optim_module.found_model.FIND('data/find')
    template = probe.model.template_verts[0].detach().cpu().numpy()
    del probe
    template_bounds = np.stack([template.min(0), template.max(0)])
    side = footedness(prediction_dir, keys)
    starts = {'official': None}
    for flip in (False, True):
        starts[f'prior_flip{int(flip)}'] = make_start(prior, flip, mirrored=side == 'R')
    if args.force_start is not None:
        # Start-selection studies: fit only this start and select it whatever its TOC residual is (the later stages then run on it).
        starts = {args.force_start: starts[args.force_start]}
    current = {'start': None}
    official_register = optim_module._register

    def register(views, cameras, template_verts):
        if current['start'] is None:
            return official_register(views, cameras, template_verts)
        return current['start']

    optim_module._register = register
    original_constructor = optim_module.found_model.FIND
    captured = {}

    def capturing_constructor(*a, **k):
        model = original_constructor(*a, **k)
        captured['model'] = model
        return model

    results, models = {}, {}
    for name, start in starts.items():
        current['start'] = start
        np.random.seed(args.optimization_seed)
        torch.manual_seed(args.optimization_seed)
        torch.cuda.manual_seed_all(args.optimization_seed)
        out = runtime_dir / 'starts' / name
        views = load_views(prediction_dir)
        optim_module.found_model.FIND = capturing_constructor
        try:
            optim_module.optim(views, out, hyperparameters=OptimHyperparameters(num_samples_per_view=args.num_samples_per_view))
        finally:
            optim_module.found_model.FIND = original_constructor
        models[name] = captured['model']
        results[name] = dict(toc_residual_px=toc_residual(out / 'mesh.obj', prediction_dir, keys, template, template_bounds),
                             views_used=len(views))
        print(f'start {name}: TOC residual {results[name]["toc_residual_px"]:.2f} px', flush=True)
    selected = min(results, key=lambda n: results[n]['toc_residual_px'])      # with --force-start there is only one start
    official_dir = runtime_dir / 'focus_o'
    shutil.copytree(runtime_dir / 'starts' / selected, official_dir)
    record = dict(selected=selected, footedness=side, starts=results, prior={k: (v.tolist() if hasattr(v, 'tolist') else v)
                                                        for k, v in prior.items()},
                  hull_fallback=bool(prior['hull_fallback']), selected_is_official=selected == 'official', forced_start=args.force_start,
                  selection='smallest TOC reprojection residual, no ground truth', optimization_seed=args.optimization_seed,
                  matching_seed=args.matching_seed if args.matching_seed is not None else 10,
                  match_correspondences=args.match_correspondences if args.match_correspondences is not None else 1000)
    (runtime_dir / 'multistart.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    model = models[selected]
    metadata = {
        'status': 'success', 'started_at_unix': started, 'ended_at_unix': time.time(), 'python': platform.python_version(),
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'focus_root': str(focus_root),
        'prediction_mode': 'reused_predictions', 'view_count': results[selected]['views_used'],
        'official_optimizer': {'implementation': 'FOCUS.optim.optim.optim', 'loss_modified': False, 'network_modified': False,
                               'checkpoint_modified': False, 'registration': 'metric-prior multi-start (see multistart.json)',
                               'optimization_seed': args.optimization_seed, 'num_samples_per_view': args.num_samples_per_view}}
    return serialize_runtime_artifact(
        model=model, prediction_dir=prediction_dir, official_output_dir=official_dir, runtime_dir=runtime_dir,
        template_min=template_bounds[0], template_max=template_bounds[1], runtime_metadata=metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--focus-root', required=True, type=Path)
    parser.add_argument('--prediction-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--optimization-seed', type=int, default=20261010)
    parser.add_argument('--force-start', choices=['official', 'prior_flip0', 'prior_flip1'], default=None,
                        help='fit and select only this start (start-selection studies); default: all starts, smallest TOC residual')
    parser.add_argument('--match-correspondences', type=int, default=None,
                        help='cross-view matches of the official start registration (official code: 1000); stability studies only. Default (not given): official')
    parser.add_argument('--matching-seed', type=int, default=None,
                        help='seed of the pixel sampling of the official matcher; stability studies only. Default (not given): the official fixed seed 10, i.e. the official behaviour is unchanged')
    parser.add_argument('--num-samples-per-view', type=int, default=100)
    parser.add_argument('--half-width', type=float, default=105.0 / 297.0, help='sheet half width (A4 long side = 1)')
    parser.add_argument('--half-length', type=float, default=0.5)
    parser.add_argument('--hull-height', type=float, default=0.40, help='hull height above the paper (A4 long side = 1)')
    parser.add_argument('--step', type=float, default=0.012, help='hull voxel size (A4 long side = 1)')
    args = parser.parse_args(argv)
    args.bounds = ((-args.half_width, args.half_width), (-args.half_length, args.half_length), (0.0, args.hull_height))
    manifest = run_multistart(args)
    print(f'ARTIFACT_MANIFEST={manifest}', flush=True)
    print('FOCUS_FIND_RUNTIME_STATUS=SUCCESS', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
