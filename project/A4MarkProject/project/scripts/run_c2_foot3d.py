"""C2: reproduce FOCUS-O (prediction + fitting) and the FOUND fitting stage on Foot3D Multiview.

For every case (``outputs/data/foot3d_multiview/<case>``) and view subset (``three``: the 3 cameras with maximal
angular separation, same rule as 5b; ``all``: every view):

  focus_o  official FOCUS TOC predictor on the images rotated by ``--rot`` quarter turns (3 = clockwise, foot
           horizontal, the 5f result; outputs are brought back to the original frame and written in the official
           per-view PNG format), then the official FOCUS-O optimisation (FIND fitted to the TOC images, ground-truth
           cameras of the dataset).
  found    the official FOUND fitting stage (FIND fitted to the dataset's own ``norm_found`` predictions and
           keypoints; the FOUND normal-network weights are not public, so this is NOT the full FOUND pipeline).

The meshes are written to ``<output>/meshes/<method>_<subset>/<case>/mesh.obj`` (metres, FIND frame, like
``paper_fits``) for the Chamfer / size evaluation (CPU, done elsewhere). One process, sequential; an existing
``mesh.obj`` is skipped (resumable); a half-finished directory is renamed ``*_killed`` and redone.

    python scripts/run_with_memory_guard.py -- python scripts/run_c2_foot3d.py --data-root outputs/data/foot3d_multiview \
        --find-nfap outputs/data/find_nfap --output outputs/c2_foot3d --rot 3
"""
import argparse
import contextlib
import gc
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
f3d = importlib.import_module('eval_roi_ablation_foot3d')        # FOCUS paths, load_model, three_view_subset
ROOT = f3d.ROOT
FOCUS_RT = ROOT / 'third_party/FOCUS/FOCUS-runtime'
from reconstruction.roi_crop.tta import rotate_image, unrotate_map, unrotate_normals  # noqa: E402

TOC_UNC_VMAX = 0.05          # same constants as FOCUS/toc_prediction/predict.py
NORM_UNC_VMAX = 45.0


def peak_working_set_gb():
    """Peak working set of this process (Windows), GB."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32, psapi = ctypes.WinDLL('kernel32'), ctypes.WinDLL('psapi')
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.PeakWorkingSetSize / 2 ** 30


@contextlib.contextmanager
def chdir(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def stem(name):
    return os.path.splitext(name)[0]


@torch.no_grad()
def predict_view(model, device, image_rgb, rot):
    """One image (H x W x 3 uint8, original frame) -> official-format maps in the original frame."""
    from FOCUS.utils import mask as mask_utils
    from FOCUS.utils import normals as normals_utils
    x = torch.from_numpy(rotate_image(image_rgb, rot) / 255.0).float().permute(2, 0, 1)[None].to(device)
    p = model(x)

    def back(t):                                                    # (1, C, h, w) -> (C, H, W) original frame
        return unrotate_map(t[0].cpu().numpy().transpose(1, 2, 0), rot).transpose(2, 0, 1)

    hm = back(p['hm'])
    mask = mask_utils.largest_island_only(hm[0] > 0.5)[None]
    norm_xyz = unrotate_normals(p['norm_xyz'][0].cpu().numpy().transpose(1, 2, 0), rot).transpose(2, 0, 1)
    alpha = normals_utils.kappa_to_alpha(back(p['norm_unc']))
    toc_std = back(torch.exp(p['TOC_unc_log_var']) ** 0.5) / TOC_UNC_VMAX
    return dict(rgb=image_rgb.transpose(2, 0, 1) / 255.0, mask=hm * mask, toc=back(p['TOC']) * mask,
                normal=(norm_xyz + 1.0) / 2.0 * mask, norm_unc=np.repeat(alpha, 3, axis=0) / NORM_UNC_VMAX * mask,
                toc_unc=toc_std * mask), mask[0], norm_xyz, alpha


def write_view(folder, files, camera, image):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        data = data.transpose(1, 2, 0)
        cv2.imwrite(str(folder / f'{name}.png'), (cv2.cvtColor(data.astype(np.float32), cv2.COLOR_RGB2BGR) * 255).astype(np.uint8))
    calibration = dict(R=image['R'], T=image['T'], C=image['C'], cx=camera['cx'], cy=camera['cy'], f=camera['f'],
                       width=camera['width'], height=camera['height'])
    (folder / 'colmap.json').write_text(json.dumps(calibration), encoding='utf-8')


def prepare_case(model, device, root, case, rot, pred_dir, save_normals):
    """Predictions for every view of a case in the official per-view folder layout (skipped if present)."""
    colmap = json.loads((root / 'colmap.json').read_text())
    camera, images = colmap['camera'], colmap['images']
    done = pred_dir / case / '.done'
    if not done.exists():
        for image in images:
            key = stem(image['pth'])
            rgb = cv2.cvtColor(cv2.imread(str(root / 'rgb' / image['pth'])), cv2.COLOR_BGR2RGB)
            files, _, norm_xyz, alpha = predict_view(model, device, rgb, rot)
            write_view(pred_dir / case / key, files, camera, image)
            if save_normals:
                np.savez_compressed(pred_dir / case / key / 'normals.npz', norm_xyz=norm_xyz.astype(np.float16),
                                    alpha=alpha.astype(np.float16))
        done.write_text('ok')
    subset3, separation = f3d.three_view_subset(images)
    keys = [stem(im['pth']) for im in images]
    return dict(all=keys, three=[keys[i] for i in subset3]), float(separation)


def fresh_dir(path):
    """Directory for a new fit; a leftover half-finished one is renamed, never reused."""
    if path.exists():
        if (path / 'mesh.obj').exists():
            return None
        n = 0
        while (path.parent / f'{path.name}_killed{n}').exists():
            n += 1
        path.rename(path.parent / f'{path.name}_killed{n}')
    path.mkdir(parents=True)
    return path


def free_memory_without_changing_results():
    """Official FOCUS-O keeps one KD-tree per view and every per-view array for the whole run (about 3.5 GB for
    48 views). Free what is no longer read; the numbers are untouched.

    * ``match.nearest_neighbour_match`` builds ``view.toc_nn`` once per view and never uses it again.
    * after ``optim._register`` the optimisation only reads ``mask``, ``toc_rgb``, ``toc_unc`` and the camera.
    """
    from FOCUS.data import dataset
    from FOCUS.matching import match
    from FOCUS.optim import optim
    if getattr(match, '_c2_patched', False):
        return
    original_match, original_register = match.nearest_neighbour_match, optim._register
    original_load_view = dataset.load_view

    def load_view(directory):
        """FOCUS-O only needs the TOC maps and the mask: the registration stores (but never uses) rgb, normals and
        normal uncertainty of the sampled pixels, so those big per-view arrays become read-only zero views."""
        view = original_load_view(directory)
        height, width = view.mask.shape
        zeros3 = np.broadcast_to(np.zeros((1, 1, 3), np.float32), (height, width, 3))
        zeros1 = np.broadcast_to(np.zeros((1, 1, 1), np.float32), (height, width, 1))
        view.rgb = view.norm_rgb = view.norm_xyz = view.normal_world = zeros3
        view.norm_unc = zeros1
        return view
    dataset.load_view = load_view

    def nearest_neighbour_match(view, *args, **kwargs):
        result = original_match(view, *args, **kwargs)
        view._nn = None
        return result

    def register(views, *args, **kwargs):
        result = original_register(views, *args, **kwargs)
        for view in views:
            view._nn = view.rgb = view.norm_rgb = view.norm_xyz = view.normal_world = view.norm_unc = None
        gc.collect()
        return result

    match.nearest_neighbour_match, optim._register, match._c2_patched = nearest_neighbour_match, register, True


def run_focus_o(pred_dir, case, keys, work, mesh_out):
    """Official FOCUS-O on the chosen views (copies of the per-view prediction folders)."""
    from FOCUS.data.dataset import load_views
    from FOCUS.optim import optim
    from FOCUS.optim.hyperparameters import OptimHyperparameters
    if not os.environ.get('C2_NO_MEMORY_PATCH'):                     # set only to verify that the patch changes nothing
        free_memory_without_changing_results()
    folder = fresh_dir(work)
    if folder is None:
        return None
    for key in keys:
        shutil.copytree(pred_dir / case / key, folder / key, ignore=shutil.ignore_patterns('normals.npz'))
    torch.manual_seed(0)
    np.random.seed(0)
    started = time.time()
    with chdir(FOCUS_RT):
        views = load_views(folder)
        optim.optim(views, folder, hyperparameters=OptimHyperparameters(is_world_space=True))
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(folder / 'mesh.obj', mesh_out)
    return dict(seconds=time.time() - started, n_views=len(views), views=[v.key for v in views])


def run_found(data_root_case, find_nfap, keys, work, mesh_out, subset):
    """Official FOUND fitting stage (FIND to the dataset's norm_found predictions + keypoints)."""
    from FOUND import fit as found_fit
    from FOUND.data import FootScanDataset
    from FOUND.utils.args import FitArgs
    folder = fresh_dir(work)
    if folder is None:
        return None
    original = FootScanDataset.restrict_views
    if subset:
        FootScanDataset.restrict_views = lambda self, n: setattr(self, 'idxs', [i for i in self.idxs if i in keys])
    argv = ['fit.py', '--exp_name', 'fit', '--data_folder', str(data_root_case), '--rgb_folder', 'rgb',
            '--norm_folder', 'norm_found', '--norm_unc_folder', 'norm_found_unc', '--find_pth', str(find_nfap)]
    if subset:
        argv += ['--restrict_num_views', str(len(keys))]
    previous_argv = sys.argv
    torch.manual_seed(0)
    np.random.seed(0)
    started = time.time()
    try:
        sys.argv = argv
        args = FitArgs().parse()
        with chdir(folder):
            found_fit.main(args)
    finally:
        sys.argv = previous_argv
        FootScanDataset.restrict_views = original
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(folder / 'exp/fit/fit_01.obj', mesh_out)
    return dict(seconds=time.time() - started, n_views=len(keys) if subset else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--find-nfap', type=Path, required=True, help='FOUND FIND model directory (find_nfap)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rot', type=int, default=3, choices=[0, 1, 2, 3])
    parser.add_argument('--methods', nargs='*', default=['focus_o', 'found'], choices=['focus_o', 'found'])
    parser.add_argument('--subsets', nargs='*', default=['three', 'all'], choices=['three', 'all'])
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--save-normals', action='store_true', help='keep FOCUS normals/alpha (for E5)')
    parser.add_argument('--tag', default='', help='suffix for the mesh folders, e.g. _rot1')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    model, digest = f3d.load_model(device)
    cases = sorted(p.name for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    pred_dir = args.output / f'preds_rot{args.rot}'
    log_path = args.output / f'runs{args.tag}.jsonl'
    started = time.time()
    plan = {}
    for case in cases:                                              # stage 1: predictions (predictor resident)
        plan[case], separation = prepare_case(model, device, args.data_root / case, case, args.rot, pred_dir,
                                              args.save_normals)
        print(f'case {case}: predictions ready ({len(plan[case]["all"])} views, 3-view subset {plan[case]["three"]}, '
              f'min separation {separation:.0f} deg) {time.time() - started:.0f}s, '
              f'peak working set {peak_working_set_gb():.2f} GB', flush=True)
    del model                                                       # stage 2: fits (predictor freed first)
    gc.collect()
    torch.cuda.empty_cache()
    print(f'predictions done; peak working set {peak_working_set_gb():.2f} GB', flush=True)
    for case in cases:
        for method in args.methods:
            for subset in args.subsets:
                name = f'{method}_{subset}{args.tag}'
                mesh_out = args.output / 'meshes' / name / case / 'mesh.obj'
                work = args.output / 'work' / name / case
                keys = plan[case][subset]
                if method == 'focus_o':
                    info = run_focus_o(pred_dir, case, keys, work, mesh_out)
                else:
                    info = run_found(args.data_root / case, args.find_nfap, keys, work, mesh_out, subset == 'three')
                if info is None:
                    print(f'  {case} {name}: exists, skipped', flush=True)
                    continue
                info.update(case=case, method=method, subset=subset, rot=args.rot, checkpoint_sha256=digest,
                            peak_working_set_gb=peak_working_set_gb())
                with log_path.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(info) + chr(10))
                print(f'  {case} {name}: {info["seconds"]:.0f}s, peak working set so far '
                      f'{info["peak_working_set_gb"]:.2f} GB, {time.time() - started:.0f}s total', flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    print('done', f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()
