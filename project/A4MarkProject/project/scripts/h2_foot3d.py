"""H2 on Foot3D Multiview (14 cases, the 3-view subsets, with ground truth): heel contour term against the scan (GPU).

``fit``     FOCUS-O fit of the 3 requested views of every case with the metric-prior multi-start (``focus_multistart.py``, the C5 base stage; the
            Foot3D world is metres, hull cube +-0.3 m, hull height 0.12 m as in the C2 multistart runs) that keeps the FIND latents (shape, pose,
            registration), then a TOC-only refit from that fit (control) and with the contour term (``heel`` rear 12 % or ``foot`` whole contour,
            SAM foot + ankle + leg masks of ``derived/c2_foot3d/b4_inputs/masks_sam_leg.zip``), into ``<output>/<variant>/<case>/mesh.obj`` (metres,
            dataset world frame, same format as the other Foot3D meshes).
``score``   sole-plane footprint of the fitted meshes against the scan (CPU): footprint length, heel end and toe end along the scan's foot axis
            (the principal axis of the scan vertices within 6 mm of the floor), signed errors in mm (fitted - scan, positive = longer / further out),
            for every variant.

    python scripts/run_with_memory_guard.py -- python scripts/h2_foot3d.py fit --preds outputs/c2_foot3d/preds_rot3 --data-root outputs/data/foot3d_multiview \
        --subsets <data>/derived/c2_foot3d/b4_inputs/three_view_subsets.json --masks <data>/derived/c2_foot3d/b4_inputs/masks_sam_leg.zip --output outputs/h2_foot3d
"""
# bundled initialisation weights (the FIND model loads VGG16 through torch.hub): never download into the user's cache
import os as _os
from pathlib import Path as _Path
_os.environ['TORCH_HOME'] = str(_Path(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOCUS = ROOT / 'third_party/FOCUS/FOCUS-runtime'
A = np.diag([-1.0, -1.0, 1.0])
SOLE_MM = 6.0


def vertices_of(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith('v ')])


def prepare_and_fit_focus(args, case, views):
    prediction = args.output / 'pred' / case
    if not prediction.exists():
        for view in views:
            shutil.copytree(args.preds / case / view, prediction / view)
            (prediction / view / 'extra_preds.json').write_text(json.dumps({'footedness': 'L'}))
        images = [dict(pth=f'{view}.png', **json.loads((prediction / view / 'colmap.json').read_text())) for view in views]
        (prediction / 'colmap.json').write_text(json.dumps(dict(images=images)))             # the runtime artifact copies this file as camera.json
    runtime = args.output / 'focus' / case
    if (runtime / 'artifact_manifest.json').exists():
        return runtime
    if runtime.exists():                                         # an interrupted fit (memory guard): never reused
        k = 0
        while runtime.with_name(f'{runtime.name}_killed{k}').exists():
            k += 1
        runtime.rename(runtime.with_name(f'{runtime.name}_killed{k}'))
    command = [sys.executable, '-B', str(ROOT / 'reconstruction/marked_a4_v2_chain/focus_multistart.py'), '--focus-root', str(FOCUS),
               '--prediction-dir', str(prediction), '--output-dir', str(runtime), '--half-width', '0.3', '--half-length', '0.3',
               '--hull-height', '0.12', '--step', '0.004']
    (args.output / 'logs').mkdir(parents=True, exist_ok=True)
    with (args.output / 'logs' / f'focus_{case}.log').open('w', encoding='utf-8') as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f'focus_multistart failed for {case}; see logs')
    return runtime


def refit(args, case, views, runtime, variant, region, balance):
    """TOC-only refit (``region`` None) or with the contour term; returns the mesh path."""
    import cv2
    import torch
    import trimesh
    sys.path.insert(0, str(ROOT))
    from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences
    from reconstruction.marked_a4_v2_chain.heel_term import heel_indices, heel_loss, load_heel_evidence
    out = args.output / variant / case
    if (out / 'mesh.obj').exists():
        return out / 'mesh.obj'
    os.chdir(FOCUS)
    sys.path.insert(0, str(FOCUS))
    sys.path.insert(0, str(FOCUS / 'FOCUS/utils/FOUND'))
    from FOCUS.utils.FOUND.FOUND.model import FIND
    from pytorch3d.transforms import Transform3d, axis_angle_to_matrix, euler_angles_to_matrix
    np.random.seed(20261010)
    torch.manual_seed(20261010)
    model = FIND(str(FOCUS / 'data/find')).to('cuda')
    for param in model.model.parameters():
        param.requires_grad_(False)
    for key, name in (('shapevec', 'shape.npy'), ('posevec', 'pose.npy')):
        getattr(model, key).data = torch.from_numpy(np.load(runtime / name)).cuda()[None]
    reg = torch.from_numpy(np.load(runtime / 'registration.npy')).cuda()[None]
    base_transform = Transform3d(device='cuda').scale(reg[:, 6:]).rotate(euler_angles_to_matrix(reg[:, 3:6], 'XYZ')).translate(reg[:, :3])
    manifest = json.loads((runtime / 'artifact_manifest.json').read_text())
    template = model.model.template_verts.reshape(-1, 3).detach()
    cameras, evidence = {}, []
    for view in views:
        colmap = json.loads((args.output / 'pred' / case / view / 'colmap.json').read_text())
        k = np.array([[colmap['f'], 0, colmap['cx']], [0, colmap['f'], colmap['cy']], [0, 0, 1.0]])
        r, t = A @ np.array(colmap['R'], float), A @ np.array(colmap['T'], float).reshape(3)
        cameras[view] = dict(K=k.tolist(), rotation=r.tolist(), translation=t.tolist())
        folder = args.output / 'pred' / case / view
        mask = cv2.imread(str(folder / 'mask.png'), cv2.IMREAD_UNCHANGED)
        if ((mask[..., 0] if mask.ndim == 3 else mask) > 0).mean() < 0.02:     # the official loader drops views below 2 %: no TOC evidence there
            continue
        objects, pixels, _ = decode_toc_correspondences(folder / 'toc.png', folder / 'mask.png', np.array(manifest['find_template_bounds']['min']),
                                                        np.array(manifest['find_template_bounds']['max']), max_points=1000)
        evidence.append((torch.from_numpy(objects.astype(np.float32)).cuda(), torch.from_numpy(pixels.astype(np.float32)).cuda(),
                         torch.tensor(r, dtype=torch.float32, device='cuda'), torch.tensor(t, dtype=torch.float32, device='cuda'),
                         torch.tensor(k, dtype=torch.float32, device='cuda')))
    variable = torch.nn.Parameter(torch.zeros(7, device='cuda'))            # axis-angle, translation, log scale about the mesh centre
    all_points = torch.cat([x[0] for x in evidence])[None]
    with torch.no_grad():
        raw = model.model(template[None], shapevec=model.shapevec, posevec=model.posevec, texvec=model.texvec)
        initial = base_transform.transform_points(template[None] + raw['disp'])[0]
    center = initial.median(0).values

    def fitted(points):
        res = model.model(points, shapevec=model.shapevec, posevec=model.posevec, texvec=model.texvec)
        xyz = base_transform.transform_points(points + res['disp'])[0]
        return (xyz - center) * variable[6].exp() @ axis_angle_to_matrix(variable[:3]).T + center + variable[3:6]

    heel_evidence, heel_idx, weight = None, None, 0.0
    if region is not None:
        heel_idx = torch.from_numpy(heel_indices(template.cpu().numpy(), region)).cuda()
        heel_evidence = load_heel_evidence(args.masks, case, dict(views=cameras), views, initial[heel_idx].cpu().numpy(), 'cuda', 30)
    optimizer = torch.optim.Adam([model.shapevec, model.posevec, variable], lr=.001)
    history = []
    for step in range(args.iterations):
        optimizer.zero_grad()
        xyz = fitted(all_points)
        data, offset = torch.zeros((), device='cuda'), 0
        for points, observed, r, t, k in evidence:
            n = len(points)
            cam = xyz[offset:offset + n] @ r.T + t
            offset += n
            uv = cam[:, :2] / cam[:, 2, None] @ k[:2, :2].T + k[:2, 2]
            err = (uv - observed) * cam[:, 2, None] / k[0, 0] * 1000.       # transverse ray error in mm (world in metres)
            data += torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=3.)
        loss = data
        heel_value = torch.zeros((), device='cuda')
        if heel_evidence is not None:
            heel_value, _ = heel_loss(fitted(template[None]), heel_idx, heel_evidence)
            if step == 0:
                parameters = [model.shapevec, model.posevec, variable]
                g_data = torch.autograd.grad(loss, parameters, retain_graph=True)
                g_heel = torch.autograd.grad(heel_value, parameters, retain_graph=True)
                norm = lambda gs: float(torch.sqrt(sum((g ** 2).sum() for g in gs)))
                weight = balance * norm(g_data) / max(norm(g_heel), 1e-12)
            loss = loss + weight * heel_value
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.iterations - 1:
            history.append(dict(iteration=step, data_loss=float(data.detach()), heel_loss=float(heel_value.detach())))
    with torch.no_grad():
        final = fitted(template[None]).cpu().numpy()
    faces = np.array([[int(p.split('/')[0]) - 1 for p in line.split()[1:4]] for line in open(runtime / 'focus_o/mesh.obj') if line.startswith('f ')])
    out.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(final, faces, process=False).export(out / 'mesh.obj')
    (out / 'result.json').write_text(json.dumps(dict(variant=variant, region=region, balance=balance, heel_weight=weight, history=history,
                                                     iterations=args.iterations, views=views), indent=1), encoding='utf-8')
    return out / 'mesh.obj'


def fit(args):
    subsets = json.loads(args.subsets.read_text())
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in sorted(subsets):
        if args.cases and case not in args.cases:
            continue
        views = subsets[case]['requested']
        runtime = prepare_and_fit_focus(args, case, views)
        for variant, region in (('control', None), ('heel', 'heel'), ('foot', 'foot')):
            if (args.output / variant / case / 'mesh.obj').exists():
                continue
            command = [sys.executable, '-B', str(Path(__file__).resolve()), 'refit-one', '--preds', str(args.preds), '--data-root', str(args.data_root),
                       '--subsets', str(args.subsets), '--masks', str(args.masks), '--output', str(args.output), '--balance', str(args.balance),
                       '--iterations', str(args.iterations), '--case', case, '--variant', variant] + (['--region', region] if region else [])
            code = subprocess.run(command, cwd=ROOT).returncode          # one process per refit: the memory (FIND model, CUDA context) is freed after each
            if code:
                raise RuntimeError(f'refit {variant} of {case} failed (exit {code})')
        print(f'{case}: done, {time.time() - started:.0f}s', flush=True)


def refit_one(args):
    views = json.loads(args.subsets.read_text())[args.case]['requested']
    refit(args, args.case, views, args.output / 'focus' / args.case, args.variant, args.region, args.balance if args.region else 0.0)


def footprint(v):
    sole = v[v[:, 2] <= v[:, 2].min() + SOLE_MM / 1000.0]
    xy = sole[:, :2]
    centre = xy.mean(0)
    axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    t = (xy - centre) @ axis
    p = (xy - centre) @ np.array([-axis[1], axis[0]])
    edges = np.linspace(np.percentile(t, 0.2), np.percentile(t, 99.8), 11)
    width = [float(p[(t >= a) & (t < b)].max() - p[(t >= a) & (t < b)].min()) if ((t >= a) & (t < b)).sum() > 3 else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    return dict(centre=centre, axis=axis if int(np.argmax(width)) >= 5 else -axis)


def ends(v, ref):
    sole = v[v[:, 2] <= v[:, 2].min() + SOLE_MM / 1000.0]
    t = (sole[:, :2] - ref['centre']) @ ref['axis']
    return float(np.percentile(t, 0.2)) * 1000, float(np.percentile(t, 99.8)) * 1000


def score(args):
    rows, variants = {}, ['control', 'heel', 'foot']
    for case_dir in sorted(p for p in (args.data_root).iterdir() if p.is_dir() and p.name.isdigit()):
        case = case_dir.name
        gt = vertices_of(case_dir / 'mesh.obj')
        ref = footprint(gt)
        heel_gt, toe_gt = ends(gt, ref)
        for variant in variants:
            path = args.output / variant / case / 'mesh.obj'
            if not path.exists():
                continue
            heel, toe = ends(vertices_of(path), ref)
            rows.setdefault(case, {})[variant] = dict(length_error=(toe - heel) - (toe_gt - heel_gt), heel_error=heel_gt - heel, toe_error=toe - toe_gt)
    lines = ['| 例 | ' + ' | '.join(f'{v} 长度 / 后跟 / 趾端误差 (mm)' for v in variants) + ' |', '|---|' + '---|' * len(variants)]
    for case, r in rows.items():
        lines.append(f'| {case} | ' + ' | '.join(' / '.join(f"{r[v][k]:+.1f}" for k in ('length_error', 'heel_error', 'toe_error')) if v in r else '' for v in variants) + ' |')
    lines += ['', '| 变体 | 例数 | 长度误差 中位 / MAE | 后跟误差 中位 / MAE | 趾端误差 中位 / MAE |', '|---|---:|---|---|---|']
    for v in variants:
        sel = [r[v] for r in rows.values() if v in r]
        if sel:
            lines.append(f'| {v} | {len(sel)} | ' + ' | '.join(f"{np.median([s[k] for s in sel]):+.1f} / {np.mean(np.abs([s[k] for s in sel])):.1f}" for k in ('length_error', 'heel_error', 'toe_error')) + ' |')
    (args.output / 'h2_foot3d_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (args.output / 'h2_foot3d_scores.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print('\n'.join(lines))


SPEC_KEYS = ('FL', 'FW', 'BG', 'IG_GB')


def score_spec(args):
    """Signed errors (fitted - scan, mm) of FL, FW, BG, IG_GB of the specification v2.4 prototype for every variant (CPU)."""
    sys.path.insert(0, str(args.prototype))
    from foot_measure import DEFAULTS, measure_foot, measurement_points
    from objio import load_obj
    sources = dict(focus_o=lambda c: args.output / 'focus' / c / 'focus_o/mesh.obj', control=lambda c: args.output / 'control' / c / 'mesh.obj',
                   heel=lambda c: args.output / 'heel' / c / 'mesh.obj', foot=lambda c: args.output / 'foot' / c / 'mesh.obj')
    rows = {}
    for case_dir in sorted(p for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit()):
        case = case_dir.name
        v, f = load_obj(str(case_dir / 'mesh.obj'))
        v = v * 1000.0
        points = measurement_points(v, f, DEFAULTS['resample_h'], DEFAULTS['contact_q'])
        truth = measure_foot(v, f, points=points)
        side = 'left' if truth['medial_sign'] == -1 else 'right'                    # inferred once from the scan, as in run_foot3d.py
        truth = measure_foot(v, f, footedness=side, points=points)
        for name, path_of in sources.items():
            path = path_of(case)
            if not path.exists():
                continue
            vf, ff = load_obj(str(path))
            try:
                m = measure_foot(vf * 1000.0, ff, footedness=side)
                rows.setdefault(case, {})[name] = {k: float(m[k]) - float(truth[k]) for k in SPEC_KEYS}
            except Exception as error:                                              # a mesh the specification cannot measure is reported, not hidden
                rows.setdefault(case, {})[name] = dict(error=str(error)[:200])
    names = list(sources)
    lines = ['| 变体 | 例数 | ' + ' | '.join(f'{k} 误差 中位 / MAE / sd (mm)' for k in SPEC_KEYS) + ' |', '|---|---:|' + '---|' * len(SPEC_KEYS)]
    for name in names:
        sel = [r[name] for r in rows.values() if name in r and 'error' not in r[name]]
        if sel:
            lines.append(f'| {name} | {len(sel)} | ' + ' | '.join(
                f"{np.median([x[k] for x in sel]):+.1f} / {np.mean(np.abs([x[k] for x in sel])):.1f} / {np.std([x[k] for x in sel], ddof=1):.1f}" for k in SPEC_KEYS) + ' |')
    lines += ['', '| 例 | ' + ' | '.join(f'{n}: FL / FW / BG / IG_GB' for n in names) + ' |', '|---|' + '---|' * len(names)]
    for case, r in rows.items():
        lines.append(f'| {case} | ' + ' | '.join(' / '.join(f"{r[n][k]:+.1f}" for k in SPEC_KEYS) if n in r and 'error' not in r[n] else '-' for n in names) + ' |')
    table = chr(10).join(lines)
    (args.output / 'h2_foot3d_spec_table.md').write_text(table + chr(10), encoding='utf-8')
    (args.output / 'h2_foot3d_spec_errors.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(table)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='task', required=True)
    for name in ('fit', 'refit-one', 'score', 'score-spec'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--data-root', type=Path, required=True)
    sub.choices['score-spec'].add_argument('--prototype', type=Path, required=True, help='folder with foot_measure.py and objio.py (spec v2.4 prototype)')
    for name in ('fit', 'refit-one'):
        f = sub.choices[name]
        f.add_argument('--preds', type=Path, required=True)
        f.add_argument('--subsets', type=Path, required=True)
        f.add_argument('--masks', type=Path, required=True)
        f.add_argument('--balance', type=float, default=0.5)
        f.add_argument('--iterations', type=int, default=1000)
    sub.choices['fit'].add_argument('--cases', nargs='*', default=None)
    one = sub.choices['refit-one']
    one.add_argument('--case', required=True)
    one.add_argument('--variant', required=True)
    one.add_argument('--region', choices=['heel', 'foot'], default=None)
    args = parser.parse_args()
    {'fit': fit, 'refit-one': refit_one, 'score': score, 'score-spec': score_spec}[args.task](args)


if __name__ == '__main__':
    main()
