"""MVP (scheme A, minimal version): FIND refit of one start with the B4 interval constraints on FL and FW (GPU).

Objective f_shape = the refit objective of the C5 chain (``refit_marked_a4_v2_find.py``: Huber ray error of the TOC correspondences + 10 x paper
non-penetration / contact terms; no new term, no normal term), minimised over the FIND shape / pose latents and the rigid + scale correction. With a B4
result the constraints ``lo_j <= M_j(theta) <= hi_j`` (spec 2.1 / 2.2, ``reconstruction/mvp/b4_io.py``) are added by an augmented Lagrangian with an outer loop of
at most five rounds (spec 2.4): per round the exact specification measurement (``measure_foot`` of the prototype) fixes the landmark bands and the soft bias
delta_j, the inner solve runs the chain's 1000 Adam steps on f_shape + penalty(M_soft + delta), the multipliers are updated from the exact measurement afterwards.
Without B4 (missing, bounds only for every size, mask anomaly) there is one round without constraint: the plain C5 refit.

    python scripts/mvp_fit.py --base-run <run>/base --contact-run <run>/contact --output-dir <out> --b4 direct_measurements.json
"""
# Bundled initialisation weights: never download into the user's cache.
import os as _os
from pathlib import Path as _Path
_os.environ['TORCH_HOME'] = str(_Path(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.phase5_non_metric_reconstruction.non_metric_camera import decode_toc_correspondences  # noqa: E402
from reconstruction.focus_find.validator import load_obj  # noqa: E402
from reconstruction.marked_a4.geometry import VIEWS  # noqa: E402
from reconstruction.mvp.augmented_lagrangian import AugmentedLagrangian  # noqa: E402
from reconstruction.mvp.b4_io import TAU, parse_b4  # noqa: E402
from reconstruction.mvp.girth_io import parse_girth  # noqa: E402
from reconstruction.mvp.heel_pin import parse_heel_pin  # noqa: E402
from reconstruction.mvp.soft_measure import TAU_SOFT_MM, deltas, exact_context, import_prototype, soft_sizes  # noqa: E402

NATIVE_TO_MM = 297.0
TOLERANCE_MM = 0.05
F_SHAPE_RELATIVE_CHANGE = 1e-3


def oriented_faces(vertices, faces):
    """Faces with an outward winding (a right foot is a mirrored left-foot template)."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    return faces[:, ::-1].copy() if mesh.volume < 0 else faces


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-run', type=Path, required=True)
    p.add_argument('--contact-run', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--b4', type=Path, default=None, help='direct_measurements.json; missing = plain refit')
    p.add_argument('--footedness', choices=['left', 'right'], default=None, help='default: from base/focus_runtime/multistart.json')
    p.add_argument('--prototype', type=Path, default=None, help='folder of the specification prototype (default: the committed version)')
    p.add_argument('--k', type=float, default=1.0, help='kappa_j = min(tau_j, k * sigma_nonshared_j)')
    p.add_argument('--kappa-source', choices=['nonshared', 'with_pose', 'with_model'], default='nonshared',
                   help='non-shared sigma of kappa: nonshared.rss (spec), or the conservative variants with the pose / the Foot3D model proxy')
    p.add_argument('--interval-mode', choices=['mc', 'geo'], default='mc',
                   help='mc: m +- kappa cut by the MC 95 %% interval [L, U] (tight, spec reading); geo: [m - h, m + h] cut by the geometric hard bounds only, h = max(kappa, --min-half-width)')
    p.add_argument('--min-half-width', type=float, default=0.75)
    p.add_argument('--inner-iterations', type=int, default=1000)
    p.add_argument('--outer-max', type=int, default=5)
    p.add_argument('--tau-soft', type=float, default=TAU_SOFT_MM)
    p.add_argument('--refresh', type=int, default=100, help='re-measure (bands and soft bias) every this many inner steps; 0 = once per outer round')
    p.add_argument('--margin-fraction', type=float, default=0.2, help='the inner penalty aims at the interval shrunk by this fraction of kappa (numerical safety margin)')
    p.add_argument('--start-id', default=None, help='name of the start (record only)')
    p.add_argument('--girth-ground', choices=['contact', 'scene'], default='contact', help='floor of the girth sections: the plantar contact plane of the fit (default) or the scene floor z = 0')
    p.add_argument('--girth-targets', type=Path, default=None, help='second version (spec 9): JSON of one case of mvp_girth_targets.json (planes.BG / planes.IG_GB: G_hat, kappa_G); the girths join FL and FW as interval constraints')
    p.add_argument('--view-weights', type=float, nargs=3, default=[1., 1., 1.], metavar=('TOP', 'MEDIAL', 'LATERAL'))
    p.add_argument('--heel-pin', type=Path, default=None, help='H1 V3-1: JSON of one case {axis_b4, s_hat, sigma_nonshared}: the along-axis coordinate of the pternion of the mesh is constrained to s_hat +- max(k sigma, min half width)')
    p.add_argument('--heel-k', type=float, default=2.0, help='H1 V3-1: kappa_h = heel-k * sigma_B4,heel (decision thread 2026-10-23: 2 where the plan names no value); the FL / FW constraints keep --k')
    p.add_argument('--heel-toc-scale', type=float, default=1.0, help='H1 V3-4: sigma multiplier of the TOC correspondences in the heel region (1 = official); the ray error of those points is divided by it')
    p.add_argument('--heel-toc-fraction', type=float, default=0.15, help='H1 V3-4: heel region = the rear fraction of the template along its long axis (x)')
    p.add_argument('--core-projection', action='store_true', help='H1: final feasibility projection - after the returned round is chosen, FL and FW are brought strictly inside their intervals (violation <= 0, no tolerance) '
                   'by extra steps on those two constraints alone (the heel pin and the girths give way); off = the frozen behaviour')
    p.add_argument('--projection-rounds', type=int, default=20, help='core projection: at most this many rounds (each: --projection-steps Adam steps, then one exact measurement)')
    p.add_argument('--projection-steps', type=int, default=50)
    p.add_argument('--projection-lr', type=float, default=.0005)
    args = p.parse_args()
    started = time.time()
    base, contact, out = args.base_run.resolve(), args.contact_run.resolve(), args.output_dir.resolve()
    if out.exists():
        raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    side = args.footedness or {'L': 'left', 'R': 'right'}[json.loads((base / 'focus_runtime/multistart.json').read_text(encoding='utf-8'))['footedness']]
    prototype = import_prototype(args.prototype)
    b4_data = json.loads(args.b4.read_text(encoding='utf-8')) if args.b4 else None
    constraints = parse_b4(b4_data, args.k, kappa_source=args.kappa_source, interval_mode=args.interval_mode, min_half_width=args.min_half_width)
    constrained = {n: c for n, c in constraints['sizes'].items() if constraints['status'] == 'ok' and c.mode in ('point', 'bounds')}
    girth = parse_girth(json.loads(args.girth_targets.read_text(encoding='utf-8'))) if args.girth_targets else dict(constraints={}, flags=[])
    girth_constrained = dict(girth['constraints'])
    heel = parse_heel_pin(json.loads(args.heel_pin.read_text(encoding='utf-8')), args.heel_k, args.min_half_width) if args.heel_pin else dict(constraints={}, axis=None, flags=[])
    if heel['constraints'] and 'FL' in constraints['sizes'] and constraints['sizes']['FL'].mode != 'point':      # the heel end belongs to B4's FL fit: no point estimate of FL = none of the heel end
        heel = dict(constraints={}, axis=heel['axis'], flags=list(heel['flags']) + ['mvp_heel_pin_dropped:b4_fl_bounds_only'])
    heel_constrained = dict(heel['constraints'])
    secondary = {**girth_constrained, **heel_constrained}        # constraints that rank after FL / FW (girths, the heel pin)
    core_names = tuple(constrained)                              # FL / FW: the constraints that must never give way to a girth or to the heel pin
    constrained = {**constrained, **secondary}
    names = ('FL', 'FW', *secondary)                             # exact sizes that are recorded every round
    intervals = {n: (c.lo, c.hi) for n, c in constrained.items()}
    al = AugmentedLagrangian({n: c.scale() for n, c in constrained.items()}) if constrained else None

    focus = ROOT / 'third_party/FOCUS/FOCUS-runtime'
    os.chdir(focus)
    sys.path.insert(0, str(focus))
    sys.path.insert(0, str(focus / 'FOCUS/utils/FOUND'))
    from FOCUS.utils.FOUND.FOUND.model import FIND
    from pytorch3d.transforms import Transform3d, axis_angle_to_matrix, euler_angles_to_matrix
    np.random.seed(20261010)
    torch.manual_seed(20261010)
    torch.cuda.manual_seed_all(20261010)
    model = FIND(str(focus / 'data/find')).to('cuda')
    for param in model.model.parameters():
        param.requires_grad_(False)
    for key, filename in [('shapevec', 'shape.npy'), ('posevec', 'pose.npy')]:
        getattr(model, key).data = torch.from_numpy(np.load(base / 'focus_runtime' / filename)).cuda()[None]
    reg = torch.from_numpy(np.load(base / 'focus_runtime/registration.npy')).cuda()[None]
    base_transform = Transform3d(device='cuda').scale(reg[:, 6:]).rotate(euler_angles_to_matrix(reg[:, 3:6], 'XYZ')).translate(reg[:, :3])
    vertices, faces = load_obj(base / 'candidate_mm.obj')
    center = torch.from_numpy(np.median(vertices, axis=0).astype(np.float32) / NATIVE_TO_MM).cuda()
    correction = np.array(json.loads((contact / 'result.json').read_text())['refinement_parameters'])
    correction[3:6] /= NATIVE_TO_MM
    variable = torch.nn.Parameter(torch.from_numpy(correction.astype(np.float32)).cuda())
    template = model.model.template_verts.reshape(-1, 3).detach()
    soleidx = np.unique(faces[np.load(focus / 'data/find/templ_sole_faces.npy')])
    support_idx = np.unique(np.r_[np.linspace(0, len(template) - 1, 5000).astype(int), soleidx])
    supports = template[torch.from_numpy(support_idx).cuda()]
    along = vertices[support_idx][:, 1]
    groups = [np.flatnonzero((along >= np.quantile(along, lo)) & (along <= np.quantile(along, hi))) for lo, hi in ((0, .25), (.65, .92))]
    artifact = json.loads((base / 'focus_runtime/artifact_manifest.json').read_text())
    cameras = json.loads((base / 'camera_estimate.json').read_text())
    evidence = []
    template_min, template_max = np.array(artifact['find_template_bounds']['min']), np.array(artifact['find_template_bounds']['max'])
    heel_x_limit = template_min[0] + args.heel_toc_fraction * (template_max[0] - template_min[0])
    for view in VIEWS:
        folder = base / 'predictor/prediction' / view
        objects, pixels, _ = decode_toc_correspondences(folder / 'toc.png', folder / 'mask.png', np.array(artifact['find_template_bounds']['min']),
                                                        np.array(artifact['find_template_bounds']['max']), max_points=1000)
        c = cameras['views'][view]
        point_weight = np.where(objects[:, 0] <= heel_x_limit, 1.0 / args.heel_toc_scale, 1.0).astype(np.float32)      # V3-4: sigma x scale in the heel region = the ray error divided by the scale
        evidence.append((torch.from_numpy(objects.astype(np.float32)).cuda(), torch.from_numpy(pixels.astype(np.float32)).cuda(),
                         torch.tensor(c['rotation'], device='cuda'), torch.tensor(c['translation'], device='cuda'), torch.tensor(c['K'], device='cuda'),
                         torch.from_numpy(point_weight).cuda()))
    all_points = torch.cat([x[0] for x in evidence] + [supports])[None]

    def fitted(points):
        res = model.model(points, shapevec=model.shapevec, posevec=model.posevec, texvec=model.texvec)
        xyz = base_transform.transform_points(points + res['disp'])[0]
        return (xyz - center) * variable[6].exp() @ axis_angle_to_matrix(variable[:3]).T + center + variable[3:6]

    with torch.no_grad():                                  # the low-level evaluation must reproduce the stored official vertex order
        raw = model.model(template[None], shapevec=model.shapevec, posevec=model.posevec, texvec=model.texvec)
        baseline = base_transform.transform_points(template[None] + raw['disp'])[0].cpu().numpy() * NATIVE_TO_MM
        if float(np.max(np.linalg.norm(baseline - vertices, axis=1))) > .02:
            raise ValueError('FIND evaluation/topology differs from the official mesh')

    def current_mesh():
        with torch.no_grad():
            tensor = fitted(template[None]) * NATIVE_TO_MM
        return tensor, tensor.cpu().numpy().astype(np.float64)

    def measure():
        tensor, numpy_vertices = current_mesh()
        context = exact_context(numpy_vertices, oriented_faces(numpy_vertices, faces), side, prototype, tuple(girth_constrained), args.girth_ground, heel_axis=heel['axis'])
        return context, tensor

    def f_shape_terms():
        xyz = fitted(all_points)
        data, offset = torch.zeros((), device='cuda'), 0
        for view_index, (points, observed, r, t, k, point_weight) in enumerate(evidence):
            n = len(points)
            own = xyz[offset:offset + n]
            offset += n
            cam = own @ r.T + t
            uv = cam[:, :2] / cam[:, 2, None] @ k[:2, :2].T + k[:2, 2]
            err = (uv - observed) * cam[:, 2, None] / k[0, 0] * NATIVE_TO_MM * point_weight[:, None]
            data += args.view_weights[view_index] * torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=3.)
        heights = xyz[offset:, 2] * NATIVE_TO_MM
        penetration = torch.relu(-heights)
        contact_loss = torch.zeros((), device='cuda')
        for indices in groups:
            h = heights[torch.from_numpy(indices).cuda()]
            contact_loss += (torch.topk(h, max(2, int(len(h) * .01)), largest=False).values ** 2).mean()
        return data + 10. * (penetration.square().mean() + penetration.max().square() + contact_loss), data, penetration.max()

    context, tensor = measure()
    initial = {n: float(context.exact[n]) for n in names}
    # numerical safety margin: the inner penalty aims at the interval shrunk by margin_fraction * scale on both sides (the exact measurement jumps by a few
    # tenths of a millimetre when a landmark changes); feasibility is always judged on the true interval
    inner_intervals = {}
    for n, c in constrained.items():
        margin = args.margin_fraction * c.scale()
        lo, hi = intervals[n]
        if lo is not None and hi is not None and hi - lo <= 2 * margin:
            lo, hi = (lo + hi) / 2, (lo + hi) / 2
        else:
            lo = None if lo is None else lo + margin
            hi = None if hi is None else hi - margin
        inner_intervals[n] = (lo, hi)
    history, snapshots, f_previous, converged, rounds_run = [], [], None, False, 0
    n_rounds = args.outer_max if constrained else 1
    for outer in range(n_rounds):
        delta = deltas(tensor, context, args.tau_soft) if constrained else {}
        before = dict(exact={n: float(context.exact[n]) for n in names}, delta=delta,
                      violation=al.violations({n: context.exact[n] for n in constrained}, intervals) if constrained else {})
        optimizer = torch.optim.Adam([model.shapevec, model.posevec, variable], lr=.001)
        for step in range(args.inner_iterations):
            optimizer.zero_grad()
            f_shape, data, max_penetration = f_shape_terms()
            loss = f_shape
            if constrained:
                soft = soft_sizes(fitted(template[None]) * NATIVE_TO_MM, context, args.tau_soft)
                loss = loss + al.penalty({n: soft[n] + delta[n] for n in constrained}, inner_intervals)
            loss.backward()
            optimizer.step()
            if constrained and args.refresh and (step + 1) % args.refresh == 0 and step + 1 < args.inner_iterations:
                context, tensor = measure()                # bands and soft bias follow the mesh (exact measurement ~1 s)
                delta = deltas(tensor, context, args.tau_soft)
        with torch.no_grad():
            f_final = float(f_shape_terms()[0])
        context, tensor = measure()                        # exact measurement of the solved round, bands for the next one
        exact = {n: float(context.exact[n]) for n in names}
        rounds_run += 1
        violation = al.violations({n: exact[n] for n in constrained}, intervals) if constrained else {}
        satisfied = all(v <= TOLERANCE_MM for v in violation.values())
        change = None if f_previous is None else abs(f_final - f_previous) / max(abs(f_previous), 1e-12)
        worst_core = max([violation[n] for n in core_names], default=0.0) if violation else 0.0
        worst_girth = max([violation[n] for n in secondary], default=0.0) if violation else 0.0
        snapshots.append(dict(outer=outer, f_shape=f_final, satisfied=satisfied, satisfied_core=worst_core <= TOLERANCE_MM, worst=max(violation.values()) if violation else 0.0,
                              worst_core=worst_core, worst_girth=worst_girth,
                              state=(model.shapevec.detach().clone(), model.posevec.detach().clone(), variable.detach().clone())))
        history.append(dict(outer=outer, f_shape=f_final, f_shape_relative_change=change, exact=exact, before=before, violation=violation,
                            satisfied=satisfied, al=al.state() if constrained else None, seconds=time.time() - started))
        print(json.dumps(history[-1]), flush=True)
        if satisfied and (not constrained or (change is not None and change < F_SHAPE_RELATIVE_CHANGE)):
            converged = True
            break
        if constrained:
            al.update({n: exact[n] for n in constrained}, intervals)
        f_previous = f_final
    # the iterate that is returned: the feasible round with the smallest f_shape, else the round with the smallest worst violation
    # (second version: FL and FW rank before the girths, a girth never pulls the length or the width out of its interval)
    feasible = [s for s in snapshots if s['satisfied']]
    core_feasible = [s for s in snapshots if s['satisfied_core']]
    if feasible:
        chosen = min(feasible, key=lambda s: s['f_shape'])
    elif core_feasible:
        chosen = min(core_feasible, key=lambda s: (s['worst_girth'], s['f_shape']))
    else:
        chosen = min(snapshots, key=lambda s: (s['worst_core'], s['worst_girth']))
    if chosen is not snapshots[-1]:
        with torch.no_grad():
            model.shapevec.data.copy_(chosen['state'][0])
            model.posevec.data.copy_(chosen['state'][1])
            variable.data.copy_(chosen['state'][2])
        context, tensor = measure()
    projection = dict(enabled=bool(args.core_projection and core_names), applied=False)
    if args.core_projection and core_names:
        # final feasibility projection (decision thread 2026-10-24): FL and FW must hold strictly (violation <= 0), the heel pin and the girths rank after them.  Only the two core constraints are penalised here
        # (at the inner interval, i.e. with the numerical safety margin), the shape term keeps the fit; every round ends with one exact measurement; the best state seen is kept.
        core_intervals = {n: intervals[n] for n in core_names}

        def core_violation():
            return al.violations({n: context.exact[n] for n in core_names}, core_intervals)

        before = core_violation()
        projection.update(violation_before=before, heel_violation_before=al.violations({n: context.exact[n] for n in heel_constrained}, intervals) if heel_constrained else None)
        if max(before.values()) > 0.0:
            projection['applied'] = True
            best = (max(before.values()), (model.shapevec.detach().clone(), model.posevec.detach().clone(), variable.detach().clone()))
            reached = False
            for pr in range(args.projection_rounds):
                delta = deltas(tensor, context, args.tau_soft)
                optimizer = torch.optim.Adam([model.shapevec, model.posevec, variable], lr=args.projection_lr)
                for step in range(args.projection_steps):
                    optimizer.zero_grad()
                    f_shape, data, max_penetration = f_shape_terms()
                    soft = soft_sizes(fitted(template[None]) * NATIVE_TO_MM, context, args.tau_soft)
                    penalty = 0.0
                    for n in (*core_names, *secondary):                  # FL / FW at the cap, the secondary constraints (heel pin, girths) at the weight the rounds reached: they rank after FL / FW
                        lo, hi = inner_intervals[n]
                        value = soft[n] + delta[n]
                        weight = al.cap[n] if n in core_names else al.rho[n]
                        for g in (None if hi is None else value - hi, None if lo is None else lo - value):
                            if g is not None:
                                penalty = penalty + .5 * weight * torch.clamp(g, min=0.0) ** 2
                    (f_shape + penalty).backward()
                    optimizer.step()
                context, tensor = measure()
                worst = max(core_violation().values())
                projection['rounds'] = pr + 1
                if worst < best[0]:
                    best = (worst, (model.shapevec.detach().clone(), model.posevec.detach().clone(), variable.detach().clone()))
                if worst <= 0.0:
                    reached = True
                    break
            if not reached:                                          # keep the least violating state seen
                with torch.no_grad():
                    model.shapevec.data.copy_(best[1][0])
                    model.posevec.data.copy_(best[1][1])
                    variable.data.copy_(best[1][2])
                context, tensor = measure()
        after = core_violation()
        projection.update(violation_after=after, reached=bool(max(after.values()) <= 0.0))
    final_ok = al.satisfied({n: context.exact[n] for n in constrained}, intervals, TOLERANCE_MM) if constrained else True

    flags = list(constraints['flags']) + list(girth['flags']) + list(heel['flags'])
    if constrained and not final_ok:
        flags += [f'mvp_constraint_unmet:{n}' for n, v in al.violations({n: context.exact[n] for n in constrained}, intervals).items() if v > TOLERANCE_MM]
    if projection['enabled'] and not projection['reached']:
        flags.append('mvp_core_projection_failed')
    exact_final = {n: float(context.exact[n]) for n in context.exact}
    report = {}
    for name in ('FL', 'FW'):
        c = constraints['sizes'][name]
        gap_hi = None if c.hi is None else exact_final[name] - c.hi
        gap_lo = None if c.lo is None else c.lo - exact_final[name]
        used = name in constrained
        report[name] = dict(mode=c.mode if used else 'none', m_hat=c.m_hat, kappa=c.kappa, half_width=c.half_width, clipped_by_mc_interval=c.clipped, L=c.lower, U=c.upper, lo=c.lo if used else None, hi=c.hi if used else None,
                            M_initial=initial[name], M_final=exact_final[name], violation=al.violations({name: exact_final[name]}, intervals)[name] if used else None,
                            active=bool(used and (max(g for g in (gap_hi, gap_lo) if g is not None) > -TOLERANCE_MM)),
                            slack=None if not used else float(min(-g for g in (gap_hi, gap_lo) if g is not None)),
                            delta_soft=history[chosen['outer']]['before']['delta'].get(name), flags=c.flags)
    for name, c in secondary.items():
        gap_hi, gap_lo = exact_final[name] - c.hi, c.lo - exact_final[name]
        report[name] = dict(mode='point', m_hat=c.m_hat, kappa=c.kappa, half_width=c.half_width, clipped_by_mc_interval=False, L=None, U=None, lo=c.lo, hi=c.hi,
                            M_initial=initial[name], M_final=exact_final[name], violation=al.violations({name: exact_final[name]}, intervals)[name],
                            active=bool(max(gap_hi, gap_lo) > -TOLERANCE_MM), slack=float(min(-gap_hi, -gap_lo)), delta_soft=history[chosen['outer']]['before']['delta'].get(name), flags=c.flags)
    uncertainty = {}
    for name in ('FL', 'FW'):
        c = constraints['sizes'][name]
        if c.sigma_nonshared is not None:
            effective = min(c.sigma_nonshared, c.kappa) if c.kappa is not None else c.sigma_nonshared
            uncertainty[name] = dict(shared=c.sigma_shared, nonshared=c.sigma_nonshared, effective_nonshared=effective,
                                     total=float((effective ** 2 + c.sigma_shared ** 2) ** .5))

    final_vertices = current_mesh()[1]
    final_faces = oriented_faces(final_vertices, faces)
    girth_info = None
    if girth_constrained:
        try:                                                       # the same mesh measured with the scene floor (z = 0), reported next to the grounded values
            scene = prototype.measure_foot(final_vertices, final_faces, footedness=side)
            scene_values = {n: float(scene[n]) for n in girth_constrained if n in scene}
        except Exception as exc:                                   # noqa: BLE001
            scene_values = {'error': str(exc)}
        girth_info = dict(ground=args.girth_ground, contact_shift_mm=next(iter(context.girth.values())).z_shift if context.girth else None, scene_floor=scene_values)
        difference = {n: exact_final[n] - scene_values[n] for n in girth_constrained if n in scene_values}          # grounded value minus the scene-floor value of the same mesh
        girth_info['difference_grounded_minus_scene'] = difference
        flags += [f'mvp_girth_ground_diff_gt_1mm:{n}' for n, v in difference.items() if abs(v) > 1.0]                # decision thread: the two groundings must agree to 1 mm where the floor is a sheet
    mesh = trimesh.Trimesh(final_vertices, final_faces, process=False)
    mesh.export(out / 'candidate_mm.obj')
    np.save(out / 'shape.npy', model.shapevec.detach().cpu().numpy())
    np.save(out / 'pose.npy', model.posevec.detach().cpu().numpy())
    np.save(out / 'correction.npy', variable.detach().cpu().numpy())
    heel_summary = {}
    if heel_constrained:                                    # H1: per group, was the heel pin met, and do the FL / FW pins still hold after it
        hv = report['HEEL']['violation']
        fl_fw = {n: report[n]['violation'] for n in ('FL', 'FW') if report[n].get('violation') is not None}
        heel_summary = dict(heel_pin_target=float(heel_constrained['HEEL'].m_hat), heel_pin_lo=float(heel_constrained['HEEL'].lo), heel_pin_hi=float(heel_constrained['HEEL'].hi), heel_pin_violation_mm=hv,
                            heel_pin_satisfied=bool(hv <= TOLERANCE_MM), fl_fw_violation_mm=fl_fw, fl_fw_satisfied=bool(all(v <= TOLERANCE_MM for v in fl_fw.values())),
                            heel_exact_minus_target_mm=float(exact_final['HEEL'] - heel_constrained['HEEL'].m_hat))
    result = dict(mesh='candidate_mm.obj', unit='mm', frame='A4-centre world (x paper right, y paper top, z out of the paper)',
                  measurement=dict(spec_version=context.version, footedness=side, flags=context.flags, **exact_final),
                  constraints=report, solver=dict(outer_iters=rounds_run, converged=bool(converged), start_id=args.start_id, f_shape=chosen['f_shape'], returned_round=chosen['outer'],
                                                  refresh=args.refresh, margin_fraction=args.margin_fraction,
                                                  inner_iterations=args.inner_iterations, tau_soft_mm=args.tau_soft, k=args.k, kappa_source=args.kappa_source, interval_mode=args.interval_mode, min_half_width=args.min_half_width, tolerance_mm=TOLERANCE_MM,
                                                  history=history, core_projection=projection, seconds=time.time() - started),
                  uncertainty=uncertainty, flags=sorted(set(flags)), b4_status=constraints['status'], b4=str(args.b4) if args.b4 else None, girth=girth_info,
                  heel=dict(pin=bool(heel_constrained), heel_k=args.heel_k, toc_scale=args.heel_toc_scale, toc_fraction=args.heel_toc_fraction, heel_x_limit=float(heel_x_limit),
                            axis_b4=None if heel['axis'] is None else [float(x) for x in heel['axis']], HEEL_exact=exact_final.get('HEEL'), **heel_summary))
    (out / 'fit_mvp.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('done', json.dumps(dict(FL=exact_final['FL'], FW=exact_final['FW'], flags=result['flags'])), flush=True)


if __name__ == '__main__':
    main()
