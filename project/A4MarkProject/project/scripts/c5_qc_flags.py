"""C5 quality flags of one finished run (CPU), named as the P4 flag table expects (``qc.flags`` of the contract).

Writes ``<run>/final/c5_qc_flags.json``: ``flags`` (to be copied into ``qc.flags``), ``info`` (never blocks) and ``values`` (the
numbers behind them, so that a consumer can apply its own limits, e.g. the 2 / 3 mm floor-offset rules of P4).

Limits (decision thread): flag threshold tol = 3 x max(sigma_plane, 0.4 mm), hard failure at 5 mm. The per-group Monte Carlo
sigma_plane covers the triangulation only, not paper flatness, thickness or contact deformation (each of order 0.1-0.4 mm), hence
the 0.4 mm floor; while sigma_plane stays below it the threshold is 1.2 mm, and it follows sigma_plane automatically above it.

  penetration_fail          deepest vertex below the paper by more than tol                                     [P4: block]
  contact_fail              floor offset z_c (0.5 % quantile of the vertex heights, as in the size spec) above tol:
                            the reconstruction does not touch the paper                                         [P4: hover rule]
  optimizer_not_converged   the contact-stage SLSQP optimiser did not converge (not a geometry statement)
  hard_fail                 penetration deeper than 5 mm: the chain stops there
  view_pose_uncertain:<view>   the pose-only camera-height sd of the view (locked extrinsics) is above 0.5 mm; the view is
                            down-weighted by 1 / sigma^2 in the contact and refit stages instead of loosening a limit
  orientation_ambiguous_view:<view>   portrait view whose cw / ccw hypothesis could not be told apart (B2)
  calibration_indistinguishable_fallback   the calibration in use had no distinguishable distortion model (B2 fallback)
  hull_fallback_n_minus_1   the visual hull needed one view less than the usable ones (C5 / C9)
  view_missing              fewer than three views reached the FOCUS-O optimisation (mask below 2 %)

Values: ``camera_height_sd_mm`` (mean over the views of the locked ``camera_height_total_std_mm``: the sd of the camera-to-
paper distance, the quantity earlier called sigma_ground) and ``sigma_plane_mm`` (paper-plane height uncertainty: the per-group
Monte Carlo value of the release, ``ground_height_mc/fx_rel_std_1pct.json`` at z = 0, else the default 0.4 mm).

    python scripts/c5_qc_flags.py --run outputs/c5/locked/<group> --locked <FootTriRecon-data>/derived/b1_b2_locked
"""
import argparse
import json
from pathlib import Path

import numpy as np

POSE_SD_LIMIT_MM = 0.5
DEFAULT_SIGMA_PLANE_MM = 0.4
PLANE_FLOOR_MM = 0.4


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).exists() else None


def vertices_of(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith('v ')])


def sigma_plane(locked, group):
    mc = read_json(Path(locked) / 'ground_height_mc/fx_rel_std_1pct.json')
    if mc and group in mc:
        return float(mc[group]['err_z_by_height']['0.0']['rms']), 'per-group Monte Carlo (fx relative sd 1 %)'
    return DEFAULT_SIGMA_PLANE_MM, 'default'


def compute(run, locked, board='rigid', tol_k=3.0, floor_mm=PLANE_FLOOR_MM, hard_mm=5.0):
    run = Path(run)
    manifest = read_json(run / 'input_manifest.json')
    group = manifest['group_id']
    frozen = read_json(run / 'prediction_frozen.json') or {}
    extrinsics = read_json(Path(locked) / board / 'locked_extrinsics.json')[group]
    camera_height_sd = float(np.mean([v['camera_height_total_std_mm'] for v in extrinsics['views']]))
    plane, plane_source = sigma_plane(locked, group)
    tol_mm = tol_k * max(plane, floor_mm)
    mesh = vertices_of(run / 'final/candidate_mm.obj')
    z_min = float(mesh[:, 2].min())
    z_c = float(np.quantile(mesh[:, 2], 0.005))
    penetration = max(0.0, -z_min)
    contact = read_json(run / 'contact/result.json') or {}
    multistart = read_json(run / 'base/focus_runtime/multistart.json') or {}
    metadata = read_json(run / 'base/focus_runtime/runtime_metadata.json') or {}
    source = frozen.get('calibration_source')
    flags, info = [], []
    if penetration > tol_mm:
        flags.append('penetration_fail')
    if z_c > tol_mm:
        flags.append('contact_fail')
    if contact.get('optimizer_success') is False:
        flags.append('optimizer_not_converged')
    if penetration > hard_mm:
        flags.append('hard_fail')
    pose_sd = {v['view']: float(v['camera_height_std_mm']) for v in extrinsics['views']}
    flags += [f'view_pose_uncertain:{v}' for v, sd in pose_sd.items() if sd > POSE_SD_LIMIT_MM]
    flags += [f'orientation_ambiguous_view:{v}' for v in frozen.get('orientation_ambiguous_views', [])]
    if source == 'group':
        status = (read_json(Path(locked) / board / 'groups.json')[group].get('selection') or {}).get('status')
        if status and status != 'distinguishable':
            flags.append('calibration_indistinguishable_fallback')
    elif source == 'locked':
        intrinsics = read_json(Path(locked) / board / 'locked_intrinsics.json')[str(tuple(extrinsics['zoom']))]
        if intrinsics.get('selection_status') != 'distinguishable':
            flags.append('calibration_indistinguishable_fallback')
    if multistart.get('hull_fallback'):
        flags.append('hull_fallback_n_minus_1')
    if metadata.get('view_count', 3) < 3:
        flags.append('view_missing')
    if multistart.get('selected') not in (None, 'official'):
        info.append('registration_start_prior')
    values = dict(group=group, calibration_source=source, camera_height_sd_mm=camera_height_sd, sigma_plane_mm=plane,
                  sigma_plane_source=plane_source, pose_only_height_sd_mm=pose_sd, view_weights_used=frozen.get('view_weights'),
                  tolerance_mm=tol_mm, tol_k=tol_k, plane_floor_mm=floor_mm, hard_fail_mm=hard_mm, floor_offset_z_c_mm=z_c, min_vertex_z_mm=z_min,
                  max_penetration_mm=penetration, contact_optimizer_success=contact.get('optimizer_success'),
                  contact_optimizer_message=contact.get('optimizer_message'),
                  contact_iterations=(contact.get('contact_qc') or {}).get('iterations'),
                  focus_o_view_count=metadata.get('view_count'), registration_start=multistart.get('selected'),
                  toc_residual_px={k: round(v['toc_residual_px'], 2) for k, v in (multistart.get('starts') or {}).items()})
    result = dict(flags=flags, info=info, values=values)
    (run / 'final/c5_qc_flags.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, nargs='+', required=True)
    parser.add_argument('--locked', type=Path, required=True)
    parser.add_argument('--board', default='rigid')
    parser.add_argument('--tol-k', type=float, default=3.0)
    parser.add_argument('--plane-floor-mm', type=float, default=PLANE_FLOOR_MM)
    parser.add_argument('--hard-mm', type=float, default=5.0)
    args = parser.parse_args()
    for run in args.run:
        result = compute(run, args.locked, args.board, args.tol_k, args.plane_floor_mm, args.hard_mm)
        values = result['values']
        print(run.name, result['flags'], f"z_c {values['floor_offset_z_c_mm']:.2f} mm, penetration {values['max_penetration_mm']:.2f} mm, "
              f"camera_height_sd {values['camera_height_sd_mm']:.2f} mm, sigma_plane {values['sigma_plane_mm']:.3f} mm, tol {values['tolerance_mm']:.2f} mm")


if __name__ == '__main__':
    main()
