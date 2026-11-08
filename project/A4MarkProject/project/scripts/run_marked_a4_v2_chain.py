"""C5: new-board full chain for one photo group (B1 detection + B2 calibration -> FOCUS-O -> contact -> FIND refit -> QC).

Same stages as ``run_marked_a4_full_pipeline.py``; only the calibration stage is replaced by the adapter that turns the
B2 calibration of the group into the structure the later stages read. No foot reference dimensions are used.

    python scripts/run_with_memory_guard.py -- python scripts/run_marked_a4_v2_chain.py \
        --manifest <datasets>/MarkA4photos-new/manifest.json --group-id people1/leftfoot/leftfoot2 \
        --locked-dir <FootTriRecon-data>/derived/b1_b2_locked --output-dir outputs/c5/locked/people1__leftfoot__leftfoot2

Calibration sources (``--calibration-source``):
  locked  the locked B1/B2 release: pooled intrinsics of the zoom class + locked per-view extrinsics (main, C5 ruling)
  group   the group's own free calibration of the same release (comparison)
  pooled  development only: pooled intrinsics from a local B2 run (``--b2``, ``--pooled``, ``--b1-dir``)
"""
import os as _os
from pathlib import Path as _Path
_os.environ['TORCH_HOME'] = str(_Path(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reconstruction.marked_a4_v2_chain.calibration_adapter import (VIEWS, build_locked_legacy_calibration,  # noqa: E402
                                                                   build_pooled_legacy_calibration)

PYTHON = Path(sys.executable)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--group-id', required=True)
    p.add_argument('--calibration-source', choices=['locked', 'group', 'pooled'], default='locked')
    p.add_argument('--locked-dir', type=Path, default=None, help='derived/b1_b2_locked (locked / group sources)')
    p.add_argument('--board', default='rigid', help='board model folder inside --locked-dir')
    p.add_argument('--b2', type=Path, default=None, help='development: local B2 groups.json')
    p.add_argument('--b1-dir', type=Path, default=None, help='development: local B1 per-view detection json folder')
    p.add_argument('--pooled', type=Path, default=None, help='development: local B2 pooled.json')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--registration', choices=['multistart', 'official'], default='multistart')
    p.add_argument('--optimization-seed', type=int, default=20261010)
    p.add_argument('--num-samples-per-view', type=int, default=100, help='FOCUS-O pixel correspondences per view (official 100); stability studies only')
    p.add_argument('--force-start', choices=['official', 'prior_flip0', 'prior_flip1'], default=None,
                   help='start-selection studies: fit and select only this start of the multistart registration')
    p.add_argument('--match-correspondences', type=int, default=None, help='cross-view matches of the official start registration (official 1000); stability studies only')
    p.add_argument('--base-only', action='store_true', help='stop after the FOCUS-O base stage (stability studies)')
    p.add_argument('--matching-seed', type=int, default=None, help='pixel-sampling seed of the official matcher; stability studies only. Default (not given): the official fixed seed 10, official behaviour unchanged')
    p.add_argument('--reuse-predictor', type=Path, default=None, help='finished predictor folder of an earlier run of the same group')
    args = p.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        p.error('Choose a new output directory')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    group = next(g for g in manifest['groups'] if g['group_id'] == args.group_id)
    if args.calibration_source in ('locked', 'group'):
        if args.locked_dir is None:
            p.error('--locked-dir is required for the locked / group sources')
        locked = args.locked_dir / args.board
        locked_groups = json.loads((locked / 'groups.json').read_text(encoding='utf-8'))[args.group_id]
        locked_extrinsics = json.loads((locked / 'locked_extrinsics.json').read_text(encoding='utf-8'))[args.group_id]
        locked_intrinsics = json.loads((locked / 'locked_intrinsics.json').read_text(encoding='utf-8'))
        b1_dir = args.locked_dir / 'detections'
    else:
        if args.b2 is None or args.b1_dir is None or args.pooled is None:
            p.error('--b2, --b1-dir and --pooled are required for --calibration-source pooled')
        b2 = json.loads(args.b2.read_text(encoding='utf-8'))[args.group_id]
        b1_dir = args.b1_dir
    out.mkdir(parents=True)
    frozen = out / 'frozen_input'
    frozen.mkdir()
    inputs = {}
    for view in VIEWS:
        original = args.manifest.parent / group['views'][view]['path']
        copy = frozen / f'{view}.jpg'
        shutil.copy2(original, copy)
        if sha(original) != sha(copy):
            raise RuntimeError('Byte-exact input freezing failed')
        inputs[view] = dict(source=str(original.resolve()), frozen=str(copy), sha256=sha(copy))
    (out / 'input_manifest.json').write_text(json.dumps(dict(group_id=args.group_id, views=inputs), indent=2), encoding='utf-8')
    detections = {}
    for view in VIEWS:
        detection = b1_dir / (args.group_id.replace('/', '__') + f'__{view}.json')
        detections[view] = json.loads(detection.read_text(encoding='utf-8'))
    if args.calibration_source in ('locked', 'group'):
        zoom_key = str(tuple(locked_extrinsics['zoom']))
        if zoom_key not in locked_intrinsics:
            p.error(f'no locked intrinsics for the zoom class {zoom_key}')
        calibration = build_locked_legacy_calibration(
            locked_intrinsics[zoom_key], locked_extrinsics, detections, frozen,
            group_fit=locked_groups.get('selected_fit_full'),
            selected='pooled' if args.calibration_source == 'locked' else 'group')
    else:
        zoom_key = str(tuple(b2['digital_zoom']))
        pooled = json.loads(args.pooled.read_text(encoding='utf-8'))
        if zoom_key not in pooled or not pooled[zoom_key].get('fit'):
            p.error(f'no pooled calibration for the zoom class {zoom_key}')
        calibration = build_pooled_legacy_calibration(pooled[zoom_key]['fit'], b2, detections, frozen)
    (out / 'calibration').mkdir()
    calibration_path = out / 'calibration/calibration_hypotheses.json'
    calibration_path.write_text(json.dumps(calibration, indent=2), encoding='utf-8')
    stages = {}

    def execute(name, script, arguments):
        command = [str(PYTHON), '-B', str(ROOT / 'scripts' / script), *map(str, arguments)]
        print('STAGE', name, flush=True)
        (out / (name + '_command.txt')).write_text(subprocess.list2cmdline(command), encoding='utf-8')
        with (out / (name + '.log')).open('w', encoding='utf-8') as log:
            done = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        stages[name] = dict(exit_code=done.returncode, log=str(out / (name + '.log')))
        (out / 'stages.json').write_text(json.dumps(stages, indent=2), encoding='utf-8')
        if done.returncode:
            raise RuntimeError(f'{name} failed; see {out / (name + ".log")}')

    execute('base', 'run_marked_a4_v2_reconstruction.py',
            ['--input-dir', frozen, '--calibration', calibration_path, '--output-dir', out / 'base', '--capture-confirmed',
             '--registration', args.registration, '--optimization-seed', args.optimization_seed] +
            (['--matching-seed', args.matching_seed] if args.matching_seed is not None else []) +
            (['--num-samples-per-view', args.num_samples_per_view] if args.num_samples_per_view != 100 else []) +
            (['--match-correspondences', args.match_correspondences] if args.match_correspondences is not None else []) +
            (['--force-start', args.force_start] if args.force_start else []) +
            (['--reuse-predictor', args.reuse_predictor] if args.reuse_predictor else []))
    if args.base_only:
        return
    # ground-plane quantities of the group (locked B2): camera_height_sd (distance camera - paper), sigma_plane (paper height
    # uncertainty: per-group Monte Carlo value if the release has it, else 0.4 mm) and the 1 / sigma^2 view weights
    camera_height_sd, sigma_plane, view_weights, uncertain_views = None, 0.4, [1., 1., 1.], []
    if args.calibration_source in ('locked', 'group'):
        poses = {v['view']: v for v in locked_extrinsics['views']}
        camera_height_sd = sum(v['camera_height_total_std_mm'] for v in poses.values()) / len(poses)
        view_weights = [min(1.0, (0.5 / max(poses[v]['camera_height_std_mm'], 1e-9)) ** 2) for v in VIEWS]
        uncertain_views = [v for v in VIEWS if poses[v]['camera_height_std_mm'] > 0.5]
        mc_path = args.locked_dir / 'ground_height_mc/fx_rel_std_1pct.json'
        if mc_path.exists():
            mc = json.loads(mc_path.read_text(encoding='utf-8')).get(args.group_id)
            if mc:
                sigma_plane = float(mc['err_z_by_height']['0.0']['rms'])
    execute('contact', 'refine_marked_a4_v2_contact.py', ['--run-dir', out / 'base', '--output-dir', out / 'contact',
                                                           '--sigma-plane-mm', sigma_plane, '--view-weights', *view_weights])
    execute('find_refit', 'refit_marked_a4_v2_find.py', ['--base-run', out / 'base', '--contact-run', out / 'contact',
                                                          '--output-dir', out / 'final', '--iterations', args.iterations,
                                                          '--view-weights', *view_weights])
    execute('qc', 'audit_marked_a4_reconstruction.py', [out / 'final'])
    execute('sensitivity', 'check_marked_a4_calibration_sensitivity.py',
            [calibration_path, out / 'final', out / 'calibration_sensitivity.json'])
    multistart = out / 'base/focus_runtime/multistart.json'
    record = dict(group_id=args.group_id, input=inputs, calibration_source=args.calibration_source,
                  selected_model=calibration['selected_model'], portrait_hypothesis=calibration['portrait_hypothesis'],
                  orientation_ambiguous_views=calibration.get('orientation_ambiguous_views', []),
                  registration=args.registration, optimization_seed=args.optimization_seed, matching_seed=args.matching_seed, force_start=args.force_start,
                  camera_height_sd_mm=camera_height_sd, sigma_plane_mm=sigma_plane, view_weights=view_weights,
                  view_pose_uncertain=uncertain_views,
                  multistart=json.loads(multistart.read_text(encoding='utf-8')) if multistart.exists() else None,
                  frozen_output_sha256={str(f.relative_to(out)): sha(f)
                                        for folder in (out / 'frozen_input', out / 'calibration', out / 'final')
                                        for f in folder.rglob('*') if f.is_file()},
                  checkpoint_sha256={str(f): sha(f) for f in [
                      ROOT / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth',
                      ROOT / 'third_party/FOCUS/FOCUS-runtime/data/find/model.pth']},
                  foot_GT_used=False, accuracy_status='UNVERIFIED')
    (out / 'prediction_frozen.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    if args.calibration_source in ('locked', 'group'):
        execute('flags', 'c5_qc_flags.py', ['--run', out, '--locked', args.locked_dir, '--board', args.board])
    print('FINAL_CANDIDATE', out / 'final/candidate_mm.obj', flush=True)


if __name__ == '__main__':
    main()
