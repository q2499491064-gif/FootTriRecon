"""B4 inputs from the C5 new-board chain (locked calibration runs) for the CPU-only measurement code.

CPU only, copies existing outputs (no GPU, no re-run). Per group and view it exports

* the FOCUS-O mask of the chain: ``base/focus_runtime/prediction/<view>/mask.png`` is the file the official FOCUS-O loader reads
  (``mask > 0``; largest connected island of the predictor heat map > 0.5), in the rectified landscape 480 x 640 frame that is fed to
  the predictor and to FOCUS-O (rotation, resize, zero padding already applied), written as 0/255 PNG,
* the pinhole camera of that frame as an OpenCV camera, ``X_cam = R X_world + t``, x right, y down, z forward, ``u = cx + f X/Z``
  (``base/camera_estimate.json``: pooled intrinsics + locked extrinsics of the run), ``t`` in millimetres for world points in
  millimetres (the file stores the world in units of mm / 297, converted here), distortion ``null`` (the frame is rectified),
* the TOC uncertainty map ``toc_unc.png`` of the predictor,

and per group: footedness, the views that went into FOCUS-O (mask coverage < 2 % are dropped by the official loader), the pose-only
and total camera-height standard deviations of the locked extrinsics, the ``view_pose_uncertain`` flags and the view weights, plus a
self-check that projects the final mesh (``final/candidate_mm.obj``, same world frame) into each camera and compares its silhouette
with the mask.

World frame = frame of ``candidate_mm.obj``: millimetres, origin at the A4 centre, x toward the paper's right, y toward the paper's
top, z out of the paper, sole near z = 0.

    python scripts/export_b4_inputs_c5.py --runs outputs/c5/locked --locked <FootTriRecon-data>/derived/b1_b2_locked \
        --output outputs/c5_b4_inputs
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VIEWS = ('top', 'medial', 'lateral')
NATIVE_TO_MM = 297.0
POSE_SD_LIMIT_MM = 0.5
MIN_COVERAGE = 0.02             # official FOCUS-O loader: views whose mask covers less than 2 % of the image are dropped


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_obj(path):
    vertices, faces = [], []
    with open(path) as handle:
        for line in handle:
            if line.startswith('v '):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                faces.append([int(p.split('/')[0]) - 1 for p in line.split()[1:4]])
    return np.array(vertices), np.array(faces)


def silhouette(vertices, faces, k, r, t, width, height):
    """Filled triangles of the mesh projected with the OpenCV camera (no occlusion handling needed for a silhouette)."""
    xc = vertices @ r.T + t
    uv = (xc[:, :2] / xc[:, 2:3]) @ k[:2, :2].T + k[:2, 2]
    image = np.zeros((height, width), np.uint8)
    for tri in np.round(uv[faces] * 16).astype(np.int32):        # 4 fractional bits
        cv2.fillConvexPoly(image, tri, 1, lineType=cv2.LINE_8, shift=4)
    return image.astype(bool), float(xc[:, 2].min())


def export_run(run, locked_extrinsics, mask_zip, unc_zip):
    manifest = read_json(run / 'input_manifest.json')
    group = manifest['group_id']
    calibration = read_json(run / 'calibration/calibration_hypotheses.json')       # also present in runs completed after a gate rejection
    estimate = read_json(run / 'base/camera_estimate.json')
    multistart = read_json(run / 'base/focus_runtime/multistart.json')
    metadata = read_json(run / 'base/focus_runtime/runtime_metadata.json')
    extrinsics = {v['view']: v for v in locked_extrinsics[group]['views']}
    width, height = estimate['resize']['target_size_wh']
    vertices, faces = load_obj(run / 'final/candidate_mm.obj')
    cameras, views, checks = {}, {}, {}
    for view in VIEWS:
        cam = estimate['views'][view]
        k = np.array(cam['K'], float)
        r = np.array(cam['rotation'], float)
        t = np.array(cam['translation'], float) * NATIVE_TO_MM
        cameras[view] = dict(K=k.tolist(), R=r.tolist(), t=t.tolist(), width=int(width), height=int(height), distortion=None,
                             camera_center_mm=(-r.T @ t).tolist(),
                             board_reprojection_rms_focus_px=cam['board_reprojection_rms_focus_px'])
        folder = run / 'base/focus_runtime/prediction' / view
        raw = cv2.imread(str(folder / 'mask.png'), cv2.IMREAD_UNCHANGED)
        mask = (raw[..., 0] if raw.ndim == 3 else raw) > 0
        assert mask.shape == (height, width), (group, view, mask.shape)
        ok, png = cv2.imencode('.png', mask.astype(np.uint8) * 255)
        mask_zip.writestr(f'{group}/{view}.png', png.tobytes())
        unc_zip.write(folder / 'toc_unc.png', f'{group}/{view}.png')
        coverage = float(mask.mean())
        pose_sd = float(extrinsics[view]['camera_height_std_mm'])
        views[view] = dict(mask_coverage=coverage, used_by_focus_o=coverage >= MIN_COVERAGE,
                           camera_height_std_mm=pose_sd, camera_height_total_std_mm=float(extrinsics[view]['camera_height_total_std_mm']),
                           view_pose_uncertain=pose_sd > POSE_SD_LIMIT_MM, view_weight=min(1.0, (POSE_SD_LIMIT_MM / max(pose_sd, 1e-9)) ** 2),
                           orientation_ambiguous=view in calibration.get('orientation_ambiguous_views', []))
        mine, z_min = silhouette(vertices, faces, k, r, t, width, height)
        inter = float((mine & mask).sum())
        checks[view] = dict(iou=inter / max(float((mine | mask).sum()), 1.0), mask_pixels_covered_by_mesh=inter / max(float(mask.sum()), 1.0),
                            mesh_pixels_inside_mask=inter / max(float(mine.sum()), 1.0), mesh_min_camera_depth_mm=z_min,
                            mesh_area_fraction=float(mine.mean()), mask_area_fraction=coverage)
    used = [v for v in VIEWS if views[v]['used_by_focus_o']]
    assert len(used) == metadata['view_count'], (group, used, metadata['view_count'])
    info = dict(footedness=multistart['footedness'], calibration_source=run.parent.name, calibration_model=calibration['selected_model'],
                portrait_hypothesis=calibration['portrait_hypothesis'], registration_start=multistart['selected'],
                hull_fallback=bool(multistart.get('hull_fallback')), focus_o_views=used,
                dropped_for_mask_below_2_percent=[v for v in VIEWS if v not in used],
                view_pose_uncertain=[f'view_pose_uncertain:{v}' for v in VIEWS if views[v]['view_pose_uncertain']],
                orientation_ambiguous_views=calibration.get('orientation_ambiguous_views', []),
                views=views,
                frame=dict(source_K=estimate['source_K'], source_distortion=estimate['source_distortion'],
                           rectification_R=estimate['rectification_R'], rectified_K=estimate['rectified_K'],
                           rectified_size_wh=estimate['rectified_size_wh'], resize=estimate['resize']),
                final_mesh=str(Path('c5_locked_final_meshes.zip')) + f'!c5_locked/{run.name}/candidate_mm.obj')
    return group, cameras, info, checks


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True, help='outputs/c5/locked')
    parser.add_argument('--locked', type=Path, required=True, help='derived/b1_b2_locked')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--board', default='rigid')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    locked_extrinsics = read_json(args.locked / args.board / 'locked_extrinsics.json')
    runs = sorted(p for p in args.runs.iterdir() if p.is_dir() and '_killed' not in p.name and (p / 'final/candidate_mm.obj').exists())
    cameras, groups, checks = {}, {}, {}
    with zipfile.ZipFile(args.output / 'masks_focus.zip', 'w', zipfile.ZIP_DEFLATED) as mask_zip, \
            zipfile.ZipFile(args.output / 'toc_uncertainty_focus.zip', 'w', zipfile.ZIP_DEFLATED) as unc_zip:
        for run in runs:
            group, camera, info, check = export_run(run, locked_extrinsics, mask_zip, unc_zip)
            cameras[group], groups[group], checks[group] = camera, info, check
            iou = {v: round(c['iou'], 3) for v, c in checks[group].items()}
            print(group, groups[group]['footedness'], 'FOCUS-O views', groups[group]['focus_o_views'], 'IoU', iou,
                  'uncertain', groups[group]['view_pose_uncertain'], flush=True)
    (args.output / 'cameras.json').write_text(json.dumps(dict(
        convention='OpenCV: x right, y down, z forward; X_cam = R X_world + t; u = cx + f X/Z, v = cy + f Y/Z (frame: rectified landscape '
                   '480 x 640 as fed to the FOCUS predictor and FOCUS-O)',
        world='frame of candidate_mm.obj: millimetres, origin at the A4 centre, x toward the paper right, y toward the paper top, '
              'z out of the paper, sole near z = 0; t is in millimetres for world points in millimetres',
        distortion='null: the frame is rectified (source K / distortion and the rectification are in groups.json, frame)',
        cameras=cameras)), encoding='utf-8')
    (args.output / 'groups.json').write_text(json.dumps(groups, indent=1), encoding='utf-8')
    (args.output / 'camera_selfcheck.json').write_text(json.dumps(checks, indent=1), encoding='utf-8')
    iou = [c['iou'] for g in checks.values() for c in g.values()]
    cover = [c['mask_pixels_covered_by_mesh'] for g in checks.values() for c in g.values()]
    inside = [c['mesh_pixels_inside_mask'] for g in checks.values() for c in g.values()]
    print('self-check, %d groups x 3 views: IoU min %.3f median %.3f; mask pixels covered by the mesh min %.3f median %.3f; '
          'mesh pixels inside the mask min %.3f median %.3f' % (len(checks), min(iou), np.median(iou), min(cover), np.median(cover),
                                                                min(inside), np.median(inside)))


if __name__ == '__main__':
    main()
