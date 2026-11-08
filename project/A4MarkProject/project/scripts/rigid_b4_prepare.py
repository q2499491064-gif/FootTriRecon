"""Rigid objects on the S1 board (user photos, `参考真值/rigid`): board detection (B1), poses under the locked pooled intrinsics (B2 locked, zoom 1.1667), and the 480 x 640 FOCUS frames
and cameras of the C5 chain, so that the object masks (SAM) and the B4 direct measurement run on exactly the frame geometry of the foot photos (1 px = 0.9 mm at the board distance).

    PYTHONPATH=<opencv 4.10.0.84 target dir> python scripts/rigid_b4_prepare.py --rigid <data>/参考真值/rigid --locked <data>/derived/b1_b2_locked --output <dir>

Output: `detections/` (B1 json + overlay per photo), `cameras.json` (the format of `derived/c5/b4_inputs`: K, R, t in mm, world = A4 centre, z out of the paper, 480 x 640 frame), `groups.json`
(frame description, portrait hypothesis, pose scatter per view), `frames.zip` (<group>/<view>.png, RGB 480 x 640), `poses.json` (landscape-sensor poses, rms, camera height).
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from calibrate_new_board_batch import LANDSCAPE_SIZE, to_landscape  # noqa: E402
from reconstruction.a4_first.geometry import focus_resize_pad_transform  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2 import detect_board, draw_observation, load_board_spec  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
OBJECTS = {'五边体': 'pentagon', '圆柱体': 'cylinder', '正方体': 'cube', '长方体': 'cuboid'}
C = np.array([105.0, 148.5, 0.0])           # A4 centre in the board frame
S = np.diag([1.0, -1.0, -1.0])
Q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SIZE = (1080, 1920)
AMBIGUOUS_MARGIN = 0.05


def group_id(obj, folder):
    bg = folder.replace(obj, '').replace('五变体', '').replace('背景', 'bg').replace('-更换轻微角度', '_tilt')
    return f'{OBJECTS[obj]}_{bg}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rigid', type=Path, required=True)
    ap.add_argument('--locked', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--zoom', default='(1.1667,)')
    ap.add_argument('--allow-other-opencv', action='store_true')
    a = ap.parse_args()
    check_opencv(strict=not a.allow_other_opencv)
    if a.output.exists():
        ap.error('output must not exist')
    (a.output / 'detections').mkdir(parents=True)
    fit = json.loads((a.locked / 'rigid/locked_intrinsics.json').read_text())[a.zoom]
    k = np.array(fit['K'], float)
    dist = np.array(list(fit['distortion_k1_k2_p1_p2']) + [0.0], float)
    manifest = json.loads((a.rigid / 'manifest.json').read_text())
    spec = load_board_spec()
    photos = {}
    for obj, rec in manifest['objects'].items():
        for folder, files in rec['groups'].items():
            gid = group_id(obj, folder)
            photos[gid] = {f['view']: a.rigid / f['file'] for f in files}
            assert set(photos[gid]) == set(VIEWS), gid
    transform, resize = focus_resize_pad_transform(SIZE)
    focal = float(np.sqrt(k[0, 0] * k[1, 1]) * SIZE[1] / LANDSCAPE_SIZE[0])
    principal = np.linalg.inv(transform) @ np.array([240.0, 320.0, 1.0])
    newk = np.array([[focal, 0, principal[0]], [0, focal, principal[1]], [0, 0, 1.0]])
    focusk = transform @ newk
    cameras, groups, poses_out = {}, {}, {}
    frames = zipfile.ZipFile(a.output / 'frames.zip', 'w', zipfile.ZIP_DEFLATED)
    for gid, files in sorted(photos.items()):
        cameras[gid], poses_out[gid], gviews = {}, {}, {}
        hyps = {}
        for view in VIEWS:
            path = files[view]
            obs = detect_board(path, spec)
            (a.output / 'detections' / f'{gid}__{view}.json').write_text(json.dumps(obs, indent=1), encoding='utf-8')
            img = cv2.imread(str(path))
            cv2.imwrite(str(a.output / 'detections' / f'{gid}__{view}.jpg'), draw_observation(img, obs, 1600), [cv2.IMWRITE_JPEG_QUALITY, 85])
            obs['view'] = view
            if obs['status'] != 'ok':
                print(gid, view, 'detection', obs['status'], obs.get('reason'))
                continue
            portrait = obs['image_size_wh'][0] < obs['image_size_wh'][1]
            if portrait:
                scores = {}
                for hyp in ('cw', 'ccw'):
                    pose = cal.fit_poses_fixed_intrinsics([to_landscape(obs, hyp)], LANDSCAPE_SIZE, k, dist)[0]
                    scores[hyp] = pose['rms_px']
                best = min(scores, key=scores.get)
                ambiguous = abs(scores['cw'] - scores['ccw']) / min(scores.values()) < AMBIGUOUS_MARGIN
                obs_l, hyps[view] = to_landscape(obs, best), dict(hypothesis=best, rms=scores, ambiguous=bool(ambiguous))
            else:
                obs_l = obs
            pose = cal.fit_poses_fixed_intrinsics([obs_l], LANDSCAPE_SIZE, k, dist)[0]
            rot = cv2.Rodrigues(np.array(pose['rvec']))[0]
            t = np.array(pose['tvec_mm'])
            r = Q @ rot @ S
            tt = Q @ (rot @ C + t)
            cameras[gid][view] = dict(K=focusk.tolist(), R=r.tolist(), t=tt.tolist(), width=480, height=640, distortion=None, camera_center_mm=(-r.T @ tt).tolist(),
                                      board_reprojection_rms_focus_px=None)
            poses_out[gid][view] = {kk: pose[kk] for kk in ('rvec', 'tvec_mm', 'n_points', 'rms_px', 'max_px', 'camera_center_mm', 'camera_height_mm', 'camera_height_std_mm', 'distance_mm', 'converged')}
            poses_out[gid][view]['visible_diamonds'] = obs['visible_diamonds']
            poses_out[gid][view]['capture'] = 'portrait' if portrait else 'landscape'
            # the FOCUS frame of the view: landscape sensor image (a portrait file is turned back), undistorted and rotated by Q, resized and padded
            if portrait:
                img = np.rot90(img, 1 if hyps[view]['hypothesis'] == 'cw' else 3).copy()
            mapx, mapy = cv2.initUndistortRectifyMap(k, dist, Q, newk, SIZE, cv2.CV_32FC1)
            rect = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            small = cv2.resize(rect, tuple(resize['resized_size_wh']), interpolation=cv2.INTER_AREA)
            l, tp, rr, b = resize['padding_ltrb']
            out = cv2.copyMakeBorder(small, tp, b, l, rr, cv2.BORDER_CONSTANT, value=0)
            ok, png = cv2.imencode('.png', out)
            frames.writestr(f'{gid}/{view}.png', png.tobytes())
            # board corners seen in this frame: reprojection check of the 480 x 640 camera
            pts = np.array([p['image_px'] for p in obs_l['points']], float)
            und = cv2.undistortPoints(pts[:, None, :], k, dist, R=Q, P=newk).reshape(-1, 2)
            uv = (np.c_[und, np.ones(len(und))] @ transform.T)[:, :2]
            world = np.array([[*p['board_mm'], 0.0] for p in obs_l['points']], float)
            world = (world - C) @ S
            cam = world @ r.T + tt
            proj = cam[:, :2] / cam[:, 2:] * focusk[0, 0] + focusk[:2, 2]
            cameras[gid][view]['board_reprojection_rms_focus_px'] = float(np.sqrt(np.mean(np.sum((proj - uv) ** 2, 1))))
            gviews[view] = dict(camera_height_std_mm=pose['camera_height_std_mm'], rms_source_px=pose['rms_px'], n_points=pose['n_points'], capture=poses_out[gid][view]['capture'],
                                board_reprojection_rms_focus_px=cameras[gid][view]['board_reprojection_rms_focus_px'], visible_diamonds=obs['visible_diamonds'])
        groups[gid] = dict(calibration_source='locked_pooled_intrinsics_zoom_1.1667', portrait_hypothesis=hyps or None, views=gviews,
                           frame=dict(source_K=k.tolist(), source_distortion=dist.tolist(), rectification_R=Q.tolist(), rectified_K=newk.tolist(), rectified_size_wh=list(SIZE), resize=resize))
        print(gid, {v: (round(g['rms_source_px'], 2), g['n_points'], round(g['camera_height_std_mm'], 2), round(g['board_reprojection_rms_focus_px'], 2)) for v, g in gviews.items()}, hyps or '', flush=True)
    frames.close()
    (a.output / 'cameras.json').write_text(json.dumps(dict(convention='OpenCV: x right, y down, z forward; X_cam = R X_world + t; the 480 x 640 FOCUS frame of the C5 chain', world='A4 centre origin, x paper right, y paper top, z out of the paper, mm',
                                                          distortion='null', cameras=cameras)), encoding='utf-8')
    (a.output / 'groups.json').write_text(json.dumps(groups, indent=1), encoding='utf-8')
    (a.output / 'poses.json').write_text(json.dumps(poses_out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
