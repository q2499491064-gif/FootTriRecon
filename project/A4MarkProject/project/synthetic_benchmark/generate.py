"""Generate the G-tier synthetic A4 three-view benchmark.

Usage (CPU), from the code root:
  python scripts/generate_synth_benchmark.py --source foot3d_mv --data <P> --out <OUT> --n-per-foot 10 --seed 0
<P>/foot3d_mv/<sid>/mesh.obj or <P>/Foot3D/Multiview/<sid>/mesh.obj  (Foot3D Multiview GT scans, metres)

Each sample folder:
  meta.json, cameras.json, board.json, corners.json,
  views/<view>_mask.png, views/<view>_legmask.png, contours.npz, foot_mm.npz, measurements.json
"""
import argparse
import hashlib
import json
import os

import cv2
import numpy as np

from measurement.foot_measure import measure_foot
from measurement.evaluation import infer_footedness
from measurement.objio import gt_root

from .board import sample_true_board, board_corners_world, block_squares_world
from .cameras import sample_intrinsics, sample_pose, project
from .feet import load_foot, place_on_paper, leg_extension, leg_geometry, mirror, footprint_axis
from .render import labelled_contour, board_observations

VIEWS = ('top', 'medial', 'lateral')

DEFAULT_CFG = dict(
    board=dict(block_offset_mm=1.0, block_rot_deg=0.5, pattern_rot_deg=3.0, pattern_offset_mm=5.0,
               scale_iso=0.0, scale_aniso=0.0),
    place=dict(yaw_deg=10.0, x_offset_mm=10.0, y_offset_mm=8.0),
    camera=dict(image_size=(5712, 3213), f35_choices=(28.0, 29.0), pp_sigma_frac=0.003, k1_sigma=0.01,
                top_height_mm=(350.0, 500.0), top_tilt_max_deg=25.0, side_azimuth_deg=(60.0, 110.0),
                side_elevation_deg=(25.0, 50.0), side_distance_mm=(350.0, 600.0), roll_deg=6.0,
                target_jitter_mm=15.0, portrait_top_prob=0.15),
    noise=dict(contour_sigma_px=0.8, contour_corr_px=15.0, shadow_z_mm=5.0, shadow_bias_px=(0.5, 2.5),
               saddle_sigma_px=0.15, aruco_sigma_px=0.4, min_marker_px=25, border_margin_px=5, outlier_rate=0.0),
    accept=dict(min_blocks_per_view=2, foot_margin_px=20, max_tries=50),
    leg=dict(top_height_mm=(380.0, 480.0), below_top_camera_mm=30.0, top_camera_min_dist_mm=60.0),
)

SPLITS = dict(train=('0035', '0036', '0037', '0038', '0039', '0040', '0041', '0042'),
              calib=('0043', '0044', '0045'), test=('0046', '0047', '0048'))


def split_of(sid):
    for k, v in SPLITS.items():
        if sid in v:
            return k
    return 'unassigned'


def views_ok(cams, V_foot, corners_obs, cfg):
    for v in VIEWS:
        cam = cams[v]
        W, H = cam['image_size']
        uv, depth = project(V_foot[V_foot[:, 2] <= 120.0], cam)
        m = cfg['accept']['foot_margin_px']
        if (depth <= 0).any() or uv[:, 0].min() < m or uv[:, 1].min() < m or uv[:, 0].max() > W - m or uv[:, 1].max() > H - m:
            return False
        blocks = {c['block'] for c in corners_obs[v] if c['detected'] and c['type'] == 'aruco'}
        if len(blocks) < cfg['accept']['min_blocks_per_view']:
            return False
    return True


def footprint_overlaps_blocks(V_foot, board):
    fp = V_foot[V_foot[:, 2] <= 3.0][:, :2]
    for sq in block_squares_world(board).values():
        lo, hi = sq.min(0) - 2, sq.max(0) + 2
        if ((fp >= lo) & (fp <= hi)).all(1).any():
            return True
    return False


def make_sample(V_src, F_src, footedness, rng, cfg):
    for _ in range(cfg['accept']['max_tries']):
        board = sample_true_board(rng, cfg['board'])
        V, T = place_on_paper(V_src, rng, cfg['place'])
        if footprint_overlaps_blocks(V, board):
            continue
        ax, c = footprint_axis(V)
        perp = np.array([-ax[1], ax[0]])
        medial = -perp if footedness == 'left' else perp
        s = V[V[:, 2] <= 80, :2] @ ax
        s0, L = s.min(), np.ptp(s)
        centre = np.array([*(V[V[:, 2] <= 80, :2].mean(0)), 0.0])
        intr = sample_intrinsics(rng, cfg['camera'])
        leg_geo = leg_geometry(V)
        cams = {}
        for v in VIEWS:
            cam = dict(intr)
            if v == 'top' and rng.random() < cfg['camera']['portrait_top_prob']:
                # portrait capture: same sensor rotated 90 degrees, principal-point offset kept
                Wd, Hd = intr['image_size']
                K = np.array(intr['K'])
                cx = Hd / 2 + (K[1, 2] - Hd / 2)
                cy = Wd / 2 + (K[0, 2] - Wd / 2)
                cam = dict(intr, image_size=[Hd, Wd], K=[[K[0, 0], 0, cx], [0, K[1, 1], cy], [0, 0, 1]])
            pose = sample_pose(v, centre, ax, medial, rng, cfg['camera'])
            if v == 'top' and leg_geo is not None:
                # keep the top camera clear of the shin: horizontal distance from the camera to the leg axis >= minimum
                for _ in range(50):
                    Cc = np.array(pose['C'])
                    p_ax = leg_geo[0] + leg_geo[1] * ((Cc[2] - leg_geo[0][2]) / max(leg_geo[1][2], 0.3))
                    if np.linalg.norm(Cc[:2] - p_ax[:2]) >= cfg['leg']['top_camera_min_dist_mm']:
                        break
                    pose = sample_pose(v, centre, ax, medial, rng, cfg['camera'])
            cam.update(pose)
            cams[v] = cam
        # shin proxy: top height U(range), but at least `below_top_camera_mm` under the top camera
        leg_top = min(rng.uniform(*cfg['leg']['top_height_mm']), cams['top']['C'][2] - cfg['leg']['below_top_camera_mm'])
        Vl, Fl = leg_extension(V, height=leg_top)
        corners = board_corners_world(board)
        obs, contours, masks = {}, {}, {}
        for v in VIEWS:
            ct, mask, mleg = labelled_contour(V, F_src, Vl, Fl, cams[v], rng, cfg['noise'], ax, medial, s0, L)
            contours[v], masks[v] = ct, (mask, mleg)
            obs[v] = board_observations(corners, cams[v], mask, rng, cfg['noise'])
        if views_ok(cams, V, obs, cfg):
            return dict(board=board, T=T, V=V, cams=cams, obs=obs, contours=contours, masks=masks, leg_top=float(leg_top))
    return None


def write_sample(root, name, s, F, meta, footedness):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, 'views'), exist_ok=True)
    for v in VIEWS:
        mask, mleg = s['masks'][v]
        cv2.imwrite(os.path.join(d, 'views', f'{v}_mask.png'), mask)
        cv2.imwrite(os.path.join(d, 'views', f'{v}_legmask.png'), mleg)
    cams = {v: {k: (np.asarray(x).tolist() if isinstance(x, np.ndarray) else x) for k, x in c.items()} for v, c in s['cams'].items()}
    json.dump(cams, open(os.path.join(d, 'cameras.json'), 'w'), indent=1)
    json.dump(s['board'], open(os.path.join(d, 'board.json'), 'w'), indent=1)
    json.dump(s['obs'], open(os.path.join(d, 'corners.json'), 'w'))
    np.savez_compressed(os.path.join(d, 'contours.npz'),
                        **{f'{v}_{k}': np.asarray(x) for v in VIEWS for k, x in s['contours'][v].items()})
    np.savez_compressed(os.path.join(d, 'foot_mm.npz'), V=s['V'].astype(np.float32), F=F.astype(np.int32), T=s['T'])
    m = measure_foot(s['V'], F, footedness=footedness)
    json.dump({k: v for k, v in m.items()}, open(os.path.join(d, 'measurements.json'), 'w'), indent=1, default=float)
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='foot3d_mv')
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-per-foot', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mirror', action='store_true', help='also generate the mirrored foot')
    ap.add_argument('--config', default=None, help='JSON overriding DEFAULT_CFG')
    ap.add_argument('--sids', nargs='*', default=None, help='only these scene ids (default: all under foot3d_mv)')
    a = ap.parse_args(argv)
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    if a.config:
        for k, v in json.load(open(a.config)).items():
            cfg[k].update(v)
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    base = gt_root(a.data)
    index = []
    for sid in sorted(a.sids or os.listdir(base)):
        V0, F0 = load_foot(os.path.join(base, sid, 'mesh.obj'))
        side = infer_footedness(V0, F0)
        variants = [(V0, F0, side, 'orig')]
        if a.mirror:
            Vm, Fm = mirror(V0, F0)
            variants.append((Vm, Fm, 'right' if side == 'left' else 'left', 'mirror'))
        for V, F, foot_side, tag in variants:
            for k in range(a.n_per_foot):
                seed = int(hashlib.sha256(f'{a.seed}-{sid}-{tag}-{k}'.encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(seed)
                s = make_sample(V, F, foot_side, rng, cfg)
                name = f'{sid}_{tag}_{k:03d}'
                if s is None:
                    print('FAILED', name, flush=True)
                    continue
                meta = dict(source=a.source, scan_id=sid, variant=tag, footedness=foot_side, seed=seed,
                            split=split_of(sid), spec='synth-G-v2.4', leg_top_mm=s['leg_top'])
                write_sample(a.out, name, s, F, meta, foot_side)
                index.append(dict(name=name, **meta))
                print('ok', name, flush=True)
    json.dump(index, open(os.path.join(a.out, 'index.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
