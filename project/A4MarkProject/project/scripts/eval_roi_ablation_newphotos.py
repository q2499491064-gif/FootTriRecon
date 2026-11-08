"""C6-H1 on the new-board photos (no ground truth): ROI virtual camera vs the current full-frame input.

For every development group with three landscape views and a B2 calibration:
  1. remove lens distortion with the group's calibrated K/distortion,
  2. build the network input the way the current pipeline does (fixed 90 deg rotation to portrait,
     whole frame letter-boxed to 480x640)  -> variant ``baseline``,
  3. or zoom a virtual camera onto the foot (ROI from the baseline prediction's own mask)
     -> variants ``roi_<mode>_m<margin>``,
  4. run the unmodified official TOC predictor,
  5. match pixels across the three views by their predicted template coordinates (TOC; mutual
     nearest neighbours) and triangulate the two viewing rays with the calibrated cameras:
     the distance between the rays (mm, board frame) is a ground-truth-free multi-view
     consistency residual.

Camera poses come from B2 (board frame, mm). This measures how consistent the *predicted
correspondences* are, not metric accuracy of the foot.

    python scripts/eval_roi_ablation_newphotos.py \
        --manifest <datasets>/MarkA4photos-new/manifest.json \
        --calibration outputs/b2_calib_v2_rigid/groups.json --output outputs/c6_h1_newphotos
"""
import argparse
import importlib
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
f3d = importlib.import_module('eval_roi_ablation_foot3d')       # loads FOCUS paths, model helpers
from reconstruction.roi_crop import rotate_camera, shift_camera  # noqa: E402
from reconstruction.roi_crop.multiview import (letterbox_camera, net_rays_board, portrait_intrinsics,  # noqa: E402
                                               render_virtual, roi_in_portrait, skew_distance)


@torch.no_grad()
def predict_toc(model, images_rgb, device):
    x = torch.from_numpy(np.stack(images_rgb) / 255.0).float().permute(0, 3, 1, 2).to(device)
    p = model(x)
    return p['TOC'].cpu().numpy(), p['hm'][:, 0].cpu().numpy(), \
        np.exp(0.5 * p['TOC_unc_log_var'].cpu().numpy()).mean(axis=1)


def pair_consistency(cams, tocs, masks, tocstd, poses_list, rng, max_pts=20000, toc_thr=0.02, unc_max=0.08,
                     frame_rotations=None):
    """``frame_rotations``: per view, the camera rotation of the quarter turn applied before the virtual camera
    (default: the fixed clockwise turn of the current pipeline)."""
    frame_rotations = frame_rotations or [None] * len(cams)
    out = {}
    names = list(range(len(cams)))
    pts = []
    for i in names:
        m = masks[i] & (tocstd[i] < unc_max)
        ys, xs = np.nonzero(m)
        if len(xs) > max_pts:
            pick = rng.choice(len(xs), max_pts, replace=False)
            xs, ys = xs[pick], ys[pick]
        pts.append((xs, ys, tocs[i][:, ys, xs].T))
    for i, j in combinations(names, 2):
        xi, yi, ci = pts[i]
        xj, yj, cj = pts[j]
        if len(xi) < 50 or len(xj) < 50:
            out[f'{i}-{j}'] = dict(n=0)
            continue
        tree_j, tree_i = cKDTree(cj), cKDTree(ci)
        dij, nn_ij = tree_j.query(ci)
        _, nn_ji = tree_i.query(cj)
        mutual = (nn_ji[nn_ij] == np.arange(len(ci))) & (dij < toc_thr)
        ia = np.nonzero(mutual)[0]
        if len(ia) < 20:
            out[f'{i}-{j}'] = dict(n=int(len(ia)))
            continue
        ib = nn_ij[ia]
        extra_i = {} if frame_rotations[i] is None else dict(frame_rotation=frame_rotations[i])
        extra_j = {} if frame_rotations[j] is None else dict(frame_rotation=frame_rotations[j])
        d1, c1 = net_rays_board(cams[i], np.column_stack((xi[ia], yi[ia])), poses_list[i][0], **extra_i)
        d2, c2 = net_rays_board(cams[j], np.column_stack((xj[ib], yj[ib])), poses_list[j][0], **extra_j)
        dist, mid, s1, s2 = skew_distance(c1, d1, c2, d2)
        # the board frame (x right, y down) has +z into the paper: the foot and the cameras are at z < 0.
        # keep points in front of both cameras and not below the paper plane (5 mm tolerance)
        side = np.sign(c1[2])
        front = (s1 > 0) & (s2 > 0) & (mid[:, 2] * side > -5.0)
        dist = dist[front]
        out[f'{i}-{j}'] = dict(n=int(front.sum()), n_candidates=int(len(ia)),
                               median_mm=float(np.median(dist)) if len(dist) else None,
                               p90_mm=float(np.percentile(dist, 90)) if len(dist) else None,
                               mean_toc_gap=float(dij[ia][front].mean()) if front.any() else None)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--margins', nargs='*', type=float, default=[1.4, 1.8, 2.4])
    parser.add_argument('--modes', nargs='*', default=['shift', 'rotate'])
    parser.add_argument('--groups', nargs='*', default=None, help='restrict to these group ids')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    calib = json.loads(args.calibration.read_text(encoding='utf-8'))
    root = args.manifest.parent
    device = torch.device('cuda')
    model, digest = f3d.load_model(device)
    makers = dict(shift=shift_camera, rotate=rotate_camera)
    variants = {'baseline': None}
    for mode in args.modes:
        for m in args.margins:
            variants[f'roi_{mode}_m{m}'] = (mode, m)
    rng = np.random.default_rng(0)
    started = time.time()
    per_group = {}
    for group in manifest['groups']:
        gid = group['group_id']
        if args.groups and gid not in args.groups:
            continue
        entry = calib.get(gid, {})
        fit = None
        if entry.get('selected'):
            fit = entry['selection']['fits'][entry['selected']]
        views = {v: root / r['path'] for v, r in group['views'].items()}
        if group['split'] != 'dev' or fit is None or entry.get('portrait_hypothesis') or len(views) != 3 \
                or any(r['width'] < r['height'] for r in group['views'].values()):
            continue
        poses = {p['view']: p for p in fit['per_view']}
        if set(poses) != {'top', 'medial', 'lateral'}:
            continue
        order = ['top', 'medial', 'lateral']
        views = {v: views[v] for v in order}
        K = np.array(fit['K'])
        size_wh = tuple(fit['size_wh'])
        dist = np.array(fit['distortion'])
        Kp, _ = portrait_intrinsics(K, size_wh)
        size_p = (size_wh[1], size_wh[0])
        portrait = {}
        for name, path in views.items():
            raw = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            portrait[name] = cv2.rotate(cv2.undistort(raw, K, dist, None, K), cv2.ROTATE_90_CLOCKWISE)
        base_cam = letterbox_camera(Kp, size_p)
        base_imgs = [render_virtual(portrait[n], base_cam) for n in order]
        base_hm = f3d.predict(model, base_imgs, device)['hm']
        base_masks = [f3d.largest_island(base_hm[i]) for i in range(3)]
        record = {}
        for vname, spec in variants.items():
            if spec is None:
                cams = [base_cam] * 3
            else:
                mode, margin = spec
                cams = []
                for i, n in enumerate(order):
                    try:
                        cams.append(makers[mode](Kp, roi_in_portrait(base_cam, base_masks[i], margin, size_p)))
                    except ValueError:
                        cams.append(base_cam)
            imgs = [render_virtual(portrait[n], cams[i]) for i, n in enumerate(order)]
            toc, hm, tstd = predict_toc(model, imgs, device)
            masks = [f3d.largest_island(hm[i]) for i in range(3)]
            poses_list = [(poses[n], K) for n in order]
            pairs = pair_consistency(cams, toc, masks, tstd, poses_list, rng)
            record[vname] = dict(
                zoom=[float(c.Kv[0, 0] / base_cam.Kv[0, 0]) for c in cams],
                mask_px=[int(m.sum()) for m in masks],
                toc_std_mean=[float(tstd[i][masks[i]].mean()) if masks[i].any() else None for i in range(3)],
                pairs=pairs)
        per_group[gid] = record
        b = record['baseline']['pairs']
        print(gid, 'baseline pair medians (mm):',
              {k: (round(v['median_mm'], 1) if v.get('median_mm') is not None else None) for k, v in b.items()},
              f'{time.time() - started:.0f}s', flush=True)
    (args.output / 'per_group.json').write_text(json.dumps(per_group, indent=1), encoding='utf-8')
    summary = summarize(per_group, variants, digest)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text(to_markdown(summary), encoding='utf-8')
    print('wrote', args.output)


def summarize(per_group, variants, digest):
    rows = {}
    for v in variants:
        med, p90, n, zoom, mpx, ts = [], [], [], [], [], []
        for gid, rec in per_group.items():
            r = rec[v]
            for k, p in r['pairs'].items():
                if p.get('median_mm') is not None:
                    med.append(p['median_mm'])
                    p90.append(p['p90_mm'])
                    n.append(p['n'])
            zoom.append(np.mean(r['zoom']))
            mpx.append(np.mean(r['mask_px']))
            ts.append(np.mean([t for t in r['toc_std_mean'] if t is not None]))
        rows[v] = dict(n_pairs=len(med), median_of_median_mm=float(np.median(med)) if med else None,
                       mean_median_mm=float(np.mean(med)) if med else None,
                       mean_p90_mm=float(np.mean(p90)) if p90 else None, mean_matches=float(np.mean(n)) if n else None,
                       mean_zoom=float(np.mean(zoom)), mean_mask_px=float(np.mean(mpx)),
                       mean_toc_std=float(np.mean(ts)))
    # paired differences per (group, pair)
    for v in variants:
        if v == 'baseline':
            continue
        d, better = [], 0
        for gid, rec in per_group.items():
            for k, p in rec[v]['pairs'].items():
                b = rec['baseline']['pairs'].get(k, {})
                if p.get('median_mm') is not None and b.get('median_mm') is not None:
                    d.append(p['median_mm'] - b['median_mm'])
                    better += p['median_mm'] < b['median_mm']
        if d:
            rng = np.random.default_rng(0)
            boots = [np.mean(rng.choice(d, len(d))) for _ in range(2000)]
            rows[v]['delta_median_mm'] = dict(mean=float(np.mean(d)), ci95=[float(np.percentile(boots, 2.5)),
                                              float(np.percentile(boots, 97.5))], frac_better=better / len(d), n=len(d))
    return dict(checkpoint_sha256=digest, groups=sorted(per_group), variants=rows)


def to_markdown(summary):
    lines = [f"Checkpoint `{summary['checkpoint_sha256'][:12]}…`；{len(summary['groups'])} 个开发组（三视图均为横拍且有 B2 标定）。"
             "指标：三视图两两按 TOC 互为最近邻配对后三角化的射线间距（mm，板坐标系），无真值，只衡量预测对应关系的多视图一致性。", '',
             '| 变体 | 视图对数 | 射线间距中位数的中位数(mm) | 射线间距中位数均值(mm) | p90 均值(mm) | 平均配对数 | 平均放大 | 足部 mask 像素 | TOC 不确定度 | Δ中位射线间距(mm) [95% CI] | 改善占比 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for v, e in summary['variants'].items():
        d = e.get('delta_median_mm')
        delta_cell = '' if d is None else f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        frac_cell = '' if d is None else f"{100 * d['frac_better']:.0f}%"
        if e['n_pairs'] == 0:
            lines.append(f"| {v} | 0 | | | | | ×{e['mean_zoom']:.2f} | {e['mean_mask_px']:.0f} | {e['mean_toc_std']:.4f} | | |")
            continue
        lines.append(f"| {v} | {e['n_pairs']} | {e['median_of_median_mm']:.2f} | {e['mean_median_mm']:.2f} | "
                     f"{e['mean_p90_mm']:.2f} | {e['mean_matches']:.0f} | ×{e['mean_zoom']:.2f} | "
                     f"{e['mean_mask_px']:.0f} | {e['mean_toc_std']:.4f} | {delta_cell} | {frac_cell} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
