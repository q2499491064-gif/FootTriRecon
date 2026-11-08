"""5e / E3 on the new photos: does the in-plane orientation of the network input change multi-view consistency?

Same chain as eval_roi_ablation_newphotos.py (undistort with the B2 camera, fixed 90 deg turn to portrait,
whole-frame letter-box), but the 480x640 network input is additionally rotated by 0/90/180/270 degrees
(np.rot90); every output map is rotated back to the baseline network frame, so the calibrated cameras and the
TOC-based pairing/triangulation are unchanged. Also evaluates simple test-time ensembles
(mean TOC over rotations). No ground truth: the metric is the ray-to-ray distance (mm, board frame) of
mutually-nearest TOC matches across the three views.

    python scripts/eval_rotation_tta_newphotos.py --manifest <manifest.json> \
        --calibration outputs/b2_calib_v2_rigid/groups.json --output outputs/c6_5e_newphotos
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
np_mod = importlib.import_module('eval_roi_ablation_newphotos')     # pair_consistency, predict_toc, f3d
f3d = np_mod.f3d
from reconstruction.roi_crop.multiview import letterbox_camera, portrait_intrinsics, render_virtual  # noqa: E402
from reconstruction.roi_crop.tta import rotate_image, unrotate_map  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    calib = json.loads(args.calibration.read_text(encoding='utf-8'))
    root = args.manifest.parent
    device = torch.device('cuda')
    model, digest = f3d.load_model(device)
    rng = np.random.default_rng(0)
    order = ['top', 'medial', 'lateral']
    results, started = {}, time.time()
    for group in manifest['groups']:
        gid = group['group_id']
        entry = calib.get(gid, {})
        if not entry.get('selected') or group['split'] != 'dev' or entry.get('portrait_hypothesis') \
                or any(r['width'] < r['height'] for r in group['views'].values()) or len(group['views']) != 3:
            continue
        fit = entry['selection']['fits'][entry['selected']]
        poses = {p['view']: p for p in fit['per_view']}
        if set(poses) != set(order):
            continue
        K = np.array(fit['K'])
        dist = np.array(fit['distortion'])
        size_wh = tuple(fit['size_wh'])
        Kp, _ = portrait_intrinsics(K, size_wh)
        base_cam = letterbox_camera(Kp, (size_wh[1], size_wh[0]))
        net = []
        for name in order:
            raw = cv2.cvtColor(cv2.imread(str(root / group['views'][name]['path'])), cv2.COLOR_BGR2RGB)
            portrait = cv2.rotate(cv2.undistort(raw, K, dist, None, K), cv2.ROTATE_90_CLOCKWISE)
            net.append(render_virtual(portrait, base_cam))
        outs = {}
        for k in range(4):
            toc, hm, tstd = np_mod.predict_toc(model, [rotate_image(im, k) for im in net], device)
            outs[k] = (np.stack([unrotate_map(t.transpose(1, 2, 0), k).transpose(2, 0, 1) for t in toc]),
                       np.stack([unrotate_map(h, k) for h in hm]), np.stack([unrotate_map(s, k) for s in tstd]))
        variants = {f'rot{90 * k}': outs[k] for k in range(4)}
        for name, ks in (('mean_rot0_180', (0, 2)), ('mean_rot90_270', (1, 3)), ('mean_all4', (0, 1, 2, 3))):
            variants[name] = (np.mean([outs[k][0] for k in ks], 0), np.mean([outs[k][1] for k in ks], 0),
                              np.mean([outs[k][2] for k in ks], 0))
        record = {}
        for vname, (toc, hm, tstd) in variants.items():
            masks = [f3d.largest_island(hm[i]) for i in range(3)]
            pairs = np_mod.pair_consistency([base_cam] * 3, toc, masks, tstd,
                                            [(poses[n], K) for n in order], rng)
            record[vname] = dict(mask_px=[int(m.sum()) for m in masks],
                                 toc_std_mean=[float(tstd[i][masks[i]].mean()) if masks[i].any() else None for i in range(3)],
                                 pairs=pairs)
        results[gid] = record
        print(gid, {v: round(float(np.median([p['median_mm'] for p in r['pairs'].values() if p.get('median_mm') is not None] or [np.nan])), 1)
                    for v, r in record.items()}, f'{time.time() - started:.0f}s', flush=True)
    (args.output / 'per_group.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    variants = list(next(iter(results.values())))
    rows = {}
    for v in variants:
        med = [p['median_mm'] for rec in results.values() for p in rec[v]['pairs'].values() if p.get('median_mm') is not None]
        p90 = [p['p90_mm'] for rec in results.values() for p in rec[v]['pairs'].values() if p.get('p90_mm') is not None]
        n = [p['n'] for rec in results.values() for p in rec[v]['pairs'].values() if p.get('median_mm') is not None]
        px = [np.mean(rec[v]['mask_px']) for rec in results.values()]
        ts = [np.mean([t for t in rec[v]['toc_std_mean'] if t is not None]) for rec in results.values()]
        d = []
        for rec in results.values():
            for k2, p in rec[v]['pairs'].items():
                b = rec['rot0']['pairs'].get(k2, {})
                if p.get('median_mm') is not None and b.get('median_mm') is not None:
                    d.append(p['median_mm'] - b['median_mm'])
        boots = [np.mean(rng.choice(d, len(d))) for _ in range(2000)] if d else [np.nan]
        rows[v] = dict(n_pairs=len(med), median=float(np.median(med)), mean=float(np.mean(med)), p90=float(np.mean(p90)),
                       matches=float(np.mean(n)), mask_px=float(np.mean(px)), toc_std=float(np.mean(ts)),
                       delta=dict(mean=float(np.mean(d)) if d else None,
                                  ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                  frac_better=float(np.mean(np.array(d) < 0)) if d else None))
    lines = [f'Checkpoint `{digest[:12]}…`；{len(results)} 个开发组（横拍、有 B2 标定），27 个视图对；指标同 5b（射线间距，mm）。', '',
             '| 网络输入朝向 / 集成 | 射线间距中位数的中位数(mm) | 均值(mm) | p90 均值(mm) | 平均配对数 | 足部 mask 像素 | TOC 不确定度 | Δ vs rot0 [95% CI] | 改善占比 |',
             '|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for v, r in rows.items():
        d = r['delta']
        dcell = '' if v == 'rot0' or d['mean'] is None else f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        fcell = '' if v == 'rot0' or d['frac_better'] is None else f"{100 * d['frac_better']:.0f}%"
        lines.append(f"| {v} | {r['median']:.2f} | {r['mean']:.2f} | {r['p90']:.2f} | {r['matches']:.0f} | {r['mask_px']:.0f} | "
                     f"{r['toc_std']:.4f} | {dcell} | {fcell} |")
    (args.output / 'summary.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
