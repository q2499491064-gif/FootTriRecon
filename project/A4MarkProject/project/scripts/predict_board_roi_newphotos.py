"""5g: board-geometry foot ROI for the FOCUS TOC predictor on the new-board photos (no ground truth).

The sheet is on the floor and the foot stands on it, so the foot lies in the box sheet x [0, h] mm. Projecting that
box with the B2 camera gives a foot region that does not depend on any network prediction (the 5d result showed that
prediction-derived regions fail exactly on the images where FOCUS fails). Per view the script runs the unmodified
official TOC predictor on

  baseline      current pipeline: whole frame, fixed clockwise turn to portrait, letter-box 480 x 640
  full_<role>   whole frame, 4 in-plane orientations
  board<h>_<role>  ROI = bounding box of the projected box (h = 100 / 150 mm), grown to the network aspect, no margin
  *_mean_hor / *_mean_ver  mean of the two opposite orientations (same virtual camera, rotated by 180 degrees)

Orientation roles are relative to the sheet's long axis (the foot axis): ``hor`` = long axis horizontal in the
network input (what 5e / 5f found better on Foot3D), ``ver90`` / ``ver270`` = vertical, ``hor180`` = ``hor`` turned
by 180 degrees. Landscape inputs are 640 x 480 (W x H), portrait inputs 480 x 640.

Without ground truth the metric is the ray-to-ray distance (mm, board frame) of mutually-nearest TOC matches
between the three calibrated views, plus the empty-mask rate and the TOC uncertainty. Quantised predictions and the
virtual cameras are saved so that the metrics can be recomputed on a CPU machine.

    python scripts/predict_board_roi_newphotos.py --manifest <datasets>/MarkA4photos-new/manifest.json \
        --calibration outputs/b2_calib_v2_rigid/groups.json --output outputs/c6_5g_newphotos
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
from reconstruction.roi_crop.board_roi import build_camera, long_axis_rotation  # noqa: E402
from reconstruction.roi_crop.multiview import render_virtual  # noqa: E402
from reconstruction.roi_crop.tta import rotate_image, unrotate_map  # noqa: E402

ORDER = ['top', 'medial', 'lateral']
ROLES = {'hor': 0, 'ver90': 1, 'hor180': 2, 'ver270': 3}          # quarter turns added to the long-axis rotation
KINDS = ['full', 'board100', 'board150']
EMPTY_MASK_PX = 200                                                # largest island below this = no foot found
MEANS = {'mean_hor': ('hor', 'hor180'), 'mean_ver': ('ver90', 'ver270')}


def usable(group, entry):
    if not entry.get('selected') or group['split'] != 'dev' or entry.get('portrait_hypothesis'):
        return False
    return len(group['views']) == 3 and all(r['width'] >= r['height'] for r in group['views'].values())


def predict_view(model, device, image_k, cam):
    toc, hm, tstd = np_mod.predict_toc(model, [render_virtual(image_k, cam)], device)
    return dict(toc=toc[0], hm=hm[0], tstd=tstd[0])


def mean_prediction(a, b):
    """Mean of a prediction and its 180-degree partner, brought back to a's frame (TOC is a template coordinate)."""
    return dict(toc=0.5 * (a['toc'] + unrotate_map(b['toc'].transpose(1, 2, 0), 2).transpose(2, 0, 1)),
                hm=0.5 * (a['hm'] + unrotate_map(b['hm'], 2)), tstd=0.5 * (a['tstd'] + unrotate_map(b['tstd'], 2)))


def view_stats(pred):
    mask = f3d.largest_island(pred['hm'])
    ys, xs = np.nonzero(mask)
    px = int(mask.sum())
    touches = bool(px and (xs.min() == 0 or ys.min() == 0 or xs.max() == mask.shape[1] - 1
                           or ys.max() == mask.shape[0] - 1))
    return mask, dict(mask_px=px, empty=px < EMPTY_MASK_PX, touches_border=touches,
                      toc_std_mean=float(pred['tstd'][mask].mean()) if px else None)


def save_prediction(path, pred):
    keep = pred['hm'] > 0.3
    np.savez_compressed(
        path, hm=np.round(np.clip(pred['hm'], 0, 1) * 255).astype(np.uint8),
        toc=np.where(keep[None], np.round(np.clip(pred['toc'], 0, 1) * 65535), 0).astype(np.uint16),
        tstd=np.where(keep, pred['tstd'], 0).astype(np.float16))


def process_group(model, device, group, entry, root, out_dir, rng, save):
    fit = entry['selection']['fits'][entry['selected']]
    poses = {p['view']: p for p in fit['per_view']}
    if set(poses) != set(ORDER):
        return None
    K = np.array(fit['K'])
    dist = np.array(fit['distortion'])
    size_wh = tuple(fit['size_wh'])
    store, cameras = {}, {}
    for name in ORDER:
        raw = cv2.cvtColor(cv2.imread(str(root / group['views'][name]['path'])), cv2.COLOR_BGR2RGB)
        if raw.shape[1::-1] != size_wh:
            raise RuntimeError(f"{group['group_id']}/{name}: image size {raw.shape[1::-1]} != calibrated {size_wh}")
        undistorted = cv2.undistort(raw, K, dist, None, K)
        kh = long_axis_rotation(K, poses[name]['rvec'], poses[name]['tvec_mm'])
        wanted = [('baseline', 'full', 3)] + [(f'{kind}_{role}', kind, (kh + add) % 4)
                                              for kind in KINDS for role, add in ROLES.items()]
        rotated = {}
        for variant, kind, k in wanted:
            if k not in rotated:
                rotated[k] = rotate_image(undistorted, k)
            cam, info, mk = build_camera(kind, K, size_wh, poses[name], k)
            pred = predict_view(model, device, rotated[k], cam)
            store[(name, variant)] = dict(pred=pred, cam=cam, mk=mk)
            cameras[f'{name}/{variant}'] = dict(info, H=cam.H.tolist(), Kv=cam.Kv.tolist(), long_axis_k=int(kh))
    variants = ['baseline'] + [f'{kind}_{role}' for kind in KINDS for role in ROLES]
    for kind in KINDS:
        for mean, (r1, r2) in MEANS.items():
            variants.append(f'{kind}_{mean}')
            for name in ORDER:
                a, b = store[(name, f'{kind}_{r1}')], store[(name, f'{kind}_{r2}')]
                store[(name, f'{kind}_{mean}')] = dict(pred=mean_prediction(a['pred'], b['pred']), cam=a['cam'],
                                                       mk=a['mk'])
    record = {}
    for variant in variants:
        masks, stats = [], []
        for name in ORDER:
            mask, st = view_stats(store[(name, variant)]['pred'])
            masks.append(mask)
            stats.append(st)
        cams = [store[(n, variant)]['cam'] for n in ORDER]
        pairs = np_mod.pair_consistency(
            cams, [store[(n, variant)]['pred']['toc'] for n in ORDER], masks,
            [store[(n, variant)]['pred']['tstd'] for n in ORDER], [(poses[n], K) for n in ORDER], rng,
            frame_rotations=[store[(n, variant)]['mk'] for n in ORDER])
        base_scale = store[(ORDER[0], 'baseline')]['cam'].Kv[0, 0]
        record[variant] = dict(
            zoom=[float(store[(n, variant)]['cam'].Kv[0, 0] / base_scale) for n in ORDER],
            views=dict(zip(ORDER, stats)), pairs=pairs)
    if save:
        gdir = out_dir / 'preds' / group['group_id'].replace('/', '__')
        gdir.mkdir(parents=True, exist_ok=True)
        for (name, variant), item in store.items():
            if 'mean' not in variant:
                save_prediction(gdir / f'{name}__{variant}.npz', item['pred'])
    return record, cameras


def summarize(per_group, variants, digest, n_boot=2000):
    rows = {}
    for v in variants:
        med, p90, nm, zoom, mpx, ts, empty, border, nviews, pairs_total = [], [], [], [], [], [], 0, 0, 0, 0
        for rec in per_group.values():
            r = rec[v]
            zoom.append(np.mean(r['zoom']))
            for st in r['views'].values():
                nviews += 1
                empty += st['empty']
                border += st['touches_border']
                if not st['empty']:
                    mpx.append(st['mask_px'])
                    ts.append(st['toc_std_mean'])
            for p in r['pairs'].values():
                pairs_total += 1
                if p.get('median_mm') is not None:
                    med.append(p['median_mm'])
                    p90.append(p['p90_mm'])
                    nm.append(p['n'])
        rows[v] = dict(n_pairs=len(med), pairs_total=pairs_total, empty_mask_rate=empty / nviews,
                       border_touch_rate=border / nviews,
                       median_of_median_mm=float(np.median(med)) if med else None,
                       mean_median_mm=float(np.mean(med)) if med else None,
                       mean_p90_mm=float(np.mean(p90)) if p90 else None, mean_matches=float(np.mean(nm)) if nm else None,
                       mean_zoom=float(np.mean(zoom)), mean_mask_px=float(np.mean(mpx)) if mpx else None,
                       mean_toc_std=float(np.mean(ts)) if ts else None)
    rng = np.random.default_rng(0)
    for v in variants:
        if v == 'baseline':
            continue
        per_g, better, n = [], 0, 0
        for rec in per_group.values():
            d = []
            for k, p in rec[v]['pairs'].items():
                b = rec['baseline']['pairs'].get(k, {})
                if p.get('median_mm') is not None and b.get('median_mm') is not None:
                    d.append(p['median_mm'] - b['median_mm'])
            if d:
                per_g.append(np.mean(d))
                better += sum(x < 0 for x in d)
                n += len(d)
        if per_g:
            boots = [np.mean(rng.choice(per_g, len(per_g))) for _ in range(n_boot)]
            rows[v]['delta_median_mm'] = dict(mean=float(np.mean(per_g)), ci95=[float(np.percentile(boots, 2.5)),
                                              float(np.percentile(boots, 97.5))], frac_pairs_better=better / n,
                                              n_pairs=n, n_groups=len(per_g))
    return dict(checkpoint_sha256=digest, groups=sorted(per_group), variants=rows)


def to_markdown(summary):
    lines = [f"Checkpoint `{summary['checkpoint_sha256'][:12]}…`；{len(summary['groups'])} 个开发组（三视图均为横拍且有 B2 标定）。"
             "指标：三视图两两按 TOC 互为最近邻配对后三角化的射线间距（mm，板坐标系），无真值，只衡量预测对应关系的多视图一致性；"
             "Δ 为相对 baseline（当前链路）的逐视图对差，置信区间按组自助法。", '',
             '| 变体 | 有效视图对/总数 | 射线间距中位数的中位数(mm) | 中位数均值(mm) | p90 均值(mm) | 平均配对数 | 空 mask 率 | 碰到边界率 | '
             '足部 mask 像素 | TOC 不确定度 | 放大 | Δ中位射线间距(mm) [95% CI] | 变好占比 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for v, e in summary['variants'].items():
        d = e.get('delta_median_mm')
        delta = '' if d is None else f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        frac = '' if d is None else f"{100 * d['frac_pairs_better']:.0f}%"

        def f(x, fmt):
            return '' if x is None else format(x, fmt)
        lines.append(f"| {v} | {e['n_pairs']}/{e['pairs_total']} | {f(e['median_of_median_mm'], '.2f')} | "
                     f"{f(e['mean_median_mm'], '.2f')} | {f(e['mean_p90_mm'], '.2f')} | {f(e['mean_matches'], '.0f')} | "
                     f"{100 * e['empty_mask_rate']:.0f}% | {100 * e['border_touch_rate']:.0f}% | "
                     f"{f(e['mean_mask_px'], '.0f')} | {f(e['mean_toc_std'], '.4f')} | ×{e['mean_zoom']:.2f} | {delta} | {frac} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', nargs='*', default=None, help='restrict to these group ids')
    parser.add_argument('--no-save-preds', action='store_true')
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
    started = time.time()
    per_group, all_cameras = {}, {}
    for group in manifest['groups']:
        gid = group['group_id']
        if args.groups and gid not in args.groups:
            continue
        if not usable(group, calib.get(gid, {})):
            continue
        out = process_group(model, device, group, calib[gid], root, args.output, rng, not args.no_save_preds)
        if out is None:
            continue
        per_group[gid], all_cameras[gid] = out
        b = per_group[gid]['baseline']['pairs']
        r = per_group[gid]['board150_hor']['pairs']
        show = lambda p: {k: (round(v['median_mm'], 1) if v.get('median_mm') is not None else None) for k, v in p.items()}  # noqa: E731
        print(gid, 'baseline', show(b), '| board150_hor', show(r), f'{time.time() - started:.0f}s', flush=True)
        torch.cuda.empty_cache()
    (args.output / 'per_group.json').write_text(json.dumps(per_group, indent=1), encoding='utf-8')
    (args.output / 'cameras.json').write_text(json.dumps(all_cameras), encoding='utf-8')
    variants = list(next(iter(per_group.values())).keys())
    summary = summarize(per_group, variants, digest)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text(to_markdown(summary), encoding='utf-8')
    print('wrote', args.output, f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()
