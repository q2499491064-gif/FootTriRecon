"""C6-H1 ablation on Foot3D Multiview: does a foot-ROI virtual camera help the FOCUS predictor?

Variants (all use the unmodified official TOC predictor, checkpoint hash enforced):
  baseline          : the 480x640 Foot3D image as is (what FOCUS does)
  roi_<mode>_m<x>   : foot ROI from the *baseline prediction's own mask* (deployable, no GT),
                      margin x times the tight box, virtual camera in 'shift' or 'rotate' mode
  oracle_<mode>_m<x>: ROI from the GT mask (upper bound, not deployable)

Metrics are computed in the original image frame inside the GT mask (valid region of norm_gt):
normal angular error, predicted-mask IoU, TOC uncertainty, normal uncertainty and its rank
correlation with the actual error. Reported over all views and over a 3-view subset per case
(three cameras with maximal angular separation). Paired differences against the baseline use a
cluster bootstrap over the 14 cases.

    python scripts/eval_roi_ablation_foot3d.py --data-root outputs/data/foot3d_multiview \
        --output outputs/c6_h1_foot3d
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['TORCH_HOME'] = str(ROOT / 'pretrained/torch')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/FOCUS/FOCUS-runtime'))
sys.path.insert(0, str(ROOT / 'third_party/FOCUS/FOCUS-runtime/FOCUS/utils/FOUND'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from FOCUS.toc_prediction.model import FootPredictorModel  # noqa: E402
from FOCUS.utils import mask as mask_utils  # noqa: E402
from FOCUS.utils import normals as normals_utils  # noqa: E402
from reconstruction.roi_crop.tta import rotate_image, rotated_intrinsics, unrotate_map, unrotate_normals  # noqa: E402
from reconstruction.roi_crop import (rotate_camera, rotate_normals_back, roi_from_mask,  # noqa: E402
                                     shift_camera, unwarp_to_original, warp_to_virtual)

CHECKPOINT_SHA256 = '46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb'
W, H = 480, 640
HIST_BIN_DEG = 0.01                   # pooled error percentiles come from a 0.01 degree histogram (memory)
HIST_LEN = int(180 / HIST_BIN_DEG) + 1


def hist_add(counts, err):
    """Add per-pixel angular errors (degrees) to a histogram instead of keeping every pixel in memory."""
    idx = np.minimum((np.asarray(err) / HIST_BIN_DEG).astype(np.int64), HIST_LEN - 1)
    counts += np.bincount(idx, minlength=HIST_LEN)


def hist_percentile(counts, q):
    cdf = np.cumsum(counts)
    k = int(np.searchsorted(cdf, q / 100.0 * cdf[-1]))
    return (k + 0.5) * HIST_BIN_DEG


def load_model(device):
    ck = ROOT / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError('checkpoint hash mismatch')
    model = FootPredictorModel.load(ck, device=device)
    model.eval()
    return model, digest


@torch.no_grad()
def predict(model, images_rgb, device, batch=8):
    """images_rgb: list of HxWx3 uint8 (H=640, W=480). Returns dict of numpy arrays."""
    out = dict(hm=[], norm=[], alpha=[], toc_std=[])
    for i in range(0, len(images_rgb), batch):
        x = torch.from_numpy(np.stack(images_rgb[i:i + batch]) / 255.0).float().permute(0, 3, 1, 2).to(device)
        p = model(x)
        out['hm'].append(p['hm'][:, 0].cpu().numpy())
        n = p['norm_xyz'].cpu().numpy()
        out['norm'].append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
        out['alpha'].append(normals_utils.kappa_to_alpha(p['norm_unc'][:, 0].cpu().numpy()))
        out['toc_std'].append(np.exp(0.5 * p['TOC_unc_log_var'].cpu().numpy()).mean(axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}


def largest_island(prob, thr=0.5):
    return mask_utils.largest_island_only(prob > thr)


def gt_for(root, key):
    g = cv2.imread(str(root / 'norm_gt' / f'{key}.png'))
    valid = np.any(g > 0, axis=-1)
    xyz = (g[..., ::-1] / 255.0 - 0.5) * 2
    xyz /= np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-9)
    return valid, xyz


def metrics(pred_norm_hwc, pred_hm, pred_alpha, pred_tocstd, gt_valid, gt_xyz):
    cos = np.clip((pred_norm_hwc * gt_xyz).sum(-1), -1, 1)
    err = np.degrees(np.arccos(cos))[gt_valid]
    mask = largest_island(pred_hm)
    inter = np.logical_and(mask, gt_valid).sum()
    union = np.logical_or(mask, gt_valid).sum()
    rho = spearmanr(pred_alpha[gt_valid], err).statistic if err.size > 10 else float('nan')
    return dict(ang_mean=float(err.mean()), ang_median=float(np.median(err)),
                p11=float((err < 11.25).mean()), p22=float((err < 22.5).mean()), p30=float((err < 30).mean()),
                iou=float(inter / max(union, 1)), toc_std=float(pred_tocstd[gt_valid].mean()),
                alpha=float(pred_alpha[gt_valid].mean()), spearman_alpha_err=float(rho),
                n_gt_px=int(gt_valid.sum()), n_pred_px=int(mask.sum())), err


def three_view_subset(images):
    """Indices of the 3 cameras with the largest minimum pairwise angle between viewing directions."""
    c = np.array([im['C'] for im in images], float).reshape(len(images), 3)
    d = c / np.linalg.norm(c, axis=1, keepdims=True)
    best, best_val = None, -1
    for combo in itertools.combinations(range(len(images)), 3):
        a = [np.degrees(np.arccos(np.clip(d[i] @ d[j], -1, 1))) for i, j in itertools.combinations(combo, 2)]
        if min(a) > best_val:
            best_val, best = min(a), combo
    return list(best), float(best_val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--margins', nargs='*', type=float, default=[1.4, 1.8, 2.4])
    parser.add_argument('--modes', nargs='*', default=['shift', 'rotate'])
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--no-oracle', action='store_true')
    parser.add_argument('--rot', type=int, default=0, choices=[0, 1, 2, 3],
                        help='network input = image rotated by this many counter-clockwise quarter turns '
                             '(1 or 3: foot horizontal); metrics are always evaluated in the original frame')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist (fresh run)')
    args.output.mkdir(parents=True)
    device = torch.device('cuda')
    model, digest = load_model(device)
    makers = dict(shift=shift_camera, rotate=rotate_camera)
    rows, errors_pool = [], {}
    started = time.time()
    cases = sorted(p.name for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    for case in cases:
        root = args.data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        cam = colmap['camera']
        K = np.array([[cam['f'], 0, cam['cx']], [0, cam['f'], cam['cy']], [0, 0, 1.0]])
        images = colmap['images']
        subset, sep = three_view_subset(images)
        keys = [os.path.splitext(im['pth'])[0] for im in images]
        imgs = [cv2.cvtColor(cv2.imread(str(root / 'rgb' / im['pth'])), cv2.COLOR_BGR2RGB) for im in images]
        assert imgs[0].shape[:2] == (H, W), imgs[0].shape
        gts = [gt_for(root, k) for k in keys]
        Kr, (Wr, Hr) = rotated_intrinsics(K, (W, H), args.rot)         # network frame (rotated image)
        imgs_r = [rotate_image(im, args.rot) for im in imgs]
        base = predict(model, imgs_r, device)                         # maps in the rotated frame
        variants = {'baseline': None}
        for mode in args.modes:
            for m in args.margins:
                variants[f'roi_{mode}_m{m}'] = (mode, m, 'pred')
                if not args.no_oracle:
                    variants[f'oracle_{mode}_m{m}'] = (mode, m, 'gt')
        aspect = Wr / Hr
        for vname, spec in variants.items():
            if spec is None:
                per_image = []
                for i in range(len(imgs)):
                    norm_o = unrotate_normals(base['norm'][i].transpose(1, 2, 0), args.rot)
                    met, err = metrics(norm_o, unrotate_map(base['hm'][i], args.rot),
                                       unrotate_map(base['alpha'][i].astype(np.float32), args.rot),
                                       unrotate_map(base['toc_std'][i].astype(np.float32), args.rot), *gts[i])
                    met.update(roi_scale=1.0, roi_fallback=False)
                    per_image.append((met, err))
            else:
                mode, margin, source = spec
                cams, warped, fallback = [], [], []
                for i in range(len(imgs)):
                    if source == 'pred':
                        src_mask = largest_island(base['hm'][i])
                    else:
                        src_mask = rotate_image(gts[i][0].astype(np.uint8), args.rot).astype(bool)
                    try:
                        roi = roi_from_mask(src_mask, margin=margin, aspect=aspect)
                        vc = makers[mode](Kr, roi, out_size=(Wr, Hr))
                        fallback.append(False)
                    except ValueError:
                        vc = makers[mode](Kr, (Wr / 2 - 0.5, Hr / 2 - 0.5, Wr, Hr), out_size=(Wr, Hr))
                        fallback.append(True)
                    cams.append(vc)
                    warped.append(warp_to_virtual(imgs_r[i], vc, cv2.INTER_CUBIC))
                pv = predict(model, warped, device)
                per_image = []
                for i in range(len(imgs)):
                    vc = cams[i]
                    norm_r = np.stack([unwarp_to_original(pv['norm'][i][c], vc, (Wr, Hr)) for c in range(3)], -1)
                    norm_r = rotate_normals_back(norm_r, vc)
                    norm_r /= np.maximum(np.linalg.norm(norm_r, axis=-1, keepdims=True), 1e-9)
                    norm_o = unrotate_normals(norm_r, args.rot)
                    hm_o = unrotate_map(unwarp_to_original(pv['hm'][i], vc, (Wr, Hr)), args.rot)
                    al_o = unrotate_map(unwarp_to_original(pv['alpha'][i].astype(np.float32), vc, (Wr, Hr)), args.rot)
                    ts_o = unrotate_map(unwarp_to_original(pv['toc_std'][i].astype(np.float32), vc, (Wr, Hr)), args.rot)
                    met, err = metrics(norm_o, hm_o, al_o, ts_o, *gts[i])
                    met.update(roi_scale=float(vc.Kv[0, 0] / Kr[0, 0]), roi_fallback=fallback[i])
                    per_image.append((met, err))
        # store
            for i, (met, err) in enumerate(per_image):
                rows.append(dict(case=case, image=keys[i], variant=vname, in_3view=bool(i in subset), **met))
                hist_add(errors_pool.setdefault((vname, i in subset), np.zeros(HIST_LEN, np.int64)), err)
        print(f'case {case}: {len(imgs)} images, 3-view subset {subset} (min separation {sep:.0f} deg), '
              f'{time.time() - started:.0f}s elapsed', flush=True)

    fields = list(rows[0].keys())
    with (args.output / 'per_image.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, errors_pool, digest, cases, args)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text(to_markdown(summary), encoding='utf-8')
    print('wrote', args.output, f'{time.time() - started:.0f}s')


def bootstrap_delta(rows, variant, key, subset_only, n=2000, seed=0):
    """Paired mean difference (variant - baseline) with a cluster bootstrap over cases."""
    by_case = {}
    base = {(r['case'], r['image']): r for r in rows if r['variant'] == 'baseline'}
    for r in rows:
        if r['variant'] != variant or (subset_only and not r['in_3view']):
            continue
        b = base[(r['case'], r['image'])]
        by_case.setdefault(r['case'], []).append(r[key] - b[key])
    cases = sorted(by_case)
    all_d = np.concatenate([by_case[c] for c in cases])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.choice(len(cases), len(cases))
        means.append(np.concatenate([by_case[cases[j]] for j in pick]).mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(all_d.mean()), float(lo), float(hi), float((all_d < 0).mean())


def summarize(rows, errors_pool, digest, cases, args):
    out = dict(checkpoint_sha256=digest, cases=cases, torch=torch.__version__, device=torch.cuda.get_device_name(0),
               margins=args.margins, modes=args.modes, subsets={})
    variants = sorted({r['variant'] for r in rows}, key=lambda v: (v != 'baseline', v))
    for subset_name, only in (('all_views', False), ('three_views', True)):
        table = {}
        for v in variants:
            sel = [r for r in rows if r['variant'] == v and (r['in_3view'] or not only)]
            pooled = errors_pool[(v, True)] if only else errors_pool[(v, True)] + errors_pool.get(
                (v, False), np.zeros(HIST_LEN, np.int64))
            entry = dict(n_images=len(sel),
                         ang_mean=float(np.mean([r['ang_mean'] for r in sel])),
                         ang_median=float(np.mean([r['ang_median'] for r in sel])),
                         pooled_p50=hist_percentile(pooled, 50), pooled_p90=hist_percentile(pooled, 90),
                         p11=float(np.mean([r['p11'] for r in sel])), p22=float(np.mean([r['p22'] for r in sel])),
                         p30=float(np.mean([r['p30'] for r in sel])), iou=float(np.mean([r['iou'] for r in sel])),
                         toc_std=float(np.mean([r['toc_std'] for r in sel])),
                         alpha=float(np.mean([r['alpha'] for r in sel])),
                         spearman=float(np.nanmean([r['spearman_alpha_err'] for r in sel])),
                         roi_scale=float(np.mean([r['roi_scale'] for r in sel])),
                         fallback=int(sum(bool(r['roi_fallback']) for r in sel)))
            if v != 'baseline':
                for key in ('ang_mean', 'ang_median', 'iou', 'toc_std'):
                    d, lo, hi, frac = bootstrap_delta(rows, v, key, only)
                    entry[f'delta_{key}'] = dict(mean=d, ci95=[lo, hi], frac_images_lower=frac)
            table[v] = entry
        out['subsets'][subset_name] = table
    return out


def to_markdown(summary):
    lines = [f"Checkpoint SHA-256 `{summary['checkpoint_sha256'][:12]}…`，Torch {summary['torch']}，{summary['device']}，"
             f"{len(summary['cases'])} 例。ROI 来源：`roi_*` 用基线预测自己的 mask（可部署），`oracle_*` 用 GT mask（上界）。", '']
    for name, title in (('all_views', '全视图'), ('three_views', '3 视图子集（每例 3 台夹角最大的相机）')):
        lines += [f'### {title}', '',
                  '| 变体 | 图像数 | 法线角误差均值(°) | 逐图中位数均值(°) | <11.25° | <22.5° | <30° | mask IoU | TOC 不确定度 | 法线不确定度 α(°) | α–误差 Spearman | 平均放大 | 回退 | Δ均值误差(°) [95% CI] | Δ IoU [95% CI] |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
        for v, e in summary['subsets'][name].items():
            dm = e.get('delta_ang_mean')
            di = e.get('delta_iou')
            fmt = (lambda d: '' if d is None else f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
            fmt3 = (lambda d: '' if d is None else f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
            lines.append(f"| {v} | {e['n_images']} | {e['ang_mean']:.2f} | {e['ang_median']:.2f} | {100*e['p11']:.1f}% | "
                         f"{100*e['p22']:.1f}% | {100*e['p30']:.1f}% | {e['iou']:.3f} | {e['toc_std']:.4f} | {e['alpha']:.2f} | "
                         f"{e['spearman']:.2f} | ×{e['roi_scale']:.2f} | {e['fallback']} | {fmt(dm)} | {fmt3(di)} |")
        lines.append('')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
