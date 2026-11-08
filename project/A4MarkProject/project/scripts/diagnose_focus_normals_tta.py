"""5e (E1-E4): confidence stratification, test-time rotations and image attributes for FOCUS normals.

For every Foot3D Multiview image the official predictor is run on the image rotated by 0/90/180/270
degrees; each prediction is brought back to the original grid and camera frame (reconstruction/roi_crop/
tta.py, unit tested). Reported, inside the GT mask:

  E1  error stratified by the predicted angular uncertainty alpha = kappa_to_alpha(kappa): how much error is
      left when only confident pixels are kept, and the retained fraction.
  E3  error per rotation, mean-of-4 ensemble, agreement-filtered ensemble; TOC change and TOC uncertainty
      per rotation, mask IoU per rotation.
  E2  per-image error versus image / camera attributes (foot size, camera distance, sharpness, brightness, ...),
      and the same attributes for the cases that look worse (0043-0048) versus the rest.
  E4  spatial distribution is in diagnose_focus_normals.py (edge distance, vertical position, tilt).

    python scripts/diagnose_focus_normals_tta.py --data-root outputs/data/foot3d_multiview --output outputs/c6_5e_tta
"""
import argparse
import hashlib
import json
import os
import sys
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
from reconstruction.roi_crop.tta import rotate_image, unrotate_map, unrotate_normals  # noqa: E402

CHECKPOINT_SHA256 = '46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb'


def ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


@torch.no_grad()
def predict_rotated(model, img, k, device):
    x = torch.from_numpy(rotate_image(img, k) / 255.0).float().permute(2, 0, 1)[None].to(device)
    p = model(x)
    n = p['norm_xyz'][0].permute(1, 2, 0).cpu().numpy()
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    alpha = normals_utils.kappa_to_alpha(p['norm_unc'][0, 0].cpu().numpy())
    toc = p['TOC'][0].permute(1, 2, 0).cpu().numpy()
    tstd = np.exp(0.5 * p['TOC_unc_log_var'][0].permute(1, 2, 0).cpu().numpy()).mean(-1)
    hm = p['hm'][0, 0].cpu().numpy()
    return dict(n=unrotate_normals(n, k), alpha=unrotate_map(alpha, k), toc=unrotate_map(toc, k),
                tstd=unrotate_map(tstd, k), hm=unrotate_map(hm, k))


def image_attributes(img, gt_valid, colmap_img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(gt_valid)
    return dict(
        foot_area_px=float(gt_valid.sum()), foot_height_px=float(ys.max() - ys.min() + 1),
        foot_cy_frac=float(ys.mean() / img.shape[0]), foot_cx_frac=float(xs.mean() / img.shape[1]),
        camera_distance=float(np.linalg.norm(colmap_img['C'])),
        camera_elevation_deg=float(np.degrees(np.arcsin(np.clip(abs(colmap_img['C'][2]) / np.linalg.norm(colmap_img['C']), 0, 1)))),
        brightness=float(gray.mean()), contrast=float(gray.std()),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pixels-per-image', type=int, default=3000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    ck = ROOT / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError('checkpoint hash mismatch')
    device = torch.device('cuda')
    model = FootPredictorModel.load(ck, device=device)
    model.eval()
    rng = np.random.default_rng(0)
    rows = []
    sample = dict(err=[[], [], [], []], alpha=[], ens_err=[], ens_agree=[], ens_ok=[])
    per_k = {k: dict(iou=[], toc_diff=[], tstd=[], toc_err=[]) for k in range(4)}
    started = 0
    for case in sorted(d for d in os.listdir(args.data_root) if d.isdigit()):
        root = args.data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        for im in colmap['images']:
            key = os.path.splitext(im['pth'])[0]
            img = cv2.cvtColor(cv2.imread(str(root / 'rgb' / im['pth'])), cv2.COLOR_BGR2RGB)
            g = cv2.imread(str(root / 'norm_gt' / f'{key}.png'))
            valid = np.any(g > 0, axis=-1)
            gt = (g[..., 2::-1] / 255.0 - 0.5) * 2
            gt /= np.maximum(np.linalg.norm(gt, axis=-1, keepdims=True), 1e-9)
            preds = [predict_rotated(model, img, k, device) for k in range(4)]
            ys, xs = np.nonzero(valid)
            pick = rng.choice(len(xs), min(args.pixels_per_image, len(xs)), replace=False)
            yy, xx = ys[pick], xs[pick]
            gts = gt[yy, xx]
            ns = np.stack([p['n'][yy, xx] for p in preds])                    # (4, n, 3)
            errs = ang(ns, gts[None])
            ens = ns.mean(0)
            ens /= np.maximum(np.linalg.norm(ens, axis=-1, keepdims=True), 1e-9)
            agree = np.max([ang(ns[a], ns[b]) for a in range(4) for b in range(a + 1, 4)], axis=0)
            for k in range(4):
                sample['err'][k].append(errs[k])
            sample['alpha'].append(preds[0]['alpha'][yy, xx])
            sample['ens_err'].append(ang(ens, gts))
            sample['ens_agree'].append(agree)
            toc0 = preds[0]['toc']
            for k in range(4):
                m = largest = mask_utils.largest_island_only(preds[k]['hm'] > 0.5)
                per_k[k]['iou'].append((m & valid).sum() / max((m | valid).sum(), 1))
                per_k[k]['toc_diff'].append(float(np.abs(preds[k]['toc'] - toc0)[valid].mean()))
                per_k[k]['tstd'].append(float(preds[k]['tstd'][valid].mean()))
            attrs = image_attributes(img, valid, im)
            rows.append(dict(case=case, image=key, err_k0=float(errs[0].mean()), err_ens=float(ang(ens, gts).mean()), **attrs))
        print('case', case, 'done', flush=True)

    out = dict(checkpoint_sha256=digest, n_images=len(rows))
    err = [np.concatenate(e) for e in sample['err']]
    alpha = np.concatenate(sample['alpha'])
    ens_err = np.concatenate(sample['ens_err'])
    agree = np.concatenate(sample['ens_agree'])
    # E3 normals
    out['E3_rotation_error_mean_median'] = {f'rot{90 * k}': [float(err[k].mean()), float(np.median(err[k]))] for k in range(4)}
    out['E3_ensemble_mean_median'] = [float(ens_err.mean()), float(np.median(ens_err))]
    out['E3_agreement_filter'] = [dict(max_pairwise_disagreement_deg=t, kept=float((agree < t).mean()),
                                     ensemble_error_mean=float(ens_err[agree < t].mean()),
                                     rot0_error_mean=float(err[0][agree < t].mean()))
                                for t in (10, 15, 20, 30, 45)]
    out['E3_toc_mask'] = {f'rot{90 * k}': dict(mask_iou=float(np.mean(per_k[k]['iou'])),
                                              mean_abs_toc_change_vs_rot0=float(np.mean(per_k[k]['toc_diff'])),
                                              toc_uncertainty=float(np.mean(per_k[k]['tstd']))) for k in range(4)}
    # E1 on rot0
    out['E1_alpha_stratification'] = [dict(alpha_below_deg=t, kept=float((alpha < t).mean()),
                                         error_mean=float(err[0][alpha < t].mean()),
                                         error_median=float(np.median(err[0][alpha < t])))
                                    for t in (10, 15, 20, 25, 30, 40, 60)]
    qs = np.quantile(alpha, [0, .2, .4, .6, .8, 1.0])
    out['E1_alpha_quintiles'] = [dict(alpha_range=[float(qs[i]), float(qs[i + 1])],
                                    error_mean=float(err[0][(alpha >= qs[i]) & (alpha <= qs[i + 1])].mean()))
                               for i in range(5)]
    out['E1_spearman_alpha_vs_error'] = float(spearmanr(alpha, err[0]).statistic)
    # E2
    keys = ['foot_area_px', 'foot_height_px', 'foot_cy_frac', 'foot_cx_frac', 'camera_distance',
            'camera_elevation_deg', 'brightness', 'contrast', 'sharpness']
    e0 = np.array([r['err_k0'] for r in rows])
    out['E2_spearman_with_error'] = {k: float(spearmanr([r[k] for r in rows], e0).statistic) for k in keys}
    late = np.array([r['case'] >= '0043' for r in rows])
    out['E2_attribute_means_cases_0043_0048_vs_rest'] = {
        k: [float(np.mean([r[k] for r, l in zip(rows, late) if l])), float(np.mean([r[k] for r, l in zip(rows, late) if not l]))]
        for k in keys}
    out['E2_error_means_cases_0043_0048_vs_rest'] = [float(e0[late].mean()), float(e0[~late].mean())]
    (args.output / 'summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    import csv
    with (args.output / 'per_image.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
