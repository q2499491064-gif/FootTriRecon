"""5e: is the FOCUS predictor's normal head wrong by convention, or just unreliable?

Runs the official predictor (checkpoint hash enforced) on every Foot3D Multiview image at its native
480 x 640 size and compares its normals with the GT normal renders inside the GT mask:

  1. all 48 signed axis permutations (pooled over all images),
  2. the best *global* rotation (Kabsch / orthogonal Procrustes) from predicted to GT normals, and the
     residual error it leaves,
  3. per-image best rotations and their relation to the camera rotation of that image (colmap.json),
     which tests a "camera frame vs world frame" mix-up,
  4. error structure: by GT tilt away from the camera, by distance to the mask boundary, flip rate,
     and a polar-angle calibration curve (is the head systematically too flat / too steep?).

Same decoding as eval_found_normals_vs_gt.py: normals = (RGB/255 - 0.5) * 2, identity axes.

    python scripts/diagnose_focus_normals.py --data-root outputs/data/foot3d_multiview --output outputs/c6_5e
"""
import argparse
import itertools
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

from FOCUS.toc_prediction.model import FootPredictorModel  # noqa: E402

CHECKPOINT_SHA256 = '46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb'


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def kabsch(p, g):
    """Rotation R minimising sum |R p - g|^2 for row vectors (p, g: (n, 3))."""
    u, _, vt = np.linalg.svd(p.T @ g)
    d = np.sign(np.linalg.det(u @ vt))
    return (u @ np.diag([1, 1, d]) @ vt).T            # g ~= p @ R.T


def rotation_angle_deg(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def collect(data_root, per_image_px, seed):
    import hashlib
    ck = ROOT / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError('checkpoint hash mismatch')
    device = torch.device('cuda')
    model = FootPredictorModel.load(ck, device=device)
    model.eval()
    rng = np.random.default_rng(seed)
    records = []
    for case in sorted(d for d in os.listdir(data_root) if d.isdigit()):
        root = data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        imgs, keys, gts = [], [], []
        for im in colmap['images']:
            key = os.path.splitext(im['pth'])[0]
            imgs.append(cv2.cvtColor(cv2.imread(str(root / 'rgb' / im['pth'])), cv2.COLOR_BGR2RGB))
            keys.append(key)
        with torch.no_grad():
            for i in range(0, len(imgs), 8):
                x = torch.from_numpy(np.stack(imgs[i:i + 8]) / 255.0).float().permute(0, 3, 1, 2).to(device)
                out = model(x)['norm_xyz'].cpu().numpy()
                for j in range(out.shape[0]):
                    k = i + j
                    g = cv2.imread(str(root / 'norm_gt' / f'{keys[k]}.png'))
                    valid = np.any(g > 0, axis=-1)
                    gt = (g[..., 2::-1] / 255.0 - 0.5) * 2
                    gt /= np.maximum(np.linalg.norm(gt, axis=-1, keepdims=True), 1e-9)
                    pred = out[j].transpose(1, 2, 0)
                    pred = pred / np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-9)
                    ys, xs = np.nonzero(valid)
                    pick = rng.choice(len(xs), min(per_image_px, len(xs)), replace=False)
                    dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
                    r_cam = np.array(colmap['images'][k]['R'], float)
                    records.append(dict(case=case, image=keys[k], pred=pred[ys[pick], xs[pick]].astype(np.float32),
                                        gt=gt[ys[pick], xs[pick]].astype(np.float32),
                                        edge_dist=dist[ys[pick], xs[pick]].astype(np.float32),
                                        y_frac=(ys[pick] - ys.min()) / max(ys.max() - ys.min(), 1),
                                        R_cam=r_cam))
        print('case', case, len(imgs), 'images done', flush=True)
    return records, digest


def analyse(records):
    P = np.concatenate([r['pred'] for r in records])
    G = np.concatenate([r['gt'] for r in records])
    out = dict(n_images=len(records), n_pixels=int(len(P)))
    base = angle_deg(P, G)
    out['identity'] = dict(mean=float(base.mean()), median=float(np.median(base)))
    scan = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            q = P[:, perm] * np.array(signs)
            scan.append(dict(permutation=list(perm), signs=list(signs), mean=float(angle_deg(q, G).mean())))
    out['signed_permutations_best5'] = sorted(scan, key=lambda s: s['mean'])[:5]
    # global rotation
    r = kabsch(P.astype(np.float64), G.astype(np.float64))
    e = angle_deg(P @ r.T, G)
    out['global_rotation'] = dict(angle_deg=rotation_angle_deg(r), matrix=r.round(4).tolist(),
                                  residual_mean=float(e.mean()), residual_median=float(np.median(e)))
    # per image rotations
    per = []
    for rec in records:
        ri = kabsch(rec['pred'].astype(np.float64), rec['gt'].astype(np.float64))
        ei = angle_deg(rec['pred'] @ ri.T, rec['gt'])
        e0 = angle_deg(rec['pred'], rec['gt'])
        rc = rec['R_cam']
        per.append(dict(case=rec['case'], image=rec['image'], base_mean=float(e0.mean()),
                        fit_residual_mean=float(ei.mean()), fit_angle=rotation_angle_deg(ri),
                        angle_to_Rcam=rotation_angle_deg(ri @ rc.T), angle_to_RcamT=rotation_angle_deg(ri @ rc),
                        ri=ri))
    out['per_image_rotation'] = dict(
        base_mean=float(np.mean([p['base_mean'] for p in per])),
        fit_residual_mean=float(np.mean([p['fit_residual_mean'] for p in per])),
        fit_angle_median=float(np.median([p['fit_angle'] for p in per])),
        fit_angle_p90=float(np.percentile([p['fit_angle'] for p in per], 90)),
        median_angle_between_fit_and_Rcam=float(np.median([p['angle_to_Rcam'] for p in per])),
        median_angle_between_fit_and_RcamT=float(np.median([p['angle_to_RcamT'] for p in per])),
        median_angle_between_fits_of_different_images=None)
    # consistency of the per-image rotations across images (are they all the same rotation?)
    rs = [p['ri'] for p in per]
    rng = np.random.default_rng(0)
    pair = [rotation_angle_deg(rs[a] @ rs[b].T) for a, b in rng.integers(0, len(rs), (500, 2)) if a != b]
    out['per_image_rotation']['median_angle_between_fits_of_different_images'] = float(np.median(pair))
    # structure of the error
    tilt_gt = np.degrees(np.arccos(np.clip(G[:, 2], -1, 1)))
    tilt_pr = np.degrees(np.arccos(np.clip(P[:, 2], -1, 1)))
    bins = [0, 15, 30, 45, 60, 75, 90, 181]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (tilt_gt >= lo) & (tilt_gt < hi)
        if m.sum() > 100:
            rows.append(dict(gt_tilt=f'{lo}-{hi}', n=int(m.sum()), mean_error=float(base[m].mean()),
                             median_error=float(np.median(base[m])), median_pred_tilt=float(np.median(tilt_pr[m]))))
    out['by_gt_tilt'] = rows
    ed = np.concatenate([r['edge_dist'] for r in records])
    out['by_edge_distance_px'] = [dict(range=f'{lo}-{hi}', n=int(((ed >= lo) & (ed < hi)).sum()),
                                      mean_error=float(base[(ed >= lo) & (ed < hi)].mean()))
                                  for lo, hi in ((0, 3), (3, 8), (8, 20), (20, 1000))]
    yf = np.concatenate([r['y_frac'] for r in records])
    out['by_vertical_position'] = [dict(range=f'{lo:.1f}-{hi:.1f}', mean_error=float(base[(yf >= lo) & (yf < hi + 1e-9)].mean()))
                                   for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0))]
    out['flip_rate_over_90deg'] = float((base > 90).mean())
    out['frac_over_60deg'] = float((base > 60).mean())
    out['mean_pred_tilt_minus_gt_tilt_deg'] = float((tilt_pr - tilt_gt).mean())
    return out


def to_markdown(s):
    lines = [f"474 张，{s['n_pixels']} 个采样像素（每图至多 3000 个，GT mask 内）。", '',
             f"- 恒等约定：均值 {s['identity']['mean']:.1f}°，中位数 {s['identity']['median']:.1f}°。",
             '- 48 种带符号轴置换，最好的 5 个（均值，°）：' +
             '；'.join(f"{x['permutation']}×{x['signs']}：{x['mean']:.1f}" for x in s['signed_permutations_best5']),
             f"- 最优**全局**旋转（Kabsch）：角度 {s['global_rotation']['angle_deg']:.1f}°，残差均值 "
             f"{s['global_rotation']['residual_mean']:.1f}°、中位数 {s['global_rotation']['residual_median']:.1f}°。",
             f"- **逐图**最优旋转后残差均值 {s['per_image_rotation']['fit_residual_mean']:.1f}°（原 {s['per_image_rotation']['base_mean']:.1f}°）；"
             f"旋转角中位数 {s['per_image_rotation']['fit_angle_median']:.1f}°（p90 {s['per_image_rotation']['fit_angle_p90']:.1f}°）；"
             f"不同图的逐图旋转之间的角度中位数 {s['per_image_rotation']['median_angle_between_fits_of_different_images']:.1f}°；"
             f"与相机旋转 R / Rᵀ 的夹角中位数 {s['per_image_rotation']['median_angle_between_fit_and_Rcam']:.1f}° / "
             f"{s['per_image_rotation']['median_angle_between_fit_and_RcamT']:.1f}°。",
             f"- 误差 > 60° 的像素占 {100 * s['frac_over_60deg']:.1f}%，> 90°（翻面）占 {100 * s['flip_rate_over_90deg']:.1f}%；"
             f"预测倾角减 GT 倾角的均值 {s['mean_pred_tilt_minus_gt_tilt_deg']:+.1f}°。", '',
             '| GT 法线与相机轴夹角 | 像素数 | 误差均值(°) | 误差中位数(°) | 预测倾角中位数(°) |', '|---|---:|---:|---:|---:|']
    lines += [f"| {r['gt_tilt']} | {r['n']} | {r['mean_error']:.1f} | {r['median_error']:.1f} | {r['median_pred_tilt']:.1f} |"
              for r in s['by_gt_tilt']]
    lines += ['', '| 到 mask 边界的距离(px) | 像素数 | 误差均值(°) |', '|---|---:|---:|']
    lines += [f"| {r['range']} | {r['n']} | {r['mean_error']:.1f} |" for r in s['by_edge_distance_px']]
    lines += ['', '| 在足部 mask 内的纵向位置（0 = 上，1 = 下） | 误差均值(°) |', '|---|---:|']
    lines += [f"| {r['range']} | {r['mean_error']:.1f} |" for r in s['by_vertical_position']]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pixels-per-image', type=int, default=3000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    records, digest = collect(args.data_root, args.pixels_per_image, seed=0)
    summary = analyse(records)
    summary['checkpoint_sha256'] = digest
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text(to_markdown(summary), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(to_markdown(summary))


if __name__ == '__main__':
    main()
