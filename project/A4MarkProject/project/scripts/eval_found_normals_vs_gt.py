"""5c: sanity check of the normal-error protocol on Foot3D Multiview.

Computes the angular error between FOUND's released predicted normals (`norm_found/`, the dataset's own
predictions) and the ground-truth normal renders (`norm_gt/`) inside the GT mask, with exactly the
metric used by ``eval_roi_ablation_foot3d.py`` for the FOCUS predictor. If the protocol and the axis
convention are right this should be close to the value FOUND reports (11.3 deg mean). It also scans all
48 signed axis permutations to prove that the identity convention is the best one, and (optionally)
joins the per-image FOCUS baseline errors from a previous ablation run.

CPU only (numpy + OpenCV):
    python scripts/eval_found_normals_vs_gt.py --data-root outputs/data/foot3d_multiview \
        [--focus-per-image outputs/c6_h1_foot3d/per_image.csv] --output outputs/c6_5c
"""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path

import cv2
import numpy as np


def decode(png_bgr):
    xyz = (png_bgr[..., 2::-1] / 255.0 - 0.5) * 2          # BGR(A) -> RGB -> [-1, 1]
    return xyz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--focus-per-image', type=Path, default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--perm-images', type=int, default=20, help='images used for the axis-convention scan')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    cases = sorted(d for d in os.listdir(args.data_root) if d.isdigit())
    per_image, perm_scores, pooled = [], {}, []
    for case in cases:
        for key in sorted(os.listdir(args.data_root / case / 'norm_gt')):
            gt = cv2.imread(str(args.data_root / case / 'norm_gt' / key))
            valid = np.any(gt > 0, axis=-1)
            found = cv2.imread(str(args.data_root / case / 'norm_found' / key), cv2.IMREAD_UNCHANGED)
            g = decode(gt)[valid]
            g /= np.linalg.norm(g, axis=1, keepdims=True)
            f = decode(found)[valid]
            f /= np.linalg.norm(f, axis=1, keepdims=True)
            err = np.degrees(np.arccos(np.clip((g * f).sum(1), -1, 1)))
            pooled.append(err)
            per_image.append(dict(case=case, image=os.path.splitext(key)[0], ang_mean=float(err.mean()),
                                  ang_median=float(np.median(err)), n_px=int(valid.sum())))
            if len(per_image) <= args.perm_images:
                for perm in itertools.permutations(range(3)):
                    for signs in itertools.product((1, -1), repeat=3):
                        q = f[:, perm] * np.array(signs)
                        perm_scores.setdefault((perm, signs), []).append(
                            float(np.degrees(np.arccos(np.clip((g * q).sum(1), -1, 1))).mean()))
    pooled = np.concatenate(pooled)
    summary = dict(
        images=len(per_image),
        found_vs_gt=dict(mean_of_image_means=float(np.mean([r['ang_mean'] for r in per_image])),
                         mean_of_image_medians=float(np.mean([r['ang_median'] for r in per_image])),
                         pooled_mean=float(pooled.mean()), pooled_median=float(np.median(pooled)),
                         frac_below_11_25=float((pooled < 11.25).mean()), frac_below_22_5=float((pooled < 22.5).mean())),
        best_axis_conventions=[dict(permutation=list(k[0]), signs=list(k[1]), mean_deg=float(np.mean(v)))
                               for k, v in sorted(perm_scores.items(), key=lambda kv: np.mean(kv[1]))[:3]],
        per_case={c: float(np.mean([r['ang_mean'] for r in per_image if r['case'] == c])) for c in cases})
    if args.focus_per_image:
        focus = {(r['case'], r['image']): float(r['ang_mean'])
                 for r in csv.DictReader(args.focus_per_image.open(encoding='utf-8')) if r['variant'] == 'baseline'}
        pairs = [(focus[(r['case'], r['image'])], r['ang_mean']) for r in per_image if (r['case'], r['image']) in focus]
        a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        summary['focus_vs_found'] = dict(images=len(pairs), focus_mean=float(a.mean()), found_mean=float(b.mean()),
                                         frac_focus_better=float((a < b).mean()),
                                         pearson_r=float(np.corrcoef(a, b)[0, 1]),
                                         per_case={c: [float(np.mean([focus[(r['case'], r['image'])] for r in per_image
                                                                     if r['case'] == c and (r['case'], r['image']) in focus])),
                                                       summary['per_case'][c]] for c in cases})
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    with (args.output / 'per_image_found.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_case'}, indent=1))


if __name__ == '__main__':
    main()
