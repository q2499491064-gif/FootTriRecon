"""5d / B5: foot-only segmentation on Foot3D Multiview, evaluated against a GT *foot* mask.

GT foot mask: the visible surface of the GT mesh with world z <= h_cut (default 100 mm) rendered with the
dataset camera (point splatting + z-buffer, reconstruction/foot_seg/geometry.py). Pixels of the visible
mesh above the cut are "leg"; leakage is the share of a predicted mask that lies on the leg.

Variants (all use the unmodified official FOCUS predictor and SAM 2.1 Hiera-L, zero-shot):
  focus          FOCUS mask (hm > 0.5, largest island) - the current baseline
  focus_cut      FOCUS mask restricted to the z <= h_cut visual hull of the 3-view subset's FOCUS masks
  sam_<sel>      SAM prompted by the FOCUS mask (box + interior positives + background negatives)
  sam_<sel>_cut  SAM mask restricted to the z <= h_cut visual hull of the 3-view subset's SAM masks (P1 step 1-2)
sel = 'score' (SAM's own best candidate) or 'overlap' (candidate most similar to the FOCUS mask).
The hull of each case is carved from its 3-view subset (the 3 most widely separated cameras) and then
projected into *all* views of the case (the other views are an extra check).

    python scripts/eval_foot_seg_foot3d.py --data-root outputs/data/foot3d_multiview --output outputs/c6_5d_seg
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_roi_ablation_foot3d as F  # noqa: E402  (FOCUS model helpers, three_view_subset)
from reconstruction.foot_seg.geometry import (Pt3dCamera, carve_hull, project_voxels,  # noqa: E402
                                              render_gt_masks, sample_surface)
from reconstruction.foot_seg.sam_wrapper import load_sam2, segment  # noqa: E402

ROOT = F.ROOT
BOUNDS = ((-0.25, 0.35), (-0.20, 0.20), (0.0, 0.25))


def axis_extremes(mask):
    ys, xs = np.nonzero(mask)
    pts = np.column_stack((xs, ys)).astype(float)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def end_errors(pred, gt_foot):
    """Differences (px) of the two extreme points along the GT foot's principal axis."""
    if not pred.any() or not gt_foot.any():
        return None
    c, axis = axis_extremes(gt_foot)
    out = []
    for m in (gt_foot, pred):
        ys, xs = np.nonzero(m)
        t = (np.column_stack((xs, ys)) - c) @ axis
        out.append((np.percentile(t, 0.5), np.percentile(t, 99.5)))
    return abs(out[1][0] - out[0][0]), abs(out[1][1] - out[0][1]), out[0][1] - out[0][0]


def score(mask, gt_foot, gt_leg, leg_strict):
    inter = (mask & gt_foot).sum()
    union = (mask | gt_foot).sum()
    area = mask.sum()
    ee = end_errors(mask, gt_foot)
    return dict(iou=float(inter / max(union, 1)), precision=float(inter / max(area, 1)),
                recall=float(inter / max(gt_foot.sum(), 1)), leak=float((mask & leg_strict).sum() / max(area, 1)),
                empty=bool(area == 0), end_err_a=None if ee is None else float(ee[0]),
                end_err_b=None if ee is None else float(ee[1]), foot_len_px=None if ee is None else float(ee[2]),
                area=int(area))


def cut_by_hull(cams, masks, subset, h_cut, step, margin_px):
    """Project the z <= h_cut visual hull of the subset views into every view; returns list of bool masks."""
    valid = [i for i in subset if masks[i] is not None and masks[i].any()]
    if len(valid) < 2:
        return [None] * len(cams)
    centres = carve_hull([cams[i] for i in valid], [masks[i] for i in valid], BOUNDS, step=step)
    out = []
    k = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
    for cam in cams:
        proj = project_voxels(cam, centres, h_cut, step)
        out.append(cv2.dilate(proj.astype(np.uint8), k) > 0 if proj.any() else proj)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--h-cut', type=float, default=0.10)
    parser.add_argument('--voxel', type=float, default=0.003)
    parser.add_argument('--margin-px', type=int, default=4)
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--save-masks', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    device = torch.device('cuda')
    focus_model, digest = F.load_model(device)
    sam = load_sam2(ROOT / 'pretrained/SAM2/sam2.1_hiera_large.pt', device='cuda')
    cases = sorted(p.name for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    rows, started = [], time.time()
    for case in cases:
        root = args.data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        images = colmap['images']
        subset, sep = F.three_view_subset(images)
        keys = [os.path.splitext(im['pth'])[0] for im in images]
        imgs = [cv2.cvtColor(cv2.imread(str(root / 'rgb' / im['pth'])), cv2.COLOR_BGR2RGB) for im in images]
        cams = [Pt3dCamera.from_colmap(colmap['camera'], im) for im in images]
        mesh = trimesh.load(str(root / 'mesh.obj'), process=False)
        pts = sample_surface(mesh.vertices, mesh.faces, 1_500_000)
        gts = [render_gt_masks(pts, cam, args.h_cut, splat=1, device='cuda') for cam in cams]
        base = F.predict(focus_model, imgs, device)
        focus = [F.largest_island(base['hm'][i]) for i in range(len(imgs))]
        variants = {'focus': focus}
        for sel in ('score', 'overlap'):
            sams = []
            for i in range(len(imgs)):
                m, _ = segment(sam, imgs[i], focus[i], select=sel)
                sams.append(m)
            variants[f'sam_{sel}'] = [m if m is not None else np.zeros_like(focus[0]) for m in sams]
        # visual-hull cut (3-view subset) of FOCUS and SAM masks
        variants_cut = {}
        for name in ('focus', 'sam_score', 'sam_overlap'):
            cut = cut_by_hull(cams, variants[name], subset, args.h_cut, args.voxel, args.margin_px)
            variants_cut[f'{name}_cut' if name != 'focus' else 'focus_cut'] = [
                (variants[name][i] & cut[i]) if cut[i] is not None else variants[name][i] for i in range(len(imgs))]
        variants.update(variants_cut)
        if args.save_masks:
            packed = {v: np.packbits(np.stack(ms), axis=-1) for v, ms in variants.items()}
            np.savez_compressed(args.output / f'masks_{case}.npz', keys=np.array(keys), **packed)
        for i in range(len(imgs)):
            gt = gts[i]
            leg_strict = gt['leg'] & ~gt['foot'] & (np.nan_to_num(gt['world_z'], nan=0) > args.h_cut + 0.01)
            for vname, masks in variants.items():
                rows.append(dict(case=case, image=keys[i], variant=vname, in_3view=bool(i in subset),
                                 **score(masks[i], gt['foot'], gt['leg'], leg_strict)))
        print(f'case {case}: {len(imgs)} images, subset {subset} (sep {sep:.0f} deg), {time.time() - started:.0f}s', flush=True)
    with (args.output / 'per_image.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, digest, args)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.output / 'summary.md').write_text(to_markdown(summary), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(to_markdown(summary))


def boot(rows, variant, key, subset_only, n=2000, seed=0):
    base = {(r['case'], r['image']): r for r in rows if r['variant'] == 'focus'}
    by_case = {}
    for r in rows:
        if r['variant'] != variant or (subset_only and not r['in_3view']):
            continue
        b = base[(r['case'], r['image'])]
        by_case.setdefault(r['case'], []).append(r[key] - b[key])
    cases = sorted(by_case)
    rng = np.random.default_rng(seed)
    means = [np.concatenate([by_case[cases[j]] for j in rng.choice(len(cases), len(cases))]).mean() for _ in range(n)]
    allv = np.concatenate([by_case[c] for c in cases])
    return float(allv.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(rows, digest, args):
    out = dict(checkpoint_sha256=digest, h_cut=args.h_cut, voxel=args.voxel, margin_px=args.margin_px, subsets={})
    variants = sorted({r['variant'] for r in rows}, key=lambda v: (v != 'focus', v))
    for name, only in (('all_views', False), ('three_views', True)):
        table = {}
        for v in variants:
            sel = [r for r in rows if r['variant'] == v and (r['in_3view'] or not only)]
            ea = [r['end_err_a'] for r in sel if r['end_err_a'] is not None]
            eb = [r['end_err_b'] for r in sel if r['end_err_b'] is not None]
            ends = ea + eb
            table[v] = dict(n=len(sel), iou=float(np.mean([r['iou'] for r in sel])),
                            iou_median=float(np.median([r['iou'] for r in sel])),
                            precision=float(np.mean([r['precision'] for r in sel])),
                            recall=float(np.mean([r['recall'] for r in sel])),
                            leak=float(np.mean([r['leak'] for r in sel])),
                            empty=float(np.mean([r['empty'] for r in sel])),
                            end_err_median_px=float(np.median(ends)) if ends else None,
                            end_err_p90_px=float(np.percentile(ends, 90)) if ends else None)
            if v != 'focus':
                table[v]['delta_iou'] = boot(rows, v, 'iou', only)
                table[v]['delta_leak'] = boot(rows, v, 'leak', only)
        out['subsets'][name] = table
    return out


def to_markdown(s):
    lines = [f"GT 脚 mask：真值网格可见表面且世界 z ≤ {1000 * s['h_cut']:.0f} mm；泄漏 = 预测 mask 落在小腿（z > {1000 * s['h_cut'] + 10:.0f} mm）上的比例。"
             f"体素 {1000 * s['voxel']:.0f} mm，外壳投影外扩 {s['margin_px']} px。", '']
    for name, title in (('all_views', '全视图（474 张）'), ('three_views', '3 视图子集（42 张）')):
        lines += [f'### {title}', '',
                  '| 变体 | 图像数 | IoU 均值 | IoU 中位数 | 精度 | 召回 | 小腿泄漏率 | 空 mask 率 | 端点误差中位数(px) | 端点误差 p90(px) | ΔIoU vs FOCUS [95% CI] | Δ泄漏 vs FOCUS [95% CI] |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
        for v, e in s['subsets'][name].items():
            di, dl = e.get('delta_iou'), e.get('delta_leak')
            fmt = lambda d: '' if d is None else f"{d[0]:+.3f} [{d[1][0]:+.3f}, {d[1][1]:+.3f}]"
            lines.append(f"| {v} | {e['n']} | {e['iou']:.3f} | {e['iou_median']:.3f} | {e['precision']:.3f} | {e['recall']:.3f} | "
                         f"{100 * e['leak']:.1f}% | {100 * e['empty']:.1f}% | "
                         f"{'' if e['end_err_median_px'] is None else format(e['end_err_median_px'], '.1f')} | "
                         f"{'' if e['end_err_p90_px'] is None else format(e['end_err_p90_px'], '.1f')} | {fmt(di)} | {fmt(dl)} |")
        lines.append('')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
