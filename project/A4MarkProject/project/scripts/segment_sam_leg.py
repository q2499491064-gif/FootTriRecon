"""SAM 2.1 re-segmentation of the three-view frames as foot + ankle + lower leg (heel included), for the measurement branch B4.

The FOCUS predictor mask is cut at the ankle by design (heel and ankle are missing), which makes the B4 foot length too short.
Here SAM 2.1 (Hiera-L, zero-shot, 5d weights) is prompted per view with

* box: bounding box of the FOCUS mask grown outward by ``--box-margin`` x its width / height on every side (clamped to the frame),
* positive points: points deep inside the FOCUS mask (distance-transform maxima),
* negative points: points outside the box, far from it,

and the candidate that keeps >= 90 % of the FOCUS mask with the highest SAM score is taken (else the highest score), reduced to the
connected component(s) touching the FOCUS mask, holes filled. Output: 0/255 PNG with the size of the frame.

    foot3d   14 cases x the 3 requested views (frames and cameras of derived/c2_foot3d/b4_inputs), validated against the scan:
             IoU with the scan silhouette inside a band around it (the scan is cut above the ankle, the leg is not), recall of the
             z <= 100 mm foot part, and the signed errors of the toe and heel end points along the foot axis, next to the FOCUS mask
    c5       12 groups x 3 views (frames and cameras of derived/c5/b4_inputs), checked without ground truth against the final mesh
             silhouette and the FOCUS mask
    box      geometry only: share of the scan foot / leg inside the grown box for several margins (to choose ``--box-margin``)

    python scripts/segment_sam_leg.py foot3d --data-root outputs/data/foot3d_multiview --b4-inputs <data>/derived/c2_foot3d/b4_inputs \
        --output outputs/sam_leg_foot3d
"""
import argparse
import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reconstruction.foot_seg.sam_wrapper import interior_points, load_sam2  # noqa: E402

CHECKPOINT = ROOT / 'pretrained/SAM2/sam2.1_hiera_large.pt'
MIN_COVERAGE = 0.02                 # FOCUS-O rule: a coarse mask below 2 % of the frame is not a usable prompt
PERCENTILES = (0.5, 99.5)           # as in the 5d end-point evaluation
H_CUT = 0.10                        # Foot3D: scan part with world z <= 100 mm is "foot"


def read_png_mask(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    return (image[..., 0] if image.ndim == 3 else image) > 0


def grown_box(mask, margin):
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    h, w = mask.shape
    dx, dy = margin * (x1 - x0 + 1), margin * (y1 - y0 + 1)
    return np.array([max(x0 - dx, 0), max(y0 - dy, 0), min(x1 + dx, w - 1), min(y1 + dy, h - 1)], float)


def outside_box_points(box, size_wh, n=4, border_frac=0.04, min_sep_frac=0.25):
    """n points outside the box, greedily the farthest from it (none if the box fills the frame)."""
    w, h = size_wh
    inside = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = np.round(box).astype(int)
    inside[y0:y1 + 1, x0:x1 + 1] = 1
    dist = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
    dist[:int(h * border_frac)] = 0
    dist[-int(h * border_frac):] = 0
    dist[:, :int(w * border_frac)] = 0
    dist[:, -int(w * border_frac):] = 0
    points = []
    for _ in range(n):
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        if dist[y, x] <= 0:
            break
        points.append((x, y))
        cv2.circle(dist, (int(x), int(y)), int(min_sep_frac * min(h, w)), 0.0, -1)
    return np.array(points, float).reshape(-1, 2)


SCORE_FLAG = 0.8


def deploy_record(source, info, focus, exported):
    """What a deployment knows without ground truth: prompt source, SAM score, flags (``sam_low_score`` below 0.8)."""
    flags = []
    if source is None:
        flags.append('sam_no_prompt')
    if source == 'cross-view':
        flags.append('sam_prompt_cross_view')
    if info.get('score') is not None and info['score'] < SCORE_FLAG:
        flags.append('sam_low_score')
    if source == 'focus' and info.get('any_candidate_keeps_coarse') is False:
        flags.append('sam_candidates_cut_focus_mask')
    return dict(prompt_source=source or 'none', paper_filter=info.get('paper_filter'), paper_removed_px=info.get('paper_removed_px'), sam_score=info.get('score'), candidate_scores=info.get('scores'), box=info.get('box'),
                flags=flags, focus_area_fraction=float(focus.mean()), sam_area_fraction=float(exported.mean()))


def clean(mask, coarse):
    """Components touching the FOCUS mask, small holes filled."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    for k in range(1, count):
        component = labels == k
        if (component & coarse).any():
            keep |= component
    h, w = keep.shape
    padded = np.pad(~keep, 1, constant_values=True).astype(np.uint8)       # background frame: the flood seed (0, 0) is background even
    cv2.floodFill(padded, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)    # when the leg touches a frame corner
    return keep | (padded[1:-1, 1:-1] == 1)


def segment_leg(predictor, rgb, coarse, box_margin, n_pos=3, n_neg=4, keep_coarse=0.9, superset=False):
    """``superset``: the coarse region is a cross-view hull projection (contains the foot and the leg), not a FOCUS mask: the box is
    its bounding box without growth and the candidate with the highest score is taken."""
    import torch
    if coarse is None or coarse.mean() < MIN_COVERAGE:
        return None, dict(skipped='FOCUS mask below 2 % of the frame (no usable prompt)')
    h, w = coarse.shape
    box = grown_box(coarse, box_margin)
    pos = interior_points(coarse, n_pos)
    neg = outside_box_points(box, (w, h), n_neg)
    coords = np.concatenate([pos, neg]) if len(neg) else pos
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, box=box[None], multimask_output=True)
    masks = masks.astype(bool)
    kept = [float((m & coarse).sum() / coarse.sum()) for m in masks]
    ok = [] if superset else [i for i, k in enumerate(kept) if k >= keep_coarse]
    index = max(ok, key=lambda i: scores[i]) if ok else int(np.argmax(scores))
    return clean(masks[index], coarse), dict(box=box.tolist(), n_pos=len(pos), n_neg=len(neg), index=index, score=float(scores[index]), scores=[float(s) for s in scores],
                                             coarse_kept=kept, any_candidate_keeps_coarse=bool(ok))


BOUNDS = ((-0.25, 0.35), (-0.20, 0.20), (0.0, 0.25))      # Foot3D world (metres, z up), as in 5d
HULL_STEP = 0.003


def hull_prompt(cams, masks, target_cam):
    """Cross-view prompt region: visual hull of the other views' SAM masks (known cameras, no ground truth) projected into the view."""
    from reconstruction.foot_seg.geometry import carve_hull, project_voxels
    centres = carve_hull(cams, masks, BOUNDS, step=HULL_STEP)
    if len(centres) < 50:
        return None
    region = project_voxels(target_cam, centres, BOUNDS[2][1], HULL_STEP)
    return region if region.mean() >= MIN_COVERAGE else None


PAPER_CHROMA_THRESHOLD = 6.5        # Lab a/b distance to the paper reference: paper p95 <= 5.0, skin (FOCUS mask) p5 >= 8.6 on the 36 C5 views
PAPER_MIN_REGION_PX = 300


def paper_polygon_mask(camera, size_wh, half_w=105.0, half_l=148.5):
    """The A4 sheet (z = 0 of the A4-centred world) projected with the OpenCV camera of the frame."""
    corners = np.array([[-half_w, -half_l, 0], [half_w, -half_l, 0], [half_w, half_l, 0], [-half_w, half_l, 0]], float)
    k, r, t = np.array(camera['K']), np.array(camera['R']), np.array(camera['t'])
    xc = corners @ r.T + t
    uv = (xc[:, :2] / xc[:, 2:3]) @ k[:2, :2].T + k[:2, 2]
    out = np.zeros((size_wh[1], size_wh[0]), np.uint8)
    cv2.fillConvexPoly(out, np.round(uv).astype(np.int32), 1)
    return out.astype(bool)


def remove_paper(mask, focus, rgb, paper):
    """Remove paper-coloured (neutral: white sheet, black markers) regions that SAM merged into the limb mask.

    The reference chroma is the median Lab (a, b) of the sheet pixels outside the mask. Regions of at least 300 px whose Lab distance to
    it is below 6.5 are cut, the FOCUS mask is always kept, then components touching it and holes are cleaned. Returns (mask, info).
    """
    outside = paper & ~cv2.dilate(mask.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    if outside.sum() < 500:
        return mask, dict(paper_filter='skipped: fewer than 500 sheet pixels outside the mask')
    lab = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(np.float32)
    reference = np.median(lab[outside][:, 1:], axis=0)
    distance = np.hypot(lab[..., 1] - reference[0], lab[..., 2] - reference[1])
    like = cv2.medianBlur(((distance < PAPER_CHROMA_THRESHOLD) & mask).astype(np.uint8) * 255, 7) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=8)
    removed = np.zeros_like(mask)
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] >= PAPER_MIN_REGION_PX:
            removed |= labels == k
    kept = (mask & ~removed) | (focus & mask)
    kept = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    kept = clean(kept | (focus & mask), focus)
    return kept, dict(paper_filter='applied', paper_removed_px=int((mask & ~kept).sum()), paper_reference_ab=[float(x) for x in reference])


# --------------------------------------------------------------------------------------------- Foot3D ground truth
def principal_axis(mask):
    ys, xs = np.nonzero(mask)
    pts = np.column_stack((xs, ys)).astype(float)
    centre = pts.mean(0)
    axis = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
    return centre, axis


def end_points(mask, centre, axis, strip, window):
    """Percentile extremes of ``mask`` along ``axis`` inside the strip (perpendicular range) and the axial window."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack((xs, ys)).astype(float) - centre
    t = pts @ axis
    p = pts @ np.array([-axis[1], axis[0]])
    keep = (p >= strip[0]) & (p <= strip[1]) & (t >= window[0]) & (t <= window[1])
    if keep.sum() < 20:
        return None
    return float(np.percentile(t[keep], PERCENTILES[0])), float(np.percentile(t[keep], PERCENTILES[1]))


def signed_distance(mask):
    """Distance in px to the mask boundary: positive outside the mask, negative inside."""
    m = mask.astype(np.uint8)
    return cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5)


def evaluate(mask, focus, gt, toe_keypoints, mm_per_px, band_px=15):
    """Metrics of one view against the scan rendered with the dataset camera (see the module docstring)."""
    scan = cv2.morphologyEx(gt['any'].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    foot = gt['foot']
    band = cv2.dilate(scan.astype(np.uint8), np.ones((2 * band_px + 1, 2 * band_px + 1), np.uint8)) > 0
    row = {}
    for name, m in (('sam', mask), ('focus', focus)):
        inside = m & band
        row[f'{name}_iou_band'] = float((inside & scan).sum() / max((inside | scan).sum(), 1))
        row[f'{name}_scan_recall'] = float((m & scan).sum() / max(scan.sum(), 1))
        row[f'{name}_foot_recall'] = float((m & foot).sum() / max(foot.sum(), 1))
        row[f'{name}_leak_outside_band'] = float((m & ~band).sum() / max(m.sum(), 1))
    centre, axis = principal_axis(foot)
    ys, xs = np.nonzero(foot)
    pts = np.column_stack((xs, ys)).astype(float)
    t = (pts - centre) @ axis
    low, high = pts[t <= np.percentile(t, PERCENTILES[0])].mean(0), pts[t >= np.percentile(t, PERCENTILES[1])].mean(0)
    length = float(np.percentile(t, PERCENTILES[1]) - np.percentile(t, PERCENTILES[0]))
    toe_high = None
    if toe_keypoints is not None:
        toe_high = bool((np.mean(toe_keypoints, axis=0) - centre) @ axis > 0)
    for name, m in (('sam', mask), ('focus', focus)):
        if not m.any():
            continue
        sd = signed_distance(m)
        d_low, d_high = float(sd[int(round(low[1])), int(round(low[0]))]), float(sd[int(round(high[1])), int(round(high[0]))])
        if toe_high is None:
            row[f'{name}_end_low_px'], row[f'{name}_end_high_px'] = d_low, d_high
        else:
            toe, heel = (d_high, d_low) if toe_high else (d_low, d_high)
            row[f'{name}_toe_px'], row[f'{name}_heel_px'] = toe, heel
            row[f'{name}_toe_mm'], row[f'{name}_heel_mm'] = toe * mm_per_px, heel * mm_per_px
    row['foot_length_px'] = length
    row['mm_per_px'] = mm_per_px
    return row


def toe_keypoints_of(keypoints, image_name, labels):
    ann = keypoints['annotations'].get(image_name)
    if not ann or 'kps' not in ann:
        return None
    pts = []
    for label in ('big toe', '2nd toe'):
        k = ann['kps'][labels.index(label)]
        if k is not None and len(k) >= 2 and np.isfinite(k[0]) and (k[0] != 0 or k[1] != 0):
            pts.append(k[:2])
    return np.array(pts, float) if pts else None


def outline(image, mask, color, thickness=1):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, color, thickness)


def montage(tiles, columns, path, scale=0.5):
    small = [cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in tiles]
    rows = [np.hstack(small[i:i + columns] + [np.zeros_like(small[0])] * (columns - len(small[i:i + columns])))
            for i in range(0, len(small), columns)]
    cv2.imwrite(str(path), np.vstack(rows))


def summarize(rows, keys):
    out = {}
    for key in keys:
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            a = np.abs(values) if key.endswith(('_px', '_mm')) else np.array(values)
            out[key] = dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                            abs_median=float(np.median(a)), abs_p90=float(np.percentile(a, 90)), min=float(np.min(values)),
                            max=float(np.max(values)))
    return out


# ---------------------------------------------------------------------------------------------------- tasks
def run_foot3d(args):
    import torch
    import trimesh
    from reconstruction.foot_seg.geometry import Pt3dCamera, render_gt_masks, sample_surface
    subsets = json.loads((args.b4_inputs / 'three_view_subsets.json').read_text())
    focus_zip = zipfile.ZipFile(args.b4_inputs / 'masks_focus_rot3.zip')
    predictor = load_sam2(args.checkpoint, device='cuda')
    args.output.mkdir(parents=True)
    out_zip = zipfile.ZipFile(args.output / 'masks_sam_leg.zip', 'w', zipfile.ZIP_DEFLATED)
    rows, tiles, started, deploy = [], [], time.time(), {}
    for case in sorted(subsets):
        root = args.data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        keypoints = json.loads((root / 'keypoints.json').read_text())
        mesh = trimesh.load(str(root / 'mesh.obj'), process=False)
        points = sample_surface(mesh.vertices, mesh.faces, 1_500_000)
        by_key = {Path(im['pth']).stem: im for im in colmap['images']}
        views = []
        for key in subsets[case]['requested']:
            image = by_key[key]
            views.append(dict(key=key, image=image, cam=Pt3dCamera.from_colmap(colmap['camera'], image),
                              rgb=cv2.cvtColor(cv2.imread(str(root / 'rgb' / image['pth'])), cv2.COLOR_BGR2RGB),
                              focus=read_png_mask(focus_zip.read(f'{case}/{key}.png'))))
        for v in views:
            v['mask'], v['info'] = segment_leg(predictor, v['rgb'], v['focus'], args.box_margin)
            v['source'] = 'focus' if v['mask'] is not None else None
        for v in views:                      # no usable FOCUS prompt: cross-view hull of the other views' SAM masks, if there are two
            others = [o for o in views if o is not v and o['mask'] is not None]
            if v['mask'] is None and len(others) >= 2:
                region = hull_prompt([o['cam'] for o in others], [o['mask'] for o in others], v['cam'])
                if region is not None:
                    v['mask'], v['info'] = segment_leg(predictor, v['rgb'], region, 0.0, superset=True)
                    v['source'] = 'cross-view'
        for v in views:
            key, image, rgb, focus, mask, info, cam = v['key'], v['image'], v['rgb'], v['focus'], v['mask'], v['info'], v['cam']
            h, w = focus.shape
            exported = np.zeros((h, w), bool) if mask is None else mask
            ok, png = cv2.imencode('.png', exported.astype(np.uint8) * 255)
            out_zip.writestr(f'{case}/{key}.png', png.tobytes())
            gt = render_gt_masks(points, cam, H_CUT, splat=1, device=args.device)
            depth = cam.project(points[points[:, 2] <= H_CUT])[2]
            mm_per_px = float(np.median(depth) / cam.f * 1000.0)
            row = dict(case=case, view=key, prompt_source=v['source'] or 'none',
                       **{k: x for k, x in info.items() if k in ('skipped', 'index', 'score', 'any_candidate_keeps_coarse')})
            if mask is not None:
                row.update(evaluate(mask, focus, gt, toe_keypoints_of(keypoints, image['pth'], keypoints['kp_labels']), mm_per_px))
            row['focus_area_fraction'] = float(focus.mean())
            row['sam_area_fraction'] = float(exported.mean())
            rows.append(row)
            deploy[f'{case}/{key}'] = deploy_record(v['source'], info, focus, exported)
            tile = rgb[..., ::-1].copy()
            outline(tile, gt['any'], (255, 0, 0), 1)
            outline(tile, focus, (0, 0, 255), 1)
            outline(tile, exported, (0, 255, 0), 2)
            cv2.putText(tile, f"{case}/{key} {v['source'] or 'no prompt'}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(tile)
        print(f'case {case}: {time.time() - started:.0f}s', flush=True)
    out_zip.close()
    (args.output / 'views.json').write_text(json.dumps(deploy, indent=1), encoding='utf-8')
    montage(tiles, 6, args.output / 'overlays.png')
    finish(rows, args, ['sam_iou_band', 'focus_iou_band', 'sam_scan_recall', 'focus_scan_recall', 'sam_foot_recall', 'focus_foot_recall',
                        'sam_leak_outside_band', 'focus_leak_outside_band', 'sam_toe_px', 'focus_toe_px', 'sam_heel_px', 'focus_heel_px',
                        'sam_toe_mm', 'focus_toe_mm', 'sam_heel_mm', 'focus_heel_mm', 'sam_end_low_px', 'sam_end_high_px'])


def run_box(args):
    import trimesh
    from reconstruction.foot_seg.geometry import Pt3dCamera, render_gt_masks, sample_surface
    subsets = json.loads((args.b4_inputs / 'three_view_subsets.json').read_text())
    focus_zip = zipfile.ZipFile(args.b4_inputs / 'masks_focus_rot3.zip')
    margins = args.margins
    rows = []
    for case in sorted(subsets):
        root = args.data_root / case
        colmap = json.loads((root / 'colmap.json').read_text())
        points = sample_surface(*(lambda m: (m.vertices, m.faces))(trimesh.load(str(root / 'mesh.obj'), process=False)), 600_000)
        by_key = {Path(im['pth']).stem: im for im in colmap['images']}
        for key in subsets[case]['requested']:
            focus = read_png_mask(focus_zip.read(f'{case}/{key}.png'))
            if focus.mean() < MIN_COVERAGE:
                continue
            gt = render_gt_masks(points, Pt3dCamera.from_colmap(colmap['camera'], by_key[key]), H_CUT, splat=1, device='cpu')
            for margin in margins:
                x0, y0, x1, y1 = np.round(grown_box(focus, margin)).astype(int)
                box = np.zeros_like(focus)
                box[y0:y1 + 1, x0:x1 + 1] = True
                rows.append(dict(case=case, view=key, margin=margin, foot_inside=float((gt['foot'] & box).sum() / gt['foot'].sum()),
                                 scan_inside=float((gt['any'] & box).sum() / gt['any'].sum()), box_area_fraction=float(box.mean())))
    for r in rows:
        if r['foot_inside'] < 0.98 and r['margin'] in (0.5, 1.0):
            print('  low:', r['case'], r['view'], 'margin', r['margin'], 'foot inside %.2f scan inside %.2f' % (r['foot_inside'], r['scan_inside']))
    for margin in margins:
        sel = [r for r in rows if r['margin'] == margin]
        print(f"margin {margin}: foot inside min {min(r['foot_inside'] for r in sel):.3f} median {np.median([r['foot_inside'] for r in sel]):.3f}; "
              f"scan inside median {np.median([r['scan_inside'] for r in sel]):.3f}; box area median {np.median([r['box_area_fraction'] for r in sel]):.2f}")


def run_c5(args):
    import torch
    groups = json.loads((args.b4_inputs / 'groups.json').read_text())
    cameras = json.loads((args.b4_inputs / 'cameras.json').read_text())['cameras']
    focus_zip = zipfile.ZipFile(args.b4_inputs / 'masks_focus.zip')
    predictor = load_sam2(args.checkpoint, device='cuda')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_b4_inputs_c5 import load_obj, silhouette
    args.output.mkdir(parents=True)
    out_zip = zipfile.ZipFile(args.output / 'masks_sam_leg.zip', 'w', zipfile.ZIP_DEFLATED)
    rows, tiles, started, deploy = [], [], time.time(), {}
    for group in sorted(groups):
        run = args.runs / group.replace('/', '__')
        vertices, faces = load_obj(run / 'final/candidate_mm.obj')
        for view in ('top', 'medial', 'lateral'):
            rgb = cv2.cvtColor(cv2.imread(str(run / 'base/focus_runtime/prediction' / view / 'rgb.png')), cv2.COLOR_BGR2RGB)
            focus = read_png_mask(focus_zip.read(f'{group}/{view}.png'))
            assert rgb.shape[:2] == focus.shape, (group, view)
            mask, info = segment_leg(predictor, rgb, focus, args.box_margin)
            if mask is not None:
                mask, extra = remove_paper(mask, focus, rgb, paper_polygon_mask(cameras[group][view], (focus.shape[1], focus.shape[0])))
                info.update(extra)
            exported = np.zeros_like(focus) if mask is None else mask
            ok, png = cv2.imencode('.png', exported.astype(np.uint8) * 255)
            out_zip.writestr(f'{group}/{view}.png', png.tobytes())
            cam = cameras[group][view]
            mesh_mask, _ = silhouette(vertices, faces, np.array(cam['K']), np.array(cam['R']), np.array(cam['t']), cam['width'], cam['height'])
            count = cv2.connectedComponents(exported.astype(np.uint8), connectivity=8)[0] - 1
            deploy[f'{group}/{view}'] = deploy_record('focus' if mask is not None else None, info, focus, exported)
            rows.append(dict(group=group, view=view, **{k: v for k, v in info.items() if k in ('skipped', 'index', 'score', 'any_candidate_keeps_coarse')},
                             focus_area_fraction=float(focus.mean()), sam_area_fraction=float(exported.mean()), paper_removed_px=info.get('paper_removed_px') or 0,
                             sam_over_focus_area=float(exported.sum() / max(focus.sum(), 1)),
                             focus_inside_sam=float((focus & exported).sum() / max(focus.sum(), 1)),
                             final_mesh_inside_sam=float((mesh_mask & exported).sum() / max(mesh_mask.sum(), 1)),
                             final_mesh_inside_focus=float((mesh_mask & focus).sum() / max(mesh_mask.sum(), 1)),
                             sam_components=int(count), sam_touches_border=bool(exported[0].any() or exported[-1].any() or exported[:, 0].any() or exported[:, -1].any())))
            tile = rgb[..., ::-1].copy()
            outline(tile, mesh_mask, (255, 0, 0), 1)
            outline(tile, focus, (0, 0, 255), 1)
            outline(tile, exported, (0, 255, 0), 2)
            cv2.putText(tile, f'{group} {view}', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(tile)
        print(f'{group}: {time.time() - started:.0f}s', flush=True)
    out_zip.close()
    (args.output / 'views.json').write_text(json.dumps(deploy, indent=1), encoding='utf-8')
    montage(tiles, 6, args.output / 'overlays.png')
    finish(rows, args, ['sam_area_fraction', 'sam_over_focus_area', 'focus_inside_sam', 'final_mesh_inside_sam', 'final_mesh_inside_focus'])


def finish(rows, args, keys):
    names = sorted({k for r in rows for k in r})
    with (args.output / 'per_view.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(box_margin=args.box_margin, n_views=len(rows), n_skipped=sum(1 for r in rows if r.get('skipped')), stats=summarize(rows, keys))
    covered = {}
    for name in ('sam', 'focus'):
        for end in ('heel', 'toe'):
            values = [r[f'{name}_{end}_px'] for r in rows if r.get(f'{name}_{end}_px') is not None]
            if values:
                covered[f'{name}_{end}'] = dict(n=len(values), end_point_covered_within_2px=float(np.mean(np.array(values) <= 2.0)))
    scores = [r['score'] for r in rows if r.get('score') is not None]
    summary.update(end_point_coverage=covered, sam_score_median=float(np.median(scores)) if scores else None,
                   sam_score_below_0_8=int(sum(1 for x in scores if x < 0.8)))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print('end points of the scan foot covered by the mask (signed distance <= 2 px):', json.dumps(covered))
    print('SAM score: median', summary['sam_score_median'], 'views below 0.8:', summary['sam_score_below_0_8'])
    for key, s in summary['stats'].items():
        print(f"{key}: n {s['n']} median {s['median']:.3f} |median| {s['abs_median']:.3f} |p90| {s['abs_p90']:.3f} min {s['min']:.3f} max {s['max']:.3f}")
    print('skipped views:', [(r.get('case') or r.get('group'), r['view']) for r in rows if r.get('skipped')])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='task', required=True)
    for name in ('foot3d', 'c5', 'box'):
        p = sub.add_parser(name)
        p.add_argument('--b4-inputs', type=Path, required=True)
        p.add_argument('--box-margin', type=float, default=0.5)
        p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
        p.add_argument('--device', default='cuda', help='device of the scan rendering (cpu for a dry run)')
        if name != 'c5':
            p.add_argument('--data-root', type=Path, required=True)
        if name == 'c5':
            p.add_argument('--runs', type=Path, required=True)
        if name != 'box':
            p.add_argument('--output', type=Path, required=True)
        else:
            p.add_argument('--margins', type=float, nargs='+', default=[0.25, 0.5, 0.75, 1.0])
    args = parser.parse_args()
    if getattr(args, 'output', None) is not None and args.output.exists():
        parser.error('output must not exist')
    {'foot3d': run_foot3d, 'c5': run_c5, 'box': run_box}[args.task](args)


if __name__ == '__main__':
    main()
