"""SAM 2.1 on higher-resolution frames of the B4 photos (long side 1024, or a crop of the rectified photo), with the prompt rule and the paper filter of the foot chain.  Local GPU.

The 480 x 640 frame of the chain is what SAM sees today (upsampled by 1.6 inside SAM); `sam_native_frames.py` rebuilds the frame from the photo at 576 x 1024 (`native`) or as a crop of the
rectified photo (`crop`), with the prompt masks (FOCUS masks for C5, colour masks for the rigid objects) mapped into the new frame, and the camera of the new frame.  The prompts, the candidate
choice (`segment_sam_leg.segment_leg`: box = prompt grown by 50 %, 3 positive points inside, 4 negative points outside, the highest-scoring candidate that keeps 90 % of the prompt) and the
colour filter that cuts paper regions (`segment_sam_leg.remove_paper`) are the ones of the foot chain; the pixel sizes inside the paper filter (kernel sizes, the 300 px minimum region) are
scaled with the frame (the 480 x 640 values correspond to the new frame times the factor `s` = frame height / 640).

    python scripts/segment_sam_native.py --data <FootTriRecon-data> --set rigid --mode native --output outputs/sam_native_rigid [--checkpoint <sam2.1_hiera_large.pt>]
    python scripts/segment_sam_native.py --data <FootTriRecon-data> --set c5 --mode native --output outputs/sam_native_c5

The GPU is used for ~60 forward passes (rigid 27, C5 36), about a minute each set.  Output (to be pushed to `derived/sam_native/<set>_<mode>/` of the data repository):

    masks_hi.zip       <group>/<view>.png in the new frame, 0/255
    masks_480.zip      the same masks in the 480 x 640 frame (area average of the mask, 0.5 level)
    frames_hi.json     per view: size_wh, A (rectified pixel -> frame pixel), window (crop in the rectified image), rect_wh, SAM score, candidate scores, flags, area fractions, paper filter
    cameras_hi.json    the cameras of the new frames (same format as cameras.json of the B4 inputs)
    overlays.png       montage: prompt outline (red) and mask outline (green) on the new frame

Evaluate afterwards in the cloud with `sam_native_eval.py`.  Needs OpenCV 4.10.0.84.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import sam_native_frames as snf  # noqa: E402
import segment_sam_leg as ssl  # noqa: E402

MIN_COVERAGE = {'rigid': 0.005, 'c5': 0.02}        # of the 480 x 640 frame (the rule of the chain: a smaller prompt is not usable); the lying cylinder from above is 1.6 % of the frame


def odd(x):
    x = int(round(x))
    return x if x % 2 == 1 else x + 1


def remove_paper_scaled(mask, focus, rgb, paper, s):
    """`segment_sam_leg.remove_paper` with the pixel sizes scaled by s (the factor from the 480 x 640 frame to this frame)."""
    outside = paper & ~cv2.dilate(mask.astype(np.uint8), np.ones((odd(31 * s), odd(31 * s)), np.uint8)).astype(bool)
    if outside.sum() < 500 * s * s:
        return mask, dict(paper_filter='skipped: fewer than 500 (480 x 640 frame) sheet pixels outside the mask')
    lab = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(np.float32)
    reference = np.median(lab[outside][:, 1:], axis=0)
    distance = np.hypot(lab[..., 1] - reference[0], lab[..., 2] - reference[1])
    like = cv2.medianBlur(((distance < ssl.PAPER_CHROMA_THRESHOLD) & mask).astype(np.uint8) * 255, odd(7 * s)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=8)
    removed = np.zeros_like(mask)
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] >= ssl.PAPER_MIN_REGION_PX * s * s:
            removed |= labels == k
    kept = (mask & ~removed) | (focus & mask)
    kept = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_OPEN, np.ones((odd(5 * s), odd(5 * s)), np.uint8)) > 0
    kept = ssl.clean(kept | (focus & mask), focus)
    return kept, dict(paper_filter='applied', paper_removed_px=int((mask & ~kept).sum()), paper_reference_ab=[float(x) for x in reference])


def segment_view(predictor, r, kind, box_margin):
    """(mask in the new frame or None, record).  The coverage rule is applied to the 480 x 640 prompt."""
    rgb = cv2.cvtColor(r['frame'], cv2.COLOR_BGR2RGB)
    if r['prompt480'].mean() < MIN_COVERAGE[kind]:
        return None, dict(skipped='prompt below the minimum coverage of the 480 x 640 frame')
    ssl.MIN_COVERAGE = 0.0                                          # the rule is applied above, on the 480 x 640 prompt
    mask, rec = ssl.segment_leg(predictor, rgb, r['prompt'], box_margin)
    if mask is not None:
        h, w = rgb.shape[:2]
        s = float(r['A'][0, 0] * 3.0)                               # new frame pixels per 480 x 640 frame pixel (the rectified image is 3 times the 480 x 640 frame)
        cam = dict(r['camera'])
        paper = ssl.paper_polygon_mask(cam, (w, h))
        mask, extra = remove_paper_scaled(mask, r['prompt'], rgb, paper, s)
        rec.update(extra)
        rec['paper_scale'] = float(s)
    return mask, rec


def montage(tiles, columns, path):
    rows = [np.hstack(tiles[i:i + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[i:i + columns]))) for i in range(0, len(tiles), columns)]
    cv2.imwrite(str(path), np.vstack(rows))


def run(a, loader=None):
    a.output.mkdir(parents=True, exist_ok=True)
    predictor = (loader or (lambda p: __import__('reconstruction.foot_seg.sam_wrapper', fromlist=['load_sam2']).load_sam2(p, device='cuda')))(a.checkpoint or ssl.CHECKPOINT)
    zhi = zipfile.ZipFile(a.output / 'masks_hi.zip', 'w', zipfile.ZIP_DEFLATED)
    z480 = zipfile.ZipFile(a.output / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED)
    info, cams, tiles = {}, {}, []
    for r in snf.iterate(a.data, a.set, a.mode, a.inputs, a.groups):
        g, v = r['group'], r['view']
        mask, rec = segment_view(predictor, r, a.set, a.box_margin)
        h, w = r['frame'].shape[:2]
        out = np.zeros((h, w), bool) if mask is None else mask
        soft = snf.to_480(out, r['resize'], r['A'], r['window'], r['rect_wh'])
        zhi.writestr(f'{g}/{v}.png', cv2.imencode('.png', out.astype(np.uint8) * 255)[1].tobytes())
        z480.writestr(f'{g}/{v}.png', cv2.imencode('.png', (soft >= 0.5).astype(np.uint8) * 255)[1].tobytes())
        cams.setdefault(g, {})[v] = r['camera']
        info[f'{g}/{v}'] = dict(size_wh=[w, h], A=r['A'].tolist(), window=list(r['window']), rect_wh=list(r['rect_wh']), prompt_area_fraction=float(r['prompt'].mean()), prompt480_area_fraction=float(r['prompt480'].mean()),
                                sam_area_fraction=float(out.mean()), sam_area_fraction_480=float((soft >= 0.5).mean()),
                                **{k: x for k, x in rec.items() if k in ('score', 'scores', 'index', 'box', 'skipped', 'any_candidate_keeps_coarse', 'coarse_kept', 'paper_filter', 'paper_removed_px', 'paper_scale')})
        info[f'{g}/{v}']['flags'] = ['sam_low_score'] if rec.get('score') is not None and rec['score'] < ssl.SCORE_FLAG else []
        t = r['frame'].copy()
        for m, col in ((r['prompt'], (0, 0, 255)), (out, (0, 255, 0))):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, cs, -1, col, 1)
        cv2.putText(t, f'{g}/{v}', (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(cv2.resize(t, (360, 480)))
        print(g, v, rec.get('score'), flush=True)
    zhi.close()
    z480.close()
    (a.output / 'frames_hi.json').write_text(json.dumps(info, indent=1))
    (a.output / 'cameras_hi.json').write_text(json.dumps(dict(convention='OpenCV: X_cam = R X_world + t; K of the new frame (frames_hi.json: size, A)', cameras=cams)))
    montage(tiles, 6, a.output / 'overlays.png')


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--set', choices=sorted(snf.DEFAULTS), required=True)
    ap.add_argument('--mode', choices=('native', 'crop'), default='native')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--inputs', default=None)
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--checkpoint', type=Path, default=None)
    ap.add_argument('--box-margin', type=float, default=0.5)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
