"""Object masks of the rigid-object photos (`rigid_b4_prepare.py` output): `coarse` = colour mask inside the volume above the sheet (cloud, CPU), `sam` = SAM 2.1 refinement of the coarse mask with the
prompt rule of the foot chain (`segment_sam_leg.segment_leg`: box = coarse mask grown by 50 %, 3 positive points inside, 4 negative points outside, highest-scoring candidate that keeps 90 % of the coarse
mask, `remove_paper`), local GPU.

The coarse mask stands where the FOCUS mask stands for the feet: red (saturated) objects by their HSV saturation, the black cylinder by its darkness, both inside the convex hull of the sheet projected at z = 0 and
z = ZMAX (the part of the frame where an object on the sheet can appear), the dark mask without the four marker blocks of the board, largest component, holes filled.

    python scripts/rigid_b4_masks.py coarse --prep <rigid_b4_prepare output> --output <dir>
    python scripts/rigid_b4_masks.py sam --prep <rigid_b4_prepare output> --coarse <dir of coarse> --output <dir> [--checkpoint <sam2.1_hiera_large.pt>]

Output: `masks_<kind>.zip` (<group>/<view>.png), `overlays_<kind>.png`, `views_<kind>.json` (area, SAM score, flags).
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
VIEWS = ('top', 'medial', 'lateral')
MIN_COVERAGE = 0.005                              # coarse mask smaller than this share of the frame is not a prompt (SAM stage)
ZMAX = 75.0                                        # mm, above the sheet (the tallest object is 69.9 mm)
SAT_MIN = 110                                      # HSV saturation (0-255) of the red objects
DARK_MAX = 85                                      # HSV value (0-255) of the black cylinder
BLOCK_MARGIN = 4.0                                 # mm around the 30 mm marker blocks
BLOCKS = [(30.0, 30.0), (180.0, 30.0), (30.0, 267.0), (180.0, 267.0)]      # block centres, board frame (origin = page corner)
A4_CENTRE = (105.0, 148.5)


def project(camera, pts):
    k, r, t = np.array(camera['K']), np.array(camera['R']), np.array(camera['t'])
    xc = np.asarray(pts, float) @ r.T + t
    return (xc[:, :2] / xc[:, 2:3]) @ k[:2, :2].T + k[:2, 2]


def region_masks(camera, size_wh, pad_lr=(60, 60)):
    """(volume, blocks): where an object standing on the sheet can appear (inside the photographed part of the frame, not the zero padding); the marker blocks (A4-centred world: z out of the paper)."""
    hw, hl = A4_CENTRE
    ring = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]], float)
    pts = np.vstack([np.c_[ring, np.zeros(4)], np.c_[ring * 0.9, np.full(4, ZMAX)]])
    hull = cv2.convexHull(np.round(project(camera, pts)).astype(np.int32))
    volume = np.zeros((size_wh[1], size_wh[0]), np.uint8)
    cv2.fillConvexPoly(volume, hull, 1)
    volume[:, :pad_lr[0]] = 0
    volume[:, size_wh[0] - pad_lr[1]:] = 0
    blocks = np.zeros_like(volume)
    h = 15.0 + BLOCK_MARGIN
    for cx, cy in BLOCKS:
        c = np.array([[cx - A4_CENTRE[0] - h, cy - A4_CENTRE[1] - h], [cx - A4_CENTRE[0] + h, cy - A4_CENTRE[1] - h], [cx - A4_CENTRE[0] + h, cy - A4_CENTRE[1] + h], [cx - A4_CENTRE[0] - h, cy - A4_CENTRE[1] + h]])
        cv2.fillConvexPoly(blocks, np.round(project(camera, np.c_[c, np.zeros(4)])).astype(np.int32), 1)
    return volume.astype(bool), blocks.astype(bool)


def coarse_mask(rgb, camera, kind, pad_lr=(60, 60)):
    h, w = rgb.shape[:2]
    volume, blocks = region_masks(camera, (w, h), pad_lr)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if kind == 'cylinder':
        raw = (hsv[..., 2] < DARK_MAX) & volume & ~blocks          # the black marker blocks look like the black object; the red objects need no exclusion
    else:
        raw = (hsv[..., 1] > SAT_MIN) & volume
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    if count < 2:
        return np.zeros((h, w), bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == k).astype(np.uint8)
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    padded = np.pad(1 - comp, 1, constant_values=1).astype(np.uint8)
    cv2.floodFill(padded, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    return (comp.astype(bool)) | (padded[1:-1, 1:-1] == 1)


def outline(image, mask, color, thickness=1):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, color, thickness)


def montage(tiles, columns, path):
    rows = [np.hstack(tiles[i:i + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[i:i + columns]))) for i in range(0, len(tiles), columns)]
    cv2.imwrite(str(path), np.vstack(rows))


def kind_of(group):
    return group.split('_')[0]


def load_frames(prep):
    z = zipfile.ZipFile(prep / 'frames.zip')
    cams = json.loads((prep / 'cameras.json').read_text())['cameras']
    groups = json.loads((prep / 'groups.json').read_text())
    for g in sorted(cams):
        pad = groups[g]['frame']['resize']['padding_ltrb']
        for v in VIEWS:
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            yield g, v, rgb, dict(cams[g][v], pad_lr=(pad[0], pad[2]))


def run_coarse(a):
    a.output.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(a.output / 'masks_coarse.zip', 'w', zipfile.ZIP_DEFLATED)
    tiles, info = [], {}
    for g, v, rgb, cam in load_frames(a.prep):
        m = coarse_mask(rgb, cam, kind_of(g), cam['pad_lr'])
        zf.writestr(f'{g}/{v}.png', cv2.imencode('.png', m.astype(np.uint8) * 255)[1].tobytes())
        info[f'{g}/{v}'] = dict(area_fraction=float(m.mean()))
        t = rgb[..., ::-1].copy()
        outline(t, m, (0, 255, 0), 1)
        cv2.putText(t, f'{g}/{v}', (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(t)
    zf.close()
    (a.output / 'views_coarse.json').write_text(json.dumps(info, indent=1))
    montage(tiles, 6, a.output / 'overlays_coarse.png')


def run_sam(a):
    import torch  # noqa: F401
    from reconstruction.foot_seg.sam_wrapper import load_sam2
    import segment_sam_leg as ssl
    from segment_sam_leg import paper_polygon_mask, remove_paper, segment_leg
    ssl.MIN_COVERAGE = MIN_COVERAGE                 # the foot chain's 2 % rule would drop the small objects (the lying cylinder from above is 1.6 % of the frame)
    a.output.mkdir(parents=True, exist_ok=True)
    coarse_zip = zipfile.ZipFile(a.coarse / 'masks_coarse.zip')
    predictor = load_sam2(a.checkpoint or ssl.CHECKPOINT, device='cuda')
    zf = zipfile.ZipFile(a.output / 'masks_sam.zip', 'w', zipfile.ZIP_DEFLATED)
    tiles, info = [], {}
    for g, v, rgb, cam in load_frames(a.prep):
        coarse = cv2.imdecode(np.frombuffer(coarse_zip.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        mask, rec = segment_leg(predictor, rgb, coarse, a.box_margin)
        if mask is not None:
            mask, extra = remove_paper(mask, coarse, rgb, paper_polygon_mask(cam, (rgb.shape[1], rgb.shape[0])))
            rec.update(extra)
        out = np.zeros_like(coarse) if mask is None else mask
        zf.writestr(f'{g}/{v}.png', cv2.imencode('.png', out.astype(np.uint8) * 255)[1].tobytes())
        info[f'{g}/{v}'] = dict(coarse_fraction=float(coarse.mean()), sam_fraction=float(out.mean()), **{k: x for k, x in rec.items() if k in ('score', 'scores', 'index', 'box', 'skipped', 'any_candidate_keeps_coarse', 'paper_removed_px')})
        t = rgb[..., ::-1].copy()
        outline(t, coarse, (0, 0, 255), 1)
        outline(t, out, (0, 255, 0), 1)
        cv2.putText(t, f'{g}/{v}', (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(t)
        print(g, v, info[f'{g}/{v}'].get('score'), flush=True)
    zf.close()
    (a.output / 'views_sam.json').write_text(json.dumps(info, indent=1))
    montage(tiles, 6, a.output / 'overlays_sam.png')


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('coarse')
    c.add_argument('--prep', type=Path, required=True)
    c.add_argument('--output', type=Path, required=True)
    s = sub.add_parser('sam')
    s.add_argument('--prep', type=Path, required=True)
    s.add_argument('--coarse', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    s.add_argument('--checkpoint', type=Path, default=None, help='SAM 2.1 checkpoint (default: the one of segment_sam_leg.py)')
    s.add_argument('--box-margin', type=float, default=0.5)
    a = ap.parse_args()
    run_coarse(a) if a.cmd == 'coarse' else run_sam(a)


if __name__ == '__main__':
    main()
