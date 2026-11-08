"""SAM 2.1 leg masks of the Foot3D top views (one view per case, the one whose optical axis is closest to the vertical) for the forefoot z0 confirmation (analysis plan 8.2): the prompt rule of the existing
`masks_sam_leg.zip` (`segment_sam_leg.segment_leg`, box margin 0.5, FOCUS-O mask as the coarse prompt, 3 positive and 4 negative points); a view whose FOCUS mask is below 2 % of the frame (0043, 0044, 0047) takes the
cross-view prompt of `segment_sam_leg.run_foot3d`: the visual hull of the SAM masks of the case's three B4 views (`masks_sam_leg.zip`, `three_view_subsets.json` requested views), projected into the top view.

    python foot3d_top_sam.py --code <code root> --data-root <foot3d_multiview> --b4-inputs <derived/c2_foot3d/b4_inputs> --out <dir>

Output: `masks_sam_leg_top.zip` (<case>/<IMG>.png, 0/255, 640 x 480 frame of the C2 predictions) and `masks_sam_leg_top_views.json` (per view: prompt source, SAM score and candidate scores, box, flags, areas).
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--code', type=Path, required=True)
ap.add_argument('--data-root', type=Path, required=True)
ap.add_argument('--b4-inputs', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--checkpoint', type=Path, default=None)
ap.add_argument('--alt-cross-view', nargs='*', default=[], help='cases that also get a cross-view prompt mask, written to masks_sam_leg_top_alt_crossview.zip (the primary masks stay as the rule gives them)')
a = ap.parse_args()
sys.path.insert(0, str(a.code))
sys.path.insert(0, str(a.code / 'scripts'))
import segment_sam_leg as ssl  # noqa: E402
from reconstruction.foot_seg.geometry import Pt3dCamera  # noqa: E402
from reconstruction.foot_seg.sam_wrapper import load_sam2  # noqa: E402

TOP = {'0035': 'IMG_6286', '0036': 'IMG_6336', '0037': 'IMG_6351', '0038': 'IMG_6379', '0039': 'IMG_6430', '0040': 'IMG_6441', '0041': 'IMG_6470', '0042': 'IMG_6559', '0043': 'IMG_6597',
       '0044': 'IMG_6648', '0045': 'IMG_6675', '0046': 'IMG_6705', '0047': 'IMG_6736', '0048': 'IMG_6770'}
CROSS_VIEW_CASES = ('0043', '0044', '0047')           # FOCUS mask empty or nearly empty (asked for by the requesting thread)
BOX_MARGIN = 0.5

subsets = json.loads((a.b4_inputs / 'three_view_subsets.json').read_text(encoding='utf-8'))
focus_zip = zipfile.ZipFile(a.b4_inputs / 'masks_focus_rot3.zip')
sam3_zip = zipfile.ZipFile(a.b4_inputs / 'masks_sam_leg.zip')
predictor = load_sam2(a.checkpoint or ssl.CHECKPOINT, device='cuda')
a.out.mkdir(parents=True, exist_ok=True)
out_zip = zipfile.ZipFile(a.out / 'masks_sam_leg_top.zip', 'w', zipfile.ZIP_DEFLATED)
views, t0 = {}, time.time()
alt_zip = zipfile.ZipFile(a.out / 'masks_sam_leg_top_alt_crossview.zip', 'w', zipfile.ZIP_DEFLATED) if a.alt_cross_view else None


def cam_of(colmap, by_key, key):
    return Pt3dCamera.from_colmap(colmap['camera'], by_key[key])


for case, key in TOP.items():
    root = a.data_root / case
    colmap = json.loads((root / 'colmap.json').read_text(encoding='utf-8'))
    by_key = {Path(im['pth']).stem: im for im in colmap['images']}
    image = by_key[key]
    rgb = cv2.cvtColor(cv2.imread(str(root / 'rgb' / image['pth'])), cv2.COLOR_BGR2RGB)
    focus = ssl.read_png_mask(focus_zip.read(f'{case}/{key}.png'))
    assert rgb.shape[:2] == focus.shape, (case, key, rgb.shape, focus.shape)
    mask, info = ssl.segment_leg(predictor, rgb, focus, BOX_MARGIN)
    source = 'focus' if mask is not None else None
    if mask is None:                                    # no usable FOCUS prompt: cross-view hull of the SAM masks of the three B4 views
        requested = subsets[case]['requested']
        others = [(cam_of(colmap, by_key, k), ssl.read_png_mask(sam3_zip.read(f'{case}/{k}.png'))) for k in requested if k != key]
        if len(others) >= 2:
            region = ssl.hull_prompt([c for c, _ in others], [m for _, m in others], cam_of(colmap, by_key, key))
            if region is not None:
                mask, info = ssl.segment_leg(predictor, rgb, region, 0.0, superset=True)
                source = 'cross-view'
    exported = np.zeros(focus.shape, bool) if mask is None else mask
    ok, png = cv2.imencode('.png', exported.astype(np.uint8) * 255)
    out_zip.writestr(f'{case}/{key}.png', png.tobytes())
    views[f'{case}/{key}'] = dict(ssl.deploy_record(source, info, focus, exported), cross_view_case=case in CROSS_VIEW_CASES, requested_cross_view=case in CROSS_VIEW_CASES, focus_pixels=int(focus.sum()),
                                  sam_pixels=int(exported.sum()))
    if case in a.alt_cross_view:                        # diagnostic alternative, never replaces the rule's mask
        requested = subsets[case]['requested']
        others = [(cam_of(colmap, by_key, k), ssl.read_png_mask(sam3_zip.read(f'{case}/{k}.png'))) for k in requested if k != key]
        region = ssl.hull_prompt([c for c, _ in others], [m for _, m in others], cam_of(colmap, by_key, key)) if len(others) >= 2 else None
        alt_mask, alt_info = (None, {}) if region is None else ssl.segment_leg(predictor, rgb, region, 0.0, superset=True)
        alt_exported = np.zeros(focus.shape, bool) if alt_mask is None else alt_mask
        alt_zip.writestr(f'{case}/{key}.png', cv2.imencode('.png', alt_exported.astype(np.uint8) * 255)[1].tobytes())
        views[f'{case}/{key}']['alt_cross_view'] = dict(sam_score=alt_info.get('score'), candidate_scores=alt_info.get('scores'), box=alt_info.get('box'), sam_pixels=int(alt_exported.sum()), sam_area_fraction=float(alt_exported.mean()))
    print(case, key, source or 'none', 'score', info.get('score'), 'focus area %.3f' % focus.mean(), 'sam area %.3f' % exported.mean(), '%.0f s' % (time.time() - t0), flush=True)
out_zip.close()
if alt_zip is not None:
    alt_zip.close()
(a.out / 'masks_sam_leg_top_views.json').write_text(json.dumps(views, indent=1), encoding='utf-8')
bad = [k for k, v in views.items() if v['prompt_source'] == 'none']
print(len(views), 'views;', 'no mask for:', bad or 'none', flush=True)
