"""B4 height measurement on Foot3D Multiview (the 3-view subsets of the C2 protocol), two mask types: the rendered scan (the upper limit of a segmentation)
and the unrefined SAM masks (what the pipeline gets).  Per case and mask type one JSON: B4 FL / FW, the heights and widths of the four planes (hull E0,
circle E1, conic E2), the Monte-Carlo summary with the components, the conservative upper bound (masks dilated by hull_margin_k * sigma_px) and the truth of
the planes from the scan (spec v2.4, same working frame; absolute z).

    python scripts/b4_height_eval_foot3d.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--mc 30] [--mc-part 14] [--workers 4]
"""
import argparse
import json
import os
import sys
import time
import traceback
import zipfile
from dataclasses import replace
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_eval_foot3d import BOX, GROUND_EXTENT, MIN_AREA, camera_from_entry, canonical, render_mesh_mask  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.height import HEIGHT_PARTS, HeightParams, camera_features, measure_heights, monte_carlo_heights, summarize_draws  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.qc import mask_check  # noqa: E402
from direct_measure.uncertainty import McConfig, synthetic_board  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from measurement.section_truth import PLANES, plane_truths  # noqa: E402

COMPONENTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'edge', 'R', 'rho')


def load_case(data, sid, kind, floor):
    b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
    cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
    ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
    cams0 = [camera_from_entry(cam_all[i]) for i in ids]
    V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
    V = V * 1000.0
    if kind == 'gt_render':
        masks = [render_mesh_mask(V, F, c) for c in cams0]
    else:
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
            masks = []
            for i in ids:
                name = [n for n in z.namelist() if n.endswith(f'{sid}/{i}.png')][0]
                masks.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
    area = [float((m > 0).mean()) for m in masks]
    use = [k for k, a in enumerate(area) if a >= MIN_AREA]
    cams0, masks = [cams0[k] for k in use], [masks[k] for k in use]
    cams, delta = canonical(cams0, floor)
    return cams, masks, V - delta, F, [ids[k] for k in use], area


def run_case(args):
    data, sid, kind, side, mc_n, mc_part, floor, out_dir, f_rel = args
    path = os.path.join(out_dir, f'{sid}_{kind}.json')
    if os.path.exists(path):
        return sid, kind, 'cached'
    t0 = time.time()
    try:
        cams, masks, V, F, views, area = load_case(data, sid, kind, floor)
        sp = 0.7 if kind == 'gt_render' else 1.5
        contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        ms = 1 if side == 'right' else -1
        params = Params(box=BOX, sigma_px=sp)
        hull = VisualHull(cams, [Silhouette(m, pad=60) for m in masks])
        res = measure_direct(cams, None, contours, ms, params, hull=hull, bounds=False)
        hp = HeightParams()
        H = measure_heights(cams, hull, res, ms, hp)
        Hup = measure_heights(cams, hull, res, ms, hp, margin_px=params.hull_margin_k * sp)
        flags_mask, unsupp = mask_check(cams, hull, params.box)
        m = measure_foot(V, F, footedness=side)
        truth = plane_truths(V, F, m)
        board = [synthetic_board(c, mk, GROUND_EXTENT) for c, mk in zip(cams, masks)]
        cfg = McConfig(n=mc_n, seed=7, sigma_px=sp, f_rel_sigma=f_rel, focal_resolve=True)
        mc = {}
        draws = monte_carlo_heights(cams, hull, contours, ms, res, params, hp, cfg, board, parts=COMPONENTS, nominal_heights=H, step=0.5)
        mc['total'] = summarize_draws(draws)
        mc['parts'] = {}
        for part in COMPONENTS:
            n = mc_part if part not in ('R', 'rho') else mc_n
            dr = monte_carlo_heights(cams, hull, contours, ms, res, params, hp, replace(cfg, n=n, seed=cfg.seed + 101), board, parts=(part,), nominal_heights=H, step=0.5)
            mc['parts'][part] = summarize_draws(dr)
        rec = dict(sid=sid, kind=kind, side=side, views=views, cameras=camera_features(cams, res), mask_area=area, mask_flags=flags_mask, view_unsupported=unsupp, sigma_px=sp,
                   truth=dict(FL=m['FL'], FW=m['FW'], planes={n: truth[n] for n in PLANES}, H_D=truth['H_D'], IH=m['IH'], BH=m['BH'], floor_offset=m['qc']['floor_offset']),
                   B4=dict(FL=res['FL'], FW=res['FW'], flags=res['qc']['flags']), heights={n: dict(r) for n, r in H['planes'].items()}, upper={n: r.get('H_hull') for n, r in Hup['planes'].items()},
                   upper_W_hull={n: r.get('W_hull') for n, r in Hup['planes'].items()}, M1s=H.get('M1s'), M5s=H.get('M5s'), mc=mc, mc_n=mc_n, mc_part=mc_part, seconds=time.time() - t0)
    except Exception:                                                        # noqa: BLE001
        rec = dict(sid=sid, kind=kind, error=traceback.format_exc())
    json.dump(rec, open(path, 'w'), default=float)
    return sid, kind, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--c2', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mc', type=int, default=30)
    ap.add_argument('--mc-part', type=int, default=14)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--kinds', nargs='*', default=['gt_render', 'sam'])
    ap.add_argument('--sids', nargs='*', default=None)
    ap.add_argument('--floor', type=float, default=4.5)
    ap.add_argument('--f-rel', type=float, default=0.003)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    jobs = [(a.data, sid, kind, r['footedness_inferred'], a.mc, a.mc_part, a.floor, a.out, a.f_rel) for sid, r in sorted(rows.items()) if not a.sids or sid in a.sids for kind in a.kinds]
    with Pool(a.workers) as pool:
        for i, (sid, kind, st) in enumerate(pool.imap_unordered(run_case, jobs)):
            print(f'{i + 1}/{len(jobs)} {sid} {kind} {st}', flush=True)


if __name__ == '__main__':
    main()
