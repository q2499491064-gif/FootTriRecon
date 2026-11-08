"""B4 heel width HW on Foot3D Multiview (3-view subsets of the C2 protocol), rendered scan masks (upper limit) and unrefined SAM masks (what the pipeline gets).
Per case and mask type one JSON: B4 FL / FW, HW (hull at the prior heights of the widest points), HW_hull (hull over 1..25 mm, with the upper-bound margin
hull_margin_k * sigma_px), the Monte-Carlo summary with components and the truth of the scan (spec v2.4, same working frame).

    python scripts/b4_hw_eval_foot3d.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--mc 40] [--mc-part 16] [--workers 2]
"""
import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_eval_foot3d import BOX, GROUND_EXTENT  # noqa: E402
from b4_height_eval_foot3d import COMPONENTS, load_case  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.heel_width import HeelParams, measure_heel_width  # noqa: E402
from direct_measure.height import HeightParams, camera_features, monte_carlo_heights, summarize_draws  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.uncertainty import McConfig, synthetic_board  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.section_truth import heel_truth  # noqa: E402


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
        hw = HeelParams()
        H = measure_heel_width(cams, hull, res, ms, hw)
        Hup = measure_heel_width(cams, hull, res, ms, hw, margin_px=params.hull_margin_k * sp)
        m = measure_foot(V, F, footedness=side)
        truth = heel_truth(V, F, m)
        board = [synthetic_board(c, mk, GROUND_EXTENT) for c, mk in zip(cams, masks)]
        cfg = McConfig(n=mc_n, seed=7, sigma_px=sp, f_rel_sigma=f_rel, focal_resolve=True)
        hp = HeightParams()
        mc = {'total': summarize_draws(monte_carlo_heights(cams, hull, contours, ms, res, params, hp, cfg, board, parts=COMPONENTS, hw=hw, heights=False))}
        mc['parts'] = {}
        for part in COMPONENTS:
            if part in ('R',):
                continue
            n = mc_part if part != 'rho' else mc_n
            mc['parts'][part] = summarize_draws(monte_carlo_heights(cams, hull, contours, ms, res, params, hp, replace(cfg, n=n, seed=cfg.seed + 101), board, parts=(part,),
                                                                    hw=hw, heights=False))
        rec = dict(sid=sid, kind=kind, side=side, views=views, cameras=camera_features(cams, res), sigma_px=sp, truth=dict(FL=m['FL'], FW=m['FW'], HW=m['HW'], **truth),
                   B4=dict(FL=res['FL'], FW=res['FW'], flags=res['qc']['flags']), hw={k: v for k, v in H.items()},
                   upper=dict(HW_hull=Hup['HW_hull'], HW=Hup['HW']), mc=mc, mc_n=mc_n, mc_part=mc_part, seconds=time.time() - t0)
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
    ap.add_argument('--mc', type=int, default=40)
    ap.add_argument('--mc-part', type=int, default=16)
    ap.add_argument('--workers', type=int, default=2)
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
