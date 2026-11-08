"""B4 direct measurement on Foot3D Multiview: the 3-view subsets of the C2 protocol, silhouettes from the scan itself (the upper limit
of what a segmentation can give) and from the FOCUS-O predictor (what the pipeline would get).

Per case and mask type one JSON with the raw estimate, the Monte-Carlo summary and the truth (spec v2.4 sizes of the scan), for the
comparison with the C2 multi-start results in b4_analyze_foot3d.py. The cameras are the dataset cameras (OpenCV form, mm); the
world is moved to the working frame of direct_measure (foot centre at (105, 150), floor at z = 0; the Foot3D scans sit about 4.5 mm
above the dataset z = 0, a dataset-level constant found in C2, see --floor).

    python scripts/b4_eval_foot3d.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--mc 40] [--workers 4]
"""
import argparse
import json
import os
import sys
import time
import traceback
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.measure import Params  # noqa: E402
from direct_measure.edge_bias import edge_offset_px, load_edge_bias  # noqa: E402
from direct_measure.uncertainty import McConfig, synthetic_board  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402
from run_b4_direct import run  # noqa: E402

FOOT_CENTRE = np.array([105.0, 150.0])
BOX = ((-140.0, 350.0), (-140.0, 440.0))
GROUND_EXTENT = (-195.0, 405.0, -150.0, 450.0)       # ground plane (z = 0) around the foot centre: the plane points of the synthetic board for the focal draw
MIN_AREA = 0.02                       # the official FOCUS code drops views whose mask covers less than 2 % of the image


def camera_from_entry(e):
    return Camera(np.array(e['K'], float), np.zeros(5), np.array(e['R'], float), np.array(e['t'], float), (int(e['width']), int(e['height'])))


def closest_point_to_axes(cams):
    """Point closest (least squares) to the optical axes of the cameras."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cams:
        d = c.R[2]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c.centre
    return np.linalg.solve(A, b)


def canonical(cams, floor):
    """Cameras of the working frame: X' = X - delta with delta = (c_x - 105, c_y - 150, floor), c = point closest to the optical axes."""
    c = closest_point_to_axes(cams)
    delta = np.array([c[0] - FOOT_CENTRE[0], c[1] - FOOT_CENTRE[1], floor])
    out = [Camera(k.K, k.dist, k.R, k.t + k.R @ delta, k.size) for k in cams]
    return out, delta


def render_mesh_mask(V, F, cam):
    uv, depth = cam.project(V)
    ok = (depth[F] > 1.0).all(1)
    tri = np.round(uv[F[ok]] * 16.0).astype(np.int32)
    m = np.zeros((cam.size[1], cam.size[0]), np.uint8)
    for t3 in tri:
        cv2.fillConvexPoly(m, t3, 255, lineType=cv2.LINE_8, shift=4)
    return m


def run_case(args):
    data, sid, kind, side, truth, mc_n, floor, sigma_px, out_dir, components, f_rel, refined, legacy_focal, inputs, edge_bias, *rest = args
    edge_mode = rest[0] if rest else 'scalar'
    end_mode = rest[1] if len(rest) > 1 else 'sphere'
    heel_z_fix = rest[2] if len(rest) > 2 else None
    heel_z_frac = rest[3] if len(rest) > 3 else None
    sd_mode = rest[4] if len(rest) > 4 else 'legacy'
    path = os.path.join(out_dir, f'{sid}_{kind}.json')
    if os.path.exists(path):
        return sid, kind, 'cached'
    t0 = time.time()
    try:
        b4 = os.path.join(data, inputs)
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        sub = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]
        ids = sub['requested']
        cams0 = [camera_from_entry(cam_all[i]) for i in ids]
        if kind == 'gt_render':
            V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
            V = V * 1000.0
            masks = [render_mesh_mask(V, F, c) for c in cams0]
        elif kind == 'sam_ref':                 # SAM masks with the edge refinement of b4_refine_masks.py frames: mask = filled refined contour
            with zipfile.ZipFile(os.path.join(refined, 'masks.zip')) as z:
                masks = [cv2.imdecode(np.frombuffer(z.read(f'{sid}/{i}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for i in ids]
            npz = np.load(os.path.join(refined, 'contours.npz'))
            ref_contours = [npz[f'{sid}/{i}'] for i in ids]
        else:                                   # 'focus': the FOCUS-O predictor masks; 'sam': SAM 2.1 foot + ankle + lower leg masks; 'sam_e<k>': eroded by k px
            with zipfile.ZipFile(os.path.join(b4, 'masks_focus_rot3.zip' if kind == 'focus' else 'masks_sam_leg.zip')) as z:
                masks = []
                for i in ids:
                    name = [n for n in z.namelist() if n.endswith(f'{sid}/{i}.png')][0]
                    masks.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
            if '_e' in kind:                    # sensitivity study: the mask boundary moved inwards by k px
                k = int(kind.split('_e')[1])
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
                masks = [cv2.erode(m, kern) for m in masks]
        area = [float((m > 0).mean()) for m in masks]
        use = [k for k, a in enumerate(area) if a >= MIN_AREA]
        cams0, masks = [cams0[k] for k in use], [masks[k] for k in use]
        cams, delta = canonical(cams0, floor)
        if kind == 'sam_ref':
            contours = [drop_border(ref_contours[k], m.shape) for k, m in zip(use, masks)]
        else:
            contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        ms = 1 if side == 'right' else -1
        p = Params(box=BOX, sigma_px=sigma_px, end_mode=end_mode, heel_z_fix=heel_z_fix, heel_z_frac=heel_z_frac)
        # the focal draw is a calibration error: K scaled and the pose re-solved from a synthetic grid of the ground plane (direct_measure.uncertainty);
        # --legacy-focal keeps the pose (the behaviour before 2026-10-16, unphysical)
        board = None if legacy_focal else [synthetic_board(c, m, GROUND_EXTENT) for c, m in zip(cams, masks)]
        # v2 item 1: with the scalar edge bias b taken off (`--edge-bias`) the mask-threshold draw is N(0, sigma_edge) instead of U(-1, 1) px
        eb_rec = load_edge_bias(edge_bias) if edge_bias else None
        offsets, msig = edge_offset_px(cams, eb_rec, edge_mode) if eb_rec else (None, None)
        cfg = McConfig(n=mc_n, seed=7, sigma_px=sigma_px, f_rel_sigma=f_rel, focal_resolve=not legacy_focal, mask_sigma_px=msig)
        out = run(cams, masks, contours, ms, [f'v{k}' for k in range(len(cams))], None, mc_n, 7, board, p, cfg, components, 60, edge_offset_px=offsets, edge_mode=edge_mode, sd_mode=sd_mode)
        rec = dict(sid=sid, kind=kind, focal_model='legacy_scaleK_fixed_pose' if legacy_focal else 'scaleK_pose_resolved', f_rel_sigma=f_rel, side=side, n_views=len(cams), views=[ids[k] for k in use], mask_area=area, truth=truth, direct=out,
                   delta=delta.tolist(), seconds=time.time() - t0, edge_bias=eb_rec)
    except Exception:
        rec = dict(sid=sid, kind=kind, error=traceback.format_exc())
    json.dump(rec, open(path, 'w'), default=float)
    return sid, kind, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--c2', required=True, help='results_c2.json (truth sizes and inferred footedness per scene)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mc', type=int, default=40)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--no-components', action='store_true', help='skip the one-source-at-a-time Monte Carlo')
    ap.add_argument('--kinds', nargs='*', default=['gt_render', 'focus', 'sam'], help='mask types: gt_render (scan silhouette), focus (FOCUS predictor), sam (SAM foot + leg), sam_e1 / sam_e2 (SAM eroded by 1 / 2 px, sensitivity study), sam_ref (SAM with edge refinement, needs --refined)')
    ap.add_argument('--sids', nargs='*', default=None, help='only these cases')
    ap.add_argument('--refined', default=None, help='output directory of b4_refine_masks.py frames (masks.zip + contours.npz), needed for the kind sam_ref')
    ap.add_argument('--f-rel', type=float, default=0.003, help='relative sd of the focal length shared by the views (merged fits of the C5 chain: 0.22-0.41 %%; the dataset cameras have no formal value)')
    ap.add_argument('--legacy-focal', action='store_true', help='focal Monte Carlo draws that scale K and keep the pose (before 2026-10-16, unphysical; kept to reproduce old tables)')
    ap.add_argument('--floor', type=float, default=4.5, help='height of the scan sole above the dataset z = 0 (mm)')
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs', help='B4 input folder (cameras.json, three_view_subsets.json, masks_*.zip), relative to --data or absolute (e.g. a rule folder of foot3d_resegment_low_score.py)')
    ap.add_argument('--edge-bias', default=None, help='edge_bias_applied/1 file (scripts/make_edge_bias_file.py): the scalar edge bias b is taken off the masks to a fraction of a pixel and the mask-threshold draw is N(0, sigma_edge) (plain SAM masks only: --kinds sam)')
    ap.add_argument('--edge-bias-mode', choices=['scalar', 'ends'], default='scalar', help="'scalar': b on the whole outline; 'ends': b_end of the file, at the heel and toe classes only (v2 candidate; needs b_end_mm in the file)")
    ap.add_argument('--end-mode', choices=['sphere', 'spec', 'band'], default='sphere', help="end points of FL: 'sphere' (tangent spheres, the frozen v1/v2 reading), 'spec' (the specification's rules on the visual hull) or 'band' (fixed height band on the hull); spec and band are candidates that did not meet the adoption condition")
    ap.add_argument('--heel-z-fix', type=float, default=None, help='v2 candidate: hold the height of the heel sphere centre at this value (mm above the floor) instead of fitting it')
    ap.add_argument('--heel-z-frac', type=float, default=None, help='v2 candidate: hold the height of the heel sphere centre at this fraction of the hull length (alternative to --heel-z-fix)')
    ap.add_argument('--sd-mode', choices=['legacy', 'remap'], default='legacy', help="signed distance of the silhouettes: 'legacy' (what v1 was made with; a shift or margin of k px moves the boundary by about k - 0.4 px) or 'remap' (v2: by k px, see direct_measure.hull)")
    a = ap.parse_args()
    if a.edge_bias_mode != 'scalar' and not a.edge_bias:
        ap.error('--edge-bias-mode ends needs --edge-bias')
    if a.edge_bias and set(a.kinds) != {'sam'}:
        ap.error('--edge-bias is the bias of the plain SAM masks: use it with --kinds sam only (not the rendered, FOCUS, eroded or edge-refined silhouettes)')
    os.makedirs(a.out, exist_ok=True)
    rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    jobs = []
    for sid, r in sorted(rows.items()):
        if a.sids and sid not in a.sids:
            continue
        truth = dict(FL=r['GT']['FL'], FW=r['GT']['FW'])
        for kind, sp in (('gt_render', 0.7), ('focus', 1.5), ('sam', 1.5), ('sam_e1', 1.5), ('sam_e2', 1.5), ('sam_ref', 1.5)):
            if kind not in a.kinds:
                continue
            jobs.append((a.data, sid, kind, r['footedness_inferred'], truth, a.mc, a.floor, sp, a.out, not a.no_components, a.f_rel, a.refined, a.legacy_focal, a.inputs, a.edge_bias, a.edge_bias_mode, a.end_mode, a.heel_z_fix, a.heel_z_frac, a.sd_mode))
    with Pool(a.workers) as pool:
        for i, (sid, kind, st) in enumerate(pool.imap_unordered(run_case, jobs)):
            print(f'{i + 1}/{len(jobs)} {sid} {kind} {st}', flush=True)


if __name__ == '__main__':
    main()
