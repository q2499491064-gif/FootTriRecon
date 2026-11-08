"""B4 direct measurement on the C5 new-board groups (12 development groups, FOCUS masks, locked calibration) -> direct_measurements.json.

Inputs are the B4 export of the C5 chain (`derived/c5/b4_inputs/` of the private data repository: cameras.json, masks_focus.zip,
groups.json). The cameras are the 480 x 640 rectified frame in millimetres with the world of `candidate_mm.obj` (origin at the A4
centre, sole near z = 0); the working frame of direct_measure is the paper frame with the origin at a paper corner, so the world is
shifted by the A4 half sizes (neither FL nor FW depends on it).

Pose-uncertain views (`view_pose_uncertain:<view>` of the chain, pose-only camera height std > 0.5 mm): the point estimate keeps every view
at full weight (G-tier experiment: down-weighting the rays of such a view did not improve the estimate and 3 mm weighting made it worse, dropping the
view is catastrophic), but the Monte Carlo moves the cameras of the view by their pose standard deviation (`camera_height_std_mm`, never less than
the generic 0.5 mm), the hull upper bound is widened by the pose error seen in the pixels of the view, and the quantity carries the flag
`view_pose_uncertain:<view>`.

Calibration: without a scan there is no truth for C5. With `--calibration` (an intercept-only calibration fitted on the Foot3D FOCUS cases by
b4_analyze_foot3d.py) the result is bias-corrected with the Foot3D value and gets the model-error sigma of the Foot3D residuals; the flag
`calibration_domain_foot3d_focus` marks that, and the raw estimate is always kept next to it.

    python scripts/b4_run_c5.py --data <FootTriRecon-data> --out <dir> [--calibration cal_foot3d_focus.json] [--mc 40] [--workers 4]
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from direct_measure.calibration import Calibration  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.measure import Params  # noqa: E402
from direct_measure.edge_bias import edge_offset_px, load_edge_bias  # noqa: E402
from direct_measure.uncertainty import McConfig, synthetic_board  # noqa: E402
from run_b4_direct import run  # noqa: E402

A4_HALF = np.array([105.0, 148.5, 0.0])            # world (A4 centre) -> paper frame: X' = X + A4_HALF
VIEWS = ('top', 'medial', 'lateral')
SIGMA_PX = 1.5                                     # FOCUS predictor masks (the Foot3D value for the same predictor)
BOX = ((-40.0, 250.0), (-40.0, 340.0))
PAPER_EXTENT = (10.0, 200.0, 10.0, 287.0)           # A4 sheet (210 x 297 mm) minus a 10 mm edge, working frame: the plane points of the synthetic board
POSE_FLAG = 0.5                                    # mm, same threshold as the chain
# relative standard deviation of the pooled fx of the locked calibration (formal, from the parameter covariance; B2 report section 5):
# zoom 1.1667 10.6 px / 4732.4 px, zoom 1.2068 20.0 px / 4922.1 px. The out-of-fold dispersion of fx is 0.8-1.0 % and 2.7-3.2 %
# (use --fx-rel 0.01 for that sensitivity); the Monte Carlo draws one focal length for the three views of a group.
FX_REL_BY_ZOOM = {'1.1667': 10.6 / 4732.4, '1.2068': 20.0 / 4922.1}


def camera_from_entry(e):
    R = np.array(e['R'], float)
    t = np.array(e['t'], float) - R @ A4_HALF      # X_cam = R (X' - A4_HALF) + t
    return Camera(np.array(e['K'], float), np.zeros(5), R, t, (int(e['width']), int(e['height'])))


def run_group(args):
    data, group, mc_n, plane_sigma, cal_path, out_dir, components, mesh_masks, fx_rel, mask_set, refined, legacy_focal, inputs, edge_bias, heights, *rest = args
    edge_mode = rest[0] if rest else 'scalar'                  # the tuple of the callers before the ends-only mode has 15 items
    end_mode = rest[1] if len(rest) > 1 else 'sphere'
    heel_z_fix = rest[2] if len(rest) > 2 else None
    heel_z_frac = rest[3] if len(rest) > 3 else None
    sd_mode = rest[4] if len(rest) > 4 else 'legacy'
    path = os.path.join(out_dir, group.replace('/', '__') + '.json')
    if os.path.exists(path):
        return group, 'cached'
    try:
        b4 = os.path.join(data, inputs)
        cams_json = json.load(open(os.path.join(b4, 'cameras.json')))
        info = json.load(open(os.path.join(b4, 'groups.json')))[group]
        cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
        masks = []
        if mesh_masks:                           # diagnostic: silhouettes of the FIND mesh in the same cameras (foot + ankle + part of the leg)
            import tempfile
            from b4_eval_foot3d import render_mesh_mask
            from measurement.objio import load_obj
            zpath, folder = mesh_masks.split(':')
            with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory() as tmp:
                V, F = load_obj(z.extract(f"{folder}/{group.replace('/', '__')}/candidate_mm.obj", tmp))
            masks = [render_mesh_mask(V + A4_HALF, F, c) for c in cams]
        elif refined:                            # edge-refined SAM masks of b4_refine_masks.py: mask = filled refined contour, contour = the refined contour
            with zipfile.ZipFile(os.path.join(refined, 'masks.zip')) as z:
                for v in VIEWS:
                    masks.append(cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE))
        else:
            with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip' if mask_set == 'sam' else 'masks_focus.zip')) as z:
                for v in VIEWS:
                    masks.append(cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE))
        if refined and not mesh_masks:
            npz = np.load(os.path.join(refined, 'contours.npz'))
            contours = [drop_border(npz[f'{group}/{v}'], m.shape) for v, m in zip(VIEWS, masks)]
        else:
            contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
        uncertain = [v for v in VIEWS if info['views'][v]['camera_height_std_mm'] > POSE_FLAG]
        sam_flags = []
        if mask_set == 'sam' and not mesh_masks:
            vinfo = json.load(open(os.path.join(b4, 'masks_sam_leg_views.json')))
            sam_flags = [f'{f}:{v}' for v in VIEWS for f in vinfo[f'{group}/{v}']['flags']]
        ms = 1 if info['footedness'] == 'R' else -1
        sp = 0.7 if mesh_masks else SIGMA_PX
        p = Params(box=BOX, sigma_px=sp, view_sigma_mm=sd, end_mode=end_mode, heel_z_fix=heel_z_fix, heel_z_frac=heel_z_frac)
        formal = json.load(open(os.path.join(data, 'derived', 'b1_b2_locked', 'ground_height_mc', 'formal_cov.json')))
        zoom = formal[group]['zoom'].strip('(),') if group in formal else None          # a group of a new zoom class (P01 photos) is not in the ground-height file: --fx-rel is then required
        if not fx_rel and zoom is None:
            raise ValueError(f'{group} is not in formal_cov.json (new zoom class): give --fx-rel (the formal relative sd of the pooled fx)')
        f_rel = fx_rel if fx_rel else FX_REL_BY_ZOOM[zoom]
        # the exported inputs hold the cameras, not the corner detections: the focal draw of the Monte Carlo re-solves the pose from a synthetic grid of the
        # paper plane (what a calibration error does, see direct_measure.uncertainty); --legacy-focal scales K and keeps the pose (before 2026-10-16)
        board = None if legacy_focal else [synthetic_board(c, m, PAPER_EXTENT) for c, m in zip(cams, masks)]
        # v2 item 1: with the scalar edge bias b taken off (`--edge-bias`) the mask-threshold draw is N(0, sigma_edge) instead of U(-1, 1) px
        eb_rec = load_edge_bias(edge_bias) if edge_bias else None
        offsets, msig = edge_offset_px(cams, eb_rec, edge_mode) if eb_rec else (None, None)
        cfg = McConfig(n=mc_n, seed=11, sigma_px=sp, plane_sigma_mm=plane_sigma, view_sigma_mm=sd, f_rel_sigma=f_rel, focal_resolve=not legacy_focal, mask_sigma_px=msig)
        cal = Calibration.from_json(cal_path) if cal_path else None
        e3 = None
        if heights:                              # the height block (IH, BH, H_D, H_IGGB, section widths, heel width): E3 correction of direct_measure/height_e3.json, N = 30 draws
            from direct_measure.height_e3 import load_e3
            e3 = load_e3()
        out = run(cams, masks, contours, ms, list(VIEWS), cal, mc_n, 11, board, p, cfg, components, 60, heights=heights, e3=e3, edge_offset_px=offsets, edge_mode=edge_mode, sd_mode=sd_mode)
        for q in ('FL', 'FW'):
            out[q]['flags'] = list(out[q]['flags']) + [f'view_pose_uncertain:{v}' for v in uncertain]
        out['qc']['flags'] += sam_flags + [f'view_pose_uncertain:{v}' for v in uncertain] + (['calibration_domain_foot3d_focus'] if cal is not None else [])
        rec = dict(group=group, focal_model='legacy_scaleK_fixed_pose' if legacy_focal else 'scaleK_pose_resolved', mask_source='mesh_render' if mesh_masks else (('sam_leg_refined' if refined else 'sam_leg') if mask_set == 'sam' else 'focus_predictor'), footedness=info['footedness'], view_pose_uncertain=uncertain, view_sigma_mm=dict(zip(VIEWS, sd)),
                   orientation_ambiguous_views=info['orientation_ambiguous_views'], plane_sigma_mm=plane_sigma, f_rel_sigma=f_rel, zoom=zoom, direct=out, edge_bias=eb_rec)
    except Exception:
        import traceback
        rec = dict(group=group, error=traceback.format_exc())
    json.dump(rec, open(path, 'w'), default=float)
    return group, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--calibration', default=None)
    ap.add_argument('--mc', type=int, default=40)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--plane-sigma', type=float, default=0.4, help='paper height uncertainty (mm); 0.4 is the project default')
    ap.add_argument('--fx-rel', type=float, default=None, help='relative sd of the focal length for every group (default: the formal sd of the pooled fit of its zoom class)')
    ap.add_argument('--masks', choices=['focus', 'sam'], default='focus', help='silhouettes: FOCUS predictor masks or SAM foot + ankle + lower leg masks')
    ap.add_argument('--refined', default=None, help='output directory of b4_refine_masks.py c5 (masks.zip + contours.npz): edge-refined SAM masks and contours (with --masks sam)')
    ap.add_argument('--legacy-focal', action='store_true', help='focal Monte Carlo draws that scale K and keep the pose (the behaviour before 2026-10-16, unphysical; kept to reproduce old tables)')
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--inputs', default='derived/c5/b4_inputs', help='B4 input folder, relative to --data (e.g. derived/c5/v2/b4_inputs for the three groups rerun on the v2 chain)')
    ap.add_argument('--mesh-masks', default=None, help='<zip>:<folder> of the FIND meshes (e.g. c5_locked_final_meshes.zip:c5_locked): diagnostic run on mesh silhouettes instead of the FOCUS masks')
    ap.add_argument('--edge-bias', default=None, help='edge_bias_applied/1 file (scripts/make_edge_bias_file.py): the scalar edge bias b is taken off the SAM masks to a fraction of a pixel and the mask-threshold draw is N(0, sigma_edge) (with --masks sam)')
    ap.add_argument('--edge-bias-mode', choices=['scalar', 'ends'], default='scalar', help="'scalar': b on the whole outline; 'ends': b_end of the file, at the heel and toe classes only (v2 candidate; needs b_end_mm in the file)")
    ap.add_argument('--no-components', action='store_true', help='skip the one-source-at-a-time Monte Carlo')
    ap.add_argument('--heights', action='store_true', help='also run the height block (B4 height measurement: IH, BH, H_D, H_IGGB, section widths, planes; N = 30 draws, E3 correction); FL and FW are the same as without it')
    ap.add_argument('--end-mode', choices=['sphere', 'spec', 'band'], default='sphere', help="end points of FL: 'sphere' (tangent spheres, the frozen v1/v2 reading), 'spec' (the specification's rules on the visual hull) or 'band' (fixed height band on the hull); spec and band are candidates that did not meet the adoption condition")
    ap.add_argument('--heel-z-fix', type=float, default=None, help='v2 candidate: hold the height of the heel sphere centre at this value (mm above the floor) instead of fitting it')
    ap.add_argument('--heel-z-frac', type=float, default=None, help='v2 candidate: hold the height of the heel sphere centre at this fraction of the hull length (alternative to --heel-z-fix)')
    ap.add_argument('--sd-mode', choices=['legacy', 'remap'], default='legacy', help="signed distance of the silhouettes: 'legacy' (what v1 was made with; a shift or margin of k px moves the boundary by about k - 0.4 px) or 'remap' (v2: by k px, see direct_measure.hull)")
    a = ap.parse_args()
    if a.edge_bias_mode != 'scalar' and not a.edge_bias:
        ap.error('--edge-bias-mode ends needs --edge-bias')
    if a.edge_bias and (a.masks != 'sam' or a.mesh_masks or a.refined):
        ap.error('--edge-bias is the bias of the plain SAM masks: use it with --masks sam only (not FOCUS masks, mesh silhouettes or --refined)')
    os.makedirs(a.out, exist_ok=True)
    groups = sorted(json.load(open(os.path.join(a.data, a.inputs, 'groups.json'))))
    if a.groups:
        groups = [g for g in groups if g in a.groups]
    jobs = [(a.data, g, a.mc, a.plane_sigma, a.calibration, a.out, not a.no_components, a.mesh_masks, a.fx_rel, a.masks, a.refined, a.legacy_focal, a.inputs, a.edge_bias, a.heights, a.edge_bias_mode, a.end_mode, a.heel_z_fix, a.heel_z_frac, a.sd_mode) for g in groups]
    with Pool(a.workers) as pool:
        for i, (g, st) in enumerate(pool.imap_unordered(run_group, jobs)):
            print(f'{i + 1}/{len(jobs)} {g} {st}', flush=True)
    out = {}
    for g in groups:
        r = json.load(open(os.path.join(a.out, g.replace('/', '__') + '.json')))
        out[g] = r
    json.dump(out, open(os.path.join(a.out, 'direct_measurements.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
