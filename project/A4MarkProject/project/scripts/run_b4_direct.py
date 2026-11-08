"""B4 direct measurement of FL and FW from calibrated silhouettes -> direct_measurements.json (spec 测量直出分支规格 section 1).

    python scripts/run_b4_direct.py --cameras cameras.json --views top medial lateral --masks top.png medial.png lateral.png \\
        (--footedness left|right | --medial-sign 1|-1) [--contours c_top.npy c_medial.npy c_lateral.npy] [--calibration cal.json] \\
        [--board-corners corners.json] [--mc 100] [--seed 0] --out direct_measurements.json

`cameras.json`: {view: {K, dist, R, t, image_size}} (OpenCV, world = paper frame in mm, z up). The masks are the foot + leg silhouettes
in the image frame of each camera; without `--contours` the outer contour is traced on the mask (border points dropped). With a
`--calibration` file (fitted by b4_analyze_g.py) the estimate is bias-corrected and the interval is estimate +- k * sigma_total; without
it the result is the raw estimate with the Monte-Carlo spread only and the qc flag `uncalibrated`.
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dataclasses import replace  # noqa: E402

from direct_measure.calibration import Calibration, finalize, geometry_features, sigma_components, underconstrained  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure import edge_bias as eb  # noqa: E402
from direct_measure.edge_bias import edge_contact_endpoints  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.qc import mask_check  # noqa: E402
from direct_measure.uncertainty import McConfig, monte_carlo, summarize  # noqa: E402


COMPONENT_PARTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'height')


def run(cams, masks, contours, medial_sign, roles, calibration=None, n_mc=100, seed=0, board=None, params=None, mc_cfg=None, components=True, sil_pad=None,
        heights=False, e3=None, height_mc=30, height_mc_part=14, edge_offset_px=None, edge_mode='scalar', sd_mode='legacy'):
    """Returns the direct_measurements dict. With `components` the Monte Carlo is also run one source of noise at a time and the sigma of
    every quantity is split into shared (focal length, board pose, paper height, board scale) and non-shared parts (plan A).
    `edge_offset_px` (pixels per view, `edge_bias.edge_offset_px`) with `edge_mode` 'scalar': the bias is taken off the whole outline; 'ends' (v2 candidate): the offset is b_end and only the two ends of the
    foot move (see below).  `sd_mode` 'legacy' (every v1 result) or 'remap' (v2: a shift of b px and a margin of k px move the silhouette boundary by b and k px; `direct_measure.hull`)."""
    params = params or Params()
    sils = [Silhouette(m, sd_mode=sd_mode) if sil_pad is None else Silhouette(m, pad=sil_pad, sd_mode=sd_mode) for m in masks]
    ends_info = None
    ends_flags = []
    if edge_offset_px is not None and edge_mode not in eb.EDGE_MODES:
        raise ValueError(f'edge_mode {edge_mode!r}: expected one of {eb.EDGE_MODES}')
    if edge_offset_px is not None and edge_mode == 'scalar':
        # v2 item 1: the scalar edge bias b (`direct_measure.edge_bias.edge_offset_px`, pixels per view, > 0 = the mask is fat) is taken off to a fraction of a pixel: the signed distance map of every
        # silhouette is shifted inward by it (a binary mask could only be eroded by whole pixels; a hull margin is overridden by the explicit margins of the measurement code) and the contour points move
        # inward along the outward normals of the silhouette.
        off = np.asarray(edge_offset_px, float)
        contours = [np.asarray(uv, float) - o * s.outward_normals(uv) if len(uv) else np.asarray(uv, float) for uv, o, s in zip(contours, off, sils)]
        sils = [s.eroded(o) for s, o in zip(sils, off)]
    elif edge_offset_px is not None:
        # v2 candidate "ends only": a first measurement on the raw masks gives B4's own axis, pternion and hull; the outline points of every view get the deployed class (the chord of their ray inside the hull of the
        # other views, in the foot frame of B4); the points of the classes heel and toe move by b_end (an offset field, smoothed along the outline by ENDS_TAPER_MM), the sides and the instep stay.
        off = np.asarray(edge_offset_px, float)
        hull0 = VisualHull(cams, sils)
        res0 = measure_direct(cams, None, contours, medial_sign, params, hull=hull0)
        classes = eb.end_classes_of_contours(cams, hull0, res0, contours, medial_sign)
        ppm = eb.px_per_mm_views(cams)
        fields, moved, counts = [], [], []
        for j, (uv, s, ids) in enumerate(zip(contours, sils, classes)):
            uv = np.asarray(uv, float)
            end = eb.end_flags(ids)
            field = eb.end_offset_field(s.shape, uv, end, off[j], eb.ENDS_TAPER_MM * ppm[j])
            fields.append(field)
            moved.append(uv - eb.sample_field(field, uv)[:, None] * s.outward_normals(uv) if len(uv) else uv)
            counts.append(dict(points=int(len(uv)), end_points=int(end.sum()), no_chord=int((ids == 0).sum())))
            if not end.any():
                ends_flags.append(f'edge_ends_view_uncorrected:{roles[j]}')
        contours = moved
        sils = [s.eroded(f) for s, f in zip(sils, fields)]
        ends_info = dict(taper_mm=eb.ENDS_TAPER_MM, first_pass=dict(FL=float(res0['FL']), FW=float(res0['FW'])), views=dict(zip(roles, counts)))
    hull = VisualHull(cams, sils)
    res = measure_direct(cams, None, contours, medial_sign, params, hull=hull)
    cfg = mc_cfg or McConfig(n=n_mc, seed=seed, sigma_px=params.sigma_px)
    mc = summarize(monte_carlo(cams, hull, contours, medial_sign, res, params, cfg, board=board))
    mc_parts = {}
    if components:
        for part in COMPONENT_PARTS:
            mc_parts[part] = summarize(monte_carlo(cams, hull, contours, medial_sign, res, params, replace(cfg, seed=cfg.seed + 101), board=board, parts=(part,)))
    flags = list(res['qc']['flags']) + ends_flags
    mask_flags, view_unsupported = mask_check(cams, hull, params.box)         # silhouettes that contradict each other: the whole result is not to be used
    flags += mask_flags
    if mc['n_failed'] > 0.1 * mc['n']:
        flags.append('mc_draws_failed')
    rec = dict(estimate=res, mc=mc, mc_parts=mc_parts, geom=geometry_features(cams, res, roles))
    under = underconstrained(res)
    flags += under['FL'] + [f for f in under['FW'] if f not in under['FL']]
    if calibration is None:
        flags.append('uncalibrated')
        out = {}
        for q in ('FL', 'FW'):
            sd = mc[q]['sd']
            out[q] = dict(estimate=res[q], sigma=sd, lower=mc[q]['q025'], upper=min(mc[q]['q975'], res[q + '_upper']), sigma_mc=sd,
                          hull_upper=res[q + '_upper'], flags=under[q], bounds_only=bool(under[q]))
            if mc_parts:
                comp = sigma_components(rec, None, q, res[q], cfg.block_scale_rel)
                out[q].update(components=comp, sigma_shared=comp['shared']['rss'], sigma_nonshared=comp['nonshared']['rss'],
                              sigma_all_components=float(np.hypot(comp['shared']['rss'], comp['nonshared']['rss'])))
    else:
        out = finalize(rec, calibration)
    lm = res['landmarks']
    ec = edge_contact_endpoints(lm, res['qc']['flags'], res.get('hull_apex'))         # diagnostic flag, no sigma: an endpoint on the contact shadow (z <= 4 mm) is not at the outline of the foot (sphere centre height; hull end point when the radius is at its bound)
    for q in ('FL', 'FW'):
        if ec[q]:
            flags.append(f'edge_contact_endpoint:{q}')

    def quantity(q, extra):
        o = out[q]
        d = dict(estimate=o['estimate'], raw_estimate=res[q], sigma=o['sigma'], lower=o['lower'], upper=o['upper'], hull_upper=o['hull_upper'], sigma_mc=o['sigma_mc'],
                 bounds_only=o['bounds_only'], flags=o['flags'], **extra)
        if 'components' in o:
            d['sigma_components'] = o['components']
            d['sigma_shared'] = o['sigma_shared']
            d['sigma_nonshared'] = o['sigma_nonshared']
            d['sigma_all_components'] = o['sigma_all_components']
        return d

    block = None
    if heights:
        from direct_measure.height_output import height_block, hw_block
        block = height_block(cams, hull, contours, medial_sign, res, params, replace(cfg, n=height_mc), board, e3=e3, n_part=height_mc_part, components=components)
        block['heel_width'] = hw_block(cams, hull, contours, medial_sign, res, params, replace(cfg, n=height_mc), board, n_part=height_mc_part, components=components)
        flags += [f for f in block['flags'] + block['heel_width']['flags'] if f not in flags]
    out_dict = dict(
        FL=quantity('FL', dict(method='heel/toe tangent-sphere fit; visual hull for the apexes')),
        FW=quantity('FW', dict(height_of_extremes=res['heights_of_extremes'], method='visual hull extents at the prior heights of the widest points')),
        landmarks3d={k: v for k, v in lm.items()},
        axis=res['axis'],
        heel_model=dict(type='sphere', radius=res['heel_rho'], rays_used_per_view=res['heel_rays'], rms_tangency_mm=res['heel_rms_mm'], **({'centre_height_fixed_mm': res['heel_z_fixed_mm']} if 'heel_z_fixed_mm' in res else {})),
        toe_model=dict(type='sphere', radius=res['toe_rho'], rays_used_per_view=res['toe_rays'], rms_tangency_mm=res['toe_rms_mm']),
        edge_contact=ec,
        qc=dict(flags=flags, views_supporting=res['views_supporting'], view_unsupported=dict(zip(roles, view_unsupported))),
        mc=dict(n_samples=mc['n'], n_failed=mc['n_failed'], seed=seed, raw=dict(FL=mc['FL'], FW=mc['FW']),
                parts={k: dict(FL=v['FL'], FW=v['FW'], n_failed=v['n_failed']) for k, v in mc_parts.items()}),
        sigma_split=dict(shared=['focal', 'pose', 'plane', 'block_scale'], nonshared=['contour', 'mask', 'model'],
                         note='shared: the same calibration moves B4 and the fit alike (cancels in their difference); non-shared: only B4 has it. '
                              'sigma = sqrt(shared^2 + nonshared^2); the interval uses sigma_calibrated = hypot(model, mc[camera+contour+mask]) as calibrated on the G tier',
                         plane_sigma_mm=cfg.plane_sigma_mm, block_scale_rel=cfg.block_scale_rel, f_rel_sigma=cfg.f_rel_sigma),
        interval=dict(level=0.95, kind='estimate +- k95 * sigma_calibrated, upper clipped by the hull bound; lower is statistical, not a proof; '
                                       'a bounds_only quantity has no valid point estimate (use [0, hull_upper] only)', calibrated=calibration is not None),
        spec='B4-v2')
    if 'end_model' in res:
        out_dict['end_model'] = res['end_model']
    if sd_mode != 'legacy':                                              # a legacy record stays byte-identical to the records of v1
        out_dict['sd_mode'] = sd_mode
    if edge_offset_px is not None:
        out_dict['edge_bias'] = dict(offset_px=[float(x) for x in edge_offset_px], mask_sigma_px=None if cfg.mask_sigma_px is None else np.atleast_1d(np.asarray(cfg.mask_sigma_px, float)).tolist())
        if edge_mode != 'scalar':
            out_dict['edge_bias'].update(mode=edge_mode, ends=ends_info)
    if block is not None:
        out_dict.update(heights=block['heights'], heel_width=block['heel_width'], sections=block['sections'], planes=block['planes'], height_mc=block['mc'], height_note=block['note'])
    return out_dict


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--cameras', required=True)
    ap.add_argument('--views', nargs='+', default=['top', 'medial', 'lateral'])
    ap.add_argument('--masks', nargs='+', required=True)
    ap.add_argument('--contours', nargs='*', default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--footedness', choices=['left', 'right'])
    g.add_argument('--medial-sign', type=int, choices=[-1, 1])
    ap.add_argument('--calibration', default=None)
    ap.add_argument('--board-corners', default=None, help='corners.json style file: {view: [{world, detected}, ...]} for the camera draws')
    ap.add_argument('--mc', type=int, default=100)
    ap.add_argument('--no-components', action='store_true', help='skip the one-source-at-a-time Monte Carlo (no shared / non-shared split)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--heights', action='store_true', help='also measure IH / BH / H_D / H_IGGB and the section widths (B4高度测量规格; adds a few minutes of Monte Carlo)')
    ap.add_argument('--height-e3', default=None, help='height_e3.json (default: direct_measure/height_e3.json when it exists)')
    ap.add_argument('--edge-bias', default=None, help='edge_bias_applied/1 file (direct_measure.edge_bias.edge_bias_record): the scalar edge bias b is taken off the masks and the mask-threshold draw is N(0, sigma_edge)')
    ap.add_argument('--edge-bias-mode', choices=list(eb.EDGE_MODES), default='scalar', help="'scalar': b on the whole outline; 'ends': b_end of the file, at the heel and toe classes only (v2 candidate)")
    ap.add_argument('--sd-mode', choices=['legacy', 'remap'], default='legacy', help="signed distance of the silhouettes: 'legacy' (what v1 was made with; a shift or margin of k px moves the boundary by about k - 0.4 px) or 'remap' (v2: by k px, see direct_measure.hull)")
    ap.add_argument('--end-mode', choices=['sphere', 'spec', 'band'], default='sphere', help="end points of FL: 'sphere' (tangent spheres), 'spec' (the specification's rules on the visual hull) or 'band' (fixed height band on the hull); spec and band are candidates that did not meet the adoption condition")
    ap.add_argument('--out', required=True)
    ap.add_argument('--heel-z-fix', type=float, default=None, help='v2 candidate: hold the height of the heel sphere centre at this value (mm above the floor) instead of fitting it')
    ap.add_argument('--heel-z-frac', type=float, default=None, help='v2 candidate: hold the height of the heel sphere centre at this fraction of the hull length (alternative to --heel-z-fix)')
    a = ap.parse_args()
    cj = json.load(open(a.cameras))
    cams = [Camera.from_dict(cj[v]) for v in a.views]
    masks = [cv2.imread(m, cv2.IMREAD_GRAYSCALE) for m in a.masks]
    if a.contours:
        contours = [np.load(c) for c in a.contours]
    else:
        contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
    ms = a.medial_sign if a.medial_sign else (1 if a.footedness == 'right' else -1)
    board = None
    if a.board_corners:
        cc = json.load(open(a.board_corners))
        board = [np.array([c['world'] for c in cc[v] if c.get('detected', True)], float) for v in a.views]
    cal = Calibration.from_json(a.calibration) if a.calibration else None
    e3 = None
    if a.heights:
        from direct_measure.height_e3 import load_e3
        e3 = json.load(open(a.height_e3)) if a.height_e3 else load_e3()
    mc_cfg = offsets = None
    if a.edge_bias:
        from direct_measure.edge_bias import edge_offset_px, load_edge_bias
        offsets, msig = edge_offset_px(cams, load_edge_bias(a.edge_bias), a.edge_bias_mode)
        mc_cfg = McConfig(n=a.mc, seed=a.seed, sigma_px=Params().sigma_px, mask_sigma_px=msig)
    out = run(cams, masks, contours, ms, a.views, cal, a.mc, a.seed, board, mc_cfg=mc_cfg, components=not a.no_components, heights=a.heights, e3=e3, edge_offset_px=offsets, edge_mode=a.edge_bias_mode, sd_mode=a.sd_mode, params=Params(end_mode=a.end_mode, heel_z_fix=a.heel_z_fix, heel_z_frac=a.heel_z_frac))
    json.dump(out, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ('FL', 'FW', 'qc')}, indent=1, default=float))


if __name__ == '__main__':
    main()
