"""Height block of `direct_measurements.json` (B4高度测量规格 section 5): IH, BH, H_D, H_IGGB with estimate, sigma, upper bound, method and components,
the section widths, the plane landmarks and the quality flags.

estimate  the height of the chosen method per plane (`DEFAULT_METHODS`): E1 (arc), E2 (conic) or E3 (E1 + learned correction `height_e3.json`); the
          hull height (an upper bound, not an estimate) is never reported as the estimate.  `m_hat` repeats it under the name of the FL / FW entries.
sigma_total  sqrt(sd_mc^2 + sd_model^2): sd_mc = Monte-Carlo sd of the estimate under the input noise (components in `components`), sd_model = residual of
          the method on the synthetic G tier (leave one person out) for the uncertainty class of the record: 'regular', 'steep' (beta > 30 deg) or 'single'
          (one roof line only).  The classes are the flags the record carries, so the sigma follows the quality of the geometry.
sigma     the same in the layout of the FL / FW entries of `mvp_direct_measurements.json` (`shared`, `nonshared`, `*_rss`, `model_proxy`, `pose` = 0 because the
          pose is inside the non-shared parts of the Monte Carlo and the model term is inside `nonshared_rss`), so that `contract_export.b4_std` takes a height
          entry as it is once a fit is constrained by it.  The RSS of the parts differs a little from `sigma_total` (the parts are not independent).
upper     the hull of the masks dilated by hull_margin_k * sigma_px (E0): the conservative upper bound.
heel width  `hw_block`: HW is estimated by the population regression on the B4 FL (the direct reading of the hull is biased by the leg and only reported as a
          diagnostic), see the function.
"""
from dataclasses import replace

import json
import os

import numpy as np

from .heel_width import HeelParams, measure_heel_width
from .height import HeightParams, camera_features, measure_heights, monte_carlo_heights, summarize_draws
from .height_e3 import apply_e3, plane_features

NAMES = {'IG': 'IH', 'BG': 'BH', 'D': 'H_D', 'IG_GB': 'H_IGGB'}
PLANE_LABEL = {'IG': 'u0.50', 'BG': 'BG', 'D': 'u0.553', 'IG_GB': 'IG_GB'}
COMPONENTS = ('focal', 'pose', 'plane', 'contour', 'mask', 'edge', 'R', 'rho')
SHARED_COMPONENTS = ('plane',)
DEFAULT_METHODS = {'IG': 'E1', 'D': 'E1', 'BG': 'E3', 'IG_GB': 'E1'}


def uncertainty_class(feats):
    return 'single' if feats['single'] else ('steep' if feats['steep'] else 'regular')


def model_sd(e3, plane, method, cls):
    """Residual sd of the method against the scan on the G tier (leave one person out), 0 when unknown."""
    if not e3 or plane not in e3.get('planes', {}):
        return 0.0
    m = e3['planes'][plane]
    key = 'loso_by_class' if method == 'E3' else 'e1_by_class'
    c = m.get(key, {}).get(cls)
    if c is None:
        c = m.get(key, {}).get('regular')
    if c is None:
        return 0.0
    return float(np.hypot(c['sd'], c.get('bias', 0.0)))


def height_block(cams, hull, contours, medial_sign, res, params, cfg, board=None, e3=None, methods=None, hp=None, n_part=14, components=True, edge_max_mm=1.0,
                 edge_calibrated=False, hw=None):
    """The height part of direct_measurements.json.  `cfg` is the `McConfig` of the FL / FW Monte Carlo (n draws, sigma_px, f_rel_sigma, ...)."""
    hp = hp or HeightParams()
    methods = {**DEFAULT_METHODS, **(methods or {})}
    if e3 is None:
        methods = {k: ('E1' if v == 'E3' else v) for k, v in methods.items()}
    H = measure_heights(cams, hull, res, medial_sign, hp)
    Hup = measure_heights(cams, hull, res, medial_sign, hp, margin_px=params.hull_margin_k * params.sigma_px)
    feats = camera_features(cams, res)
    draws = monte_carlo_heights(cams, hull, contours, medial_sign, res, params, hp, cfg, board, parts=COMPONENTS, edge_max_mm=edge_max_mm, nominal_heights=H, step=0.5, hw=hw)
    mc = summarize_draws(draws)
    parts = {}
    if components:
        for part in COMPONENTS:
            n = cfg.n if part in ('R', 'rho') else n_part
            parts[part] = summarize_draws(monte_carlo_heights(cams, hull, contours, medial_sign, res, params, hp, replace(cfg, n=n, seed=cfg.seed + 101), board, parts=(part,),
                                                              edge_max_mm=edge_max_mm, nominal_heights=H, step=0.5, hw=hw))
    flags = list(H.get('flags', []))
    heights, sections = {}, {}
    for plane, rec in H['planes'].items():
        name = NAMES.get(plane)
        pf = plane_features(rec, feats)
        cls = uncertainty_class(pf) if pf else 'regular'
        rflags = list(rec['flags'])
        truncated = set(rec.get('truncated_views', []))
        roof = {v for v in (rec.get('roof_views') or {}).values() if v is not None and v >= 0}
        no_height = bool(roof) and roof <= truncated and len(roof) >= 2
        method = methods.get(plane, 'E1')
        est, key = np.nan, f'{plane}.E1'
        if rec.get('E1') and not no_height:
            if method == 'E3':
                est = apply_e3(rec, feats, e3['planes'], plane)
                est = rec['E1']['H'] if est is None else est
                if est == rec['E1']['H'] and pf is None:
                    method = 'E1'
            elif method == 'E2' and rec.get('E2') and 'H' in rec['E2']:
                est, key = rec['E2']['H'], f'{plane}.E2'
            else:
                est, method = rec['E1']['H'], 'E1'
        if name is not None and (plane != 'D' or True):
            sd_mc = mc.get(key, {}).get('sd', np.nan)
            sd_mod = model_sd(e3, plane, method, cls)
            comp = {p: parts[p].get(key, {}).get('sd', np.nan) for p in parts}
            shared = float(np.sqrt(sum(comp[p] ** 2 for p in SHARED_COMPONENTS if p in comp and np.isfinite(comp[p])))) if comp else np.nan
            nonshared = float(np.sqrt(sum(v ** 2 for p, v in comp.items() if p not in SHARED_COMPONENTS and np.isfinite(v)) + sd_mod ** 2)) if comp else np.nan
            e1 = rec.get('E1') or {}
            md = rec.get('medial_dir')
            bl, br = e1.get('beta_left'), e1.get('beta_right')
            if md is not None and bl is not None and br is not None:
                bmed, blat = (br, bl) if md > 0 else (bl, br)
            else:
                bmed = blat = None
            gone = no_height or not np.isfinite(est)
            sig = None
            if comp:
                sig = dict(shared=dict({p: comp[p] for p in SHARED_COMPONENTS if p in comp}, rss=shared),
                           nonshared=dict({p: v for p, v in comp.items() if p not in SHARED_COMPONENTS}, model=sd_mod, rss=nonshared), pose=0.0,
                           nonshared_rss=nonshared, nonshared_rss_with_pose=nonshared, nonshared_rss_with_model=nonshared, shared_rss=shared,
                           total_rss=float(np.hypot(nonshared, shared)), model_proxy=sd_mod)
            heights[name] = dict(
                estimate=None if gone else float(est), m_hat=None if gone else float(est), bounds_only=bool(gone), sigma=sig,
                sigma_total=None if gone else float(np.hypot(sd_mc, sd_mod)), sigma_mc=None if not np.isfinite(sd_mc) else float(sd_mc), sigma_model=float(sd_mod), upper=Hup['planes'][plane].get('H_hull'), hull=rec.get('H_hull'),
                lower=None if gone else float(est - 1.96 * np.hypot(sd_mc, sd_mod)), L=None if gone else float(est - 1.96 * np.hypot(sd_mc, sd_mod)), U=Hup['planes'][plane].get('H_hull'), method=method, plane=PLANE_LABEL[plane], uncertainty_class=cls,
                beta_deg=dict(medial=bmed, lateral=blat, left=bl, right=br), R_used=e1.get('R_used'), gap_mm=None if rec.get('H_hull') is None or not e1 else float(rec['H_hull'] - e1['H']),
                E1=e1.get('H'), E2=(rec.get('E2') or {}).get('H'), E3=apply_e3(rec, feats, e3['planes'], plane) if e3 else None,
                components=dict(comp, model=sd_mod, shared=shared, nonshared=nonshared) if comp else None, flags=rflags, tilt_deg=rec['tilt_deg'])
            if no_height:
                rflags.append('height_null_contour_truncated')
        if plane in ('IG', 'BG', 'IG_GB', 'D'):
            sections[plane] = dict(W=rec.get('W'), W_sigma=mc.get(f'{plane}.W', {}).get('sd'), W_hull=rec.get('W_hull'), H_hull=rec.get('H_hull'), P_hull=rec.get('P_hull'), h_w=rec.get('h_w'),
                                   l_medial=rec.get('l_medial'), l_lateral=rec.get('l_lateral'))
        flags += [f for f in rflags if f not in flags]
    if not edge_calibrated:
        flags.append('edge_bias_uncalibrated')
    planes = dict()
    if 'M1s' in H:
        planes['BG'] = dict(M1s=H['M1s'], M5s=H['M5s'], oblique_deg=H.get('oblique_deg'))
    if 'O' in H:
        planes['IG_GB'] = dict(O=H['O'], D=H['D'], tilt_deg=H.get('tilt_deg'))
    return dict(heights=heights, sections=sections, planes=planes, flags=flags, mc=dict(n=cfg.n, n_failed=mc.get('n_failed', 0), n_part=n_part),
                note='sigma = hypot(sigma_mc, sigma_model); the model term is the leave-one-person-out residual of the method on the synthetic G tier for the uncertainty class')


HW_REGRESSION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heel_width_regression.json')


def load_hw_regression(path=None):
    path = path or HW_REGRESSION_PATH
    return json.load(open(path)) if os.path.exists(path) else None


def hw_block(cams, hull, contours, medial_sign, res, params, cfg, board=None, hp=None, regression='default', hpar=None, n_part=14, components=True, edge_max_mm=1.0):
    """Heel width HW (specification v2.4: the width of the section at u = 0.16 FL over the points 1 mm <= z <= 25 mm) of `direct_measurements.json`.

    The hull of three views at the heel station is biased wide by the leg / ankle that the top and rear views see above the 25 mm cap (Foot3D Multiview, GT-rendered
    masks: +14.5 +- 5.8 mm; SAM masks fail outright in 2 of 13 cases), so the direct reading is only a diagnostic (`direct`) and the hull over the band is only an upper
    bound (`upper`, +20 mm loose).  The estimate is the population regression HW ~ a + b FL fitted on Foot3D Meshes pose A (`heel_width_regression.json`, leave one
    person out sd 3.9 mm) at the B4 FL, sigma = hypot(leave-one-person-out sd, mean error on the Foot3D hold-out): the width is not measured to the 1.1 mm the shoe
    cavity asks for with this protocol.  `sigma` carries the layout of the FL / FW entries (the regression residual is the model term; the Monte-Carlo spread
    of the direct reading is under `direct_components` and is not part of the sigma of the estimate).
    """
    hp = hp or HeightParams()
    hpar = hpar or HeelParams()
    reg = load_hw_regression() if regression == 'default' else regression
    H = measure_heel_width(cams, hull, res, medial_sign, hpar)
    Hup = measure_heel_width(cams, hull, res, medial_sign, hpar, margin_px=params.hull_margin_k * params.sigma_px)
    mc = summarize_draws(monte_carlo_heights(cams, hull, contours, medial_sign, res, params, hp, cfg, board, parts=COMPONENTS, edge_max_mm=edge_max_mm, step=0.5, hw=hpar,
                                             heights=False))
    comp = {}
    if components:
        for part in COMPONENTS:
            if part == 'R':
                continue
            n = cfg.n if part == 'rho' else n_part
            comp[part] = summarize_draws(monte_carlo_heights(cams, hull, contours, medial_sign, res, params, hp, replace(cfg, n=n, seed=cfg.seed + 101), board, parts=(part,),
                                                             edge_max_mm=edge_max_mm, step=0.5, hw=hpar, heights=False)).get('HW', {}).get('sd', np.nan)
    flags = [f for f in H.get('flags', [])]
    flags.append('hw_direct_leg_bias')
    est = sig = None
    reg_info = None
    if reg is not None and np.isfinite(res.get('FL', np.nan)):
        a, b = reg['coef'][0], reg['coef'][1]
        est = float(a + b * float(res['FL']))
        sd_model = float(reg['sd_loo'])
        bias = float(reg.get('holdout_bias_mm', 0.0))
        total = float(np.hypot(sd_model, bias))
        sig = dict(shared=dict(rss=0.0), nonshared=dict(model=sd_model, holdout_bias=abs(bias), rss=total), pose=0.0, nonshared_rss=total, nonshared_rss_with_pose=total,
                   nonshared_rss_with_model=total, shared_rss=0.0, total_rss=total, model_proxy=sd_model)
        reg_info = {k: reg[k] for k in ('model', 'coef', 'sd_loo', 'n', 'holdout', 'source') if k in reg}
        flags.append('hw_regression_estimate')
        if total > 1.11:                                           # sigma_req of the shoe cavity (C8)
            flags.append('hw_sigma_exceeds_task')
    else:
        flags.append('hw_no_regression')
    return dict(estimate=est, m_hat=est, bounds_only=est is None, sigma=sig, sigma_total=None if sig is None else sig['total_rss'], method='regression_FL' if est is not None else None,
                direct=None if not np.isfinite(H.get('HW', np.nan)) else float(H['HW']), direct_sigma_mc=mc.get('HW', {}).get('sd'),
                upper=None if not np.isfinite(Hup.get('HW_hull', np.nan)) else float(Hup['HW_hull']), hull=None if not np.isfinite(H.get('HW_hull', np.nan)) else float(H['HW_hull']),
                U=None if not np.isfinite(Hup.get('HW_hull', np.nan)) else float(Hup['HW_hull']), L=0.0, direct_components=comp or None, regression=reg_info, h_med=H.get('h_med'),
                h_lat=H.get('h_lat'), station_s=H.get('station_s'), flags=flags,
                note='estimate = population regression on the B4 FL; the direct hull reading (direct) is biased wide by the leg and is a diagnostic only')
