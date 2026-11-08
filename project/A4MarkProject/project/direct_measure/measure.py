"""B4 direct measurement of FL and FW from calibrated silhouettes (spec: literature/notes/测量直出分支规格.md).

Inputs: cameras, silhouette masks (foot + leg, any image resolution) and contour points per view (pixels, outer contour of the
union mask). No shape prior. The point estimate uses (1) the visual hull for the foot axis, the end apexes and the width
extents, (2) spheres tangent to the contour rays at the heel and at the longest toe (the rounded ends of FL),
(3) the hull evaluated at prior heights of the widest points (FW). The visual hull dilated by k * sigma_px gives the upper
bounds. Everything is mm in the world (paper) frame, z up.
"""
from dataclasses import dataclass, field

import numpy as np

from .hull import VisualHull, coarse_footprint, end_apex, extreme_along, width_extent
from .spec_ends import band_ends, spec_ends
from .tangent import build_rays, fit_end_sphere

# population priors of the heights of the extreme points above the floor (mm): mean, sd. Estimated on the eight training scans
# (0035-0042) of the G tier; a held-out evaluation must not use priors estimated with the evaluated scans.
DEFAULT_PRIORS = dict(m1_height=(12.63, 4.54), m5_height=(8.18, 2.74))


@dataclass
class Params:
    sigma_px: float = 0.7
    hull_margin_k: float = 2.0
    box: tuple = ((-40.0, 250.0), (-40.0, 340.0))      # search box of the hull on the paper (x, y) mm
    heel_z_init: float = 32.0
    toe_z_init: float = 30.0
    heel_rho0: float = 30.0
    toe_rho0: float = 10.0
    heel_ray_range: tuple = (12.0, 40.0)                 # rays used by the end spheres: distance from the initial centre (mm)
    toe_ray_range: tuple = (4.0, 18.0)
    heel_inlier_mm: float = 1.5                          # tangency residual accepted when the rays are re-selected
    toe_inlier_mm: float = 2.5
    heel_rho_frac: tuple = (0.11, 0.17)                  # radius bounds of the end spheres as fractions of the hull length (heel apex -> toe
    toe_rho_frac: tuple = (0.035, 0.10)                  # apex); the good fits of the training scans lie in 0.121-0.162 and 0.042-0.088
    axis_unstable_deg: float = 4.0                       # the axis of the last pass differs from the first pass by more: flag
    heel_cap_frac: float = 0.20                          # pternion candidates below this x FL (spec v2.5)
    toe_cap_frac: float = 0.40
    m1_window: tuple = (0.55, 0.95)
    m5_window: tuple = (0.50, 0.90)
    toe2_r: float = 0.44
    toe2_halfwidth: float = 0.05
    priors: dict = field(default_factory=lambda: dict(DEFAULT_PRIORS))
    axis_iterations: int = 2
    view_sigma_mm: tuple = None                          # per view: std of the camera position from the pose covariance (pose-only part); None = all well posed
    weight_rays_by_view_sigma: bool = False              # also add view_sigma_mm to the ray sigma of the end-sphere fits (G-tier experiment: no gain, worse for 3 mm); the default only widens the hull bound
    heel_z_fix: float = None                             # v2 candidate: height (mm above the floor) at which the heel sphere centre is held, instead of the fitted one; None = fitted (frozen reading)
    heel_z_frac: float = None                            # ... or as a fraction of the hull length (heel apex to toe apex); not together with heel_z_fix
    end_mode: str = 'sphere'                             # 'sphere': pternion / acropodion from the tangent spheres (centre height); 'spec' / 'band' (v2 candidates, not adopted): the specification's rules / a height band on the visual hull (spec_ends.py)


def _perp(axis):
    return np.array([-axis[1], axis[0]])


def front_in_window(hull, axis, t_window, h, margin_px=None, s_guess=None, s_half=40.0):
    """Frontmost hull point at heights h-3..h+3 within the lateral coordinate window t_window. Returns (s, t, z) or None."""
    if not np.all(np.isfinite(t_window)) or t_window[1] < t_window[0]:
        return None
    ts = np.arange(t_window[0], t_window[1] + 1e-9, 0.5)
    zs = np.arange(max(h - 3.0, 0.0), h + 3.01, 1.0)
    return extreme_along(hull, axis, np.zeros(3), ts, zs, s_guess - s_half, s_guess + s_half, 0.25, +1, margin_px)


def _upper_bounds(hull, axis, pternion, acropodion, fl, medial_sign, p, heel_guess, toe_guess):
    """Hull dilated by k sigma_px: rearmost / frontmost point below the caps (FL) and widest cross-section band (FW)."""
    mg = p.hull_margin_k * p.sigma_px
    if p.view_sigma_mm is not None:             # a view with an uncertain pose dilates its silhouette by the pose error seen in its pixels
        mid = 0.5 * (heel_guess + toe_guess)
        mg = mg + np.array([s * c.f / np.linalg.norm(mid - c.centre) for s, c in zip(p.view_sigma_mm, hull.cams)])
    h_rear = end_apex(hull, axis, -1, None, p.heel_cap_frac * fl, mg, guess=heel_guess, reach=16.0)
    h_front = end_apex(hull, axis, +1, None, p.toe_cap_frac * fl, mg, guess=toe_guess, reach=16.0)
    fl_up = float((h_front - h_rear)[:2] @ axis)
    hs = np.arange(0.0, p.toe_cap_frac * fl + 1e-9, 4.0)
    s0 = float(pternion[:2] @ axis)
    pp = _perp(axis)
    tg = float(acropodion[:2] @ pp)
    up1 = [width_extent(hull, axis, (s0 + p.m1_window[0] * fl, s0 + p.m1_window[1] * fl), h, +1, medial_sign,
                        tg + medial_sign * 40.0, mg)[0] for h in hs]
    up5 = [width_extent(hull, axis, (s0 + p.m5_window[0] * fl, s0 + p.m5_window[1] * fl), h, -1, medial_sign,
                        tg - medial_sign * 40.0, mg)[0] for h in hs]
    fw_up = float(np.nanmax(up1) - np.nanmin(up5)) if np.isfinite(up1).any() and np.isfinite(up5).any() else np.nan
    return fl_up, fw_up


def measure_direct(cams, masks, contours, medial_sign, params=None, hull=None, init=None, bounds=True):
    """Point estimate of FL and FW (and upper bounds) from the silhouettes and contour rays.

    `hull` may be passed (a VisualHull, e.g. with per-view margins or other cameras); `init` (the `init` entry of an earlier result
    on the same scene: the axis and the end apexes of the first pass) skips the coarse footprint search, which a Monte-Carlo draw does
    not need; with unperturbed inputs it reproduces the earlier result exactly."""
    p = params or Params()
    cams = list(cams)
    hull = hull or VisualHull(cams, masks)
    O, D, view = build_rays(cams, contours)
    qc = dict(flags=[])
    if init is None:
        fp = coarse_footprint(hull, p.box)
        P, axis, qc['oriented_by'] = fp['points'], fp['axis'].copy(), fp['oriented_by']
        heel_g = toe_g = None
    else:
        P, axis = None, np.asarray(init['axis'], float).copy()
        heel_g, toe_g = np.asarray(init['heel_apex'], float), np.asarray(init['toe_apex'], float)
    m1h, m5h = p.priors['m1_height'][0], p.priors['m5_height'][0]
    if p.heel_z_fix is not None and p.heel_z_frac is not None:
        raise ValueError('heel_z_fix and heel_z_frac are alternatives: give one of them')
    state, heel_z_used = {}, None
    for it in range(p.axis_iterations):
        heel_apex = end_apex(hull, axis, -1, P, p.heel_z_init, 0.0, guess=heel_g)
        toe_apex = end_apex(hull, axis, +1, P, p.toe_z_init, 0.0, guess=toe_g)
        heel_g, toe_g = heel_apex, toe_apex
        if it == 0:
            init0 = dict(axis=axis.tolist(), heel_apex=heel_apex.tolist(), toe_apex=toe_apex.tolist())
        L_hull = max(float((toe_apex - heel_apex)[:2] @ axis), 150.0)
        heel_z = heel_z_used = p.heel_z_fix if p.heel_z_frac is None else p.heel_z_frac * L_hull
        hb = (p.heel_rho_frac[0] * L_hull, p.heel_rho_frac[1] * L_hull)
        tb = (p.toe_rho_frac[0] * L_hull, p.toe_rho_frac[1] * L_hull)
        heel = fit_end_sphere(O, D, view, cams, heel_apex, axis, -1, p.heel_rho0, *p.heel_ray_range, p.sigma_px, 1.0,
                              inlier_mm=p.heel_inlier_mm, bounds=hb, view_sigma_mm=p.view_sigma_mm if p.weight_rays_by_view_sigma else None, z_fix=heel_z)
        toe = fit_end_sphere(O, D, view, cams, toe_apex, axis, +1, p.toe_rho0, *p.toe_ray_range, p.sigma_px, 0.5,
                             inlier_mm=p.toe_inlier_mm, bounds=tb, view_sigma_mm=p.view_sigma_mm if p.weight_rays_by_view_sigma else None)
        if not heel['ok']:
            qc['flags'].append('heel_fit_failed')
            heel = dict(heel, c=heel_apex + p.heel_rho0 * np.array([axis[0], axis[1], 0.0]), rho=p.heel_rho0, s_end=float(heel_apex[:2] @ axis))
        if not toe['ok']:
            qc['flags'].append('toe_fit_failed')
            toe = dict(toe, c=toe_apex - p.toe_rho0 * np.array([axis[0], axis[1], 0.0]), rho=p.toe_rho0, s_end=float(toe_apex[:2] @ axis))
        s0 = heel['s_end']                            # pternion coordinate along the axis
        L0 = toe['s_end'] - s0
        pp = _perp(axis)
        t_guess = float(toe['c'][:2] @ pp)
        s1 = (s0 + p.m1_window[0] * L0, s0 + p.m1_window[1] * L0)
        s5 = (s0 + p.m5_window[0] * L0, s0 + p.m5_window[1] * L0)
        m1, s_m1 = width_extent(hull, axis, s1, m1h, +1, medial_sign, t_guess + medial_sign * 40.0, 0.0)
        m5, s_m5 = width_extent(hull, axis, s5, m5h, -1, medial_sign, t_guess - medial_sign * 40.0, 0.0)
        fw = m1 - m5
        # second toe by the anatomical window (spec 2.4): m in m1 - (r +- halfwidth) * FW, frontmost hull point
        m_lo, m_hi = m1 - (p.toe2_r + p.toe2_halfwidth) * fw, m1 - (p.toe2_r - p.toe2_halfwidth) * fw
        t_win = sorted((medial_sign * m_lo, medial_sign * m_hi))
        q2 = front_in_window(hull, axis, t_win, 8.0, 0.0, s_guess=toe['s_end'], s_half=25.0)
        state = dict(axis=axis.copy(), heel=heel, toe=toe, m1=m1, m5=m5, fw=fw, q2=q2, s_m1=s_m1, s_m5=s_m5)
        if q2 is None:
            qc['flags'].append('toe2_window_empty')
            break
        pternion_xy = heel['c'][:2] - heel['rho'] * axis
        v = np.array([q2[0] * axis[0] - q2[1] * axis[1], q2[0] * axis[1] + q2[1] * axis[0]]) - pternion_xy
        axis = v / np.linalg.norm(v)
    if not np.isfinite(state['fw']):
        qc['flags'].append('width_extent_failed')
    for nm, e, b in (('heel', state['heel'], hb), ('toe', state['toe'], tb)):
        if e['ok'] and (e['rho'] <= b[0] * 1.01 or e['rho'] >= b[1] * 0.99):
            qc['flags'].append(f'{nm}_radius_at_bound')
    if np.degrees(np.arccos(np.clip(np.dot(axis, init0['axis']), -1.0, 1.0))) > p.axis_unstable_deg:
        qc['flags'].append('axis_unstable')
    # final FL along the (heel -> second toe) axis
    pternion = np.array([*(state['heel']['c'][:2] - state['heel']['rho'] * axis), state['heel']['c'][2]])
    acropodion = np.array([*(state['toe']['c'][:2] + state['toe']['rho'] * axis), state['toe']['c'][2]])
    fl = float((acropodion - pternion)[:2] @ axis)
    end_model = None
    if p.end_mode not in ('sphere', 'spec', 'band'):
        raise ValueError(f"end_mode {p.end_mode!r}: expected 'sphere', 'spec' or 'band'")
    if p.end_mode in ('spec', 'band'):
        # v2 candidates (not adopted): the end points by the specification's rules on the hull; the spheres stay as the starting points and as a diagnostic
        sph_pt, sph_ac, fl_sph = pternion, acropodion, fl
        pternion, acropodion, info, end_flags = (spec_ends if p.end_mode == 'spec' else band_ends)(hull, axis, sph_pt, sph_ac, fl_sph)
        qc['flags'] += end_flags
        fl = float((acropodion - pternion)[:2] @ axis)
        end_model = dict(mode=p.end_mode, sphere=dict(pternion=sph_pt.tolist(), acropodion=sph_ac.tolist(), FL=fl_sph), **info)
    ax0 = state['axis']                                   # axis of the pass that produced the widths
    up = np.array([0.0, 0.0, 1.0])

    def point(s_, t_, z_):
        return (s_ * np.array([ax0[0], ax0[1], 0.0]) + t_ * np.array([-ax0[1], ax0[0], 0.0]) + z_ * up).tolist()
    q2 = state['q2']
    landmarks = dict(pternion=pternion.tolist(), acropodion=acropodion.tolist(),
                     toe2=None if q2 is None else point(*q2),
                     M1=None if not np.isfinite(state['m1']) else point(state['s_m1'], medial_sign * state['m1'], m1h),
                     M5=None if not np.isfinite(state['m5']) else point(state['s_m5'], medial_sign * state['m5'], m5h))
    support = {}
    for nm, e in (('heel', state['heel']), ('toe', state['toe'])):
        ok_views = [v for v, n in enumerate(e['rays_per_view']) if n >= 15]
        c_xy = e['c'][:2]
        az = [np.degrees(np.arctan2((cams[v].centre[:2] - c_xy)[1], (cams[v].centre[:2] - c_xy)[0])) for v in ok_views]
        spread = max([abs((a - b + 180) % 360 - 180) for a in az for b in az], default=0.0)
        support[nm] = dict(views=ok_views, max_azimuth_difference_deg=float(spread))
        if len(ok_views) < 2 or spread < 60.0:
            qc['flags'].append(f'{nm}_underconstrained')
    out = dict(FL=fl, FW=float(state['fw']), axis=axis.tolist(), pternion=pternion.tolist(), acropodion=acropodion.tolist(),
               M1_m=float(state['m1']), M5_m=float(state['m5']), heel_rho=state['heel']['rho'], toe_rho=state['toe']['rho'],
               heel_rays=state['heel']['rays_per_view'], toe_rays=state['toe']['rays_per_view'], qc=qc,
               heel_rms_mm=state['heel']['rms_mm'], toe_rms_mm=state['toe']['rms_mm'], heights_of_extremes=[m1h, m5h],
               landmarks=landmarks, views_supporting=support, init=init0,
               hull_apex=dict(heel=heel_apex.tolist(), toe=toe_apex.tolist()))        # rearmost / frontmost hull points of the last pass (3-D, mm): the end heights that do not depend on the sphere fit
    if end_model is not None:
        out['end_model'] = end_model
    if heel_z_used is not None:
        out['heel_z_fixed_mm'] = float(heel_z_used)
    if bounds:
        out['FL_upper'], out['FW_upper'] = _upper_bounds(hull, axis, pternion, acropodion, fl, medial_sign, p, heel_g, toe_g)
    return out
