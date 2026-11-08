"""B4 extension: heel width HW (尺寸算法规格书 v2.4, 6.3: the width of the section at u = 0.16 FL over the points 1 mm <= z <= 25 mm; the 25 mm cap is a
definition constant that keeps the ankle out).

Same approach as FW: the foot axis and FL come from `measure_direct`; the visual hull is cut by the vertical plane across the axis at u = 0.16 (the slice
S of `direct_measure.height`, intersection of the shadows of the views) and its medial / lateral extremes are read at the prior heights of the widest
points (Foot3D Meshes, `heel_width_priors.json`: the extremes lie at about 22 mm, near the cap).  The hull over the whole band 1..25 mm is the upper bound.
Every view only bounds the heel through the tangent lines of its contour, so the width is the hull's, not a surface point's: a view that sees the ankle
above the cap on its tangent (top camera, tilt) widens the section, which is a bias the evaluation reports.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from .height import PlaneFrame, Slice, row_extent


def load_hw_priors(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heel_width_priors.json')
    if not os.path.exists(path):
        return dict(h_med=dict(mean=21.7, sd=1.4), h_lat=dict(mean=21.8, sd=1.5))
    d = json.load(open(path))
    return {k: dict(d[k]) for k in ('h_med', 'h_lat')}


@dataclass
class HeelParams:
    u: float = 0.16                        # station of the section (fraction of FL from the pternion)
    z_min: float = 1.0                     # section points below this height do not count (mm)
    z_max: float = 25.0                    # ... nor above this one (the definition constant)
    step: float = 0.25                     # grid step of the slice (mm)
    l_half: float = 70.0                   # half width of the slice grid (mm)
    refine_iter: int = 10                  # bisection steps of the row ends
    band_step: float = 1.0                 # rows of the band that gives the upper bound (mm)
    priors: dict = field(default_factory=load_hw_priors)


def draw_hw_priors(hp, rng):
    """One draw of the heights of the widest points (medial, lateral) from the Meshes priors, clipped to the band."""
    out = {}
    for k in ('h_med', 'h_lat'):
        pr = hp.priors[k]
        out[k] = float(np.clip(rng.normal(pr['mean'], pr['sd']), hp.z_min + 1.0, hp.z_max))
    return out


def measure_heel_width(cams, hull, res, medial_sign, hp=None, margin_px=0.0, overrides=None):
    """HW and its upper bound from the B4 result `res` (axis, pternion, FL) and the hull.

    Returns dict(HW, HW_hull, l_medial, l_lateral, h_med, h_lat, profile {z: width of the hull row}, flags). `margin_px`: dilation of the masks (a scalar or
    one per view); `overrides`: dict(h_med, h_lat) (the draws of the priors of a Monte-Carlo run)."""
    hp = hp or HeelParams()
    ax = np.asarray(res['axis'], float)
    a3 = np.array([ax[0], ax[1], 0.0])
    perp = np.array([-ax[1], ax[0]])
    pt = np.asarray(res['pternion'], float)
    s0 = float(pt[:2] @ ax)
    l_ax = float(pt[:2] @ perp)
    fr = PlaneFrame(a3 * (s0 + hp.u * float(res['FL'])), a3)
    sl = Slice(hull, fr, l_ax, hp.z_max + 6.0, margin_px, hp.step, hp.l_half)
    out = dict(HW=np.nan, HW_hull=np.nan, flags=[], station_s=s0 + hp.u * float(res['FL']))
    if sl.empty:
        out['flags'].append('hw_section_empty')
        return out
    mdir = 1 if medial_sign > 0 else -1                     # medial side = +l for medial_sign > 0 (l along perp)
    ov = overrides or {}
    h_med = float(np.clip(ov.get('h_med', hp.priors['h_med']['mean']), hp.z_min, hp.z_max))
    h_lat = float(np.clip(ov.get('h_lat', hp.priors['h_lat']['mean']), hp.z_min, hp.z_max))
    lo_m, hi_m = row_extent(sl, h_med, l_ax, hp.refine_iter)
    lo_l, hi_l = row_extent(sl, h_lat, l_ax, hp.refine_iter)
    l_med = hi_m if mdir > 0 else lo_m
    l_lat = lo_l if mdir > 0 else hi_l
    zs = np.arange(hp.z_min, hp.z_max + 1e-9, hp.band_step)
    rows = [row_extent(sl, float(z), l_ax, hp.refine_iter) for z in zs]
    lo = np.array([r[0] for r in rows])
    hi = np.array([r[1] for r in rows])
    ok = np.isfinite(lo) & np.isfinite(hi)
    out.update(l_medial=float(l_med), l_lateral=float(l_lat), h_med=h_med, h_lat=h_lat,
               profile={float(z): float(h - l) for z, l, h in zip(zs, lo, hi) if np.isfinite(l) and np.isfinite(h)})
    if np.isfinite(l_med) and np.isfinite(l_lat):
        out['HW'] = float(abs(l_med - l_lat))
    else:
        out['flags'].append('hw_row_empty')
    if ok.any():
        out['HW_hull'] = float(hi[ok].max() - lo[ok].min())
    reach = [z for z, r in zip(zs, rows) if np.isfinite(r[0]) and np.isfinite(r[1]) and (r[1] - r[0]) < 2.0]
    if not ok.any() or (ok.sum() < 0.8 * len(zs)):
        out['flags'].append('hw_band_incomplete')
    return out
