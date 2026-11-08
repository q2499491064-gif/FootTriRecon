"""Calibration of the raw direct measurement on a training split: bias correction, model-error scale and interval factor.

The raw estimate has a systematic part (a heel sphere is flatter at the back than a heel; the hull at prior heights overestimates the
width) and an error that the Monte-Carlo spread does not contain (the Monte Carlo only covers camera, contour and mask-threshold
noise; the subject-specific shape misfit is a model error). So the reported spread is
    sigma_total = sqrt(sigma_model^2 + sigma_mc^2),
sigma_model learned from the residuals of the corrected estimate on the training scans, optionally scaled per sample by
exp(coef . features) where the features describe how well the camera geometry and the fit constrain the quantity, and the
interval is estimate +- k * sigma_total, with k set on a separate calibration split (split-conformal: the 95 % quantile of
|error| / sigma_total).
"""
import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Calibration:
    # correction: estimate_corrected = raw - (intercept + sum_j coef_j * feature_j)
    fl_features: list = field(default_factory=list)
    fl_coef: list = field(default_factory=lambda: [0.0])          # intercept first
    fw_features: list = field(default_factory=list)
    fw_coef: list = field(default_factory=lambda: [0.0])
    sigma_model: dict = field(default_factory=lambda: dict(FL=1.0, FW=1.0))       # constant part (or kappa of the scale model)
    scale_features: dict = field(default_factory=lambda: dict(FL=[], FW=[]))      # sigma_model_i = sigma_model * exp(coef . features_i)
    scale_coef: dict = field(default_factory=lambda: dict(FL=[], FW=[]))
    k95: dict = field(default_factory=lambda: dict(FL=2.0, FW=2.0))
    priors: dict = field(default_factory=dict)                     # m1_height, m5_height (mean, sd) from the training scans
    meta: dict = field(default_factory=dict)

    def to_json(self, path):
        json.dump(asdict(self), open(path, 'w'), indent=1, default=float)

    @staticmethod
    def from_json(path):
        return Calibration(**json.load(open(path)))


FW_SLACK_MAX = 12.0     # mm: hull bracket of the width wider than this = the silhouettes do not constrain the width (about the 98th percentile of the train slack)


def underconstrained(est, fw_slack_max=FW_SLACK_MAX):
    """Quantity-level flags of a raw estimate (spec section 7: such a quantity is used as bounds only, not as a point estimate).

    heel_underconstrained : the heel sphere ran into its radius bound or the heel -> toe axis flipped between the two passes
    toe_underconstrained  : the toe sphere ran into its radius bound
    fw_underconstrained   : the axis is unstable or the hull bracket of the width is wider than ``fw_slack_max``
    """
    f = set(est['qc']['flags'])
    fl, fw = [], []
    if f & {'axis_unstable', 'heel_radius_at_bound'}:
        fl.append('heel_underconstrained')
    if 'toe_radius_at_bound' in f:
        fl.append('toe_underconstrained')
    if 'axis_unstable' in f or (np.isfinite(est['FW_upper']) and est['FW_upper'] - est['FW'] > fw_slack_max):
        fw.append('fw_underconstrained')
    return dict(FL=fl, FW=fw)


def geometry_features(cams, res, roles):
    """Azimuth (relative to the estimated heel -> toe axis: 0 = on the toe side, +-180 = on the heel side), elevation and distance of
    every camera as seen from the middle of the estimated foot, keyed by the role of the view (top, medial, lateral)."""
    ax = np.array(res['axis'])
    mid = 0.5 * (np.array(res['pternion']) + np.array(res['acropodion']))
    feat = {}
    for role, c in zip(roles, cams):
        dv = c.centre - mid
        hz = np.linalg.norm(dv[:2])
        feat[role] = dict(az=float(np.degrees(np.arctan2(dv[0] * ax[1] - dv[1] * ax[0], dv[:2] @ ax))),
                          el=float(np.degrees(np.arctan2(dv[2], hz))), dist=float(np.linalg.norm(dv)))
    return feat


def feature_value(name, rec):
    """Features available at run time (from the estimate and the cameras, never from the truth)."""
    g = rec['geom']
    e = rec['estimate']
    if name == 'abs_az_medial':
        return abs(g['medial']['az']) / 90.0
    if name == 'abs_az_lateral':
        return abs(g['lateral']['az']) / 90.0
    if name == 'el_top':
        return g['top']['el'] / 90.0
    if name == 'top_lat':                       # lateral tilt of the top camera: cos(elevation) * |sin(azimuth)|
        return float(np.cos(np.radians(g['top']['el'])) * abs(np.sin(np.radians(g['top']['az']))))
    if name == 'side_sep':                      # angular separation of the two side cameras' azimuths
        return abs((g['medial']['az'] - g['lateral']['az'] + 180.0) % 360.0 - 180.0) / 180.0
    if name == 'radius_dev':                    # heel / toe sphere radii away from their usual fractions of the length
        return abs(e['heel_rho'] / e['FL'] - 0.138) / 0.02 + abs(e['toe_rho'] / e['FL'] - 0.057) / 0.02
    if name == 'fw_slack':
        return (e['FW_upper'] - e['FW']) / 5.0
    if name == 'fl_slack':
        return (e['FL_upper'] - e['FL']) / 5.0
    raise KeyError(name)


def design(features, recs):
    return np.array([[1.0] + [feature_value(f, r) for f in features] for r in recs])


def fit_correction(features, recs, err, ridge=1e-3):
    """Least-squares coefficients (intercept first) of err ~ features; the intercept is not penalised."""
    A = design(features, recs)
    pen = ridge * np.eye(A.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + pen * len(err), A.T @ err)


def correction(cal, kind, rec):
    feats, coef = (cal.fl_features, cal.fl_coef) if kind == 'FL' else (cal.fw_features, cal.fw_coef)
    return float(design(feats, [rec])[0] @ np.asarray(coef))


def model_sigma(cal, kind, rec):
    """Model-error scale of one record: sigma_model * exp(coef . features) (constant when the scale model has no features)."""
    feats, coef = cal.scale_features.get(kind, []), cal.scale_coef.get(kind, [])
    if not feats:
        return cal.sigma_model[kind]
    x = np.array([feature_value(f, rec) for f in feats])
    return float(cal.sigma_model[kind] * np.exp(np.dot(coef, x)))


SHARED_PARTS = ('focal', 'pose', 'plane')                 # same calibration in B4 and in the fit: the error moves both and cancels in their difference
NONSHARED_PARTS = ('contour', 'mask')                      # silhouette evidence: only B4 has it


def _rss(d):
    v = np.array([x for x in d.values() if np.isfinite(x)], float)
    return float(np.sqrt((v ** 2).sum())) if len(v) else float('nan')


def sigma_components(rec, cal, kind, estimate, block_scale_rel=0.001):
    """Standard-deviation components of one quantity, split for plan A into shared (calibration: focal length, board pose, paper height,
    board scale) and non-shared (contour location, mask threshold, model error of the end-sphere / widest-point reading).

    The Monte-Carlo parts come from `rec['mc_parts']` (one source of noise at a time); the model term is the calibrated model-error scale
    of the record (NaN without a calibration, then the widest-point height spread takes its place for the width). The block scale is
    analytic: the size scales with the relative error of the printed board.
    """
    mp = rec.get('mc_parts') or {}
    sd = lambda part: float(mp[part][kind]['sd']) if part in mp and np.isfinite(mp[part][kind]['sd']) else float('nan')      # noqa: E731
    shared = dict(focal=sd('focal'), pose=sd('pose'), plane=sd('plane'), block_scale=float(abs(estimate) * block_scale_rel))
    nonshared = dict(contour=sd('contour'), mask=sd('mask'), model=model_sigma(cal, kind, rec) if cal is not None else float('nan'))
    if cal is None:
        nonshared['height'] = sd('height')
    return dict(shared=dict(shared, rss=_rss(shared)), nonshared=dict(nonshared, rss=_rss(nonshared)),
                height_sensitivity=sd('height'))


def finalize(rec, cal):
    """Calibrated result for one record of b4_eval_g (estimate, sigma, interval, hull upper bound) per quantity."""
    out = {}
    for kind in ('FL', 'FW'):
        est = rec['estimate'][kind] - correction(cal, kind, rec)
        s_mc = rec['mc'][kind]['sd']
        s_mc = 0.0 if not np.isfinite(s_mc) else s_mc
        sig = float(np.hypot(model_sigma(cal, kind, rec), s_mc))
        hull_up = rec['estimate'][kind + '_upper']
        up = est + cal.k95[kind] * sig
        flags = underconstrained(rec['estimate'])[kind]
        out[kind] = dict(estimate=est, sigma=sig, lower=est - cal.k95[kind] * sig, upper=min(up, hull_up) if np.isfinite(hull_up) else up,
                         sigma_mc=s_mc, hull_upper=hull_up, flags=flags, bounds_only=bool(flags))
        if rec.get('mc_parts'):
            comp = sigma_components(rec, cal, kind, est)
            out[kind]['components'] = comp
            out[kind]['sigma_shared'] = comp['shared']['rss']
            out[kind]['sigma_nonshared'] = comp['nonshared']['rss']
            out[kind]['sigma_all_components'] = float(np.hypot(comp['shared']['rss'], comp['nonshared']['rss']))
    return out
