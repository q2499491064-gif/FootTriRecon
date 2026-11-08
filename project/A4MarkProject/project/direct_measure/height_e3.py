"""E3: learned correction of the arc estimate E1 of `direct_measure.height` (B4高度测量规格 section 8: added when both E1 and E2 keep a bias above 1 mm).

    H_E3 = H_E1 + b + w . z(features)        (z: standardised with the mean / sd of the training set)

Features of a plane record of `measure_heights` (all from the silhouettes and the cameras, none from the scan):
  gap     hull - E1 height (mm): how much the arc took off the hull; a large gap with a poorly fitted roof is the main source of the E1 error
  bmin    the smaller of the two effective depression angles of the roof lines (deg; 0 when there is a single roof line)
  bmax    the larger one
  single  1 for `height_single_side` (one roof line only)
  steep   1 for `height_steep_view`
  el_hi   elevation of the higher of the cameras that form the roof (deg, seen from the middle of the foot at 30 mm)
  el_lo   elevation of the lower one
The weights are fitted per plane on the synthetic G tier (Foot3D Meshes, `scripts/b4_height_e3_fit.py`, leave-one-person-out for the residual sd) and kept in
`height_e3.json`; the Foot3D Multiview cases are the hold-out.
"""
import json
import os

import numpy as np

FEATURES = ('gap', 'bmin', 'bmax', 'single', 'steep', 'el_hi', 'el_lo')


def load_e3(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'height_e3.json')
    return json.load(open(path)) if os.path.exists(path) else None


def plane_features(rec, cam_feats):
    """Feature dict of one plane record (an entry of `measure_heights()['planes']`) and the list of camera features (`height.camera_features`, indexed by view)."""
    if not rec or not rec.get('E1') or 'H_hull' not in rec:
        return None
    e1 = rec['E1']
    betas = [b for b in (e1.get('beta_left'), e1.get('beta_right')) if b is not None and np.isfinite(b)]
    rv = rec.get('roof_views') or {}
    els = [cam_feats[v]['elevation_deg'] for v in {rv.get('left', -1), rv.get('right', -1)} if v is not None and 0 <= v < len(cam_feats)]
    if not els:
        els = [c['elevation_deg'] for c in cam_feats]
    flags = rec.get('flags', [])
    return dict(gap=float(rec['H_hull'] - e1['H']), bmin=float(min(betas)) if len(betas) == 2 else 0.0, bmax=float(max(betas)) if betas else 0.0,
                single=float('height_single_side' in flags), steep=float('height_steep_view' in flags), el_hi=float(max(els)), el_lo=float(min(els)))


def fit_ridge(X, y, lam=1.0):
    """Standardised ridge fit; returns dict(mu, sd, w, b)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = (X - mu) / sd
    b = float(y.mean())
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y - b))
    return dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), b=b)


def predict(model, feats):
    """Correction (mm) for a feature dict (or a list of them) with a model of `fit_ridge`."""
    one = isinstance(feats, dict)
    rows = [feats] if one else feats
    X = np.array([[f[k] for k in FEATURES] for f in rows], float)
    z = (X - np.asarray(model['mu'])) / np.asarray(model['sd'])
    out = model['b'] + z @ np.asarray(model['w'])
    return float(out[0]) if one else out


def apply_e3(rec, cam_feats, models, plane):
    """E3 height of a plane record, or None when E1 is missing or the plane has no model."""
    f = plane_features(rec, cam_feats)
    if f is None or not models or plane not in models:
        return None
    return float(rec['E1']['H'] + predict(models[plane]['model'], f))
