"""View-level quality check of the silhouettes: does every mask agree with the other views?

A pixel of a mask that shows the foot (or the leg) looks at a real object point, and that point is inside the silhouettes of all the
other views. So for every pixel of the silhouette of view v (a few pixels inside its boundary) there must be a point on its ray,
inside the working volume, that lies inside the silhouettes of the other views. The share of silhouette pixels without such a point is
`unsupported`: close to 0 for consistent masks (pixel and boundary effects only), large when a mask claims a region that the other views
rule out, or when another view's mask has lost the foot. No ground truth is used. Pixels whose ray misses the working volume do not count; points
that lie outside the image of another view are not a contradiction (the foot may be cut by the frame there).
"""
import numpy as np

# flag threshold: far above what consistent masks give (G tier and silhouettes rendered from the scans, see reports/B4_测量直出.md); not tuned on the masks it is applied to
UNSUPPORTED_MAX = 0.25


def _ray_box(o, d, lo, hi):
    """Parameter interval [t0, t1] of the rays o + t d inside the box [lo, hi] (slab method); t0 > t1 when the ray misses it."""
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (lo - o) / d
        b = (hi - o) / d
    t0 = np.nanmax(np.minimum(a, b), axis=1)
    t1 = np.nanmin(np.maximum(a, b), axis=1)
    return np.maximum(t0, 1.0), t1


def _unsupported(cams, hull, box, v, others, zmax, stride, n_samples, inner_px, margin_px):
    """Share of the (inner) silhouette pixels of view v whose ray has no point inside the silhouettes of the views `others`."""
    lo = np.array([box[0][0], box[1][0], 0.0])
    hi = np.array([box[0][1], box[1][1], zmax])
    sil = hull.sil[v]
    sd = sil.distance_px()[::stride, ::stride]                  # pixels of boundary displacement ('legacy' mode: the stored map)
    ys, xs = np.nonzero(sd >= inner_px)
    uv = np.c_[xs * stride + sil.x0, ys * stride + sil.y0].astype(float)
    if len(uv) == 0:
        return float('nan')
    d = cams[v].rays(uv)
    o = cams[v].centre
    t0, t1 = _ray_box(o, d, lo, hi)
    hit = t1 > t0
    if not hit.any():
        return float('nan')
    d, t0, t1 = d[hit], t0[hit], t1[hit]
    s = np.linspace(0.0, 1.0, n_samples)
    t = t0[:, None] + (t1 - t0)[:, None] * s[None]
    X = (o[None, None] + t[..., None] * d[:, None]).reshape(-1, 3)
    ok = np.ones(len(X), bool)
    for w in others:
        uv_w, depth_w = cams[w].project(X)
        H, W = hull.sil[w].shape
        unseen = (uv_w[:, 0] < -0.5) | (uv_w[:, 1] < -0.5) | (uv_w[:, 0] > W - 0.5) | (uv_w[:, 1] > H - 0.5) | (depth_w <= 1.0)   # outside that image: unknown, not a contradiction
        ok &= unseen | (hull.signed(X, w) >= -margin_px)
    return float(1.0 - ok.reshape(len(d), n_samples).any(1).mean())


def view_support(cams, hull, box, zmax=400.0, stride=4, n_samples=300, inner_px=3.0, margin_px=1.0):
    """Unsupported share of the silhouette pixels of every view (list of floats; nan when no sampled pixel looks into the volume)."""
    n = len(cams)
    return [_unsupported(cams, hull, box, v, [w for w in range(n) if w != v], zmax, stride, n_samples, inner_px, margin_px) for v in range(n)]


def mask_check(cams, hull, box, threshold=UNSUPPORTED_MAX, **kw):
    """Consistency of the silhouettes. Returns (flags, unsupported shares). The flag `mask_anomaly` says that at least one view is above the
    threshold: the set of masks is inconsistent. The view with the largest share is not necessarily the broken one (when one mask has lost the foot
    the other two lose their support), so no view is named; the shares are in qc['view_unsupported']."""
    u = view_support(cams, hull, box, **kw)
    bad = any(np.isfinite(x) and x > threshold for x in u)
    return (['mask_anomaly'] if bad else []), u
