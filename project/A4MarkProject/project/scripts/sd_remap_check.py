"""How far does a shift of the signed distance of a silhouette move its boundary?  The table behind `Silhouette(sd_mode='remap')`, its check, and a sub-pixel reference.

    python scripts/sd_remap_check.py table [--out table.json]      regenerate REMAP_T / REMAP_F of direct_measure/hull.py from synthetic discs and rectangles
    python scripts/sd_remap_check.py check [--out check.json]      boundary displacement against the nominal shift, 'legacy' and 'remap', on discs, rectangles and ellipses the table was not made from
    python scripts/sd_remap_check.py masks MASKS.zip [--shifts 0.5 1 2 3] [--out ...]    remap against the sub-pixel reference `exact_signed_distance` on binary masks (`<name>.png` in a zip, 0 / 255); a check, nothing is fitted to them

The displacement is measured as an area: the share of the image where the signed distance of the silhouette (`Silhouette.signed_distance`, the call the hull makes; sampled on a grid 4 times finer than the pixels) is
>= -m, against the analytic area of the shape with its boundary moved outward by m (disc: pi (R + m)^2; convex polygon / smooth convex curve: A + P m + corner term).  The base area of the rasterised mask
is taken from the same formula, so the quantisation of the mask itself drops out.  A displacement measured on the area is an average over the boundary: the local one differs by the orientation of the pixel
staircase (a few hundredths of a pixel), which the area cannot see.
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from direct_measure.hull import REMAP_F, REMAP_T, Silhouette  # noqa: E402

H, W = 300, 360
GRID = 4                                                                                  # the displacement is read on a grid this many times finer than the pixels
TABLE_T = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
OFFSETS = (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)


# ------------------------------------------------------------------------------------------------------------------------------------------------ shapes
def _frame(cx, cy, deg):
    y, x = np.mgrid[0:H, 0:W]
    t = np.radians(deg)
    return (x - cx) * np.cos(t) + (y - cy) * np.sin(t), -(x - cx) * np.sin(t) + (y - cy) * np.cos(t)


def disc(cx, cy, r):
    u, v = _frame(cx, cy, 0.0)
    return (u * u + v * v <= r * r).astype(np.uint8), ('disc', (r,))


def rect(cx, cy, a, b, deg):
    u, v = _frame(cx, cy, deg)
    return ((np.abs(u) <= a / 2) & (np.abs(v) <= b / 2)).astype(np.uint8), ('rect', (a, b))


def ellipse(cx, cy, a, b, deg):
    u, v = _frame(cx, cy, deg)
    return ((u / a) ** 2 + (v / b) ** 2 <= 1.0).astype(np.uint8), ('ellipse', (a, b))


def analytic_area(shape, m):
    """Area of the shape with its boundary moved outward by m px (m < 0: inward; valid while m stays below the smallest radius of curvature)."""
    kind, par = shape
    if kind == 'disc':
        return np.pi * (par[0] + m) ** 2
    if kind == 'rect':
        a, b = par
        return a * b + 2 * (a + b) * m + (np.pi * m * m if m >= 0 else 4 * m * m)
    a, b = par
    per = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))                         # Ramanujan
    return np.pi * a * b + per * m + np.pi * m * m


def equivalent_shift(shape, area, lo=-30.0, hi=40.0):
    """The m for which analytic_area(shape, m) = area (bisection; the area grows with m)."""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if analytic_area(shape, mid) < area else (lo, mid)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------------------------------------------------------------------------------------ displacement
def _grid():
    n = np.arange(W * GRID)
    m = np.arange(H * GRID)
    X, Y = np.meshgrid((n + 0.5) / GRID - 0.5, (m + 0.5) / GRID - 0.5)
    return np.c_[X.reshape(-1), Y.reshape(-1)]


UV = _grid()


def grid_values(sil):
    """`sil.signed_distance` on the fine grid (the call the hull makes), to be thresholded at many levels."""
    return sil.signed_distance(UV)


def displacement(mask, shape, sil, level):
    """Outward displacement of the boundary (px) that the level set {signed distance >= level} stands for, against the base mask.  `sil` is a Silhouette or the result of `grid_values`."""
    values = grid_values(sil) if hasattr(sil, 'signed_distance') else sil
    return equivalent_shift(shape, float((values >= level).sum()) / GRID ** 2) - equivalent_shift(shape, float(mask.sum()))


def curve(mask, shape, ts):
    """f(t) of the legacy map for the thresholds ts: displacement of {legacy sd >= -t} (dilation) and of {legacy sd >= t} (erosion, sign flipped), px."""
    values = grid_values(Silhouette(mask))
    dil = np.array([displacement(mask, shape, values, -t) for t in ts])
    ero = np.array([-displacement(mask, shape, values, t) for t in ts])
    return dil, ero


def calibration_shapes(seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for r in (30, 45, 60, 80):
        for _ in range(3):
            out.append(disc(180 + rng.random(), 150 + rng.random(), r))
    for deg in np.arange(0.0, 90.0, 7.5):
        out.append(rect(180 + rng.random(), 150 + rng.random(), 180.0, 120.0, deg))
    return out


def table(ts=TABLE_T, seed=3):
    """Mean displacement per threshold: discs and rectangles averaged with equal weight, dilation and erosion with equal weight."""
    per = {'disc': [], 'rect': []}
    for mask, shape in calibration_shapes(seed):
        d, e = curve(mask, shape, ts)
        per[shape[0]].append((d + e) / 2)
    f = np.mean([np.mean(per['disc'], 0), np.mean(per['rect'], 0)], 0)
    spread = float(np.abs(np.mean(per['disc'], 0) - np.mean(per['rect'], 0)).max())
    return f, spread


# ------------------------------------------------------------------------------------------------------------------------------------------------ the check
def held_out_shapes(seed=11):
    """Shapes the table was not made from: other radii, other aspect ratios and orientations, ellipses (curvature radius from 20 px to 200 px)."""
    rng = np.random.default_rng(seed)
    out = []
    for r in (22, 37, 70):
        out.append(disc(170 + rng.random(), 140 + rng.random(), r))
    for deg, (a, b) in ((0.0, (150.0, 60.0)), (11.0, (150.0, 60.0)), (33.0, (120.0, 90.0)), (45.0, (200.0, 50.0)), (79.0, (100.0, 100.0))):
        out.append(rect(180 + rng.random(), 150 + rng.random(), a, b, deg))
    for deg, (a, b) in ((0.0, (90.0, 40.0)), (25.0, (90.0, 40.0)), (60.0, (70.0, 55.0)), (90.0, (100.0, 30.0))):
        out.append(ellipse(180 + rng.random(), 150 + rng.random(), a, b, deg))
    return out


def check(shapes=None, offsets=OFFSETS, eroded_offsets=(-2.0, 1.0)):
    """Per shape and nominal shift m: displacement - m for the margin path of 'legacy' and 'remap' (level set sd >= -m); for the shifts `eroded_offsets` also the `eroded(-m)` path of 'remap' (key 'remap_eroded')."""
    rows = []
    for mask, shape in shapes or held_out_shapes():
        sils = {'legacy': Silhouette(mask), 'remap': Silhouette(mask, sd_mode='remap')}
        values = {mode: grid_values(sil) for mode, sil in sils.items()}
        for m in offsets:
            rec = dict(kind=shape[0], par=list(shape[1]), m=m)
            for mode in sils:
                rec[mode] = displacement(mask, shape, values[mode], -m) - m
            if m in eroded_offsets:
                rec['remap_eroded'] = displacement(mask, shape, sils['remap'].eroded(-m), 0.0) - m
            rows.append(rec)
    return rows


# ------------------------------------------------------------------------------------------------------------------------------------------------ sub-pixel reference
def _level_points(f, scale):
    pts = []
    a, b = f[:, :-1], f[:, 1:]
    iy, ix = np.nonzero((a > 0) != (b > 0))
    pts.append(np.c_[ix + a[iy, ix] / (a[iy, ix] - b[iy, ix]), iy])
    a, b = f[:-1, :], f[1:, :]
    iy, ix = np.nonzero((a > 0) != (b > 0))
    pts.append(np.c_[ix, iy + a[iy, ix] / (a[iy, ix] - b[iy, ix])])
    return (np.concatenate(pts).astype(np.float64) + 0.5) / scale - 0.5


def exact_signed_distance(c, scale=2, blur_px=0.75, band_px=20.0):
    """Signed distance (px, > 0 inside) of the pixel centres of the binary image `c` to its sub-pixel boundary: the mask is upsampled bilinearly, smoothed with a Gaussian of `blur_px` pixels (a binary mask knows its edge
    to a pixel; the staircase would otherwise show in every parallel curve), its 0.5 level is traced, and the distance is that to the nearest segment between neighbouring boundary points within `band_px` of the boundary
    (beyond it `legacy - 0.5`).  On discs and rectangles the boundary moves by the shift to within 0.05 px.  A reference for `masks`, not used by the hull."""
    from scipy.spatial import cKDTree
    c = np.ascontiguousarray(c).astype(np.uint8)
    h, w = c.shape
    din = cv2.distanceTransform(c, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dout = cv2.distanceTransform(1 - c, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    near = np.where(c > 0, din - 0.5, -(dout - 0.5)).astype(np.float32)
    up = cv2.resize(c.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    up = cv2.GaussianBlur(up, (0, 0), blur_px * scale, borderType=cv2.BORDER_REPLICATE)
    f = up - 0.5
    pts = _level_points(f, scale)
    xs = ((np.arange(w) + 0.5) * scale - 0.5).astype(np.float32)
    ys = ((np.arange(h) + 0.5) * scale - 0.5).astype(np.float32)
    fc = cv2.remap(f, *np.meshgrid(xs, ys), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    iy, ix = np.nonzero(np.where(c > 0, din, dout) <= band_px)
    q = np.c_[ix, iy].astype(np.float64)
    _, nn = cKDTree(pts).query(q, k=2)
    p1, p2 = pts[nn[:, 0]], pts[nn[:, 1]]
    seg = p2 - p1
    t = np.clip(((q - p1) * seg).sum(1) / np.maximum((seg ** 2).sum(1), 1e-18), 0.0, 1.0)
    dist = np.hypot(*(q - (p1 + t[:, None] * seg)).T)
    sd = np.where(fc > 0, np.abs(near), -np.abs(near))
    sd[iy, ix] = np.where(fc[iy, ix] > 0, dist, -dist)
    return sd.astype(np.float32)


def reference_area(mask, level, scale=GRID):
    """Area (px^2) of {exact signed distance >= level} of a binary mask, the exact map bilinearly sampled like the hull does."""
    sd = exact_signed_distance(np.ascontiguousarray(mask).astype(np.uint8))
    n, m = np.arange(mask.shape[1] * scale), np.arange(mask.shape[0] * scale)
    X, Y = np.meshgrid(((n + 0.5) / scale - 0.5).astype(np.float32), ((m + 0.5) / scale - 0.5).astype(np.float32))
    return float((cv2.remap(sd, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) >= level).sum()) / scale ** 2


def compare_masks(masks, shifts):
    """Remap against the sub-pixel reference on binary masks: the displacement difference (px) = area difference / perimeter, for the margin path (dilation by m, erosion by -m) of each shift."""
    rows = []
    for name, mask in masks:
        if mask.sum() == 0:
            continue
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = float(sum(cv2.arcLength(c, True) for c in cs))
        sil = Silhouette(mask, sd_mode='remap', pad=10 ** 4)
        uv = _grid_for(mask.shape)
        for m in shifts:
            a_ref = reference_area(mask, -m)
            a_rem = float((sil.signed_distance(uv) >= -m).sum()) / GRID ** 2
            rows.append(dict(mask=name, m=m, perimeter=per, d_remap_minus_reference=(a_rem - a_ref) / per))
    return rows


def _grid_for(shape):
    h, w = shape
    n, m = np.arange(w * GRID), np.arange(h * GRID)
    X, Y = np.meshgrid((n + 0.5) / GRID - 0.5, (m + 0.5) / GRID - 0.5)
    return np.c_[X.reshape(-1), Y.reshape(-1)]


# ------------------------------------------------------------------------------------------------------------------------------------------------ cli
def _summary(rows, key):
    out = {}
    for m in sorted({r['m'] for r in rows}):
        e = np.array([r[key] for r in rows if r['m'] == m and key in r])
        out[m] = dict(mean=float(e.mean()), max_abs=float(np.abs(e).max()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('table', 'check', 'masks'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=None)
        if name == 'masks':
            p.add_argument('zip', type=Path)
            p.add_argument('--shifts', type=float, nargs='+', default=[-3.0, -1.0, 1.0, 3.0])
    a = ap.parse_args()
    if a.cmd == 'table':
        f, spread = table()
        rec = dict(T=TABLE_T.tolist(), F=[round(float(x), 3) for x in f], disc_rect_spread_px=spread, in_hull_py=dict(T=REMAP_T.tolist(), F=REMAP_F.tolist()),
                   max_diff_to_hull_py=float(np.abs(np.asarray(f) - REMAP_F).max()))
        print(json.dumps(rec, indent=1))
    elif a.cmd == 'check':
        rows = check()
        rec = dict(rows=rows, summary={k: _summary(rows, k) for k in ('legacy', 'remap')})
        for k, v in rec['summary'].items():
            print(k, ' '.join(f"{m:+.1f}:{s['mean']:+.3f}/{s['max_abs']:.3f}" for m, s in v.items()))
    else:
        with zipfile.ZipFile(a.zip) as z:
            masks = [(n, cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE) > 0) for n in sorted(z.namelist()) if n.endswith('.png')]
        rows = compare_masks(masks, a.shifts)
        rec = dict(rows=rows, summary={m: dict(mean=float(np.mean([r['d_remap_minus_reference'] for r in rows if r['m'] == m])),
                                                max_abs=float(np.max(np.abs([r['d_remap_minus_reference'] for r in rows if r['m'] == m])))) for m in a.shifts})
        print(json.dumps(rec['summary'], indent=1))
    if a.out:
        a.out.write_text(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
