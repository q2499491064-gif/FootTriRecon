"""Learned ink growth by section position (spec 6.2b, last item; optional task of the decision thread): on the closed UQ scans measure how far the boundary of the contact print (surface within eps of the
floor) lies inside the boundary of the v2.4 contact band (surface within z_footprint = 4 mm of the floor), as a function of the position u along the foot (and, in a variant, of the side), take the
median over the other persons, grow the print of the held-out person by that amount and close the bottom-open mesh with the grown print (`ink_section.girth_ink`, 6.2b).

  expand(u)       growth e(u): in every axial row the band reaches beyond the extremes of the print by some mm (medial and lateral); per scan the median over the rows of a bin of u, then the median over
                  the training scans (one curve for both ends); the print grows by e(u) beyond its extremes in every row (no holes are filled)
  expand(u,side)  the same for the medial and the lateral extreme separately (the band widens mostly under the medial arch)
  band            the whole 4 mm band as print (eps = 4 mm): the limit of the idea, not learnable from a real print

Leave-one-person-out: the growth used for a scan is learned from the other scans only (one fBW scan per person).  Evaluated like `uq_ink_validate.py` (5 realistic openings, D_adj 15, far low points
deleted on the medial half of IG, D, IG_GB), against the plain print of the main configuration.

    python scripts/uq_ink_expand.py --data <FootTriRecon-data> --out <dir> [--workers 3] [--limit N]
"""
import argparse
import gzip
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.ink_section import Footprint, girth_ink, open_section_points, remove_ground  # noqa: E402
from measurement.section_truth import planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_ink_validate import ARCH, PLANES, REAL, build_openings  # noqa: E402
from uq_open_bottom_validate import closed_girth, medial_dir_of  # noqa: E402

warnings.filterwarnings('ignore', message='All-NaN slice encountered')
EPS = (0.5, 1.0, 2.0)
DADJ = 15.0
BINS = np.linspace(0.0, 1.0, 21)               # u bins of 0.05 FL
BC = 0.5 * (BINS[1:] + BINS[:-1])
VARIANTS = ('plain', 'expand_u', 'expand_us', 'expand_us_half', 'band')


def frame(m):
    ax = np.array(m['axis']['direction'])
    s0 = float(np.array(m['landmarks']['pternion'])[:2] @ ax)
    return ax, np.array([-ax[1], ax[0]]), s0, m['FL'], m['medial_sign']


DU = 0.002                                      # row spacing along the axis (fraction of FL) for the extremes of the print


def row_extremes(fp, ax, perp, s0, L, ms):
    """Per axial row (index k = round(u / DU)): the most medial and the most lateral coordinate m of the print (arrays over k from KMIN, NaN where the row is empty)."""
    ys, xs = np.nonzero(fp.mask)
    X, Y = fp.x0 + xs * fp.res, fp.y0 + ys * fp.res
    u = (X * ax[0] + Y * ax[1] - s0) / L
    m = ms * (X * perp[0] + Y * perp[1])
    k = np.round(u / DU).astype(int) - KMIN
    ok = (k >= 0) & (k < NK)
    hi = np.full(NK, -np.inf)
    lo = np.full(NK, np.inf)
    np.maximum.at(hi, k[ok], m[ok])
    np.minimum.at(lo, k[ok], m[ok])
    hi[~np.isfinite(hi)] = np.nan
    lo[~np.isfinite(lo)] = np.nan
    return hi, lo


KMIN = int(round(-0.10 / DU))
NK = int(round(1.30 / DU)) + 1


def contour_growth(fp_in, fp_out, ax, perp, s0, L, ms):
    """Per u bin, side 0 (medial) / 1 (lateral): median over the rows of the bin of how far the band `fp_out` reaches beyond the print `fp_in` at the row's extreme (mm); NaN where no row has both."""
    hi_i, lo_i = row_extremes(fp_in, ax, perp, s0, L, ms)
    hi_o, lo_o = row_extremes(fp_out, ax, perp, s0, L, ms)
    u = (np.arange(NK) + KMIN) * DU
    out = np.full((2, len(BC)), np.nan)
    for k in range(len(BC)):
        sel = (u >= BINS[k]) & (u < BINS[k + 1])
        for sd, g in ((0, hi_o - hi_i), (1, lo_i - lo_o)):
            v = g[sel]
            v = v[np.isfinite(v)]
            if len(v) >= 3:
                out[sd, k] = float(np.median(v))
    return out, 0.0


def grown(fp, e_fn, ax, perp, s0, L, ms, m_mid):
    """The print plus, in every axial row, a strip beyond its medial extreme of width e_med(u) and beyond its lateral extreme of width e_lat(u) (no holes are filled: the arch gap stays except for the strip)."""
    hi, lo = row_extremes(fp, ax, perp, s0, L, ms)
    ny, nx = fp.mask.shape
    X, Y = np.meshgrid(fp.x0 + np.arange(nx) * fp.res, fp.y0 + np.arange(ny) * fp.res)
    u = (X * ax[0] + Y * ax[1] - s0) / L
    m = ms * (X * perp[0] + Y * perp[1])
    k = np.clip(np.round(u / DU).astype(int) - KMIN, 0, NK - 1)
    inside = (u >= KMIN * DU) & (u <= (KMIN + NK - 1) * DU)
    e_med = e_fn(u, np.zeros_like(k))
    e_lat = e_fn(u, np.ones_like(k))
    med = inside & (m > hi[k]) & (m <= hi[k] + e_med)
    lat = inside & (m < lo[k]) & (m >= lo[k] - e_lat)
    return Footprint(fp.mask | med | lat, fp.x0, fp.y0, fp.res)


def fill_nan(row, default):
    r = np.array(row, float)
    ok = np.isfinite(r)
    if not ok.any():
        return np.full_like(r, default)
    return np.interp(BC, BC[ok], r[ok])


def make_e(rows, which):
    """rows: list of per-scan arrays (2, nb) (NaN allowed).  which 'u': one curve; 'us': one per side.  Returns f(u, side)."""
    A = np.stack(rows)                                   # (n, 2, nb)
    if which == 'u':
        per = fill_nan(np.nanmedian(np.nanmedian(A, axis=0), axis=0), 0.0)       # one curve: the median of the medial and lateral growth of the bin

        def f(u, side):
            return np.interp(u, BC, per)
        return f
    per = np.stack([fill_nan(np.nanmedian(A[:, sd, :], axis=0), 0.0) for sd in (0, 1)])

    def f(u, side):
        return np.where(side == 0, np.interp(u, BC, per[0]), np.interp(u, BC, per[1]))
    return f


def prepare(args):
    """Pass 1: per-scan growth curves (eps contact print -> 4 mm band) for each eps."""
    path, pid = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness='right')
    ax, perp, s0, L, ms = frame(m)
    band = Footprint.from_mesh_contact(V, F, 4.0)
    out = dict(pid=pid)
    for eps in EPS:
        fp = Footprint.from_mesh_contact(V, F, eps)
        g, mm = contour_growth(fp, band, ax, perp, s0, L, ms)
        out[str(eps)] = g.tolist()
    return out


def evaluate(args):
    """Pass 2: one scan, with the growth curves learned from the other scans (`curves`: eps -> {'u': f, 'us': f} is rebuilt here from the rows of the other scans)."""
    path, pid, others = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness='right')
    planes = planes_of(m)
    ax, perp, s0, L, ms = frame(m)
    md = {n: medial_dir_of(planes[n], m) for n in PLANES}
    closed = {n: float(closed_girth(V, F, planes[n], L, 4.0)) for n in PLANES}
    fps = {}
    for eps in EPS:
        fp = Footprint.from_mesh_contact(V, F, eps)
        c = fp.contour()
        m_mid = float(np.median(ms * (c @ perp)))
        rows = [np.array(o[str(eps)], float) for o in others]
        fps[(eps, 'plain')] = fp
        fps[(eps, 'expand_u')] = grown(fp, make_e(rows, 'u'), ax, perp, s0, L, ms, m_mid)
        f_us = make_e(rows, 'us')
        fps[(eps, 'expand_us')] = grown(fp, f_us, ax, perp, s0, L, ms, m_mid)
        fps[(eps, 'expand_us_half')] = grown(fp, lambda u, side, f=f_us: 0.5 * f(u, side), ax, perp, s0, L, ms, m_mid)
        fps[(eps, 'band')] = Footprint.from_mesh_contact(V, F, 4.0)
    rows_out = []
    for oname, (Vo, Fo) in build_openings(V, F, m).items():
        if oname not in REAL:
            continue
        Fg = remove_ground(Vo, Fo, 0.0, 0.5)
        secs = {n: open_section_points(Vo, Fg, planes[n], L, 0.0) for n in PLANES}
        for (eps, var), fp in fps.items():
            for n in PLANES:
                if secs[n] is None:
                    continue
                r = girth_ink(secs[n], fp, tag=n, medial_dir=md[n], d_adj=DADJ, far_scope='arch_medial')
                rows_out.append([oname, n, var, eps, r['girth'] - closed[n]])
    return dict(pid=pid, rows=rows_out)


def st(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    a = np.abs(x)
    return dict(n=len(x), mean=float(x.mean()), med=float(np.median(a)), p90=float(np.percentile(a, 90)), mx=float(a.max()), f15=float(100 * np.mean(a > 1.5)), rms=float(np.sqrt(np.mean(x ** 2))))


def report(res, curves, out):
    rows = [(r['pid'],) + tuple(x) for r in res for x in r['rows']]

    def d(var, eps, planes):
        return [x[5] for x in rows if x[3] == var and x[4] == eps and x[2] in planes]

    L = ['# Learned ink growth by section position (spec 6.2b, last item): UQ fBW, leave-one-person-out', '',
         f'{len(res)} scans; d = open + grown ink - closed v2.4 (z_footprint 4 mm), 5 realistic openings, D_adj {DADJ:g} mm, far low points deleted on the medial half of IG, D, IG_GB.  '
         'plain = the print of the main configuration; expand_u = print grown by e(u) (median over the other persons of the distance from the print boundary to the 4 mm band boundary, 20 bins of u); '
         'expand_us = e(u, side); expand_us_half = half of it; band = the whole 4 mm band as print (limit, not learnable).  Cells: mean / median |d| / P90 / max / share above 1.5 mm / RMS.', '']
    for grp, planes in (('IG, D, IG_GB pooled', ARCH), ('IG', ('IG',)), ('D', ('D',)), ('IG_GB', ('IG_GB',)), ('BG', ('BG',))):
        L += [f'## {grp}', '', '| eps | ' + ' | '.join(VARIANTS) + ' |', '|---|' + '---|' * len(VARIANTS)]
        for eps in EPS:
            c = []
            for var in VARIANTS:
                s = st(d(var, eps, planes))
                c.append(f"{s['mean']:+.2f} / {s['med']:.2f} / {s['p90']:.2f} / {s['mx']:.2f} / {s['f15']:.1f} % / {s['rms']:.2f}")
            L.append(f'| {eps} | ' + ' | '.join(c) + ' |')
        L.append('')
    L += ['## Learned growth e(u) (mm), all scans', '', '| eps | side | ' + ' | '.join(f'{b:.3f}' for b in BC[::2]) + ' |', '|---|---|' + '---|' * len(BC[::2])]
    for eps in EPS:
        A = np.stack([np.array(o[str(eps)], float) for o in curves])
        for sd, name in ((0, 'medial'), (1, 'lateral')):
            L.append(f'| {eps} | {name} | ' + ' | '.join(f'{v:.1f}' for v in np.nanmedian(A[:, sd, :], axis=0)[::2]) + ' |')
    open(os.path.join(out, 'ink_expand_report.md'), 'w').write('\n'.join(L) + '\n')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok']]
    if a.limit:
        man = man[:a.limit]
    paths = [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid']) for r in man]
    with Pool(a.workers) as pool:
        curves = pool.map(prepare, paths, chunksize=1)
        res = pool.map(evaluate, [(p, pid, [c for c in curves if c['pid'] != pid]) for p, pid in paths], chunksize=1)
    json.dump(dict(curves=curves, res=res), gzip.open(os.path.join(a.out, 'ink_expand.json.gz'), 'wt'))
    print('\n'.join(report(res, curves, a.out)[:40]))


if __name__ == '__main__':
    main()
