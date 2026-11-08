"""P0 step 2: offline evaluation of girth interval constraints for BG and IG_GB on the Foot3D 3-view cases (CPU).

Three pieces of evidence for the girth of the specification v2.4 sections (planes taken from the scan itself, so that the question is the tightness of the evidence,
not the quality of a fit; a plane-position sensitivity block at the end):

  U   upper bound: girth of the section of the visual hull of the three silhouettes (the hull contains the foot, the section of a convex hull outline grows with
      the set, so the girth of the hull section >= the girth of the foot section; same floor rule).  Silhouettes: the rendered scan (the upper limit of a
      segmentation) at margins 0 / 1 / 2 px, and the SAM masks (what the pipeline has) at 0 / 2 / 4 px.  Reported: U - truth, and whether it is ever < 0.
  L   lower bound candidate: convex-hull girth of foot-surface points seen by >= 2 of the 3 views (the points a matcher / triangulation could give), within
      a slab +-delta of the plane, projected onto it, plus the floor projection of the contact points (the same rule as the girth).  The points are simulated from
      the scan surface, visibility by a depth buffer.  Variants: seen by >= 2 views (vis2, dense / sparse 2 %, noise 0 / 1 mm, minus the allowance 2 pi * 2 sigma),
      by >= 1 view (vis1) and every surface point (all: the slab bias alone, the ceiling of any lower bound of this kind).
      Reported: truth - L, whether it is ever < 0, the share of the section outline within 4 mm of a point (coverage).
  S   centre estimate: girth = 2 * s * (W + H / ewz) with the shape index s of the other cases (leave one case out) and W, H of the truth or of the hull section.
      Reported: |error| median / MAE / max, against the fits of the p0_girth_grounding contact convention.

    python scripts/p0_girth_bounds.py --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--workers 2]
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
from scipy.spatial import ConvexHull, cKDTree  # noqa: E402

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from b4_eval_foot3d import camera_from_entry, canonical, render_mesh_mask  # noqa: E402
from direct_measure.hull import VisualHull  # noqa: E402
from measurement.foot_measure import DEFAULTS, measure_foot, measurement_points, resample_points, section_metrics, section_on_plane  # noqa: E402
from p0_girth_grounding import SOURCES, read_obj_bytes  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CASES = [f'{i:04d}' for i in range(35, 49)]
TAGS = (('BG', 'ball'), ('IG_GB', 'ig_gb'))
HULL_CONFIGS = (('gt', 0.0), ('gt', 1.0), ('gt', 2.0), ('sam', 0.0), ('sam', 2.0), ('sam', 4.0))
GRID = 0.5                                       # mm, hull grid step
SLAB = 3.0                                       # mm, half thickness of the slab of the lower bound
L_CONFIGS = (('dense', 0.0, 'vis2'), ('dense', 1.0, 'vis2'), ('sparse', 1.0, 'vis2'), ('dense', 0.0, 'vis1'), ('dense', 0.0, 'all'))   # (mode, noise sigma mm, point subset)
SPARSE_FRACTION = 0.02
N_DRAWS = 20
DEPTH_TOL = 1.5                                  # mm, a point is visible when its depth is within this of the buffer


def frame(plane):
    """In-plane frame as in section_metrics: l along h, w = distance from the floor line along ew; returns h, ew, ewz and the floor point O0 of the plane."""
    o, n = np.asarray(plane['origin'], float), np.asarray(plane['normal'], float)
    h = np.cross([0.0, 0.0, 1.0], n)
    h /= np.linalg.norm(h)
    ew = np.cross(n, h)
    ew /= np.linalg.norm(ew)
    if ew[2] < 0:
        ew = -ew
    o0 = o - (o[2] / ew[2]) * ew
    return h, ew, float(ew[2]), o0, o, n


def girth_of(l, w, contact):
    """Convex-hull perimeter of the section points and of the floor projection of the contact points (spec 6.2)."""
    q = np.vstack([np.c_[l, w], np.c_[l[contact], np.zeros(int(contact.sum()))]])
    if len(np.unique(q, axis=0)) < 3:
        return float('nan')
    return float(ConvexHull(q).area)


def hull_section(hull, plane, margin, z_sec, L, p, l_centre=0.0):
    """Girth, width and height of the section of the visual hull on `plane` (grid GRID mm; cells expanded by half a cell so that the grid cannot undercut)."""
    h, ew, ewz, o0, o, n = frame(plane)
    z_cap = z_sec + p['z_cap_frac'] * L
    ls = np.arange(l_centre - 130.0, l_centre + 130.0 + GRID, GRID)      # the plane origin of the oblique planes is on the axis line through the world origin, not at the foot
    ws = np.arange(0.0, z_cap / ewz + GRID, GRID)
    lg, wg = np.meshgrid(ls, ws, indexing='ij')
    lg, wg = lg.ravel(), wg.ravel()
    X = o0[None, :] + lg[:, None] * h[None, :] + wg[:, None] * ew[None, :]
    ok = hull.inside(X, margin)
    if not ok.any():
        return dict(girth=float('nan'), width=float('nan'), height=float('nan'))
    l, w = lg[ok], wg[ok]
    zs = w * ewz
    # cells expanded by half a cell: the corners of the inside cells
    c = GRID / 2.0
    l4 = np.concatenate([l - c, l + c, l - c, l + c])
    w4 = np.maximum(np.concatenate([w - c, w - c, w + c, w + c]), 0.0)
    z4 = np.maximum(w4, 0.0) * ewz
    contact = z4 <= max(z_sec, 0.0) + p['z_footprint']
    girth = girth_of(l4, w4, contact)
    up = zs >= p['width_z_min']
    return dict(girth=girth, width=float(np.ptp(l[up])) if up.any() else float('nan'), height=float(zs.max()))


def truth_section(Vc, F, plane, z_sec, L, p):
    m = section_metrics(Vc, F, np.asarray(plane['origin'], float), np.asarray(plane['normal'], float), L, p, [], 'x', z_ref=z_sec)
    return dict(girth=m['girth'], width=m['width'], height=m['height'], shape_index=m['shape_index'])


def visible_counts(P, cams, size_scale=1.0):
    """Number of views that see each point (depth buffer with a 3x3 minimum filter, tolerance DEPTH_TOL)."""
    n = np.zeros(len(P), int)
    for cam in cams:
        uv, depth = cam.project(P)
        w, h = cam.size
        ij = np.round(uv).astype(int)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h) & (depth > 1.0)
        buf = np.full((h, w), np.inf, np.float32)
        np.minimum.at(buf, (ij[inside, 1], ij[inside, 0]), depth[inside].astype(np.float32))
        buf = -cv2.dilate(-buf, np.ones((3, 3), np.uint8))          # 3x3 minimum
        seen = np.zeros(len(P), bool)
        seen[inside] = depth[inside] <= buf[ij[inside, 1], ij[inside, 0]] + DEPTH_TOL
        n += seen
    return n


def lower_bound(P_vis, plane, z_sec, L, p, mode, sigma, rng, outline):
    """Convex-hull girth of the slab points projected onto the plane (+ contact projection), the allowance 2 pi (2 sigma), the outline coverage."""
    h, ew, ewz, o0, o, n = frame(plane)
    pts = P_vis
    if mode == 'sparse':
        pts = pts[rng.random(len(pts)) < SPARSE_FRACTION]
    if sigma > 0:
        pts = pts + rng.normal(0.0, sigma, pts.shape)
    d = (pts - o) @ n
    sel = np.abs(d) <= SLAB
    q = pts[sel]
    if len(q) < 3:
        return dict(raw=float('nan'), conservative=float('nan'), n=int(len(q)), coverage=0.0)
    l = (q - o0) @ h
    w = (q - o0) @ ew
    zs = np.clip(w * ewz, 0.0, None)
    w = zs / ewz
    z_cap = z_sec + p['z_cap_frac'] * L
    keep = zs <= z_cap
    l, w, zs = l[keep], w[keep], zs[keep]
    if len(l) < 3:
        return dict(raw=float('nan'), conservative=float('nan'), n=int(len(l)), coverage=0.0)
    contact = zs <= max(z_sec, 0.0) + p['z_footprint']
    g = girth_of(l, w, contact)
    # coverage: share of the outline (truth section points, in plane coordinates) within 4 mm of a kept point
    tree = cKDTree(np.c_[l, w])
    dist, _ = tree.query(outline)
    cov = float((dist <= 4.0).mean())
    return dict(raw=g, conservative=g - 2.0 * np.pi * 2.0 * sigma, n=int(len(l)), coverage=cov)


def outline_points(Vc, F, plane, z_sec, L, p, step=1.0):
    """Points along the truth section outline in plane coordinates (l, w), spaced <= step."""
    from measurement.foot_measure import plane_section
    h, ew, ewz, o0, o, n = frame(plane)
    segs = plane_section(Vc, F, o, n)
    if len(segs) == 0:
        return np.zeros((0, 2))
    z_cap = z_sec + p['z_cap_frac'] * L
    segs = segs[segs[:, :, 2].min(1) <= z_cap]
    pts = []
    for a, b in segs:
        k = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        for t in np.linspace(0, 1, k + 1):
            x = a + t * (b - a)
            pts.append(((x - o0) @ h, max((x - o0) @ ew, 0.0)))
    return np.array(pts)


def run_case(args):
    data, sid, side, floor = args
    try:
        b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
        cams0 = [camera_from_entry(cam_all[i]) for i in ids]
        cams, delta = canonical(cams0, floor)
        V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
        V = V * 1000.0 - delta
        m = measure_foot(V, F, footedness=side)
        p = dict(DEFAULTS)
        L = m['FL']
        z_c = m['qc']['floor_offset']
        z_sec = max(z_c, 0.0)
        Vc = V.copy()
        Vc[:, 2] = np.clip(Vc[:, 2], 0.0, None)
        # silhouettes
        masks_gt = [render_mesh_mask(V, F, c) for c in cams]
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
            masks_sam = []
            for i in ids:
                name = [n for n in z.namelist() if n.endswith(f'{sid}/{i}.png')][0]
                masks_sam.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
        hulls = {'gt': VisualHull(cams, masks_gt), 'sam': VisualHull(cams, masks_sam)}
        mm_per_px = [float(np.linalg.norm(c.centre - np.array([105.0, 150.0, 30.0])) / c.f) for c in cams]
        # visible surface points (>= 2 views)
        P = resample_points(V, F, 1.0, z_max=z_sec + 0.6 * L)
        cnt = visible_counts(P, cams)
        subsets = {'vis2': P[cnt >= 2], 'vis1': P[cnt >= 1], 'all': P}
        rec = dict(case=sid, side=side, FL=L, z_c=z_c, mm_per_px=mm_per_px, visible_share=dict(vis1=float((cnt >= 1).mean()), vis2=float((cnt >= 2).mean())), planes={})
        rng = np.random.default_rng(11)
        for q, tag in TAGS:
            plane = m['planes'][tag]
            tr = truth_section(Vc, F, plane, z_sec, L, p)
            tr['girth_measure'] = m[q]
            out = outline_points(Vc, F, plane, z_sec, L, p)
            lc = float(np.median(out[:, 0]))
            e = dict(truth=tr, U={}, Lb={}, shift={})
            for kind, margin in HULL_CONFIGS:
                e['U'][f'{kind}_{margin:g}px'] = hull_section(hulls[kind], plane, margin, z_sec, L, p, lc)
            for mode, sigma, sub in L_CONFIGS:
                draws = [lower_bound(subsets[sub], plane, z_sec, L, p, mode, sigma, rng, out) for _ in range(1 if mode == 'dense' and sigma == 0 else N_DRAWS)]
                e['Lb'][f'{sub}_{mode}_s{sigma:g}'] = dict(raw=[d['raw'] for d in draws], conservative=[d['conservative'] for d in draws], n=[d['n'] for d in draws],
                                                    coverage=[d['coverage'] for d in draws])
            # plane position sensitivity: shift the plane along the foot axis, truth girth and gt-hull U at the shifted plane
            ax = np.array([*m['axis']['direction'], 0.0])
            for ds in (-6.0, -3.0, 3.0, 6.0):
                pl = dict(origin=(np.asarray(plane['origin']) + ds * ax).tolist(), normal=plane['normal'])
                if tag == 'ig_gb':                       # keep the floor line of the oblique plane on the floor
                    pl['origin'] = (np.asarray(plane['origin']) + ds * ax).tolist()
                t2 = truth_section(Vc, F, pl, z_sec, L, p)
                u2 = hull_section(hulls['gt'], pl, 1.0, z_sec, L, p, lc)
                e['shift'][f'{ds:+g}'] = dict(truth=t2['girth'], U_gt_1px=u2['girth'])
            # the fits (scene convention, as they are): section on the truth plane, for the W / H of the centre estimate
            e['fits'] = {}
            for name, (zpath, folder) in SOURCES.items():
                try:
                    with zipfile.ZipFile(os.path.join(data, 'derived', 'c2_foot3d', zpath)) as zf:
                        member = f'{folder}/{sid}/mesh.obj'
                        if member not in zf.namelist():
                            continue
                        fv, ff = read_obj_bytes(zf.read(member))
                    fv = fv * 1000.0 - delta
                    sec = section_on_plane(fv, ff, plane, L)
                    e['fits'][name] = dict(width=sec['width'], height=sec['height'], girth=sec['girth'], shape_index=sec['shape_index'])
                except Exception as ex:                                   # noqa: BLE001
                    e['fits'][name] = dict(error=str(ex)[:200])
            rec['planes'][q] = e
        return rec
    except Exception:                                                    # noqa: BLE001
        import traceback
        return dict(case=sid, error=traceback.format_exc())


def stats(x):
    x = np.array([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return '-'
    return f'{np.median(x):+.1f} [{x.min():+.1f}, {x.max():+.1f}]'


def report(recs, p0_cases, out_md):
    """Markdown report of the three pieces of evidence (all numbers in mm)."""
    L = []
    qs = [q for q, _ in TAGS]
    names = ['gt_0px', 'gt_1px', 'gt_2px', 'sam_0px', 'sam_2px', 'sam_4px']
    L += ['## U: upper bound (girth of the visual-hull section) - truth, median [min, max]; number of cases with U < truth', '',
          '| silhouettes (margin) | ' + ' | '.join(f'{q} gap | {q} U<truth' for q in qs) + ' |', '|---|' + '---|---|' * len(qs)]
    for nm in names:
        cells = []
        for q in qs:
            g = [r['planes'][q]['U'][nm]['girth'] - r['planes'][q]['truth']['girth'] for r in recs]
            cells += [stats(g), f'{sum(1 for v in g if v < 0)} / {len(g)}']
        L.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
    L += ['', 'The Foot3D rectified frame is about %.1f mm per pixel (median over the cases and views), so a margin of 1 px is 1 mm.' % np.median([m for r in recs for m in r['mm_per_px']]), '']
    sam_ok = [r for r in recs if r['case'] != '0042']
    L += ['SAM masks without case 0042 (one view of the FOCUS/SAM mask lies beside the foot):', '', '| silhouettes | ' + ' | '.join(f'{q} gap | {q} U<truth' for q in qs) + ' |', '|---|' + '---|---|' * len(qs)]
    for nm in names[3:]:
        cells = []
        for q in qs:
            g = [r['planes'][q]['U'][nm]['girth'] - r['planes'][q]['truth']['girth'] for r in sam_ok]
            cells += [stats(g), f'{sum(1 for v in g if v < 0)} / {len(g)}']
        L.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
    L += ['']
    keys = list(recs[0]['planes'][qs[0]]['Lb'])
    L += ['## L: lower bound candidates - truth minus L (positive = L below the truth), median [min, max] over cases; cases where L > truth; outline coverage (share of the section outline within 4 mm of a point, median)', '',
          '| point set (noise, sparsity) | ' + ' | '.join(f'{q} truth-L | {q} L>truth | {q} coverage' for q in qs) + ' |', '|---|' + '---|---|---|' * len(qs)]
    for k in keys:
        cells = []
        for q in qs:
            gaps, viol, cov = [], 0, []
            for r in recs:
                e = r['planes'][q]['Lb'][k]
                key = 'conservative' if 's1' in k else 'raw'
                vals = [v for v in e[key] if v == v]
                if not vals:
                    continue
                gaps.append(r['planes'][q]['truth']['girth'] - float(np.mean(vals)))
                viol += int(np.mean(vals) > r['planes'][q]['truth']['girth'])
                cov.append(float(np.mean(e['coverage'])))
            cells += [stats(gaps), f'{viol} / {len(gaps)}', f'{np.median(cov):.2f}' if cov else '-']
        L.append(f'| {k} | ' + ' | '.join(cells) + ' |')
    L += ['', 'vis2 / vis1: surface points seen by >= 2 / >= 1 of the 3 views; all: every surface point of the scan (the slab bias alone); s1: noise 1 mm with the conservative allowance 2 pi * 2 sigma = 12.6 mm; sparse: 2 % of the points, mean over 20 draws.',
          'Share of the surface points seen by >= 2 views: median %.0f %%, by >= 1 view: %.0f %%.' % (100 * np.median([r['visible_share']['vis2'] for r in recs]), 100 * np.median([r['visible_share']['vis1'] for r in recs])), '']
    # centre estimate: shape index, leave one case out
    L += ['## S: centre estimate girth = 2 * s * (W + H / ewz); s = shape index of the other 13 scans (leave one case out), error = estimate - truth girth (mm)', '']
    L += ['Case 0042 is left out of this block (one SAM mask beside the foot); n = 13.', '', '| quantity | estimator | W from | H from | median abs / MAE / RMS / max abs | bias | RMS after removing the mean error of the other cases |', '|---|---|---|---|---|---|---|']
    p0 = {c['case']: c for c in p0_cases}

    def ewz_of(t):
        return t['height'] / ((t['girth'] / (2.0 * t['shape_index'])) - t['width'])

    recs_all = recs
    recs = [r for r in recs_all if r['case'] != '0042']

    def row_s(q, est, wlabel, hlabel, wh, regress=None):
        tr = [r['planes'][q]['truth'] for r in recs]
        s_all = np.array([t['shape_index'] for t in tr])
        asp = np.array([t['height'] / t['width'] for t in tr])
        err = []
        for i, r in enumerate(recs):
            t = tr[i]
            w, h_ = wh(r)
            if w is None or h_ is None or not np.isfinite(w) or not np.isfinite(h_):
                continue
            keep = np.arange(len(recs)) != i
            if regress == 'aspect':
                co = np.polyfit(asp[keep], s_all[keep], 1)
                s_hat = np.polyval(co, h_ / w)
            else:
                s_hat = s_all[keep].mean()
            err.append(2.0 * s_hat * (w + h_ / ewz_of(t)) - t['girth'])
        err = np.array(err)
        if len(err) == 0:
            return
        loo = np.array([e - np.delete(err, i).mean() for i, e in enumerate(err)])
        L.append(f'| {q} | {est} | {wlabel} | {hlabel} | {np.median(np.abs(err)):.1f} / {np.abs(err).mean():.1f} / {np.sqrt((err ** 2).mean()):.1f} / {np.abs(err).max():.1f} (n = {len(err)}) | {err.mean():+.1f} | {np.sqrt((loo ** 2).mean()):.1f} |')

    for q in qs:
        s_all = np.array([r['planes'][q]['truth']['shape_index'] for r in recs])
        key = q
        fe = [abs(p0[r['case']]['fits']['multistart_selected']['lowered'][key] - p0[r['case']]['truth']['lowered'][key]) for r in recs
              if r['case'] in p0 and 'multistart_selected' in p0[r['case']]['fits'] and 'error' not in p0[r['case']]['fits']['multistart_selected']]
        L.append(f'| {q} | (current fit, contact convention; multistart base) | | | {np.median(fe):.1f} / {np.mean(fe):.1f} / {np.sqrt(np.mean(np.square(fe))):.1f} / {np.max(fe):.1f} (n = {len(fe)}) | | |')
        row_s(q, 'mean s', 'scan', 'scan', lambda r, q=q: (r['planes'][q]['truth']['width'], r['planes'][q]['truth']['height']))
        row_s(q, 's ~ aspect H/W (linear)', 'scan', 'scan', lambda r, q=q: (r['planes'][q]['truth']['width'], r['planes'][q]['truth']['height']), regress='aspect')
        row_s(q, 'mean s', 'hull of the scan silhouettes (0 px)', 'hull (0 px)', lambda r, q=q: (r['planes'][q]['U']['gt_0px']['width'], r['planes'][q]['U']['gt_0px']['height']))
        row_s(q, 'mean s', 'hull of the scan silhouettes (0 px)', 'scan', lambda r, q=q: (r['planes'][q]['U']['gt_0px']['width'], r['planes'][q]['truth']['height']))
        row_s(q, 'mean s', 'hull of the SAM masks (0 px)', 'scan', lambda r, q=q: (r['planes'][q]['U']['sam_0px']['width'], r['planes'][q]['truth']['height']))
        row_s(q, 'mean s', 'scan', 'FOCUS-O multistart fit, scene height', lambda r, q=q: (r['planes'][q]['truth']['width'], r['planes'][q]['fits'].get('multistart_selected', {}).get('height')))
        for src, lab in (('multistart_selected', 'FOCUS-O multistart fit'), ('h2_foot', 'H2 whole-foot fit'), ('found_three', 'FOUND fit')):
            row_s(q, 'mean s', 'hull of the scan silhouettes (0 px)', f'{lab}, scene height', lambda r, q=q, src=src: (r['planes'][q]['U']['gt_0px']['width'], r['planes'][q]['fits'].get(src, {}).get('height')))
            row_s(q, 'mean s', 'hull of the SAM masks (0 px)', f'{lab}, scene height', lambda r, q=q, src=src: (r['planes'][q]['U']['sam_0px']['width'], r['planes'][q]['fits'].get(src, {}).get('height')))
            row_s(q, 'mean s', 'hull of the SAM masks (2 px)', f'{lab}, scene height', lambda r, q=q, src=src: (r['planes'][q]['U']['sam_2px']['width'], r['planes'][q]['fits'].get(src, {}).get('height')))
    L += ['', 'W, H on the truth plane. The hull-based H alone is far above the real height (the three views are oblique), so the rows with the hull W and the fit H show what the combination of the two direct sources gives; the fit height is its scene height (above the floor z = 0 of the dataset: heights are comparable between fit and scan in that convention, the fits sink but the scan floats).', '']
    recs = recs_all
    # width error of the hull (truth - hull) per quantity
    for q in qs:
        L.append(f"Hull section width - truth width, {q}: " + stats([r['planes'][q]['U']['gt_0px']['width'] - r['planes'][q]['truth']['width'] for r in recs]) + ' (scan silhouettes, 0 px); SAM 0 px: ' + stats([r['planes'][q]['U']['sam_0px']['width'] - r['planes'][q]['truth']['width'] for r in recs if r['case'] != '0042']) + '; SAM 2 px: ' + stats([r['planes'][q]['U']['sam_2px']['width'] - r['planes'][q]['truth']['width'] for r in recs if r['case'] != '0042']))
        for src in ('multistart_selected', 'h2_foot', 'found_three'):
            L.append(f"Fit section height - truth height ({src}), {q}: " + stats([r['planes'][q]['fits'][src]['height'] - r['planes'][q]['truth']['height'] for r in recs if src in r['planes'][q]['fits'] and 'error' not in r['planes'][q]['fits'][src]]))
    L += ['']
    # plane position sensitivity
    L += ['## Plane position: the truth girth when the plane is shifted along the foot axis (mm per 3 mm shift, median of |change|) and U(gt, 1 px) - truth at the shifted plane', '', '| quantity | truth girth change per 3 mm | U - truth, plane shifted by -6 / -3 / +3 / +6 mm (median) |', '|---|---|---|']
    for q in qs:
        d3 = [abs(r['planes'][q]['shift'][k]['truth'] - r['planes'][q]['truth']['girth']) for r in recs for k in ('-3', '+3')]
        us = ' / '.join(f"{np.median([r['planes'][q]['shift'][k]['U_gt_1px'] - r['planes'][q]['shift'][k]['truth'] for r in recs]):+.1f}" for k in ('-6', '-3', '+3', '+6'))
        L.append(f'| {q} | {np.median(d3):.1f} | {us} |')
    open(out_md, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--c2', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--floor', type=float, default=4.5)
    ap.add_argument('--cases', nargs='*', default=None)
    ap.add_argument('--p0', default=None, help='p0_girth_grounding_cases.json (the fits in the contact convention, for the comparison)')
    ap.add_argument('--report-only', default=None, help='p0_girth_bounds_cases.json of an earlier run: only write the report')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.report_only:
        report(json.load(open(a.report_only)), json.load(open(a.p0)), os.path.join(a.out, 'p0_girth_bounds.md'))
        return
    rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
    jobs = [(a.data, s, rows[s]['footedness_inferred'], a.floor) for s in (a.cases or CASES)]
    with Pool(a.workers) as pool:
        recs = pool.map(run_case, jobs)
    for r in recs:
        if 'error' in r:
            print(r['case'], 'ERROR', r['error'][-400:])
    recs = [r for r in recs if 'error' not in r]
    json.dump(recs, open(os.path.join(a.out, 'p0_girth_bounds_cases.json'), 'w'), indent=1, default=float)
    print(f'{len(recs)} cases -> {a.out}')
    if a.p0:
        report(recs, json.load(open(a.p0)), os.path.join(a.out, 'p0_girth_bounds.md'))


if __name__ == '__main__':
    main()
