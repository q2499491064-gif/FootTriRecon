"""WP1 (girth from the three-view hull section): synthetic three-view records of standing foot scans with, next to what B4 measures, the section of the visual hull
on the two planes B4 builds for BG and IG_GB.  Analysis plan: `reports/WP1_外壳截面围度回归_分析方案.md` (criteria fixed before any run).

The G tier of `b4_addviews_sim.py` (top / medial / lateral phone cameras, shin proxy, exact silhouettes; set C0 only) on
  uq      the UQ fBW scans (`uq_foot_prepare.py` meshes; person key = UQ person id),
  ningbo  the Ningbo 50 STL (Zenodo 10.5281/zenodo.13297928; internal use only, numbers per scan never leave the working folder).
Per mask variant (d0 exact silhouette, d1 / d2 dilated by 1.2 / 2.4 mm at the camera distance) one run of B4 (`measure_direct`), the heights (`measure_heights`) and
the hull section on the B4 planes (`measurement.girth_estimate.b4_planes`, the planes the deployed G_hat is read in): girth by the spec 6.2 rule (convex hull of the
section and of the floor projection of the contact band), width (points >= width_z_min), height, area.  The truth of every plane (`measurement.section_truth`) is stored
next to it; the estimators never see it.

    python scripts/wp1/hull_girth_sim.py --mode uq --uq <UQ_foot dir> --out <dir> [--n 3] [--masks d0 d1] [--workers 4]
    python scripts/wp1/hull_girth_sim.py --mode ningbo --ningbo <folder of the STL> --out <dir> [...]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import b4_addviews_sim as A  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.height import HeightParams, camera_features, measure_heights  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement import girth_estimate as ge  # noqa: E402
from measurement.foot_measure import DEFAULTS, measure_foot  # noqa: E402
from measurement.section_truth import PLANES, plane_truths  # noqa: E402
from p0_girth_bounds import frame, girth_of  # noqa: E402

GRID = 0.5                    # mm, grid of the hull section (cells expanded by half a cell, as `p0_girth_bounds.hull_section`)
PLANE_OF = {'BG': 'ball', 'IG_GB': 'ig_gb'}
DILATE_MM = A.DILATE_MM


def hull_section(hull, plane, centre, z_sec, L, p, margin=0.0):
    """Section of the visual hull on `plane`, on a grid of +-110 mm in l around the point `centre` of the foot (the origin of the oblique B4 plane lies on the axis line
    through the world origin, not at the foot).  Three views leave ghost regions inside every cone, so only the connected part of the section that holds the inside cell
    nearest to `centre` is kept.  Returned: girth by the spec 6.2 rule (convex hull of the cells, expanded by half a cell, and of the floor projection of the contact band),
    width (cells >= width_z_min), height, area, the number of parts and the area left out, and the convex polygon (l, w) whose perimeter is the girth."""
    h, ew, ewz, o0, o, n = frame(plane)
    z_cap = z_sec + p['z_cap_frac'] * L
    c3 = np.asarray(centre, float)
    l_o, w_o = float((c3 - o0) @ h), float((c3 - o0) @ ew)
    ls = np.arange(l_o - 110.0, l_o + 110.0 + GRID, GRID)
    ws = np.arange(0.0, z_cap / ewz + GRID, GRID)
    lg, wg = np.meshgrid(ls, ws, indexing='ij')
    X = o0[None, :] + lg.reshape(-1)[:, None] * h[None, :] + wg.reshape(-1)[:, None] * ew[None, :]
    ok = hull.inside(X, margin).reshape(lg.shape)
    nan = dict(girth=float('nan'), width=float('nan'), height=float('nan'), area=float('nan'), parts=0, ghost_area=float('nan'), edge=True, polygon=[])
    if not ok.any():
        return nan
    lab, n_parts = ndimage.label(ok)
    ii = np.argwhere(ok)
    near = ii[np.argmin((lg[ok] - l_o) ** 2 + (wg[ok] - w_o) ** 2)]
    keep = lab == lab[tuple(near)]
    l, w = lg[keep], wg[keep]
    zs = w * ewz
    c = GRID / 2.0
    l4 = np.concatenate([l - c, l + c, l - c, l + c])
    w4 = np.maximum(np.concatenate([w - c, w - c, w + c, w + c]), 0.0)
    contact = w4 * ewz <= max(z_sec, 0.0) + p['z_footprint']
    q = np.vstack([np.c_[l4, w4], np.c_[l4[contact], np.zeros(int(contact.sum()))]])
    poly = q[ConvexHull(q).vertices] if len(np.unique(q, axis=0)) >= 3 else np.zeros((0, 2))
    up = zs >= p['width_z_min']
    edge = bool(l.min() <= ls[0] + GRID or l.max() >= ls[-1] - GRID or w.max() >= ws[-1] - GRID)   # the part reaches the grid border or the height cap
    return dict(girth=girth_of(l4, w4, contact), width=float(np.ptp(l[up])) if up.any() else float('nan'), height=float(zs.max()), area=float(keep.sum() * GRID * GRID),
                parts=int(n_parts), ghost_area=float((ok.sum() - keep.sum()) * GRID * GRID), edge=edge, polygon=np.round(poly, 3).tolist(), l_centre=l_o)


def measure_one(cams, masks, ms, params, pad):
    contours = [drop_border(contour_from_mask(mk), mk.shape) for mk in masks]
    hull = VisualHull(cams, [Silhouette(mk, pad=pad) for mk in masks])
    res = measure_direct(cams, None, contours, ms, params, hull=hull, bounds=False)
    H = measure_heights(cams, hull, res, ms, HeightParams())
    rec = dict(B4=dict(FL=res['FL'], FW=res['FW'], axis=res['axis'], flags=res['qc']['flags']), heights={n: dict(r) for n, r in H['planes'].items()},
               M1s=H.get('M1s'), M5s=H.get('M5s'), O=H.get('O'), D=H.get('D'), cameras=camera_features(cams, res))
    planes = ge.b4_planes(res['axis'], H)
    rec['b4_planes'] = planes
    centre = {}
    if H.get('M1s') is not None and H.get('M5s') is not None:
        centre['ball'] = 0.5 * (np.asarray(H['M1s'], float) + np.asarray(H['M5s'], float))
    if H.get('D') is not None:
        centre['ig_gb'] = np.asarray(H['D'], float)
    rec['hull_sections'] = {q: hull_section(hull, planes[tag], centre[tag], 0.0, float(res['FL']), DEFAULTS) for q, tag in PLANE_OF.items() if tag in planes and tag in centre}
    return rec


def prepare_scan_ningbo(path):
    """Ningbo STL (right foot, closed, cut flat at z = 150 mm): grounded by the spec floor rule; the shin proxy starts at the cut with the mean radius of the side wall just below it."""
    import trimesh
    m = trimesh.load(path, process=True)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces, int)
    m0 = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= float(m0['qc']['floor_offset'])
    ztop = V[:, 2].max()
    ring = V[(V[:, 2] >= ztop - 12.0) & (V[:, 2] <= ztop - 2.0)]
    c = ring[:, :2].mean(0)
    r = float(np.linalg.norm(ring[:, :2] - c, axis=1).mean())
    return V, F, 'right', (np.array([c[0], c[1], ztop]), r)


def run_sample(args):
    dataset, sid, k, path, out_dir, scale, seed0, mask_names, elev = args
    import b4_height_synth as S
    from synthetic_benchmark.render import raster_mask
    name = f'{dataset}_{sid}_{k:03d}'
    fn = os.path.join(out_dir, name + '.json')
    if os.path.exists(fn):
        return name, 'cached'
    t0 = time.time()
    try:
        seed = int(hashlib.sha256(f'{seed0}-{dataset}-{sid}-{k}'.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        V, F, side, leg = A.prepare_scan_uq(path) if dataset == 'uq' else prepare_scan_ningbo(path)
        m0 = measure_foot(V, F, footedness=side)
        V2, leg2, R, shift = S.place(V, leg, m0, rng)
        m = measure_foot(V2, F, footedness=side)
        truth = plane_truths(V2, F, m)
        size = (int(round(5712 * scale)), int(round(3213 * scale)))
        cams = S.sample_cameras(V2, m, side, rng, S.cam_cfg(elev, size, scale), scale)
        if cams is None:
            return name, 'no_cameras'
        leg_top = min(rng.uniform(380.0, 480.0), cams['top']['C'][2] - 30.0)
        Vl, Fl = S.vertical_leg(leg2[0], leg2[1], leg_top)
        Va, Fa = np.vstack([V2, Vl]), np.vstack([F, Fl + len(V2)])
        feats = [S.camera_features(cams, m)[v] for v in S.VIEWS]
        exact = [raster_mask(Va, Fa, cams[v]) for v in S.VIEWS]
        base = [A.camobj_of(cams[v]) for v in S.VIEWS]
        centre = np.array([*np.array(m['landmarks']['pternion'])[:2], 30.0])
        ms = 1 if side == 'right' else -1
        runs = {}
        for mk in mask_names:
            masks = [A.dilate(e, c, DILATE_MM[mk], centre) for e, c in zip(exact, base)]
            try:
                runs[f'C0|{mk}'] = measure_one(base, masks, ms, Params(sigma_px=0.7), 80)
            except Exception:                                                # noqa: BLE001
                runs[f'C0|{mk}'] = dict(error=traceback.format_exc())
        rec = dict(dataset=dataset, sid=f'{dataset}:{sid}', k=k, side=side, seed=seed, scale=scale, base_cameras=feats,
                   truth={'FL': m['FL'], 'FW': m['FW'], 'planes': {n: truth[n] for n in PLANES}, 'H_D': truth['H_D'], 'IH': m['IH'], 'BH': m['BH']},
                   hw_truth=dict(W=float('nan')), runs=runs, seconds=time.time() - t0)
    except Exception:                                                        # noqa: BLE001
        rec = dict(dataset=dataset, sid=f'{dataset}:{sid}', k=k, error=traceback.format_exc())
    json.dump(rec, open(fn, 'w'), default=float)
    return name, 'error' if 'error' in rec else 'ok'


def jobs_of(a):
    if a.mode == 'uq':
        man = [r for r in json.load(open(os.path.join(a.uq, 'manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok'] and (not a.sids or r['pid'] in a.sids)]
        items = [(r['pid'], os.path.join(a.uq, 'meshes', r['mesh'])) for r in man]
    else:
        fs = sorted(glob.glob(os.path.join(a.ningbo, '*.stl')), key=lambda s: int(os.path.basename(s)[:-4]))
        items = [('nb%02d' % int(os.path.basename(f)[:-4]), f) for f in fs]
        items = [x for x in items if not a.sids or x[0] in a.sids]
    return [(a.mode, sid, k, path, a.out, a.scale, a.seed, a.masks, a.elev) for sid, path in items for k in range(a.n)]


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True, choices=['uq', 'ningbo'])
    ap.add_argument('--uq', default=None)
    ap.add_argument('--ningbo', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=3, help='camera draws per scan')
    ap.add_argument('--masks', nargs='*', default=['d0', 'd1'])
    ap.add_argument('--elev', type=float, nargs=2, default=[10.0, 45.0])
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sids', nargs='*', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = jobs_of(a)
    with Pool(a.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(run_sample, jobs)):
            print(f'{i + 1}/{len(jobs)} {st}', flush=True)


if __name__ == '__main__':
    main()
