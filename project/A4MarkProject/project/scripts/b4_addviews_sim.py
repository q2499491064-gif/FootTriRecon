"""Task 5d: render simulation of added views for the B4 direct measurement (FL / FW, heights, heel width) and, through the regression of
`girth_regression_r2.py`, the girth.

Three bases, the same view sets and mask variants:
  uq    the synthetic G tier on the UQ standing foot scans (`uq_foot_prepare.py` meshes, full-body-weight scans by default; the lower-leg stub of the scan, capped at 125 mm, is
        continued by the vertical shin proxy of the G tier; same cameras and seeds rule as `g`, person key = UQ person id).
  g     the synthetic G tier (Foot3D Meshes pose A, `b4_height_synth.py`: top / medial / lateral phone cameras, shin proxy, exact silhouettes).  The base cameras of a sample
        are the ones of the G tier (same seed), so the base set reproduces the stored sample.
  f3d   the 14 Foot3D Multiview scans (scan silhouettes, the dataset cameras of the C2 three-view subsets, intrinsics 480 x 640).  The dataset has no view below about 16 deg
        elevation, the added views are synthetic cameras with the intrinsics and the distance of the case.

View sets (the base 3 views plus):  L = one low side view (azimuth 65-105 deg to the side, elevation 10-15 deg, on the side whose base camera is higher), F = front-oblique
(toe side: azimuth +-20..45 deg from the foot axis, elevation 25-40 deg), R = rear-oblique (heel side: azimuth +-135..160 deg, elevation 25-40 deg).  The cameras of every added view
come from an own random stream of the sample, so the L camera is the same in every set that contains it.

Mask variants: d0 = exact silhouette (the upper limit of a segmentation), d1 / d2 = every mask dilated by 1.2 / 2.4 mm measured at the camera distance (about 1 / 2 px at the
Foot3D Multiview scale, where the unrefined SAM masks of the C5 chain are 1.0-1.4 mm too fat per side).  Nothing else is perturbed; B4 (`measure_direct`), the heights
(`measure_heights`) and the heel width (`measure_heel_width`) run per (set, variant) and are stored next to the truth of the planes (`measurement.section_truth`).

    python scripts/b4_addviews_sim.py --mode g --data <FootTriRecon-data> --out <dir> [--n 5] [--workers 4] [--sets C0 L F R LR LF FR LFR] [--masks d0 d1]
    python scripts/b4_addviews_sim.py --mode uq --uq <dir with manifest.json and meshes/> --out <dir> [--loading fBW] [--n 3] [--sets ...] [--masks d0 d1]
    python scripts/b4_addviews_sim.py --mode f3d --data <FootTriRecon-data> --c2 <results_c2.json> --out <dir> [--masks d0 d1 d2]
"""
import argparse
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

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.heel_width import HeelParams, measure_heel_width  # noqa: E402
from direct_measure.height import HeightParams, camera_features, measure_heights  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.section_truth import PLANES, heel_truth, plane_truths  # noqa: E402
from synthetic_benchmark.cameras import look_at, roll  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402

SETS = {'C0': (), 'L': ('L',), 'F': ('F',), 'R': ('R',), 'LR': ('L', 'R'), 'LF': ('L', 'F'), 'FR': ('F', 'R'), 'LFR': ('L', 'F', 'R')}
# elevation sweep of the low side view: L<c> = the L view with the elevation drawn from c +- 2.5 deg (same azimuth, distance and aim as L; only the elevation differs)
SWEEP = (10, 15, 20, 25, 30, 35)
SETS.update({f'L{c}': (f'L{c}',) for c in SWEEP})
# B = a low view from behind the heel (azimuth 170-190 deg, elevation 8-14 deg): the heel width is then the width of the silhouette at the image rows of the heel
SETS.update({'B': ('B',), 'LB': ('L', 'B'), 'LFB': ('L', 'F', 'B')})
DILATE_MM = {'d0': 0.0, 'd1': 1.2, 'd2': 2.4}
# azimuth (deg, from the toe side of the axis; the sign is drawn) and elevation (deg) ranges of the added views; the distance is the one of the base side cameras
VIEW_SPEC = {'L': dict(az=(65.0, 105.0), el=(10.0, 15.0), side='higher'), 'F': dict(az=(20.0, 45.0), el=(25.0, 40.0), side='random'),
             'R': dict(az=(135.0, 160.0), el=(25.0, 40.0), side='random')}
VIEW_SPEC['B'] = dict(az=(170.0, 190.0), el=(8.0, 14.0), side='random')
VIEW_SPEC.update({f'L{c}': dict(az=(65.0, 105.0), el=(c - 2.5, c + 2.5), side='higher') for c in SWEEP})
MARGIN_PX = 25.0


def stream(seed, tag):
    return np.random.default_rng(int(hashlib.sha256(f'{seed}-{tag}'.encode()).hexdigest()[:8], 16))


def project_all(X, K, dist, R, t):
    Xc = X @ R.T + t
    if (Xc[:, 2] <= 1.0).any():
        return None
    xn = Xc[:, :2] / Xc[:, 2:3]
    r2 = (xn ** 2).sum(1, keepdims=True)
    xn = xn * (1 + dist[0] * r2)
    return xn * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])


def foot_in_frame(V, K, dist, R, t, size):
    uv = project_all(V[V[:, 2] <= 120.0], K, dist, R, t)
    if uv is None:
        return False
    return not (uv[:, 0].min() < MARGIN_PX or uv[:, 1].min() < MARGIN_PX or uv[:, 0].max() > size[0] - MARGIN_PX or uv[:, 1].max() > size[1] - MARGIN_PX)


def extra_camera(name, V, m, base_feats, intr, dist_range, seed, roll_deg=6.0, jitter=15.0, tries=40):
    """One added camera (dict K, dist, image_size, R, t, C, spec) or None.  `base_feats`: camera features (elevation, azimuth: 0 = toe side, +90 = the +perp side) of the base cameras."""
    spec = VIEW_SPEC[name]
    rng = stream(seed, 'view-' + name[0])                       # the L family shares the random stream
    ax = np.array(m['axis']['direction'], float)
    perp = np.array([-ax[1], ax[0]])
    pt = np.array(m['landmarks']['pternion'], float)
    mid = np.array([*(pt[:2] + 0.5 * m['FL'] * ax), 30.0])
    K, dist, size = np.array(intr['K'], float), np.array(intr['dist'], float), tuple(intr['image_size'])
    up = np.array([0.0, 0.0, 1.0])
    for _ in range(tries):
        if spec['side'] == 'higher':                                          # the side whose base cameras are higher (a side without a base camera counts as infinitely high)
            e_side = {}
            for s_ in (1.0, -1.0):
                el_s = [f['elevation_deg'] for f in base_feats if s_ * np.sin(np.radians(f['azimuth_deg'])) > 0.5]
                e_side[s_] = min(el_s) if el_s else 90.0
            sgn = 1.0 if e_side[1.0] >= e_side[-1.0] else -1.0
        else:
            sgn = float(rng.choice([-1.0, 1.0]))
        az = np.radians(sgn * rng.uniform(*spec['az']))
        el = np.radians(rng.uniform(*spec['el']))
        d = rng.uniform(*dist_range)
        target = mid + np.array([*rng.normal(0, jitter, 2), 0.0])
        horiz = np.array([*(np.cos(az) * ax + np.sin(az) * perp), 0.0])
        C = target + d * (np.cos(el) * horiz + np.sin(el) * up)
        R, t = look_at(C, target, up)
        R, t = roll(R, t, np.radians(rng.normal(0, roll_deg)))
        # the foot must stay in the frame: move the camera away when it does not
        for _grow in range(12):
            if foot_in_frame(V, K, dist, R, t, size):
                return dict(K=K.tolist(), dist=dist.tolist(), image_size=list(size), R=R.tolist(), t=t.tolist(), C=C.tolist(), spec=dict(az=float(np.degrees(az)), el=float(np.degrees(el)), d=float(d)))
            C = target + (C - target) * 1.08
            R, t = look_at(C, target, up)
            R, t = roll(R, t, np.radians(rng.normal(0, roll_deg)))
    return None


def camobj_of(c):
    return Camera(np.array(c['K'], float), np.array(c['dist'], float), np.array(c['R'], float), np.array(c['t'], float), tuple(c['image_size']))


def dilate(mask, cam, mm, centre):
    if mm <= 0:
        return mask
    d = float(np.linalg.norm(cam.centre - centre))
    r = max(1, int(round(mm / (d / cam.K[0, 0]))))
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def measure_set(cams, masks, ms, params, pad, with_hw=True):
    contours = [drop_border(contour_from_mask(mk), mk.shape) for mk in masks]
    hull = VisualHull(cams, [Silhouette(mk, pad=pad) for mk in masks])
    res = measure_direct(cams, None, contours, ms, params, hull=hull, bounds=False)
    hp = HeightParams()
    H = measure_heights(cams, hull, res, ms, hp)
    rec = dict(B4=dict(FL=res['FL'], FW=res['FW'], axis=res['axis'], flags=res['qc']['flags']), heights={n: dict(r) for n, r in H['planes'].items()}, M1s=H.get('M1s'), M5s=H.get('M5s'),
               cameras=camera_features(cams, res))
    if with_hw:
        hw = measure_heel_width(cams, hull, res, ms, HeelParams())
        hw.pop('profile', None)
        rec['hw'] = hw
    return rec


def run_sets(cams_base, extras, masks_by_cam, centre, sets, mask_names, ms, params, pad):
    """Runs: {'<set>|<mask>': record}.  cams_base: list of Camera (top, medial, lateral); extras: {name: Camera}; masks_by_cam: {key: exact mask} for 'b0','b1','b2' and the extras."""
    runs = {}
    for sname in sets:
        add = SETS[sname]
        if any(a not in extras for a in add):
            continue
        keys = ['b0', 'b1', 'b2'] + list(add)
        cams = list(cams_base) + [extras[a] for a in add]
        for mk in mask_names:
            masks = [dilate(masks_by_cam[k], c, DILATE_MM[mk], centre) for k, c in zip(keys, cams)]
            try:
                r = measure_set(cams, masks, ms, params, pad)
                r['views'] = [k for k in keys]
            except Exception:                                                # noqa: BLE001
                r = dict(error=traceback.format_exc())
            runs[f'{sname}|{mk}'] = r
    return runs


# ----------------------------------------------------------------------------------------------------------------------------------------------------------- G tier

def prepare_scan_uq(path):
    """UQ scan (binary PLY of `uq_foot_prepare.py`, a right foot, sole at z ~ 0, lower-leg stub capped at z = 125 mm) in the grounded frame and the shin proxy start:
    (V, F, 'right', (centre of the stub ring, mean radius)).  The G tier continues the stub by `vertical_leg`."""
    V, F = read_ply_binary(path)
    m0 = measure_foot(V, F, footedness='right')
    z_c = m0['qc']['floor_offset']
    V = V.copy()
    V[:, 2] -= z_c
    ztop = V[:, 2].max()
    ring = V[V[:, 2] >= ztop - 8.0]
    c = ring[:, :2].mean(0)
    r = float(np.linalg.norm(ring[:, :2] - c, axis=1).mean())
    return V, F, 'right', (np.array([c[0], c[1], ztop]), r)


def run_g(args):
    sid, k, path, side0, out_dir, scale, seed0, sets, mask_names, elev = args
    import b4_height_synth as S
    from synthetic_benchmark.render import raster_mask
    name = f'{sid}_{k:03d}'
    fn = os.path.join(out_dir, name + '.json')
    if os.path.exists(fn):
        return name, 'cached'
    t0 = time.time()
    try:
        seed = int(hashlib.sha256(f'{seed0}-{sid}-{k}'.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        V, F, side, leg = prepare_scan_uq(path) if path.endswith('.ply') else S.prepare_scan(path, side0)
        m0 = measure_foot(V, F, footedness=side)
        V2, leg2, R, shift = S.place(V, leg, m0, rng)
        m = measure_foot(V2, F, footedness=side)
        truth = plane_truths(V2, F, m)
        size = (int(round(5712 * scale)), int(round(3213 * scale)))
        cfg = S.cam_cfg(elev, size, scale)
        cams = S.sample_cameras(V2, m, side, rng, cfg, scale)
        if cams is None:
            return name, 'no_cameras'
        leg_top = min(rng.uniform(380.0, 480.0), cams['top']['C'][2] - 30.0)
        Vl, Fl = S.vertical_leg(leg2[0], leg2[1], leg_top) if leg2 is not None else (np.zeros((0, 3)), np.zeros((0, 3), int))
        Va = np.vstack([V2, Vl]) if len(Vl) else V2
        Fa = np.vstack([F, Fl + len(V2)]) if len(Vl) else F
        base_feats = S.camera_features(cams, m)
        feats = [base_feats[v] for v in S.VIEWS]
        intr = {k_: cams['top'][k_] for k_ in ('K', 'dist', 'image_size')}
        extras_d = {}
        for a in {x for s in sets for x in SETS[s]}:
            c = extra_camera(a, V2, m, feats, intr, (350.0, 600.0), seed)
            if c is not None:
                extras_d[a] = c
        masks_by_cam = {key: raster_mask(Va, Fa, cams[v]) for key, v in zip(('b0', 'b1', 'b2'), S.VIEWS)}
        for a, c in extras_d.items():
            masks_by_cam[a] = raster_mask(Va, Fa, c)
        base = [camobj_of(cams[v]) for v in S.VIEWS]
        extras = {a: camobj_of(c) for a, c in extras_d.items()}
        centre = np.array([*np.array(m['landmarks']['pternion'])[:2], 30.0])
        ms = 1 if side == 'right' else -1
        runs = run_sets(base, extras, masks_by_cam, centre, sets, mask_names, ms, Params(sigma_px=0.7), 80)
        rec = dict(sid=sid, k=k, side=side, seed=seed, scale=scale, base_cameras=feats, extra_cameras={a: c['spec'] for a, c in extras_d.items()},
                   truth={'FL': m['FL'], 'FW': m['FW'], 'planes': {n: truth[n] for n in PLANES}, 'H_D': truth['H_D'], 'IH': m['IH'], 'BH': m['BH']}, hw_truth=heel_truth(V2, F, m), runs=runs,
                   seconds=time.time() - t0)
    except Exception:                                                        # noqa: BLE001
        rec = dict(sid=sid, k=k, error=traceback.format_exc())
    json.dump(rec, open(fn, 'w'), default=float)
    return name, 'error' if 'error' in rec else 'ok'


# ----------------------------------------------------------------------------------------------------------------------------------------------------------- Foot3D Multiview

def run_f3d(args):
    data, sid, side, out_dir, floor, sets, mask_names = args
    from b4_eval_foot3d import camera_from_entry, canonical, render_mesh_mask
    from measurement.objio import gt_root, load_obj
    fn = os.path.join(out_dir, f'{sid}.json')
    if os.path.exists(fn):
        return sid, 'cached'
    t0 = time.time()
    try:
        b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
        cams0 = [camera_from_entry(cam_all[i]) for i in ids]
        V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
        V = V * 1000.0
        cams, delta = canonical(cams0, floor)
        V = V - delta
        m = measure_foot(V, F, footedness=side)
        truth = plane_truths(V, F, m)
        ms = 1 if side == 'right' else -1
        feats = camera_features(cams, dict(axis=m['axis']['direction'], pternion=m['landmarks']['pternion'], FL=m['FL']))
        seed = int(hashlib.sha256(f'f3d-{sid}'.encode()).hexdigest()[:8], 16)
        k_ = cams[0].K
        intr = dict(K=k_.tolist(), dist=[0.0] * 5, image_size=list(cams[0].size))
        dists = [f['distance'] for f in feats]
        dist_range = (0.9 * min(dists), 1.1 * max(dists))
        extras_d = {}
        for a in {x for s in sets for x in SETS[s]}:
            c = extra_camera(a, V, m, feats, intr, dist_range, seed)
            if c is not None:
                extras_d[a] = c
        masks_by_cam = {key: render_mesh_mask(V, F, cams[i]) for i, key in enumerate(('b0', 'b1', 'b2'))}
        for a, c in extras_d.items():
            masks_by_cam[a] = render_mesh_mask(V, F, camobj_of(c))
        extras = {a: camobj_of(c) for a, c in extras_d.items()}
        centre = np.array([*np.array(m['landmarks']['pternion'])[:2], 30.0])
        from b4_eval_foot3d import BOX
        runs = run_sets(cams, extras, masks_by_cam, centre, sets, mask_names, ms, Params(box=BOX, sigma_px=0.7), 60)
        rec = dict(sid=sid, side=side, base_cameras=feats, extra_cameras={a: c['spec'] for a, c in extras_d.items()},
                   truth=dict(FL=m['FL'], FW=m['FW'], planes={n: truth[n] for n in PLANES}, H_D=truth['H_D'], IH=m['IH'], BH=m['BH']), hw_truth=heel_truth(V, F, m), runs=runs, seconds=time.time() - t0)
    except Exception:                                                        # noqa: BLE001
        rec = dict(sid=sid, error=traceback.format_exc())
    json.dump(rec, open(fn, 'w'), default=float)
    return sid, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['g', 'f3d', 'uq'])
    ap.add_argument('--data', default=None)
    ap.add_argument('--uq', default=None, help='uq: directory with manifest.json and meshes/ (UQ_foot of the data repository)')
    ap.add_argument('--loading', default='fBW', choices=['fBW', 'mBW'])
    ap.add_argument('--c2', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5, help='g: camera draws per person (the first n of the G tier)')
    ap.add_argument('--elev', type=float, nargs=2, default=[10.0, 45.0])
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sids', nargs='*', default=None)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--sets', nargs='*', default=['C0', 'L', 'F', 'R', 'LR', 'LF', 'FR', 'LFR'], help='view sets; the elevation sweep sets are L10 L15 L20 L25 L30 L35')
    ap.add_argument('--masks', nargs='*', default=['d0', 'd1'])
    ap.add_argument('--floor', type=float, default=4.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == 'uq':
        man = [r for r in json.load(open(os.path.join(a.uq, 'manifest.json'))) if r['loading'] == a.loading and r['qc_ok'] and r['pid'] not in a.exclude and (not a.sids or r['pid'] in a.sids)]
        jobs = [(r['pid'], k, os.path.join(a.uq, 'meshes', r['mesh']), 'right', a.out, a.scale, a.seed, a.sets, a.masks, a.elev) for r in man for k in range(a.n)]
        fn, args = run_g, jobs
    elif a.mode == 'g':
        meta = json.load(open(os.path.join(a.data, 'Foot3D/Meshes/V1/foot3d_slice.json')))['data']
        jobs = []
        for r in meta:
            if r['Scan ID'] != 'A' or r['Foot ID'] in a.exclude or (a.sids and r['Foot ID'] not in a.sids):
                continue
            path = os.path.join(a.data, f"Foot3D/Meshes/V1/Meshes_sliced/{r['Foot ID']}/A/{r['Foot ID']}-A.obj")
            if os.path.exists(path):
                jobs += [(r['Foot ID'], k, path, r['footedness'].lower(), a.out, a.scale, a.seed, a.sets, a.masks, a.elev) for k in range(a.n)]
        fn, args = run_g, jobs
    else:
        rows = {r['sid']: r for r in json.load(open(a.c2, encoding='utf-8'))['rows']}
        args = [(a.data, sid, r['footedness_inferred'], a.out, a.floor, a.sets, a.masks) for sid, r in sorted(rows.items()) if not a.sids or sid in a.sids]
        fn = run_f3d
    with Pool(a.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(fn, args)):
            print(f'{i + 1}/{len(args)} {st}', flush=True)


if __name__ == '__main__':
    main()
