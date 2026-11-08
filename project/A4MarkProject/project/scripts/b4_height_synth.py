"""Synthetic G tier for the B4 height measurement: exact silhouettes of Foot3D Meshes scans (pose A) from sampled top / medial / lateral cameras.

For every person (and every camera draw) the scan is put on its floor (`measurement.scan_floor`), lowered by its plantar contact height, placed on the paper
frame (axis along +y, yaw +-10 degrees, centred on the sheet), given a vertical shin proxy, and rendered by three cameras of the phone-capture distribution of
the project (`synthetic_benchmark.cameras`, the side elevation range is a parameter: 10-45 degrees covers the depression angles beta of the specification).
No noise: the masks are the exact silhouettes (the upper limit of a segmentation) so that the errors are those of the method.  B4 (`measure_direct`) and the
height measurement (`direct_measure.height`) run on the masks and the result is stored next to the truth of the four planes (`measurement.section_truth`).
The same samples give the features of the girth regression R2 (B4 widths and heights instead of the scan's).

    python scripts/b4_height_synth.py --data <FootTriRecon-data> --out <dir> [--n 10] [--elev 10 45] [--extra-views ...] [--workers 4] [--sids ...]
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
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.heel_width import HeelParams, measure_heel_width  # noqa: E402
from direct_measure.height import HeightParams, measure_heights  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import load_obj  # noqa: E402
from measurement.scan_floor import put_on_floor  # noqa: E402
from measurement.section_truth import PLANES, heel_truth, plane_truths  # noqa: E402
from synthetic_benchmark.cameras import sample_intrinsics, sample_pose  # noqa: E402
from synthetic_benchmark.feet import leg_extension, leg_geometry  # noqa: E402
from synthetic_benchmark.render import raster_mask  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
PAPER = (210.0, 297.0)


def cam_cfg(elev, size, scale):
    return dict(image_size=size, f35_choices=(28.0, 29.0), pp_sigma_frac=0.003, k1_sigma=0.01, top_height_mm=(350.0, 500.0), top_tilt_max_deg=25.0,
                side_azimuth_deg=(60.0, 110.0), side_elevation_deg=tuple(elev), side_distance_mm=(350.0, 600.0), roll_deg=6.0, target_jitter_mm=15.0)


def prepare_scan(path, side):
    """Grounded scan (sole at z = 0) and the shin proxy geometry in the grounded frame: (V, F, leg (start, radius))."""
    V0, F = load_obj(path)
    Vf = V0 * 1000.0
    geo = leg_geometry(Vf)
    V, info = put_on_floor(V0)
    m0 = measure_foot(V, F, footedness=side)
    if 'medial_check_conflict' in m0['qc']['flags']:
        m0 = measure_foot(V, F, footedness=None)
    z_c = m0['qc']['floor_offset']
    V = V.copy()
    V[:, 2] -= z_c
    side = 'right' if m0['medial_sign'] > 0 else 'left'
    leg = None
    if geo is not None:
        start, axis, r = geo
        R = np.array(info['R'])
        s2 = R @ start + np.array([0.0, 0.0, info['shift_z'] - z_c])
        leg = (s2, r)
    return V, F, side, leg


def vertical_leg(start, r, height, n_seg=48):
    """Closed vertical cylinder from the ring centre `start` up to `height` (rings every <= 20 mm)."""
    z0 = start[2] - 15.0
    n_ring = max(2, int(np.ceil((height - z0) / 20.0)) + 1)
    ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    circ = np.c_[np.cos(ang), np.sin(ang), np.zeros(n_seg)]
    rings = [np.array([start[0], start[1], z0 + (height - z0) * k / (n_ring - 1)]) + r * circ for k in range(n_ring)]
    Vc = np.vstack(rings + [np.array([[start[0], start[1], z0]]), np.array([[start[0], start[1], height]])])
    c0, c1 = n_ring * n_seg, n_ring * n_seg + 1
    Fc = []
    for k in range(n_ring - 1):
        for i in range(n_seg):
            j = (i + 1) % n_seg
            p, q = k * n_seg, (k + 1) * n_seg
            Fc += [[p + i, p + j, q + j], [p + i, q + j, q + i]]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        Fc += [[c0, j, i], [c1, (n_ring - 1) * n_seg + i, (n_ring - 1) * n_seg + j]]
    return Vc, np.array(Fc)


def place(V, leg, m, rng, yaw_deg=10.0, dx=10.0, dy=8.0):
    """Rotate about z such that the foot axis (pternion -> toe 2) points to +y (+- yaw), centre the foot on the sheet. Returns (V', leg', R, shift)."""
    ax = np.array(m['axis']['direction'])
    yaw = np.radians(rng.uniform(-1, 1) * yaw_deg)
    target = np.array([np.sin(yaw), np.cos(yaw)])
    ang = np.arctan2(target[1], target[0]) - np.arctan2(ax[1], ax[0])
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    pt = np.array(m['landmarks']['pternion']) @ R.T
    ac = np.array(m['landmarks']['acropodion']) @ R.T
    mid = 0.5 * (pt + ac)
    shift = np.array([PAPER[0] / 2 + rng.uniform(-1, 1) * dx - mid[0], PAPER[1] / 2 + rng.uniform(-1, 1) * dy - mid[1], 0.0])
    V2 = V @ R.T + shift
    leg2 = None if leg is None else (leg[0] @ R.T + shift, leg[1])
    return V2, leg2, R, shift


def sample_cameras(V, m_placed, side, rng, cfg, scale):
    """Three cameras (top, medial, lateral) with shared intrinsics, rejecting draws that cut the foot."""
    ax = np.array(m_placed['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    medial = -perp if side == 'left' else perp
    low = V[V[:, 2] <= 80.0]
    centre = np.array([*low[:, :2].mean(0), 0.0])
    for _ in range(50):
        intr = sample_intrinsics(rng, cfg)
        cams = {}
        for v in VIEWS:
            cam = dict(intr)
            cam.update(sample_pose(v, centre, ax, medial, rng, cfg))
            cams[v] = cam
        ok = True
        Wd, Hd = intr['image_size']
        Vh = V[V[:, 2] <= 120.0]
        for v in VIEWS:
            R, t, K = np.asarray(cams[v]['R']), np.asarray(cams[v]['t']), np.asarray(intr['K'])
            Xc = Vh @ R.T + t
            if (Xc[:, 2] <= 0).any():
                ok = False
                break
            uv = Xc[:, :2] / Xc[:, 2:3]
            uv = uv * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])
            if uv[:, 0].min() < 25 or uv[:, 1].min() < 25 or uv[:, 0].max() > Wd - 25 or uv[:, 1].max() > Hd - 25:
                ok = False
                break
        if ok:
            return cams
    return None


def camera_features(cams, m_placed):
    """Elevation, azimuth (0 = toe side, +90 = left of the axis) and distance of every camera as seen from the middle of the foot at 30 mm height."""
    ax = np.array(m_placed['axis']['direction'])
    pt = np.array(m_placed['landmarks']['pternion'])
    mid = pt + np.array([*ax, 0.0]) * 0.5 * m_placed['FL']
    mid[2] = 30.0
    out = {}
    for v, c in cams.items():
        C = -np.asarray(c['R']).T @ np.asarray(c['t'])
        d = C - mid
        out[v] = dict(elevation_deg=float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))),
                      azimuth_deg=float(np.degrees(np.arctan2(d[:2] @ np.array([-ax[1], ax[0]]), d[:2] @ ax))), distance=float(np.linalg.norm(d)))
    return out


def run_one(args):
    sid, k, path, side0, out_dir, elev, scale, seed0, extra = args
    name = f'{sid}_{k:03d}'
    fn = os.path.join(out_dir, name + '.json')
    old = None
    if os.path.exists(fn):
        if extra != 'fill_hw':
            return name, 'cached'
        old = json.load(open(fn))
        if 'error' in old or 'hw' in old:
            return name, 'cached'
    t0 = time.time()
    try:
        seed = int(hashlib.sha256(f'{seed0}-{sid}-{k}'.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        V, F, side, leg = prepare_scan(path, side0)
        m0 = measure_foot(V, F, footedness=side)
        V2, leg2, R, shift = place(V, leg, m0, rng)
        m = measure_foot(V2, F, footedness=side)
        truth = plane_truths(V2, F, m)
        size = (int(round(5712 * scale)), int(round(3213 * scale)))
        cfg = cam_cfg(elev, size, scale)
        cams = sample_cameras(V2, m, side, rng, cfg, scale)
        if cams is None:
            return name, 'no_cameras'
        leg_top = min(rng.uniform(380.0, 480.0), cams['top']['C'][2] - 30.0)
        Vl, Fl = vertical_leg(leg2[0], leg2[1], leg_top) if leg2 is not None else (np.zeros((0, 3)), np.zeros((0, 3), int))
        Va = np.vstack([V2, Vl]) if len(Vl) else V2
        Fa = np.vstack([F, Fl + len(V2)]) if len(Vl) else F
        masks = [raster_mask(Va, Fa, cams[v]) for v in VIEWS]
        camobj = [Camera(np.array(cams[v]['K'], float), np.array(cams[v]['dist'], float), np.array(cams[v]['R'], float), np.array(cams[v]['t'], float), tuple(cams[v]['image_size'])) for v in VIEWS]
        contours = [drop_border(contour_from_mask(mk), mk.shape) for mk in masks]
        ms = 1 if side == 'right' else -1
        hull = VisualHull(camobj, [Silhouette(mk, pad=80) for mk in masks])
        res = measure_direct(camobj, None, contours, ms, Params(sigma_px=0.7), hull=hull, bounds=False)
        hp = HeightParams()
        H = measure_heights(camobj, hull, res, ms, hp)
        # the same measurement with the stations of the truth (axis, pternion, FL of the scan): separates the height method from the FL / axis errors of B4
        res_o = dict(axis=m['axis']['direction'], pternion=m['landmarks']['pternion'], acropodion=m['landmarks']['acropodion'], FL=m['FL'])
        Ho = measure_heights(camobj, hull, res_o, ms, hp)
        hwp = HeelParams()
        hw_n = measure_heel_width(camobj, hull, res, ms, hwp)
        hw_o = measure_heel_width(camobj, hull, res_o, ms, hwp)
        hw_t = heel_truth(V2, F, m)
        rec = dict(sid=sid, k=k, side=side, seed=seed, scale=scale, cameras=camera_features(cams, m), truth={'FL': m['FL'], 'FW': m['FW'], 'planes': {n: truth[n] for n in PLANES}, 'H_D': truth['H_D'], 'IH': m['IH'], 'BH': m['BH']},
                   B4=dict(FL=res['FL'], FW=res['FW'], axis=res['axis'], flags=res['qc']['flags']), heights={n: dict(r) for n, r in H['planes'].items()}, heights_oracle={n: dict(r) for n, r in Ho['planes'].items()},
                   M1s=H.get('M1s'), M5s=H.get('M5s'), hw=hw_n, hw_oracle=hw_o, hw_truth=hw_t, seconds=time.time() - t0)
        if old is not None:
            old.update(hw=hw_n, hw_oracle=hw_o, hw_truth=hw_t)
            rec = old
    except Exception:                                                  # noqa: BLE001
        rec = dict(sid=sid, k=k, error=traceback.format_exc())
    json.dump(rec, open(fn, 'w'), default=float)
    return name, 'error' if 'error' in rec else 'ok'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=10, help='camera draws per person')
    ap.add_argument('--elev', type=float, nargs=2, default=[10.0, 45.0], help='side camera elevation range (degrees)')
    ap.add_argument('--scale', type=float, default=0.5, help='image scale against the 5712 x 3213 phone frame')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sids', nargs='*', default=None)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--fill-hw', action='store_true', help='add the heel-width entries to samples made before they existed (same seeds, same cameras)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.data, 'Foot3D/Meshes/V1/foot3d_slice.json')))['data']
    jobs = []
    for r in meta:
        if r['Scan ID'] != 'A' or r['Foot ID'] in a.exclude or (a.sids and r['Foot ID'] not in a.sids):
            continue
        path = os.path.join(a.data, f"Foot3D/Meshes/V1/Meshes_sliced/{r['Foot ID']}/A/{r['Foot ID']}-A.obj")
        if not os.path.exists(path):
            continue
        for k in range(a.n):
            jobs.append((r['Foot ID'], k, path, r['footedness'].lower(), a.out, a.elev, a.scale, a.seed, 'fill_hw' if a.fill_hw else None))
    with Pool(a.workers) as pool:
        for i, (name, st) in enumerate(pool.imap_unordered(run_one, jobs)):
            print(f'{i + 1}/{len(jobs)} {name} {st}', flush=True)


if __name__ == '__main__':
    main()
