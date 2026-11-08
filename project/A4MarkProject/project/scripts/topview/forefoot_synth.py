"""Synthetic development of the top-view forefoot items (analysis plan `reports/俯视前掌指标_分析方案.md`, section 2): the UQ fBW and Ningbo scans placed and photographed
by the G-tier top camera (`b4_height_synth.py`: exact silhouette d0, dilated d1), the items measured on the rectified outline (z0 = 10 / 15 / 20 mm) against the same items on the
orthographic projection of the scan (truth).  Frame of both sides: the pternion, axis and FL of the placed scan (`measure_foot`), so that the comparison isolates the outline.
Only aggregates leave the working folder (`forefoot_synth_analyze.py`); the records per scan stay where they are written (Ningbo: internal use only).

    python scripts/topview/forefoot_synth.py --mode uq --uq <UQ_foot dir> --out <dir> [--n 2] [--workers 4]
    python scripts/topview/forefoot_synth.py --mode ningbo --ningbo <folder of the STL> --out <dir> [...]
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

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import b4_addviews_sim as A  # noqa: E402
from measurement import topview_forefoot as T  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402

Z0S = (10.0, 15.0, 20.0)


def prepare_scan_ningbo(path):
    """Ningbo STL (right foot, closed, cut flat at z = 150 mm): grounded by the spec floor rule; the shin proxy starts at the cut with the mean radius of the side wall below it."""
    import trimesh
    m = trimesh.load(path, process=True)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces, int)
    V = V.copy()
    V[:, 2] -= float(measure_foot(V, F, footedness='right')['qc']['floor_offset'])
    ztop = V[:, 2].max()
    ring = V[(V[:, 2] >= ztop - 12.0) & (V[:, 2] <= ztop - 2.0)]
    c = ring[:, :2].mean(0)
    return V, F, 'right', (np.array([c[0], c[1], ztop]), float(np.linalg.norm(ring[:, :2] - c, axis=1).mean()))


KEYS = ('HVa', 'HVm', 'QVa', 'D12', 'W80', 'W90')


def slim(r):
    return {k: r.get(k) for k in KEYS + ('flags', 'outline', 'HVm_heel', 'toe_peaks', 'hv_notch', 'qv_notch', 'chain_reach')}


def measure(rec, ortho, uvs):
    """truth and runs of one sample from its stored outlines (orthographic outline of the placed scan, top-mask contour per mask variant) and camera."""
    cam = A.camobj_of(rec['cam_top'])
    size = tuple(rec['cam_top']['image_size'])
    pt, ax, ms, FL = np.array(rec['frame']['pternion']), np.array(rec['frame']['axis']), rec['frame']['medial_sign'], rec['FL']
    truth = T.forefoot_items(ortho, pt, ax, FL, ms, heel_outline=True)
    runs = {}
    for mk, uv in uvs.items():
        uv = np.asarray(uv, float)
        xy = T.rectify(uv, cam, 15.0)                               # mask touching the image border along the forefoot chains used (at z0 = 15 mm)
        q = uv[T.rectify_mask(uv, cam, 15.0)][T.used_points(xy, pt, ax, ms, T.forefoot_items(xy, pt, ax, FL, ms))]
        clipped = bool(len(q) == 0 or q[:, 0].min() <= 1 or q[:, 1].min() <= 1 or q[:, 0].max() >= size[0] - 2 or q[:, 1].max() >= size[1] - 2)
        for z0 in Z0S:
            r = T.forefoot_items(T.rectify(uv, cam, z0), pt, ax, FL, ms)
            if clipped:
                r['flags'].append('mask_clipped')
            runs[f'{mk}|z{z0:g}'] = slim(r)
    return dict(truth=slim(truth), runs=runs)


def run_sample(args):
    dataset, sid, k, path, out_dir, scale, seed0, mask_names = args
    import b4_height_synth as S
    from synthetic_benchmark.render import raster_mask
    name = f'{dataset}_{sid}_{k:03d}'
    fn = os.path.join(out_dir, name + '.json')
    if os.path.exists(fn):
        return name, 'cached'
    t0 = time.time()
    try:
        seed = int(hashlib.sha256(f'ff-{seed0}-{dataset}-{sid}-{k}'.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        V, F, side, leg = A.prepare_scan_uq(path) if dataset == 'uq' else prepare_scan_ningbo(path)
        m0 = measure_foot(V, F, footedness=side)
        V2, leg2, R, shift = S.place(V, leg, m0, rng)
        m = measure_foot(V2, F, footedness=side)
        size = (int(round(5712 * scale)), int(round(3213 * scale)))
        cams = S.sample_cameras(V2, m, side, rng, S.cam_cfg((10.0, 45.0), size, scale), scale)
        if cams is None:
            return name, 'no_cameras'
        leg_top = min(rng.uniform(380.0, 480.0), cams['top']['C'][2] - 30.0)
        Vl, Fl = S.vertical_leg(leg2[0], leg2[1], leg_top)
        Va, Fa = np.vstack([V2, Vl]), np.vstack([F, Fl + len(V2)])
        cam = A.camobj_of(cams['top'])
        exact = raster_mask(Va, Fa, cams['top'])
        pt, ax, FL = np.array(m['landmarks']['pternion'], float), np.array(m['axis']['direction'], float), float(m['FL'])
        ms = 1 if side == 'right' else -1
        ortho = T.ortho_outline(V2, F)
        centre = np.array([*pt[:2], 30.0])
        uvs = {mk: T.mask_outline(A.dilate(exact, cam, A.DILATE_MM[mk], centre)) for mk in mask_names}
        np.savez_compressed(os.path.join(out_dir, name + '.npz'), ortho=ortho.astype(np.float32), **{f'uv_{mk}': uv.astype(np.int16) for mk, uv in uvs.items()})
        rec = dict(dataset=dataset, sid=f'{dataset}:{sid}', k=k, side=side, seed=seed, FL=FL, frame=dict(pternion=pt.tolist(), axis=ax.tolist(), medial_sign=ms), cam_top=cams['top'],
                   top_camera=dict(height=float(cam.centre[2]), tilt_deg=float(np.degrees(np.arccos(min(1.0, abs((cam.R.T @ np.array([0, 0, 1.0]))[2])))))))
        rec.update(measure(rec, ortho, uvs))
        rec['seconds'] = time.time() - t0
    except Exception:                                                        # noqa: BLE001
        rec = dict(dataset=dataset, sid=f'{dataset}:{sid}', k=k, error=traceback.format_exc())
    json.dump(rec, open(fn, 'w'), default=float)
    return name, 'error' if 'error' in rec else 'ok'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['uq', 'ningbo'])
    ap.add_argument('--uq', default=None)
    ap.add_argument('--ningbo', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--masks', nargs='*', default=['d0', 'd1'])
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sids', nargs='*', default=None)
    ap.add_argument('--recompute', action='store_true', help='re-measure the stored outlines of --out with the current item code (no rendering)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.recompute:
        n = 0
        for fn in sorted(glob.glob(os.path.join(a.out, '*.json'))):
            rec = json.load(open(fn))
            npz = fn[:-5] + '.npz'
            if 'error' in rec or not os.path.exists(npz):
                continue
            z = np.load(npz)
            rec.update(measure(rec, z['ortho'].astype(float), {k[3:]: z[k] for k in z.files if k.startswith('uv_')}))
            json.dump(rec, open(fn, 'w'), default=float)
            n += 1
        print(f'recomputed {n}')
        return
    if a.mode == 'uq':
        man = [r for r in json.load(open(os.path.join(a.uq, 'manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok'] and (not a.sids or r['pid'] in a.sids)]
        items = [(r['pid'], os.path.join(a.uq, 'meshes', r['mesh'])) for r in man]
    else:
        fs = sorted(glob.glob(os.path.join(a.ningbo, '*.stl')), key=lambda s: int(os.path.basename(s)[:-4]))
        items = [x for x in (('nb%02d' % int(os.path.basename(f)[:-4]), f) for f in fs) if not a.sids or x[0] in a.sids]
    jobs = [(a.mode, sid, k, path, a.out, a.scale, a.seed, a.masks) for sid, path in items for k in range(a.n)]
    with Pool(a.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(run_sample, jobs)):
            print(f'{i + 1}/{len(jobs)} {st}', flush=True)


if __name__ == '__main__':
    main()
