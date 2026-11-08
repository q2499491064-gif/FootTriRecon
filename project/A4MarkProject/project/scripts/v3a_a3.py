"""v3 part A, A3: geometric corroboration, the heights of the points that generate the rear silhouette edge (paper claim C3: observability of the pternion).

For every (scan, group) pair that `v3a_runs.py` draws (same seed, same placement rule) the three exact silhouettes of the chain frame tier are rendered, and for each side view
(medial, lateral) the rear contour pixels are attributed to the mesh point that generates them (the silhouette-edge point of the mesh that projects within 0.75 px,
the nearest to the camera when several).  Rear = contour pixels whose ray passes within 60 mm of the scan's true pternion and whose closest approach to it lies within
15 mm (along the true axis) of the rearmost such point.  Per view and render, the four quantities of the plan:

  1. the minimum, the median and the 10th percentile of the generator heights;
  2. the angle between the sight line to the pternion and the surface normal there (90 deg: grazing, the condition for an edge point);
  3. whether the pternion lies on the silhouette edge (its projection within 0.5 mm of the contour);
  4. the camera position along the foot axis relative to the pternion, delta (positive: in front of the heel).

The truth of the scan (axis, pternion) is used here because A3 is a statement about the geometry of the mesh, not an estimate.

    python scripts/v3a_a3.py --data <data repo> --out <dir> [--workers 4] [--kinds ...]
"""
import argparse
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
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_render as R  # noqa: E402
from b4_height_synth import vertical_leg  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from v3a_runs import edge_generators, load_mesh, mesh_list, choose_groups, signed_distance_px, vertex_normal_at  # noqa: E402

NEAR_MM = 60.0
WINDOW_MM = 15.0
STEP = 4


def a3_view(V, F, cd, cam, mask, pt, a, fl):
    c = drop_border(contour_from_mask(mask), mask.shape)
    out = dict(delta_mm=float((cam.centre[:2] - pt[:2]) @ a))
    d = cam.rays(c)
    C = cam.centre
    tt = (pt - C) @ d.T
    P = C[None, :] + tt[:, None] * d
    dist = np.linalg.norm(P - pt[None, :], axis=1)
    sP = (P[:, :2] - pt[:2]) @ a
    near = dist <= NEAR_MM
    if near.any():
        keep = near & (sP <= sP[near].min() + WINDOW_MM)
        g = edge_generators(V, F, cd, c[keep][::STEP])
        z = g[np.isfinite(g[:, 0]), 2]
        out.update(n_gen=int(len(z)), n_rear=int(keep[::1].sum() // STEP), z_min=float(z.min()) if len(z) else None, z_median=float(np.median(z)) if len(z) else None,
                   z_p10=float(np.percentile(z, 10)) if len(z) else None, z_p90=float(np.percentile(z, 90)) if len(z) else None,
                   share_in_cap=float(np.mean(z <= 0.2 * fl)) if len(z) else None)
    npt = vertex_normal_at(V, F, pt)
    dd = pt - C
    dc = float(np.linalg.norm(dd))
    out['angle_deg'] = float(np.degrees(np.arccos(np.clip(-(dd / dc) @ npt, -1.0, 1.0))))
    uvp, depth = cam.project(pt[None, :])
    out['edge_dist_mm'] = float(abs(signed_distance_px(mask, uvp[0])) * depth[0] / cam.f)
    out['on_edge'] = bool(out['edge_dist_mm'] <= 0.5)
    return out


def process(job):
    data, kind, mid, spec, out_dir, seed = job
    fn = os.path.join(out_dir, kind, mid + '.json')
    if os.path.exists(fn):
        return mid, 'cached'
    t0 = time.time()
    try:
        groups = R.load_groups(data)
        V0, F0, leg0 = load_mesh(spec)
        chosen, _ = choose_groups(mid, kind, V0, F0, leg0, groups, seed)
        recs = []
        for g, pl in chosen:
            cams_d = R.tier_cameras(groups[g]['cams'], 'frame')
            cams = [R.to_camera(c) for c in cams_d]
            rng = R.stream(seed, kind, mid, g, 'leg')
            top_z = float(cams[0].centre[2])
            leg_top = min(rng.uniform(*R.LEG_TOP_MM), top_z - 30.0)
            Vl, Fl = vertical_leg(pl['leg'][0], pl['leg'][1], leg_top) if pl['leg'] is not None and leg_top > pl['leg'][0][2] + 20.0 else (np.zeros((0, 3)), np.zeros((0, 3), int))
            Va = np.vstack([pl['V'], Vl]) if len(Vl) else pl['V']
            Fa = np.vstack([pl['F'], Fl + len(pl['V'])]) if len(Vl) else pl['F']
            a = np.asarray(pl['axis'], float)
            a = a / np.linalg.norm(a)
            views = {}
            for vi, name in enumerate(R.VIEWS):
                if vi == 0:
                    continue
                mk, _ = R.exact_mask(Va, Fa, cams_d[vi], R.TIERS['frame']['S'])
                views[name] = a3_view(pl['V'], pl['F'], cams_d[vi], cams[vi], mk, pl['pternion'], a, pl['FL'])
            recs.append(dict(group=g, foot=pl['foot'], FL=pl['FL'], pternion_z=float(pl['pternion'][2]), views=views))
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        json.dump(dict(kind=kind, mesh=mid, renders=recs, seconds=time.time() - t0), open(fn, 'w'), default=float)
        return mid, f'ok {len(recs)} {time.time() - t0:.0f}s'
    except Exception:                                                            # noqa: BLE001
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        json.dump(dict(kind=kind, mesh=mid, error=traceback.format_exc()), open(fn, 'w'))
        return mid, 'error'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', nargs='+', default=['uq_fBW', 'uq_mBW', 'f3d_A', 'f3d_mv'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    jobs = [(a.data, kind, mid, spec, a.out, a.seed) for kind in a.kinds for mid, spec in mesh_list(a.data, kind)]
    if a.limit:
        jobs = jobs[:a.limit]
    with Pool(a.workers) as pool:
        for i, (mid, st) in enumerate(pool.imap_unordered(process, jobs)):
            print(f'{i + 1}/{len(jobs)} {mid} {st}', flush=True)


if __name__ == '__main__':
    main()
