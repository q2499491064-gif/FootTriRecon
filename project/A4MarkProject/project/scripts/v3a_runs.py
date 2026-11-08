"""v3 part A (render experiment of the heel support-function prior), step 1: renders, B4 end points, observations, truth, edge generators.

For every scan of a set (UQ fBW / mBW, Foot3D pose A, Foot3D Multiview ground-truth meshes) five capture groups are drawn at random (seed 0) from the pool
of 23 real groups (C5 12, P01 new batch 7, P02 4: top / medial / lateral camera extrinsics only), the scan is placed in the frame of the group
(`v3a_render.place`, with the smallest re-centring shift that keeps the foot in all three frames), and both resolution tiers are rendered with exact silhouettes
and correlated edge jitter.  On the jittered masks B4 (`measure_direct`, `end_mode='spec'`, no bounds, no Monte Carlo) gives the tangent-sphere end points
(the current B4) and the end points by the specification's heights on the hull (the failed control) in one run.  Everything a later step needs is kept:

  json   per run: placement, B4 axis / sphere / spec end, errors against the scan pternion measured along the B4 axis, hull features of candidate 2, geometric
         corroboration quantities A3 (heights of the edge generators on the mesh, angle between sight line and pternion normal, pternion on an edge, camera position
         along the axis)
  npz    per run: the support function h(n) of the translation-normalised heel cap in the frame of the B4 axis (625 values), the rear contour pixels of every view
         (pixel, arc length, closest-approach point of the ray to the heel sphere centre along the axis and distance to it), for the conditioning of candidate 1

    python scripts/v3a_runs.py --data <data repo> --out <dir> --kinds uq_fBW uq_mBW f3d_A f3d_mv [--workers 4] [--tag main] [--noise 1.0 --corr 15] [--cone] [--stride 1]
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
from scipy.spatial import cKDTree  # noqa: E402

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_render as R  # noqa: E402
from b4_addviews_sim import prepare_scan_uq  # noqa: E402
from b4_height_synth import prepare_scan, vertical_leg  # noqa: E402
from direct_measure import heel_support as HS  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull, extreme_along  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from synthetic_benchmark.render import sample_silhouette, silhouette_edges  # noqa: E402

BOX = ((-40.0, 250.0), (-40.0, 340.0))
N_GROUPS = 5
SHIFT_MAX_AXIAL, SHIFT_MAX_LATERAL = 30.0, 15.0        # mm, the re-centring that keeps the foot in the frames
SIGMA_B4_PX = 1.0                                       # sigma_px of the B4 parameters on the renders (the jitter amplitude)
OBS_SELECT_MM = 25.0                                    # rear contour pixels kept for the conditioning: within this many mm (along the axis) of the rearmost
OBS_STEP = 4                                            # every 4th point of the 1/4-pixel contour: one per pixel of arc length
Z_FEATURES = (12.0, 20.0, 30.0)                         # hull rear position heights (candidate 2)
W_FEATURES = (5.0, 15.0, 25.0)                          # heel widths at these heights, 20 mm in front of the sphere end
GEN_TOL_PX = 0.75                                       # an edge generator must project this close to the contour pixel


# --------------------------------------------------------------------------------------------------------------------------------------------------- meshes

def mesh_list(data, kind):
    """[(id, loader)] of a set; the loader returns (V, F, leg) of a right foot on the floor (z = 0) with the shin start (centre, radius) or None."""
    if kind in ('uq_fBW', 'uq_mBW'):
        loading = kind.split('_')[1]
        man = [r for r in json.load(open(os.path.join(data, 'UQ_foot', 'manifest.json'))) if r['loading'] == loading and r['qc_ok']]
        return [(r['sid'], ('uq', os.path.join(data, 'UQ_foot', 'meshes', r['mesh']))) for r in man]
    if kind == 'f3d_A':
        meta = json.load(open(os.path.join(data, 'Foot3D', 'Meshes', 'V1', 'foot3d_slice.json')))['data']
        out = []
        for r in meta:
            p = os.path.join(data, 'Foot3D', 'Meshes', 'V1', 'Meshes_sliced', r['OBJ file'])
            if r['Scan ID'] == 'A' and os.path.exists(p):
                out.append((f"f3d{r['Foot ID']}A", ('f3d', p, r['footedness'].lower())))
        return out
    if kind == 'f3d_mv':
        out = []
        for sid in sorted(os.listdir(os.path.join(data, 'Foot3D', 'Multiview'))):
            rec = os.path.join(data, 'derived', 'ends_only', 'runs', 'f3d_base', f'{sid}_sam.json')
            if os.path.exists(rec):
                out.append((f'mv{sid}', ('f3d', os.path.join(data, 'Foot3D', 'Multiview', sid, 'mesh.obj'), json.load(open(rec))['side'])))
        return out
    raise ValueError(kind)


def load_mesh(spec):
    if spec[0] == 'uq':
        V, F, side, leg = prepare_scan_uq(spec[1])
    else:
        V, F, side, leg = prepare_scan(spec[1], spec[2])
        if side == 'left':                                         # every mesh of the pool is a right foot
            V, F = R.mirror(V, F)
            leg = None if leg is None else (leg[0] * np.array([-1.0, 1.0, 1.0]), leg[1])
    return V, F, leg


def vertical_cone(start, r0, height, slope=0.12, n_seg=48):
    """Calf proxy: a cone above the shin proxy start whose radius grows by `slope` per mm of height (the top-view calf contamination variant)."""
    z0 = start[2] - 15.0
    n_ring = max(2, int(np.ceil((height - z0) / 20.0)) + 1)
    ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    circ = np.c_[np.cos(ang), np.sin(ang), np.zeros(n_seg)]
    rings = []
    for k in range(n_ring):
        z = z0 + (height - z0) * k / (n_ring - 1)
        rings.append(np.array([start[0], start[1], z]) + (r0 + slope * max(z - start[2], 0.0)) * circ)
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


# --------------------------------------------------------------------------------------------------------------------------------------------------- placement

def choose_groups(mid, kind, V, F, leg, groups, seed, n_groups=N_GROUPS):
    """Draw groups in a seeded random order and keep the first `n_groups` where the placed scan fits the frames: [(group id, placement dict)]."""
    order = list(R.stream(seed, kind, mid, 'groups').permutation(len(groups)))
    keys = sorted(groups)
    cache = {}
    out = []
    for j in order:
        g = keys[j]
        grp = groups[g]
        if grp['foot'] not in cache:
            if grp['foot'] == 'R':
                Vo, Fo, lego = V, F, leg
            else:
                Vo, Fo = R.mirror(V, F)
                lego = None if leg is None else (leg[0] * np.array([-1.0, 1.0, 1.0]), leg[1])
            m = measure_foot(Vo, Fo, footedness='right' if grp['foot'] == 'R' else 'left')
            cache[grp['foot']] = (Vo, Fo, lego, m)
        Vo, Fo, lego, m = cache[grp['foot']]
        ax = np.array(m['axis']['direction'], float)
        pt = np.array(m['landmarks']['pternion'], float)
        Vp, legp, axp, ptp = R.place(Vo, lego, ax, pt, grp['axis'], grp['pternion'])
        a = grp['axis'] / np.linalg.norm(grp['axis'])
        perp = np.array([-a[1], a[0]])
        cams_rect = R.tier_cameras(grp['cams'], 'rect')
        shift = None
        cand = sorted(((dx, dy) for dx in np.arange(-SHIFT_MAX_AXIAL, SHIFT_MAX_AXIAL + 1e-9, 2.5) for dy in np.arange(-SHIFT_MAX_LATERAL, SHIFT_MAX_LATERAL + 1e-9, 5.0)),
                      key=lambda s: s[0] ** 2 + s[1] ** 2)
        for dx, dy in cand:
            sh = np.array([*(dx * a + dy * perp), 0.0])
            if R.foot_in_frame(Vp + sh, cams_rect, m['FL'], 3.0 * R.FOV_MARGIN_FRAME_PX * 0.5):
                shift = sh
                break
        if shift is None:
            continue
        out.append((g, dict(V=Vp + shift, F=Fo, leg=None if legp is None else (legp[0] + shift, legp[1]), axis=axp, pternion=ptp + shift, FL=float(m['FL']),
                            FW=float(m['FW']), shift_mm=float(np.linalg.norm(shift)), foot=grp['foot'])))
        if len(out) == n_groups:
            break
    return out, len(order)


# --------------------------------------------------------------------------------------------------------------------------------------------------- measurements

def to_scene(X, O, a):
    """World points -> scene frame: x along the axis, y to its left, z up, origin at O (xy) on the floor."""
    X = np.atleast_2d(X)
    perp = np.array([-a[1], a[0]])
    return np.stack([(X[:, :2] - O[:2]) @ a, (X[:, :2] - O[:2]) @ perp, X[:, 2]], 1)


def rear_observations(cam, uv, s_arc, centre, rho, O, a):
    """Rear contour pixels of one view: rays, closest approach of every ray to the heel sphere centre, kept when it passes within 1.5 rho + 5 mm and lies within
    OBS_SELECT_MM along the axis of the rearmost such point.  Returns dict(idx, uv, s_arc, sP, dist) (all kept points, before the step subsampling)."""
    d = cam.rays(uv)
    C = cam.centre
    tt = (centre - C) @ d.T
    P = C[None, :] + tt[:, None] * d
    dist = np.linalg.norm(P - centre[None, :], axis=1)
    sP = (P[:, :2] - O[:2]) @ a
    near = dist <= 1.5 * rho + 5.0
    if not near.any():
        return None
    s_min = sP[near].min()
    keep = near & (sP <= s_min + OBS_SELECT_MM)
    idx = np.flatnonzero(keep)
    return dict(idx=idx, uv=uv[idx], s_arc=s_arc[idx], sP=sP[idx], dist=dist[idx])


def hull_features(hull, a, s_sph, t_c, margin=0.0):
    """Candidate-2 features of the hull: axis coordinate of the rear at three heights and the heel widths at three heights (relative to the sphere end)."""
    org = np.zeros(3)
    rear, width = [], []
    for z in Z_FEATURES:
        r = extreme_along(hull, a, org, np.arange(t_c - 32.0, t_c + 32.0 + 1e-9, 1.0), np.array([z]), s_sph - 14.0, s_sph + 30.0, 0.25, -1, margin)
        rear.append(np.nan if r is None else r[0] - s_sph)
    perp3 = np.array([-a[1], a[0], 0.0])
    d3 = np.array([a[0], a[1], 0.0])
    for z in W_FEATURES:
        ts = np.arange(t_c - 60.0, t_c + 60.0 + 1e-9, 0.5)
        P = (s_sph + 20.0) * d3[None, :] + ts[:, None] * perp3[None, :] + np.array([0.0, 0.0, z])[None, :]
        ok = hull.inside(P, margin)
        width.append(float(ts[ok].max() - ts[ok].min()) if ok.any() else np.nan)
    return dict(hull_rear=rear, heel_width=width)


def edge_generators(Vf, Ff, cam_dict, uv_px):
    """3-D silhouette-edge point of the mesh that projects within GEN_TOL_PX of each contour pixel (the nearest to the camera when several): (n,3), NaN where none."""
    E = silhouette_edges(Vf, Ff, cam_dict)
    uvs, Ps = sample_silhouette(Vf, E, cam_dict, step_px=0.25)
    out = np.full((len(uv_px), 3), np.nan)
    if len(uvs) == 0:
        return out
    tree = cKDTree(uvs)
    Rm, tv = np.asarray(cam_dict['R']), np.asarray(cam_dict['t'])
    depth = (Ps @ Rm.T + tv)[:, 2]
    lst = tree.query_ball_point(uv_px, GEN_TOL_PX)
    for i, js in enumerate(lst):
        if js:
            out[i] = Ps[js[int(np.argmin(depth[js]))]]
    return out


def vertex_normal_at(Vf, Ff, p):
    """Unit normal of the mesh at the vertex nearest to p (area-weighted mean of the incident face normals)."""
    j = int(np.argmin(np.linalg.norm(Vf - p, axis=1)))
    fs = np.flatnonzero((Ff == j).any(1))
    n = np.cross(Vf[Ff[fs, 1]] - Vf[Ff[fs, 0]], Vf[Ff[fs, 2]] - Vf[Ff[fs, 0]]).sum(0)
    return n / max(np.linalg.norm(n), 1e-12)


def signed_distance_px(mask, uv):
    """Signed distance (px, + inside) of the mask boundary at sub-pixel positions (bilinear of the distance-transform map)."""
    m = (mask > 0).astype(np.uint8)
    din = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sd = (din - dout).astype(np.float32)
    x, y = np.float32([uv[0]]), np.float32([uv[1]])
    return float(cv2.remap(sd, x.reshape(1, -1), y.reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0, 0])


def run_one(pl, grp, tier, mid, g, kind, args):
    """One (scan, group, tier) run -> (json record, arrays)."""
    T = R.TIERS[tier]
    cams_d = R.tier_cameras(grp['cams'], tier)
    cams = [R.to_camera(c) for c in cams_d]
    V, F = pl['V'], pl['F']
    rng_leg = R.stream(args.seed, kind, mid, g, 'leg')
    top_z = float(cams[0].centre[2])
    leg_top = min(rng_leg.uniform(*R.LEG_TOP_MM), top_z - 30.0)
    Vl, Fl = vertical_leg(pl['leg'][0], pl['leg'][1], leg_top) if pl['leg'] is not None and leg_top > pl['leg'][0][2] + 20.0 else (np.zeros((0, 3)), np.zeros((0, 3), int))
    Va = np.vstack([V, Vl]) if len(Vl) else V
    Fa = np.vstack([F, Fl + len(V)]) if len(Vl) else F
    exact, jit, contours_full = [], [], []
    for vi, (cd, name) in enumerate(zip(cams_d, R.VIEWS)):
        if args.cone and name == 'top' and pl['leg'] is not None:
            Vc, Fc = vertical_cone(pl['leg'][0], pl['leg'][1], top_z - 30.0)
            Vv, Fv = np.vstack([V, Vc]), np.vstack([F, Fc + len(V)])
        else:
            Vv, Fv = Va, Fa
        mk, _ = R.exact_mask(Vv, Fv, cd, T['S'])
        exact.append(mk)
        jm, c0, _ = R.jitter_mask(mk, T['S'], args.noise, args.corr, R.stream(args.seed, kind, mid, g, tier, name, 'jitter'))
        jit.append(jm)
    contours = [drop_border(contour_from_mask(m), m.shape) for m in jit]
    ms = 1 if pl['foot'] == 'R' else -1
    pad = 80 if tier == 'frame' else 240
    hull = VisualHull(cams, [Silhouette(m, pad=pad) for m in jit])
    params = Params(box=BOX, sigma_px=SIGMA_B4_PX, end_mode='spec')
    res = measure_direct(cams, None, contours, ms, params, hull=hull, bounds=False)
    a = np.array(res['axis'], float)
    a /= np.linalg.norm(a)
    perp = np.array([-a[1], a[0]])
    sph = np.array(res['end_model']['sphere']['pternion'], float)              # tangent-sphere pternion (rear of the sphere at the height of its centre)
    spec = np.array(res['pternion'], float)
    rho = float(res['heel_rho'])
    centre = np.array([*(sph[:2] + rho * a), sph[2]])
    O = np.array([sph[0], sph[1], 0.0])
    pt = pl['pternion']
    t_true = to_scene(pt[None, :], O, a)[0]                                    # pternion in the scene frame (origin: the sphere end)
    # support function of the translation-normalised heel cap in the frame of the B4 axis
    Pcap, mid_y = HS.cap_points(V, pt, a, pl['FL'])
    h = HS.support_function(Pcap)
    t_cap = np.array([t_true[0], to_scene(pt[None, :], O, a)[0, 1] + mid_y])      # translation of the normalised cap in the scene frame (x: pternion, y: lateral mid-point)
    rec = dict(kind=kind, mesh=mid, group=g, tier=tier, foot=pl['foot'], FL_true=pl['FL'], FW_true=pl['FW'], shift_mm=pl['shift_mm'],
               axis_b4=a.tolist(), axis_true=np.asarray(pl['axis']).tolist(), axis_err_deg=float(np.degrees(np.arccos(np.clip(a @ (np.asarray(pl['axis']) / np.linalg.norm(pl['axis'])), -1, 1)))),
               sphere_pternion=sph.tolist(), spec_pternion=spec.tolist(), heel_rho=rho, heel_centre_z=float(sph[2]), pternion_true=pt.tolist(),
               err_sphere=float((sph[:2] - pt[:2]) @ a), err_spec=float((spec[:2] - pt[:2]) @ a), flags=res['qc']['flags'], heel_rays=res['heel_rays'],
               FL_b4_sphere=float(res['end_model']['sphere']['FL']), FL_b4_spec=float(res['FL']), t_true=t_true.tolist(), t_cap=t_cap.tolist())
    # candidate-2 features, observations, A3 geometric corroboration
    rec.update(hull_features(hull, a, float(sph[:2] @ a), float(centre[:2] @ perp)))
    obs_view, obs_uv, obs_s, obs_sp, obs_dist = [], [], [], [], []
    gen_h, gen_s, gen_view = [], [], []
    for vi, name in enumerate(R.VIEWS):
        c = contours[vi]
        if len(c) < 20:
            continue
        step = np.linalg.norm(np.diff(c, axis=0), axis=1)
        s_arc = np.r_[0.0, np.cumsum(step)]
        o = rear_observations(cams[vi], c, s_arc, centre, rho, O, a)
        if o is None:
            continue
        sel = np.arange(0, len(o['idx']), OBS_STEP)
        obs_view.append(np.full(len(sel), vi, np.int8))
        obs_uv.append(o['uv'][sel])
        obs_s.append(o['s_arc'][sel])
        obs_sp.append(o['sP'][sel])
        obs_dist.append(o['dist'][sel])
        if vi > 0:                                                              # side views: the heights of the edge generators on the mesh (exact silhouette, last 15 mm)
            ce = drop_border(contour_from_mask(exact[vi]), exact[vi].shape)
            if len(ce) >= 20:
                se = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ce, axis=0), axis=1))]
                oe = rear_observations(cams[vi], ce, se, centre, rho, O, a)
                if oe is not None:
                    keep = oe['sP'] <= oe['sP'].min() + 15.0
                    uvs = oe['uv'][keep][::OBS_STEP]
                    Pg = edge_generators(V, F, cams_d[vi], uvs)
                    ok = np.isfinite(Pg[:, 0])
                    gen_h.append(Pg[ok, 2])
                    gen_s.append(to_scene(Pg[ok], O, a)[:, 0])
                    gen_view.append(np.full(int(ok.sum()), vi, np.int8))
    arrays = dict(h=h.astype(np.float32))
    if obs_view:
        arrays.update(obs_view=np.concatenate(obs_view), obs_uv=np.concatenate(obs_uv).astype(np.float32), obs_s=np.concatenate(obs_s).astype(np.float32),
                      obs_sP=np.concatenate(obs_sp).astype(np.float32), obs_dist=np.concatenate(obs_dist).astype(np.float32))
        sp_all = np.concatenate(obs_sp)
        rec['obs_sP_median'], rec['obs_sP_min'], rec['obs_sP_max'] = float(np.median(sp_all)), float(sp_all.min()), float(sp_all.max())
    rec['n_obs'] = [int(np.sum(arrays['obs_view'] == v)) if 'obs_view' in arrays else 0 for v in range(3)]
    gh = np.concatenate(gen_h) if gen_h else np.zeros(0)
    gs = np.concatenate(gen_s) if gen_s else np.zeros(0)
    rec['a3'] = dict(gen_n=int(len(gh)), gen_z_min=float(gh.min()) if len(gh) else None, gen_z_median=float(np.median(gh)) if len(gh) else None,
                     gen_z_p10=float(np.percentile(gh, 10)) if len(gh) else None, gen_s_median=float(np.median(gs)) if len(gs) else None, pternion_z=float(pt[2]))
    npt = vertex_normal_at(V, F, pt)
    cam_angle, cam_edge, cam_delta = [], [], []
    for vi, (cam, mk) in enumerate(zip(cams, exact)):
        d = pt - cam.centre
        dist_cam = float(np.linalg.norm(d))
        ang = float(np.degrees(np.arccos(np.clip(-(d / dist_cam) @ npt, -1.0, 1.0))))      # 0: seen head-on, 90: grazing
        uvp, depth = cam.project(pt[None, :])
        sd = signed_distance_px(mk, uvp[0])
        cam_angle.append(ang)
        cam_edge.append(abs(sd) * depth[0] / cam.f)                                       # distance of the projected pternion to the silhouette edge, mm
        cam_delta.append(float((cam.centre[:2] - pt[:2]) @ a))
    rec['a3'].update(angle_deg=cam_angle, edge_dist_mm=cam_edge, cam_axial_mm=cam_delta, on_edge=bool(min(cam_edge) <= 0.5))
    return rec, arrays


def process_mesh(job):
    data, kind, mid, spec, out_dir, tiers, args_d = job
    args = argparse.Namespace(**args_d)
    fn = os.path.join(out_dir, kind, mid)
    if os.path.exists(fn + '.json'):
        return mid, 'cached'
    t0 = time.time()
    try:
        groups = R.load_groups(data)
        V, F, leg = load_mesh(spec)
        chosen, n_tried = choose_groups(mid, kind, V, F, leg, groups, args.seed, args.n_groups)
        runs, arrs = [], {}
        for g, pl in chosen:
            for tier in tiers:
                try:
                    rec, arr = run_one(pl, groups[g], tier, mid, g, kind, args)
                except Exception:                                                # noqa: BLE001
                    runs.append(dict(kind=kind, mesh=mid, group=g, tier=tier, error=traceback.format_exc()))
                    continue
                runs.append(rec)
                for k_, v_ in arr.items():
                    arrs[f'{len(runs) - 1}_{k_}'] = v_
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        np.savez_compressed(fn + '.npz', **arrs)
        json.dump(dict(kind=kind, mesh=mid, groups_drawn=[g for g, _ in chosen], groups_tried=n_tried, runs=runs, seconds=time.time() - t0, noise=args.noise, corr=args.corr, cone=args.cone),
                  open(fn + '.json', 'w'), default=float)
        return mid, f'ok {len(chosen)} groups {time.time() - t0:.0f}s'
    except Exception:                                                            # noqa: BLE001
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        json.dump(dict(kind=kind, mesh=mid, error=traceback.format_exc()), open(fn + '.json', 'w'))
        return mid, 'error'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', nargs='+', default=['uq_fBW', 'uq_mBW', 'f3d_A', 'f3d_mv'])
    ap.add_argument('--tiers', nargs='+', default=['frame', 'rect'])
    ap.add_argument('--tag', default='main')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-groups', type=int, default=N_GROUPS)
    ap.add_argument('--noise', type=float, default=1.0, help='edge jitter standard deviation (px)')
    ap.add_argument('--corr', type=float, default=15.0, help='edge jitter correlation length (px of arc length)')
    ap.add_argument('--cone', action='store_true', help='the top view carries a synthetic calf cone')
    ap.add_argument('--stride', type=int, default=1, help='every n-th scan of a set (ablation subsets)')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    out = os.path.join(a.out, a.tag)
    args_d = dict(seed=a.seed, n_groups=a.n_groups, noise=a.noise, corr=a.corr, cone=a.cone)
    jobs = []
    for kind in a.kinds:
        ml = mesh_list(a.data, kind)[a.offset::a.stride]
        jobs += [(a.data, kind, mid, spec, out, a.tiers, args_d) for mid, spec in ml]
    if a.limit:
        jobs = jobs[:a.limit]
    with Pool(a.workers) as pool:
        for i, (mid, st) in enumerate(pool.imap_unordered(process_mesh, jobs)):
            print(f'{i + 1}/{len(jobs)} {mid} {st}', flush=True)


if __name__ == '__main__':
    main()
