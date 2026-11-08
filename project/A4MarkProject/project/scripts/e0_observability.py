"""E0 (frontier 2): end-point observability and the depth upper bound.  Diagnostic only, nothing here enters the measurement chain.

Question (third-round specification S3, decision thread 2026-10-22): is the back of the heel near the floor observable at all from three views, and if the true depth of the visible surface were given, how well
could the two end points of FL (pternion, acropodion) be recovered?  The scan mesh is the truth: silhouettes and depth are rendered from it with the real cameras, nothing is estimated.

Part 1, observability (per case, per view, per end): is the true end point seen from the camera (ray from the camera centre; seen when the first surface hit lies within 0.5 mm of the point), at what angle
between the viewing ray and the surface normal (frontal < 80 deg, grazing 80-90 deg, occluded otherwise); the fraction of the end cap (surface within 5 mm of the end along the axis, z <= 40 mm) seen by at least one /
two views; the edge-generating curve of the silhouette (surface points with normal perpendicular to the ray, seen from the camera and on the silhouette boundary): its rearmost / frontmost point along the axis
against the true end, and the distance of the true end from the curve.

Part 2, depth upper bound (per case): the end points read by the specification's rules (`direct_measure.spec_ends.spec_heel` / `spec_toe`, the true end point as the search guess, the true foot axis) on
  a        the visual hull of the rendered silhouettes (the baseline of `b4_eval_foot3d.py`, 'gt_render' masks);
  b_min    the hull carved with the true depth, minimum over the pixel footprint (conservative: still contains the object), tau = 1 mm;
  b        the hull carved with the true depth at the pixel centre, tau = 1 mm (the specification's variant);
  c        b with spatially correlated Gaussian noise on the depth (corr. 10 px, sigma_d in --sigmas), tau = 1 mm and tau = 1 mm + 2 sigma_d;
  vis      the rearmost / frontmost point of the surface that is seen by at least one view (lower bound of what depth can show directly), the same rule on the profile of the seen surface points (dense 0.5 mm samples);
  vis_px   the same rule on the depth map itself: the pixel centres of the true depth back-projected into 3-D (sparse at grazing angles; with --sigmas noise: vis_px_c_*);
  truth op the same rule on the profile of all the surface points (operator check against the landmarks of `measure_foot`).
Errors are along the true axis (heel_d > 0: the reading lies on the toe side of the true pternion; toe_d < 0: behind the true acropodion; FL error = toe_d - heel_d), and the height of the reading.
For Foot3D the B4 default reading (tangent spheres on the same silhouettes) is added as the reference.

    python scripts/e0_observability.py foot3d --data <FootTriRecon-data> --out <dir> [--cases 0035,0036] [--workers 4] [--seeds 4]
    python scripts/e0_observability.py generic --cameras cameras.json --case ID=scan_registered.obj@GROUP [--case ...] --out <dir> [--side-of ID=L|R] [--mesh-scale 1] [--floor 0]
"""
import argparse
import contextlib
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
from direct_measure import spec_ends as se  # noqa: E402
from direct_measure.depth_carve import (CarvedHull, Occluder, block_min, contour_generator, correlated_noise, render_depth, sample_surface, vertex_normals, view_cosine)  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402

CAP_BACK_MM = 5.0          # end cap: surface within this of the true end along the axis ...
CAP_Z_MM = 40.0            # ... and below this height
VIS_TOL_MM = 0.5           # seen: first surface hit within this of the point
VIS_TOL_LOOSE_MM = 2.0     # the same with a looser tolerance (sensitivity: at grazing angles neighbouring surface is a fraction of a mm in front of the point)
GRAZING_DEG = 80.0         # frontal below, grazing from this angle (up to 90 deg)
EDGE_PX = 1.5              # generator point on the silhouette boundary: |signed distance| <= this
EDGE_NEAR_MM = 1.0         # end point "on the silhouette edge": a generator point of the view within this
TAU = 1.0
CORR_PX = 10.0
SIGMAS = (0.5, 1.0, 2.0, 3.0)
SS = 4                      # sub-pixels per pixel of the footprint-minimum depth


# ---------------------------------------------------------------- truth from the mesh

def mesh_truth(Vw, F, side):
    r = measure_foot(Vw, F, footedness=side, open_bottom='auto')
    lm = r['landmarks']
    axis = np.array(r['axis']['direction'], float)[:2]
    axis /= np.linalg.norm(axis)
    pt, ac = np.array(lm['pternion'], float), np.array(lm['acropodion'], float)
    if (ac - pt)[:2] @ axis < 0:
        axis = -axis
    return dict(axis=axis, pt=pt, ac=ac, FL=float(r['FL']), footedness=r.get('footedness'))


def coords(P, axis):
    perp = np.array([-axis[1], axis[0]])
    P = np.asarray(P, float).reshape(-1, 3)
    return P[:, :2] @ axis, P[:, :2] @ perp, P[:, 2]


def smooth_normal(V, N, tree, p, r=3.0):
    idx = tree.query_ball_point(p, r)
    if not idx:
        idx = [int(tree.query(p)[1])]
    n = N[idx].mean(0)
    return n / np.linalg.norm(n)


def view_geometry(cam, truth):
    """Elevation and azimuth (deg) of the camera seen from the foot centre; azimuth relative to the heel -> toe axis (0 = in front of the toes, +-90 = beside the foot, 180 = behind the heel)."""
    centre = 0.5 * (truth['pt'] + truth['ac'])
    d = cam.centre - centre
    ax = truth['axis']
    az = np.degrees(np.arctan2(d[1], d[0]) - np.arctan2(ax[1], ax[0]))
    return dict(elevation_deg=float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))), azimuth_deg=float((az + 180.0) % 360.0 - 180.0))


# ---------------------------------------------------------------- Part 1

def part1(Vw, F, N, cams, masks, truth, ids):
    axis = truth['axis']
    tree = cKDTree(Vw)
    occ = [Occluder(Vw, F, c) for c in cams]
    sil = [Silhouette(m) for m in masks]
    s_all, t_all, z_all = coords(Vw, axis)
    fa = 0.5 * np.linalg.norm(np.cross(Vw[F[:, 1]] - Vw[F[:, 0]], Vw[F[:, 2]] - Vw[F[:, 0]]), axis=1)
    va = np.zeros(len(Vw))
    for k in range(3):
        np.add.at(va, F[:, k], fa / 3.0)
    gens = []
    for v, c in enumerate(cams):
        G = contour_generator(Vw, F, N, c)
        G = G[occ[v].visible(G, VIS_TOL_MM)]
        uv, _ = c.project(G)
        G = G[np.abs(sil[v].signed_distance(uv)) <= EDGE_PX]
        gens.append(G)
    out = dict(views=[dict(id=ids[v], **view_geometry(c, truth)) for v, c in enumerate(cams)], ends={})
    for end, E in (('heel', truth['pt']), ('toe', truth['ac'])):
        sE = float(E[:2] @ axis)
        sign = -1.0 if end == 'heel' else 1.0
        n = smooth_normal(Vw, N, tree, E)
        cap = (sign * (s_all - sE) >= -CAP_BACK_MM) & (z_all <= CAP_Z_MM)
        cap_idx = np.flatnonzero(cap)
        seen = np.zeros((len(cams), len(cap_idx)), bool)
        frontal = np.zeros_like(seen)
        rows = []
        for v, c in enumerate(cams):
            tf, tp = occ[v].first_hit(E[None])
            vis = bool(tf[0] >= tp[0] - VIS_TOL_MM)
            cosv = float(view_cosine(E[None], n[None], c)[0])
            ang = float(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
            cls = 'occluded' if not vis else ('frontal' if ang < GRAZING_DEG else 'grazing')
            G = gens[v]
            sg, tg, zg = coords(G, axis) if len(G) else (np.zeros(0),) * 3
            low = zg <= CAP_Z_MM
            if low.any():
                jl = np.flatnonzero(low)
                j = jl[np.argmin(sg[jl])] if end == 'heel' else jl[np.argmax(sg[jl])]
                gen_ds, gen_z = float(sg[j] - sE), float(zg[j])
            else:
                gen_ds, gen_z = None, None
            d_gen = float(np.linalg.norm(G - E, axis=1).min()) if len(G) else None
            tfc, tpc = occ[v].first_hit(Vw[cap_idx])
            seen[v] = tfc >= tpc - VIS_TOL_MM
            frontal[v] = seen[v] & (view_cosine(Vw[cap_idx], N[cap_idx], c) > np.cos(np.radians(GRAZING_DEG)))
            reach = None if gen_ds is None else bool(sign * gen_ds >= -EDGE_NEAR_MM)       # the edge-generating curve reaches the true end to within 1 mm along the axis
            rows.append(dict(view=ids[v], visible=vis, visible_2mm=bool(tf[0] >= tp[0] - VIS_TOL_LOOSE_MM), normal_angle_deg=ang, cls=cls, d_generator_mm=d_gen,
                             on_silhouette_edge=bool(d_gen is not None and d_gen <= EDGE_NEAR_MM), edge_reaches_end=reach, gen_extreme_minus_end_mm=gen_ds, gen_extreme_z_mm=gen_z, n_generator_points=int(len(G))))
        w = va[cap_idx]
        frac = lambda m: float(w[m].sum() / w.sum())
        cnt = seen.sum(0)
        out['ends'][end] = dict(
            end_point=[float(x) for x in E], end_height_mm=float(E[2]), views=rows,
            n_views_visible=int(sum(r['visible'] for r in rows)), n_views_frontal=int(sum(r['cls'] == 'frontal' for r in rows)), n_views_grazing=int(sum(r['cls'] == 'grazing' for r in rows)),
            n_views_visible_2mm=int(sum(r['visible_2mm'] for r in rows)), n_views_on_edge=int(sum(r['on_silhouette_edge'] for r in rows)), n_views_edge_reaches_end=int(sum(bool(r['edge_reaches_end']) for r in rows)),
            cap=dict(n_vertices=int(len(cap_idx)), area_mm2=float(w.sum() * 1.0), seen_ge1=frac(cnt >= 1), seen_ge2=frac(cnt >= 2), seen_all3=frac(cnt >= 3), frontal_ge1=frac(frontal.any(0))))
    return out


# ---------------------------------------------------------------- Part 2

@contextlib.contextmanager
def wide_heel_window(behind=30.0, ahead=30.0):
    old = (se.HEEL_S_BEHIND, se.HEEL_S_AHEAD)
    se.HEEL_S_BEHIND, se.HEEL_S_AHEAD = behind, ahead
    try:
        yield
    finally:
        se.HEEL_S_BEHIND, se.HEEL_S_AHEAD = old


def read_hull(hull, truth):
    """Heel and toe by the specification's rules on a hull-like object, true end points as search guesses."""
    axis, fl = truth['axis'], truth['FL']
    with wide_heel_window():
        heel, hinfo = se.spec_heel(hull, axis, truth['pt'], fl)
    toe, _ = se.spec_toe(hull, axis, truth['ac'], fl)
    return heel, toe, hinfo


def errors(heel, toe, truth):
    axis = truth['axis']
    sP, sA = truth['pt'][:2] @ axis, truth['ac'][:2] @ axis
    if heel is None or toe is None:
        return dict(heel_d=None, heel_z=None, toe_d=None, toe_z=None, FL_err=None)
    hd, td = float(heel[:2] @ axis - sP), float(toe[:2] @ axis - sA)
    return dict(heel_d=hd, heel_z=float(heel[2]), toe_d=td, toe_z=float(toe[2]), FL_err=td - hd)


def profile_read(points, truth):
    """The specification's rules on the profile of a surface point set: heel by the 1 mm height-bin rule (rearmost point of the bin chosen by `heel_bin_choice`, lateral window of `spec_heel`), toe frontmost point up to 0.4 FL."""
    axis, fl = truth['axis'], truth['FL']
    s, t, z = coords(points, axis)
    _, tc, _ = coords(truth['pt'], axis)
    cap = se.HEEL_CAP_FRAC * fl
    nb = int(np.floor(cap / se.HEEL_BIN)) + 3
    zm = (np.arange(nb) + 0.5) * se.HEEL_BIN
    k = np.floor(z / se.HEEL_BIN).astype(int)
    sel = (np.abs(t - tc[0]) <= se.HEEL_T_HALF) & (k >= 0) & (k < nb)
    rear = np.full(nb, np.inf)
    where = np.full(nb, -1)
    for kk in np.unique(k[sel]):
        m = np.flatnonzero(sel & (k == kk))
        j = m[np.argmin(s[m])]
        rear[kk], where[kk] = s[j], j
    i, _ = se.heel_bin_choice(rear, zm, cap)
    heel = None if i is None else points[where[i]]
    _, ta, _ = coords(truth['ac'], axis)
    m = (z <= se.TOE_CAP_FRAC * fl) & (np.abs(t - ta[0]) <= 40.0)
    toe = points[np.flatnonzero(m)[np.argmax(s[m])]] if m.any() else None
    return heel, toe


def depth_cloud(cams, D):
    """World points of the pixel centres with a depth value (what a depth map gives): X = R^T (x z, y z, z - t), per view; the cameras of the experiment are undistorted."""
    pts = []
    for c, d in zip(cams, D):
        assert not np.any(c.dist), 'depth_cloud expects undistorted cameras'
        ii, jj = np.nonzero(np.isfinite(d))
        z = d[ii, jj].astype(float)
        Xc = np.stack([(jj - c.K[0, 2]) / c.K[0, 0] * z, (ii - c.K[1, 2]) / c.K[1, 1] * z, z], 1)
        pts.append((Xc - c.t) @ c.R)
    return np.concatenate(pts)


def end_samples(Vw, F, truth, h=0.5):
    """Dense surface samples of the two end regions (faces with a vertex within 45 mm of the end along the axis, below 70 mm / 0.4 FL)."""
    axis = truth['axis']
    s = Vw[:, :2] @ axis
    sP, sA = truth['pt'][:2] @ axis, truth['ac'][:2] @ axis
    near_h = (s <= sP + 45.0) & (Vw[:, 2] <= 70.0)
    near_t = (s >= sA - 45.0) & (Vw[:, 2] <= se.TOE_CAP_FRAC * truth['FL'] + 5.0)
    out = []
    for m in (near_h, near_t):
        out.append(sample_surface(Vw, F, h, face_mask=m[F].any(1)))
    return out


def part2(Vw, F, N, cams, masks, truth, seeds, sigmas, b4_ref=None, progress=None):
    t0 = time.time()
    res = {}
    hull = VisualHull(cams, masks)
    heel, toe, hinfo = read_hull(hull, truth)
    res['a'] = dict(errors(heel, toe, truth), heel_info=dict(capped=hinfo.get('capped'), stop=hinfo.get('stop'), bin=hinfo.get('bin')))
    D1 = [render_depth(Vw, F, c, 1) for c in cams]
    Dm = [block_min(render_depth(Vw, F, c, SS), SS) for c in cams]
    for name, D in (('b_min', Dm), ('b', D1)):
        heel, toe, _ = read_hull(CarvedHull(cams, masks, D, tau=TAU), truth)
        res[name] = errors(heel, toe, truth)
    rng = np.random.default_rng(20261022)
    noise_fields = {}
    for si, sg in enumerate(sigmas):
        for sd in range(seeds):
            noise_fields[(si, sd)] = [correlated_noise(D1[v].shape, CORR_PX, rng) for v in range(len(cams))]
    for si, sg in enumerate(sigmas):
        for tau_name, tau in (('tau1', TAU), ('tau1p2s', TAU + 2.0 * sg)):
            rows = []
            for sd in range(seeds):
                Dn = [np.where(np.isfinite(D1[v]), D1[v] + sg * noise_fields[(si, sd)][v], np.inf).astype(np.float32) for v in range(len(cams))]
                heel, toe, _ = read_hull(CarvedHull(cams, masks, Dn, tau=tau), truth)
                rows.append(errors(heel, toe, truth))
            res[f'c_s{sg:g}_{tau_name}'] = dict(seeds=rows)
    if progress:
        progress('hull variants done %.0f s' % (time.time() - t0))
    # lower bound: the surface seen by at least one view, and the operator check on all the surface points
    Sh, St = end_samples(Vw, F, truth)
    occ = [Occluder(Vw, F, c) for c in cams]
    tree = cKDTree(Vw)
    seen, best = [], []
    for S in (Sh, St):
        vis = np.stack([o.visible(S, VIS_TOL_MM) for o in occ])
        cosv = np.stack([view_cosine(S, N[tree.query(S)[1]], c) for c in cams])
        cosv = np.where(vis, cosv, -np.inf)
        seen.append(vis.any(0))
        best.append(np.argmax(cosv, axis=0))                      # the most frontal of the views that see the sample
    heel_all, _ = profile_read(Sh, truth)
    _, toe_all = profile_read(St, truth)
    heel_vis, _ = profile_read(Sh[seen[0]], truth)
    _, toe_vis = profile_read(St[seen[1]], truth)
    res['truth_op'] = errors(heel_all, toe_all, truth)
    res['vis'] = errors(heel_vis, toe_vis, truth)
    res['vis']['frac_samples_seen'] = dict(heel_region=float(seen[0].mean()), toe_region=float(seen[1].mean()))
    # the seen surface read with a depth error: every seen sample moves along the ray of its most frontal view by the depth noise of that pixel
    for si, sg in enumerate(sigmas):
        rows = []
        for sd in range(seeds):
            pts = []
            for S, ok, bv in ((Sh, seen[0], best[0]), (St, seen[1], best[1])):
                P = np.array(S[ok])
                bvk = bv[ok]
                for v, c in enumerate(cams):
                    m = bvk == v
                    if not m.any():
                        continue
                    uv, z = c.project(P[m])
                    j, i = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
                    h_, w_ = noise_fields[(si, sd)][v].shape
                    nz = noise_fields[(si, sd)][v][np.clip(i, 0, h_ - 1), np.clip(j, 0, w_ - 1)]
                    ray = P[m] - c.centre
                    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
                    P[np.flatnonzero(m)] += (sg * nz / np.maximum(ray @ c.R[2], 0.2))[:, None] * ray      # depth (z) error sg * nz moves the point along its ray
                pts.append(P)
            h_pt, _ = profile_read(pts[0], truth)
            _, t_pt = profile_read(pts[1], truth)
            rows.append(errors(h_pt, t_pt, truth))
        res[f'vis_c_s{sg:g}'] = dict(seeds=rows)
    # the depth map itself: the pixel centres of the true depth back-projected (sparse at grazing angles), read with the same rule; and with the depth noise
    cloud = depth_cloud(cams, D1)
    h_pt, t_pt = profile_read(cloud, truth)
    res['vis_px'] = dict(errors(h_pt, t_pt, truth), n_points=int(len(cloud)))
    for si, sg in enumerate(sigmas):
        rows = []
        for sd in range(seeds):
            Dn = [np.where(np.isfinite(D1[v]), D1[v] + sg * noise_fields[(si, sd)][v], np.inf) for v in range(len(cams))]
            h_pt, t_pt = profile_read(depth_cloud(cams, Dn), truth)
            rows.append(errors(h_pt, t_pt, truth))
        res[f'vis_px_c_s{sg:g}'] = dict(seeds=rows)
    if b4_ref is not None:
        res['b4_sphere'] = b4_ref
    return res


# ---------------------------------------------------------------- case drivers

def analyse(sid, Vw, F, cams, side, ids, a, b4_ref=None, masks=None):
    t0 = time.time()
    log = lambda m: print(f'[{sid}] {m} ({time.time() - t0:.0f} s)', flush=True)
    N = vertex_normals(Vw, F)
    truth = mesh_truth(Vw, F, side)
    if masks is None:
        masks = [render_silhouette(Vw, F, c) for c in cams]
    rec = dict(sid=sid, truth=dict(axis=truth['axis'].tolist(), pternion=truth['pt'].tolist(), acropodion=truth['ac'].tolist(), FL=truth['FL'], footedness=truth['footedness']))
    rec['part1'] = part1(Vw, F, N, cams, masks, truth, ids)
    log('part 1 done')
    rec['part2'] = part2(Vw, F, N, cams, masks, truth, a.seeds, a.sigmas, b4_ref, progress=log)
    log('part 2 done')
    rec['seconds'] = time.time() - t0
    return rec


def render_silhouette(V, F, cam):
    uv, depth = cam.project(V)
    ok = (depth[F] > 1.0).all(1)
    m = np.zeros((cam.size[1], cam.size[0]), np.uint8)
    for t3 in np.round(uv[F[ok]] * 16.0).astype(np.int32):
        cv2.fillConvexPoly(m, t3, 255, lineType=cv2.LINE_8, shift=4)
    return m


def foot3d_case(args):
    sid, a = args
    path = os.path.join(a.out, 'cases', f'{sid}.json')
    if os.path.exists(path) and not a.force:
        return sid, 'cached'
    try:
        from b4_eval_foot3d import BOX, camera_from_entry, canonical
        from direct_measure.contours import contour_from_mask, drop_border
        from direct_measure.measure import Params, measure_direct
        from measurement.objio import gt_root, load_obj
        b4 = os.path.join(a.data, 'derived/c2_foot3d/b4_inputs')
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
        cams0 = [camera_from_entry(cam_all[i]) for i in ids]
        V, F = load_obj(f'{gt_root(a.data)}/{sid}/mesh.obj')
        V = V * 1000.0
        masks = [render_silhouette(V, F, c) for c in cams0]
        cams, delta = canonical(cams0, a.floor)
        Vw = V - delta
        side = None
        truth = mesh_truth(Vw, F, side)
        ms = 1 if truth['footedness'] == 'right' else -1
        contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        r = measure_direct(cams, masks, contours, ms, Params(box=BOX, sigma_px=0.7, end_mode='sphere'))
        pt, ac = np.array(r['landmarks']['pternion']), np.array(r['landmarks']['acropodion'])
        b4_ref = dict(errors(pt, ac, truth), b4_FL=float(r['FL']))
        rec = analyse(sid, Vw, F, cams, side, ids, a, b4_ref, masks)
        rec['delta'] = delta.tolist()
    except Exception:
        rec = dict(sid=sid, error=traceback.format_exc())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(rec, open(path, 'w'), default=float, indent=1)
    return sid, 'error' if 'error' in rec else 'ok'


def generic_case(args):
    (cid, mesh, group), a = args
    path = os.path.join(a.out, 'cases', f'{cid}.json')
    if os.path.exists(path) and not a.force:
        return cid, 'cached'
    try:
        from measurement.objio import load_obj
        cj = json.load(open(a.cameras))['cameras'][group]
        ids = list(cj)
        cams = [Camera(np.array(cj[i]['K'], float), np.zeros(5), np.array(cj[i]['R'], float), np.array(cj[i]['t'], float), (int(cj[i]['width']), int(cj[i]['height']))) for i in ids]
        V, F = load_obj(mesh)
        V = V * a.mesh_scale
        shift = np.array([0.0, 0.0, a.floor])
        Vw = V - shift
        cams = [Camera(c.K, c.dist, c.R, c.t + c.R @ shift, c.size) for c in cams]
        side = dict(x.split('=') for x in a.side_of).get(cid)
        side = {'L': 'left', 'R': 'right', None: None}.get(side, side)
        rec = analyse(cid, Vw, F, cams, side, ids, a)
        rec['approximate'] = 'scan registered to the photo frame (registration error of a few mm)'
    except Exception:
        rec = dict(sid=cid, error=traceback.format_exc())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(rec, open(path, 'w'), default=float, indent=1)
    return cid, 'error' if 'error' in rec else 'ok'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('foot3d', 'generic'):
        p = sub.add_parser(name)
        p.add_argument('--out', required=True)
        p.add_argument('--workers', type=int, default=4)
        p.add_argument('--seeds', type=int, default=4)
        p.add_argument('--sigmas', type=float, nargs='+', default=list(SIGMAS))
        p.add_argument('--floor', type=float, default=4.5 if name == 'foot3d' else 0.0, help='height (mm) of the scene floor in the mesh frame; subtracted from z')
        p.add_argument('--force', action='store_true')
    f = sub.choices['foot3d']
    f.add_argument('--data', required=True)
    f.add_argument('--cases', default='')
    g = sub.choices['generic']
    g.add_argument('--cameras', required=True, help='cameras.json of the B4 inputs (cameras[group][view] with K, R, t, width, height)')
    g.add_argument('--case', action='append', required=True, help='ID=MESH.obj@GROUP')
    g.add_argument('--side-of', action='append', default=[], help='ID=L|R (default: inferred)')
    g.add_argument('--mesh-scale', type=float, default=1.0)
    a = ap.parse_args()
    if a.mode == 'foot3d':
        sids = [s for s in (a.cases.split(',') if a.cases else sorted(json.load(open(os.path.join(a.data, 'derived/c2_foot3d/b4_inputs/three_view_subsets.json')))))]
        jobs, fn = [(s, a) for s in sids], foot3d_case
    else:
        jobs = []
        for c in a.case:
            cid, rest = c.split('=', 1)
            mesh, group = rest.rsplit('@', 1)
            jobs.append(((cid, mesh, group), a))
        fn = generic_case
    os.makedirs(a.out, exist_ok=True)
    if a.workers > 1 and len(jobs) > 1:
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(fn, jobs):
                print(r, flush=True)
    else:
        for j in jobs:
            print(fn(j), flush=True)


if __name__ == '__main__':
    main()
