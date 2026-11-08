"""v3 part A, second render pass: the toe end (A4b, A4c), the widest-point heights (W2) and the longest-toe check.

For every (scan, group, tier) that `v3a_runs.py` drew (same seed and placement rule) the three jittered silhouettes are rendered again (same random streams, so the masks are those of the main run),
the visual hull is built and B4 is run once more (`measure_direct`, `end_mode='spec'`, as in the main run; the first renders of every scan are compared with the main record).  From there:

  toe     (both tiers; `<out>/toe/<kind>/<mesh>.{json,npz}` in the format of `v3a_runs.py`, in the flipped frame: x along -axis, so that the toe end is "rear" and the heel code applies unchanged)
          B4's tangent toe sphere (the current B4 toe end), the toe end by the specification's rule on the hull (the shell control), the support function h(n) of the toe cap of the scan (A4b:
          up to 40 mm behind the acropodion, z <= 30 mm, normals on the 25 x 25 grid about +axis, translation normalised to the acropodion) and the front contour pixels of the three views for
          the conditioning, the hull features of candidate 2 (front position at three heights, widths 20 mm behind the front), and the front profile of the scan cap (T1: tip curvature radius)
  w2      (frame tier; `<out>/w2/<kind>/<mesh>.json`) the width profile of the hull m1(z), m5(z) at the reading windows of B4, the specification's M1 / M5 heights and FW of the scan, and the
          longest-toe check (is B4's toe apex on the scan's longest toe?)

The truth of the toe is the specification's acropodion (the scan point with the largest axis coordinate among the heights up to 0.4 FL, `foot_measure._axis_pass`), carried through the placement by its vertex.

    python scripts/v3a_pass2.py --data <data repo> --runs <v3a_runs dir> --out <dir> [--kinds ...] [--tiers frame rect] [--workers 4] [--check 1]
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
from direct_measure import heel_support as HS  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull, extreme_along, width_extent  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from v3a_runs import BOX, OBS_STEP, SIGMA_B4_PX, choose_groups, load_mesh, mesh_list, rear_observations, to_scene  # noqa: E402

Z_GRID = tuple(float(z) for z in range(0, 41, 2))          # mm above the floor (W2 profiles)
PAD = {'frame': 80, 'rect': 240}
TOE_AHEAD_MM, TOE_Z_MAX_MM = 40.0, 30.0                    # A4b: the toe cap
TOE_Z_FEATURES = (6.0, 12.0, 20.0)                         # candidate 2, toe version: front position of the hull at these heights ...
TOE_W_FEATURES = (5.0, 15.0, 25.0)                         # ... and the hull width 20 mm behind the front at these
PROFILE_Y = np.arange(-40.0, 40.0 + 1e-9, 1.0)             # lateral grid of the front profile of the scan cap (T1)


def jittered_masks(pl, grp, tier, mid, g, kind, seed, noise, corr):
    """The jittered masks of `v3a_runs.run_one` (same streams) for the placed scan."""
    T = R.TIERS[tier]
    cams_d = R.tier_cameras(grp['cams'], tier)
    cams = [R.to_camera(c) for c in cams_d]
    V, F = pl['V'], pl['F']
    rng_leg = R.stream(seed, kind, mid, g, 'leg')
    top_z = float(cams[0].centre[2])
    leg_top = min(rng_leg.uniform(*R.LEG_TOP_MM), top_z - 30.0)
    Vl, Fl = vertical_leg(pl['leg'][0], pl['leg'][1], leg_top) if pl['leg'] is not None and leg_top > pl['leg'][0][2] + 20.0 else (np.zeros((0, 3)), np.zeros((0, 3), int))
    Va = np.vstack([V, Vl]) if len(Vl) else V
    Fa = np.vstack([F, Fl + len(V)]) if len(Vl) else F
    jit = []
    for cd, name in zip(cams_d, R.VIEWS):
        mk, _ = R.exact_mask(Va, Fa, cd, T['S'])
        jm, _, _ = R.jitter_mask(mk, T['S'], noise, corr, R.stream(seed, kind, mid, g, tier, name, 'jitter'))
        jit.append(jm)
    return cams, jit


# --------------------------------------------------------------------------------------------------------------------------------------------------- W2, longest toe

def hull_profiles(hull, rec, ms, params):
    """m1(z), m5(z) of the hull in the windows of B4, in the frame of the B4 axis of the record -> (m1, m5, s_m1, s_m5) over Z_GRID."""
    a = np.array(rec['axis_b4'], float)
    a /= np.linalg.norm(a)
    perp = np.array([-a[1], a[0]])
    sph = np.array(rec['sphere_pternion'], float)
    s0 = float(sph[:2] @ a)
    L0 = float(rec['FL_b4_sphere'])
    t_guess = float((sph[:2] + rec['heel_rho'] * a) @ perp)
    s1 = (s0 + params.m1_window[0] * L0, s0 + params.m1_window[1] * L0)
    s5 = (s0 + params.m5_window[0] * L0, s0 + params.m5_window[1] * L0)
    m1, m5, sm1, sm5 = [], [], [], []
    for z in Z_GRID:
        v1, a1 = width_extent(hull, a, s1, z, +1, ms, t_guess + ms * 40.0, 0.0)
        v5, a5 = width_extent(hull, a, s5, z, -1, ms, t_guess - ms * 40.0, 0.0)
        m1.append(v1)
        m5.append(v5)
        sm1.append(a1 - s0)
        sm5.append(a5 - s0)
    return np.array(m1), np.array(m5), np.array(sm1), np.array(sm5)


def toe_check(pl, res, tr, ms):
    """Does B4's toe apex lie on the longest toe of the scan?  Everything along the B4 axis, in the paper frame, lateral coordinate t = perp . x with perp = (-a_y, a_x).

    scan_front   the scan point with the largest axis coordinate among the heights up to 0.4 FL (the specification's acropodion rule), its lateral position and height
    apex         B4's toe apex (frontmost hull point up to 30 mm, `res['hull_apex']['toe']`) and the front of its toe sphere (`res['acropodion']`)
    gap_at_apex  how far the scan's front at the lateral position of B4's apex (points within +-4 mm of it) lies behind the scan's longest toe: 0 when B4 sits on the longest toe
    toe ranks    lateral offset of a point from the scan's second toe (spec landmark), medial positive, mm: > 7 hallux side, within +-7 second toe, < -7 third or lateral toes."""
    a = np.array(res['axis'], float)
    a /= np.linalg.norm(a)
    perp = np.array([-a[1], a[0]])
    V = pl['V']
    cap = V[:, 2] <= 0.4 * pl['FL']
    Vc = V[cap]
    s = Vc[:, :2] @ a
    t = Vc[:, :2] @ perp
    j = int(np.argmax(s))
    front = Vc[j]
    toe2 = V[tr['j_toe2']]
    t2 = float(toe2[:2] @ perp)
    apex = np.array(res['hull_apex']['toe'], float)
    ac = np.array(res['end_model']['sphere']['acropodion'], float)
    t_apex = float(apex[:2] @ perp)
    near = np.abs(t - t_apex) <= 4.0
    s_at = float(s[near].max()) if near.any() else float('nan')

    def rank(tt):
        d = ms * (tt - t2)
        return 'hallux_side' if d > 7.0 else ('second' if d >= -7.0 else 'lateral')
    return dict(scan_front_s=float(s[j]), scan_front_t=float(t[j]), scan_front_z=float(front[2]), scan_front_rank=rank(float(t[j])), scan_toe2_t=t2, scan_toe2_s=float(toe2[:2] @ a),
                scan_ac_spec_s=float(V[tr['j_ac']][:2] @ a), apex_s=float(apex[:2] @ a), apex_t=t_apex, apex_z=float(apex[2]), apex_rank=rank(t_apex), toe_front_s=float(ac[:2] @ a),
                toe_front_t=float(ac[:2] @ perp), toe_rho=float(res['toe_rho']), gap_at_apex=float(s[j] - s_at) if np.isfinite(s_at) else None,
                lateral_apex_minus_front=float(ms * (t_apex - t[j])), toe2_b4_t=None if res['landmarks'].get('toe2') is None else float(np.asarray(res['landmarks']['toe2'], float)[:2] @ perp),
                toe_flags=[f for f in res['qc']['flags'] if 'toe' in f])


# --------------------------------------------------------------------------------------------------------------------------------------------------- toe end records

def toe_hull_features(hull, a2, s_sph, t_c):
    """Candidate-2 features of the hull at the toe end (flipped frame): front position at three heights and the widths 20 mm behind the front (relative to the sphere front)."""
    org = np.zeros(3)
    front, width = [], []
    for z in TOE_Z_FEATURES:
        r = extreme_along(hull, a2, org, np.arange(t_c - 32.0, t_c + 32.0 + 1e-9, 1.0), np.array([z]), s_sph - 14.0, s_sph + 30.0, 0.25, -1, 0.0)
        front.append(np.nan if r is None else r[0] - s_sph)
    perp3 = np.array([-a2[1], a2[0], 0.0])
    d3 = np.array([a2[0], a2[1], 0.0])
    for z in TOE_W_FEATURES:
        ts = np.arange(t_c - 60.0, t_c + 60.0 + 1e-9, 0.5)
        P = (s_sph + 20.0) * d3[None, :] + ts[:, None] * perp3[None, :] + np.array([0.0, 0.0, z])[None, :]
        ok = hull.inside(P, 0.0)
        width.append(float(ts[ok].max() - ts[ok].min()) if ok.any() else np.nan)
    return dict(hull_rear=front, heel_width=width)


def front_profile(Pcap):
    """x (flipped frame, 0 at the acropodion, negative: in front of it) of the foremost cap point in every 1 mm lateral bin of PROFILE_Y -> list (NaN where empty)."""
    out = []
    for y in PROFILE_Y:
        m = np.abs(Pcap[:, 1] - y) <= 0.5
        out.append(float(Pcap[m, 0].min()) if m.any() else float('nan'))
    return out


def toe_record(pl, res, tr, hull, cams, contours, tier, kind, mid, g, rec_main, ms, jit_shift):
    V = pl['V']
    a = np.array(res['axis'], float)
    a /= np.linalg.norm(a)
    a2 = -a
    perp2 = np.array([-a2[1], a2[0]])
    sph = np.array(res['end_model']['sphere']['acropodion'], float)             # tangent-sphere toe end: front of the sphere at the height of its centre
    spec = np.array(res['acropodion'], float)                                   # specification's rule on the hull
    rho = float(res['toe_rho'])
    centre = np.array([*(sph[:2] + rho * a2), sph[2]])
    O = np.array([sph[0], sph[1], 0.0])
    pt = V[tr['j_ac']]                                                          # the scan's acropodion (specification), placed
    t_true = to_scene(pt[None, :], O, a2)[0]
    Pcap, mid_y = HS.cap_points(V, pt, a2, pl['FL'], ahead_mm=TOE_AHEAD_MM, z_max=TOE_Z_MAX_MM)
    h = HS.support_function(Pcap)
    t_cap = np.array([t_true[0], t_true[1] + mid_y])
    ax_true = np.asarray(pl['axis'], float) / np.linalg.norm(pl['axis'])
    r = dict(kind=kind, mesh=mid, group=g, tier=tier, foot=pl['foot'], FL_true=pl['FL'], FW_true=pl['FW'], shift_mm=pl['shift_mm'], end='toe',
             axis_b4=a2.tolist(), axis_true=(-ax_true).tolist(), axis_err_deg=float(np.degrees(np.arccos(np.clip(a2 @ -ax_true, -1, 1)))),
             sphere_pternion=sph.tolist(), spec_pternion=spec.tolist(), heel_rho=rho, heel_centre_z=float(sph[2]), pternion_true=pt.tolist(),
             err_sphere=float((sph[:2] - pt[:2]) @ a2), err_spec=float((spec[:2] - pt[:2]) @ a2), flags=res['qc']['flags'], heel_rays=res['toe_rays'],
             FL_b4_sphere=float(res['end_model']['sphere']['FL']), FL_b4_spec=float(res['FL']), t_true=t_true.tolist(), t_cap=t_cap.tolist(),
             front_profile=front_profile(Pcap), front_profile_y=PROFILE_Y.tolist(), cap_n=int(len(Pcap)),
             heel_pternion_main=rec_main['sphere_pternion'])
    r.update(toe_hull_features(hull, a2, float(sph[:2] @ a2), float(centre[:2] @ perp2)))
    obs_view, obs_uv, obs_s, obs_sp, obs_dist = [], [], [], [], []
    for vi in range(3):
        c = contours[vi]
        if len(c) < 20:
            continue
        s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        o = rear_observations(cams[vi], c, s_arc, centre, rho, O, a2)
        if o is None:
            continue
        sel = np.arange(0, len(o['idx']), OBS_STEP)
        obs_view.append(np.full(len(sel), vi, np.int8))
        obs_uv.append(o['uv'][sel])
        obs_s.append(o['s_arc'][sel])
        obs_sp.append(o['sP'][sel])
        obs_dist.append(o['dist'][sel])
    arrays = dict(h=h.astype(np.float32))
    if obs_view:
        arrays.update(obs_view=np.concatenate(obs_view), obs_uv=np.concatenate(obs_uv).astype(np.float32), obs_s=np.concatenate(obs_s).astype(np.float32),
                      obs_sP=np.concatenate(obs_sp).astype(np.float32), obs_dist=np.concatenate(obs_dist).astype(np.float32))
        sp_all = np.concatenate(obs_sp)
        r['obs_sP_median'], r['obs_sP_min'], r['obs_sP_max'] = float(np.median(sp_all)), float(sp_all.min()), float(sp_all.max())
    r['n_obs'] = [int(np.sum(arrays['obs_view'] == v)) if 'obs_view' in arrays else 0 for v in range(3)]
    return r, arrays


# --------------------------------------------------------------------------------------------------------------------------------------------------- driver

def process(job):
    data, runs_dir, tag, kind, mid, spec, out_dir, seed, tiers, check = job
    f_w2 = os.path.join(out_dir, 'w2', kind, mid + '.json')
    f_toe = os.path.join(out_dir, 'toe', kind, mid)
    if os.path.exists(f_toe + '.json'):
        return mid, 'cached'
    t0 = time.time()
    try:
        src = json.load(open(os.path.join(runs_dir, tag, kind, mid + '.json')))
        by_group = {(r['group'], r['tier']): r for r in src['runs'] if 'error' not in r}
        groups = R.load_groups(data)
        V0, F0, leg0 = load_mesh(spec)
        chosen, _ = choose_groups(mid, kind, V0, F0, leg0, groups, seed)
        truth = {}
        for foot in sorted({pl['foot'] for _, pl in chosen}):
            Vo, Fo = (V0, F0) if foot == 'R' else R.mirror(V0, F0)
            m = measure_foot(Vo, Fo, footedness='right' if foot == 'R' else 'left')
            lm = m['landmarks']
            truth[foot] = dict(M1_z=float(lm['M1'][2]), M5_z=float(lm['M5'][2]), FW=float(m['FW']), FL=float(m['FL']), medial_sign=int(m['medial_sign']),
                               j_toe2=int(np.argmin(np.linalg.norm(Vo - np.asarray(lm['toe2'], float), axis=1))), j_ac=int(np.argmin(np.linalg.norm(Vo - np.asarray(lm['acropodion'], float), axis=1))))
        w2_recs, toe_runs, toe_arrs = [], [], {}
        n_check = 0
        for g, pl in chosen:
            tr = truth[pl['foot']]
            ms = 1 if pl['foot'] == 'R' else -1
            params = Params(box=BOX, sigma_px=SIGMA_B4_PX, end_mode='spec')
            for tier in tiers:
                rec = by_group.get((g, tier))
                if rec is None:
                    continue
                try:
                    cams, jit = jittered_masks(pl, groups[g], tier, mid, g, kind, seed, 1.0, 15.0)
                    hull = VisualHull(cams, [Silhouette(m, pad=PAD[tier]) for m in jit])
                    contours = [drop_border(contour_from_mask(m), m.shape) for m in jit]
                    res = measure_direct(cams, None, contours, ms, params, hull=hull, bounds=False)
                    chk = None
                    if n_check < check:                                               # the re-rendered masks give B4's record
                        chk = dict(tier=tier, axis_diff=float(np.abs(np.array(res['axis']) - np.array(rec['axis_b4'])).max()),
                                   sphere_diff=float(np.abs(np.array(res['end_model']['sphere']['pternion']) - np.array(rec['sphere_pternion'])).max()))
                        n_check += 1
                    if tier == 'frame':
                        m1, m5, sm1, sm5 = hull_profiles(hull, rec, ms, params)
                        w = dict(group=g, foot=pl['foot'], tier=tier, truth={k: v for k, v in tr.items() if not k.startswith('j_')}, m1=m1.tolist(), m5=m5.tolist(), s_m1=sm1.tolist(),
                                 s_m5=sm5.tolist(), FL_b4=rec['FL_b4_sphere'], heel_rho=rec['heel_rho'], heel_centre_z=rec['heel_centre_z'], flags=rec['flags'],
                                 FW_b4=float(res['FW']), toe=toe_check(pl, res, tr, ms))
                        if chk:
                            w['check'] = chk
                        w2_recs.append(w)
                    r, arr = toe_record(pl, res, tr, hull, cams, contours, tier, kind, mid, g, rec, ms, None)
                    if chk:
                        r['check'] = chk
                    toe_runs.append(r)
                    for k_, v_ in arr.items():
                        toe_arrs[f'{len(toe_runs) - 1}_{k_}'] = v_
                except Exception:                                                    # noqa: BLE001
                    toe_runs.append(dict(kind=kind, mesh=mid, group=g, tier=tier, error=traceback.format_exc()))
        os.makedirs(os.path.dirname(f_toe), exist_ok=True)
        np.savez_compressed(f_toe + '.npz', **toe_arrs)
        json.dump(dict(kind=kind, mesh=mid, runs=toe_runs, seconds=time.time() - t0), open(f_toe + '.json', 'w'), default=float)
        if w2_recs:
            os.makedirs(os.path.dirname(f_w2), exist_ok=True)
            json.dump(dict(kind=kind, mesh=mid, runs=w2_recs, z_grid=Z_GRID), open(f_w2, 'w'), default=float)
        return mid, f'ok {len(toe_runs)} {time.time() - t0:.0f}s'
    except Exception:                                                                # noqa: BLE001
        os.makedirs(os.path.dirname(f_toe), exist_ok=True)
        json.dump(dict(kind=kind, mesh=mid, error=traceback.format_exc()), open(f_toe + '.json', 'w'))
        return mid, 'error'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--kinds', nargs='+', default=['uq_fBW', 'f3d_A', 'f3d_mv', 'uq_mBW'])
    ap.add_argument('--tiers', nargs='+', default=['frame', 'rect'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--check', type=int, default=1, help='renders per scan on which the B4 re-run is compared with the main record')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--stride', type=int, default=1)
    a = ap.parse_args()
    jobs = [(a.data, a.runs, a.tag, kind, mid, spec, a.out, a.seed, a.tiers, a.check) for kind in a.kinds for mid, spec in mesh_list(a.data, kind)[::a.stride]]
    if a.limit:
        jobs = jobs[:a.limit]
    with Pool(a.workers) as pool:
        for i, (mid, st) in enumerate(pool.imap_unordered(process, jobs)):
            print(f'{i + 1}/{len(jobs)} {mid} {st}', flush=True)


if __name__ == '__main__':
    main()
