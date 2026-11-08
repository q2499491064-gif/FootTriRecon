"""v3 part A, A7 real-photograph probe of candidate 1 (diagnostic only, camera-only): the heel end point from the real masks of the photograph groups with the support-function
prior trained on the renders, next to the current B4 end points.

Input is what `b4_run_c5.py` reads (`<data>/<inputs>/cameras.json`, `groups.json`) and a mask zip (`<group>/<view>.png`, 480 x 640): the A2 ends-60 masks by default of the
caller.  No scan, no truth value and no per-person number is read or written; the output only holds the B4 axis, the B4 tangent-sphere and specification end points, the
candidate-1 translation `t_x` of the true pternion relative to the sphere end along the B4 axis (> 0: the pternion lies in front of the sphere end, FL is shorter by t_x),
its posterior sd, and the candidate-1 pternion in the paper-corner frame.  The scan reference is compared outside this script (locally, where the scans are).

The prior is `prior_<set>_<tier>.npz` of `v3a_analyze.py --stages prior` (the support functions of every render of the training set and the chosen k); the photographs are of
the 480 x 640 frame tier.  With `--prior-toe` (`prior_toe_uq_fBW_<tier>.npz` of `v3a_toe_analyze.py --stages prior`) the toe end is also estimated, by the toe support-function prior (A4b)
and by the local toe-tip fit T1 (A4c); `toe_t_x` is then the position of the true acropodion relative to B4's toe sphere front along -axis (> 0: behind the sphere front, FL shorter by toe_t_x).
FL by both ends: FL_b4_sphere - c1_t_x - toe_t_x.

    python scripts/v3a_real_check.py --data <data repo> --inputs derived/p2scan_photo_compare/b4_inputs --masks <masks_480.zip> --prior prior_uq_fBW_frame.npz [--prior-toe prior_toe_uq_fBW_frame.npz] --out real_check_p2.json
"""
import argparse
import json
import os
import sys
import zipfile

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_models as M  # noqa: E402
import v3a_toe_analyze as TA  # noqa: E402
from b4_run_c5 import A4_HALF, BOX, SIGMA_PX, VIEWS, camera_from_entry  # noqa: E402,F401
from direct_measure import heel_support as HS  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from v3a_runs import OBS_STEP, rear_observations  # noqa: E402

SIL_PAD = 60                       # the pad of the silhouettes of the C5 runs (b4_run_c5: run(..., 60, ...))


def load_prior(path):
    z = np.load(path, allow_pickle=False)
    info = dict(n_train=int(len(z['H'])), k=int(z['k']), source=str(z['source']))
    if 'radius_mean' in z.files:
        info.update(radius_mean=float(z['radius_mean']), radius_sd=float(z['radius_sd']))
    return HS.PPCA(z['H'].astype(float)), int(z['k']), info


def observations(cams, contours, centre, rho, O, a):
    obs = dict(view=[], uv=[], s=[], sP=[])
    for vi in range(3):
        c = contours[vi]
        if len(c) < 20:
            continue
        s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        o = rear_observations(cams[vi], c, s_arc, centre, rho, O, a)
        if o is None:
            continue
        sel = np.arange(0, len(o['idx']), OBS_STEP)
        obs['view'].append(np.full(len(sel), vi, np.int8))
        obs['uv'].append(o['uv'][sel])
        obs['s'].append(o['s_arc'][sel])
        obs['sP'].append(o['sP'][sel])
    return dict(obs_view=np.concatenate(obs['view']) if obs['view'] else np.zeros(0, np.int8), obs_uv=np.concatenate(obs['uv']) if obs['uv'] else np.zeros((0, 2)),
                obs_s=np.concatenate(obs['s']) if obs['s'] else np.zeros(0), obs_sP=np.concatenate(obs['sP']) if obs['sP'] else np.zeros(0))


def toe_end(res, cams, contours, group, ppca, k, radius):
    """A4b and T1 on the real masks: dict(toe_t_x, toe_sd_tx, toe_t1_t_x, ...) in the flipped frame of `v3a_pass2.py` (see the module docstring)."""
    a = np.array(res['axis'], float)
    a /= np.linalg.norm(a)
    a2 = -a
    sph = np.array(res['end_model']['sphere']['acropodion'], float)
    rho = float(res['toe_rho'])
    centre = np.array([*(sph[:2] + rho * a2), sph[2]])
    O = np.array([sph[0], sph[1], 0.0])
    arr = observations(cams, contours, centre, rho, O, a2)
    run = dict(rec=dict(axis_b4=a2, sphere_pternion=sph, heel_rho=rho, FL_b4_sphere=float(res['end_model']['sphere']['FL']), tier='frame', group=group), arr=arr, cams=cams)
    out = dict(toe_sphere_front_xy=sph[:2].tolist(), toe_spec_xy=np.asarray(res['acropodion'], float)[:2].tolist(), toe_rho=rho)
    rays = M.build_rays(run, None, TA.CFG)
    if rays is not None:
        r = HS.condition(rays, ppca, k)
        if np.isfinite(r['t_x']):
            out.update(toe_t_x=float(r['t_x']), toe_sd_tx=float(r['sd_tx']), toe_c1_xy=(sph[:2] + r['t_x'] * a2).tolist(), toe_n_rays_used=int(r['n_used']), toe_converged=bool(r['converged']))
    if radius is not None:
        t1 = TA.t1_estimate(run, None, radius[0], radius[1])
        if t1 is not None:
            out.update(toe_t1_t_x=t1['est'], toe_t1_radius=t1['radius'], toe_t1_n_rays=t1['n_rays'], toe_t1_xy=(sph[:2] + t1['est'] * a2).tolist())
    return out


def run_group(group, cams_json, info, mask_zip, ppca, k, sd_mode='remap', toe=None):
    cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
    with zipfile.ZipFile(mask_zip) as z:
        masks = [cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for v in VIEWS]
    contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
    sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
    ms = 1 if info['footedness'] == 'R' else -1
    hull = VisualHull(cams, [Silhouette(m, pad=SIL_PAD, sd_mode=sd_mode) for m in masks])
    params = Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd, end_mode='spec')
    res = measure_direct(cams, None, contours, ms, params, hull=hull)
    a = np.array(res['axis'], float)
    a /= np.linalg.norm(a)
    sph = np.array(res['end_model']['sphere']['pternion'], float)
    rho = float(res['heel_rho'])
    centre = np.array([*(sph[:2] + rho * a), sph[2]])
    O = np.array([sph[0], sph[1], 0.0])
    rec = dict(group=group, footedness=info['footedness'], axis_b4=a.tolist(), sphere_pternion_xy=sph[:2].tolist(), spec_pternion_xy=np.asarray(res['pternion'], float)[:2].tolist(),
               heel_rho=rho, heel_centre_z=float(sph[2]), FL_b4_sphere=float(res['end_model']['sphere']['FL']), FL_b4_spec=float(res['FL']), flags=list(res['qc']['flags']))
    arr = observations(cams, contours, centre, rho, O, a)
    run = dict(rec=dict(axis_b4=a, sphere_pternion=sph, heel_rho=rho, FL_b4_sphere=rec['FL_b4_sphere'], tier='frame', group=group), arr=arr, cams=cams)
    if toe is not None:
        rec['toe'] = toe_end(res, cams, contours, group, toe[0], toe[1], (toe[2]['radius_mean'], toe[2]['radius_sd']) if 'radius_mean' in toe[2] else None)
    rays = M.build_rays(run, None, M.Cfg())
    if rays is None:
        rec.update(c1_t_x=None, c1_sd_tx=None, error='no usable rays')
        return rec
    r = HS.condition(rays, ppca, k)
    if not np.isfinite(r['t_x']):
        rec.update(c1_t_x=None, c1_sd_tx=None, error=r.get('error', 'no solution'), n_rays_used=r['n_used'])
        return rec
    rec.update(c1_t_x=float(r['t_x']), c1_sd_tx=float(r['sd_tx']), c1_pternion_xy=(sph[:2] + r['t_x'] * a).tolist(), dFL_heel_mm=float(-r['t_x']), n_rays_used=int(r['n_used']),
               n_obs=[int(np.sum(arr['obs_view'] == v)) for v in range(3)], converged=bool(r['converged']), gap_rms_mm=float(r['gap_rms']))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--inputs', required=True, help='B4 input folder relative to --data (cameras.json, groups.json)')
    ap.add_argument('--masks', required=True, help='zip of <group>/<view>.png masks (480 x 640)')
    ap.add_argument('--prior', required=True)
    ap.add_argument('--prior-toe', default=None, help='toe prior of v3a_toe_analyze.py --stages prior: adds the toe end (A4b and T1)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--sd-mode', choices=['legacy', 'remap'], default='remap')
    a = ap.parse_args()
    ppca, k, pinfo = load_prior(a.prior)
    toe = load_prior(a.prior_toe) if a.prior_toe else None
    b4 = os.path.join(a.data, a.inputs)
    cams_json = json.load(open(os.path.join(b4, 'cameras.json')))
    info = json.load(open(os.path.join(b4, 'groups.json')))
    groups = a.groups or [g for g in info if g in cams_json['cameras']]
    out = dict(schema='v3a_real_check/2', prior=pinfo, prior_toe=None if toe is None else toe[2], masks=os.path.basename(a.masks), sd_mode=a.sd_mode, groups={})
    for g in groups:
        try:
            out['groups'][g] = run_group(g, cams_json, info[g], a.masks, ppca, k, a.sd_mode, toe)
        except Exception:                                                                   # noqa: BLE001
            import traceback
            out['groups'][g] = dict(group=g, error=traceback.format_exc())
        print(g, {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in out['groups'][g].items() if kk in ('c1_t_x', 'c1_sd_tx', 'n_rays_used', 'error')}, flush=True)
    json.dump(out, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
