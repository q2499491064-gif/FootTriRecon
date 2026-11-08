"""Known-offset check of `measurement/region_deviation.py` on the Foot3D Multiview GT scans (closed-loop route, phase 1 completion test).

Each GT scan is the reference; the "mesh" is the same scan with a known change, so the right answer is known exactly.  This proves the program reads what is there,
not how good any reconstruction is.

    zones     a different offset per zone along the outward normal (smoothed over the mesh so the surface does not tear); expected per zone = the injected field
              averaged over the zone's scan samples; read back in r0: |read - expected| <= 0.2 mm in every zone (scan_to_mesh; mesh_to_scan reported beside)
    sign      the whole scan moved out by +1.5 mm and in by -1.5 mm: every zone reads +-1.5 within 0.2 mm (a sign error shows as 3 mm)
    pose      the scan moved 3 mm along the foot axis and turned 2 degrees about z: r0 shows it as deviation, planar ICP gives the move back (within 0.3 mm /
              0.2 degrees) and every zone reads 0 within 0.2 mm
    far       a dorsal disc of 15 mm radius pushed out 15 mm: those points stay in the statistics (n unchanged) and are counted in far_frac

    python scripts/region_deviation_foot3d_check.py --gt <dir with 00NN/mesh.obj> --out <dir> [--n 40000] [--cases 0035,0036]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement import region_deviation as rd  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

TOL_MM = 0.2
ZONE_OFFSETS = dict(toe=2.0, forefoot=-1.0, dorsum=1.5, waist_medial=-1.5, waist_lateral=0.5, heel=-2.0)


def smooth_field(F, f, iters):
    """Average each vertex value with its neighbours `iters` times (uniform graph Laplacian)."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=len(f)).astype(float)
    for _ in range(iters):
        acc = np.bincount(e[:, 0], weights=f[e[:, 1]], minlength=len(f))
        f = np.where(deg > 0, 0.5 * f + 0.5 * acc / np.maximum(deg, 1), f)
    return f


def field_at(points, V, F, f):
    _, q, face = rd.closest_on_surface(points, V, F)
    w = rd.barycentric(q, V[F[face, 0]], V[F[face, 1]], V[F[face, 2]])
    return (w * f[F[face]]).sum(1)


def check_case(V, F, n, smooth_iters):
    frame = rd.foot_frame(V, F, 'L')                      # Foot3D Multiview: all left feet
    vn = rd.outward_normals(V, F)[0]
    p = dict(rd.DEFAULTS, n=n)
    lab, _, _ = rd.zone_labels(V, vn, frame, p)
    rows = {}
    # zones
    f = smooth_field(F, np.array([ZONE_OFFSETS[z] for z in lab]), smooth_iters)
    r = rd.evaluate(V, F, V + f[:, None] * vn, F, 'L', modes=('r0',), frame=frame, params=dict(n=n), keep_samples=True)
    smp = r['modes']['r0']['samples']
    expect = field_at(smp['scan_points'], V, F, f)
    zr = {}
    _, mth1, _ = rd.zone_labels(smp['scan_points'], rd.interp_normal(V, F, vn, rd.closest_on_surface(smp['scan_points'], V, F)[2], smp['scan_points']), frame, p)
    for z in rd.ZONES + rd.EXTRA_ZONES:
        m = mth1 if z == 'mth1' else smp['scan_zone'] == z
        got = r['modes']['r0']['zones'][z]
        exp = float(expect[m].mean()) if m.any() else None
        zr[z] = dict(expected=exp, scan_to_mesh=got['scan_to_mesh'].get('mean'), mesh_to_scan=got['mesh_to_scan'].get('mean'),
                     diff=None if exp is None else got['scan_to_mesh']['mean'] - exp, diff_mesh_to_scan=None if exp is None else got['mesh_to_scan']['mean'] - exp)
    rows['zones'] = dict(per_zone=zr, max_abs_diff=max(abs(v['diff']) for v in zr.values() if v['diff'] is not None),
                         max_abs_diff_mesh_to_scan=max(abs(v['diff_mesh_to_scan']) for v in zr.values() if v['diff_mesh_to_scan'] is not None))
    # sign
    for off in (1.5, -1.5):
        r = rd.evaluate(V, F, V + off * vn, F, 'L', modes=('r0',), frame=frame, params=dict(n=n))
        got = {z: v['scan_to_mesh']['mean'] for z, v in r['modes']['r0']['zones'].items()}
        rows[f'sign_{off:+g}'] = dict(per_zone=got, max_abs_diff=max(abs(g - off) for g in got.values()))
    # pose
    ax = np.asarray(frame['axis'])
    ang = np.radians(2.0)
    c = V.mean(0)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    shift = np.r_[3.0 * ax, 0.0]
    Vp = (V - c) @ Rz.T + c + shift
    r = rd.evaluate(V, F, Vp, F, 'L', modes=('r0', 'planar'), frame=frame, params=dict(n=n))
    reg = r['modes']['planar']['registration']
    Rb, tb = np.array(reg['R']), np.array(reg['t'])
    back = (Vp @ Rb.T + tb) - V                                       # residual of the recovered inverse motion over the foot
    pl = {z: v['scan_to_mesh']['mean'] for z, v in r['modes']['planar']['zones'].items()}
    rows['pose'] = dict(r0=dict(toe=r['modes']['r0']['zones']['toe']['scan_to_mesh']['mean'], heel=r['modes']['r0']['zones']['heel']['scan_to_mesh']['mean']),
                        planar_yaw_deg=reg['yaw_deg'], yaw_err_deg=abs(reg['yaw_deg'] + 2.0), recovered_motion_residual_mm=float(np.abs(back).max()),
                        planar_per_zone=pl, max_abs_diff=max(abs(g) for g in pl.values()))
    # far
    h = V[:, 2] - frame['z_c']
    top = np.flatnonzero((lab == 'dorsum') & (h >= 40.0) & (h <= 65.0))  # inside the compared height band (the GT goes up the leg to 200 mm)
    centre = V[top[np.argmin(np.linalg.norm(V[top] - V[top].mean(0), axis=1))]]
    disc = (np.linalg.norm(V - centre, axis=1) <= 15.0).astype(float)
    base = rd.evaluate(V, F, V, F, 'L', modes=('r0',), frame=frame, params=dict(n=n))['modes']['r0']
    r = rd.evaluate(V, F, V + 15.0 * disc[:, None] * vn, F, 'L', modes=('r0',), frame=frame, params=dict(n=n))['modes']['r0']
    rows['far'] = dict(n_base=base['whole']['scan_to_mesh']['n'], n_far_run=r['whole']['scan_to_mesh']['n'], far_frac_whole=r['whole']['scan_to_mesh']['far_frac'],
                       far_frac_dorsum=r['zones']['dorsum']['scan_to_mesh']['far_frac'], dorsum_mean=r['zones']['dorsum']['scan_to_mesh']['mean'],
                       kept=bool(base['whole']['scan_to_mesh']['n'] == r['whole']['scan_to_mesh']['n'] and r['whole']['scan_to_mesh']['far_frac'] > 0))
    rows['frame'] = frame
    rows['pass'] = dict(zones=rows['zones']['max_abs_diff'] <= TOL_MM, sign=max(rows['sign_+1.5']['max_abs_diff'], rows['sign_-1.5']['max_abs_diff']) <= TOL_MM,
                        pose=rows['pose']['max_abs_diff'] <= TOL_MM and rows['pose']['recovered_motion_residual_mm'] <= 0.3 and rows['pose']['yaw_err_deg'] <= 0.2,
                        far=rows['far']['kept'])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--gt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=40000)
    ap.add_argument('--smooth-iters', type=int, default=20)
    ap.add_argument('--cases', default='')
    a = ap.parse_args()
    gt = Path(a.gt)
    cases = a.cases.split(',') if a.cases else sorted(d.name for d in gt.iterdir() if (d / 'mesh.obj').exists())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for sid in cases:
        t0 = time.time()
        V, F = load_obj(str(gt / sid / 'mesh.obj'))
        try:
            res[sid] = check_case(V * 1000.0, F, a.n, a.smooth_iters)
        except Exception as e:  # noqa: BLE001 - one broken case must not hide the others
            res[sid] = dict(error=f'{type(e).__name__}: {e}')
        res[sid]['seconds'] = round(time.time() - t0, 1)
        print(sid, res[sid].get('pass', res[sid].get('error')), res[sid]['seconds'], 's', flush=True)
    (out / 'region_deviation_foot3d_check.json').write_text(json.dumps(dict(version=rd.VERSION, tol_mm=TOL_MM, n=a.n, zone_offsets=ZONE_OFFSETS, cases=res), indent=1, default=float), encoding='utf-8')
    ok = [s for s, r in res.items() if 'pass' in r]
    lines = [f'# region_deviation known-offset check on Foot3D ({len(ok)}/{len(res)} cases ran; n = {a.n} samples per side; tolerance {TOL_MM} mm)', '',
             '| case | zones max diff (s->m / m->s) | sign max diff | pose: zones max / motion residual / yaw err | far kept (far frac) | pass |', '|---|---|---|---|---|---|']
    for s in cases:
        r = res[s]
        if 'pass' not in r:
            lines.append(f'| {s} | {r.get("error")} | | | | no |')
            continue
        sg = max(r['sign_+1.5']['max_abs_diff'], r['sign_-1.5']['max_abs_diff'])
        lines.append(f'| {s} | {r["zones"]["max_abs_diff"]:.3f} / {r["zones"]["max_abs_diff_mesh_to_scan"]:.3f} | {sg:.3f} | {r["pose"]["max_abs_diff"]:.3f} / '
                     f'{r["pose"]["recovered_motion_residual_mm"]:.3f} / {r["pose"]["yaw_err_deg"]:.3f} | {r["far"]["kept"]} ({r["far"]["far_frac_whole"]:.3f}) | '
                     f'{"yes" if all(r["pass"].values()) else "no: " + ", ".join(k for k, v in r["pass"].items() if not v)} |')
    (out / 'region_deviation_foot3d_check.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
