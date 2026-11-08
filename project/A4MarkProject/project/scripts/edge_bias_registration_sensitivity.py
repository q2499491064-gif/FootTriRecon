"""How much a rigid registration error of the scan moves the edge-bias numbers (b, SD_view, SD_class, sigma_edge) on Foot3D Multiview.

    python scripts/edge_bias_registration_sensitivity.py --data <FootTriRecon-data> --out <dir> [--report <md>] [--workers 3] [--shift 2 --yaw 1 --dz 0.5]

The acceptance data (P01, P02) put the scan into the photo frame by a registration of its own (sheet rectangle, or the ink print), good to some mm and degrees, not exactly.  On Foot3D the scan and the cameras
share the dataset frame, so the true registration error is zero; here the scan is moved rigidly by a known amount before it is rendered against the SAM masks, the way the run of `edge_bias_foot3d.py --deploy` renders it
(deployed classes from B4's axis and the visual hull, scan classes for the contact shadow), and b, SD_view, SD_class and sigma_edge are recomputed.  What comes out is how far each moves for a given registration
error: the extra term for sigma_edge, and whether b itself is safe.  No size error is read; all 13 cases without 0042 (as the accepted deploy run) enter, no view or segment is selected.

Perturbations (mm, degrees): along the foot axis +-shift, across it +-shift, yaw +-yaw about the foot centre, height +-dz (the contact shadow is cut again at 4 mm by the moved scan), and two combinations.
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import edge_bias_foot3d as ebf  # noqa: E402
from b4_eval_foot3d import camera_from_entry  # noqa: E402
from direct_measure import edge_bias as eb  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CASES = [c for c in ebf.CASES if c != '0042']              # the main set of the accepted run: 13 cases, 39 views


def perturbations(shift, yaw, dz):
    """name -> (along mm, across mm, yaw deg, dz mm)."""
    p = {'none': (0.0, 0.0, 0.0, 0.0)}
    for s in (+1, -1):
        p[f'along {s * shift:+g} mm'] = (s * shift, 0.0, 0.0, 0.0)
    for s in (+1, -1):
        p[f'across {s * shift:+g} mm'] = (0.0, s * shift, 0.0, 0.0)
    for s in (+1, -1):
        p[f'yaw {s * yaw:+g} deg'] = (0.0, 0.0, s * yaw, 0.0)
    for s in (+1, -1):
        p[f'height {s * dz:+g} mm'] = (0.0, 0.0, 0.0, s * dz)
    p[f'along+across {shift:g} mm, yaw {yaw:g} deg'] = (shift, shift, yaw, 0.0)
    p[f'along+across -{shift:g} mm, yaw -{yaw:g} deg'] = (-shift, -shift, -yaw, 0.0)
    return p


def move(V, axis_xy, centre_xy, along, across, yaw_deg, dz):
    """The scan moved rigidly: along / across the foot axis (mm), turned about the vertical axis through `centre_xy`, lifted by dz."""
    a = np.asarray(axis_xy, float)
    a = a / np.linalg.norm(a)
    n = np.array([-a[1], a[0]])
    t = np.radians(yaw_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    W = V.copy()
    W[:, :2] = (V[:, :2] - centre_xy) @ R.T + centre_xy + along * a + across * n
    W[:, 2] = V[:, 2] + dz
    return W


def one_case(args):
    data, sid, side, perts = args
    try:
        V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
        V = V * 1000.0
        Vf = V - np.array([0.0, 0.0, ebf.FLOOR])
        m = measure_foot(Vf, F, footedness=side)
        axis, pt, FL, ms = m['axis']['direction'], m['landmarks']['pternion'], m['FL'], m['medial_sign']
        cls0 = eb.face_classes(Vf, F, axis, pt, FL, ms)
        centre = Vf[Vf[:, 2] < 100.0][:, :2].mean(0)
        b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
            masks = []
            for vid in ids:
                name = [n for n in z.namelist() if n.endswith(f'{sid}/{vid}.png')][0]
                masks.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
        cams0 = [camera_from_entry(cam_all[vid]) for vid in ids]
        clf, _ = ebf.deployed_setup(cams0, masks, side)                                     # the deployed classifier does not depend on the scan: built once
        out = dict(sid=sid, perts={})
        for name, (al, ac, yaw, dz) in perts.items():
            Vp = move(V, axis[:2], centre, al, ac, yaw, dz)
            cls = cls0 if dz == 0.0 else eb.face_classes(Vp - np.array([0.0, 0.0, ebf.FLOOR]), F, axis, pt, FL, ms)           # a lifted scan has another contact shadow
            views = {}
            for k, vid in enumerate(ids):
                r = eb.edge_bias_view(Vp, F, cls, cams0[k], masks[k], classifier=clf.get(k))
                v = dict(mm_per_px=r['mm_per_px'], ids=r['ids'].tolist(), b=np.round(r['b'], 3).tolist())
                if 'deploy' in r:
                    d = r['deploy']
                    v['deploy'] = dict(ids=d['ids'].tolist(), scan_ids=d['scan_ids'].tolist(), b=np.round(d['b'], 3).tolist())
                views[vid] = v
            out['perts'][name] = views
        return out
    except Exception:                                                                        # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


def pooled_for(res, name):
    """b and sigma_edge of one perturbation over all cases (`eb.edge_sigma`, deployed classes)."""
    units, dep = [], []
    for r in res:
        for v in r['perts'][name].values():
            units.append(dict(ids=np.array(v['ids']), b=np.array(v['b']), mm_per_px=v['mm_per_px']))
            if 'deploy' in v:
                dep.append(dict(ids=np.array(v['deploy']['scan_ids']), dep_ids=np.array(v['deploy']['ids']), b=np.array(v['deploy']['b']), mm_per_px=v['mm_per_px']))
    s = eb.edge_sigma(units, dep or None)
    return dict(b=s['b_mm'], sd_view=s['sd_view_mm'], sd_view_robust=s['sd_view_robust_mm'], sd_class_deploy=s['sd_class_deploy_mm'], sd_class_scan=s['sd_class_scan_mm'],
                sigma_edge=s['sigma_edge_mm'], sigma_edge_scan_classes=s['sigma_edge_scan_classes_mm'], class_medians_deploy=s['class_medians_deploy_mm'], class_medians_scan=s['class_medians_scan_mm'],
                n_views=s['n_views'], n_pixels=s['n_pixels_scalar'], n_cases=len(res))


def markdown(S, shift, yaw, dz):
    base = S['none']
    L = [f'# 扫描刚性配准误差对边缘偏差的影响（Foot3D，{base["n_cases"]} 例 {base["n_views"]} 视图，扫描移 {shift:g} mm / 转 {yaw:g}°，高度 {dz:g} mm）', '',
         '扫描和相机在数据集里共用坐标系，真实配准误差为零；这里把扫描按已知量刚性移动后再渲染、与未精修的 SAM 掩膜比较，重算标量 b 与 σ_边缘（部署类，与已采纳的 deploy 运行同口径）。'
         'Δ 是相对"none"（未移动）的变化；"额外 σ" = sqrt(σ_边缘² − σ_边缘(none)²)，即这个配准误差折成边缘项后多出来的量（σ_边缘变小时记 0）；只作说明，P01、P02 的 σ_边缘取实测值，不叠加这一项。', '',
         '| 扰动 | b (mm) | Δb | SD_视图 | SD_类（部署类） | SD_类（扫描类） | σ_边缘 | Δσ_边缘 | 额外 σ |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, x in S.items():
        extra = float(np.sqrt(max(x['sigma_edge'] ** 2 - base['sigma_edge'] ** 2, 0.0)))
        L.append(f"| {name} | {x['b']:+.2f} | {x['b'] - base['b']:+.2f} | {x['sd_view']:.2f} | {x['sd_class_deploy']:.2f} | {x['sd_class_scan']:.2f} | {x['sigma_edge']:.2f} | {x['sigma_edge'] - base['sigma_edge']:+.2f} | {extra:.2f} |")
    pert = [n for n in S if n != 'none']
    db = max(abs(S[n]['b'] - base['b']) for n in pert)
    ex = {n: float(np.sqrt(max(S[n]['sigma_edge'] ** 2 - base['sigma_edge'] ** 2, 0.0))) for n in pert}
    L += ['', f'* b 的最大变化 {db:.2f} mm（所有扰动里）；额外 σ 最大 {max(ex.values()):.2f} mm（{max(ex, key=ex.get)}）。', '']
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--shift', type=float, default=2.0)
    ap.add_argument('--yaw', type=float, default=1.0)
    ap.add_argument('--dz', type=float, default=0.5)
    ap.add_argument('--c2', default=os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json'))
    ap.add_argument('--cases', nargs='*', default=CASES)
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    perts = perturbations(a.shift, a.yaw, a.dz)
    path = os.path.join(a.out, 'registration_sensitivity_raw.json')
    if a.report_only:
        res = json.load(open(path))['cases']
    else:
        side = {r['sid']: r['footedness_inferred'] for r in json.load(open(a.c2))['rows']}
        with Pool(a.workers) as pool:
            res = pool.map(one_case, [(a.data, s, side[s], perts) for s in a.cases])
        bad = [r for r in res if 'error' in r]
        for r in bad:
            print(r['sid'], 'ERROR', r['error'][-500:])
        if bad:
            raise SystemExit(1)
        json.dump(dict(cases=res, perturbations=perts), open(path, 'w'))
    S = {name: pooled_for(res, name) for name in perts}
    json.dump(S, open(os.path.join(a.out, 'registration_sensitivity.json'), 'w'), indent=1, default=float)
    L = markdown(S, a.shift, a.yaw, a.dz)
    if a.report:
        open(a.report, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
