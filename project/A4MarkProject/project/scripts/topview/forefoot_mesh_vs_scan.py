"""Forefoot of the MVP mesh against the scan on Foot3D Multiview (the interface with part 2, `shoe_cavity/forefoot_interface_20261023`, point 5): how far the mesh's forefoot envelope is
from the scan's, by zone, and the items (HVa, QVa, D12, W80, W90) measured on the mesh against the scan, all in the frame of the scan (pternion, axis, FL of `measure_foot`).

Envelopes:
    ortho        orthographic projection of each mesh onto the floor (the envelope over all heights; no camera)
    camera|z<k>  each mesh rendered with the most vertical Foot3D view of the case and rectified at z0 = k mm (`forefoot_foot3d.py`): the envelope the photo pipeline sees

Normal deviation: for every point of the scan outline (1 mm steps) with u = s / FL >= 0.55, the signed distance to the mesh outline, positive when the mesh lies outside the scan (mesh larger);
zones medial (0.55 <= u < 0.85, medial side), toe (u >= 0.85), lateral (0.55 <= u < 0.85, lateral side).  Per zone: the mean over the cases of the per-case mean, its SD over the cases, and the
pooled RMS (bias included) of all points - the sigma_m of the part-2 fusion.  Foot3D is public; the per-case records stay next to the summary.

    python scripts/topview/forefoot_mesh_vs_scan.py --data <FootTriRecon-data> --meshes <dir of <case>.obj> --out <dir> [--mesh-units m]
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
from b4_eval_foot3d import camera_from_entry, render_mesh_mask  # noqa: E402
from forefoot_foot3d import FLOOR, shift_camera, top_views  # noqa: E402
from measurement import topview_forefoot as T  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

U_MIN, U_TOE = 0.55, 0.85
ZONES = ('medial', 'toe', 'lateral')
ITEMS = ('HVa', 'QVa', 'D12', 'W80', 'W90')
Z0S = (10.0, 15.0)


def load_mm(path, scale):
    V, F = load_obj(path)
    V = np.asarray(V, float) * scale
    V[:, 2] -= FLOOR
    return V, np.asarray(F, int)


def zone_deviation(scan_xy, mesh_xy, frame, step=1.0):
    """{zone: deviations (mm)} of the scan outline points (u >= U_MIN, `step` mm apart) to the mesh outline; positive = mesh outside the scan."""
    pt, ax, ms, FL = frame
    S = T.resample_closed(T.to_frame(scan_xy, pt, ax, ms), step)
    M = T.to_frame(mesh_xy, pt, ax, ms).astype(np.float32).reshape(-1, 1, 2)
    out = {z: [] for z in ZONES}
    for s, t in S:
        u = s / FL
        if u < U_MIN:
            continue
        d = cv2.pointPolygonTest(M, (float(s), float(t)), True)            # > 0: the scan point is inside the mesh outline
        out['toe' if u >= U_TOE else ('medial' if t > 0 else 'lateral')].append(float(d))
    return out


def run_case(data, meshes, sid, side, cams, view, scale):
    Vs, Fs = load_mm(os.path.join(gt_root(data), sid, 'mesh.obj'), 1000.0)
    Vm, Fm = load_mm(os.path.join(meshes, f'{sid}.obj'), scale)
    m = measure_foot(Vs, Fs, footedness=side)
    ms = 1 if side == 'right' else -1
    frame = (np.array(m['landmarks']['pternion'], float), np.array(m['axis']['direction'], float), ms, float(m['FL']))
    pt, ax, _, FL = frame
    env = {'ortho': (T.ortho_outline(Vs, Fs), T.ortho_outline(Vm, Fm))}
    cam = shift_camera(camera_from_entry(cams[view]), FLOOR)
    us, um = T.mask_outline(render_mesh_mask(Vs, Fs, cam)), T.mask_outline(render_mesh_mask(Vm, Fm, cam))
    for z0 in Z0S:
        env[f'camera|z{z0:g}'] = (T.rectify(us, cam, z0), T.rectify(um, cam, z0))
    rec = dict(sid=sid, side=side, view=view, FL=FL, envelopes={})
    for key, (xs, xm) in env.items():
        a = T.forefoot_items(xs, pt, ax, FL, ms)
        b = T.forefoot_items(xm, pt, ax, FL, ms)
        dev = zone_deviation(xs, xm, frame)
        rec['envelopes'][key] = dict(scan={k: a.get(k) for k in ITEMS}, mesh={k: b.get(k) for k in ITEMS}, flags_scan=a['flags'], flags_mesh=b['flags'],
                                     zones={z: dict(n=len(v), mean=float(np.mean(v)) if v else None, rms=float(np.sqrt(np.mean(np.square(v)))) if v else None,
                                                    p05=float(np.quantile(v, .05)) if v else None, p95=float(np.quantile(v, .95)) if v else None) for z, v in dev.items()},
                                     _points={z: v for z, v in dev.items()})
    return rec


def fin(v):
    return v is not None and np.isfinite(v)


def summarize(recs):
    out = {}
    for key in recs[0]['envelopes']:
        ent = dict(zones={}, items={})
        for z in ZONES:
            means = [r['envelopes'][key]['zones'][z]['mean'] for r in recs if r['envelopes'][key]['zones'][z]['mean'] is not None]
            pts = np.concatenate([r['envelopes'][key]['_points'][z] for r in recs])
            ent['zones'][z] = dict(cases=len(means), mean=float(np.mean(means)), sd_cases=float(np.std(means, ddof=1)), rms_pooled=float(np.sqrt(np.mean(pts ** 2))),
                                   p05=float(np.quantile(pts, .05)), p95=float(np.quantile(pts, .95)))
        for it in ITEMS:
            e = [r['envelopes'][key]['mesh'][it] - r['envelopes'][key]['scan'][it] for r in recs if fin(r['envelopes'][key]['mesh'].get(it)) and fin(r['envelopes'][key]['scan'].get(it))]
            ent['items'][it] = dict(n=len(e), bias=float(np.mean(e)) if e else None, sd=float(np.std(e, ddof=1)) if len(e) > 1 else None)
        out[key] = ent
    return out


def report(s, n):
    L = ['# MVP 网格对扫描：前掌包络偏差（Foot3D）', '',
         f'{n} 例（MVP 推荐档网格，0042 无网格）。都在扫描的足轴框架里。法向偏差 = 网格 − 扫描，沿扫描轮廓外法向，正 = 网格在外（偏大）；mm。角度 °。', '']
    for key, ent in s.items():
        L += [f'## {key}', '', '| 区 | 例 | 各例均值的平均 | 各例均值的 SD | 合并 RMS（含偏差） | p05 / p95 |', '|---|---:|---:|---:|---:|---|']
        for z in ZONES:
            e = ent['zones'][z]
            L.append(f"| {z} | {e['cases']} | {e['mean']:+.2f} | {e['sd_cases']:.2f} | {e['rms_pooled']:.2f} | {e['p05']:+.2f} / {e['p95']:+.2f} |")
        L += ['', '| 项（网格 − 扫描） | n | 偏差 | SD |', '|---|---:|---:|---:|']
        for it in ITEMS:
            e = ent['items'][it]
            bias = '-' if e['bias'] is None else f"{e['bias']:+.2f}"
            sd = '-' if e['sd'] is None else f"{e['sd']:.2f}"
            L.append(f"| {it} | {e['n']} | {bias} | {sd} |")
        L.append('')
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--meshes', required=True)
    ap.add_argument('--mesh-units', choices=['m', 'mm'], default='m')
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    cams = json.load(open(os.path.join(a.data, a.inputs, 'cameras.json')))['cameras']
    views = top_views(cams)
    sides = {os.path.basename(f).split('_')[0]: json.load(open(f))['side'] for f in glob.glob(os.path.join(a.data, 'derived/b4_heights/f3d_eval/*_sam.json'))}
    os.makedirs(a.out, exist_ok=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.meshes, '*.obj'))):
        sid = os.path.splitext(os.path.basename(f))[0]
        r = run_case(a.data, a.meshes, sid, sides[sid], cams[sid], views[sid], 1000.0 if a.mesh_units == 'm' else 1.0)
        recs.append(r)
        print(sid, {k: {z: round(v['zones'][z]['mean'], 2) for z in ZONES} for k, v in r['envelopes'].items() if k == 'ortho'})
    s = summarize(recs)
    for r in recs:
        for e in r['envelopes'].values():
            e.pop('_points')
    json.dump(dict(summary=s, cases=recs), open(os.path.join(a.out, 'forefoot_mesh_vs_scan.json'), 'w'), indent=1, default=float)
    md = report(s, len(recs))
    open(os.path.join(a.out, 'forefoot_mesh_vs_scan.md'), 'w', encoding='utf-8').write(md)
    print(md)


if __name__ == '__main__':
    main()
