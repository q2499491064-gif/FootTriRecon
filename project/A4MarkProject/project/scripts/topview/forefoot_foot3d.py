"""Top-view forefoot items on Foot3D Multiview real photos (analysis plan `reports/俯视前掌指标_分析方案.md`, section 8.2: the check of z0 = 10 against z0 = 15 mm).

Per case the view whose optical axis is closest to the vertical (dataset z) among all views of `cameras.json`, its mask, the photo pipeline of the synthetic development
(`forefoot_synth.measure`: rectified outline at z0 = 10 / 15 / 20 mm, `topview_forefoot.forefoot_items`), against the same items on the orthographic projection of the scan
(`mesh.obj`), both in the frame of the scan (pternion, axis, FL of `measure_foot`).  World = dataset frame in mm with the sole on z = 0 (the scans sit 4.5 mm above the dataset
z = 0, `b4_eval_foot3d.py --floor`); cameras as `b4_eval_foot3d.camera_from_entry` (OpenCV, no distortion).

Mask kinds: `gt_render` = the scan rendered with the dataset camera (no leg; control: what a perfect segmentation gives), `sam` = SAM masks of these views (a zip `<case>/<view>.png`).

    python scripts/topview/forefoot_foot3d.py --data <FootTriRecon-data> --out <dir> [--sam-zip <masks zip>] [--views <json {case: view}>]
    python scripts/topview/forefoot_foot3d.py --analyze <dir> [--report <md>] [--json-out <json>]

Analysis (section 8.2): per mask kind and z0 the error SD of HVa, QVa, D12 and the median outline RMS distance; z0 = 10 counts only if, on the SAM masks, the median RMS at 10 <= the one
at 15 and the SD of HVa, QVa and D12 at 10 <= 1.1 x the one at 15.  Foot3D is public: the per-case records may stay with the code; the report holds aggregates and the tilts.
"""
import argparse
import glob
import json
import os
import sys
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
from b4_eval_foot3d import camera_from_entry, render_mesh_mask  # noqa: E402
from forefoot_synth import Z0S, slim  # noqa: E402
from measurement import topview_forefoot as T  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

FLOOR = 4.5                     # mm, the sole of the Foot3D scans above the dataset z = 0
ITEMS = ('HVa', 'QVa', 'D12', 'W80', 'W90')
SD_RATIO = 1.1                  # section 8.2: SD at z0 10 <= 1.1 x SD at z0 15 (the SD ratio line of plan 5.1)


def tilt_deg(e):
    return float(np.degrees(np.arccos(min(1.0, abs(np.array(e['R'], float)[2][2])))))


def top_views(cams):
    """{case: view id}: the view whose optical axis is closest to the vertical."""
    return {sid: min(views, key=lambda i: tilt_deg(views[i])) for sid, views in cams.items()}


def shift_camera(cam, dz):
    """The camera for world points moved by -dz along z (X' = X - (0, 0, dz))."""
    from direct_measure.geometry import Camera
    return Camera(cam.K, cam.dist, cam.R, cam.t + cam.R @ np.array([0.0, 0.0, dz]), cam.size)


def measure_view(cam, size, outline_truth, frame, uvs):
    """truth and runs from the scan outline and the mask contours of one view (the loop of `forefoot_synth.measure` with a camera object)."""
    pt, ax, ms, FL = frame
    truth = T.forefoot_items(outline_truth, pt, ax, FL, ms, heel_outline=True)
    runs = {}
    for mk, uv in uvs.items():
        uv = np.asarray(uv, float)
        if len(uv) < 10:
            runs.update({f'{mk}|z{z0:g}': dict(flags=['no_mask'], outline=[]) for z0 in Z0S})
            continue
        xy = T.rectify(uv, cam, 15.0)
        q = uv[T.rectify_mask(uv, cam, 15.0)][T.used_points(xy, pt, ax, ms, T.forefoot_items(xy, pt, ax, FL, ms))]
        clipped = bool(len(q) == 0 or q[:, 0].min() <= 1 or q[:, 1].min() <= 1 or q[:, 0].max() >= size[0] - 2 or q[:, 1].max() >= size[1] - 2)
        for z0 in Z0S:
            r = T.forefoot_items(T.rectify(uv, cam, z0), pt, ax, FL, ms)
            if clipped:
                r['flags'].append('mask_clipped')
            runs[f'{mk}|z{z0:g}'] = slim(r)
    return dict(truth=slim(truth), runs=runs)


def run_case(data, sid, view, entry, side, sam_zip=None):
    V, F = load_obj(os.path.join(gt_root(data), sid, 'mesh.obj'))
    V = np.asarray(V, float) * 1000.0
    V[:, 2] -= FLOOR
    F = np.asarray(F, int)
    cam = shift_camera(camera_from_entry(entry), FLOOR)
    size = (int(entry['width']), int(entry['height']))
    m = measure_foot(V, F, footedness=side)
    frame = (np.array(m['landmarks']['pternion'], float), np.array(m['axis']['direction'], float), 1 if side == 'right' else -1, float(m['FL']))
    uvs = {'gt_render': T.mask_outline(render_mesh_mask(V, F, cam))}
    if sam_zip:
        with zipfile.ZipFile(sam_zip) as z:
            name = f'{sid}/{view}.png'
            if name in z.namelist():
                uvs['sam'] = T.mask_outline(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
    rec = dict(sid=sid, view=view, side=side, tilt_deg=tilt_deg(entry), camera_height_mm=float(cam.centre[2]), FL=frame[3],
               frame=dict(pternion=frame[0].tolist(), axis=frame[1].tolist(), medial_sign=frame[2]))
    rec.update(measure_view(cam, size, T.ortho_outline(V, F), frame, uvs))
    return rec


def stats(e):
    e = np.asarray(e, float)
    if len(e) < 2:
        return dict(n=int(len(e)))
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)), rms=float(np.sqrt(np.mean(e ** 2))))


def fin(v):
    return v is not None and np.isfinite(v)


def analyze(recs):
    out = dict(cases=len(recs), tilts={r['sid']: r['tilt_deg'] for r in recs}, kinds={})
    kinds = sorted({k.split('|')[0] for r in recs for k in r['runs']})
    for mk in kinds:
        ent = {}
        for z0 in Z0S:
            key = f'{mk}|z{z0:g}'
            R = [r for r in recs if key in r['runs']]
            e = dict(n_cases=len(R), items={})
            for it in ITEMS:
                err = [r['runs'][key][it] - r['truth'][it] for r in R if fin(r['runs'][key].get(it)) and fin(r['truth'].get(it))]
                e['items'][it] = dict(stats(err), no_value=len(R) - len(err))
            d = [T.outline_distance(r['runs'][key]['outline'], r['truth']['outline']) for r in R
                 if len(r['runs'][key]['outline']) >= 2 and len(r['truth']['outline']) >= 2 and 'outline_leg_occluded' not in r['runs'][key]['flags']]
            d = [v for v in d if np.isfinite(v)]
            e['outline'] = dict(n=len(d), median_rms=float(np.median(d)) if d else None, max_rms=float(max(d)) if d else None)
            flags = {}
            for r in R:
                for f in r['runs'][key].get('flags', []):
                    flags[f] = flags.get(f, 0) + 1
            e['flags'] = flags
            ent[f'z{z0:g}'] = e
        out['kinds'][mk] = ent
    s = out['kinds'].get('sam')
    if s:
        a, b = s['z10'], s['z15']
        c = dict(outline=dict(z10=a['outline']['median_rms'], z15=b['outline']['median_rms']))
        c['outline']['passed'] = None if None in c['outline'].values() else bool(c['outline']['z10'] <= c['outline']['z15'])
        for it in ('HVa', 'QVa', 'D12'):
            x, y = a['items'][it].get('sd'), b['items'][it].get('sd')
            c[it] = dict(z10=x, z15=y, limit=None if y is None else SD_RATIO * y, passed=None if x is None or y is None else bool(x <= SD_RATIO * y))
        c['z0_10_holds'] = all(v['passed'] for v in c.values() if isinstance(v, dict)) if all(v['passed'] is not None for v in c.values() if isinstance(v, dict)) else None
        out['check_8_2'] = c
    return out


def report(o):
    t = np.array(list(o['tilts'].values()))
    L = ['# 俯视前掌指标：Foot3D 真实照片上 z0 = 10 与 15 mm 的对比（分析方案第 8.2 节）', '',
         f"{o['cases']} 例，每例取光轴最接近竖直的视图：倾角均值 {t.mean():.1f}°，范围 {t.min():.1f}–{t.max():.1f}°。误差 = 照片管线 − 扫描正投影；角度 °，长度 mm。", '']
    if 'check_8_2' in o:
        c = o['check_8_2']
        L += ['## 第 8.2 节判据（SAM 掩膜）', '', '| 量 | z0 10 | z0 15 | 线 | 结果 |', '|---|---:|---:|---|---|']
        f = lambda v: '-' if v is None else f'{v:.2f}'                                               # noqa: E731
        L.append(f"| 轮廓 RMS 中位 | {f(c['outline']['z10'])} | {f(c['outline']['z15'])} | z0 10 ≤ z0 15 | {'过' if c['outline']['passed'] else '不过'} |")
        for it in ('HVa', 'QVa', 'D12'):
            L.append(f"| {it} SD | {f(c[it]['z10'])} | {f(c[it]['z15'])} | ≤ {f(c[it]['limit'])} | {'过' if c[it]['passed'] else ('-' if c[it]['passed'] is None else '不过')} |")
        L += ['', f"z0 = 10 mm {'成立' if c['z0_10_holds'] else ('不成立' if c['z0_10_holds'] is False else '无法判定')}。", '']
    for mk, ent in o['kinds'].items():
        L += [f'## 掩膜 {mk}', '', '| z0 | 例 | HVa 偏差 / SD | QVa 偏差 / SD | D12 偏差 / SD | W80 偏差 / SD | W90 偏差 / SD | 轮廓 RMS 中位 / 最大 |', '|---|---:|---|---|---|---|---|---|']
        for z, e in ent.items():
            cell = lambda s: f"{s['bias']:+.2f} / {s['sd']:.2f} (n {s['n']})" if s.get('n', 0) >= 2 else f"- (n {s.get('n', 0)})"   # noqa: E731
            ol = e['outline']
            om = '-' if ol['median_rms'] is None else f"{ol['median_rms']:.2f} / {ol['max_rms']:.2f} (n {ol['n']})"
            L.append(f"| {z} | {e['n_cases']} | " + ' | '.join(cell(e['items'][it]) for it in ITEMS) + f' | {om} |')
        L += ['', '标记：' + '；'.join(f"{z} " + '，'.join(f'{k} {v}' for k, v in sorted(e['flags'].items())) for z, e in ent.items()), '']
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data')
    ap.add_argument('--out')
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    ap.add_argument('--sam-zip')
    ap.add_argument('--views', help='json {case: view id} in place of the most vertical view')
    ap.add_argument('--cases', nargs='*')
    ap.add_argument('--analyze')
    ap.add_argument('--report')
    ap.add_argument('--json-out')
    a = ap.parse_args(argv)
    if a.analyze:
        o = analyze([json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.analyze, '*.json')))])
        if a.json_out:
            json.dump(o, open(a.json_out, 'w'), indent=1)
        md = report(o)
        if a.report:
            open(a.report, 'w', encoding='utf-8').write(md)
        print(md)
        return
    cams = json.load(open(os.path.join(a.data, a.inputs, 'cameras.json')))['cameras']
    views = json.load(open(a.views)) if a.views else top_views(cams)
    sides = {os.path.basename(f).split('_')[0]: json.load(open(f))['side'] for f in glob.glob(os.path.join(a.data, 'derived/b4_heights/f3d_eval/*_sam.json'))}
    os.makedirs(a.out, exist_ok=True)
    for sid in sorted(a.cases or views):
        rec = run_case(a.data, sid, views[sid], cams[sid][views[sid]], sides[sid], a.sam_zip)
        json.dump(rec, open(os.path.join(a.out, f'{sid}.json'), 'w'), default=float)
        print(sid, views[sid], f"tilt {rec['tilt_deg']:.1f}", {k: (v.get('HVa'), v.get('D12')) for k, v in rec['runs'].items() if k.endswith('z15')})


if __name__ == '__main__':
    main()
