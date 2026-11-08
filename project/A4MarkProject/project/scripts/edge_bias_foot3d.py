"""Edge bias of the SAM masks on Foot3D Multiview (plan A MVP, spec 9.5): the scan mesh (z <= 100 mm) rendered with the dataset cameras against the un-refined SAM 2.1 masks of the three requested views,
signed outward deviation per outline class (`direct_measure/edge_bias.py`).

    python scripts/edge_bias_foot3d.py --data <FootTriRecon-data> --out <dir> [--report <md>] [--workers 2] [--deploy]

The scan and the cameras share the dataset frame, so no registration is involved.  The real acceptance data (P01, P02) need the scan registered to the S1 sheet frame (A7 pipeline); this script only checks
the rendering and the comparison.  Nothing here reads a size error, and no view, case or segment is selected: all 42 views enter.

--deploy: the classes of the contour pixels also by the deployed rule (B4's own axis and pternion, midpoint of the chord of the ray inside the visual hull of the other views, `edge_bias.deployed_classifier`),
beside the scan classes: class values by the deployed classes (the ones a correction would use), the confusion matrix against the scan classes and the chord lengths.  The cameras and B4 run in the working
frame of the B4 evaluation (`canonical`, floor FLOOR); the views B4 drops (mask under 2 % of the image) have no deployed classes.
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
from b4_eval_foot3d import BOX, MIN_AREA, camera_from_entry, canonical  # noqa: E402
from direct_measure import edge_bias as eb  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CASES = [f'{i:04d}' for i in range(35, 49)]
FLOOR = 4.5                                   # mm, the lowering of the f3d_eval frame (the sole of the scans sits near it)
VIEW_NAMES = ('v0', 'v1', 'v2')


def deployed_setup(cams0, masks, side):
    """B4 on the views it uses (as `b4_eval_foot3d`): cameras of the working frame, hull, B4 axis / pternion / FL; returns a classifier factory per used view."""
    area = [float((m > 0).mean()) for m in masks]
    use = [k for k, a in enumerate(area) if a >= MIN_AREA]
    cams, _ = canonical([cams0[k] for k in use], FLOOR)
    ms = [masks[k] for k in use]
    contours = [drop_border(contour_from_mask(m), m.shape) for m in ms]
    hull = VisualHull(cams, [Silhouette(m) for m in ms])
    medial_sign = 1 if side == 'right' else -1
    res = measure_direct(cams, None, contours, medial_sign, Params(box=BOX), hull=hull)
    centre = np.array([105.0, 150.0, 30.0])                                                  # foot centre of the working frame, height of the lower foot
    b4 = dict(axis=res['axis'], pternion=res['pternion'], FL=res['FL'])
    ec = eb.edge_contact_endpoints(res['landmarks'], res['qc']['flags'], res['hull_apex'])
    return {k: eb.deployed_classifier(cams, hull, j, b4, medial_sign, centre) for j, k in enumerate(use)}, dict(FL=float(res['FL']), flags=list(res['qc']['flags']), used_views=use, endpoint_z=ec['z'], endpoint_source=ec['source'],
                                                                                                             endpoint_z_sphere=ec['z_sphere'], hull_apex_z={k: float(v[2]) for k, v in res['hull_apex'].items()},
                                                                                                             edge_contact_endpoint={q: ec[q] for q in ('FL', 'FW')})


def one_case(args):
    data, sid, side, deploy = args
    try:
        V, F = load_obj(f'{gt_root(data)}/{sid}/mesh.obj')
        V = V * 1000.0
        Vf = V - np.array([0.0, 0.0, FLOOR])
        m = measure_foot(Vf, F, footedness=side)
        cls = eb.face_classes(Vf, F, m['axis']['direction'], m['landmarks']['pternion'], m['FL'], m['medial_sign'])
        b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
        views = json.load(open(os.path.join(b4, 'masks_sam_leg_views.json')))
        out = dict(sid=sid, side=side, views={}, n_faces=int((cls > 0).sum()), class_faces={c: int((cls == i).sum()) for c, i in eb.CLASS_ID.items()})
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
            masks = []
            for vid in ids:
                name = [n for n in z.namelist() if n.endswith(f'{sid}/{vid}.png')][0]
                masks.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
        cams0 = [camera_from_entry(cam_all[vid]) for vid in ids]
        clf = {}
        if deploy:
            clf, out['b4'] = deployed_setup(cams0, masks, side)
            out['b4']['scan_endpoint_z'] = {n: float(m['landmarks'][n][2]) for n in ('pternion', 'acropodion')}          # the scan's own end points, same frame
        for k, vid in enumerate(ids):
            r = eb.edge_bias_view(V, F, cls, cams0[k], masks[k], classifier=clf.get(k))
            meta = views.get(f'{sid}/{vid}', {})
            out['views'][vid] = dict(summary=r['summary'], mm_per_px=r['mm_per_px'], sam_score=meta.get('sam_score'), prompt_source=meta.get('prompt_source'), flags=meta.get('flags'),
                                     ids=r['ids'].tolist(), b=np.round(r['b'], 3).tolist())
            if 'deploy' in r:
                d = r['deploy']
                out['views'][vid]['deploy'] = dict(summary=d['summary'], ids=d['ids'].tolist(), b=np.round(d['b'], 3).tolist(), scan_ids=d['scan_ids'].tolist(), chord_mm=d['chord_mm'].tolist(),
                                                   n_boundary=d['n_boundary'], n_no_chord=d['n_no_chord'], n_not_foot=d['n_not_foot'])
        return out
    except Exception:                                                              # noqa: BLE001
        import traceback
        return dict(sid=sid, error=traceback.format_exc())


def per_view_md(res):
    L = ['# 逐视图（Foot3D，各类中位数 mm，括号内为轮廓像素数）', '', '| 例 | 视图 | SAM 分数 | 提示来源 | ' + ' | '.join(eb.CLASSES) + ' |', '|---|---|---|---|' + '---|' * len(eb.CLASSES)]
    for r in res:
        for vid, v in r['views'].items():
            cells = [f"{v['summary'][c]['median_mm']:+.2f}（{v['summary'][c]['n']}）" if c in v['summary'] else '-' for c in eb.CLASSES]
            sc = v.get('sam_score')
            L.append(f"| {r['sid']} | {vid} | {'-' if sc is None else f'{sc:.2f}'} | {v.get('prompt_source') or '-'} | " + ' | '.join(cells) + ' |')
    return L


def class_table(pooled):
    L = ['| 类 | 轮廓像素数 | 视图数（每视图 ≥ 20 像素） | b（全部像素中位数） | 四分位 | 各视图中位数的中位 | 各视图中位数的稳健 SD（1.4826 MAD） |', '|---|---:|---:|---:|---|---:|---:|']
    for c in eb.CLASSES:
        p = pooled.get(c)
        if p is None:
            L.append(f'| {c} | 0 | 0 | - | - | - | - |')
            continue
        L.append(f"| {c} | {p['n_pixels']} | {p['n_units']} | {p['median_mm']:+.2f} | {p['p25_mm']:+.2f} … {p['p75_mm']:+.2f} | " + (f"{p['unit_median_mm']:+.2f} | {p['unit_rsd_mm']:.2f} |" if p['unit_rsd_mm'] is not None else '- | - |'))
    return L


def units_of(res, skip=()):
    return [dict(ids=np.array(v['ids']), b=np.array(v['b']), mm_per_px=v['mm_per_px']) for r in res if r['sid'] not in skip for v in r['views'].values()]


def sigma_deploy_units(res, skip=()):
    """Units for the deployed grouping of `eb.edge_sigma`: scan classes (to leave out the contact shadow), deployed classes, b, mm per pixel."""
    out = []
    for r in res:
        if r['sid'] in skip:
            continue
        for v in r['views'].values():
            d = v.get('deploy')
            if d:
                out.append(dict(ids=np.array(d['scan_ids']), dep_ids=np.array(d['ids']), b=np.array(d['b']), mm_per_px=v['mm_per_px']))
    return out


def summary(res):
    """Pooled class values over the 42 views (main), over the 39 views of the 13 cases without 0042 (check), the spread of the class values, the all-class median, and the scalar b with sigma_edge (deployed
    class medians when the run has them)."""
    out = {}
    for tag, skip in (('all', ()), ('without_0042', ('0042',))):
        u = units_of(res, skip)
        pooled = eb.pooled(u)
        allb = np.concatenate([x['b'][(x['ids'] >= 1) & (x['ids'] <= len(eb.CLASSES))] / eb.SCALE * x['mm_per_px'] for x in u])
        meds = np.array([pooled[c]['median_mm'] for c in eb.CLASSES if c in pooled])
        du = sigma_deploy_units(res, skip)
        out[tag] = dict(n_views=len(u), pooled=pooled, all_class_median=float(np.median(allb)), all_class_mean=float(allb.mean()), class_median_sd=float(meds.std(ddof=1)), class_median_range=[float(meds.min()), float(meds.max())],
                        sigma=eb.edge_sigma(u, du or None))
    return out


def sigma_table(S):
    """The applied correction: the scalar b and the two terms of the edge sigma."""
    L = ['| 范围 | 标量 b | SD_视图（稳健） | SD_类（部署类） | SD_类（扫描类） | σ_边缘（部署类） | σ_边缘（扫描类） | σ_边缘（SD_视图取稳健） | 诊断：偏离 b 超过 3 mm 的像素比例（不含 / 含接触阴影） |', '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for tag, label in (('without_0042', '去 0042（13 例 39 视图，主）'), ('all', '42 视图（含 0042 第三视图）')):
        x = S[tag]['sigma']
        dep = x['sd_class_deploy_mm']
        L.append(f"| {label} | {x['b_mm']:+.2f} | {x['sd_view_mm']:.2f}（{x['sd_view_robust_mm']:.2f}） | {'-' if dep is None else f'{dep:.2f}'} | {x['sd_class_scan_mm']:.2f} | {x['sigma_edge_mm']:.2f} | {x['sigma_edge_scan_classes_mm']:.2f} | {x['sigma_edge_robust_view_mm']:.2f} | {100 * x['p_tail_non_contact']:.1f} % / {100 * x['p_tail_all']:.1f} % |")
    return L


def endpoint_stats(res):
    """How often the safety net `edge_contact_endpoint` fires on Foot3D (end height: sphere centre, or the hull end point when the radius sits on its bound), how high the endpoints are, what the old
    reading (centre height always) would have fired, and what the scan says for the two ends of FL."""
    rows = [(r['sid'], r['b4']) for r in res if r.get('b4')]
    if not rows:
        return None
    names = ('pternion', 'acropodion', 'M1', 'M5')
    z = {n: [b['endpoint_z'][n] for _, b in rows if n in b['endpoint_z']] for n in names}
    fired = {q: [sid for sid, b in rows if b['edge_contact_endpoint'][q]] for q in ('FL', 'FW')}
    scan = {n: [b['scan_endpoint_z'][n] for _, b in rows if 'scan_endpoint_z' in b] for n in ('pternion', 'acropodion')}
    old = {q: [sid for sid, b in rows if any(b.get('endpoint_z_sphere', {}).get(n, np.inf) <= eb.CONTACT_Z for n in ns)] for q, ns in (('FL', ('pternion', 'acropodion')), ('FW', ('M1', 'M5')))}
    ends = []
    for sid, b in rows:
        row = dict(sid=sid, flags=b['flags'])
        for n, e in (('pternion', 'heel'), ('acropodion', 'toe')):
            row[n] = dict(sphere=b.get('endpoint_z_sphere', {}).get(n), hull=b.get('hull_apex_z', {}).get(e), used=b['endpoint_z'].get(n), source=b.get('endpoint_source', {}).get(n),
                          scan=b.get('scan_endpoint_z', {}).get(n))
        ends.append(row)
    st = lambda v: {k: float(f(v)) for k, f in (('min', np.min), ('median', np.median), ('max', np.max))}                 # noqa: E731
    return dict(n_cases=len(rows), fired=fired, fired_old_reading=old, z={n: dict(n=len(v), **st(v)) for n, v in z.items() if v}, scan_z={n: dict(n=len(v), **st(v)) for n, v in scan.items() if v}, ends=ends)


def endpoint_md(E):
    if E is None:
        return []
    f = lambda v: '-' if v is None else f'{v:+.1f}'                                                                      # noqa: E731
    L = ['## 兜底保护：B4 端点落在接触段（z ≤ 4 mm）上的次数', '',
         f"B4 的 FL 端点（后跟切点 pternion、趾尖切点 acropodion）和 FW 端点（最宽点 M1、M5）若有 z ≤ {eb.CONTACT_Z:.0f} mm，打 `edge_contact_endpoint:FL` 或 `:FW`，只作诊断标志，不加进任何 σ（决策线程 16:01）。"
         '**FL 端点高度的读法（决策线程 15:49）**：球面拟合正常时取球心高度；球半径顶到界（`toe_radius_at_bound` / `heel_radius_at_bound`）时取视觉外壳沿脚轴在该端最前（趾尖）或最后（后跟）那一点的高度。'
         'FW 的最宽点高度 M1、M5 是先验常数（12.6、8.2 mm），永远在接触段之上，FW 标志不会触发（保持现状）。'
         f"Foot3D {E['n_cases']} 例（B4 用 SAM 掩膜、三视图）上，**FL 标志触发 {len(E['fired']['FL'])} 例（{'、'.join(E['fired']['FL']) or '无'}），FW 标志触发 {len(E['fired']['FW'])} 例**；"
         f"原读法（一律球心高度）触发 {len(E['fired_old_reading']['FL'])} 例（{'、'.join(E['fired_old_reading']['FL']) or '无'}）。", '',
         '| 端点 | 例数 | 采用的高度 z 最小 / 中位 / 最大（mm） | 扫描同一端点的 z 最小 / 中位 / 最大（mm） |', '|---|---:|---|---|']
    for n, v in E['z'].items():
        sc = E['scan_z'].get(n)
        L.append(f"| {n} | {v['n']} | {v['min']:.1f} / {v['median']:.1f} / {v['max']:.1f} | " + (f"{sc['min']:.1f} / {sc['median']:.1f} / {sc['max']:.1f}" if sc else '-') + ' |')
    L += ['', '逐例的 FL 两端（单位 mm；“采用”后面注明来源：球心 = 拟合球心高度，外壳 = 半径顶界时改用的外壳端点高度；扫描 = 扫描网格同一端点的高度，只作对照）：', '',
          '| 例 | 趾尖：球心 / 外壳端点 / 采用 | 趾尖：扫描 | 后跟：球心 / 外壳端点 / 采用 | 后跟：扫描 | B4 标志 | 触发 |', '|---|---|---:|---|---:|---|---|']
    for r in E['ends']:
        t, h = r['acropodion'], r['pternion']
        cell = lambda x: f"{f(x['sphere'])} / {f(x['hull'])} / **{f(x['used'])}**（{'外壳' if x['source'] == 'hull' else '球心'}）"                       # noqa: E731
        hit = [n for n in ('acropodion', 'pternion') if r[n]['used'] is not None and r[n]['used'] <= eb.CONTACT_Z]
        L.append(f"| {r['sid']} | {cell(t)} | {f(t['scan'])} | {cell(h)} | {f(h['scan'])} | {', '.join(r['flags']) or '-'} | {'、'.join({'acropodion': '趾尖', 'pternion': '后跟'}[n] for n in hit) or '-'} |")
    return L + ['']


def markdown(res):
    S = summary(res)
    a, w = S['all'], S['without_0042']
    L = ['# SAM 掩膜边缘偏差：Foot3D Multiview（扫描网格渲染轮廓对未精修 SAM 掩膜）', '',
         f"14 例 × 3 视图 = {a['n_views']} 个视图，全部进入，不挑例、不挑段（含 0042 第三视图：SAM 掩膜不在脚上，分数 0.50）。b = 掩膜边缘相对扫描轮廓边缘沿外法线的位移，**向外为正（掩膜偏胖）**，单位 mm（视图的毫米／像素 = 相机到足中心距离 / 焦距）。", '',
         '## 校正量：一个标量 b 与 σ_边缘（决策线程，真值打开前定）', '',
         'b = 除接触阴影段外所有轮廓点有符号偏差的中位数（接触阴影段按扫描几何排除：扫描上 z ≤ 4 mm 的部分，不靠类别图）；掩膜边缘按它整体内缩（b > 0）或外扩（b < 0）；高度也用这个标量。'
         'σ_边缘² = SD_视图² + SD_类²：SD_视图 = 各视图（非接触段）偏差中位数的 SD，SD_类 = 各类（后跟、趾尖、内侧、外侧、足背上缘）中位数的 SD，单位 mm，都只由轮廓比较得出；接触阴影段既不进 b，也不进 σ_边缘。'
         '偏离 b 超过 3 mm 的像素比例只作诊断，不进公式（局部轮廓噪声蒙特卡洛里已有轮廓定位一项）。SD_类 的类中位数用部署式分类（B4 脚轴 + 外壳，在扫描判为非接触的像素上），扫描类并列。', ''] + sigma_table(S) + [
         '', '## 各类的 b（诊断，不用于校正；42 视图合并）', ''] + class_table(a['pooled']) + [
         '', f"全部类合并：中位数 {a['all_class_median']:+.2f} mm，均值 {a['all_class_mean']:+.2f} mm（均值被 0042 第三视图拉到负值）。六个类的 b 之间的 SD {a['class_median_sd']:.2f} mm，范围 {a['class_median_range'][0]:+.2f} … {a['class_median_range'][1]:+.2f} mm。",
         '', f"**稳健性检查（去 0042 的 13 例 {w['n_views']} 视图）**：", ''] + class_table(w['pooled']) + ['', f"全部类合并：中位数 {w['all_class_median']:+.2f} mm；六个类 b 之间的 SD {w['class_median_sd']:.2f} mm。", '']
    return L, S


def deploy_units(res, skip=()):
    return [dict(ids=np.array(v['deploy']['ids']), b=np.array(v['deploy']['b']), mm_per_px=v['mm_per_px']) for r in res if r['sid'] not in skip for v in r['views'].values() if 'deploy' in v]


def deploy_summary(res):
    """Deployed classes: class values (pooled over the views that have them), confusion against the scan classes, chord lengths, and what a class-wise correction does to the spread of b compared with
    one scalar and with none (in sample; robust SD = 1.4826 MAD of b over all boundary pixels, mm)."""
    out = {}
    for tag, skip in (('all', ()), ('without_0042', ('0042',))):
        u = deploy_units(res, skip)
        views = [v for r in res if r['sid'] not in skip for v in r['views'].values() if 'deploy' in v]
        pooled = eb.pooled(u)
        scan_ids = np.concatenate([np.array(v['deploy']['scan_ids']) for v in views])
        dep_ids = np.concatenate([np.array(v['deploy']['ids']) for v in views])
        M, agree = eb.confusion(scan_ids, dep_ids)
        chord = np.concatenate([np.array(v['deploy']['chord_mm']) for v in views])
        mm = np.concatenate([np.full(len(v['deploy']['b']), v['mm_per_px']) for v in views])
        bmm = np.concatenate([np.array(v['deploy']['b']) for v in views]) / eb.SCALE * mm
        cls_med = {CID: pooled[c]['median_mm'] for c, CID in eb.CLASS_ID.items() if c in pooled}
        corr_class = np.array([cls_med.get(int(i), 0.0) for i in dep_ids])
        rsd = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))                      # noqa: E731
        out[tag] = dict(n_views=len(u), pooled=pooled, confusion=M.tolist(), agreement=agree, chord_median_mm=float(np.median(chord)), chord_p90_mm=float(np.quantile(chord, 0.9)),
                        n_boundary=int(sum(v['deploy']['n_boundary'] for v in views)), n_no_chord=int(sum(v['deploy']['n_no_chord'] for v in views)), n_not_foot=int(sum(v['deploy']['n_not_foot'] for v in views)),
                        spread_mm=dict(none_rsd=rsd(bmm), scalar_rsd=rsd(bmm - np.median(bmm)), class_rsd=rsd(bmm - corr_class), none_rms=float(np.sqrt(np.mean(bmm ** 2))),
                                       scalar_rms=float(np.sqrt(np.mean((bmm - np.median(bmm)) ** 2))), class_rms=float(np.sqrt(np.mean((bmm - corr_class) ** 2))), none_median=float(np.median(bmm)), tail3=float(np.mean(np.abs(bmm) > 3.0))))
    return out


def tails(res, kind, thr=3.0, skip=()):
    """Per class: share of the boundary pixels with b > thr and with b < -thr (mm); kind 'scan' = classes of the scan surface, 'deploy' = deployed classes."""
    out = {c: [0, 0, 0] for c in eb.CLASSES}
    for r in res:
        if r['sid'] in skip:
            continue
        for v in r['views'].values():
            src = v if kind == 'scan' else v.get('deploy')
            if not src:
                continue
            ids, b = np.array(src['ids']), np.array(src['b']) / eb.SCALE * v['mm_per_px']
            for c, i in eb.CLASS_ID.items():
                x = b[ids == i]
                out[c][0] += len(x)
                out[c][1] += int((x > thr).sum())
                out[c][2] += int((x < -thr).sum())
    return out


def tails_md(res, skip=()):
    ts, td = tails(res, 'scan', skip=skip), tails(res, 'deploy', skip=skip)
    L = ['| 类 | 扫描类：b > +3 mm / b < −3 mm | 部署类：b > +3 mm / b < −3 mm |', '|---|---|---|']
    f = lambda t: '-' if not t[0] else f'{100 * t[1] / t[0]:.1f} % / {100 * t[2] / t[0]:.1f} %'                  # noqa: E731
    for c in eb.CLASSES:
        L.append(f'| {c} | {f(ts[c])} | {f(td[c])} |')
    return L


def deploy_markdown(res, scan_pooled):
    D = deploy_summary(res)
    a = D['all']
    L = ['## 部署式分类（B4 自己的脚轴 + 视觉外壳切点）与扫描几何分类的对照', '',
         '部署式：每个轮廓像素的光线在“其余视图的视觉外壳 ∩ 地面以上”里截出一段弦，取最长连续段的中点，放进 B4 自己的脚坐标系（脚轴、pternion、FL），按同一套类规则（u、侧、高度）给类；不看拟合网格，不看扫描。'
         '接触类（z ≤ 4 mm）只进 σ，不作校正量。', '',
         f"B4 外壳：用到的视图 {a['n_views']} 个（掩膜面积 < 2 % 的视图 B4 自己也丢，不分类）。轮廓像素 {a['n_boundary']}，无弦 {a['n_no_chord']}，被判为“不是脚的轮廓”（踝、跟腱、切口带）{a['n_not_foot']}。弦长中位 {a['chord_median_mm']:.0f} mm，P90 {a['chord_p90_mm']:.0f} mm。", '',
         '**部署类的 b（全部视图合并）**', ''] + class_table(a['pooled'])
    names = list(eb.CLASSES)
    L += ['', f"**与扫描几何类的混淆矩阵**（行：扫描类，列：部署类；两边都给了足轮廓类的像素，无弦的另计；一致率 {100 * a['agreement']:.1f} %）", '', '| 扫描类＼部署类 | ' + ' | '.join(names) + ' |', '|---|' + '---:|' * len(names)]
    for i, row in enumerate(a['confusion']):
        L.append(f'| {names[i]} | ' + ' | '.join(str(x) for x in row[1:]) + ' |')
    w = D['without_0042']
    names_w = ' / '.join(f"{c} {w['pooled'][c]['median_mm']:+.2f}" for c in eb.CLASSES if c in w['pooled'])
    L += ['', f"去 0042（13 例 {w['n_views']} 视图）：一致率 {100 * w['agreement']:.1f} %，类值（部署类）{names_w}，弦长中位 {w['chord_median_mm']:.0f} mm。", '']
    L += ['**类校正对离散的作用**（样本内，所有轮廓像素的 b，mm；稳健 SD = 1.4826 MAD，RMS 受 0042 第三视图那类离群视图支配，两个都列）', '',
          '| 范围 | 不校正：中位 / 稳健 SD / RMS | 只减一个标量（全类中位）：稳健 SD / RMS | 按部署类各减各的：稳健 SD / RMS | 轮廓像素 \\|b\\| > 3 mm 占比 |', '|---|---|---|---|---|']
    for tag, label in (('all', '42 视图'), ('without_0042', '去 0042（39 视图）')):
        sp = D[tag]['spread_mm']
        L.append(f"| {label} | {sp['none_median']:+.2f} / {sp['none_rsd']:.2f} / {sp['none_rms']:.2f} | {sp['scalar_rsd']:.2f} / {sp['scalar_rms']:.2f} | {sp['class_rsd']:.2f} / {sp['class_rms']:.2f} | {100 * sp['tail3']:.1f} % |")
    L += ['', '**离散的尾部在哪些类**（去 0042 的 39 视图；轮廓像素中 b 超过 ±3 mm 的占比）', ''] + tails_md(res, skip=('0042',)) + ['']
    L += ['', '校正能拿走的是系统部分（上限，样本内）；视图间和轮廓像素间的离散它拿不走，那部分进 σ。', '']
    return L, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--c2', default=os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json'))
    ap.add_argument('--cases', nargs='*', default=CASES)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--deploy', action='store_true', help='also classify the contour pixels by the deployed rule (B4 axis + visual hull chords); written to edge_bias_foot3d_deploy.json')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'edge_bias_foot3d.json')
    dpath = os.path.join(a.out, 'edge_bias_foot3d_deploy.json')
    if a.report_only:
        res = json.load(open(path if os.path.exists(path) else os.path.join(a.data, 'derived', 'c2_foot3d', 'edge_bias', 'edge_bias_foot3d.json')))['cases']
        if a.deploy:
            dres = {r['sid']: r for r in json.load(open(dpath if os.path.exists(dpath) else os.path.join(a.data, 'derived', 'c2_foot3d', 'edge_bias', 'edge_bias_foot3d_deploy.json')))['cases']}
            for r in res:
                r['b4'] = dres[r['sid']].get('b4')
                for vid, v in r['views'].items():
                    if 'deploy' in dres[r['sid']]['views'].get(vid, {}):
                        v['deploy'] = dres[r['sid']]['views'][vid]['deploy']
    else:
        side = {r['sid']: r['footedness_inferred'] for r in json.load(open(a.c2))['rows']}
        with Pool(a.workers) as pool:
            res = pool.map(one_case, [(a.data, s, side[s], a.deploy) for s in a.cases])
        bad = [r for r in res if 'error' in r]
        for r in bad:
            print(r['sid'], 'ERROR', r['error'][-500:])
        if bad:
            raise SystemExit(1)
        if not a.deploy:                                                           # the scan-class result is kept as it was accepted; a deploy run adds its own file
            json.dump(dict(cases=res), open(path, 'w'))
        else:
            json.dump(dict(cases=[dict(sid=r['sid'], b4=r.get('b4'), views={vid: dict(mm_per_px=v['mm_per_px'], **({'deploy': v['deploy']} if 'deploy' in v else {})) for vid, v in r['views'].items()}) for r in res]), open(dpath, 'w'))
    L, S = markdown(res)
    if a.deploy:
        L += endpoint_md(endpoint_stats(res))
        DL, D = deploy_markdown(res, S)
        L += DL
        json.dump(D, open(os.path.join(a.out, 'edge_bias_foot3d_deploy_pooled.json'), 'w'), indent=1)
    json.dump(S, open(os.path.join(a.out, 'edge_bias_foot3d_pooled.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'edge_bias_foot3d_per_view.md'), 'w', encoding='utf-8').write('\n'.join(per_view_md(res)) + '\n')
    if a.report:
        open(a.report, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
