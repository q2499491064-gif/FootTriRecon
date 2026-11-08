"""SAM masks at native resolution against the masks of the 480 x 640 frame: edge position (rigid objects, C5) and B4 FL / FW (C5).  CPU.

Inputs: the output folder of `segment_sam_native.py` (`masks_hi.zip`, `masks_480.zip`, `frames_hi.json`, `cameras_hi.json`) and the data repository.

  rigid   edge offset delta (mm per side, negative = mask thin) of the known solids at the poses fitted to the current SAM masks (`derived/rigid/eval/rigid_eval_sam.json`), for
            base   the current SAM masks (480 x 640 frame, `derived/rigid/sam/masks_sam.zip`)
            new480 the new masks brought back to the 480 x 640 frame (soft mask, 0.5 level)
            hi     the new masks in their own frame with the camera of that frame
          per view and summarised over the usable views (the base masks that took more than 1 % of the area outside the model are the shadow failures of the earlier report, excluded as there);
          paired differences against base.  The pose is not refitted: the same solid at the same place, only the mask changes.
  c5      per view the mean edge shift of the new480 mask against the base mask (area difference / perimeter x mm per pixel), and per group B4 FL, FW (point estimates, the `go('full')` run of
          `c5_b4_fl_views.py`) with base, new480 and hi masks (hi: camera of the new frame, pad and border margin scaled with the frame); changes against base, within-foot SD of FL / FW over the
          groups with a B4 point estimate in the base run.

    python scripts/sam_native_eval.py --data <FootTriRecon-data> --set rigid|c5 --sam <folder> --out-json <file> [--report <file>] [--workers 2]
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from b4_run_c5 import BOX, SIGMA_PX, camera_from_entry  # noqa: E402
from c5_b4_fl_variance import sd_ci, within  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')


def mask_zip(path, keys):
    z = zipfile.ZipFile(path)
    return {k: cv2.imdecode(np.frombuffer(z.read(f'{k}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for k in keys}


def edge_shift_mm(new, base, mm_px):
    """Mean displacement of the mask boundary (positive = the new mask is larger): area difference / perimeter of the base mask, in mm."""
    cs, _ = cv2.findContours(base.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    per = float(max(cv2.arcLength(c, True) for c in cs)) if cs else float('nan')
    return float((int(new.sum()) - int(base.sum())) / per * mm_px), float((new & base).sum() / max((new | base).sum(), 1))


# ----------------------------------------------------------------------------------------------------------------------------------------------- rigid
def rigid(a):
    from rigid_b4_eval import Sil, kind_of, offsets_at
    data = Path(a.data)
    inputs = data / 'derived/rigid/b4_inputs'
    cams480 = json.loads((inputs / 'cameras.json').read_text())['cameras']
    camshi = json.loads((Path(a.sam) / 'cameras_hi.json').read_text())['cameras']
    fit = json.loads((data / 'derived/rigid/eval/rigid_eval_sam.json').read_text())['groups']
    keys = [f'{g}/{v}' for g in sorted(cams480) for v in VIEWS]
    base = mask_zip(data / 'derived/rigid/sam/masks_sam.zip', keys)
    new480 = mask_zip(Path(a.sam) / 'masks_480.zip', keys)
    hi = mask_zip(Path(a.sam) / 'masks_hi.zip', keys)
    meta = json.loads((Path(a.sam) / 'frames_hi.json').read_text())
    rows = {}
    for g in sorted(cams480):
        kind = kind_of(g)
        pose = fit[g]['fit']['pose']
        p = (pose[0], pose[1], np.radians(pose[2]))
        res = {}
        for name, cams_json, masks, scale in (('base', cams480, base, 1.0), ('new480', cams480, new480, 1.0), ('hi', camshi, hi, None)):
            cams = [camera_from_entry(cams_json[g][v]) for v in VIEWS]
            sils = []
            for v in VIEWS:
                m = masks[f'{g}/{v}']
                s = 1.0 if scale else meta[f'{g}/{v}']['A'][0][0] * 3.0
                sils.append(Sil(m, pad=int(700 * s)))
            res[name] = offsets_at(cams, sils, kind, p)['views']
        for v in VIEWS:
            k = f'{g}/{v}'
            rows[k] = {n: dict(delta_mm=res[n][v]['delta_mm'], spread_px=res[n][v]['spread_px'], extra_area_frac=res[n][v]['extra_area_frac'], mm_per_px=res[n][v]['mm_per_px'],
                               lr=res[n][v]['by_edge']['lr_edges']['delta_mm'], tb=res[n][v]['by_edge']['tb_edges']['delta_mm']) for n in res}
            rows[k]['edge_shift_new480_mm'], rows[k]['iou_new480_base'] = edge_shift_mm(new480[k], base[k], res['base'][v]['mm_per_px'])
            rows[k]['sam_score_hi'] = meta[k].get('score')
    return rows


def rigid_summary(rows):
    usable = [k for k, r in rows.items() if r['base']['extra_area_frac'] < 0.01]
    out = dict(n_all=len(rows), n_usable=len(usable), failures=[k for k in rows if k not in usable])
    for n in ('base', 'new480', 'hi'):
        d = np.array([rows[k][n]['delta_mm'] for k in usable])
        out[n] = dict(mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)), spread_px=float(np.median([rows[k][n]['spread_px'] for k in usable])),
                      lr=float(np.nanmean([rows[k][n]['lr'] if rows[k][n]['lr'] is not None else np.nan for k in usable])), tb=float(np.nanmean([rows[k][n]['tb'] if rows[k][n]['tb'] is not None else np.nan for k in usable])))
    for n in ('new480', 'hi'):
        d = np.array([rows[k][n]['delta_mm'] - rows[k]['base']['delta_mm'] for k in usable])
        out['diff_' + n] = dict(mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)), min=float(d.min()), max=float(d.max()))
    out['edge_shift_new480'] = dict(mean=float(np.mean([rows[k]['edge_shift_new480_mm'] for k in usable])), sd=float(np.std([rows[k]['edge_shift_new480_mm'] for k in usable], ddof=1)))
    out['iou_new480_base_median'] = float(np.median([rows[k]['iou_new480_base'] for k in usable]))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------- C5
def b4_point(job):
    name, group, cams_json, masks, info, scale, mm = job
    try:
        cams = [camera_from_entry(cams_json[v]) for v in VIEWS]
        ms = 1 if info['footedness'] == 'R' else -1
        sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
        contours = [drop_border(contour_from_mask(m), m.shape, margin=3.0 * scale) for m in masks]
        p = Params(box=BOX, sigma_px=SIGMA_PX * scale, view_sigma_mm=sd)
        hull = VisualHull(cams, [Silhouette(m, pad=int(60 * scale)) for m in masks])
        r = measure_direct(cams, None, contours, ms, p, hull=hull, bounds=False)
        return name, group, dict(FL=r['FL'], FW=r['FW'], flags=r['qc']['flags'], axis=r['axis'])
    except Exception:
        import traceback
        return name, group, dict(error=traceback.format_exc())


def c5(a):
    data = Path(a.data)
    inputs = data / (a.inputs or 'derived/c5/b4_inputs')
    cams480 = json.loads((inputs / 'cameras.json').read_text())['cameras']
    camshi = json.loads((Path(a.sam) / 'cameras_hi.json').read_text())['cameras']
    info = json.loads((inputs / 'groups.json').read_text())
    meta = json.loads((Path(a.sam) / 'frames_hi.json').read_text())
    groups = [g for g in sorted(cams480) if not a.groups or g in a.groups]
    keys = [f'{g}/{v}' for g in groups for v in VIEWS]
    base = mask_zip(inputs / 'masks_sam_leg.zip', keys)
    new480 = mask_zip(Path(a.sam) / 'masks_480.zip', keys)
    hi = mask_zip(Path(a.sam) / 'masks_hi.zip', keys)
    views = {}
    for k in keys:
        g, v = k.rsplit('/', 1)
        mm = float(cams480[g][v]['t'][2] / cams480[g][v]['K'][0][0])
        shift, iou = edge_shift_mm(new480[k], base[k], mm)
        views[k] = dict(edge_shift_mm=shift, iou=iou, mm_per_px=mm, sam_score_hi=meta[k].get('score'), area_base=float(base[k].mean()), area_new480=float(new480[k].mean()))
    jobs = []
    for g in groups:
        for name, cj, masks, scale in (('base', cams480, base, 1.0), ('new480', cams480, new480, 1.0), ('hi', camshi, hi, None)):
            s = 1.0 if scale else float(np.mean([meta[f'{g}/{v}']['A'][0][0] * 3.0 for v in VIEWS]))
            jobs.append((name, g, cj[g], [masks[f'{g}/{v}'] for v in VIEWS], info[g], s, None))
    runs = {}
    with Pool(a.workers) as pool:
        for i, (name, g, r) in enumerate(pool.imap_unordered(b4_point, jobs)):
            runs.setdefault(g, {})[name] = r
            print(f'{i + 1}/{len(jobs)} {g} {name}', 'error' if 'error' in r else f"FL {r['FL']:.2f} FW {r['FW']:.2f}", flush=True)
    return dict(views=views, runs=runs)


def foot_of(g):
    return g.rsplit('/', 1)[0]


def c5_summary(res, data, inputs_name='sam'):
    base_direct = json.loads((Path(data) / f'derived/c5/b4/{inputs_name}/direct_measurements.json').read_text())
    out = {}
    for q in ('FL', 'FW'):
        pg = [g for g, r in base_direct.items() if g in res['runs'] and 'direct' in r and not r['direct'][q]['bounds_only'] and all('error' not in res['runs'][g][n] for n in ('base', 'new480', 'hi'))]
        entry = dict(groups=pg)
        for n in ('base', 'new480', 'hi'):
            sd, df, _ = within(pg, lambda g, n=n: res['runs'][g][n][q])
            lo, hi_ = sd_ci(sd, df)
            entry[n] = dict(within_sd=sd, ci=[lo, hi_], df=df, mean=float(np.mean([res['runs'][g][n][q] for g in pg])))
        for n in ('new480', 'hi'):
            d = np.array([res['runs'][g][n][q] - res['runs'][g]['base'][q] for g in pg])
            entry['diff_' + n] = dict(mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)), min=float(d.min()), max=float(d.max()))
        out[q] = entry
    sh = np.array([v['edge_shift_mm'] for v in res['views'].values()])
    out['edge_shift'] = dict(mean=float(sh.mean()), sd=float(sh.std(ddof=1)), median=float(np.median(sh)), min=float(sh.min()), max=float(sh.max()), n=len(sh),
                             iou_median=float(np.median([v['iou'] for v in res['views'].values()])))
    return out


def report(kind, summ):
    L = [f'# SAM 原生分辨率：边缘位置与 FL／FW（{kind}）', '']
    if kind == 'rigid':
        s = summ
        L += [f"可用视图 {s['n_usable']} / {s['n_all']}（基线掩膜在模型之外多出 ≥ 1% 面积的视图排除：{', '.join(s['failures']) or '无'}）。同一位姿（基线 SAM 掩膜拟合的位姿），只换掩膜。", '',
              '| 掩膜 | δ 均值（mm／侧） | 中位 | SD | 逐边 SD 中位（像素） | 左右向边 | 上下向边 |', '|---|---|---|---|---|---|---|']
        for n, lab in (('base', '基线（480×640 帧）'), ('new480', '新掩膜换回 480×640 帧'), ('hi', '新掩膜（自己的帧，自己的相机）')):
            x = s[n]
            L.append(f"| {lab} | {x['mean']:+.2f} | {x['median']:+.2f} | {x['sd']:.2f} | {x['spread_px']:.2f} | {x['lr']:+.2f} | {x['tb']:+.2f} |")
        L += ['', '与基线的逐视图差（新 − 基线，mm）：', '', '| 掩膜 | 均值 | 中位 | SD | 最小 | 最大 |', '|---|---|---|---|---|---|']
        for n in ('new480', 'hi'):
            x = s['diff_' + n]
            L.append(f"| {n} | {x['mean']:+.2f} | {x['median']:+.2f} | {x['sd']:.2f} | {x['min']:+.2f} | {x['max']:+.2f} |")
        L += ['', f"面积法的边缘位移（新 480 掩膜 − 基线，面积差／周长）：均值 {s['edge_shift_new480']['mean']:+.2f} mm，SD {s['edge_shift_new480']['sd']:.2f}；两掩膜 IoU 中位 {s['iou_new480_base_median']:.3f}。"]
    else:
        e = summ['edge_shift']
        L += [f"面积法的边缘位移（新 480 掩膜 − 基线，{e['n']} 视图）：均值 {e['mean']:+.2f} mm，SD {e['sd']:.2f}，中位 {e['median']:+.2f}，范围 {e['min']:+.2f} … {e['max']:+.2f}；IoU 中位 {e['iou_median']:.3f}。", '']
        for q in ('FL', 'FW'):
            x = summ[q]
            L += [f"**{q}**（B4 点估计，{len(x['groups'])} 组）", '', '| 掩膜 | 均值 | 组内 SD（95% 区间） | df |', '|---|---|---|---|']
            for n, lab in (('base', '基线'), ('new480', '新掩膜（480×640）'), ('hi', '新掩膜（自己的帧）')):
                y = x[n]
                L.append(f"| {lab} | {y['mean']:.2f} | {y['within_sd']:.2f}（{y['ci'][0]:.2f}–{y['ci'][1]:.2f}） | {y['df']} |")
            L += ['', '与基线逐组差（mm）：', '', '| 掩膜 | 均值 | 中位 | SD | 最小 | 最大 |', '|---|---|---|---|---|---|']
            for n in ('new480', 'hi'):
                y = x['diff_' + n]
                L.append(f"| {n} | {y['mean']:+.2f} | {y['median']:+.2f} | {y['sd']:.2f} | {y['min']:+.2f} | {y['max']:+.2f} |")
            L.append('')
    return '\n'.join(L) + '\n'


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--set', choices=('rigid', 'c5'), required=True)
    ap.add_argument('--sam', required=True)
    ap.add_argument('--inputs', default=None)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--report', default=None)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--groups', nargs='*', default=None, help='C5: only these groups (testing)')
    a = ap.parse_args()
    if a.set == 'rigid':
        rows = rigid(a)
        summ = rigid_summary(rows)
        Path(a.out_json).write_text(json.dumps(dict(rows=rows, summary=summ), indent=1, default=float))
    else:
        res = c5(a)
        summ = c5_summary(res, a.data)
        Path(a.out_json).write_text(json.dumps(dict(res=res, summary=summ), indent=1, default=float))
    txt = report(a.set, summ)
    if a.report:
        Path(a.report).write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
