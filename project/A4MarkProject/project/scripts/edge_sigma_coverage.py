"""Does the edge term of sigma improve the coverage of the B4 95 % interval of FL and FW on Foot3D?  (report only; the formula is not changed by the result)

    python scripts/edge_sigma_coverage.py --data <FootTriRecon-data> --out <dir> [--mc 60] [--workers 3] [--report <md>]
    python scripts/edge_sigma_coverage.py --data <FootTriRecon-data> --out <dir> --report-only --report <md>

B4 on the un-refined SAM masks of the three requested views (the `sam` kind of `b4_eval_foot3d.py`: working frame floor 4.5 mm, sigma_px 1.5, focal relative sd 0.3 %, synthetic board), Monte Carlo
over camera, contour and mask.  Four variants of the mask handling:
  current    raw masks, mask part of the Monte Carlo as it is (every boundary moved by U(-1, 1) px per view)
  b_only     masks moved by the scalar b (`correct_mask`), the Monte Carlo as it is
  edge       masks moved by b, the mask part replaced by N(0, sigma_edge) per view (sigma_edge in px of the view): the decision thread's form "after b is taken off, perturb the whole mask by sigma_edge"
  edge_raw   raw masks, the mask part N(0, sigma_edge) (the sigma without the correction, to tell the two effects apart)
b and sigma_edge are those of the outline comparison on the OTHER cases (leave one case out, 0042 never in the calibration set: its third SAM mask is not on the foot), so no case calibrates its own interval.
Per variant and quantity: the share of cases whose truth (the scan, spec v2.4 sizes of `results_c2.json`) lies inside the interval [2.5 %, 97.5 %] of the draws (clipped above by the hull bound) and inside
estimate +- 1.96 sd; bias, RMS of the error, the median half-width.  14 cases (13 without 0042); a share has a resolution of 7 %.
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
from b4_eval_foot3d import BOX, GROUND_EXTENT, MIN_AREA, camera_from_entry, canonical  # noqa: E402
from direct_measure import edge_bias as eb  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.measure import Params  # noqa: E402
from direct_measure.uncertainty import McConfig, synthetic_board  # noqa: E402
from run_b4_direct import run  # noqa: E402

CASES = [f'{i:04d}' for i in range(35, 49)]
FLOOR = 4.5
SIGMA_PX = 1.5
F_REL = 0.003
CENTRE = np.array([105.0, 150.0, 30.0])
VARIANTS = ('current', 'b_only', 'edge', 'edge_raw')


def calibration(data, sid):
    """b and sigma_edge (mm) from the outline comparison of the cases other than `sid` and 0042, deployed class medians (the main form)."""
    scan = json.load(open(os.path.join(data, 'derived', 'c2_foot3d', 'edge_bias', 'edge_bias_foot3d.json')))['cases']
    dep = {r['sid']: r for r in json.load(open(os.path.join(data, 'derived', 'c2_foot3d', 'edge_bias', 'edge_bias_foot3d_deploy.json')))['cases']}
    units, dunits = [], []
    for r in scan:
        if r['sid'] in (sid, '0042'):
            continue
        for vid, v in r['views'].items():
            units.append(dict(ids=np.array(v['ids']), b=np.array(v['b']), mm_per_px=v['mm_per_px']))
            d = dep[r['sid']]['views'].get(vid, {}).get('deploy')
            if d:
                dunits.append(dict(ids=np.array(d['scan_ids']), dep_ids=np.array(d['ids']), b=np.array(d['b']), mm_per_px=v['mm_per_px']))
    s = eb.edge_sigma(units, dunits)
    return s['b_mm'], s['sigma_edge_mm']


def job(args):
    data, sid, side, truth, variant, mc_n = args
    try:
        b4 = os.path.join(data, 'derived', 'c2_foot3d', 'b4_inputs')
        cam_all = json.load(open(os.path.join(b4, 'cameras.json')))['cameras'][sid]
        ids = json.load(open(os.path.join(b4, 'three_view_subsets.json')))[sid]['requested']
        cams0 = [camera_from_entry(cam_all[i]) for i in ids]
        with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
            masks = []
            for i in ids:
                name = [n for n in z.namelist() if n.endswith(f'{sid}/{i}.png')][0]
                masks.append(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE))
        use = [k for k, m in enumerate(masks) if float((m > 0).mean()) >= MIN_AREA]
        cams0, masks = [cams0[k] for k in use], [masks[k] for k in use]
        cams, _ = canonical(cams0, FLOOR)
        b_mm, sig_mm = calibration(data, sid)
        ppm = [eb.px_per_mm(c, CENTRE) for c in cams]
        if variant in ('b_only', 'edge'):
            masks = [eb.correct_mask(m, b_mm * k) for m, k in zip(masks, ppm)]
        mask_sigma_px = None
        if variant in ('edge', 'edge_raw'):
            mask_sigma_px = float(sig_mm * np.mean(ppm))              # one value for the views (they are within a few % of each other)
        contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
        board = [synthetic_board(c, m, GROUND_EXTENT) for c, m in zip(cams, masks)]
        cfg = McConfig(n=mc_n, seed=7, sigma_px=SIGMA_PX, f_rel_sigma=F_REL, focal_resolve=True, mask_sigma_px=mask_sigma_px)
        out = run(cams, masks, contours, 1 if side == 'right' else -1, [f'v{k}' for k in range(len(cams))], None, mc_n, 7, board, Params(box=BOX, sigma_px=SIGMA_PX), cfg, False, 60)
        rec = {q: {k: out[q][k] for k in ('estimate', 'sigma_mc', 'lower', 'upper', 'hull_upper', 'bounds_only')} for q in ('FL', 'FW')}
        return dict(sid=sid, variant=variant, b_mm=b_mm, sigma_edge_mm=sig_mm, mask_sigma_px=mask_sigma_px, truth=truth, flags=out['qc']['flags'], **rec)
    except Exception:                                                              # noqa: BLE001
        import traceback
        return dict(sid=sid, variant=variant, error=traceback.format_exc())


def table(res, cases, label):
    L = [f'**{label}**', '', '| 变体 | 量 | 区间覆盖：[2.5 %, 97.5 %] | 覆盖：估计 ± 1.96 sd | 偏差 | 误差 RMS | 区间半宽中位 | 平均 sd |', '|---|---|---|---|---:|---:|---:|---:|']
    names = {'current': 'current：原掩膜，MC 原样', 'b_only': 'b_only：掩膜扣 b，MC 原样', 'edge': 'edge：掩膜扣 b，MC 掩膜项换成 N(0, σ_边缘)', 'edge_raw': 'edge_raw：原掩膜，MC 掩膜项换成 N(0, σ_边缘)'}
    for v in VARIANTS:
        rows = [r for r in res if r['variant'] == v and r['sid'] in cases and 'error' not in r]
        if not rows:
            continue
        for q in ('FL', 'FW'):
            ok = [r for r in rows if np.isfinite(r[q]['estimate']) and not r[q]['bounds_only']]
            if not ok:
                continue
            err = np.array([r[q]['estimate'] - r['truth'][q] for r in ok])
            inside = [r['truth'][q] >= r[q]['lower'] and r['truth'][q] <= r[q]['upper'] for r in ok]
            inside2 = [abs(r[q]['estimate'] - r['truth'][q]) <= 1.96 * r[q]['sigma_mc'] for r in ok]
            half = [0.5 * (r[q]['upper'] - r[q]['lower']) for r in ok]
            L.append(f"| {names[v]} | {q} | {sum(inside)} / {len(ok)} | {sum(inside2)} / {len(ok)} | {err.mean():+.2f} | {np.sqrt(np.mean(err ** 2)):.2f} | {np.median(half):.2f} | {np.mean([r[q]['sigma_mc'] for r in ok]):.2f} |")
    return L + ['']


def markdown(res):
    cal = {r['sid']: (r['b_mm'], r['sigma_edge_mm']) for r in res if 'error' not in r and r['variant'] == 'edge'}
    bs = np.array([v[0] for v in cal.values()])
    ss = np.array([v[1] for v in cal.values()])
    L = ['# σ_边缘 加进 B4 蒙特卡洛后，FL、FW 区间覆盖率有没有改善（Foot3D，只报告）', '',
         '决策线程要求：扣掉标量 b 后，按 σ_边缘 扰动整段掩膜的偏移，看 FL、FW 的 95 % 区间覆盖率有没有改善；**只报告，不据此改公式**。B4 用未精修 SAM 掩膜、三视图、sam 档设置（地面 4.5 mm、σ_px 1.5、焦距相对 SD 0.3 %、合成板），每个变体 14 例各做蒙特卡洛。'
         f'b 与 σ_边缘 由其余 13 例（不含 0042）的轮廓比较给（留一例，没有哪一例标定自己的区间）：b {bs.min():+.2f} … {bs.max():+.2f} mm，σ_边缘 {ss.min():.2f} … {ss.max():.2f} mm。', '',
         '区间 = MC 抽样的 [2.5 %, 97.5 %]，上端被外壳上界截；这是**未标定**的 MC 区间（没有 G 档的模型项），所以覆盖本来就偏低，要看的是变体之间的差。能进统计的例只有 9（FL）和 11（FW）个（B4 对其余例只给上界），覆盖率差一两例不算信号。', '']
    L += table(res, CASES, '14 例')
    L += table(res, [c for c in CASES if c != '0042'], '13 例（去 0042：B4 自己判掩膜异常）')
    cur = [r for r in res if r['variant'] == 'current' and 'error' not in r]
    for q in ('FL', 'FW'):
        drop = sorted(r['sid'] for r in cur if not np.isfinite(r[q]['estimate']) or r[q]['bounds_only'])
        L.append(f"{q}：B4 给点估计的 {len(cur) - len(drop)} / {len(cur)} 例进覆盖统计；其余 {len(drop)} 例（{'、'.join(drop) or '无'}）B4 只给上界（`*_underconstrained`）或没有估计，按 B4 自己的规则不当点估计用，不在表里（0042 在其中）。")
    L.append('')
    err = [r for r in res if 'error' in r]
    if err:
        L += ['出错的作业：' + '、'.join(f"{r['sid']}/{r['variant']}" for r in err), '']
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mc', type=int, default=60)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--cases', nargs='*', default=CASES)
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    ap.add_argument('--report')
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--c2', default=os.path.join(ROOT, '..', '..', 'reports', 'c2_foot3d', 'results_c2.json'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'edge_sigma_coverage.json')
    if a.report_only:
        res = json.load(open(path))['results']
    else:
        rows = {r['sid']: r for r in json.load(open(a.c2))['rows']}
        jobs = [(a.data, s, rows[s]['footedness_inferred'], dict(FL=rows[s]['GT']['FL'], FW=rows[s]['GT']['FW']), v, a.mc) for s in a.cases for v in a.variants]
        with Pool(a.workers) as pool:
            res = []
            for i, r in enumerate(pool.imap_unordered(job, jobs)):
                print(f"{i + 1}/{len(jobs)} {r['sid']} {r['variant']} {'ERROR' if 'error' in r else 'ok'}", flush=True)
                res.append(r)
        json.dump(dict(mc=a.mc, results=res), open(path, 'w'), default=float)
    L = markdown(res)
    if a.report:
        open(a.report, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
