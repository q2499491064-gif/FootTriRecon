"""Independent cloud recompute of the 5g metrics (CPU only) from the saved network outputs, with B2 poses recomputed in the cloud.

    python scripts/recompute_5g_metrics.py --derived <data repo>/derived/c6_5g_newphotos --manifest <MarkA4photos-new>/manifest.json \
        --calibration <cloud B2 output>/groups.json --out <OUT>

What is re-used from the local run: the quantised predictions (``preds/<group>/<view>__<variant>.npz``) and, per view and variant, the
homography ``H`` (undistorted rotated-frame pixel -> network pixel) and the rotation ``k``/network size of ``cameras.json``. What is
recomputed here, without importing the local evaluation code (which needs torch and the FOCUS checkout):

  * foot mask (largest connected island of hm > 0.5), empty-mask rate (< 200 px), border touching, mask pixels, TOC uncertainty;
  * the ray-to-ray consistency of mutually-nearest TOC matches (TOC difference < 0.02, TOC uncertainty < 0.08) of the three views, with
    the rays built from ``H^-1`` and the *cloud* B2 intrinsics and board poses (so the geometry is an independent estimate: cloud
    B1 detection + B2 calibration of this machine), points kept when in front of both cameras and not more than 5 mm below the paper;
  * the pair statistics, the variant summary and the paired differences against the baseline (per group, then a group bootstrap).

Differences from the local run that are by construction: every mask pixel is used for matching (the local run draws at most 20,000
per view at random); the ``*_mean_*`` variants are averaged from the quantised maps (toc is stored as 0 where hm <= 0.3); the
network inputs were undistorted with the local calibration, the rays here use the cloud calibration.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reconstruction.roi_crop.tta import _M, rotated_intrinsics, unrotate_map  # noqa: E402
from reconstruction.roi_crop.multiview import skew_distance  # noqa: E402

ORDER = ['top', 'medial', 'lateral']
ROLES = ['hor', 'ver90', 'hor180', 'ver270']
KINDS = ['full', 'board100', 'board150']
MEANS = {'mean_hor': ('hor', 'hor180'), 'mean_ver': ('ver90', 'ver270')}
EMPTY_MASK_PX = 200
TOC_THR, UNC_MAX = 0.02, 0.08


def variant_list():
    v = ['baseline'] + [f'{k}_{r}' for k in KINDS for r in ROLES]
    return v + [f'{k}_{m}' for k in KINDS for m in MEANS]


def load_pred(path):
    z = np.load(path)
    return dict(hm=z['hm'].astype(np.float32) / 255.0, toc=z['toc'].astype(np.float32) / 65535.0, tstd=z['tstd'].astype(np.float32))


def mean_prediction(a, b):
    return dict(toc=0.5 * (a['toc'] + unrotate_map(b['toc'].transpose(1, 2, 0), 2).transpose(2, 0, 1)),
                hm=0.5 * (a['hm'] + unrotate_map(b['hm'], 2)), tstd=0.5 * (a['tstd'] + unrotate_map(b['tstd'], 2)))


def largest_island(mask, connectivity=8):
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=connectivity)
    if n <= 1:
        return np.zeros_like(mask, bool)
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def view_stats(pred):
    mask = largest_island(pred['hm'] > 0.5)
    ys, xs = np.nonzero(mask)
    px = int(mask.sum())
    touches = bool(px and (xs.min() == 0 or ys.min() == 0 or xs.max() == mask.shape[1] - 1 or ys.max() == mask.shape[0] - 1))
    return mask, dict(mask_px=px, empty=px < EMPTY_MASK_PX, touches_border=touches,
                      toc_std_mean=float(pred['tstd'][mask].mean()) if px else None)


def rays_board(cam, K_cloud, size_wh, pose, xs, ys):
    """Unit rays (board frame) and camera centre of network pixels, from H^-1, the cloud intrinsics of the k-times rotated frame and the cloud pose."""
    k = int(cam['k'])
    Kk, _ = rotated_intrinsics(K_cloud, size_wh, k)
    uv = np.column_stack((xs, ys, np.ones(len(xs)))) @ np.linalg.inv(np.array(cam['H'])).T       # rotated-frame pixels
    d = uv @ np.linalg.inv(Kk).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r_u = d @ np.linalg.matrix_power(_M, k % 4)                      # back to the landscape camera frame
    rot = cv2.Rodrigues(np.array(pose['rvec']))[0]
    return r_u @ rot, -rot.T @ np.array(pose['tvec_mm'])


def pair_consistency(preds, masks, cams, K, size_wh, poses):
    pts = []
    for i in range(3):
        m = masks[i] & (preds[i]['tstd'] < UNC_MAX)
        ys, xs = np.nonzero(m)
        pts.append((xs, ys, preds[i]['toc'][:, ys, xs].T))
    out = {}
    for i, j in combinations(range(3), 2):
        xi, yi, ci = pts[i]
        xj, yj, cj = pts[j]
        if len(xi) < 50 or len(xj) < 50:
            out[f'{i}-{j}'] = dict(n=0)
            continue
        dij, nn_ij = cKDTree(cj).query(ci)
        _, nn_ji = cKDTree(ci).query(cj)
        mutual = (nn_ji[nn_ij] == np.arange(len(ci))) & (dij < TOC_THR)
        ia = np.nonzero(mutual)[0]
        if len(ia) < 20:
            out[f'{i}-{j}'] = dict(n=int(len(ia)))
            continue
        ib = nn_ij[ia]
        d1, c1 = rays_board(cams[i], K, size_wh, poses[i], xi[ia], yi[ia])
        d2, c2 = rays_board(cams[j], K, size_wh, poses[j], xj[ib], yj[ib])
        dist, mid, s1, s2 = skew_distance(c1, d1, c2, d2)
        side = np.sign(c1[2])
        front = (s1 > 0) & (s2 > 0) & (mid[:, 2] * side > -5.0)
        dist = dist[front]
        out[f'{i}-{j}'] = dict(n=int(front.sum()), n_candidates=int(len(ia)),
                               median_mm=float(np.median(dist)) if len(dist) else None,
                               p90_mm=float(np.percentile(dist, 90)) if len(dist) else None)
    return out


def summarize(per_group, variants, n_boot=2000):
    rows = {}
    for v in variants:
        med, p90, nm, zoom, mpx, ts, empty, border, nviews, pairs_total = [], [], [], [], [], [], 0, 0, 0, 0
        for rec in per_group.values():
            r = rec[v]
            zoom.append(np.mean(r['zoom']))
            for st in r['views'].values():
                nviews += 1
                empty += st['empty']
                border += st['touches_border']
                if not st['empty']:
                    mpx.append(st['mask_px'])
                    ts.append(st['toc_std_mean'])
            for p in r['pairs'].values():
                pairs_total += 1
                if p.get('median_mm') is not None:
                    med.append(p['median_mm'])
                    p90.append(p['p90_mm'])
                    nm.append(p['n'])
        rows[v] = dict(n_pairs=len(med), pairs_total=pairs_total, empty_mask_rate=empty / nviews, border_touch_rate=border / nviews,
                       median_of_median_mm=float(np.median(med)) if med else None, mean_median_mm=float(np.mean(med)) if med else None,
                       mean_p90_mm=float(np.mean(p90)) if p90 else None, mean_matches=float(np.mean(nm)) if nm else None,
                       mean_zoom=float(np.mean(zoom)), mean_mask_px=float(np.mean(mpx)) if mpx else None,
                       mean_toc_std=float(np.mean(ts)) if ts else None)
    rng = np.random.default_rng(0)
    for v in variants:
        if v == 'baseline':
            continue
        per_g, better, n = [], 0, 0
        for rec in per_group.values():
            d = [p['median_mm'] - rec['baseline']['pairs'][k]['median_mm'] for k, p in rec[v]['pairs'].items()
                 if p.get('median_mm') is not None and rec['baseline']['pairs'].get(k, {}).get('median_mm') is not None]
            if d:
                per_g.append(np.mean(d))
                better += sum(x < 0 for x in d)
                n += len(d)
        if per_g:
            boots = [np.mean(rng.choice(per_g, len(per_g))) for _ in range(n_boot)]
            rows[v]['delta_median_mm'] = dict(mean=float(np.mean(per_g)), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                              frac_pairs_better=better / n, n_pairs=n, n_groups=len(per_g))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--derived', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--calibration', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cameras = json.load(open(a.derived / 'cameras.json'))
    local_pg = json.load(open(a.derived / 'per_group.json'))
    local_sum = json.load(open(a.derived / 'summary.json'))
    calib = json.load(open(a.calibration))
    manifest = json.load(open(a.manifest, encoding='utf-8'))
    variants = variant_list()
    per_group, kcheck = {}, []
    for group in manifest['groups']:
        gid = group['group_id']
        if gid not in cameras:
            continue
        entry = calib.get(gid, {})
        if not entry.get('selected'):
            print(f'{gid}: no cloud calibration, skipped')
            continue
        fit = entry['selection']['fits'][entry['selected']]
        K, size_wh = np.array(fit['K']), tuple(fit['size_wh'])
        poses = {p['view']: p for p in fit['per_view']}
        store = {}
        gdir = a.derived / 'preds' / gid.replace('/', '__')
        for v in variants:
            for name in ORDER:
                if 'mean' in v:
                    kind, mean = v.split('_', 1)
                    r1, r2 = MEANS[mean]
                    store[(name, v)] = mean_prediction(store[(name, f'{kind}_{r1}')], store[(name, f'{kind}_{r2}')])
                else:
                    store[(name, v)] = load_pred(gdir / f'{name}__{v}.npz')
        rec = {}
        for v in variants:
            masks, stats, preds, cams = [], [], [], []
            for name in ORDER:
                m, st = view_stats(store[(name, v)])
                masks.append(m)
                stats.append(st)
                preds.append(store[(name, v)])
                src = v.replace('_mean_hor', '_hor').replace('_mean_ver', '_ver90')      # a mean variant uses the camera of its first member
                cams.append(cameras[gid][f'{name}/{src}'])
                if 'mean' not in v:
                    c = cameras[gid][f'{name}/{v}']
                    Kk_loc = np.linalg.inv(np.array(c['H'])) @ np.array(c['Kv'])
                    Kk_cl, _ = rotated_intrinsics(K, size_wh, int(c['k']))
                    kcheck.append(dict(group=gid, view=name, variant=v, fx_loc=float(Kk_loc[0, 0]), fy_loc=float(Kk_loc[1, 1]),
                                       fx_cloud=float(Kk_cl[0, 0]), fy_cloud=float(Kk_cl[1, 1]),
                                       c_loc=[float(Kk_loc[0, 2]), float(Kk_loc[1, 2])], c_cloud=[float(Kk_cl[0, 2]), float(Kk_cl[1, 2])]))
            base_scale = np.array(cameras[gid]['top/baseline']['Kv'])[0, 0]
            rec[v] = dict(zoom=[float(np.array(cams[i]['Kv'])[0, 0] / base_scale) for i in range(3)], views=dict(zip(ORDER, stats)),
                          pairs=pair_consistency(preds, masks, cams, K, size_wh, [poses[n] for n in ORDER]))
        per_group[gid] = rec
        b = rec['baseline']['pairs']
        print(gid, 'baseline medians (mm):', {k: round(p['median_mm'], 2) for k, p in b.items() if p.get('median_mm') is not None},
              '| local:', {k: round(p['median_mm'], 2) for k, p in local_pg[gid]['baseline']['pairs'].items()}, flush=True)
    rows = summarize(per_group, variants)
    # ---- comparison with the local run
    cmp = dict(groups=sorted(per_group))
    mpx_diff, empty_same, tstd_diff, border_same, nviews = [], 0, [], 0, 0
    for gid, rec in per_group.items():
        for v in variants:
            if 'mean' in v:
                continue
            for name in ORDER:
                s, l = rec[v]['views'][name], local_pg[gid][v]['views'][name]
                nviews += 1
                mpx_diff.append(s['mask_px'] - l['mask_px'])
                empty_same += int(s['empty'] == l['empty'])
                border_same += int(s['touches_border'] == l['touches_border'])
                if s['toc_std_mean'] is not None and l['toc_std_mean'] is not None:
                    tstd_diff.append(s['toc_std_mean'] - l['toc_std_mean'])
    cmp['views'] = dict(n=nviews, mask_px_diff_abs_max=int(np.abs(mpx_diff).max()), mask_px_diff_exact=int(sum(d == 0 for d in mpx_diff)),
                        empty_agree=empty_same, border_agree=border_same, tstd_diff_abs_max=float(np.abs(tstd_diff).max()))
    mean_diff = {}
    for gid, rec in per_group.items():
        for v in variants:
            if 'mean' not in v:
                continue
            for name in ORDER:
                mean_diff.setdefault(v, []).append(rec[v]['views'][name]['mask_px'] - local_pg[gid][v]['views'][name]['mask_px'])
    cmp['mean_variant_mask_px_diff_abs_max'] = {v: int(np.abs(d).max()) for v, d in mean_diff.items()}
    fl = np.array([[k['fx_loc'], k['fx_cloud'], k['fy_loc'], k['fy_cloud']] for k in kcheck])
    cmp['intrinsics'] = {}
    for gid in per_group:
        sel = [k for k in kcheck if k['group'] == gid]
        cmp['intrinsics'][gid] = dict(fx_local=float(np.mean([k['fx_loc'] for k in sel])), fx_cloud=float(np.mean([k['fx_cloud'] for k in sel])),
                                      ratio=float(np.mean([k['fx_cloud'] / k['fx_loc'] for k in sel])),
                                      principal_point_shift_px=float(np.mean([np.hypot(*(np.array(k['c_cloud']) - np.array(k['c_loc']))) for k in sel])))
    pm_l, pm_c, gp = [], [], []
    for gid, rec in per_group.items():
        for k, p in rec['baseline']['pairs'].items():
            if p.get('median_mm') is not None:
                pm_l.append(local_pg[gid]['baseline']['pairs'][k]['median_mm'])
                pm_c.append(p['median_mm'])
                gp.append(f'{gid} {k}')
    pm_l, pm_c = np.array(pm_l), np.array(pm_c)
    from scipy.stats import spearmanr
    cmp['baseline_pair_median'] = dict(n=len(pm_l), local_median=float(np.median(pm_l)), cloud_median=float(np.median(pm_c)),
                                       spearman=float(spearmanr(pm_l, pm_c)[0]), mean_abs_diff=float(np.abs(pm_l - pm_c).mean()),
                                       max_abs_diff=float(np.abs(pm_l - pm_c).max()))
    # groups whose cloud calibration reproduces the local one (fx within 0.5 % and principal point within 2 px): the geometry is the same there
    same = [g for g, c in cmp['intrinsics'].items() if abs(c['ratio'] - 1) < 0.005 and c['principal_point_shift_px'] < 2.0]
    sub_cloud = summarize({g: per_group[g] for g in same}, variants) if same else {}
    sub_local = summarize({g: {v: local_pg[g][v] for v in variants} for g in same}, variants) if same else {}
    cmp['same_calibration_groups'] = same
    out = dict(variants=rows, comparison=cmp, per_group=per_group, local_summary=local_sum['variants'],
               subset_same_calibration=dict(groups=same, cloud=sub_cloud, local=sub_local))
    json.dump(out, open(a.out / 'recompute_5g.json', 'w'), indent=1)
    L = ['# 5g recompute in the cloud (CPU): saved predictions + cloud B1/B2 poses', '',
         f"views compared with the local run (non-mean variants): {cmp['views']['n']}; mask pixels identical in {cmp['views']['mask_px_diff_exact']}, max |diff| "
         f"{cmp['views']['mask_px_diff_abs_max']} px; empty-mask flag agrees {cmp['views']['empty_agree']}/{cmp['views']['n']}; border-touch flag agrees "
         f"{cmp['views']['border_agree']}/{cmp['views']['n']}; max |TOC-uncertainty difference| {cmp['views']['tstd_diff_abs_max']:.5f}", '',
         '| variant | pairs | empty mask | ray gap median of medians (cloud / local) | mean median (cloud / local) | p90 mean (cloud / local) | matches | mask px (cloud / local) | TOC unc. (cloud / local) | delta median gap vs baseline, cloud [95% CI] | delta, local [95% CI] |',
         '|---|---:|---:|---|---|---|---:|---|---|---|---|']
    f = lambda x, p=2: 'n/a' if x is None else f'{x:.{p}f}'  # noqa: E731
    for v, e in rows.items():
        l = local_sum['variants'][v]
        d, dl = e.get('delta_median_mm'), l.get('delta_median_mm')
        cell = lambda d: '' if d is None else f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"  # noqa: E731
        L.append(f"| {v} | {e['n_pairs']}/{e['pairs_total']} | {100 * e['empty_mask_rate']:.0f}% ({100 * l['empty_mask_rate']:.0f}%) | "
                 f"{f(e['median_of_median_mm'])} / {f(l['median_of_median_mm'])} | {f(e['mean_median_mm'])} / {f(l['mean_median_mm'])} | "
                 f"{f(e['mean_p90_mm'])} / {f(l['mean_p90_mm'])} | {f(e['mean_matches'], 0)} | {f(e['mean_mask_px'], 0)} / {f(l['mean_mask_px'], 0)} | "
                 f"{f(e['mean_toc_std'], 4)} / {f(l['mean_toc_std'], 4)} | {cell(d)} | {cell(dl)} |")
    b = cmp['baseline_pair_median']
    L += ['', f"baseline pair medians, {b['n']} view pairs: local median {b['local_median']:.2f} mm, cloud {b['cloud_median']:.2f} mm; rank correlation "
          f"{b['spearman']:.2f}; mean |difference| {b['mean_abs_diff']:.2f} mm, max {b['max_abs_diff']:.2f} mm", '',
          '| group | fx local (from cameras.json) | fx cloud | ratio | principal point shift (px) |', '|---|---:|---:|---:|---:|']
    for gid, c in cmp['intrinsics'].items():
        L.append(f"| {gid} | {c['fx_local']:.1f} | {c['fx_cloud']:.1f} | {c['ratio']:.3f} | {c['principal_point_shift_px']:.1f} |")
    if same:
        L += ['', f'### Groups whose cloud calibration equals the local one ({len(same)}: ' + ', '.join(same) + ')', '',
              '| variant | ray gap median of medians (cloud / local) | mean median (cloud / local) | delta vs baseline, cloud [95% CI] | delta, local [95% CI] |', '|---|---|---|---|---|']
        cell = lambda d: '' if d is None else f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"  # noqa: E731
        for v in variants:
            e, l = sub_cloud[v], sub_local[v]
            L.append(f"| {v} | {f(e['median_of_median_mm'])} / {f(l['median_of_median_mm'])} | {f(e['mean_median_mm'])} / {f(l['mean_median_mm'])} | "
                     f"{cell(e.get('delta_median_mm'))} | {cell(l.get('delta_median_mm'))} |")
    (a.out / 'recompute_5g.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
