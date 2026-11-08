"""C3 formal run (spec-v2.5): size errors, definition stability, constant sensitivity, vertical-shift invariance and
Chamfer-vs-size rank correlation on Foot3D Multiview.

Usage (from the code root): python scripts/run_c3_eval.py <P> --out <OUT> [--methods FOUND FOCUS_O ...] [--workers 4] [--skip-stability] [--n-points 40000] [--summary-only]
  <P>/foot3d_mv/<sid>/mesh.obj              GT scans (metres, floor z=0); <P>/Foot3D/Multiview/<sid>/mesh.obj
                                            (the layout of the FootTriRecon-data repository) is accepted too
  <P>/paper_fits/<METHOD>/<sid>/mesh.obj    published fits (metres)
Writes <OUT>/results_c3.json, <OUT>/results_c3.md and <OUT>/fig_chamfer_vs_size.png.

Same measurement code (foot_measure.measure_foot, spec-v2.5) is applied to GT scans and fits. Meshes are measured as given in the
shared scene frame (floor plane z = 0, which is what the fits are aligned to); the spec's classification bands are taken above
each mesh's own plantar contact height. Footedness is not recorded for Foot3D: it is inferred once on the GT scan (toe-line slope and
arch gap, measurement.evaluation.infer_footedness) and passed to every mesh of the scene.
Per mesh the run records: the sizes, QC flags and second-toe method, the range over the search-parameter variants (spec 8.6; 13 with the floor-zone rule off, 17 with --floor-zones),
the range over the 14 definition-constant variants (spec 8.7, reported only), the effect of lifting / lowering the mesh by 2 and 20 mm
(spec 8.2 acceptance for FL, FW; transfer coefficients for BG, IG, IH, HW), and Chamfer. BG is a proportional anatomical proxy
(GB/T 3293 first / fifth metatarsophalangeal stations at 0.725 / 0.635 FL), not the girth over the true metatarsal heads.
Chamfer follows spec section 10 (z <= 100 mm, no sole faces, area-uniform samples per side, no scaling), reported without alignment and
after rigid ICP, with >= 40,000 samples per side (point-to-point sampling noise floor about 0.5 mm, measured per GT scan) and a
point-to-surface distance that has no sampling floor; both are rank-correlated with the size errors.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement.chamfer import chamfer  # noqa: E402
from measurement.evaluation import (CONSTANT_SENSITIVITY, FLOOR_ZONE_VARIANTS, KEYS, STABILITY_VARIANTS, infer_footedness,  # noqa: E402
                                    scalars)
from measurement.foot_measure import DEFAULTS, SPEC_VERSION, measure_foot, measurement_points  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402,F401

DEFAULT_METHODS = ['FOUND', 'FOCUS_O', 'FOCUS_SFM', 'COLMAP']
RANK_KEYS = ['FL', 'FW', 'BG', 'IG', 'IH']
# the ball girth (BG) is unreliable when the GT scan itself raises one of these flags (oblique ball plane / empty ball station)
BG_GT_FAIL_FLAGS = {'ball_plane_oblique', 'ball_station_empty'}
STABILITY_TARGET_MM = 0.3  # spec 8.6: FL and FW range over the search-parameter variants
STABILITY_TARGETS = dict(FL=0.3, FW=0.3, BG=2.0, BG_allproj=2.0, BH=1.0, IG=1.0, IG_GB=1.0, IH=1.0, TH=1.0, HPH=1.0, HW=1.0)   # spec 8.6: acceptance for FL, FW; provisional targets for the rest
ZSHIFTS = (-20.0, -2.0, 2.0, 20.0)         # spec 8.2
SLOPE_KEYS = ('BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH', 'HW')
FLOOR_KEYS = ('BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH')   # sizes counted from the floor: the two conventions differ here only   # heights and girths follow the scene floor (spec 6.4)


OVERRIDE = {}                               # parameter overrides for the whole run (--floor-zones); set in main() before the pool forks
VARIANTS = list(STABILITY_VARIANTS)         # search-parameter variants of this run (spec 8.6)
POINTSET_KEYS = {'resample_h', 'contact_q', 'leg_component_zmin_frac', 'fragment_area_frac'}   # variants of these need a rebuilt point set


def _measure(V, F, side, params=None, points=None):
    """Sizes, QC and landmarks-derived diagnostics of one mesh; (None, [error]) when the measurement itself fails."""
    try:
        m = measure_foot(V, F, footedness=side, params=dict(OVERRIDE, **(params or {})), points=points)
        return scalars(m), m
    except Exception as e:  # noqa: BLE001 - a broken fit must not abort the whole run
        return None, [f'error:{type(e).__name__}:{e}']


def _diag(m):
    q = m['qc']
    return dict(flags=q['flags'], toe2_method=q['toe2_method'], n_toe_tips=q['n_toe_tips'], floor_offset=q['floor_offset'],
                max_penetration=q['max_penetration'], m1m5_axis_angle=q['m1m5_axis_angle'], n_points=q['n_points'], HPH_argmax=q['HPH_argmax'],
                toe2_sky_runs=q['toe2_sky_runs'], toe2_sky_agree=q['toe2_sky_agree'], toe2_r=q['toe2_r'], toe2_skyline_dm=q['toe2_skyline_dm'],
                FBmax_minus_FW=float(m['FBmax'] - m['FW']), axis_deg=float(np.degrees(np.arctan2(m['axis']['direction'][1], m['axis']['direction'][0]))))


def _ptp(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.max() - x.min()) if len(x) else float('nan')   # a size that is undefined (NaN) in a variant is left out of its range


def _ranges(vals):
    vals = [v for v in vals if v is not None]
    return {k: _ptp([v[k] for v in vals]) for k in KEYS} if vals else None


def process_mesh(V, F, side, do_stability):
    """Everything per mesh except Chamfer: base measurement, stability variants, constant variants, vertical shifts."""
    h, q = DEFAULTS['resample_h'], DEFAULTS['contact_q']
    pts = measurement_points(V, F, h, q, OVERRIDE)
    base, m = _measure(V, F, side, points=pts)
    out = dict(sizes=base)
    if base is None:
        out['flags'] = m
        return out
    out.update(_diag(m))
    # second convention for the floor-referenced sizes: the mesh's own plantar contact (z_c) as the floor. The Foot3D frame has z = 0
    # about 4.5 mm below the actual sole, so sizes counted from the scene floor carry that offset (and the sunk fits lose their sunk part)
    out['sizes_contact'] = _measure(V - np.array([0.0, 0.0, m['qc']['floor_offset']]), F, side)[0]
    if not do_stability:
        return out
    stab_full = [_measure(V, F, side, p, None if POINTSET_KEYS & set(p) else pts) for p in VARIANTS]
    stab = [v for v, _ in stab_full]
    out['stability_range_mm'] = _ranges(stab)
    out['stability_toe2'] = [mm['qc']['toe2_method'] if v is not None else None for v, mm in stab_full]
    out['stability_split'] = [bool(v is not None and 'toe2_split' in mm['qc']['flags']) for v, mm in stab_full]
    out['stability_edge'] = [bool(v is not None and 'toe2_window_edge' in mm['qc']['flags']) for v, mm in stab_full]
    ok = [(i, v) for i, v in enumerate(stab) if v is not None]
    out['stability_driver'] = {k: int(max(ok, key=lambda iv: abs(iv[1][k] - base[k]))[0]) for k in ('FL', 'FW')}
    const, const_toe2 = [], []
    for prm in CONSTANT_SENSITIVITY:
        v, mm = _measure(V, F, side, prm, None if POINTSET_KEYS & set(prm) else pts)
        const.append(v)
        const_toe2.append(mm['qc']['toe2_method'] if v is not None else None)
    out['constant_range_mm'] = _ranges(const)
    out['constant_toe2_method'] = const_toe2
    out['constant_values'] = const
    shifted = {}
    for dz in ZSHIFTS:
        v, _ = _measure(V + np.array([0.0, 0.0, dz]), F, side)
        shifted[dz] = v
    if all(v is not None for v in shifted.values()):
        out['zshift'] = dict(max_diff_FL_FW=float(max(abs(v[k] - base[k]) for v in shifted.values() for k in ('FL', 'FW'))),
                             slope2={k: float((shifted[2.0][k] - shifted[-2.0][k]) / 4.0) for k in SLOPE_KEYS},
                             slope20={k: float((shifted[20.0][k] - shifted[-20.0][k]) / 40.0) for k in SLOPE_KEYS})
    return out


def process_scene(args):
    P, sid, methods, do_stability, n_points = args
    V, F = load_obj(f'{gt_root(P)}/{sid}/mesh.obj')
    V = V * 1000.0
    side, inf_flags = infer_footedness(V, F, return_flags=True)
    row = dict(sid=sid, footedness_inferred=side, footedness_inference_flags=inf_flags)
    meshes = {'GT': (V, F)}
    for meth in methods:
        pth = f'{P}/paper_fits/{meth}/{sid}/mesh.obj'
        if os.path.exists(pth):
            Vf, Ff = load_obj(pth)
            meshes[meth] = (Vf * 1000.0, Ff)
    row['coarse_edge_median_mm'] = {}
    for name, (Vx, Fx) in meshes.items():
        rec = process_mesh(Vx, Fx, side, do_stability)
        row[name] = rec['sizes']
        row[name + '_info'] = {k: v for k, v in rec.items() if k != 'sizes'}
        row[name + '_flags'] = rec.get('flags', [])
        e = np.concatenate([np.linalg.norm(Vx[Fx[:, i]] - Vx[Fx[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])
        row['coarse_edge_median_mm'][name] = float(np.median(e))
    Vm, Fm = V * np.array([1.0, -1.0, 1.0]), F[:, ::-1]
    mir, _ = _measure(Vm, Fm, 'right' if side == 'left' else 'left')
    row['mirror_max_diff'] = max(abs(mir[k] - row['GT'][k]) for k in KEYS)
    row['GT_chamfer_floor'] = chamfer(V, F, V, F, n=n_points)  # two independent samples of the same surface: the metric's noise floor
    for meth in methods:
        if meth in meshes:
            row[meth + '_chamfer'] = chamfer(meshes[meth][0], meshes[meth][1], V, F, n=n_points, align=False)
            row[meth + '_chamfer_icp'] = chamfer(meshes[meth][0], meshes[meth][1], V, F, n=n_points, align=True)
    return row


def _q(x, f='{:.2f}'):
    x = np.asarray(x, float)
    return f'{f.format(np.nanmedian(x))} / {f.format(np.nanmax(x))}'


def is_split(r, nm):
    """True when the second toe is not unique: level 1 failed and the anatomical window holds two near-equal tips (toe2_split, spec 2.4.4, v2.4)."""
    return 'toe2_split' in r.get(nm + '_info', {}).get('flags', [])


def is_edge(r, nm):
    """True when the frontmost window point lies within 0.5 mm of a window bound (toe2_window_edge, spec v2.4): the tip may be outside the window."""
    return 'toe2_window_edge' in r.get(nm + '_info', {}).get('flags', [])


def gt_unstable(r):
    """A GT scan whose FL or FW moves by more than the acceptance over the search-parameter variants, or whose second toe is split."""
    st = r.get('GT_info', {}).get('stability_range_mm')
    return is_split(r, 'GT') or (st is not None and max(st['FL'], st['FW']) > STABILITY_TARGET_MM)


def _pass(sel):
    fl = [abs(r[1]['FL'] - r[0]['FL']) <= 2.0 for r in sel]
    fw = [abs(r[1]['FW'] - r[0]['FW']) <= min(2.0, 0.02 * r[0]['FW']) for r in sel]
    bg = [abs(r[1]['BG'] - r[0]['BG']) <= 4.0 for r in sel]
    return dict(FL_le_2=sum(fl), FW_le_min2_2pct=sum(fw), FL_and_FW=sum(a and b for a, b in zip(fl, fw)), BG_le_4=sum(bg), n=len(sel))


def summarize(rows, methods, variants=None, override=None):
    variants = variants or STABILITY_VARIANTS
    from scipy.stats import spearmanr
    lines, res = [], {'errors': {}, 'rank_corr': {}, 'pass_rate': {}, 'stability': {}, 'constants': {}, 'zshift': {}, 'toe2': {}, 'floor': {}}
    n = len(rows)
    names = ['GT'] + methods
    lines.append(f'# C3 run summary, {SPEC_VERSION} ({n} scenes)\n')
    lines.append('BG is a proportional anatomical proxy: the girth of the vertical section through the GB/T 3293 first / fifth metatarsophalangeal '
                 'stations (0.725 / 0.635 FL), not the girth over the true metatarsal heads. No scene has skin markers, so BG_marker is not available.\n')
    if override:
        lines.append(f'Parameter override for the whole run: {override}\n')
    lines.append(f'mirror invariance, max diff over scenes: {max(r["mirror_max_diff"] for r in rows):.4f} mm\n')
    side_flags = [f for r in rows for f in r['footedness_inference_flags']]
    lines.append(f'footedness inferred on the GT scans: ' + ', '.join(f'{s} {sum(r["footedness_inferred"] == s for r in rows)}' for s in ('left', 'right'))
                 + (f'; inference flags: {sorted(set(side_flags))}' if side_flags else '') + '\n')
    floor = [r['GT_chamfer_floor'] for r in rows]
    res['chamfer_floor'] = dict(p2p_mean=float(np.mean([f['mean'] for f in floor])),
                                p2p_max=float(np.max([f['mean'] for f in floor])),
                                p2s_mean=float(np.mean([f['p2s']['mean'] for f in floor])))
    lines.append(f'Chamfer sampling floor (a GT scan against an independent resample of itself, mean over scenes): '
                 f'point-to-point {res["chamfer_floor"]["p2p_mean"]:.2f} mm (max {res["chamfer_floor"]["p2p_max"]:.2f}), '
                 f'point-to-surface {res["chamfer_floor"]["p2s_mean"]:.3f} mm\n')
    # ---- second-toe method, floor offset, coarse meshes
    lines.append('## Second-toe method, contact height (floor_offset) and mesh resolution\n')
    lines.append('| mesh | second toe: profile / window / none (of which split; window_edge) | floor_offset mm: min / median / max | penetration > 2 mm | median edge mm: min / median / max | coarse_mesh scenes | FBmax - FW mm: median / max |')
    lines.append('|---|---|---|---|---|---|---|')
    for nm in names:
        have = [r for r in rows if r.get(nm) is not None and nm + '_info' in r and 'toe2_method' in r[nm + '_info']]
        if not have:
            continue
        info = [r[nm + '_info'] for r in have]
        cnt = {m: sum(i['toe2_method'] == m for i in info) for m in ('profile', 'window', 'none')}
        cnt['split'] = sum('toe2_split' in i['flags'] for i in info)
        cnt['split_scenes'] = [r['sid'] for r in have if is_split(r, nm)]
        cnt['window_edge'] = sum('toe2_window_edge' in i['flags'] for i in info)
        cnt['window_edge_scenes'] = [r['sid'] for r in have if is_edge(r, nm)]
        fo = np.array([i['floor_offset'] for i in info])
        edge = np.array([r['coarse_edge_median_mm'][nm] for r in have])
        coarse = [r['sid'] for r in have if 'coarse_mesh' in r[nm + '_info']['flags']]
        pen = sum('penetration_gt_2mm' in i['flags'] for i in info)
        fbfw = np.array([i['FBmax_minus_FW'] for i in info])
        res['toe2'][nm] = cnt
        res['floor'][nm] = dict(min=float(fo.min()), median=float(np.median(fo)), max=float(fo.max()), penetration_gt_2mm=int(pen), coarse=coarse)
        lines.append(f'| {nm} | {cnt["profile"]} / {cnt["window"]} / {cnt["none"]} ({cnt["split"]}; {cnt["window_edge"]}) | {fo.min():+.2f} / {np.median(fo):+.2f} / {fo.max():+.2f} | {pen}/{len(have)} | '
                     f'{edge.min():.2f} / {np.median(edge):.2f} / {edge.max():.2f} | {", ".join(coarse) or "-"} | {np.median(fbfw):.2f} / {fbfw.max():.2f} |')
    lines.append('')
    # ---- second-toe diagnostics (spec v2.4): where the chosen toe lies relative to M1 and FW, and whether the skyline agrees
    lines.append('## Second-toe diagnostics (spec v2.4)\n')
    lines.append('r = (m(M1) - m(second toe)) / FW; the anatomical window is r = 0.44 +- 0.05. The skyline (9 windows, spec v2.3) is a diagnostic only; '
                 'dm = m(skyline toe) - m(chosen toe).\n')
    lines.append('| mesh | r: min / median / max | toe2_profile_outside_window | toe2_skyline_disagrees (|dm| > 3 mm) | skyline |dm| mm: median / max | skyline runs agreeing: median |')
    lines.append('|---|---|---|---|---|---|')
    res['toe2_diag'] = {}
    for nm in names:
        have = [r for r in rows if r.get(nm) is not None and nm + '_info' in r and 'toe2_method' in r[nm + '_info']]
        if not have:
            continue
        info = [r[nm + '_info'] for r in have]
        rr = np.array([i['toe2_r'] for i in info], float)
        dm = np.abs(np.array([i['toe2_skyline_dm'] for i in info], float))
        ag = np.array([i['toe2_sky_agree'] for i in info], float)
        outw = [r['sid'] for r in have if 'toe2_profile_outside_window' in r[nm + '_info']['flags']]
        dis = [r['sid'] for r in have if 'toe2_skyline_disagrees' in r[nm + '_info']['flags']]
        res['toe2_diag'][nm] = dict(r_min=float(np.nanmin(rr)), r_median=float(np.nanmedian(rr)), r_max=float(np.nanmax(rr)), profile_outside_window=outw,
                                    skyline_disagrees=dis, dm_median=float(np.nanmedian(dm)) if np.isfinite(dm).any() else None,
                                    dm_max=float(np.nanmax(dm)) if np.isfinite(dm).any() else None)
        lines.append(f'| {nm} | {np.nanmin(rr):.3f} / {np.nanmedian(rr):.3f} / {np.nanmax(rr):.3f} | {len(outw)}' + (f' ({", ".join(outw)})' if outw else '') +
                     f' | {len(dis)}' + (f' ({", ".join(dis)})' if dis else '')
                     + (f' | {np.nanmedian(dm):.1f} / {np.nanmax(dm):.1f} | {np.nanmedian(ag):.2f} |' if np.isfinite(dm).any() else ' | - | - |'))
    lines.append('')
    # ---- v2.1 outputs: heel point height, tarsal girth
    lines.append('## v2.1 outputs: heel point height and IG_GB\n')
    lines.append('| mesh | HPH - HPH_argmax (height of the rearmost point) mm: min / median / max | hph_band_open (HPH = NaN) | IG_GB empty (section_empty:ig_gb_top) | IG_GB - IG mm: median / min / max |')
    lines.append('|---|---|---|---|---|')
    for nm in names:
        have = [r for r in rows if r.get(nm) is not None and nm + '_info' in r and 'toe2_method' in r[nm + '_info']]
        if not have:
            continue
        op = sum('hph_band_open' in r[nm + '_info']['flags'] for r in have)
        d = np.array([r[nm]['HPH'] - r[nm + '_info']['HPH_argmax'] for r in have], float)
        d = d[np.isfinite(d)]                      # v2.3: HPH is NaN when the band is open (no heel prominence)
        em = sum('section_empty:ig_gb_top' in r[nm + '_info']['flags'] for r in have)
        dg = np.array([r[nm]['IG_GB'] - r[nm]['IG'] for r in have], float)
        res.setdefault('v21', {})[nm] = dict(hph_minus_argmax=[float(d.min()), float(np.median(d)), float(d.max())] if len(d) else None, band_open=int(op),
                                             hph_defined=int(len(d)), ig_gb_empty=int(em), ig_gb_minus_ig_median=float(np.nanmedian(dg)))
        lines.append(f'| {nm} | ' + (f'{d.min():+.1f} / {np.median(d):+.1f} / {d.max():+.1f} (n={len(d)})' if len(d) else 'undefined') + f' | {op}/{len(have)} | {em}/{len(have)} | '
                     f'{np.nanmedian(dg):+.1f} / {np.nanmin(dg):+.1f} / {np.nanmax(dg):+.1f} |')
    lines.append('')
    # ---- BG sensitivity to load bearing
    lines.append('## BG sensitivity to the load-bearing state: BG_allproj - BG\n')
    lines.append('BG_allproj is the girth of the same ball section when every section point is dropped vertically to the floor (the spec-v2 rule); '
                 'the difference is an upper bound of what a loaded, flattened foot could add to the taut-tape BG.\n')
    lines.append('| mesh | BG_allproj - BG mm: min / median / max | share of BG % : median / max |')
    lines.append('|---|---|---|')
    for nm in names:
        have = [r[nm] for r in rows if r.get(nm) is not None and np.isfinite(r[nm].get('BG', np.nan))]
        if not have:
            continue
        d = np.array([h['BG_allproj'] - h['BG'] for h in have])
        sh = 100.0 * d / np.array([h['BG'] for h in have])
        res.setdefault('bg_allproj', {})[nm] = dict(min=float(d.min()), median=float(np.median(d)), max=float(d.max()),
                                                     share_median=float(np.median(sh)), share_max=float(sh.max()))
        lines.append(f'| {nm} | {d.min():+.1f} / {np.median(d):+.1f} / {d.max():+.1f} | {np.median(sh):.1f} / {sh.max():.1f} |')
    lines.append('')
    # ---- definition stability (search parameters, acceptance)
    if any('stability_range_mm' in r.get(nm + '_info', {}) for r in rows for nm in names):
        lines.append(f'## Definition stability: range over the {len(variants)} search-parameter variants (spec 8.6), mm, median / max over scenes\n')
        lines.append('| mesh | ' + ' | '.join(KEYS) + ' |')
        lines.append('|---|' + '---|' * len(KEYS))
        for nm in names:
            have = [r[nm + '_info']['stability_range_mm'] for r in rows if 'stability_range_mm' in r.get(nm + '_info', {})]
            if not have:
                continue
            lines.append(f'| {nm} | ' + ' | '.join(_q([h[k] for h in have]) for k in KEYS) + ' |')
            res['stability'][nm] = {k: [float(np.nanmedian([h[k] for h in have])), float(np.nanmax([h[k] for h in have]))] for k in KEYS}
            res['stability'][nm]['n_over_target'] = {k: int(sum(h[k] > t for h in have)) for k, t in STABILITY_TARGETS.items()}
            res['stability'][nm]['over_target_scenes'] = {k: [r['sid'] for r in rows if 'stability_range_mm' in r.get(nm + '_info', {})
                                                              and r[nm + '_info']['stability_range_mm'][k] > t] for k, t in STABILITY_TARGETS.items()}
        lines.append('\nScenes over the target (FL, FW acceptance 0.3 mm; BG 2 mm, the other sizes 1 mm provisional), of %d: ' % n + '; '.join(
            f'{nm} ' + ' '.join(f'{k} {c}' for k, c in v['n_over_target'].items()) for nm, v in res['stability'].items()))
        for nm, v in res['stability'].items():
            for k in ('FL', 'FW'):
                sc = v['over_target_scenes'][k]
                if sc:
                    drv = {r['sid']: variants[r[nm + '_info']['stability_driver'][k]] for r in rows if r['sid'] in sc}
                    lines.append(f'- {nm} {k} over 0.3 mm in {", ".join(sc)}; worst variant: ' + '; '.join(f'{s} {d}' for s, d in drv.items()))
        lines.append('')
        # ---- FL, FW stability with and without the meshes whose second toe is split (spec v2.4)
        lines.append('## FL, FW stability with and without split meshes (toe2_split: level 1 failed and the anatomical window holds two near-equal tips)\n')
        lines.append('FL / FW range over the variants, median / max (mm), and the number of meshes over 0.3 mm; "all" includes the split meshes, "no split" leaves them out.\n')
        lines.append('| mesh | meshes | split meshes | FL all | FL no split | FW all | FW no split | over 0.3 mm FL, all / no split | over 0.3 mm FW, all / no split |')
        lines.append('|---|---|---|---|---|---|---|---|---|')
        res['stability_split'] = {}
        for nm in names:
            have = [r for r in rows if 'stability_range_mm' in r.get(nm + '_info', {})]
            if not have:
                continue
            ns = [r for r in have if not is_split(r, nm)]
            sp = [r['sid'] for r in have if is_split(r, nm)]
            rec = dict(n=len(have), n_split=len(sp), split_scenes=sp)
            cells = []
            for k in ('FL', 'FW'):
                for tag, sub in (('all', have), ('no_split', ns)):
                    v = [r[nm + '_info']['stability_range_mm'][k] for r in sub]
                    rec[f'{k}_{tag}'] = dict(median=float(np.nanmedian(v)) if v else None, max=float(np.nanmax(v)) if v else None,
                                             over=int(sum(x > STABILITY_TARGET_MM for x in v)), n=len(v),
                                             over_scenes=[r['sid'] for r, x in zip(sub, v) if x > STABILITY_TARGET_MM])
                    cells.append(_q(v) if v else '-')
            res['stability_split'][nm] = rec
            lines.append(f'| {nm} | {len(have)} | {len(sp)}' + (f' ({", ".join(sp)})' if sp else '') + ' | ' + ' | '.join(cells[:2]) + ' | ' + ' | '.join(cells[2:]) + ' | '
                         f'{rec["FL_all"]["over"]} / {rec["FL_no_split"]["over"]} | {rec["FW_all"]["over"]} / {rec["FW_no_split"]["over"]} |')
        tot = sum(v['n'] for v in res['stability_split'].values())
        nsp = sum(v['n_split'] for v in res['stability_split'].values())
        lines.append(f'\nSplit meshes: {nsp} of {tot} (' + '; '.join(f'{nm} {v["n_split"]}' for nm, v in res['stability_split'].items()) + ').')
        # meshes (split or not) with FL or FW over the acceptance, and the variants that flip the split state
        und = [(nm, r['sid'], k, r[nm + '_info']['stability_range_mm'][k], is_split(r, nm)) for nm in names for r in rows
               if 'stability_range_mm' in r.get(nm + '_info', {}) for k in ('FL', 'FW') if r[nm + '_info']['stability_range_mm'][k] > STABILITY_TARGET_MM]
        res['stability_undefinable'] = [dict(mesh=a, sid=b, size=c, range_mm=d, split=e) for a, b, c, d, e in und]
        lines.append('\nMeshes with FL or FW range > 0.3 mm over the variants: ' + ('; '.join(f'{a} {b} {c} {d:.2f}{" [split]" if e else ""}' for a, b, c, d, e in und) or 'none') + '.')
        flipped = [f'{nm} {r["sid"]}: split in {sum(r[nm + "_info"]["stability_split"])}/{len(variants)} variants, baseline {"split" if is_split(r, nm) else "not split"}'
                   for nm in names for r in rows if 'stability_split' in r.get(nm + '_info', {})
                   and 0 < sum(r[nm + '_info']['stability_split']) < len(variants)]
        res['stability_split_flips'] = flipped
        lines.append('Meshes whose split state changes across the variants: ' + ('; '.join(flipped) or 'none') + '.')
        # by second-toe method of the baseline, and the window-edge meshes (spec v2.4)
        lines.append('\n### FL, FW stability by second-toe method of the baseline measurement\n')
        lines.append('| second toe | meshes | FL over 0.3 mm | FW over 0.3 mm | FL or FW over 0.3 mm | FL range median / max | FW range median / max |')
        lines.append('|---|---|---|---|---|---|---|')
        res['stability_by_method'] = {}
        allm = [(nm, r) for nm in names for r in rows if 'stability_range_mm' in r.get(nm + '_info', {})]
        for how in ('profile', 'window', 'none'):
            sub = [(nm, r) for nm, r in allm if r[nm + '_info']['toe2_method'] == how]
            if not sub:
                continue
            fl = [r[nm + '_info']['stability_range_mm']['FL'] for nm, r in sub]
            fw = [r[nm + '_info']['stability_range_mm']['FW'] for nm, r in sub]
            over = [(nm, r['sid']) for (nm, r), a, b in zip(sub, fl, fw) if max(a, b) > STABILITY_TARGET_MM]
            res['stability_by_method'][how] = dict(n=len(sub), fl_over=int(sum(x > STABILITY_TARGET_MM for x in fl)), fw_over=int(sum(x > STABILITY_TARGET_MM for x in fw)),
                                                   either_over=len(over), either_over_meshes=[f'{a} {b}' for a, b in over],
                                                   fl_median=float(np.nanmedian(fl)), fl_max=float(np.nanmax(fl)), fw_median=float(np.nanmedian(fw)), fw_max=float(np.nanmax(fw)))
            lines.append(f'| {how} | {len(sub)} | {sum(x > STABILITY_TARGET_MM for x in fl)} | {sum(x > STABILITY_TARGET_MM for x in fw)} | {len(over)} | {_q(fl)} | {_q(fw)} |')
        edge = [(nm, r) for nm, r in allm if is_edge(r, nm)]
        res['stability_window_edge'] = [dict(mesh=nm, sid=r['sid'], FL=r[nm + '_info']['stability_range_mm']['FL'], FW=r[nm + '_info']['stability_range_mm']['FW'],
                                             variants_with_edge=int(sum(r[nm + '_info'].get('stability_edge', [])))) for nm, r in edge]
        lines.append('\ntoe2_window_edge meshes (frontmost window point within 0.5 mm of a window bound; sizes are reported, the stability is listed apart): ' + (
            '; '.join(f'{nm} {r["sid"]} FL {r[nm + "_info"]["stability_range_mm"]["FL"]:.2f} FW {r[nm + "_info"]["stability_range_mm"]["FW"]:.2f}' for nm, r in edge) or 'none') + '.')
        rest = [(nm, r) for nm, r in allm if not is_edge(r, nm) and not is_split(r, nm)]
        flo = sum(r[nm + '_info']['stability_range_mm']['FL'] > STABILITY_TARGET_MM for nm, r in rest)
        fwo = sum(r[nm + '_info']['stability_range_mm']['FW'] > STABILITY_TARGET_MM for nm, r in rest)
        res['stability_without_split_and_edge'] = dict(n=len(rest), fl_over=int(flo), fw_over=int(fwo))
        lines.append(f'Without split and window_edge meshes ({len(rest)} of {len(allm)}): FL over 0.3 mm in {flo}, FW over 0.3 mm in {fwo}.')
        lines.append('')
        # ---- definition constants (information only)
        lines.append(f'## Definition-constant sensitivity: range over {len(CONSTANT_SENSITIVITY)} variants (spec 8.7, information only), mm, median / max\n')
        lines.append('| mesh | ' + ' | '.join(KEYS) + ' |')
        lines.append('|---|' + '---|' * len(KEYS))
        for nm in names:
            have = [r[nm + '_info']['constant_range_mm'] for r in rows if 'constant_range_mm' in r.get(nm + '_info', {})]
            if have:
                lines.append(f'| {nm} | ' + ' | '.join(_q([h[k] for h in have]) for k in KEYS) + ' |')
                res['constants'][nm] = {k: [float(np.nanmedian([h[k] for h in have])), float(np.nanmax([h[k] for h in have]))] for k in KEYS}
        flips = []
        for nm in names:
            for r in rows:
                inf = r.get(nm + '_info', {})
                if 'constant_toe2_method' not in inf:
                    continue
                for prm, mth in zip(CONSTANT_SENSITIVITY, inf['constant_toe2_method']):
                    if any(c in prm for c in ('toe_valley', 'sky_dip', 'toe2_r', 'toe2_halfwidth')) and mth != inf['toe2_method']:
                        flips.append(f'{nm} {r["sid"]} {list(prm.items())[0][0]}={list(prm.items())[0][1]}: {inf["toe2_method"]} -> {mth}')
        res['constants']['toe2_flips'] = flips
        lines.append('\nSecond-toe method flipped by a toe_valley / sky_dip / toe2_r / toe2_halfwidth variant (these toes sit at the edge of what can be resolved): ' + (
            '; '.join(flips) if flips else 'none'))
        lines.append('')
        # ---- vertical shifts
        lines.append('## Vertical shift of the whole mesh by -20, -2, +2, +20 mm (spec 8.2)\n')
        lines.append('FL and FW must not move (acceptance <= 0.3 mm). BG, BH, IG, IG_GB, IH, TH, HPH, HW follow the scene floor; the transfer coefficient is d(size)/d(lift), '
                     'median over scenes from the +-2 mm pair (and the +-20 mm pair in brackets).\n')
        lines.append('| mesh | max FL, FW change over all shifts, mm | ' + ' | '.join(SLOPE_KEYS) + ' |')
        lines.append('|---|---|' + '---|' * len(SLOPE_KEYS))
        for nm in names:
            have = [r[nm + '_info']['zshift'] for r in rows if 'zshift' in r.get(nm + '_info', {})]
            if not have:
                continue
            mx = max(h['max_diff_FL_FW'] for h in have)
            sl = {k: (float(np.nanmedian([h['slope2'][k] for h in have])), float(np.nanmedian([h['slope20'][k] for h in have]))) for k in SLOPE_KEYS}
            res['zshift'][nm] = dict(max_diff_FL_FW=float(mx), slope2={k: v[0] for k, v in sl.items()}, slope20={k: v[1] for k, v in sl.items()})
            lines.append(f'| {nm} | {mx:.3f} | ' + ' | '.join(f'{sl[k][0]:+.2f} ({sl[k][1]:+.2f})' for k in SLOPE_KEYS) + ' |')
        lines.append('')
    gt_ok = [r for r in rows if r['GT'] is not None]
    pairs = []  # (method, sid, chamfer, {key: abs err})
    for meth in methods:
        sel = [r for r in gt_ok if meth in r and r[meth] is not None]
        if not sel:
            continue
        lines.append(f'\n## {meth}: error = method - GT (mm), {len(sel)} scenes\n')
        lines.append('| size | bias | MAE | RMSE | max abs |')
        lines.append('|---|---|---|---|---|')
        res['errors'][meth] = {}
        for k in KEYS:
            e = np.array([r[meth][k] - r['GT'][k] for r in sel])
            e = e[np.isfinite(e)]          # IG_GB can be NaN (empty section at 0.553 FL on a fit that sank into the floor)
            if not len(e):
                continue
            res['errors'][meth][k] = dict(bias=float(e.mean()), mae=float(np.abs(e).mean()), n=int(len(e)),
                                          rmse=float(np.sqrt((e ** 2).mean())), max_abs=float(np.abs(e).max()))
            lines.append(f'| {k} | {e.mean():+.2f} | {np.abs(e).mean():.2f} | {np.sqrt((e ** 2).mean()):.2f} | {np.abs(e).max():.2f} |'
                         + ('' if len(e) == len(sel) else f' (n={len(e)})'))
        bad_bg = [r['sid'] for r in sel if BG_GT_FAIL_FLAGS & set(r['GT_flags'])]
        if bad_bg:
            ok = [r for r in sel if r['sid'] not in bad_bg]
            e = np.array([r[meth]['BG'] - r['GT']['BG'] for r in ok])
            res['errors'][meth]['BG_valid_gt'] = dict(excluded=bad_bg, n=len(ok), bias=float(e.mean()), mae=float(np.abs(e).mean()),
                                                      rmse=float(np.sqrt((e ** 2).mean())), max_abs=float(np.abs(e).max()),
                                                      le_4=int((np.abs(e) <= 4.0).sum()))
            b = res['errors'][meth]['BG_valid_gt']
            lines.append(f'\nBG without the scenes whose GT BG is flagged ({", ".join(bad_bg)}; {b["n"]} scenes): bias {b["bias"]:+.2f}, '
                         f'MAE {b["mae"]:.2f}, RMSE {b["rmse"]:.2f}, max abs {b["max_abs"]:.2f}; BG<=4 mm: {b["le_4"]}/{b["n"]}')
        pr = _pass([(r['GT'], r[meth]) for r in sel])
        res['pass_rate'][meth] = pr
        lines.append(f'\nFL<=2 mm: {pr["FL_le_2"]}/{pr["n"]}; FW<=min(2 mm, 2%): {pr["FW_le_min2_2pct"]}/{pr["n"]}; both: {pr["FL_and_FW"]}/{pr["n"]}; BG<=4 mm: {pr["BG_le_4"]}/{pr["n"]}')
        # without the scenes whose GT scan or whose method mesh has a split second toe, and without the scenes whose GT is unstable
        for key, title, keep in (('pass_rate_nosplit', 'without split meshes (GT or fit)', lambda r, m=meth: not is_split(r, 'GT') and not is_split(r, m)),
                                 ('pass_rate_gt_stable', 'without unstable GT scans', lambda r: not gt_unstable(r))):
            sub = [r for r in sel if keep(r)]
            pr2 = _pass([(r['GT'], r[meth]) for r in sub])
            pr2['excluded'] = [r['sid'] for r in sel if not keep(r)]
            res.setdefault(key, {})[meth] = pr2
            lines.append(f'{title} ({pr2["n"]} scenes; left out: {", ".join(pr2["excluded"]) or "none"}): FL<=2 {pr2["FL_le_2"]}, FW {pr2["FW_le_min2_2pct"]}, both {pr2["FL_and_FW"]}, BG<=4 {pr2["BG_le_4"]}')
        ch, un = [r[meth + '_chamfer_icp'] for r in sel], [r[meth + '_chamfer'] for r in sel]
        res.setdefault('chamfer', {})[meth] = dict(
            p2p_icp=float(np.mean([c['mean'] for c in ch])), p2p_plain=float(np.mean([c['mean'] for c in un])),
            p2s_icp=float(np.mean([c['p2s']['mean'] for c in ch])), p2s_plain=float(np.mean([c['p2s']['mean'] for c in un])))
        c = res['chamfer'][meth]
        lines.append(f'Chamfer mean point-to-point: ICP-aligned {c["p2p_icp"]:.2f} mm, unaligned {c["p2p_plain"]:.2f} mm; '
                     f'point-to-surface: ICP-aligned {c["p2s_icp"]:.2f} mm, unaligned {c["p2s_plain"]:.2f} mm')
        for r in sel:
            pairs.append((meth, r['sid'], r[meth + '_chamfer_icp']['mean'], {k: abs(r[meth][k] - r['GT'][k]) for k in RANK_KEYS},
                          r[meth + '_chamfer_icp']['p2s']['mean']))
    # ---- floor-referenced sizes relative to the mesh's own plantar contact (second convention)
    res['contact'] = {}
    if all(r.get('GT_info', {}).get('sizes_contact') for r in gt_ok):
        lines.append('\n## Floor-referenced sizes: scene floor (z = 0) against the mesh\'s own plantar contact\n')
        zc = {nm: np.array([r[nm + '_info']['floor_offset'] for r in gt_ok if 'floor_offset' in r.get(nm + '_info', {})]) for nm in names}   # a fit whose measurement failed has no floor_offset
        lines.append('Contact height z_c above the scene floor (mm), min / median / max: ' + '; '.join(
            f'{nm} {v.min():+.2f} / {np.median(v):+.2f} / {v.max():+.2f}' for nm, v in zc.items() if len(v)) + '.\n')
        lines.append('Error = method - GT (mm), bias / MAE, with the sizes counted from the scene floor and from each mesh\'s own contact height '
                     '(both the method and the GT scan shifted to z_c = 0). FL and FW are not affected by a vertical shift.\n')
        lines.append('| method | ' + ' | '.join(f'{k} floor | {k} contact' for k in FLOOR_KEYS) + ' |')
        lines.append('|---|' + '---|---|' * len(FLOOR_KEYS))
        for meth in methods:
            sel = [r for r in gt_ok if meth in r and r[meth] is not None and r.get(meth + '_info', {}).get('sizes_contact')]
            if not sel:
                continue
            res['contact'][meth] = {}
            cells = []
            for k in FLOOR_KEYS:
                e_f = np.array([r[meth][k] - r['GT'][k] for r in sel], float)
                e_c = np.array([r[meth + '_info']['sizes_contact'][k] - r['GT_info']['sizes_contact'][k] for r in sel], float)
                rec = {}
                for tag, e in (('floor', e_f), ('contact', e_c)):
                    e = e[np.isfinite(e)]
                    rec[tag] = dict(bias=float(e.mean()), mae=float(np.abs(e).mean()), max_abs=float(np.abs(e).max()), n=int(len(e))) if len(e) else None
                res['contact'][meth][k] = rec
                cells += [f"{rec[t]['bias']:+.1f} / {rec[t]['mae']:.1f}" if rec[t] else '-' for t in ('floor', 'contact')]
            lines.append(f'| {meth} | ' + ' | '.join(cells) + ' |')
            bg_f = sum(abs(r[meth]['BG'] - r['GT']['BG']) <= 4.0 for r in sel)
            bg_c = sum(abs(r[meth + '_info']['sizes_contact']['BG'] - r['GT_info']['sizes_contact']['BG']) <= 4.0 for r in sel)
            res['contact'][meth]['BG_le_4'] = dict(floor=int(bg_f), contact=int(bg_c), n=len(sel))
        lines.append('\nBG <= 4 mm (floor / contact): ' + '; '.join(f'{m} {v["BG_le_4"]["floor"]} / {v["BG_le_4"]["contact"]} of {v["BG_le_4"]["n"]}' for m, v in res['contact'].items()) + '.')
        lines.append('The GT scan of every scene is shifted by its own z_c as well, so the contact columns compare shapes counted from each sole; '
                     'the floor columns are what a scene-aligned fit is judged by.')
    unstable = [r['sid'] for r in rows if r['GT'] is not None and gt_unstable(r)]
    res['gt_unstable_scenes'] = unstable
    if 'stability_range_mm' in rows[0].get('GT_info', {}):
        lines.append('\nGT scans counted as unstable (FL or FW range > 0.3 mm over the variants, or a split second toe): ' + (', '.join(unstable) or 'none')
                     + '. Used for the "without unstable GT" pass rates and rank correlations, and drawn as hollow markers in the figure.')
    if len(pairs) >= 5:
        for tag, idx, title in (('p2p', 2, 'point-to-point Chamfer (ICP-aligned mean, has a sampling floor)'),
                                ('p2s', 4, 'point-to-surface distance (ICP-aligned mean, no sampling floor)')):
            for excl in ((False, True) if unstable else (False,)):
                lines.append(f'\n## {title} vs absolute size error: Spearman rank correlation' + (' (without the unstable GT scans)' if excl else '') + '\n')
                lines.append('| scope | ' + ' | '.join(RANK_KEYS) + ' |')
                lines.append('|---|' + '---|' * len(RANK_KEYS))
                pp = [p for p in pairs if not (excl and p[1] in unstable)]
                scopes = [('all methods pooled', pp)] + [(m, [p for p in pp if p[0] == m]) for m in methods]
                for nm, sub in scopes:
                    if len(sub) < 5:
                        continue
                    c = np.array([p[idx] for p in sub])
                    cells = []
                    for k in RANK_KEYS:
                        rho, pv = spearmanr(c, [p[3][k] for p in sub])
                        key = nm + (' [p2s]' if tag == 'p2s' else '') + (' [no unstable GT]' if excl else '')
                        res['rank_corr'].setdefault(key, {})[k] = [float(rho), float(pv)]
                        cells.append(f'{rho:+.2f} (p={pv:.2f})')
                    lines.append(f'| {nm} (n={len(sub)}) | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n', res, pairs


def make_figure(pairs, path, unstable=(), note=None):
    """Chamfer against |size error|; scenes whose GT scan is unstable (FL or FW moves > 0.3 mm with the search parameters, or a split second toe) are hollow."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    methods = sorted({p[0] for p in pairs})
    colors = {m: f'C{i}' for i, m in enumerate(methods)}
    for row, (idx, label) in enumerate(((2, 'point-to-point Chamfer mean after ICP (mm)'),
                                        (4, 'point-to-surface mean after ICP (mm)'))):
        for ax, k in zip(axes[row], ['FL', 'FW', 'BG']):
            for m in methods:
                sub = [p for p in pairs if p[0] == m]
                st = [p for p in sub if p[1] not in unstable]
                un = [p for p in sub if p[1] in unstable]
                ax.scatter([p[idx] for p in st], [p[3][k] for p in st], s=26, color=colors[m], label=m if row == 0 and k == 'FL' else None)
                ax.scatter([p[idx] for p in un], [p[3][k] for p in un], s=40, facecolors='none', edgecolors=colors[m], linewidths=1.4)
            ax.set_xlabel(label)
            ax.set_ylabel(f'|{k} error| (mm)')
            ax.set_title(k + (' (not evidence)' if k == 'BG' else ''), fontsize=10)
            ax.grid(alpha=0.3)
    many = len(methods) > 6                   # many colours (C2 variants): legend under the panels so that no point is covered
    if many:
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, 0.035))
    else:
        axes[0][0].legend(fontsize=8)
    lines = []
    if unstable:
        lines.append('hollow markers: scenes whose GT scan is unstable under the definition (' + ', '.join(sorted(unstable)) + ')')
    if note:
        lines.append(note)
    if lines:
        fig.text(0.5, 0.005, '\n'.join(lines), ha='center', va='bottom', fontsize=8)
    fig.tight_layout(rect=(0, 0.11 if many else (0.04 if len(lines) > 1 else 0.02), 1, 1))
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--methods', nargs='*', default=DEFAULT_METHODS)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--skip-stability', action='store_true')
    ap.add_argument('--summary-only', action='store_true', help='re-summarise <out>/results_c3.json without recomputing')
    ap.add_argument('--n-points', type=int, default=40000, help='Chamfer samples per side (plan: >= 40000)')
    ap.add_argument('--floor-zones', type=float, nargs=2, default=None, metavar=('U_LO', 'U_HI'),
                    help='turn the zone rule of the girth floor projection on (spec draft v2.2; off by default) and add its boundary variants')
    a = ap.parse_args()
    if a.floor_zones:
        OVERRIDE['floor_zones'] = tuple(a.floor_zones)
        VARIANTS.extend(v for v in FLOOR_ZONE_VARIANTS)
    os.makedirs(a.out, exist_ok=True)
    if a.summary_only:
        old = json.load(open(os.path.join(a.out, 'results_c3.json')))
        rows = old['rows']
        OVERRIDE.update(old.get('override', {}))
        VARIANTS[:] = old.get('variants', VARIANTS)
    else:
        sids = sorted(os.listdir(gt_root(a.data)))
        jobs = [(a.data, s, a.methods, not a.skip_stability, a.n_points) for s in sids]
        if a.workers > 1:
            with Pool(a.workers) as pool:
                rows = pool.map(process_scene, jobs)
        else:
            rows = [process_scene(j) for j in jobs]
    text, res, pairs = summarize(rows, a.methods, VARIANTS, OVERRIDE)
    json.dump(dict(rows=rows, summary=res, variants=VARIANTS, override={k: list(v) if isinstance(v, tuple) else v for k, v in OVERRIDE.items()}), open(os.path.join(a.out, 'results_c3.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'results_c3.md'), 'w').write(text)
    if pairs:
        note = None
        if res.get('pass_rate') and res.get('pass_rate_gt_stable'):
            ms = list(res['pass_rate'])
            note = ('FL and FW both within 2 mm (FW: min(2 mm, 2%)): all scenes ' + ', '.join(f"{m} {res['pass_rate'][m]['FL_and_FW']}/{res['pass_rate'][m]['n']}" for m in ms)
                    + ('; without the hollow scenes ' + ', '.join(f"{m} {res['pass_rate_gt_stable'][m]['FL_and_FW']}/{res['pass_rate_gt_stable'][m]['n']}" for m in ms)
                       if res.get('gt_unstable_scenes') else '; no GT scan is unstable (no hollow markers)'))
        make_figure(pairs, os.path.join(a.out, 'fig_chamfer_vs_size.png'), res.get('gt_unstable_scenes', ()), note)
    print(text)


if __name__ == '__main__':
    main()
