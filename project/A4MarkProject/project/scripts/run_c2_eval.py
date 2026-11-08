"""C2 formal evaluation (cloud): the meshes of the local reproduction run (FOCUS-O prediction + fitting, FOUND fitting stage) on the
14 Foot3D Multiview scenes, measured with the same code and protocol as C3 (spec v2.4, both floor conventions, Chamfer with 40,000
samples per side, no sole faces, z <= 100 mm, sampling noise floor) and compared with the authors' published fits (``paper_fits``).

    python scripts/run_c2_eval.py --data <FootTriRecon-data checkout> --meshes <folder with focus_o_all/, focus_o_three/, ...> \
        --c3 <results_c3.json of the spec-v2.4 run> --runs <runs.jsonl> [<runs_rot1.jsonl>] --out <folder> [--workers 4]

The GT scans and the four published methods are taken from the C3 result (same code, same spec version), so only the C2 meshes are
measured here. Writes ``results_c2.json``, ``results_c2.md`` (the C2-specific tables), ``results_c2_sizes.md`` (the complete C3-style
summary with the C2 variants as extra methods) and ``fig_chamfer_vs_size_c2.png``.

Variants (names used in the tables):
  FOCUS_O_all      FOCUS-O prediction (input turned clockwise by 90 degrees) + official fitting, all views (official code drops masks < 2 %)
  FOCUS_O_3v       the same, the 3 cameras of maximal angular separation
  FOCUS_O_3v_rot1  the same 3 views, input turned counter-clockwise by 90 degrees (sensitivity check)
  FOUND_fit_all    FOUND fitting stage only (the dataset's ``norm_found`` normals and keypoints), all views
  FOUND_fit_3v     the same, 3-view subset
  FOCUS_O_3v_multistart  the same 3 views as FOCUS_O_3v; metric-prior multi-start (ground plane, visual-hull footprint, yaw both ways, scale from the hull;
                   official optimiser unchanged), the start chosen by the TOC reprojection residual, no ground truth used (local run, folder ``multistart_selected``)
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_c3_eval as c3  # noqa: E402
from measurement.chamfer import chamfer, evaluation_faces  # noqa: E402
from measurement.evaluation import KEYS  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

C2 = {'FOCUS_O_all': ('focus_o_all', 'FOCUS_O'),
      'FOCUS_O_3v': ('focus_o_three', 'FOCUS_O'),
      'FOCUS_O_3v_rot1': ('focus_o_three_rot1', 'FOCUS_O'),
      'FOUND_fit_all': ('found_all', 'FOUND'),
      'FOUND_fit_3v': ('found_three', 'FOUND'),
      'FOCUS_O_3v_multistart': ('multistart_selected', 'FOCUS_O')}
PUBLISHED = ['FOUND', 'FOCUS_O', 'FOCUS_SFM', 'COLMAP']
PAPER_TABLE1 = {'FOCUS_O': 2.1, 'FOCUS_SFM': 2.0, 'FOUND': 2.6}     # mean Chamfer, mm, FOCUS paper Table 1 (as quoted in literature/notes/08)
CHAMFER_MATCH_MM = 0.3                                              # plan C2: mean Chamfer of the reproduction within 0.3 mm of the reference
FAIL_MARGIN_MM = 2.0                                                # a fit is called failed when it is worse than the same scene's all-view fit by more than this
NORMAL_PAIR_MAX_MM = 10.0
SIZE_KEYS = ('FL', 'FW', 'BG', 'IG', 'IH')


def unpack(zip_dir, out_dir):
    """Extract meshes_<variant>.zip files of a folder (private data repo layout) into out_dir; folders that already exist are kept."""
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(zip_dir)):
        if name.startswith('meshes_') and name.endswith('.zip') and not os.path.isdir(os.path.join(out_dir, name[7:-4])):
            zipfile.ZipFile(os.path.join(zip_dir, name)).extractall(out_dir)


def oriented_samples(V, F, n, rng, z_cut=100.0):
    """Area-uniform samples of the evaluation faces (z <= 100 mm, no sole) with their face normals, oriented away from the centre of the
    samples (the FIND meshes and the scans do not share one winding convention)."""
    Fe = evaluation_faces(V, F, z_cut)
    tri = V[Fe]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    idx = rng.choice(len(Fe), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    t = tri[idx]
    p = t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0])
    nrm = cr[idx] / np.maximum(np.linalg.norm(cr[idx], axis=1, keepdims=True), 1e-12)
    if np.mean(((p - p.mean(0)) * nrm).sum(1)) < 0:
        nrm = -nrm
    return p, nrm


def normal_error(Vf, Ff, Vg, Fg, n=40000, seed=0):
    """Angle between the face normal at a sample of the fit and the face normal at the nearest sample of the scan (denser sampling, pairs
    closer than 10 mm; the fit is not aligned). Returns the mean / median / 90th percentile angle (degrees), the share above 30 degrees and
    the share of fit samples that found a partner."""
    rng = np.random.default_rng(seed)
    pa, na = oriented_samples(Vf, Ff, n, rng)
    pb, nb = oriented_samples(Vg, Fg, 4 * n, rng)
    d, j = cKDTree(pb).query(pa)
    ok = d <= NORMAL_PAIR_MAX_MM
    if not ok.any():                                                        # a fit that lies nowhere near the scan has no pairs
        return dict(mean=float('nan'), median=float('nan'), p90=float('nan'), over30=float('nan'), paired=0.0)
    ang = np.degrees(np.arccos(np.clip((na[ok] * nb[j[ok]]).sum(1), -1.0, 1.0)))
    return dict(mean=float(ang.mean()), median=float(np.median(ang)), p90=float(np.percentile(ang, 90)), over30=float((ang > 30).mean()),
                paired=float(ok.mean()))


def load_mm(path):
    V, F = load_obj(path)
    return V * 1000.0, F


def process_c2_scene(args):
    data, mesh_dir, sid, side, do_stability, n_points, variants = args
    Vg, Fg = load_mm(f'{gt_root(data)}/{sid}/mesh.obj')
    pub = {m: load_mm(f'{data}/paper_fits/{m}/{sid}/mesh.obj') for m in PUBLISHED if os.path.exists(f'{data}/paper_fits/{m}/{sid}/mesh.obj')}
    out = dict(sid=sid, coarse_edge_median_mm={}, normal={}, vs_authors={})
    for m, (V, F) in pub.items():
        out['normal'][m] = normal_error(V, F, Vg, Fg, n_points)
    for name, (folder, authors) in C2.items():
        if name not in variants:
            continue
        path = f'{mesh_dir}/{folder}/{sid}/mesh.obj'
        if not os.path.exists(path):
            continue
        V, F = load_mm(path)
        rec = c3.process_mesh(V, F, side, do_stability)
        out[name] = rec['sizes']
        out[name + '_info'] = {k: v for k, v in rec.items() if k != 'sizes'}
        out[name + '_flags'] = rec.get('flags', [])
        e = np.concatenate([np.linalg.norm(V[F[:, i]] - V[F[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])
        out['coarse_edge_median_mm'][name] = float(np.median(e))
        out[name + '_chamfer'] = chamfer(V, F, Vg, Fg, n=n_points, align=False)
        out[name + '_chamfer_icp'] = chamfer(V, F, Vg, Fg, n=n_points, align=True)
        out['normal'][name] = normal_error(V, F, Vg, Fg, n_points)
        if authors in pub:
            out['vs_authors'][name] = chamfer(V, F, pub[authors][0], pub[authors][1], n=n_points, align=False)
    return out


def read_runs(paths):
    """runs.jsonl records -> {(case, method, subset, rot): record}; later files and later lines win."""
    runs = {}
    for p in paths:
        if os.path.exists(p):
            for line in open(p, encoding='utf-8'):
                if line.strip():
                    r = json.loads(line)
                    if 'starts' in r:           # multistart_runs.jsonl: one line per case, one record per start; the selected start is the fit
                        sel = r['starts'][r['selected']]
                        r = dict(case=r['case'], method='focus_o_multistart', subset=r['subset'], rot=3, n_views=sel.get('n_views'),
                                 views=sel.get('views'), seconds=float(sum(x['seconds'] for x in r['starts'].values())),
                                 selected=r['selected'], toc_residual_px=sel.get('toc_residual_px'),
                                 official_toc_residual_px=r['starts']['official']['toc_residual_px'])
                    runs[(r['case'], r['method'], r['subset'], r.get('rot'))] = r
    return runs


def run_for(runs, name, sid):
    method, subset, rot = {'FOCUS_O_all': ('focus_o', 'all', 3), 'FOCUS_O_3v': ('focus_o', 'three', 3), 'FOCUS_O_3v_rot1': ('focus_o', 'three', 1),
                           'FOUND_fit_all': ('found', 'all', 3), 'FOUND_fit_3v': ('found', 'three', 3),
                           'FOCUS_O_3v_multistart': ('focus_o_multistart', 'three', 3)}[name]
    return runs.get((sid, method, subset, rot))


def mean_of(vals):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    return float(vals.mean()) if len(vals) else float('nan')


def proxy_section(path, rows):
    """Sensitivity to the 3-view selection rule: the local thread's proxy numbers (vertex-to-nearest-scan-vertex distance, z in 0-100 mm; not the
    formal Chamfer, the meshes of the other rules are not in the data repository)."""
    d = json.load(open(path, encoding='utf-8'))
    cases = d['cases']
    names = ['ours'] + list(d['rules'])
    cols = {'ours': np.array(d['ours'], float)}
    cols.update({k: np.array(v, float) for k, v in d['rules'].items()})
    out = ['', '## 8. Sensitivity to the 3-view selection rule (proxy numbers of the local run, not the formal Chamfer)', '',
           'Mean over the vertices of the fit of the distance to the nearest scan vertex (fit z in 0-100 mm), official start, mm. `ours` is the rule used in this report '
           '(largest minimum pairwise angle); `cov` keeps only cameras whose predicted mask covers >= 3 %; `foundY` is the FOUND rule (uniform along the camera Y axis); `az0` / `az60` are '
           'azimuth-uniform triples starting at 0 / 60 degrees; `rand0`-`rand3` are random triples (minimum angle >= 30 degrees) over the cameras with a mask. '
           'The default rule was fixed beforehand and is not changed by these numbers.', '',
           '| scene | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for i, sid in enumerate(cases):
        out.append(f'| {sid} | ' + ' | '.join(f'{cols[k][i]:.1f}' for k in names) + ' |')
    out.append('| mean | ' + ' | '.join(f'{cols[k].mean():.2f}' for k in names) + ' |')
    out.append('| scenes below 6 mm | ' + ' | '.join(str(int((cols[k] < 6.0).sum())) for k in names) + ' |')
    return out


def c2_tables(rows, runs, res, proxy=None):
    """The C2-specific tables (Markdown lines) and their numbers."""
    names = list(C2)
    out, num = [], {}
    sids = [r['sid'] for r in rows]
    floor = [r['GT_chamfer_floor'] for r in rows]
    out += ['## 1. Runs used', '',
            '| variant | fits | views used: min / median / max | fits with fewer than 3 views (3-view variants) | seconds per fit: median / max |', '|---|---|---|---|---|']
    num['runs'] = {}
    for nm in names:
        rec = [run_for(runs, nm, s) for s in sids]
        have = [(s, r) for s, r in zip(sids, rec) if r]
        nv = [r['n_views'] for _, r in have if r.get('n_views')]
        short = [s for s, r in have if r.get('n_views') and nm.endswith(('3v', '3v_rot1')) and r['n_views'] < 3]
        secs = [r['seconds'] for _, r in have]
        num['runs'][nm] = dict(n=len(have), views=nv, short=short)
        out.append(f"| {nm} | {len(have)} | " + (f'{min(nv)} / {int(np.median(nv))} / {max(nv)}' if nv else 'not recorded (FOUND keeps all given views)')
                   + f" | {', '.join(short) or '-'} | {np.median(secs):.0f} / {max(secs):.0f} |")
    # ---- Chamfer
    out += ['', '## 2. Chamfer against the scan (mean over 14 scenes, mm; 40,000 samples per side, z <= 100 mm, no sole faces)', '',
            f'Sampling noise floor of the point-to-point metric (a scan against an independent resample of itself): {np.mean([f["mean"] for f in floor]):.2f} mm '
            f'(max {np.max([f["mean"] for f in floor]):.2f}); the point-to-surface distance has no floor ({np.mean([f["p2s"]["mean"] for f in floor]):.3f} mm). '
            'Fits live in the dataset frame, so the unaligned columns are the evaluation; ICP (rigid, no scale) is shown to separate pose from shape.', '',
            '| fit | p2p mean | p2p median | p2p RMSE | p2p mean after ICP | p2s mean | p2s median | p2s RMSE | p2s mean after ICP | paper Table 1 | difference to the paper |',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    num['chamfer'] = {}
    for nm in PUBLISHED + names:
        sel = [r for r in rows if r.get(nm + '_chamfer')]
        if not sel:
            continue
        c = [r[nm + '_chamfer'] for r in sel]
        ci = [r[nm + '_chamfer_icp'] for r in sel]
        d = dict(p2p_mean=mean_of([x['mean'] for x in c]), p2p_median=mean_of([x['median'] for x in c]), p2p_rmse=mean_of([x['rmse'] for x in c]),
                 p2p_icp=mean_of([x['mean'] for x in ci]), p2s_mean=mean_of([x['p2s']['mean'] for x in c]), p2s_median=mean_of([x['p2s']['median'] for x in c]),
                 p2s_rmse=mean_of([x['p2s']['rmse'] for x in c]), p2s_icp=mean_of([x['p2s']['mean'] for x in ci]), n=len(sel))
        ref = PAPER_TABLE1.get(nm if nm in PUBLISHED else C2.get(nm, (None, None))[1]) if (nm in PUBLISHED or nm.endswith('_all')) else None   # the paper uses all views
        d['paper'] = ref
        num['chamfer'][nm] = d
        out.append(f"| {nm}{' (authors)' if nm in PUBLISHED else ''} | {d['p2p_mean']:.2f} | {d['p2p_median']:.2f} | {d['p2p_rmse']:.2f} | {d['p2p_icp']:.2f} | {d['p2s_mean']:.2f} | "
                   f"{d['p2s_median']:.2f} | {d['p2s_rmse']:.2f} | {d['p2s_icp']:.2f} | {'' if ref is None else format(ref, '.1f')} | "
                   f"{'' if ref is None else format(d['p2p_mean'] - ref, '+.2f')} |")
    # reproduction criterion
    out += ['', f'Plan criterion (C2): mean Chamfer of the reproduction within {CHAMFER_MATCH_MM} mm of the authors\' fit and of the paper table. Only the all-view variants are compared '
            '(the authors\' fits and the paper use all views; a 3-view fit is a different experiment and has no reference).', '',
            '| reproduction | reference | reference value (our protocol) | reproduction | difference | within 0.3 mm | paper Table 1 | difference to the paper | within 0.3 mm |', '|---|---|---|---|---|---|---|---|---|']
    num['criterion'] = {}
    for nm in names:
        ref = C2[nm][1]
        if not nm.endswith('_all') or nm not in num['chamfer'] or ref not in num['chamfer']:
            continue
        a, b = num['chamfer'][nm]['p2p_mean'], num['chamfer'][ref]['p2p_mean']
        pap = PAPER_TABLE1.get(ref)
        num['criterion'][nm] = dict(vs_authors=a - b, vs_paper=None if pap is None else a - pap)
        out.append(f"| {nm} | authors {ref} | {b:.2f} | {a:.2f} | {a - b:+.2f} | {'yes' if abs(a - b) <= CHAMFER_MATCH_MM else '**no**'} | "
                   f"{'' if pap is None else format(pap, '.1f')} | {'' if pap is None else format(a - pap, '+.2f')} | "
                   f"{'' if pap is None else ('yes' if abs(a - pap) <= CHAMFER_MATCH_MM else '**no**')} |")
    # ---- per scene
    show = ['FOCUS_O', 'FOCUS_O_all', 'FOCUS_O_3v', 'FOCUS_O_3v_multistart', 'FOCUS_O_3v_rot1', 'FOUND', 'FOUND_fit_all', 'FOUND_fit_3v']
    out += ['', '## 3. Chamfer per scene: point-to-surface mean, unaligned (mm)', '', '| scene | ' + ' | '.join(show) + ' |', '|---|' + '---|' * len(show)]
    for r in rows:
        out.append(f"| {r['sid']} | " + ' | '.join(f"{r[n + '_chamfer']['p2s']['mean']:.1f}" if r.get(n + '_chamfer') else '-' for n in show) + ' |')
    out.append('| mean | ' + ' | '.join(f"{num['chamfer'][n]['p2s_mean']:.2f}" if n in num['chamfer'] else '-' for n in show) + ' |')
    # ---- failures of the 3-view FOCUS-O
    out += ['', '## 4. Registration failures of FOCUS-O with 3 views', '',
            'View rule fixed beforehand: the 3 cameras with the largest minimum pairwise angle. "Official start" is the official FOCUS-O initialisation; "metric-prior multi-start" '
            'uses only the masks, the cameras and "the foot stands on the ground" (no ground truth), starts the unchanged official optimiser from each prior start and keeps the one with the '
            'smallest TOC reprojection residual. '
            f'A fit is called failed when its point-to-surface Chamfer is more than {FAIL_MARGIN_MM:.0f} mm above the all-view fit of the same scene '
            '(FOUND\'s own run-to-run noise is about 1 mm of the largest vertex displacement). Views are the cameras kept by the official code '
            '(masks covering < 2 % of the image are dropped).', '',
            '| scene | all-view p2s | official start p2s | multi-start p2s | rot 1 p2s | views used (official / multi-start / rot 1) | official failed | multi-start failed | rot 1 failed | TOC residual px official / selected | FL error official / multi-start / all mm | FW error official / multi-start / all mm |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|']
    num['failures'] = {'rot3': [], 'rot1': [], 'multistart': []}
    for r in rows:
        if not (r.get('FOCUS_O_3v_chamfer') and r.get('FOCUS_O_all_chamfer')):
            continue
        a = r['FOCUS_O_all_chamfer']['p2s']['mean']
        b = r['FOCUS_O_3v_chamfer']['p2s']['mean']
        c = r['FOCUS_O_3v_rot1_chamfer']['p2s']['mean'] if r.get('FOCUS_O_3v_rot1_chamfer') else None
        m = r['FOCUS_O_3v_multistart_chamfer']['p2s']['mean'] if r.get('FOCUS_O_3v_multistart_chamfer') else None
        f3, f1, fm = b - a > FAIL_MARGIN_MM, c is not None and c - a > FAIL_MARGIN_MM, m is not None and m - a > FAIL_MARGIN_MM
        for key, flag in (('rot3', f3), ('rot1', f1), ('multistart', fm)):
            if flag:
                num['failures'][key].append(r['sid'])
        v3, v1, vm = run_for(runs, 'FOCUS_O_3v', r['sid']), run_for(runs, 'FOCUS_O_3v_rot1', r['sid']), run_for(runs, 'FOCUS_O_3v_multistart', r['sid'])
        gt = r['GT']

        def err(nm, k):
            return format(r[nm][k] - gt[k], '+.1f') if r.get(nm) else 'n/a'      # n/a: the footprint of the fit is implausible, no size defined

        def fmt(x):
            return '-' if x is None else format(x, '.1f')
        toc = f"{fmt(vm.get('official_toc_residual_px')) if vm else '-'} / {fmt(vm.get('toc_residual_px')) if vm else '-'}"
        out.append(f"| {r['sid']} | {a:.1f} | {b:.1f} | {fmt(m)} | {fmt(c)} | {v3['n_views'] if v3 else '-'} / {vm['n_views'] if vm else '-'} / {v1['n_views'] if v1 else '-'} | "
                   f"{'**yes**' if f3 else 'no'} | {'**yes**' if fm else 'no'} | {'**yes**' if f1 else 'no'} | {toc} | "
                   f"{err('FOCUS_O_3v', 'FL')} / {err('FOCUS_O_3v_multistart', 'FL')} / {err('FOCUS_O_all', 'FL')} | "
                   f"{err('FOCUS_O_3v', 'FW')} / {err('FOCUS_O_3v_multistart', 'FW')} / {err('FOCUS_O_all', 'FW')} |")
    n = len([r for r in rows if r.get('FOCUS_O_3v_chamfer')])
    out += ['', f"Failed with 3 views and the official start: {len(num['failures']['rot3'])} of {n} ({', '.join(num['failures']['rot3']) or '-'}); "
            f"with the metric-prior multi-start: {len(num['failures']['multistart'])} of {n} ({', '.join(num['failures']['multistart']) or '-'}); "
            f"official start with the input turned the other way (rot 1): {len(num['failures']['rot1'])} of {n} ({', '.join(num['failures']['rot1']) or '-'}).",
            'Failed fits are kept in every table of this report (they are the result), and listed here so that they can be read apart.']
    # FOUND 3v vs all
    fd = [r['FOUND_fit_3v_chamfer']['p2s']['mean'] - r['FOUND_fit_all_chamfer']['p2s']['mean'] for r in rows if r.get('FOUND_fit_3v_chamfer') and r.get('FOUND_fit_all_chamfer')]
    if fd:
        out.append(f"FOUND fitting stage, 3 views minus all views (p2s, per scene): median {np.median(fd):+.2f} mm, range {min(fd):+.2f} to {max(fd):+.2f} mm.")
        num['found_3v_minus_all'] = dict(median=float(np.median(fd)), min=float(min(fd)), max=float(max(fd)))
    # ---- reproduction against the authors' fits
    out += ['', '## 5. Reproduction against the authors\' published fits (same scenes)', '',
            'Chamfer between our fit and the authors\' fit of the same method (p2p unaligned / p2s unaligned, mm: median and max over scenes), and the size '
            'differences (ours - authors\', mm; mean absolute / max absolute). FOUND is not deterministic on the GPU (about 1 mm between two runs of one setting).', '',
            '| variant | vs | Chamfer p2p median / max | Chamfer p2s median / max | ' + ' | '.join(f'|d{k}| mean / max' for k in SIZE_KEYS) + ' |', '|---|---|---|---|' + '---|' * len(SIZE_KEYS)]
    num['repro'] = {}
    for nm in names:
        ref = C2[nm][1]
        sel = [r for r in rows if r.get('vs_authors', {}).get(nm) and r.get(nm) and r.get(ref)]
        if not sel:
            continue
        p2p = [r['vs_authors'][nm]['mean'] for r in sel]
        p2s = [r['vs_authors'][nm]['p2s']['mean'] for r in sel]
        d = {k: np.array([r[nm][k] - r[ref][k] for r in sel], float) for k in SIZE_KEYS}
        num['repro'][nm] = dict(p2p_median=float(np.median(p2p)), p2p_max=float(max(p2p)), p2s_median=float(np.median(p2s)), p2s_max=float(max(p2s)),
                                sizes={k: dict(mean_abs=float(np.nanmean(np.abs(v))), max_abs=float(np.nanmax(np.abs(v)))) for k, v in d.items()})
        out.append(f"| {nm} | {ref} | {np.median(p2p):.2f} / {max(p2p):.2f} | {np.median(p2s):.2f} / {max(p2s):.2f} | "
                   + ' | '.join(f'{np.nanmean(np.abs(d[k])):.2f} / {np.nanmax(np.abs(d[k])):.2f}' for k in SIZE_KEYS) + ' |')
    # ---- sizes: compact view (the complete tables are in results_c2_sizes.md)
    out += ['', '## 6. Size errors in short (spec v2.4; error = fit - scan, mm; complete tables in results_c2_sizes.md)', '',
            'FL and FW do not depend on the floor convention. BG, IG, IH are shown counted from the scene floor (z = 0) and from each mesh\'s own plantar contact. '
            'Pass: FL <= 2 mm and FW <= min(2 mm, 2 %); "stable GT" leaves out the scans whose FL or FW moves by more than 0.3 mm with the search parameters or whose second toe is split.', '',
            '| fit | unmeasurable fits | FL bias / MAE / max (measurable fits) | FW bias / MAE / max | FL and FW pass: all / stable GT (unmeasurable fits count as failed) | BG <= 4 mm: floor / contact | IG MAE floor / contact | IH MAE floor / contact |', '|---|---|---|---|---|---|---|---|']
    num['sizes'] = {}
    for nm in PUBLISHED + names:
        e = res['errors'].get(nm)
        if not e:
            continue
        pr, ps = res['pass_rate'][nm], res['pass_rate_gt_stable'][nm]
        ct = res['contact'].get(nm, {})
        num['sizes'][nm] = dict(FL=e['FL'], FW=e['FW'], pass_all=[pr['FL_and_FW'], pr['n']], pass_stable=[ps['FL_and_FW'], ps['n']],
                                BG_le_4=ct.get('BG_le_4'))
        bgc = ct.get('BG_le_4')

        def cm(k):
            r_ = ct.get(k)
            return f"{r_['floor']['mae']:.1f} / {r_['contact']['mae']:.1f}" if r_ and r_['floor'] and r_['contact'] else '-'
        n_all, n_stable = len(rows), sum(1 for r in rows if not c3.gt_unstable(r))
        n_unmeasured = sum(1 for r in rows if r.get(nm) is None)
        out.append(f"| {nm}{' (authors)' if nm in PUBLISHED else ''} | {n_unmeasured or '-'} | {e['FL']['bias']:+.1f} / {e['FL']['mae']:.1f} / {e['FL']['max_abs']:.1f} | "
                   f"{e['FW']['bias']:+.1f} / {e['FW']['mae']:.1f} / {e['FW']['max_abs']:.1f} | {pr['FL_and_FW']}/{n_all} / {ps['FL_and_FW']}/{n_stable} | "
                   f"{'-' if not bgc else str(bgc['floor']) + ' / ' + str(bgc['contact']) + ' of ' + str(bgc['n'])} | {cm('IG')} | {cm('IH')} |")
    # ---- normals
    out += ['', '## 7. Surface normals of the fit against the scan', '',
            'Angle between the face normal at a sample of the fit and the face normal at the nearest scan sample (pairs closer than 10 mm, z <= 100 mm, no sole, '
            'unaligned). Our own definition for reading the fits side by side, not the metric of the paper. Mean over scenes of the per-scene mean / median / 90th percentile, '
            'and the share of pairs above 30 degrees.', '',
            '| fit | mean (deg) | median | 90th percentile | share > 30 deg | fit samples with a scan partner < 10 mm |', '|---|---|---|---|---|---|']
    num['normals'] = {}
    for nm in PUBLISHED + names:
        sel = [r['normal'][nm] for r in rows if nm in r.get('normal', {})]
        if not sel:
            continue
        d = {k: mean_of([x[k] for x in sel]) for k in ('mean', 'median', 'p90', 'over30', 'paired')}
        num['normals'][nm] = d
        out.append(f"| {nm}{' (authors)' if nm in PUBLISHED else ''} | {d['mean']:.1f} | {d['median']:.1f} | {d['p90']:.1f} | {100 * d['over30']:.1f} % | {100 * d['paired']:.1f} % |")
    if proxy:
        out += proxy_section(proxy, rows)
    return out, num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='FootTriRecon-data checkout (Foot3D/Multiview scans and paper_fits)')
    ap.add_argument('--meshes', required=True, help='folder with focus_o_all/, focus_o_three/, focus_o_three_rot1/, found_all/, found_three/ (or the meshes_*.zip files, extracted into <out>/meshes)')
    ap.add_argument('--c3', required=True, help='results_c3.json of the spec-v2.4 run (GT scans and the four published methods)')
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--skip-stability', action='store_true')
    ap.add_argument('--n-points', type=int, default=40000)
    ap.add_argument('--scenes', nargs='*', default=None, help='restrict to these scenes (testing)')
    ap.add_argument('--variants', nargs='*', default=list(C2), choices=list(C2), help='variants to measure in this call')
    ap.add_argument('--extend', default=None, help='results_c2.json of an earlier call: its rows are kept and the variants of this call are added')
    ap.add_argument('--proxy', default=None, help='c2_diag_proxy.json of the local view-selection experiment (proxy table of the sensitivity section)')
    ap.add_argument('--summary-only', action='store_true', help='re-summarise <out>/results_c2.json without recomputing')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    old = json.load(open(a.c3, encoding='utf-8'))
    c3.VARIANTS[:] = old.get('variants', c3.VARIANTS)
    c3.OVERRIDE.update(old.get('override', {}))
    base = {r['sid']: r for r in (json.load(open(a.extend, encoding='utf-8'))['rows'] if a.extend else old['rows'])}
    mesh_dir = a.meshes
    if not os.path.isdir(os.path.join(mesh_dir, 'focus_o_all')):
        mesh_dir = os.path.join(a.out, 'meshes')
        unpack(a.meshes, mesh_dir)
    if a.summary_only:
        rows = json.load(open(os.path.join(a.out, 'results_c2.json'), encoding='utf-8'))['rows']
    else:
        jobs = [(a.data, mesh_dir, sid, base[sid]['footedness_inferred'], not a.skip_stability, a.n_points, tuple(a.variants))
                for sid in sorted(base) if not a.scenes or sid in a.scenes]
        with Pool(a.workers, maxtasksperchild=1) as pool:
            extra = pool.map(process_c2_scene, jobs, chunksize=1)
        rows = []
        for e in extra:
            r = dict(base[e['sid']])
            for key in ('coarse_edge_median_mm', 'normal', 'vs_authors'):
                r[key] = dict(r.get(key, {}), **e.pop(key))
            r.update(e)
            rows.append(r)
    methods = PUBLISHED + list(C2)
    text, res, pairs = c3.summarize(rows, methods, c3.VARIANTS, c3.OVERRIDE)
    open(os.path.join(a.out, 'results_c2_sizes.md'), 'w', encoding='utf-8').write(text)
    runs = read_runs(a.runs)
    lines, num = c2_tables(rows, runs, res, a.proxy)
    header = ['# C2 formal evaluation: FOCUS-O and the FOUND fitting stage on Foot3D Multiview (cloud, spec v2.4)', '',
              f'{len(rows)} scenes; meshes of the local reproduction run, GT scans and published fits as in C3. Measurement code and protocol are those of C3 '
              f'({c3.SPEC_VERSION}); Chamfer: z <= 100 mm, no sole faces, {a.n_points} samples per side, rigid ICP shown separately.', '']
    open(os.path.join(a.out, 'results_c2.md'), 'w', encoding='utf-8').write('\n'.join(header + lines) + '\n')
    json.dump(dict(rows=rows, summary=res, c2=num, variants=c3.VARIANTS), open(os.path.join(a.out, 'results_c2.json'), 'w'), indent=1)
    if pairs:
        c3.make_figure(pairs, os.path.join(a.out, 'fig_chamfer_vs_size_c2.png'), res.get('gt_unstable_scenes', ()),
                       'FL, FW, BG error against Chamfer; every published method and every C2 variant is one colour')
    print('\n'.join(header + lines))


if __name__ == '__main__':
    main()
