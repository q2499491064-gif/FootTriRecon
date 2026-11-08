"""Checks and first numbers of the UQ foot scans (`uq_foot_prepare.py` output) for the standing-domain girth regression.

    python scripts/uq_foot_analyze.py --uq <dir with truth.json> --meshes-truth meshes_truth.json --f3d <f3d_eval dir> --out-json summary.json --report report.md

1. mesh checks over all scans (one connected component, closed, positive volume, side by name vs by geometry, sizes);
2. the shape of the four section planes by domain (UQ mBW / UQ fBW / Foot3D Meshes pose A / Foot3D Multiview 14): G, W, H', s = G / (2 (W + H'));
3. paired minimal-weight -> full-weight change per person (BG, IG_GB, FL, FW, IH, BH);
4. R1 (true W, H' -> G, leave one person out) on UQ fBW and mBW, and the transfer of the UQ fits to the Meshes and the Multiview 14 (true inputs, bias and SD);
5. the loss of the decimated meshes (planes of the full scan cut again on the decimated mesh).
The Multiview 14 are only evaluated here (coverage / bias of a UQ fit), never fitted.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from girth_regression_r2 import MODELS, design, fit, loso_residuals  # noqa: E402

PLANES = ('BG', 'IG_GB', 'IG', 'D')


def ms(x):
    x = np.asarray(x, float)
    return f'{x.mean():.2f} ± {x.std(ddof=1):.2f}'


def arrays(scans, n):
    return dict(sid=np.array([r['pid'] if 'pid' in r else r['sid'] for r in scans]), W=np.array([r['planes'][n]['W'] for r in scans]), Hp=np.array([r['planes'][n]['Hp'] for r in scans]),
                G=np.array([r['planes'][n]['G'] for r in scans]), s=np.array([r['planes'][n]['s'] for r in scans]), FL=np.array([r['FL'] for r in scans]), FW=np.array([r['FW'] for r in scans]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uq', required=True)
    ap.add_argument('--meshes-truth', required=True)
    ap.add_argument('--f3d', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--report', required=True)
    a = ap.parse_args()
    uq = json.load(open(os.path.join(a.uq, 'truth.json')))
    all_scans = uq['scans']
    scans = [r for r in all_scans if r.get('qc_ok', True)]
    dropped = [r['sid'] for r in all_scans if not r.get('qc_ok', True)]
    mesh_truth = json.load(open(a.meshes_truth))['scans']
    mv = []
    for f in sorted(glob.glob(f'{a.f3d}/*_gt_render.json')):
        r = json.load(open(f))
        t = r['truth']
        mv.append(dict(sid=r['sid'], FL=t['FL'], FW=t['FW'], planes=t['planes']))
    out, L = {}, ['# UQ foot scans: checks and first numbers', '']

    # 1 -------------------------------------------------------------------------------------------------------------------------------------------------
    L += ['## 1. Mesh and convention checks (all scans)', '']
    cnt = {}
    for r in all_scans:
        cnt.setdefault((r['kind'], r['loading']), []).append(r)
    L += ['| file kind | loading | n | components =1 | boundary edges =0 | volume >0 | side by name = by geometry | medial_sign by geometry (right / left) |', '|---|---|---|---|---|---|---|---|']
    for (k, ld), rs in sorted(cnt.items()):
        L.append(f"| {k} | {ld} | {len(rs)} | {sum(r['mesh']['n_components'] == 1 for r in rs)} | {sum(r['mesh']['n_boundary_edges'] == 0 for r in rs)} | "
                 f"{sum(r['mesh']['signed_volume_cm3'] > 0 for r in rs)} | {sum(r['side_from_name'] == r['side_inferred'] for r in rs)} | "
                 f"{sum(r['side_inferred'] == 'right' for r in rs)} / {sum(r['side_inferred'] == 'left' for r in rs)} |")
    scans_all, scans = scans, all_scans                                                                      # section 1 runs over all scans, sections 2-5 over qc_ok
    ys = np.array([np.ptp([r['mesh']['bbox_min'][1], r['mesh']['bbox_max'][1]]) for r in scans])
    zmax = np.array([r['mesh']['bbox_max'][2] for r in scans])
    zc = np.array([r['z_c_before'] for r in scans])
    fl, fw = np.array([r['FL'] for r in scans]), np.array([r['FW'] for r in scans])
    ih, bh = np.array([r['IH'] for r in scans]), np.array([r['BH'] for r in scans])
    fl_f = np.array([r['FL'] for r in scans if r['loading'] == 'fBW'])
    L += ['', f'* bbox width (y) {ys.min():.0f}–{ys.max():.0f} mm (one foot); bbox top z {zmax.min():.1f}–{zmax.max():.1f} mm (lower-leg stub capped at 125 mm); floor offset z_c {zc.min():+.2f}…{zc.max():+.2f} mm',
          f'* FL {fl.min():.0f}–{fl.max():.0f} mm (fBW {fl_f.mean():.0f} ± {fl_f.std(ddof=1):.0f}), FW {fw.min():.0f}–{fw.max():.0f} mm, IH {ih.min():.0f}–{ih.max():.0f} mm, BH {bh.min():.0f}–{bh.max():.0f} mm (the dorsum is present on every scan)',
          '* flags: ' + ', '.join(f'{k} {v}' for k, v in sorted({f: sum(f in r['flags'] for r in scans) for r in scans for f in r['flags']}.items())), '']
    scans = scans_all
    L += [f'Sections 2-5 use the {len(scans)} scans with `qc_ok` (no axis / side flag of `measure_foot`); left out: {", ".join(dropped) if dropped else "none"}.', '']
    out['checks'] = dict(n=len(scans), components_one=int(sum(r['mesh']['n_components'] == 1 for r in scans)), closed=int(sum(r['mesh']['n_boundary_edges'] == 0 for r in scans)),
                         volume_positive=int(sum(r['mesh']['signed_volume_cm3'] > 0 for r in scans)), side_name_eq_geom=int(sum(r['side_from_name'] == r['side_inferred'] for r in scans)),
                         bbox_y=[float(ys.min()), float(ys.max())], z_c=[float(zc.min()), float(zc.max())], FL=[float(fl.min()), float(fl.max())], FW=[float(fw.min()), float(fw.max())])

    # 2 -------------------------------------------------------------------------------------------------------------------------------------------------
    f_, m_ = [r for r in scans if r['loading'] == 'fBW'], [r for r in scans if r['loading'] == 'mBW']
    doms = [('UQ mBW', m_), ('UQ fBW', f_), ('Meshes pose A', mesh_truth), ('Multiview 14', mv)]
    L += ['## 2. Section shape by domain (mean ± SD over persons)', '', '| plane | domain | n | G mm | W mm | H\' mm | s = G / (2 (W+H\')) | G / FL |', '|---|---|---|---|---|---|---|---|']
    out['domains'] = {}
    for n in PLANES:
        for name, rs in doms:
            d = arrays(rs, n)
            L.append(f"| {n} | {name} | {len(rs)} | {ms(d['G'])} | {ms(d['W'])} | {ms(d['Hp'])} | {d['s'].mean():.3f} ± {d['s'].std(ddof=1):.3f} | {ms(d['G'] / d['FL'])} |")
            out['domains'].setdefault(n, {})[name] = dict(n=len(rs), G=float(d['G'].mean()), s=float(d['s'].mean()), s_sd=float(d['s'].std(ddof=1)), Gfl=float((d['G'] / d['FL']).mean()))
    L.append('')

    # 3 -------------------------------------------------------------------------------------------------------------------------------------------------
    by = {}
    for r in scans:
        by.setdefault(r['pid'], {})[r['loading']] = r
    pairs = [(v['mBW'], v['fBW']) for v in by.values() if 'mBW' in v and 'fBW' in v]
    L += [f'## 3. Minimal -> full body weight, same foot (paired, n = {len(pairs)} persons; fBW - mBW)', '', '| quantity | mean | SD | 95 % range |', '|---|---|---|---|']
    out['paired'] = {}
    rows = [('FL', lambda r: r['FL']), ('FW', lambda r: r['FW']), ('IH', lambda r: r['IH']), ('BH', lambda r: r['BH'])]
    for n in ('BG', 'IG_GB', 'IG', 'D'):
        rows += [(f'{n} G', lambda r, n=n: r['planes'][n]['G']), (f'{n} W', lambda r, n=n: r['planes'][n]['W']), (f"{n} H'", lambda r, n=n: r['planes'][n]['Hp'])]
    for name, fn in rows:
        d = np.array([fn(f) - fn(m) for m, f in pairs])
        L.append(f'| {name} | {d.mean():+.2f} | {d.std(ddof=1):.2f} | {np.quantile(d, .025):+.1f} … {np.quantile(d, .975):+.1f} |')
        out['paired'][name] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), q025=float(np.quantile(d, .025)), q975=float(np.quantile(d, .975)))
    L.append('')

    # 4 -------------------------------------------------------------------------------------------------------------------------------------------------
    L += ['## 4. R1 on UQ scans (true W, H\' -> G): leave-one-person-out residual SD (mm), and transfer (bias / SD of G_hat - G with the fit on all UQ persons, true inputs)', '',
          '| plane | model | UQ fBW LOSO | UQ mBW LOSO | fBW fit -> mBW (bias / SD) | fBW fit -> Meshes (bias / SD) | fBW fit -> Multiview 14 (bias / SD) | Meshes fit -> UQ fBW (bias / SD) |', '|---|---|---|---|---|---|---|---|']
    out['r1'] = {}
    for n in ('BG', 'IG_GB'):
        df, dm, dme, dmv = arrays(f_, n), arrays(m_, n), arrays(mesh_truth, n), arrays(mv, n)
        for mod in MODELS:
            res_f = loso_residuals(mod, df['sid'], df['W'], df['Hp'], df['G'], df['FL'], df['FW'])
            res_m = loso_residuals(mod, dm['sid'], dm['W'], dm['Hp'], dm['G'], dm['FL'], dm['FW'])
            cf = fit(mod, design(mod, df['W'], df['Hp'], df['FL'], df['FW']), df['G'])
            cme = fit(mod, design(mod, dme['W'], dme['Hp'], dme['FL'], dme['FW']), dme['G'])

            def tr(c, d):
                e = design(mod, d['W'], d['Hp'], d['FL'], d['FW']) @ c - d['G']
                return e.mean(), e.std(ddof=1)
            t_m, t_me, t_mv, t_back = tr(cf, dm), tr(cf, dme), tr(cf, dmv), tr(cme, df)
            L.append(f"| {n} | {mod} | {res_f.std(ddof=1):.2f} | {res_m.std(ddof=1):.2f} | {t_m[0]:+.2f} / {t_m[1]:.2f} | {t_me[0]:+.2f} / {t_me[1]:.2f} | {t_mv[0]:+.2f} / {t_mv[1]:.2f} | {t_back[0]:+.2f} / {t_back[1]:.2f} |")
            out['r1'].setdefault(n, {})[mod] = dict(loso_fbw=float(res_f.std(ddof=1)), loso_mbw=float(res_m.std(ddof=1)), coef_fbw=cf.tolist(), to_mbw=t_m, to_meshes=t_me, to_multiview=t_mv, meshes_to_fbw=t_back,
                                                    n_fbw=len(df['G']), n_mbw=len(dm['G']))
    L.append('')

    # 4b ------------------------------------------------------------------------------------------------------------------------------------------------
    L += ['## 4b. Load sensitivity of the R1 fit, and which load the Multiview 14 (standing, hold-out) prefers', '',
          'Fit on all persons of one load; "half" = the mean of the mBW and fBW coefficients (a linear inference between the two loads, not a measurement: the scans are not registered and the protocol load, '
          'about half the body weight on each foot, is not measured).  Hold-out = G_hat - G on the 14 Multiview cases with the true W, H\' (bias / SD / RMS, mm).', '',
          '| plane | model | coefficients mBW | coefficients fBW | G_hat(fBW) - G_hat(mBW) at the fBW mean inputs | hold-out mBW | hold-out half | hold-out fBW |', '|---|---|---|---|---|---|---|---|']
    out['load'] = {}
    for n in ('BG', 'IG_GB'):
        df, dm, dmv = arrays(f_, n), arrays(m_, n), arrays(mv, n)
        for mod in ('m0', 'm1'):
            cm = fit(mod, design(mod, dm['W'], dm['Hp'], dm['FL'], dm['FW']), dm['G'])
            cf = fit(mod, design(mod, df['W'], df['Hp'], df['FL'], df['FW']), df['G'])
            ch = 0.5 * (cm + cf)
            Xf = design(mod, df['W'], df['Hp'], df['FL'], df['FW'])
            shift = float((Xf @ cf - Xf @ cm).mean())

            def hold(c):
                e = design(mod, dmv['W'], dmv['Hp'], dmv['FL'], dmv['FW']) @ c - dmv['G']
                return e.mean(), e.std(ddof=1), float(np.sqrt(np.mean(e ** 2)))
            hm, hh, hf = hold(cm), hold(ch), hold(cf)
            fmt = lambda t: f'{t[0]:+.2f} / {t[1]:.2f} / {t[2]:.2f}'                                           # noqa: E731
            L.append(f"| {n} | {mod} | {np.array2string(cm, precision=3)} | {np.array2string(cf, precision=3)} | {shift:+.2f} | {fmt(hm)} | {fmt(hh)} | {fmt(hf)} |")
            out['load'].setdefault(n, {})[mod] = dict(coef_mbw=cm.tolist(), coef_fbw=cf.tolist(), shift_at_fbw_inputs=shift, holdout_mbw=hm, holdout_half=hh, holdout_fbw=hf)
    L.append('')

    # 5 -------------------------------------------------------------------------------------------------------------------------------------------------
    L += ['## 5. Loss of the decimated meshes (planes of the full scan cut on the decimated mesh; simplified - full, mm)', '', '| plane | quantity | mean | SD | max abs |', '|---|---|---|---|---|']
    out['simplify'] = {}
    sb = np.array([r['simplified']['bytes'] for r in scans])
    nf = np.array([r['simplified']['n_faces'] for r in scans])
    for n in PLANES:
        for q in ('G', 'W', 'H'):
            d = np.array([r['simplified']['loss'][n][q] for r in scans])
            L.append(f'| {n} | {q} | {d.mean():+.2f} | {d.std(ddof=1):.2f} | {np.abs(d).max():.2f} |')
            out['simplify'].setdefault(n, {})[q] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), max_abs=float(np.abs(d).max()))
    L += ['', f'* {len(scans)} meshes, {nf.min()}–{nf.max()} faces, {sb.min() / 1e6:.2f}–{sb.max() / 1e6:.2f} MB each, {sb.sum() / 1e6:.0f} MB in all']
    out['simplify_bytes_total'] = int(sb.sum())
    json.dump(out, open(a.out_json, 'w'), indent=1)
    open(a.report, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
