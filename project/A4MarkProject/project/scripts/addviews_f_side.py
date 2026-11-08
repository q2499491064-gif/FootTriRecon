"""Task 5d follow-up: does the gain of the front-oblique view F depend on which side of the foot axis it sits (lateral half vs medial half)?

Same records, same gates, same regression as `addviews_analyze.py` (UQ fBW G tier trained, leave-one-person-out; the 14 Foot3D Multiview cases as a hold-out), only the samples are split
by the side of the added F camera: azimuth sign of `extra_cameras['F']` (0 = toe side of the axis, +90 = the +perp side, perp = (-a_y, a_x)); +perp is the medial side of a right foot
and the lateral side of a left foot (`b4_height_synth.sample_cameras`).  The gain of a set is always read against C0 on the same samples.

    python scripts/addviews_f_side.py --g <uq sim dir> --f3d <f3d sim dir> --truth <uq_fbw_truth.json> [--truth-shift truth_shift_mv.json] [--out-json out.json] [--report out.md]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import addviews_analyze as A  # noqa: E402
import girth_regression_r2 as G2  # noqa: E402

SETS = ('C0', 'F', 'LF')
ALL_SETS = ('C0', 'F', 'R', 'L', 'LR', 'LF', 'LFR')                  # the common usable set of the 5d tables is the intersection over these
MODELS = {'BG': ('m1', 'mFLFWH', 'mFL'), 'IG_GB': ('m1', 'mFWH', 'mFL')}
SUBSETS = ('all', 'lateral', 'medial')


def f_half(rec):
    """'lateral' or 'medial': the side of the foot axis on which the F camera of the sample sits."""
    az = rec['extra_cameras']['F']['az']
    plus_perp_is_medial = rec['side'] == 'right'
    return 'medial' if (az > 0) == plus_perp_is_medial else 'lateral'


def base_check(samples):
    """Sanity check of the convention on the G tier: the medial base camera (index 1) must sit at azimuth of the medial sign."""
    ok = 0
    for r in samples:
        az = r['base_cameras'][1]['azimuth_deg']
        ok += ((az > 0) == (r['side'] == 'right'))
    return ok, len(samples)


def sd(e):
    e = np.asarray(e, float)
    return float(e.std(ddof=1)) if len(e) > 1 else float('nan')


def rms(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float('nan')


def summ(e):
    e = np.asarray(e, float)
    return dict(n=len(e), bias=float(e.mean()) if len(e) else float('nan'), sd=sd(e), rms=rms(e))


def mean_stat(vals, hh):
    """{half: mean over the samples of that half}, lateral minus medial."""
    m = {h: float(vals[hh == h].mean()) for h in ('lateral', 'medial')}
    m['lat_minus_med'] = m['lateral'] - m['medial']
    return m


def cluster_boot(sids, hh, series, stat, n=2000, seed=0):
    """Person-cluster bootstrap of `stat(values, halves)` for every series: point estimate and 95 % interval of every entry."""
    rng = np.random.default_rng(seed)
    persons = np.unique(sids)
    idx_of = {p: np.nonzero(sids == p)[0] for p in persons}
    out = {}
    draws = {name: [] for name in series}
    for _ in range(n):
        pick = rng.choice(persons, len(persons))
        ii = np.concatenate([idx_of[p] for p in pick])
        for name, v in series.items():
            try:
                draws[name].append(stat(np.asarray(v)[ii], hh[ii]))
            except (ValueError, ZeroDivisionError):
                pass
    for name, v in series.items():
        pt = stat(np.asarray(v), hh)
        out[name] = {k: dict(est=pt[k], lo=float(np.nanquantile([d[k] for d in draws[name]], .025)), hi=float(np.nanquantile([d[k] for d in draws[name]], .975))) for k in pt}
    return out


def sd_change_stat(vals, hh):
    """vals: array (n, 2) = (residual with C0, residual with the added view): {half: SD(after) - SD(C0)}, lateral minus medial."""
    m = {h: sd(vals[hh == h, 1]) - sd(vals[hh == h, 0]) for h in ('lateral', 'medial')}
    m['lat_minus_med'] = m['lateral'] - m['medial']
    return m


def level_stat(vals, hh):
    """vals: residuals with the added view: {half: SD}, lateral minus medial."""
    m = {h: sd(vals[hh == h]) for h in ('lateral', 'medial')}
    m['lat_minus_med'] = m['lateral'] - m['medial']
    return m


def subset_mask(keys, half, which):
    return np.array([which == 'all' or half[k] == which for k in keys])


def run_uq(g_samples, truth_path, mask, sets=ALL_SETS):
    rows, b4 = A.rows_of(g_samples)
    half = {(s['sid'], s.get('k', 0)): f_half(s) for s in g_samples}
    wprior = G2.fit_w_prior(truth_path)
    keysets = [set((x['sid'], x['k']) for x in b4 if x['set'] == s and x['mask'] == mask and x['ok']) for s in sets]
    common = set.intersection(*keysets)
    out = dict(n_common=len(common), n_common_half={h: sum(half[k] == h for k in common) for h in ('lateral', 'medial')}, b4={}, girth={}, usable={}, paired={})
    # paired comparison with C0 on the same samples: change of the FL / FW error (signed and absolute) and, below, of the girth SD, per half with a person-cluster bootstrap
    for s in SETS[1:]:
        B0 = {(x['sid'], x['k']): x for x in A.group(b4, set='C0', mask=mask)}
        B1 = {(x['sid'], x['k']): x for x in A.group(b4, set=s, mask=mask)}
        ks = sorted(k for k in common if k in B0 and k in B1)
        sids = np.array([k[0] for k in ks])
        hh = np.array([half[k] for k in ks])
        for q in ('FL', 'FW'):
            e0, e1 = np.array([B0[k][q] for k in ks]), np.array([B1[k][q] for k in ks])
            out['paired'].setdefault(q, {})[s] = cluster_boot(sids, hh, {'abs': np.abs(e1) - np.abs(e0), 'signed': e1 - e0}, mean_stat)
    # B4 FL / FW and the usable share, per set and half
    for s in SETS:
        B = A.group(b4, set=s, mask=mask)
        for sub in SUBSETS:
            sel = [x for x in B if sub == 'all' or half[(x['sid'], x['k'])] == sub]
            selc = [x for x in sel if (x['sid'], x['k']) in common]
            out['usable'].setdefault(s, {})[sub] = dict(n=len(sel), usable=float(np.mean([x['ok'] for x in sel])))
            out['b4'].setdefault(s, {})[sub] = dict(n=len(selc), FL=summ([x['FL'] for x in selc]), FW=summ([x['FW'] for x in selc]),
                                                    both2=float(np.mean([abs(x['FL']) <= 2 and abs(x['FW']) <= 2 for x in selc])) if selc else float('nan'))
    # girth: LOSO on the common usable rows of each set; residuals then summarised per half (trained on all) and, as the protocol variant, trained on one half only
    resid = {}
    for s in SETS:
        grp = A.group(rows, set=s, mask=mask)
        A.add_e3_loso(grp)
        gate = [x for x in grp if x['ok'] and (x['sid'], x['k']) in common]
        for n in ('BG', 'IG_GB'):
            R = [x for x in gate if x['plane'] == n]
            sids = np.array([x['sid'] for x in R])
            keys = [(x['sid'], x['k']) for x in R]
            W = G2.robust_w([x['W'] for x in R], [x['FLb'] for x in R], [x['FWb'] for x in R], wprior[n])
            Hp = np.array([G2.heights_of(x, 'default') for x in R])
            G = np.array([x['G'] for x in R])
            FL = np.array([x['FLb'] for x in R])
            FW = np.array([x['FWb'] for x in R])
            for m in MODELS[n]:
                res = G2.loso_residuals(m, sids, W, Hp, G, FL, FW)
                resid[(n, m, s)] = dict(zip(keys, res))
                for sub in SUBSETS:
                    sel = subset_mask(keys, half, sub)
                    out['girth'].setdefault(n, {}).setdefault(m, {}).setdefault(s, {})[sub] = dict(all_trained=summ(res[sel]))
                # trained on the lateral half only / the medial half only (leave-one-person-out inside the half)
                for sub in ('lateral', 'medial'):
                    sel = subset_mask(keys, half, sub)
                    r_half = G2.loso_residuals(m, sids[sel], W[sel], Hp[sel], G[sel], FL[sel], FW[sel])
                    out['girth'][n][m][s][sub]['half_trained'] = summ(r_half)
    # girth SD change against C0 (same samples) per half, and the SD after the added view per half, with person-cluster bootstrap intervals
    for n in ('BG', 'IG_GB'):
        for m in MODELS[n]:
            for s in SETS[1:]:
                ks = sorted(set(resid[(n, m, 'C0')]) & set(resid[(n, m, s)]))
                sids = np.array([k[0] for k in ks])
                hh = np.array([half[k] for k in ks])
                pair = np.array([[resid[(n, m, 'C0')][k], resid[(n, m, s)][k]] for k in ks])
                out.setdefault('girth_paired', {}).setdefault(n, {}).setdefault(m, {})[s] = dict(
                    change=cluster_boot(sids, hh, {'sd_change': pair}, sd_change_stat)['sd_change'], level=cluster_boot(sids, hh, {'sd_after': pair[:, 1]}, level_stat)['sd_after'], n=len(ks))
    return out, (rows, b4, half, common, wprior)


def run_mv(f_samples, g_ctx, mask, shift):
    """Multiview hold-out: UQ-trained models of the same set and mask (common usable rows), the cases split by the side of F."""
    rows, b4, half, common, wprior = g_ctx
    mv_rows_, mv_b4 = A.rows_of(f_samples, max_fl=1e9, max_fw=1e9, shift=shift)
    half_f = {s['sid']: f_half(s) for s in f_samples}
    out = dict(cases={sid: h for sid, h in half_f.items()}, b4={}, girth={})
    for s in SETS:
        B = A.group(mv_b4, set=s, mask=mask)
        for sub in SUBSETS:
            sel = [x for x in B if sub == 'all' or half_f[x['sid']] == sub]
            out['b4'].setdefault(s, {})[sub] = dict(n=len(sel), FL=summ([x['FL'] for x in sel]), FW=summ([x['FW'] for x in sel]),
                                                    both2=int(sum(abs(x['FL']) <= 2 and abs(x['FW']) <= 2 for x in sel)))
        grp_u = A.group(rows, set=s, mask=mask)
        A.add_e3_loso(grp_u)
        gate_all = [x for x in grp_u if x['ok']]
        e3m = A.fit_e3_models(gate_all)
        gate_c = [x for x in gate_all if (x['sid'], x['k']) in common]
        r2, _ = G2.run_r2(gate_c, 'default', 'b4', wprior)
        mv = A.mv_rows(A.group(mv_rows_, set=s, mask=mask), e3m, wprior)
        for n in ('BG', 'IG_GB'):
            rr = mv.get(n)
            if not rr:
                continue
            W, Hp, FL, FW, G = G2.arrays(rr)
            sids = [x['sid'] for x in rr]
            for m in MODELS[n]:
                err = G2.design(m, W, Hp, FL, FW) @ np.array(r2[n][m]['coef']) - G
                for sub in SUBSETS:
                    sel = np.array([sub == 'all' or half_f[i] == sub for i in sids])
                    out['girth'].setdefault(n, {}).setdefault(m, {}).setdefault(s, {})[sub] = summ(err[sel])
    return out


def fmt(d, key='sd'):
    return f"{d[key]:.2f}" if d['n'] > 1 else '–'


def tables(res):
    L = []
    for mask, r in res.items():
        u = r['uq']
        L += [f"### UQ 合成 G 档，掩膜 {mask}：共同可用样本 {u['n_common']} 个（F 在外侧半边 {u['n_common_half']['lateral']}，内侧半边 {u['n_common_half']['medial']}）", '']
        L += ['**足长足宽**（共同可用样本，误差 bias / SD；括号为 FL、FW 同时 ≤2 mm 的比例；可用比例为全部 298 个样本中 FL≤6 且 FW≤8 的比例）', '',
              '| 组合 | 半边 | n | FL bias / SD | FW bias / SD | 同时 ≤2 mm | 可用比例 |', '|---|---|---|---|---|---|---|']
        for s in SETS:
            for sub in SUBSETS:
                b, uu = u['b4'][s][sub], u['usable'][s][sub]
                L.append(f"| {s} | {sub} | {b['n']} | {b['FL']['bias']:+.2f} / {fmt(b['FL'])} | {b['FW']['bias']:+.2f} / {fmt(b['FW'])} | {b['both2']:.2f} | {uu['usable']:.2f} |")
        L.append('')
        L += ['**同样本相对 C0 的变化**（加视图后减 C0；均值，括号为按人重抽样 95 % 区间；“外侧−内侧”是两个半边变化量之差）', '',
              '| 量 | 组合 | 外侧 | 内侧 | 外侧 − 内侧 |', '|---|---|---|---|---|']
        for q in ('FL', 'FW'):
            for s in SETS[1:]:
                for kind, name in (('signed', '偏差变化'), ('abs', '|误差| 变化')):
                    c = u['paired'][q][s][kind]
                    L.append(f"| {q} {name} | {s} | " + ' | '.join(f"{c[k]['est']:+.2f} ({c[k]['lo']:+.2f}, {c[k]['hi']:+.2f})" for k in ('lateral', 'medial', 'lat_minus_med')) + ' |')
        L.append('')
        for n in ('BG', 'IG_GB'):
            L += [f'**{n} 围度**（UQ 训练、按人留一；SD，括号内偏差；“半边训练”= 只用该半边样本训练并留一）', '',
                  '| 模型 | 组合 | 全体（全部训练） | 外侧（全部训练） | 内侧（全部训练） | 外侧（外侧训练） | 内侧（内侧训练） |', '|---|---|---|---|---|---|---|']
            for m in MODELS[n]:
                for s in SETS:
                    c = u['girth'][n][m][s]
                    cells = [f"{c[sub]['all_trained']['sd']:.2f} ({c[sub]['all_trained']['bias']:+.2f})" for sub in SUBSETS]
                    cells += [f"{c[sub]['half_trained']['sd']:.2f} ({c[sub]['half_trained']['bias']:+.2f})" for sub in ('lateral', 'medial')]
                    L.append(f'| {m} | {s} | ' + ' | '.join(cells) + ' |')
            L.append('')
            L += [f'{n}：相对 C0 的 SD 下降（同样本，全部训练）', '', '| 模型 | 组合 | 全体 | 外侧 | 内侧 |', '|---|---|---|---|---|']
            for m in MODELS[n]:
                for s in SETS[1:]:
                    cells = []
                    for sub in SUBSETS:
                        c0 = u['girth'][n][m]['C0'][sub]['all_trained']['sd']
                        c1 = u['girth'][n][m][s][sub]['all_trained']['sd']
                        cells.append(f'{c0:.2f} → {c1:.2f} ({c1 - c0:+.2f})')
                    L.append(f'| {m} | {s} | ' + ' | '.join(cells) + ' |')
            L.append('')
            L += [f'{n}：加视图后的 SD 与 SD 变化（按人重抽样 95 % 区间；“外侧−内侧”为差）', '',
                  '| 模型 | 组合 | 加视图后 SD 外侧 − 内侧 | SD 变化 外侧 | SD 变化 内侧 | SD 变化 外侧 − 内侧 |', '|---|---|---|---|---|---|']
            for m in MODELS[n]:
                for s in SETS[1:]:
                    p = u['girth_paired'][n][m][s]
                    lv, ch = p['level']['lat_minus_med'], p['change']
                    L.append(f"| {m} | {s} | {lv['est']:+.2f} ({lv['lo']:+.2f}, {lv['hi']:+.2f}) | " + ' | '.join(f"{ch[k]['est']:+.2f} ({ch[k]['lo']:+.2f}, {ch[k]['hi']:+.2f})" for k in ('lateral', 'medial', 'lat_minus_med')) + ' |')
            L.append('')
        if 'mv' in r:
            mv = r['mv']
            nl = sum(h == 'lateral' for h in mv['cases'].values())
            L += [f"### Multiview 14 例留出（掩膜 {mask}；F 在外侧 {nl} 例，内侧 {len(mv['cases']) - nl} 例；仅作参考，n 很小）", '',
                  '| 组合 | 半边 | n | FL bias / SD | FW bias / SD | 同时 ≤2 mm |', '|---|---|---|---|---|---|']
            for s in SETS:
                for sub in SUBSETS:
                    b = mv['b4'][s][sub]
                    L.append(f"| {s} | {sub} | {b['n']} | {b['FL']['bias']:+.2f} / {fmt(b['FL'])} | {b['FW']['bias']:+.2f} / {fmt(b['FW'])} | {b['both2']}/{b['n']} |")
            L.append('')
            for n in ('BG', 'IG_GB'):
                L += [f'{n} 围度，UQ 训练模型留出（bias / SD / RMS）', '', '| 模型 | 组合 | 全体 | 外侧 | 内侧 |', '|---|---|---|---|---|']
                for m in MODELS[n]:
                    for s in SETS:
                        c = mv['girth'].get(n, {}).get(m, {}).get(s)
                        if not c:
                            continue
                        cells = [f"{c[sub]['bias']:+.2f} / {fmt(c[sub])} / {fmt(c[sub], 'rms')}" for sub in SUBSETS]
                        L.append(f'| {m} | {s} | ' + ' | '.join(cells) + ' |')
                L.append('')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--f3d', required=True)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--masks', nargs='*', default=['d0', 'd1'])
    ap.add_argument('--truth-shift', default=None)
    ap.add_argument('--out-json', default=None)
    ap.add_argument('--report', default=None)
    a = ap.parse_args()
    gs, fs = A.load_dir(a.g), A.load_dir(a.f3d)
    shift = json.load(open(a.truth_shift)) if a.truth_shift else None
    ok, n = base_check(gs)
    print(f'convention check: medial base camera at the medial azimuth sign in {ok}/{n} UQ samples', flush=True)
    res = {}
    for mask in a.masks:
        u, ctx = run_uq(gs, a.truth, mask)
        res[mask] = dict(uq=u, mv=run_mv(fs, ctx, mask, shift))
    res['convention_check'] = dict(ok=ok, n=n)
    if a.out_json:
        json.dump(res, open(a.out_json, 'w'), default=float, indent=1)
    txt = '\n'.join(tables({k: v for k, v in res.items() if k != 'convention_check'}))
    print(txt)
    if a.report:
        open(a.report, 'w').write(txt)


if __name__ == '__main__':
    main()
