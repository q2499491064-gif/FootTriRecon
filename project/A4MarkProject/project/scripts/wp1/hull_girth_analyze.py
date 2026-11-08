"""WP1 analysis: leave-one-person-out girth regression on the records of `hull_girth_sim.py`, judged by the pre-set criteria
(`reports/WP1_外壳截面围度回归_分析方案.md`, section 4: P1 to P3 per plane).  Only aggregates are written (no number per scan: the Ningbo data stay internal).

    python scripts/wp1/hull_girth_analyze.py --sim <dir> --out <wp1_synthetic.json> [--report <md>] [--exclude-uq 001 ... 010]

Models (per plane, rows that pass the B4 gate FL error <= 6 mm and FW error <= 8 mm):
  m1  G = a + b W_rob + c H'          the deployed form, refitted on the same rows; W_rob = width prior from FL, FW + clip(W - prior, +-3 sd), the prior fitted on the
                                      training persons of each fold; H' = H / ewz with E3 for BG (leave-one-person-out ridge on the same rows), E1 for IG_GB
  mU  m1 + d U                        U = girth of the hull section on the B4 plane (spec 6.2 rule); rows without a usable section (none, or `edge`) take the m1
                                      prediction of the same fold (fallback, not dropped)
Exploratory only (not part of any decision): U alone, m1 + sqrt(area), m1 + U + hull height.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import addviews_analyze as AA  # noqa: E402
import girth_regression_r2 as G2  # noqa: E402
from direct_measure.height_e3 import plane_features  # noqa: E402
from direct_measure.height_output import DEFAULT_METHODS  # noqa: E402

PLANES = ('BG', 'IG_GB')
CRIT = dict(P1=0.80, P3=0.90)
CLIP_K = 3.0
EXPLORE = ('U_only', 'm1_sqrtA', 'm1_U_Uh')


def load(sim_dir, exclude_uq=()):
    recs = []
    for f in sorted(glob.glob(os.path.join(sim_dir, '*.json'))):
        r = json.load(open(f))
        if 'error' in r or (r['dataset'] == 'uq' and r['sid'].split(':')[1] in exclude_uq):
            continue
        recs.append(r)
    return recs


def rows_of(recs, mask, max_fl=6.0, max_fw=8.0):
    """One row per (sample, plane) for E3 (all four planes of the record) and the girth planes; `ok` = the B4 gate."""
    rows, n_samples, n_gate = [], 0, 0
    for r in recs:
        run = r['runs'].get(f'C0|{mask}')
        if run is None or 'error' in run:
            continue
        n_samples += 1
        t = r['truth']
        ok = abs(run['B4']['FL'] - t['FL']) <= max_fl and abs(run['B4']['FW'] - t['FW']) <= max_fw
        n_gate += ok
        if not ok:
            continue
        for n in AA.PLANES:
            h = run['heights'].get(n)
            feats = plane_features(h, run['cameras']) if h else None
            if feats is None or not h.get('E1') or h.get('W') is None or not np.isfinite(h['W']):
                continue
            tp = t['planes'][n]
            hs = run.get('hull_sections', {}).get(n) or {}
            usable = bool(hs) and np.isfinite(hs.get('girth', np.nan)) and not hs.get('edge', True)
            rows.append(dict(dataset=r['dataset'], sid=r['sid'], k=r['k'], plane=n, feats=feats, cls=G2.cls_of(feats), W=h['W'], ewz=h['ewz'], E1=h['E1']['H'], G=tp['G'],
                             H_true=tp['H'], W_true=tp['W'], FL=t['FL'], FW=t['FW'], FLb=run['B4']['FL'], FWb=run['B4']['FW'],
                             U=hs.get('girth', np.nan) if usable else np.nan, A=hs.get('area', np.nan) if usable else np.nan, Uh=hs.get('height', np.nan) if usable else np.nan))
    return rows, n_samples, n_gate


def w_prior(R):
    W = np.array([x['W_true'] for x in R])
    X = np.c_[np.ones(len(R)), [x['FW'] for x in R], [x['FL'] for x in R]]
    c = np.linalg.lstsq(X, W, rcond=None)[0]
    return dict(coef=c.tolist(), sd=float((W - X @ c).std(ddof=3)), clip_k=CLIP_K)


def design(model, R, wp):
    W = G2.robust_w([x['W'] for x in R], [x['FLb'] for x in R], [x['FWb'] for x in R], wp)
    Hp = np.array([x['Hp'] for x in R])
    one = np.ones(len(R))
    U, A, Uh = (np.array([x[k] for x in R]) for k in ('U', 'A', 'Uh'))
    if model == 'm1':
        return np.c_[one, W, Hp]
    if model == 'mU':
        return np.c_[one, W, Hp, U]
    if model == 'U_only':
        return np.c_[one, U]
    if model == 'm1_sqrtA':
        return np.c_[one, W, Hp, np.sqrt(A)]
    if model == 'm1_U_Uh':
        return np.c_[one, W, Hp, U, Uh]
    raise ValueError(model)


def needs_hull(model):
    return model != 'm1'


def fit_predict(model, train, test):
    """Prediction for `test` from a fit on `train`; hull models fit on the train rows with a usable section and fall back to m1 where the test row has none."""
    wp = w_prior(train)
    c1 = np.linalg.lstsq(design('m1', train, wp), np.array([x['G'] for x in train]), rcond=None)[0]
    pred = design('m1', test, wp) @ c1
    if not needs_hull(model):
        return pred, c1
    tr = [x for x in train if np.isfinite(x['U'])]
    c = np.linalg.lstsq(design(model, tr, wp), np.array([x['G'] for x in tr]), rcond=None)[0]
    use = np.array([np.isfinite(x['U']) for x in test])
    if use.any():
        te = [x for x, u in zip(test, use) if u]
        pred[use] = design(model, te, wp) @ c
    return pred, c


def loso(model, R):
    sids = np.array([x['sid'] for x in R])
    res = np.zeros(len(R))
    for s in np.unique(sids):
        te = sids == s
        p, _ = fit_predict(model, [x for x, t in zip(R, te) if not t], [x for x, t in zip(R, te) if t])
        res[te] = np.array([x['G'] for x, t in zip(R, te) if t]) - p
    return res


def st(e):
    e = np.asarray(e, float)
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)), rms=float(np.sqrt(np.mean(e ** 2))), p95=float(np.quantile(np.abs(e), .95)))


def prepare(recs, mask):
    rows, n_s, n_g = rows_of(recs, mask)
    AA.add_e3_loso(rows)
    for x in rows:
        h = x['E3'] if DEFAULT_METHODS[x['plane']] == 'E3' else x['E1']
        x['Hp'] = h / x['ewz']
    return rows, n_s, n_g


def analyse(recs):
    out = dict(masks={}, criteria=CRIT)
    rows_by_mask = {}
    for mask in ('d0', 'd1'):
        rows, n_s, n_g = prepare(recs, mask)
        if not rows:
            continue
        rows_by_mask[mask] = rows
        ent = out['masks'][mask] = dict(samples=n_s, gate_pass=n_g, persons={d: len({x['sid'] for x in rows if x['dataset'] == d}) for d in ('uq', 'ningbo')}, planes={})
        for n in PLANES:
            R = [x for x in rows if x['plane'] == n]
            ds = np.array([x['dataset'] for x in R])
            e = ent['planes'][n] = dict(n=len(R), hull_usable=float(np.mean([np.isfinite(x['U']) for x in R])),
                                        U_minus_G=st([x['U'] - x['G'] for x in R if np.isfinite(x['U'])]), models={})
            for m in ('m1', 'mU') + EXPLORE:
                res = loso(m, R)
                e['models'][m] = dict(pooled=st(res), **{d: st(res[ds == d]) for d in ('uq', 'ningbo') if (ds == d).sum() > 2})
                if m in ('m1', 'mU'):
                    _, c = fit_predict(m, R, R[:1])
                    e['models'][m]['coef_all'] = [float(v) for v in c]
    # criteria per plane
    out['decision'] = {}
    for n in PLANES:
        d = {}
        if 'd0' in out['masks']:
            M = out['masks']['d0']['planes'][n]['models']
            d['P1'] = dict(m1=M['m1']['pooled']['sd'], mU=M['mU']['pooled']['sd'], ratio=M['mU']['pooled']['sd'] / M['m1']['pooled']['sd'])
            d['P1']['passed'] = d['P1']['ratio'] <= CRIT['P1']
            d['P2'] = {ds: dict(m1=M['m1'][ds]['sd'], mU=M['mU'][ds]['sd'], passed=M['mU'][ds]['sd'] <= M['m1'][ds]['sd']) for ds in ('uq', 'ningbo') if ds in M['m1']}
            d['P2']['passed'] = len(d['P2']) == 2 and all(v['passed'] for v in d['P2'].values())          # both datasets must be present
        if 'd1' in out['masks']:
            M = out['masks']['d1']['planes'][n]['models']
            d['P3'] = dict(m1=M['m1']['pooled']['sd'], mU=M['mU']['pooled']['sd'], ratio=M['mU']['pooled']['sd'] / M['m1']['pooled']['sd'])
            d['P3']['passed'] = d['P3']['ratio'] <= CRIT['P3']
        d['synthetic_passed'] = all(d.get(k, {}).get('passed', False) for k in ('P1', 'P2', 'P3'))
        out['decision'][n] = d
    # reported, no criterion: d0-trained models applied to d1 rows; Ningbo effect on m1
    if 'd0' in rows_by_mask and 'd1' in rows_by_mask:
        out['transfer_d0_to_d1'] = {}
        for n in PLANES:
            tr = [x for x in rows_by_mask['d0'] if x['plane'] == n]
            te = [x for x in rows_by_mask['d1'] if x['plane'] == n]
            out['transfer_d0_to_d1'][n] = {m: st(np.array([x['G'] for x in te]) - fit_predict(m, tr, te)[0]) for m in ('m1', 'mU')}
    if 'd0' in rows_by_mask:
        out['ningbo_effect'] = {}
        for n in PLANES:
            R = [x for x in rows_by_mask['d0'] if x['plane'] == n]
            uq = [x for x in R if x['dataset'] == 'uq']
            nb = [x for x in R if x['dataset'] == 'ningbo']
            if not uq or not nb:
                continue
            p_uq, c_uq = fit_predict('m1', uq, nb)
            res_pool = loso('m1', R)[np.array([x['dataset'] == 'ningbo' for x in R])]
            _, c_all = fit_predict('m1', R, R[:1])
            out['ningbo_effect'][n] = dict(uq_only_on_ningbo=st(np.array([x['G'] for x in nb]) - p_uq), pooled_loso_on_ningbo=st(res_pool),
                                           coef_uq_only=[float(v) for v in c_uq], coef_pooled=[float(v) for v in c_all])
    return out


def report(out):
    L = ['# WP1 合成结果（按人留一，分析方案判据）', '', f"判据：P1 d0 合并 SD 比 ≤ {CRIT['P1']}；P2 UQ、宁波各自不变差；P3 d1 SD 比 ≤ {CRIT['P3']}。单位 mm。", '']
    for mask, e in out['masks'].items():
        L += [f"## 掩膜 {mask}：样本 {e['samples']}，过 B4 门槛 {e['gate_pass']}；人数 UQ {e['persons']['uq']}、宁波 {e['persons']['ningbo']}", '']
        for n, p in e['planes'].items():
            L += [f"**{n}**  行 {p['n']}，外壳截面可用 {p['hull_usable']:.0%}；U − 真值 偏差 {p['U_minus_G']['bias']:+.1f}、SD {p['U_minus_G']['sd']:.1f}", '',
                  '| 模型 | 合并 偏差 / SD / RMS | UQ SD | 宁波 SD |', '|---|---|---|---|']
            for m, v in p['models'].items():
                tag = '' if m in ('m1', 'mU') else '（探索）'
                L.append(f"| {m}{tag} | {v['pooled']['bias']:+.2f} / {v['pooled']['sd']:.2f} / {v['pooled']['rms']:.2f} | {v.get('uq', {}).get('sd', float('nan')):.2f} | {v.get('ningbo', {}).get('sd', float('nan')):.2f} |")
            L.append('')
    L += ['## 判定', '']
    for n, d in out['decision'].items():
        parts = []
        if 'P1' in d:
            parts.append(f"P1 {d['P1']['mU']:.2f}/{d['P1']['m1']:.2f} = {d['P1']['ratio']:.2f} {'过' if d['P1']['passed'] else '不过'}")
        if 'P2' in d:
            parts.append('P2 ' + '，'.join(f"{k} {v['mU']:.2f}/{v['m1']:.2f}" for k, v in d['P2'].items() if isinstance(v, dict)) + (' 过' if d['P2']['passed'] else ' 不过'))
        if 'P3' in d:
            parts.append(f"P3 {d['P3']['mU']:.2f}/{d['P3']['m1']:.2f} = {d['P3']['ratio']:.2f} {'过' if d['P3']['passed'] else '不过'}")
        L.append(f"- **{n}**：" + '；'.join(parts) + f"。合成阶段{'通过' if d['synthetic_passed'] else '不通过'}。")
    if 'transfer_d0_to_d1' in out:
        L += ['', '## d0 训练、d1 评估（掩膜偏胖 1.2 mm 的影响，只报告）', '', '| 平面 | m1 偏差 / SD | mU 偏差 / SD |', '|---|---|---|']
        for n, v in out['transfer_d0_to_d1'].items():
            L.append(f"| {n} | {v['m1']['bias']:+.2f} / {v['m1']['sd']:.2f} | {v['mU']['bias']:+.2f} / {v['mU']['sd']:.2f} |")
    if 'ningbo_effect' in out:
        L += ['', '## 加宁波数据是否改变 Ĝ（m1，d0，只报告）', '', '| 平面 | 只用 UQ 训练、在宁波上 偏差 / SD | 合并留一、在宁波上 偏差 / SD | 系数 UQ → 合并 |', '|---|---|---|---|']
        for n, v in out['ningbo_effect'].items():
            L.append(f"| {n} | {v['uq_only_on_ningbo']['bias']:+.2f} / {v['uq_only_on_ningbo']['sd']:.2f} | {v['pooled_loso_on_ningbo']['bias']:+.2f} / {v['pooled_loso_on_ningbo']['sd']:.2f} | "
                     f"{', '.join(f'{c:.3f}' for c in v['coef_uq_only'])} → {', '.join(f'{c:.3f}' for c in v['coef_pooled'])} |")
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sim', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--exclude-uq', nargs='*', default=[f'{i:03d}' for i in range(1, 11)], help='the pilot persons (analysis plan section 1)')
    a = ap.parse_args(argv)
    out = analyse(load(a.sim, a.exclude_uq))
    out['excluded_pilot'] = a.exclude_uq
    json.dump(out, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    md = report(out)
    if a.report:
        open(a.report, 'w', encoding='utf-8').write(md)
    print(md)


if __name__ == '__main__':
    main()
