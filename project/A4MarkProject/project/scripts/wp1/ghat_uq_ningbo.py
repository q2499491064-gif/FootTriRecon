"""G_hat trained on UQ + Ningbo (v2 candidate): criteria G1, G2, G4 of `reports/Ghat_UQ宁波训练_分析方案.md`, and the coefficient file for G3 (P01 + P02, scored on the local machine).

    python scripts/wp1/ghat_uq_ningbo.py --uq-truth <derived/uq_foot/truth.json> --ningbo-truth <ningbo_truth.json> --sim <dir> [<dir> ...]
        --targets <derived/b4_mvp/mvp_girth_targets.json> --f3d-cases <derived/c2_foot3d/mvp_girth_offline/cases.json> --out <result.json> --coef-out <coef.json> [--report <md>]

Both models are m1 (G = a + b W + c H') fitted on the true W, H', G of closed standing scans (the deployed recipe, `mvp_girth_offline_eval.uq_coef`): UQ fBW qc_ok (deployed) and UQ fBW +
Ningbo 50 (candidate).  Inputs at evaluation are those of the deployment: the raw B4 width, H' = H / ewz with the deployed E3 for BG and E1 for IG_GB.  Errors are truth - prediction.
Only aggregates are written (the Ningbo data stay internal).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from direct_measure.height_e3 import apply_e3, load_e3  # noqa: E402
from direct_measure.height_output import DEFAULT_METHODS  # noqa: E402

PLANES = ('BG', 'IG_GB')
TOL = dict(G2=0.3, G4=1.0)


def truth_rows(uq_path, nb_path):
    uq = [r for r in json.load(open(uq_path))['scans'] if r['loading'] == 'fBW' and r.get('qc_ok', True)]
    nb = [r for r in json.load(open(nb_path))['scans'] if 'error' not in r]
    rows = [dict(dataset='uq', sid='uq:' + r['pid'], **{n: (r['planes'][n]['W'], r['planes'][n]['Hp'], r['planes'][n]['G']) for n in PLANES}) for r in uq]
    rows += [dict(dataset='ningbo', sid='ningbo:' + r['sid'], **{n: (r['planes'][n]['W'], r['planes'][n]['Hp'], r['planes'][n]['G']) for n in PLANES}) for r in nb]
    return rows


def fit(rows, n):
    X = np.array([[1.0, r[n][0], r[n][1]] for r in rows])
    y = np.array([r[n][2] for r in rows])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def sim_rows(dirs, e3):
    """Deployed inputs of the gated synthetic records (C0, d0): per plane (sid, dataset, W raw, H', G truth)."""
    out = {n: [] for n in PLANES}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.json'))):
            r = json.load(open(f))
            run = r.get('runs', {}).get('C0|d0')
            if 'error' in r or run is None or 'error' in run:
                continue
            t = r['truth']
            if abs(run['B4']['FL'] - t['FL']) > 6.0 or abs(run['B4']['FW'] - t['FW']) > 8.0:
                continue
            for n in PLANES:
                h = run['heights'].get(n)
                if not h or not h.get('E1') or h.get('W') is None or not np.isfinite(h['W']):
                    continue
                H = h['E1']['H']
                if DEFAULT_METHODS[n] == 'E3':
                    e = apply_e3(h, run['cameras'], e3['planes'], n)
                    H = H if e is None else e
                out[n].append(dict(sid=r['sid'], dataset=r['dataset'], W=h['W'], Hp=H / h['ewz'], G=t['planes'][n]['G']))
    return out


def st(e):
    e = np.asarray(e, float)
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)), rms=float(np.sqrt(np.mean(e ** 2))))


def pred(c, R):
    return np.array([c[0] + c[1] * x['W'] + c[2] * x['Hp'] for x in R])


def run(a):
    tr = truth_rows(a.uq_truth, a.ningbo_truth)
    uq_tr = [r for r in tr if r['dataset'] == 'uq']
    e3 = load_e3()
    sim = sim_rows(a.sim, e3)
    out = dict(n_train=dict(uq=len(uq_tr), ningbo=len(tr) - len(uq_tr)), coef={}, G1={}, G2={}, G4={})
    for n in PLANES:
        c_uq, c_all = fit(uq_tr, n), fit(tr, n)
        out['coef'][n] = dict(uq=c_uq.tolist(), uq_ningbo=c_all.tolist())
        R = sim[n]
        # G1: Ningbo rows; candidate leaves the person out of the Ningbo training rows
        nb = [x for x in R if x['dataset'] == 'ningbo']
        e_old = np.array([x['G'] for x in nb]) - pred(c_uq, nb)
        e_new = np.array([x['G'] - pred(fit([r for r in tr if r['sid'] != x['sid']], n), [x])[0] for x in nb])
        out['G1'][n] = dict(uq=st(e_old), uq_ningbo=st(e_new), passed=bool(abs(e_new.mean()) < abs(e_old.mean())))
        # G2: UQ rows, leave one UQ person out of both
        uq = [x for x in R if x['dataset'] == 'uq']
        cache = {}
        eo, en = [], []
        for x in uq:
            if x['sid'] not in cache:
                cache[x['sid']] = (fit([r for r in uq_tr if r['sid'] != x['sid']], n), fit([r for r in tr if r['sid'] != x['sid']], n))
            co, cn = cache[x['sid']]
            eo.append(x['G'] - pred(co, [x])[0])
            en.append(x['G'] - pred(cn, [x])[0])
        so, sn = st(eo), st(en)
        out['G2'][n] = dict(uq=so, uq_ningbo=sn, n_persons=len(cache), passed=bool(sn['sd'] <= so['sd'] + TOL['G2']))
    # G4: Foot3D, B4 inputs as stored, truth = BG rule value
    tg = json.load(open(a.targets))['cases']
    truth = {c['sid']: c['truth'] for c in json.load(open(a.f3d_cases))}
    for n in PLANES:
        eo, en, ids = [], [], []
        for key, c in sorted(tg.items()):
            p = c['planes'].get(n) or {}
            sid = key.split('/')[-1]
            if p.get('G_hat') is None or sid not in truth:
                continue
            g = truth[sid][n]['rule']
            x = dict(W=p['W'], Hp=p['Hp'])
            eo.append(g - pred(out['coef'][n]['uq'], [x])[0])
            en.append(g - pred(out['coef'][n]['uq_ningbo'], [x])[0])
            ids.append(sid)
        so, sn = st(eo), st(en)
        out['G4'][n] = dict(uq=so, uq_ningbo=sn, cases=ids, passed=bool(sn['rms'] <= so['rms'] + TOL['G4']) if n == 'BG' else None, judged=n == 'BG')
    out['adopt_cloud_part'] = all(out['G1'][n]['passed'] and out['G2'][n]['passed'] for n in PLANES) and out['G4']['BG']['passed']
    return out


def report(o):
    L = ['# Ĝ 用 UQ + 宁波训练：G1、G2、G4 结果（分析方案判据）', '', f"训练集：UQ fBW {o['n_train']['uq']}，宁波 {o['n_train']['ningbo']}。误差 = 真值 − 预测，mm。", '',
         '| 平面 | UQ 版系数 a, b, c | UQ + 宁波版 |', '|---|---|---|']
    for n, c in o['coef'].items():
        L.append(f"| {n} | {', '.join(f'{v:.3f}' for v in c['uq'])} | {', '.join(f'{v:.3f}' for v in c['uq_ningbo'])} |")
    L += ['', '| 判据 | 平面 | UQ 版 偏差 / SD / RMS | UQ + 宁波版 偏差 / SD / RMS | 结果 |', '|---|---|---|---|---|']
    for g, lab in (('G1', 'G1 宁波（候选留一）'), ('G2', 'G2 UQ 留一'), ('G4', 'G4 Foot3D')):
        for n, v in o[g].items():
            res = '只报告' if v.get('passed') is None else ('过' if v['passed'] else '不过')
            L.append(f"| {lab} | {n} | {v['uq']['bias']:+.2f} / {v['uq']['sd']:.2f} / {v['uq']['rms']:.2f} (n {v['uq']['n']}) | "
                     f"{v['uq_ningbo']['bias']:+.2f} / {v['uq_ningbo']['sd']:.2f} / {v['uq_ningbo']['rms']:.2f} | {res} |")
    L += ['', f"云端三条（G1、G2、G4）{'全过，G3 交本机' if o['adopt_cloud_part'] else '未全过：保留 UQ 版，G3 不必再做'}。"]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--uq-truth', required=True)
    ap.add_argument('--ningbo-truth', required=True)
    ap.add_argument('--sim', nargs='+', required=True)
    ap.add_argument('--targets', required=True)
    ap.add_argument('--f3d-cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--coef-out', required=True)
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    o = run(a)
    json.dump(o, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    coef = dict(schema='ghat_coefficients/1', model='uq-nb-fbw-m1', form="G = a + b W + c Hp (W raw B4 width, Hp = H / ewz; E3 for BG, E1 for IG_GB, as deployed)",
                training='UQ fBW qc_ok (true W, Hp, G of the scans) + Ningbo 50 (closed STL, measurement.section_truth)',
                planes={n: dict(a=c['uq_ningbo'][0], b=c['uq_ningbo'][1], c=c['uq_ningbo'][2]) for n, c in o['coef'].items()},
                deployed={n: dict(a=c['uq'][0], b=c['uq'][1], c=c['uq'][2]) for n, c in o['coef'].items()},
                sigma_reg_candidate={n: o['G2'][n]['uq_ningbo']['sd'] for n in PLANES}, sigma_reg_deployed_same_recipe={n: o['G2'][n]['uq']['sd'] for n in PLANES})
    json.dump(coef, open(a.coef_out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    md = report(o)
    if a.report:
        open(a.report, 'w', encoding='utf-8').write(md)
    print(md)


if __name__ == '__main__':
    main()
