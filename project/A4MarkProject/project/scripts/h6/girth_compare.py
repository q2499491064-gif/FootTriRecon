"""H6 add-on check: Ningbo vs UQ sizes at equal FL and the transfer of the UQ girth regression R1 (true W, H'). Args: UQ truth.json (data repository derived/uq_foot), ningbo_truth.json."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..'))
from girth_regression_r2 import design, fit, loso_residuals
uq = json.load(open(sys.argv[1]))['scans']
f_ = [r for r in uq if r.get('qc_ok', True) and r['loading'] == 'fBW']
m_ = [r for r in uq if r.get('qc_ok', True) and r['loading'] == 'mBW']
nb = [r for r in json.load(open(sys.argv[2]))['scans'] if 'error' not in r]
print('n', len(f_), len(m_), len(nb), 'ningbo side check', sum(r['side_inferred'] == 'right' for r in nb))
def arr(sc, n):
    return dict(sid=np.array([r.get('pid', r['sid']) for r in sc]), W=np.array([r['planes'][n]['W'] for r in sc]), Hp=np.array([r['planes'][n]['Hp'] for r in sc]),
                G=np.array([r['planes'][n]['G'] for r in sc]), s=np.array([r['planes'][n]['s'] for r in sc]), FL=np.array([r['FL'] for r in sc]), FW=np.array([r['FW'] for r in sc]))
def ms(x): x = np.asarray(x, float); return f'{x.mean():.2f} ± {x.std(ddof=1):.2f}'
out = {}
print('\n## basic sizes (mean ± SD)')
for name, sc in (('UQ mBW', m_), ('UQ fBW', f_), ('Ningbo', nb)):
    FL = np.array([r['FL'] for r in sc]); FW = np.array([r['FW'] for r in sc]); IH = np.array([r['IH'] for r in sc]); BH = np.array([r['BH'] for r in sc])
    print(f'{name:8s} FL {ms(FL)} FW {ms(FW)} FW/FL {ms(FW/FL*100)} % IH/FL {ms(IH/FL*100)} % BH/FL {ms(BH/FL*100)} %')
# size-matched: regress FW, IH, BH on FL in UQ fBW, residual of Ningbo
print('\n## Ningbo minus UQ fBW at the same FL (UQ fBW linear fit on FL; mean residual of Ningbo ± SE; UQ residual SD)')
FLu = np.array([r['FL'] for r in f_]); FLn = np.array([r['FL'] for r in nb])
for k in ('FW', 'BW', 'IH', 'BH'):
    yu = np.array([r[k] for r in f_]); yn = np.array([r[k] for r in nb])
    A = np.c_[np.ones_like(FLu), FLu]; c = np.linalg.lstsq(A, yu, rcond=None)[0]
    rn = yn - (c[0] + c[1] * FLn); ru = yu - A @ c
    print(f'{k}: Ningbo residual {rn.mean():+.2f} ± {rn.std(ddof=1)/np.sqrt(len(rn)):.2f} (SD {rn.std(ddof=1):.2f}); UQ residual SD {ru.std(ddof=1):.2f}')
    out.setdefault('size_matched', {})[k] = dict(mean=float(rn.mean()), se=float(rn.std(ddof=1) / np.sqrt(len(rn))), sd=float(rn.std(ddof=1)), uq_sd=float(ru.std(ddof=1)))
print('\n## section shape s = G/(2(W+H\')) and R1 transfer, UQ fBW fit -> Ningbo (true W, H\')')
for n in ('BG', 'IG_GB'):
    df, dm, dn = arr(f_, n), arr(m_, n), arr(nb, n)
    print(f'{n}: s UQ mBW {ms(dm["s"])}  UQ fBW {ms(df["s"])}  Ningbo {ms(dn["s"])};  G Ningbo {ms(dn["G"])} W {ms(dn["W"])} Hp {ms(dn["Hp"])}')
    for mod in ('m1', 'm2', 'mFLFWH'):
        cf = fit(mod, design(mod, df['W'], df['Hp'], df['FL'], df['FW']), df['G'])
        e = design(mod, dn['W'], dn['Hp'], dn['FL'], dn['FW']) @ cf - dn['G']
        lf = loso_residuals(mod, df['sid'], df['W'], df['Hp'], df['G'], df['FL'], df['FW'])
        # joint fit UQ fBW + Ningbo, LOSO on Ningbo rows
        sid = np.r_[df['sid'], dn['sid']]; W = np.r_[df['W'], dn['W']]; Hp = np.r_[df['Hp'], dn['Hp']]; G = np.r_[df['G'], dn['G']]; FL = np.r_[df['FL'], dn['FL']]; FW = np.r_[df['FW'], dn['FW']]
        lj = loso_residuals(mod, sid, W, Hp, G, FL, FW)
        ljn, lju = lj[len(df['G']):], lj[:len(df['G'])]
        ln = loso_residuals(mod, dn['sid'], dn['W'], dn['Hp'], dn['G'], dn['FL'], dn['FW'])
        print(f'  {mod}: UQ fBW LOSO SD {lf.std(ddof=1):.2f} | UQ-fit -> Ningbo bias {e.mean():+.2f} SD {e.std(ddof=1):.2f} RMS {np.sqrt((e**2).mean()):.2f} | joint LOSO on Ningbo bias {ljn.mean():+.2f} SD {ljn.std(ddof=1):.2f}, on UQ SD {lju.std(ddof=1):.2f} | Ningbo-only LOSO SD {ln.std(ddof=1):.2f}')
        out.setdefault('r1', {}).setdefault(n, {})[mod] = dict(uq_loso_sd=float(lf.std(ddof=1)), transfer_bias=float(e.mean()), transfer_sd=float(e.std(ddof=1)), transfer_rms=float(np.sqrt((e**2).mean())),
                                                              joint_ningbo_bias=float(ljn.mean()), joint_ningbo_sd=float(ljn.std(ddof=1)), joint_uq_sd=float(lju.std(ddof=1)), ningbo_only_loso_sd=float(ln.std(ddof=1)))
json.dump(out, open('girth_compare.json', 'w'), indent=1)
