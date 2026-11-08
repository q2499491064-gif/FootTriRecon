import json, glob, numpy as np, sys
rows = [json.load(open(p)) for p in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else 'out') + '/*__*.json'))]
ORDER = ['foot3d_mv', 'uq_mBW', 'uq_fBW', 'ningbo', 'p01']
KEYS = ['t2p_mean', 'p2t_mean', 'chamfer', 'signed_mean', 'dFL', 'dFW', 'heel_d', 'toe_d', 'dH50', 'dH70', 'dH90']
REG = ['heel_all', 'mid_dorsum', 'mid_side', 'fore_dorsum', 'fore_side', 'toe_dorsum', 'toe_side']
def stat(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return (float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float('nan'), len(x))
res = {}
for ds in ORDER:
    R = [r for r in rows if r['dataset'] == ds]
    if not R: continue
    d = dict(n=len(R), side_mismatch=[r['name'] for r in R if not r['side_ok']], FL_target=stat([r['eval']['sizes_target']['FL'] for r in R]))
    for k in KEYS: d[k] = stat([r['eval'][k] for r in R])
    for g in REG:
        d['abs_' + g] = stat([r['eval']['regions'].get(g, {}).get('absd', np.nan) for r in R])
        d['sgn_' + g] = stat([r['eval']['regions'].get(g, {}).get('signed', np.nan) for r in R])
    d['latent_norm'] = stat([np.linalg.norm(r['params']['shape']) for r in R])
    d['scale'] = [stat([r['params']['s'][i] for r in R]) for i in range(3)]
    res[ds] = d
json.dump(res, open((sys.argv[2] if len(sys.argv) > 2 else 'summary.json'), 'w'), indent=1)
def fmt(s): return f'{s[0]:+.2f}±{s[1]:.2f}' if np.isfinite(s[1]) else f'{s[0]:+.2f}'
cols = ['n'] + KEYS + ['abs_' + g for g in REG] + ['sgn_' + g for g in REG]
print('metric'.ljust(18) + ''.join(ds.rjust(15) for ds in res))
for c in cols:
    print(c.ljust(18) + ''.join((str(res[ds][c]) if c == 'n' else fmt(res[ds][c])).rjust(15) for ds in res))
for ds in res: print(ds, 'side mismatch', res[ds]['side_mismatch'], 'FL', fmt(res[ds]['FL_target']), 'latent', fmt(res[ds]['latent_norm']))
