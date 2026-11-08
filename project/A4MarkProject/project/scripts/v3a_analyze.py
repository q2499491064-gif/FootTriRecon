"""v3 part A, step 3: the four-way comparison (A6), the criterion (A7), cross-domain probes, ablations and the A3 summary, from the runs of `v3a_runs.py` / `v3a_a3.py`.

Methods on the same renders (the unit of analysis is a run = scan x group x tier; all statistics are of the error = estimate - truth of the heel end point along the B4 axis, mm):
  sphere   the tangent sphere of B4 (the current B4), error -t_x
  shell    the end point by the specification's heights on the hull (the failed control)
  cand1    PPCA support-function prior + conditioning on the rear tangent rays (k by nested leave-one-subject-out)
  ridge, gp  candidate 2, regression of t_x on the B4 features
Intervals: jackknife+ from the leave-one-subject-out models (candidates 1 and 2); the same rule with a constant prediction for sphere and shell (their interval is est +- the
quantile of the other subjects' absolute errors).  Criterion (A7, per resolution tier, UQ fBW): |bias| <= 0.3 mm and SD <= 0.8 mm of cand1.

    python scripts/v3a_analyze.py --data <data repo> --runs <dir of v3a_runs> --a3 <dir of v3a_a3> --out <dir> [--workers 4] [--stages main cross ablate a3]
"""
import argparse
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):          # the folds are small: BLAS threads of forked workers only fight over the cores
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import v3a_models as M  # noqa: E402
import v3a_render as R  # noqa: E402
from direct_measure import heel_support as HS  # noqa: E402

N_BOOT = 2000
SEED = 0
CRIT_BIAS, CRIT_SD = 0.3, 0.8


def metrics(err, subjects=None):
    """Bias, SD, MAE, maximum, 95% limits of agreement, and subject-bootstrap 95% intervals of bias and SD."""
    err = np.asarray(err, float)
    ok = np.isfinite(err)
    e = err[ok]
    if len(e) < 3:
        return dict(n=int(len(e)))
    out = dict(n=int(len(e)), n_missing=int((~ok).sum()), bias=float(e.mean()), sd=float(e.std(ddof=1)), mae=float(np.abs(e).mean()), max_abs=float(np.abs(e).max()),
               loa_lo=float(e.mean() - 1.96 * e.std(ddof=1)), loa_hi=float(e.mean() + 1.96 * e.std(ddof=1)), rmse=float(np.sqrt(np.mean(e ** 2))),
               share_within_1mm=float(np.mean(np.abs(e) <= 1.0)), p95_abs=float(np.quantile(np.abs(e), 0.95)))
    if subjects is not None:
        s = np.asarray(subjects)[ok]
        uniq = sorted(set(s))
        idx = {u: np.flatnonzero(s == u) for u in uniq}
        rng = np.random.default_rng(SEED)
        b, d = [], []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(uniq), len(uniq))
            x = e[np.concatenate([idx[uniq[j]] for j in pick])]
            b.append(x.mean())
            d.append(x.std(ddof=1))
        out.update(bias_ci95=[float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], sd_ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))])
    return out


def coverage(y, lo, hi):
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y)
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else None


def baseline_intervals(pred, y, subjects, alpha):
    """Jackknife+ with a constant (training-free) prediction: pred +- the (1 - alpha) quantile rank of the other subjects' absolute errors."""
    subjects = np.asarray(subjects)
    lo, hi = np.full(len(y), np.nan), np.full(len(y), np.nan)
    res = np.abs(pred - y)
    for s in sorted(set(subjects)):
        m = subjects == s
        other = res[~m & np.isfinite(res)]
        n = len(other)
        if n < 10:
            continue
        k = min(int(np.ceil((1 - alpha) * (n + 1))), n)
        q = np.sort(other)[k - 1]
        lo[m], hi[m] = pred[m] - q, pred[m] + q
    return lo, hi


def evaluate_set(runs, groups, cfg, workers, nested=True, k_fixed=None, with_cand2=True):
    """Run both candidates leave-one-subject-out on the runs of one set and tier -> table dict of arrays."""
    t0 = time.time()
    subj = np.array([r['subject'] for r in runs])
    y = np.array([r['y'] for r in runs])
    out1, have = M.run_cand1(runs, groups, cfg, workers=workers, nested=nested, k_fixed=k_fixed)
    t1 = time.time() - t0
    out2 = M.run_cand2(runs, workers) if with_cand2 else [None] * len(runs)
    g = lambda lst, key: np.array([(d.get(key, np.nan) if d else np.nan) for d in lst], float)                # noqa: E731
    sph_pred = np.zeros(len(runs))
    shell_pred = np.array([(np.array(r['rec']['spec_pternion'][:2]) - np.array(r['rec']['sphere_pternion'][:2])) @ np.array(r['rec']['axis_b4']) / np.linalg.norm(r['rec']['axis_b4'])
                           for r in runs])
    T = dict(subject=subj.tolist(), group=[r['group'] for r in runs], y=y, sphere=sph_pred, shell=shell_pred, c1=g(out1, 'est'), c1_sd=g(out1, 'sd'), c1_k=g(out1, 'k'),
             ridge=g(out2, 'ridge'), gp=g(out2, 'gp'), gp_sd=g(out2, 'gp_sd'))
    for a in ('90', '95'):
        T[f'c1_lo{a}'], T[f'c1_hi{a}'] = g(out1, f'lo{a}'), g(out1, f'hi{a}')
        for nm in ('ridge', 'gp'):
            T[f'{nm}_lo{a}'], T[f'{nm}_hi{a}'] = g(out2, f'{nm}_lo{a}'), g(out2, f'{nm}_hi{a}')
        for nm, pred in (('sphere', sph_pred), ('shell', shell_pred)):
            T[f'{nm}_lo{a}'], T[f'{nm}_hi{a}'] = baseline_intervals(pred, y, subj, 1.0 - int(a) / 100.0)
    T['seconds'] = dict(cand1=t1, total=time.time() - t0)
    T['flags'] = [r['rec']['flags'] for r in runs]
    T['axis_err_deg'] = np.array([r['rec']['axis_err_deg'] for r in runs])
    return T


METHODS = ('sphere', 'shell', 'c1', 'ridge', 'gp')


def summarise(T):
    """Metrics and coverage of every method of an evaluated table."""
    subj, y = np.array(T['subject']), np.asarray(T['y'], float)
    out = {}
    for m in METHODS:
        err = np.asarray(T[m], float) - y
        d = metrics(err, subj)
        for a in ('90', '95'):
            d[f'coverage{a}'] = coverage(y, T[f'{m}_lo{a}'], T[f'{m}_hi{a}'])
            lo, hi = np.asarray(T[f'{m}_lo{a}'], float), np.asarray(T[f'{m}_hi{a}'], float)
            ok = np.isfinite(lo) & np.isfinite(hi)
            d[f'width{a}_median'] = float(np.median((hi - lo)[ok])) if ok.any() else None
        out[m] = d
    sd_post = np.asarray(T['c1_sd'], float)
    ok = np.isfinite(sd_post) & np.isfinite(T['c1'])
    z = (np.asarray(T['c1'], float) - y)[ok] / sd_post[ok]
    out['c1']['posterior_sd_median'] = float(np.median(sd_post[ok])) if ok.any() else None
    out['c1']['posterior_cover95'] = float(np.mean(np.abs(z) <= 1.96)) if ok.any() else None
    ks = np.asarray(T['c1_k'], float)
    out['c1']['k_counts'] = {int(k): int(np.sum(ks == k)) for k in sorted(set(ks[np.isfinite(ks)]))}
    out['c1']['k_modal'] = int(max(out['c1']['k_counts'], key=out['c1']['k_counts'].get)) if out['c1']['k_counts'] else None
    return out


def verdict(summary):
    c = summary['c1']
    ok = c['n'] >= 3 and abs(c['bias']) <= CRIT_BIAS and c['sd'] <= CRIT_SD
    return dict(pass_=bool(ok), bias=c['bias'], sd=c['sd'], bias_ok=bool(abs(c['bias']) <= CRIT_BIAS), sd_ok=bool(c['sd'] <= CRIT_SD), n=c['n'], bias_ci95=c.get('bias_ci95'), sd_ci95=c.get('sd_ci95'),
                criterion=dict(bias=CRIT_BIAS, sd=CRIT_SD))


def save_table(T, path):
    json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in T.items()}, open(path, 'w'), default=float)


# --------------------------------------------------------------------------------------------------------------------------------------------------- stages

def stage_main(args, groups):
    res = {}
    for kind in args.kinds:
        runs_all, n_err = M.load_runs(args.runs, args.tag, kind, groups)
        for tier in ('frame', 'rect'):
            runs = [r for r in runs_all if r['tier'] == tier]
            if not runs:
                continue
            fn = os.path.join(args.out, f'table_{args.tag}_{kind}_{tier}.json')
            if os.path.exists(fn) and not args.force:
                T = json.load(open(fn))
            else:
                print(f'main {kind} {tier}: {len(runs)} runs, {len({r["subject"] for r in runs})} subjects', flush=True)
                # the criterion set UQ fBW gets the nested leave-one-subject-out (k chosen inside, jackknife+ intervals); the report-only sets use the modal k of UQ fBW and plain leave-one-subject-out
                nested = kind == 'uq_fBW'
                k_fixed = None if nested else res[f'uq_fBW/{tier}']['summary']['c1']['k_modal']
                T = evaluate_set(runs, groups, M.Cfg(), args.workers, nested=nested, k_fixed=k_fixed)
                save_table(T, fn)
            S = summarise(T)
            res[f'{kind}/{tier}'] = dict(summary=S, n_runs=len(runs), n_subjects=len({r['subject'] for r in runs}), n_run_errors=n_err, verdict=verdict(S) if kind == 'uq_fBW' else None)
            print(kind, tier, {m: (round(S[m]['bias'], 2), round(S[m]['sd'], 2)) for m in METHODS if 'bias' in S[m]}, flush=True)
    json.dump(res, open(os.path.join(args.out, f'summary_{args.tag}.json'), 'w'), indent=1, default=float)
    return res


def stage_cross(args, groups):
    """Cross-domain: train on UQ fBW, test on Foot3D (A and Multiview) and the reverse; k fixed to the modal k of the nested runs of the training domain."""
    summ = json.load(open(os.path.join(args.out, f'summary_{args.tag}.json')))
    res = {}
    load = lambda kind: M.load_runs(args.runs, args.tag, kind, groups)[0]                                  # noqa: E731
    sets = {k: load(k) for k in ('uq_fBW', 'uq_mBW', 'f3d_A', 'f3d_mv')}
    for tier in ('frame', 'rect'):
        sel = lambda kind: [r for r in sets[kind] if r['tier'] == tier]                                    # noqa: E731
        f3d = sel('f3d_A') + sel('f3d_mv')
        for name, tr, te, kref in (('uq_fBW->f3d', sel('uq_fBW'), f3d, 'uq_fBW'), ('f3d->uq_fBW', f3d, sel('uq_fBW'), 'f3d_A'), ('uq_fBW->uq_mBW', sel('uq_fBW'), sel('uq_mBW'), 'uq_fBW'),
                                   ('uq_mBW->uq_fBW', sel('uq_mBW'), sel('uq_fBW'), 'uq_mBW')):
            k = summ.get(f'{kref}/{tier}', {}).get('summary', {}).get('c1', {}).get('k_modal') or 5
            out = M.train_test_cand1(tr, te, groups, M.Cfg(), k)
            y = np.array([o['y'] for o in out])
            est = np.array([o['est'] for o in out])
            subj = np.array([r['subject'] for r in te])
            d = dict(k=k, n_train=len(tr), n_test=len(te), cand1=metrics(est - y, subj), sphere=metrics(-y, subj),
                     shell=metrics(np.array([(np.array(r['rec']['spec_pternion'][:2]) - np.array(r['rec']['sphere_pternion'][:2])) @ np.array(r['rec']['axis_b4']) for r in te]) - y, subj))
            Xtr, ytr = np.stack([M.features(r['rec']) for r in tr]), np.array([r['y'] for r in tr])
            Xte = np.stack([M.features(r['rec']) for r in te])
            fr = M.fit_ridge(Xtr, ytr, 10.0)
            d['ridge_alpha10'] = metrics(fr(Xte) - y, subj)
            if name.startswith('uq_fBW->f3d'):                      # per set breakdown of the Foot3D rows
                kinds = np.array(['mv' if r['subject'].startswith('mv') else 'A' for r in te])
                d['by_set'] = {s: dict(cand1=metrics((est - y)[kinds == s], subj[kinds == s]), sphere=metrics(-y[kinds == s], subj[kinds == s])) for s in ('A', 'mv') if (kinds == s).any()}
            res[f'{name}/{tier}'] = d
            print('cross', name, tier, 'cand1', round(d['cand1'].get('bias', np.nan), 2), round(d['cand1'].get('sd', np.nan), 2), flush=True)
    json.dump(res, open(os.path.join(args.out, 'cross_domain.json'), 'w'), indent=1, default=float)
    return res


def plain_loo(runs, groups, cfg, k, workers):
    out, have = M.run_cand1(runs, groups, cfg, workers=workers, nested=False, k_fixed=k)
    y = np.array([r['y'] for r in runs])
    est = np.array([o['est'] if o else np.nan for o in out])
    return metrics(est - y, [r['subject'] for r in runs]), est


def stage_ablate(args, groups):
    """Ablations of candidate 1 on UQ fBW: segment length, ground constraint, top view, resolution (both tiers), and on the render variants (noise, cone, correlation length)."""
    summ = json.load(open(os.path.join(args.out, f'summary_{args.tag}.json')))
    res = {}
    runs_all, _ = M.load_runs(args.runs, args.tag, 'uq_fBW', groups)
    for tier in ('frame', 'rect'):
        runs = [r for r in runs_all if r['tier'] == tier]
        k = summ[f'uq_fBW/{tier}']['summary']['c1']['k_modal']
        for name, cfg in (('baseline', M.Cfg()), ('seg8', M.Cfg(seg_mm=8.0)), ('seg25', M.Cfg(seg_mm=25.0)), ('ground_off', M.Cfg(free_z=True)), ('top_on', M.Cfg(use_top=True)),
                          ('no_cap_top', M.Cfg(cap_top=False)), ('noise_model_0.5', M.Cfg(noise_px=0.5)), ('noise_model_2', M.Cfg(noise_px=2.0)), ('thin_x2', M.Cfg(thin=2.0)), ('thin_half', M.Cfg(thin=0.5))):
            m, _ = plain_loo(runs, groups, cfg, k, args.workers)
            res[f'{tier}/{name}'] = dict(k=k, **m)
            print('ablate', tier, name, round(m.get('bias', np.nan), 2), round(m.get('sd', np.nan), 2), flush=True)
    # render variants on subsets: the main runs restricted to the same scans give the matching baseline
    for tag, kw in (('abl_noise0.5', dict(noise_px=0.5)), ('abl_noise2', dict(noise_px=2.0)), ('abl_cone', dict(use_top=False)), ('abl_cone', dict(use_top=True)), ('abl_corr3.75', dict())):
        d = os.path.join(args.runs, tag, 'uq_fBW')
        if not os.path.isdir(d):
            continue
        sub, _ = M.load_runs(args.runs, tag, 'uq_fBW', groups)
        subjects = {r['subject'] for r in sub}
        for tier in ('frame', 'rect'):
            rv = [r for r in sub if r['tier'] == tier]
            rb = [r for r in runs_all if r['tier'] == tier and r['subject'] in subjects]
            k = summ[f'uq_fBW/{tier}']['summary']['c1']['k_modal']
            for lab, rr, extra in (('variant', rv, kw), ('main_same_scans', rb, {})):
                cfg = M.Cfg(**extra)
                m, _ = plain_loo(rr, groups, cfg, k, args.workers)
                res[f'{tag}{"+top" if kw.get("use_top") else ""}/{tier}/{lab}'] = dict(k=k, n_subjects=len({r["subject"] for r in rr}), **m)
                print('ablate', tag, tier, lab, round(m.get('bias', np.nan), 2), round(m.get('sd', np.nan), 2), flush=True)
    json.dump(res, open(os.path.join(args.out, 'ablations.json'), 'w'), indent=1, default=float)
    return res


def stage_a3(args):
    """Summary of the A3 files: heights of the edge generators, grazing angles, pternion on the edge, camera position along the axis."""
    res = {}
    for kind in args.kinds:
        d = os.path.join(args.a3, kind)
        if not os.path.isdir(d):
            continue
        rows = []
        for fn in sorted(os.listdir(d)):
            j = json.load(open(os.path.join(d, fn)))
            if 'error' in j:
                continue
            for r in j['renders']:
                for vname, v in r['views'].items():
                    rows.append(dict(mesh=j['mesh'], group=r['group'], view=vname, **v, pz=r['pternion_z'], FL=r['FL']))
        if not rows:
            continue
        g = lambda k: np.array([(x.get(k) if x.get(k) is not None else np.nan) for x in rows], float)         # noqa: E731
        zmed, zmin, zp10, delta, on_edge, ang, edist = g('z_median'), g('z_min'), g('z_p10'), g('delta_mm'), g('on_edge'), g('angle_deg'), g('edge_dist_mm')
        ok = np.isfinite(zmed)
        bins = [(-1e9, -50.0), (-50.0, -15.0), (-15.0, 15.0), (15.0, 50.0), (50.0, 100.0), (100.0, 1e9)]
        by = {}
        for lo, hi in bins:
            m = (delta >= lo) & (delta < hi) & ok
            if m.sum():
                by[f'{lo:g}..{hi:g}'] = dict(n=int(m.sum()), z_median_median=float(np.median(zmed[m])), z_p10_median=float(np.median(zp10[m])), z_min_median=float(np.median(zmin[m])),
                                             on_edge=float(np.mean(on_edge[m])), angle_median=float(np.median(ang[m])))
        from scipy.stats import spearmanr
        rho, p = spearmanr(delta[ok], zmed[ok])
        # per render (both side views): is the pternion on the edge of any view
        key = {}
        for x in rows:
            key.setdefault((x['mesh'], x['group']), []).append(x['on_edge'])
        res[kind] = dict(n_views=int(len(rows)), n_renders=len(key), z_median=dict(median=float(np.median(zmed[ok])), q25=float(np.quantile(zmed[ok], 0.25)), q75=float(np.quantile(zmed[ok], 0.75))),
                         z_p10=dict(median=float(np.nanmedian(zp10))), z_min=dict(median=float(np.nanmedian(zmin))),
                         share_median_in_18_35=float(np.mean((zmed[ok] >= 18) & (zmed[ok] <= 35))), share_p10_in_18_35=float(np.mean((zp10[np.isfinite(zp10)] >= 18) & (zp10[np.isfinite(zp10)] <= 35))),
                         pternion_on_edge_view=float(np.nanmean(on_edge)), pternion_on_edge_any_view=float(np.mean([any(v) for v in key.values()])), edge_dist_mm_median=float(np.nanmedian(edist)),
                         angle_deg=dict(median=float(np.nanmedian(ang)), q05=float(np.nanquantile(ang, 0.05)), q95=float(np.nanquantile(ang, 0.95))), delta_mm=dict(median=float(np.nanmedian(delta)),
                                                                                                                                                    q05=float(np.nanquantile(delta, 0.05)), q95=float(np.nanquantile(delta, 0.95))),
                         spearman_z_median_vs_delta=dict(rho=float(rho), p=float(p)), by_delta=by, pternion_z_median=float(np.nanmedian(g('pz'))))
        print('a3', kind, res[kind]['z_median'], res[kind]['pternion_on_edge_any_view'], flush=True)
    json.dump(res, open(os.path.join(args.out, 'a3_summary.json'), 'w'), indent=1, default=float)
    return res


def stage_prior(args, groups):
    """Training sets of the priors for the real-photograph probe (`v3a_real_check.py`): the support functions of every UQ fBW render of a tier and the k (modal of the nested runs)."""
    summ = json.load(open(os.path.join(args.out, f'summary_{args.tag}.json')))
    runs_all, _ = M.load_runs(args.runs, args.tag, 'uq_fBW', groups)
    for tier in ('frame', 'rect'):
        runs = [r for r in runs_all if r['tier'] == tier and 'h' in r['arr']]
        k = int(summ[f'uq_fBW/{tier}']['summary']['c1']['k_modal'])
        H = np.stack([r['arr']['h'] for r in runs]).astype(np.float32)
        fn = os.path.join(args.out, f'prior_uq_fBW_{tier}.npz')
        np.savez_compressed(fn, H=H, k=k, source=f'UQ fBW renders, tier {tier}, {len(runs)} runs of {len({r["subject"] for r in runs})} scans, seed 0, k = modal k of the nested leave-one-subject-out')
        print('prior', tier, H.shape, 'k', k, os.path.getsize(fn) // 1024, 'kB', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--a3', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--kinds', nargs='+', default=['uq_fBW', 'uq_mBW', 'f3d_A', 'f3d_mv'])
    ap.add_argument('--stages', nargs='+', default=['main', 'cross', 'ablate', 'a3', 'prior'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    groups = R.load_groups(args.data)
    if 'main' in args.stages:
        stage_main(args, groups)
    if 'cross' in args.stages:
        stage_cross(args, groups)
    if 'ablate' in args.stages:
        stage_ablate(args, groups)
    if 'a3' in args.stages and args.a3:
        stage_a3(args)
    if 'prior' in args.stages:
        stage_prior(args, groups)


if __name__ == '__main__':
    main()
