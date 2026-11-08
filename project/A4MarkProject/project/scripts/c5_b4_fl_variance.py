"""Where does the capture-to-capture spread of the B4 foot length (C5, 12 groups, 4 feet) come from?  CPU only; reads the B4 outputs already in the data repository.

Within-foot spread = pooled (df-weighted) SD of the groups of one person and side.  Each group is a different sitting, so the spread contains real posture changes (toe flexion,
ankle angle, weight on the foot) next to the measurement noise: an upper bound of the noise of B4.  Pure measurement noise needs the v6 truth capture (same stance, >= 3 groups, foot not moved).

Sections (all numbers pooled; the per-group table goes to --json):
  1  FL = Dc + rho_h + rho_t  (distance of the two sphere centres along the axis + the two radii): variance and covariance shares within the foot
  2  which end moves when the reading changes (same photos, other silhouettes): heel and toe end positions in the common paper frame, SAM -> refined SAM / FIND-mesh silhouettes
  3  what the Monte Carlo of one group says about the spread between captures: the components that differ from capture to capture (pose, plane, contour, mask, height) against the
     ones that are shared by all captures of one zoom class (focal length, block scale)
  4  the same photos measured with other silhouettes / methods: FOCUS masks, SAM masks, refined SAM masks, FIND-mesh silhouettes in the same cameras, the FIND chain itself: SD and
     the correlation of the capture-to-capture deviations (what is common to two readings of the same photos is not mask noise)
  5  SAM mask quality (low-score views, share of the FIND mesh inside the mask, ...) against the deviation: within-foot regression with a permutation p
  6  relation of the deviation to descriptors of the capture: camera elevation / distance / azimuth, rays per view, sphere radii and tangency, heel and toe sphere height
  7  averaging over k captures (k = 1..4), with the assumption (independent captures) checked against the deviations
  8  (with --views) leave-one-view-out lengths and the hull-only length: what each view pulls, hull against sphere model, pull against camera geometry and SAM low-score views

    python scripts/c5_b4_fl_variance.py --data <FootTriRecon-data> [--out report.md] [--json per_group.json]
"""
import argparse
import itertools
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

VARIANTS = (('sam', 'B4 SAM masks'), ('sam_ref', 'B4 refined SAM masks'), ('mesh_diag', 'B4 on FIND-mesh silhouettes'))
VIEWS = ('top', 'medial', 'lateral')
A4_HALF = np.array([105.0, 148.5, 0.0])
V1_GROUPS = ('people1/leftfoot/leftfoot3', 'people1/leftfoot/leftfoot4', 'people1/rightfoot/rightfoot3')


def foot_of(g):
    return g.rsplit('/', 1)[0]


def load_b4(data, name):
    return json.load(open(os.path.join(data, 'derived/c5/b4', name, 'direct_measurements.json')))


def point_groups(d, q='FL'):
    return [g for g, r in d.items() if 'direct' in r and not r['direct'][q]['bounds_only']]


def within(groups, val):
    """df-weighted pooled within-foot SD of val(g) over `groups`, df, and the per-group deviation from the foot mean."""
    feet = {}
    for g in groups:
        feet.setdefault(foot_of(g), []).append(g)
    ss, df, dev = 0.0, 0, {}
    for f, gs in feet.items():
        if len(gs) < 2:
            continue
        x = np.array([val(g) for g in gs], float)
        ss += float(((x - x.mean()) ** 2).sum())
        df += len(gs) - 1
        for g, v in zip(gs, x - x.mean()):
            dev[g] = float(v)
    return (float(np.sqrt(ss / df)) if df else float('nan')), df, dev


def pooled_cov(groups, a, b):
    feet = {}
    for g in groups:
        feet.setdefault(foot_of(g), []).append(g)
    s, df = 0.0, 0
    for f, gs in feet.items():
        if len(gs) < 2:
            continue
        x = np.array([a(g) for g in gs], float)
        y = np.array([b(g) for g in gs], float)
        s += float(((x - x.mean()) * (y - y.mean())).sum())
        df += len(gs) - 1
    return s / df if df else float('nan')


def sd_ci(sd, df, level=0.95):
    """Confidence interval of a standard deviation estimated with df degrees of freedom (chi-square)."""
    from scipy.stats import chi2
    if not df:
        return float('nan'), float('nan')
    a = (1 - level) / 2
    return float(sd * np.sqrt(df / chi2.ppf(1 - a, df))), float(sd * np.sqrt(df / chi2.ppf(a, df)))


def within_regression(groups, y, x, n_perm_cap=200000):
    """Within-foot regression of y on x (both centred per foot): slope, residual within-foot SD, share of the within-foot variance explained, and the exact / sampled permutation
    p of |slope| (x permuted within the feet)."""
    feet = {}
    for g in groups:
        feet.setdefault(foot_of(g), []).append(g)
    feet = {f: gs for f, gs in feet.items() if len(gs) >= 2}
    Y = [np.array([y(g) for g in gs], float) for gs in feet.values()]
    X = [np.array([x(g) for g in gs], float) for gs in feet.values()]
    Yc = [v - v.mean() for v in Y]
    df = sum(len(v) - 1 for v in Y)

    def slope(Xs):
        Xc = [v - v.mean() for v in Xs]
        sxx = sum(float((v ** 2).sum()) for v in Xc)
        return (sum(float((a * b).sum()) for a, b in zip(Xc, Yc)) / sxx) if sxx > 0 else 0.0
    b = slope(X)
    res = sum(float(((yc - b * (xv - xv.mean())) ** 2).sum()) for yc, xv in zip(Yc, X))
    tot = sum(float((yc ** 2).sum()) for yc in Yc)
    perms = [list(itertools.permutations(range(len(v)))) for v in X]
    n_all = int(np.prod([len(p) for p in perms]))
    obs = abs(b)
    if n_all <= n_perm_cap:
        cnt = 0
        for combo in itertools.product(*perms):
            cnt += abs(slope([v[list(c)] for v, c in zip(X, combo)])) >= obs - 1e-12
        pval = cnt / n_all
    else:
        rng = np.random.default_rng(0)
        cnt = sum(abs(slope([rng.permutation(v) for v in X])) >= obs - 1e-12 for _ in range(20000))
        pval = (cnt + 1) / 20001
    return dict(slope=float(b), resid_sd=float(np.sqrt(res / max(df - 1, 1))), sd_before=float(np.sqrt(tot / df)), explained=float(1 - res / tot), p=float(pval), df=df, n_perm=n_all)


def axis_of(r):
    return np.array(r['direct']['axis'], float)


def terms(r):
    """Dc, rho_h, rho_t, and the positions along the axis of pternion, acropodion, mean(M1, M5)."""
    L = r['direct']
    ax = np.array(L['axis'], float)
    pt = np.array(L['landmarks3d']['pternion'][:2], float)
    ac = np.array(L['landmarks3d']['acropodion'][:2], float)
    rh, rt = L['heel_model']['radius'], L['toe_model']['radius']
    fl = float((ac - pt) @ ax)
    return dict(FL=fl, Dc=fl - rh - rt, rh=rh, rt=rt, s_heel=float(pt @ ax), s_toe=float(ac @ ax))


def camera_geometry(data, g, L):
    """Elevation (deg), distance (mm) and azimuth from the foot axis (deg, toe side = 0) of each camera as seen from the heel and the toe sphere centres."""
    cams = json.load(open(os.path.join(data, 'derived/c5/b4_inputs/cameras.json')))['cameras'][g]
    ax = np.array(L['axis'], float)
    out = {}
    for v in VIEWS:
        C = np.array(cams[v]['camera_center_mm'], float) + A4_HALF
        row = {}
        for nm, p in (('heel', L['landmarks3d']['pternion']), ('toe', L['landmarks3d']['acropodion'])):
            p = np.array(p, float)
            d = C - p
            hor = float(np.hypot(d[0], d[1]))
            az = float(np.degrees(np.arctan2(d[:2] @ np.array([-ax[1], ax[0]]), d[:2] @ ax)))
            row[nm] = dict(elev=float(np.degrees(np.arctan2(d[2], hor))), dist=float(np.linalg.norm(d)), az=az)
        out[v] = row
    return out


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--json', default=None)
    ap.add_argument('--views', default=None, help='output directory of c5_b4_fl_views.py (leave-one-view-out and hull-only lengths): adds section 8')
    a = ap.parse_args()
    D = {k: load_b4(a.data, k) for k, _ in VARIANTS}
    base = D['sam']
    pg = point_groups(base)
    npg = [g for g in pg if g not in V1_GROUPS]
    L = ['# Capture-to-capture spread of the B4 foot length on C5: where it comes from', '',
         f'{len(base)} development groups, {len(pg)} with a B4 point estimate of FL (people1/leftfoot2 is bounds-only); {len(npg)} without the three groups on the v1 chain.  '
         'Within-foot SD = pooled over the feet with >= 2 groups, df-weighted.  One group = one sitting, so the spread contains real posture changes: it is an upper bound of the measurement noise.', '']
    rec = {g: {} for g in pg}
    # ---------------------------------------------------------------- 1 and 2 decompositions
    T = {g: terms(base[g]) for g in pg}
    L += ['## 1  FL = Dc + rho_h + rho_t (SAM masks, the B4 estimate)', '',
          'Dc = distance of the heel and toe sphere centres along the axis, rho_h / rho_t = the radii.  FL = pternion -> acropodion = (toe centre + rho_t) - (heel centre - rho_h).  '
          'Within-foot SD of each term and covariances (pooled, df-weighted).', '',
          '| scope | df | SD FL | SD Dc | SD rho_h | SD rho_t | cov(Dc,rho_h) | cov(Dc,rho_t) | cov(rho_h,rho_t) |', '|---|---|---|---|---|---|---|---|---|']
    for lab, gs in (('all point groups', pg), ('without the v1 groups', npg)):
        sd, df, _ = within(gs, lambda g: T[g]['FL'])
        v = {k: within(gs, lambda g, k=k: T[g][k])[0] for k in ('Dc', 'rh', 'rt')}
        c = {(x, y): pooled_cov(gs, lambda g, x=x: T[g][x], lambda g, y=y: T[g][y]) for x, y in (('Dc', 'rh'), ('Dc', 'rt'), ('rh', 'rt'))}
        L.append(f"| {lab} | {df} | {sd:.2f} | {v['Dc']:.2f} | {v['rh']:.2f} | {v['rt']:.2f} | {c[('Dc', 'rh')]:+.2f} | {c[('Dc', 'rt')]:+.2f} | {c[('rh', 'rt')]:+.2f} |")
    L += ['', 'The terms are each noisier than their sum and trade against each other (negative covariance of the centre distance with both radii): a smaller sphere further out gives nearly the same contour tangent.  '
          'The end position that matters (centre -/+ radius) is better determined than the centre or the radius alone, and still moves by about the within-foot SD of FL.', '']
    # ---------------------------------------------------------------- 2 which end moves between readings
    L += ['## 2  Which end moves when the reading of the same photos changes', '',
          'The absolute end positions of different captures cannot be compared (the foot sits somewhere else on the paper each time, the metatarsal stations are no reference: the widest-point station wanders over 40-80 mm), so the end split is taken '
          'between two readings of the same capture, in the common paper frame, along the axis of the first reading: delta = reading B - reading A of the heel end (pternion) and of the toe end (acropodion), mm.', '',
          '| A -> B | n | mean delta FL | SD delta FL | mean delta heel end | SD | mean delta toe end | SD | corr(heel, toe) | share of var(delta FL): heel / toe / 2 cov |', '|---|---|---|---|---|---|---|---|---|---|']
    ends = {}
    for k, lab in VARIANTS:
        d = D[k]
        for g in pg:
            if g in d and 'direct' in d[g] and not d[g]['direct']['FL']['bounds_only']:
                ends.setdefault(k, {})[g] = d[g]
    for kb in ('sam_ref', 'mesh_diag'):
        gs = [g for g in pg if g in ends.get('sam', {}) and g in ends.get(kb, {})]
        dh, dt, df_ = [], [], []
        for g in gs:
            ax = axis_of(ends['sam'][g])
            la, lb = ends['sam'][g]['direct']['landmarks3d'], ends[kb][g]['direct']['landmarks3d']
            dh.append(float((np.array(lb['pternion'][:2]) - np.array(la['pternion'][:2])) @ ax))
            dt.append(float((np.array(lb['acropodion'][:2]) - np.array(la['acropodion'][:2])) @ ax))
            df_.append(dt[-1] - dh[-1])
        dh, dt, df_ = map(np.array, (dh, dt, df_))
        v = df_.var(ddof=1)
        L.append(f"| SAM -> {dict(VARIANTS)[kb]} | {len(gs)} | {df_.mean():+.2f} | {df_.std(ddof=1):.2f} | {dh.mean():+.2f} | {dh.std(ddof=1):.2f} | {dt.mean():+.2f} | {dt.std(ddof=1):.2f} | "
                 f"{np.corrcoef(dh, dt)[0, 1]:+.2f} | {dh.var(ddof=1) / v:.0%} / {dt.var(ddof=1) / v:.0%} / {-2 * np.cov(dh, dt)[0, 1] / v:+.0%} |")
        rec[f'_ends_sam_to_{kb}'] = dict(groups=gs, heel=dh.tolist(), toe=dt.tolist())
    L.append('')
    # ---------------------------------------------------------------- 3 Monte Carlo expectation
    comp = {g: base[g]['direct']['FL']['sigma_components'] for g in pg}
    cap = ('pose', 'plane', 'contour', 'mask', 'height')
    com = ('focal', 'block_scale')
    mean_c = {k: float(np.mean([comp[g]['shared' if k in ('focal', 'pose', 'plane', 'block_scale') else 'nonshared'][k] for g in pg])) for k in cap + com}
    exp_cap = float(np.sqrt(np.mean([sum(comp[g]['shared' if k in ('focal', 'pose', 'plane', 'block_scale') else 'nonshared'][k] ** 2 for k in cap) for g in pg])))
    exp_all = float(np.sqrt(np.mean([comp[g]['shared']['rss'] ** 2 + comp[g]['nonshared']['rss'] ** 2 for g in pg])))
    exp_mc = float(np.sqrt(np.mean([base[g]['direct']['FL']['sigma_mc'] ** 2 for g in pg])))
    obs, df_obs, _ = within(pg, lambda g: T[g]['FL'])
    obs_n, df_n, _ = within(npg, lambda g: T[g]['FL'])
    ci, ci_n = sd_ci(obs, df_obs), sd_ci(obs_n, df_n)
    L += ['## 3  What the Monte Carlo expects for the spread between captures', '',
          'The Monte Carlo of one group moves the focal length, the board pose, the paper height, the board scale, the contour and the mask edge.  The focal length (pooled over the groups of one zoom class) and the board '
          'scale are the same in every capture, so they move all captures alike and do not enter a within-foot SD; pose, plane, contour, mask and height are redrawn at every capture.', '',
          '| component (mean over groups, FL, mm) | focal | block scale | pose | plane | contour | mask | height |', '|---|---|---|---|---|---|---|---|',
          '| SD | ' + ' | '.join(f'{mean_c[k]:.2f}' for k in com[:1] + com[1:] + cap) + ' |', '',
          f'Expected within-foot SD from the components that differ between captures: **{exp_cap:.2f} mm**.  Total Monte Carlo SD of a group (all components, `sigma_mc`): {exp_mc:.2f} mm; shared and non-shared RSS together: {exp_all:.2f} mm.  '
          f'Observed within-foot SD of the B4 estimate: **{obs:.2f} mm** (df {df_obs}, 95 % interval {ci[0]:.1f}-{ci[1]:.1f}; without the v1 groups {obs_n:.2f}, df {df_n}, interval {ci_n[0]:.1f}-{ci_n[1]:.1f}).  Unexplained by the Monte Carlo (in quadrature): '
          f'{np.sqrt(max(obs ** 2 - exp_cap ** 2, 0)):.2f} mm (against {exp_cap:.2f}) / {np.sqrt(max(obs ** 2 - exp_mc ** 2, 0)):.2f} mm (against sigma_mc {exp_mc:.2f}).', '']
    rec['_mc'] = dict(components=mean_c, expected_capture=exp_cap, sigma_mc=exp_mc, observed=obs, observed_no_v1=obs_n)
    # ---------------------------------------------------------------- 4 other readings of the same photos
    sizes = json.load(open(os.path.join(a.data, 'derived/c5/sizes/c5_sizes.json')))
    find_fl = {r['group']: r['sizes']['FL'] for r in sizes if r['source'] == 'locked'}
    mvp = {r['group'].replace('__', '/'): r['measurement']['FL'] for r in json.load(open(os.path.join(a.data, 'derived/c5/mvp/tight/summary.json')))['groups']}
    series = {}
    for k, lab in VARIANTS:
        d = D[k]
        series[lab] = {g: d[g]['direct']['FL']['raw_estimate'] for g in point_groups(d) if g in pg}
    series['FIND chain (locked, v2.4 measure)'] = {g: find_fl[g] for g in pg if g in find_fl}
    series['MVP tight (v2.4 measure of the fit)'] = {g: mvp[g] for g in pg if g in mvp}
    common = [g for g in pg if all(g in s for s in series.values())]
    names = list(series)
    devs = {}
    L += [f'## 4  The same photos, other readings ({len(common)} groups common to all readings)', '',
          '| reading | within-foot SD FL | df | mean FL minus B4 SAM (mm) |', '|---|---|---|---|']
    for nm in names:
        sd, df, dv = within(common, lambda g, nm=nm: series[nm][g])
        devs[nm] = dv
        L.append(f"| {nm} | {sd:.2f} | {df} | {np.mean([series[nm][g] - series[names[0]][g] for g in common]):+.2f} |")
    L += ['', 'Correlation of the capture-to-capture deviations (value minus the mean of its foot) between readings of the same photos (Pearson; n = groups in feet with >= 2 groups).  '
          'What two readings share is not noise of the one reading: posture, camera geometry, or a feature both methods see alike.', '',
          '| | ' + ' | '.join(n[:28] for n in names) + ' |', '|---|' + '---|' * len(names)]
    gs_dev = [g for g in common if all(g in devs[n] for n in names)]
    M = np.array([[devs[n][g] for g in gs_dev] for n in names])
    C = np.corrcoef(M)
    for i, n in enumerate(names):
        L.append(f'| {n[:40]} | ' + ' | '.join(f'{C[i, j]:+.2f}' for j in range(len(names))) + ' |')
    L += ['', f'(n = {len(gs_dev)} deviations; with 4 feet and few groups each a correlation below about 0.6 is not distinguishable from zero.)', '']
    rec['_readings'] = dict(names=names, corr=C.tolist(), n=len(gs_dev))
    # ---------------------------------------------------------------- 5 SAM mask quality
    import csv
    chk = {}
    for r in csv.DictReader(open(os.path.join(a.data, 'derived/c5/b4_inputs/sam_leg_check_per_view.csv'))):
        chk[(r['group'], r['view'])] = r
    vinfo = json.load(open(os.path.join(a.data, 'derived/c5/b4_inputs/masks_sam_leg_views.json')))
    mq = {}
    for g in pg:
        row = {}
        row['views with sam_low_score'] = float(sum('sam_low_score' in vinfo[f'{g}/{v}']['flags'] for v in VIEWS))
        row['lowest SAM score'] = min(float(vinfo[f'{g}/{v}']['sam_score']) for v in VIEWS)
        row['lowest share of FIND mesh inside SAM mask'] = min(float(chk[(g, v)]['final_mesh_inside_sam']) for v in VIEWS)
        row['lowest share of FOCUS mask inside SAM mask'] = min(float(chk[(g, v)]['focus_inside_sam']) for v in VIEWS)
        row['largest SAM / FOCUS area ratio'] = max(float(chk[(g, v)]['sam_over_focus_area']) for v in VIEWS)
        row['paper pixels removed (top view)'] = float(chk[(g, 'top')]['paper_removed_px'])
        mq[g] = row
    L += ['## 5  SAM mask quality against the capture-to-capture deviation of FL', '',
          'Descriptors of the three SAM masks of a capture (`masks_sam_leg_views.json`, `sam_leg_check_per_view.csv`), each taken as the worst view.  Within-foot regression of FL on the descriptor (both centred per foot): '
          'slope in mm of FL per unit, within-foot SD before and after removing it, permutation p (descriptor shuffled within feet; exact when the number of arrangements allows).', '',
          '| descriptor | slope (mm FL per unit) | within-foot SD of FL before -> after | variance explained | permutation p | arrangements |', '|---|---|---|---|---|---|']
    fl_of = lambda g: T[g]['FL']
    regs = {}
    for k in mq[pg[0]]:
        x = [mq[g][k] for g in pg]
        if np.ptp(x) == 0:
            continue
        rr = within_regression(pg, fl_of, lambda g, k=k: mq[g][k])
        regs[k] = rr
        L.append(f"| {k} | {rr['slope']:+.2f} | {rr['sd_before']:.2f} -> {rr['resid_sd']:.2f} | {rr['explained']:.0%} | {rr['p']:.3f} | {rr['n_perm']} |")
    rr = within_regression(npg, fl_of, lambda g: mq[g]['views with sam_low_score'])
    L += ['', f"Without the three groups on the v1 chain: views with sam_low_score: slope {rr['slope']:+.2f} mm per view, within-foot SD {rr['sd_before']:.2f} -> {rr['resid_sd']:.2f}, p {rr['p']:.3f} ({rr['n_perm']} arrangements).", '']
    fl_flag = {}
    for g in pg:
        fl_flag.setdefault(foot_of(g), []).append((g, mq[g]['views with sam_low_score']))
    L += ['Per foot, mean FL of the captures with and without a sam_low_score view (groups counted, mm):', '', '| foot | no low-score view: n / mean FL minus foot mean | with a low-score view: n / mean FL minus foot mean |', '|---|---|---|']
    for f, lst in fl_flag.items():
        if len(lst) < 2:
            continue
        m = np.mean([T[g]['FL'] for g, _ in lst])
        z = [T[g]['FL'] - m for g, n in lst if n == 0]
        o = [T[g]['FL'] - m for g, n in lst if n > 0]
        L.append(f"| {f.replace('people', 'person ').replace('/', ' ')} | {len(z)} / " + (f'{np.mean(z):+.2f}' if z else '-') + f" | {len(o)} / " + (f'{np.mean(o):+.2f}' if o else '-') + ' |')
    L.append('')
    rec['_sam_quality'] = regs
    # ---------------------------------------------------------------- 6 descriptors of the capture
    dev_sam = within(pg, lambda g: T[g]['FL'])[2]
    gs5 = [g for g in pg if g in dev_sam]
    desc = {}
    for g in gs5:
        d = base[g]['direct']
        geo = camera_geometry(a.data, g, d)
        e = {'heel sphere radius': d['heel_model']['radius'], 'toe sphere radius': d['toe_model']['radius'], 'heel tangency rms': d['heel_model']['rms_tangency_mm'], 'toe tangency rms': d['toe_model']['rms_tangency_mm'],
             'heel sphere height (mm)': d['landmarks3d']['pternion'][2], 'toe sphere height (mm)': d['landmarks3d']['acropodion'][2], 'heel rays (total)': sum(d['heel_model']['rays_used_per_view']),
             'toe rays (total)': sum(d['toe_model']['rays_used_per_view']), 'min toe rays per view': min(d['toe_model']['rays_used_per_view']), 'min heel rays per view': min(d['heel_model']['rays_used_per_view']),
             'heel azimuth spread (deg)': d['qc']['views_supporting']['heel']['max_azimuth_difference_deg'], 'toe azimuth spread (deg)': d['qc']['views_supporting']['toe']['max_azimuth_difference_deg'],
             'lowest camera elevation, toe (deg)': min(geo[v]['toe']['elev'] for v in VIEWS), 'lowest camera elevation, heel (deg)': min(geo[v]['heel']['elev'] for v in VIEWS),
             'mean camera distance (mm)': float(np.mean([geo[v]['toe']['dist'] for v in VIEWS])), 'digital zoom 1.2068 (1) / 1.1667 (0)': float(base[g]['zoom'] == '1.2068'),
             'SAM flag count': float(len([f for f in d['qc']['flags'] if f.startswith('sam_')])), 'sigma_mc FL': d['FL']['sigma_mc'], 'toe-to-heel sphere height difference (mm)': d['landmarks3d']['acropodion'][2] - d['landmarks3d']['pternion'][2]}
        for v in VIEWS:
            e[f'{v} camera elevation, toe (deg)'] = geo[v]['toe']['elev']
            e[f'{v} camera azimuth from axis, toe (deg)'] = geo[v]['toe']['az']
        desc[g] = e
    L += ['## 6  Relation of the deviation of FL (from its foot mean) to descriptors of the capture', '',
          f'Spearman rank correlation with the deviation of B4 FL (SAM masks), {len(gs5)} groups in feet with >= 2 groups.  With so few groups only |rho| above about 0.6 is worth a second look; this is a screening, not a test.', '',
          '| descriptor | Spearman rho with the deviation | p | rho with the absolute deviation |', '|---|---|---|---|']
    ad = np.array([abs(dev_sam[g]) for g in gs5])
    dv = np.array([dev_sam[g] for g in gs5])
    rows5 = []
    for k in desc[gs5[0]]:
        x = np.array([desc[g][k] for g in gs5], float)
        if np.ptp(x) == 0:
            continue
        r, p = spearman(x, dv)
        ra, _ = spearman(x, ad)
        rows5.append((abs(r), k, r, p, ra))
    for _, k, r, p, ra in sorted(rows5, reverse=True):
        L.append(f'| {k} | {r:+.2f} | {p:.2f} | {ra:+.2f} |')
    L.append('')
    rec['_descriptors'] = {k: dict(rho=r, p=p, rho_abs=ra) for _, k, r, p, ra in rows5}
    # ---------------------------------------------------------------- 6 averaging
    L += ['## 7  Averaging over k captures', '',
          'If the captures are independent with the within-foot SD s, the mean of k captures has SD s / sqrt(k).  The captures here are too few to measure that directly (the best foot has 4); the check below is whether the deviations '
          'look independent: the pooled lag-1 autocorrelation of the deviations in capture order.', '',
          '| quantity | k = 1 | k = 2 | k = 3 | k = 4 |', '|---|---|---|---|---|']
    for lab, gs in (('B4 FL, all point groups', pg), ('B4 FL, without the v1 groups', npg)):
        s = within(gs, lambda g: T[g]['FL'])[0]
        L.append(f'| {lab}: s / sqrt(k) (mm) | ' + ' | '.join(f'{s / np.sqrt(k):.2f}' for k in (1, 2, 3, 4)) + ' |')
    for lab, key in (('B4 FW, all point groups', 'FW'),):
        gs = point_groups(base, 'FW')
        s = within(gs, lambda g: base[g]['direct']['FW']['raw_estimate'])[0]
        L.append(f'| {lab}: s / sqrt(k) (mm) | ' + ' | '.join(f'{s / np.sqrt(k):.2f}' for k in (1, 2, 3, 4)) + ' |')
    mvp_fw = {r['group'].replace('__', '/'): r['measurement']['FW'] for r in json.load(open(os.path.join(a.data, 'derived/c5/mvp/tight/summary.json')))['groups']}
    s = within(pg, lambda g: mvp[g])[0]
    L.append(f'| MVP tight FL, all point groups: s / sqrt(k) (mm) | ' + ' | '.join(f'{s / np.sqrt(k):.2f}' for k in (1, 2, 3, 4)) + ' |')
    s = within(point_groups(base, 'FW'), lambda g: mvp_fw[g])[0]
    L.append(f'| MVP tight FW, all point groups: s / sqrt(k) (mm) | ' + ' | '.join(f'{s / np.sqrt(k):.2f}' for k in (1, 2, 3, 4)) + ' |')
    # error of the k-capture mean against the truth: the part that changes from capture to capture falls as 1/sqrt(k), the part shared by all captures of one session does not
    formal = load_b4(a.data, 'sam_formal')
    sh_formal = float(np.sqrt(np.mean([formal[g]['direct']['FL']['sigma_components']['shared']['focal'] ** 2 + formal[g]['direct']['FL']['sigma_components']['shared']['block_scale'] ** 2 for g in pg])))
    sh_fx05 = float(np.sqrt(np.mean([base[g]['direct']['FL']['sigma_components']['shared']['focal'] ** 2 + base[g]['direct']['FL']['sigma_components']['shared']['block_scale'] ** 2 for g in pg])))
    L += ['', 'Error of the mean of k captures against the true length: the part that changes from capture to capture (observed within-foot SD, which also holds real posture changes) falls as 1/sqrt(k); '
          f'the part every capture of one session shares (focal length of the zoom class and board scale: {sh_formal:.2f} mm with the formal focal sd of 0.22 %, {sh_fx05:.2f} mm with 0.5 %) does not.', '',
          '| | k = 1 | k = 2 | k = 3 | k = 4 |', '|---|---|---|---|---|']
    s_obs = within(pg, lambda g: T[g]['FL'])[0]
    for lab, sh in (('formal focal sd', sh_formal), ('focal sd 0.5 %', sh_fx05)):
        L.append(f'| FL, observed within-foot SD {s_obs:.2f} + shared part ({lab}) (mm) | ' + ' | '.join(f'{np.hypot(s_obs / np.sqrt(k), sh):.2f}' for k in (1, 2, 3, 4)) + ' |')
    L.append(f'| FL, Monte Carlo capture-varying part {exp_cap:.2f} + shared part (formal focal sd) (mm) | ' + ' | '.join(f'{np.hypot(exp_cap / np.sqrt(k), sh_formal):.2f}' for k in (1, 2, 3, 4)) + ' |')
    rec['_kmean'] = dict(shared_formal=sh_formal, shared_fx05=sh_fx05, s_obs=s_obs)
    # lag-1 autocorrelation of the deviations in capture order (the group name ends with a running number)
    num = lambda g: int(''.join(ch for ch in g.rsplit('/', 1)[1] if ch.isdigit()))
    num_pairs = []
    feet = {}
    for g in pg:
        feet.setdefault(foot_of(g), []).append(g)
    for f, gs in feet.items():
        gs = sorted(gs, key=num)
        for i in range(len(gs) - 1):
            if gs[i] in dev_sam and gs[i + 1] in dev_sam:
                num_pairs.append((dev_sam[gs[i]], dev_sam[gs[i + 1]]))
    if len(num_pairs) >= 3:
        x, y = np.array(num_pairs).T
        L += ['', f'Lag-1 correlation of the deviations in capture order (consecutive groups of one foot, n = {len(x)} pairs): {np.corrcoef(x, y)[0, 1]:+.2f}.  '
              'With 2-4 captures per foot the deviations from the foot mean are negatively correlated by construction (they sum to zero), so a value near -0.3 to -0.5 is what independent captures give.']
    L.append('')
    # ---------------------------------------------------------------- 8 views
    if a.views:
        V = json.load(open(os.path.join(a.views, 'views.json')))
        pgv = [g for g in pg if g in V and 'runs' in V[g]]
        rep = max(abs(V[g]['runs']['full']['FL'] - base[g]['direct']['FL']['raw_estimate']) for g in pgv)
        L += ['## 8  Leave-one-view-out and hull-only lengths (SAM masks)', '',
              f'`c5_b4_fl_views.py` reruns the point estimate of B4 on the same masks, cameras and parameters (largest difference to the stored estimate {rep:.2f} mm).  Without view v: the contour rays of v are left out of the heel and toe '
              'sphere fits (hull and silhouettes unchanged).  hull-only: apex-to-apex length of the visual hull (no sphere model).  Pull of a view = FL(all views) - FL(without v).', '',
              '| reading | mean FL | within-foot SD | df | captures with a heel or toe flagged underconstrained |', '|---|---|---|---|---|']
        for nm, lab in (('full', 'all three views (B4)'), ('without_top', 'without top'), ('without_medial', 'without medial'), ('without_lateral', 'without lateral')):
            sd, df, _ = within(pgv, lambda g, nm=nm: V[g]['runs'][nm]['FL'])
            nu = sum(bool([f for f in V[g]['runs'][nm]['flags'] if 'underconstrained' in f]) for g in pgv)
            L.append(f"| {lab} | {np.mean([V[g]['runs'][nm]['FL'] for g in pgv]):.2f} | {sd:.2f} | {df} | {nu} of {len(pgv)} |")
        sd, df, _ = within(pgv, lambda g: V[g]['runs']['full']['hull_FL'])
        L.append(f"| visual hull apex to apex (no sphere model) | {np.mean([V[g]['runs']['full']['hull_FL'] for g in pgv]):.2f} | {sd:.2f} | {df} | - |")
        L += ['']
        pull = {v: {g: V[g]['runs']['full']['FL'] - V[g]['runs'][f'without_{v}']['FL'] for g in pgv} for v in VIEWS}
        dev_full = within(pgv, lambda g: V[g]['runs']['full']['FL'])[2]
        L += ['Pull of each view on FL (mm) and how it goes with the capture-to-capture deviation of FL:', '',
              '| view | mean pull | SD of pull | within-foot SD of pull | within-foot corr(pull, FL deviation) | largest |pull| | mean |pull| views with sam_low_score / other views |', '|---|---|---|---|---|---|---|']
        geo_rows = {}
        for v in VIEWS:
            pv = pull[v]
            wsd, wdf, wdev = within(pgv, lambda g, v=v: pv[g])
            gs_ = [g for g in pgv if g in wdev and g in dev_full]
            c = float(np.corrcoef([wdev[g] for g in gs_], [dev_full[g] for g in gs_])[0, 1])
            low = [abs(pv[g]) for g in pgv if 'sam_low_score' in vinfo[f'{g}/{v}']['flags']]
            oth = [abs(pv[g]) for g in pgv if 'sam_low_score' not in vinfo[f'{g}/{v}']['flags']]
            L.append(f"| {v} | {np.mean(list(pv.values())):+.2f} | {np.std(list(pv.values()), ddof=1):.2f} | {wsd:.2f} | {c:+.2f} | {max(abs(x) for x in pv.values()):.1f} | "
                     f"{(np.mean(low) if low else float('nan')):.2f} (n={len(low)}) / {np.mean(oth):.2f} (n={len(oth)}) |")
            geo_rows[v] = pv
        L += ['', 'Pull of a view against the geometry of that view (Spearman, all point groups): the elevation and azimuth are those of the camera seen from the toe sphere centre, the distance to it.', '',
              '| view | elevation (deg) | azimuth from the axis (deg) | distance (mm) | n |', '|---|---|---|---|---|']
        for v in VIEWS:
            gg = {g: camera_geometry(a.data, g, base[g]['direct'])[v]['toe'] for g in pgv}
            row = []
            for key in ('elev', 'az', 'dist'):
                r_, p_ = spearman([gg[g][key] for g in pgv], [geo_rows[v][g] for g in pgv])
                row.append(f'{r_:+.2f} (p {p_:.2f})')
            L.append(f"| {v} | {row[0]} | {row[1]} | {row[2]} | {len(pgv)} |")
        L += ['', 'Camera elevation range over the groups (toe sphere seen from the camera, deg): ' + ', '.join(
            f"{v} {min(camera_geometry(a.data, g, base[g]['direct'])[v]['toe']['elev'] for g in pgv):.0f}-{max(camera_geometry(a.data, g, base[g]['direct'])[v]['toe']['elev'] for g in pgv):.0f}" for v in VIEWS) + '.', '']
        rec['_views'] = dict(reproduction_max=rep, pull={v: geo_rows[v] for v in VIEWS})
    txt = '\n'.join(L) + '\n'
    if a.out:
        open(a.out, 'w').write(txt)
    if a.json:
        rec['_per_group'] = {g: dict(terms=T[g], deviation=dev_sam.get(g), descriptors=desc.get(g)) for g in pg}
        json.dump(rec, open(a.json, 'w'), indent=1, default=float)
    print(txt)


if __name__ == '__main__':
    main()
