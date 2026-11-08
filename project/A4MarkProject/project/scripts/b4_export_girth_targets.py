"""Girth targets for the MVP second version (spec 9.2): the regression centre G_hat of BG and IG_GB, its sigma_G and kappa_G, per Foot3D case, from the B4 widths and heights only.

    python scripts/b4_export_girth_targets.py --data <FootTriRecon-data> --out <data>/derived/b4_mvp/mvp_girth_targets.json

File (`mvp_girth_targets/1`, key `foot3d/<case>` as in `mvp_direct_measurements.json`):
  regression  m1 = a + b W + c H' per plane, fitted on the UQ fBW scans (qc ok; closed meshes, spec v2.4, true W and H' of the scans); sigma_reg, k68, k95 = the UQ leave-one-person-out regression on
              B4 inputs of synthetic masks (5d, set C0, d0, m1); b_MV (spec 9.2: BG 0.1, IG_GB 0 = missing until standing-domain truth); sigma_G = sqrt(sigma_reg^2 + b_MV^2); kappa_G = k68 sigma_G.
  cases       per plane: G_hat, W, H, ewz, Hp = H / ewz (the B4 section width and height on the B4 plane, un-refined SAM 2.1 masks, default heights = E3 correction for BG), the height flags and the
              uncertainty class of the plane; per case the B4 qc flags.  A case without a usable B4 (mask anomaly) has `G_hat: null` and a `dropped` reason: no girth constraint, `mvp_girth_dropped`.
No truth value is in the file: it is an input of the fit.

Girth method (`--girth-method`, decision thread 2026-10-23): v1 (default, unchanged) = the raw B4 section width in G_hat and the sigma_reg of 5d; v2 = the width of the 5d analysis, W = W_prior(FL, FW) +
clip(W - W_prior, +-3 sd) with the UQ fBW prior (`girth_regression_r2.fit_w_prior` / `robust_w`, taken over as it is), i.e. `--width robust`, with the coefficients unchanged and sigma_reg, k68, k95
stated as measured for this recipe (`measurement/girth_sigma_v2.json`: leave-one-person-out RMS with the bias, BG 7.05, IG_GB 11.0 mm, instead of the 5d 6.17, 7.46 that belonged to B4-trained
coefficients).  A v2 file says `girth_method: "v2"`; a v1 file is the file this script wrote before the switch.
v3 (decision thread 2026-10-23, analysis plan `reports/围度_v3_W_hull_分析方案.md`): the B4 hull-section width W_hull (full extent of the hull section in z >= 1 mm, the definition of the scan W the
coefficients are trained on) in place of the B4 width read at the prior heights rho H, with the same clip rule (`--width hull_robust`), coefficients and heights unchanged, for BG and IG_GB; sigma_reg, k68,
k95 from `measurement/girth_sigma_v3.json`.  A plane without W_hull has no G_hat (`dropped: no_w_hull`), no fallback to the B4 width.
NOT ADOPTED (`reports/围度_v3_W_hull_结果.md`): the Foot3D guard failed (BG RMSE 9.08 vs 3.73 mm, W_hull wider than the true W by 3-6 mm off the real subjects); kept to reproduce that result.
v4 (closed-loop route 2026-10-26, step 0): m1 refitted on the scan width read the way B4 reads it (W_rule: rows rho_med H', rho_lat H' of the scan section, `scripts/wp1/ghat_b4rule_width.py`), the
width prior of the clip refitted on W_rule, the same model and the same B4 width (`--width robust`); coefficients and prior from `measurement/girth_coef_v4.json`, sigma_reg, k68, k95 from
`measurement/girth_sigma_v4.json` (`scripts/wp1/ghat_b4rule_refit.py`).
NOT ADOPTED (`reports/围度_v4_B4规则宽度重拟合_结果.md`): the Foot3D guard failed (BG RMSE 5.05 vs 3.73 mm, IG_GB 7.67 vs 4.14 mm; limit v2 + 1 mm); kept to reproduce that result.

Photo groups (C5, P01, P02, P03: the height block of `b4_run_c5.py --heights`; the same file schema, keys `<prefix><group>`, e.g. `c5/people1/leftfoot/leftfoot2`):

    python scripts/b4_export_girth_targets.py --data <FootTriRecon-data> --out <file> \\
        --source c5/ <b4_run_c5 dir, --heights> <chain meshes: dir or zip> [--source c5/ <dir> <meshes> ...] [--axis-mesh-units mm|m]

  Per plane the same quantities as for Foot3D: W = the section width (`sections`), H = the height estimate of the plane (`heights.BH` for BG: E3 correction; `heights.H_IGGB` for IG_GB: E1), ewz from the B4 plane
  (`measurement.girth_estimate.b4_planes`, the plane that `measure_heights` built), Hp = H / ewz, class and flags of the height.  A plane has `G_hat: null` and a `dropped` reason for `mask_anomaly`, for B4
  ends that are swapped against the chain mesh (`b4_axis_reversed`: the heel / toe stations of the planes are then at the wrong ends) and for a plane without a section or a height (`no_b4_section`).  A group
  that cannot be checked against a chain mesh keeps its numbers and has `b4_qc.axis_check.checked` false.  `b4_planes` of a case = the two planes in the frame of the chain mesh (the B4 working frame minus
  the A4 half sizes), the format of `export_foot_input.py --girth-planes`.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from direct_measure.height import PlaneFrame  # noqa: E402
from girth_estimate_stats import fbw_truth  # noqa: E402
from girth_regression_r2 import fit_w_prior, load_multiview, robust_w  # noqa: E402
from measurement import girth_estimate as ge  # noqa: E402
from mvp_girth_offline_eval import B_MV, CASES, PLANES, kappa, sigma_reg, uq_coef  # noqa: E402

HEIGHT_OF = {'BG': 'BH', 'IG_GB': 'H_IGGB'}              # the heights of the photo records (`direct.heights`) of the two planes
PLANE_TAG = {'BG': 'ball', 'IG_GB': 'ig_gb'}
A4_HALF = (105.0, 148.5, 0.0)                              # B4 working frame (paper corner) = chain world (A4 centre) + A4_HALF, as `b4_run_c5.camera_from_entry`
SIGMA_V2 = os.path.join(ROOT, 'measurement', 'girth_sigma_v2.json')
SIGMA_V3 = os.path.join(ROOT, 'measurement', 'girth_sigma_v3.json')
SIGMA_V4 = os.path.join(ROOT, 'measurement', 'girth_sigma_v4.json')
COEF_V4 = os.path.join(ROOT, 'measurement', 'girth_coef_v4.json')
SIGMA_OF = {'v2': SIGMA_V2, 'v3': SIGMA_V3, 'v4': SIGMA_V4}
GIRTH_METHODS = {'v1': 'raw', 'v2': 'robust', 'v3': 'hull_robust', 'v4': 'robust'}   # girth method -> section width in G_hat (v2: the clip rule of the 5d analysis; v3: W_hull with that rule; v4: the same width, coefficients and prior trained on W_rule)
SIGMA_SOURCE = {'v2': 'girth_sigma_v2.json (RMS incl. bias, deployed recipe, robust width)', 'v3': 'girth_sigma_v3.json (RMS incl. bias, deployed recipe, robust W_hull)',
                'v4': 'girth_sigma_v4.json (RMS incl. bias, coefficients and prior trained on W_rule)'}


def width_of(method=None, width=None):
    """The section width of a girth method; an explicit `width` must agree with it."""
    w = GIRTH_METHODS[method or 'v1']
    if width is not None and method is not None and width != w:
        raise ValueError(f'--width {width} contradicts --girth-method {method} (width {w})')
    return width or w


def sigma_v2(path=SIGMA_V2):
    """sigma_reg, k68, k95 of girth method v2 (`measurement/girth_sigma_v2.json`, `scripts/wp1/ghat_width_sigma.py --sigma-out`): the RMS of the deployed recipe with the robust width, in the
    format of `mvp_girth_offline_eval.sigma_reg` (the value under `sd`), and the notes of the file."""
    doc = json.load(open(path, encoding='utf-8'))
    return {n: dict(sd=v['sigma_reg'], k68=v['k68'], k95=v['k95'], n=v['n']) for n, v in doc['planes'].items()}, doc['notes']


def regression_header(data, method=None):
    """(coefficients per plane, the `regression` block of the file): m1 on the UQ fBW scans, sigma_reg, k68, k95 of the 5d analysis (v1) or of the v2 recipe (`sigma_v2`)."""
    coef, _ = uq_coef(data)
    if method == 'v4':
        coef = {n: np.array(v['coef'], float) for n, v in json.load(open(COEF_V4, encoding='utf-8'))['planes'].items()}
    sig = sigma_v2(SIGMA_OF[method])[0] if method in SIGMA_OF else sigma_reg(data)
    reg = {}
    for n in PLANES:
        kap, sg = kappa(sig, n)
        reg[n] = dict(a=float(coef[n][0]), b=float(coef[n][1]), c=float(coef[n][2]), sigma_reg=sig[n]['sd'], k68=sig[n]['k68'], k95=sig[n]['k95'], b_MV=B_MV[n], sigma_G=sg, kappa_G=kap)
        if method in SIGMA_SOURCE:
            reg[n]['sigma_reg_source'] = SIGMA_SOURCE[method]
    return coef, reg


def width_prior(data, method=None):
    """Prior of the plane width from FL and FW, fitted on the UQ fBW scans: the one of the 5d analysis behind sigma_reg (`W_robust = prior + clip(W - prior, +-3 sd)`); v4: refitted on W_rule."""
    if method == 'v4':
        return dict(width_prior(data), **{n: v['w_prior'] for n, v in json.load(open(COEF_V4, encoding='utf-8'))['planes'].items()})      # IG, D (not girth planes of the file) keep the v2 prior
    tmp = fbw_truth(os.path.join(data, 'derived/uq_foot/truth.json'))
    try:
        return fit_w_prior(tmp)
    finally:
        os.unlink(tmp)


def build(data, width='raw', method=None):
    """`width` raw: the B4 section width as it is (the file of the E1 evaluation); robust: with the FL, FW prior (the width of the 5d analysis, `W_raw` is kept next to it); hull_robust: the
    hull-section width W_hull with the same prior (girth method v3; `W_raw` is then W_hull before the clip)."""
    coef, reg = regression_header(data, method)
    hull = width == 'hull_robust'
    wprior = width_prior(data, method) if width in ('robust', 'hull_robust') else None
    uq = json.load(open(f'{data}/derived/uq_foot/truth.json'))['scans']
    n_fit = sum(1 for r in uq if r['loading'] == 'fBW' and r.get('qc_ok', True))
    e3 = json.load(open(f'{data}/derived/b4_heights/height_e3.json'))
    f3d = f'{data}/derived/b4_heights/f3d_eval'
    mv = load_multiview(f3d, e3, 'default', exclude_sam=(), wprior=wprior, wkey='W_hull' if hull else 'W')['sam']
    b4 = json.load(open(f'{data}/derived/b4_mvp/mvp_direct_measurements.json'))['cases']
    cases = {}
    for sid in CASES:
        rec = json.load(open(f'{f3d}/{sid}_sam.json'))
        q = b4[f'foot3d/{sid}']['qc']
        c = dict(b4_qc=dict(flags=q['flags'], mask_anomaly=bool(q['mask_anomaly']), hull_reliable=bool(q['hull_reliable'])), planes={})
        anomaly = bool(q['mask_anomaly'])
        for n in PLANES:
            x = next((x for x in mv.get(n, []) if x['sid'] == sid), None)
            h = rec['heights'][n]
            if anomaly or x is None:
                no_hull = hull and h.get('W') is not None and not np.isfinite(h.get('W_hull') if h.get('W_hull') is not None else np.nan)
                c['planes'][n] = dict(G_hat=None, dropped='b4_mask_anomaly' if anomaly else ('no_w_hull' if no_hull else 'no_b4_section'))
                continue
            ghat = float(coef[n] @ np.array([1.0, x['W'], x['Hp']]))
            c['planes'][n] = dict(G_hat=ghat, W=float(x['W']), H=float(x['Hp'] * h['ewz']), ewz=float(h['ewz']), Hp=float(x['Hp']), cls=x['cls'], height_flags=list(h.get('flags', [])),
                                  sigma_reg=reg[n]['sigma_reg'], b_MV=reg[n]['b_MV'], sigma_G=reg[n]['sigma_G'], k68=reg[n]['k68'], kappa_G=reg[n]['kappa_G'])
            if wprior is not None:
                c['planes'][n]['W_raw'] = float(x['W_raw'])
            if hull:
                c['planes'][n]['W_b4'] = float(h['W'])
        cases[f'foot3d/{sid}'] = c
    out = dict(schema='mvp_girth_targets/1', provenance='dev_estimate',
                notes=['G = a + b W + c Hp (model m1), fitted on the UQ fBW scans with the true W and H\' of the scans; the inputs here are those of B4 (un-refined SAM 2.1 masks, default heights).',
                       'sigma_reg and k68 are the leave-one-person-out values of the regression on B4 inputs of synthetic masks (5d, C0, d0): they describe the error of G_hat from B4 inputs.',
                       'b_MV: BG 0.1 mm (spec 9.2), IG_GB missing until standing-domain truth (taken as 0).  kappa_G = k68 * sigma_G, not truncated by tau (spec 9.2).',
                       'The sections and planes are the B4 ones (B4 FL and axis); the fit measures its own planes.  A case without a G_hat has no girth constraint (mvp_girth_dropped).'],
                training=dict(source='derived/uq_foot/truth.json (fBW, qc ok)', n_scans=n_fit, model='m1'), regression=reg, cases=cases)
    if wprior is not None:
        out.update(width=width, w_prior=wprior)
        out['notes'].append('width robust: W = W_prior(FL, FW) + clip(W - W_prior, +-3 sd) with the UQ fBW prior `w_prior` (the width behind sigma_reg of the 5d analysis); `W_raw` is the B4 width.'
                            if not hull else 'width hull_robust: W = W_prior(FL, FW) + clip(W_hull - W_prior, +-3 sd) with the UQ fBW prior `w_prior`; `W_raw` is W_hull before the clip, `W_b4` the B4 '
                            'width at the prior heights (not used).')
    return out


def photo_case(rec, coef, reg, wprior, width='raw', axis=None):
    """One photo group (a record of `b4_run_c5.py --heights`): the same entries as a Foot3D case, with both widths (`W_raw`, `W_robust`) and both centres (`G_hat_raw_w`, `G_hat_robust_w`) next to `G_hat`
    (of the chosen `width`).  `axis`: result of `b4_export_mvp.axis_of` (None: not checked)."""
    d = rec['direct']
    flags = list(d['qc']['flags'])
    anomaly = 'mask_anomaly' in flags
    swapped = bool(axis and axis.get('reversed'))
    c = dict(b4_qc=dict(flags=flags, mask_anomaly=anomaly, hull_reliable=not anomaly, b4_axis_reversed=swapped,
                        axis_check=None if axis is None else {k: axis.get(k) for k in ('checked', 'angle_deg', 'reversed', 'reason')}), planes={})
    parts = {}
    for v in (d.get('planes') or {}).values():
        parts.update(v)
    frames = ge.b4_planes(d['axis'], parts)
    keep = {}
    for n in PLANES:
        h, sec, fr = (d.get('heights') or {}).get(HEIGHT_OF[n]), (d.get('sections') or {}).get(n), frames.get(PLANE_TAG[n])
        if anomaly or swapped or not h or h.get('estimate') is None or not sec or sec.get('W') is None or fr is None:
            c['planes'][n] = dict(G_hat=None, dropped='b4_mask_anomaly' if anomaly else ('b4_axis_reversed' if swapped else 'no_b4_section'))
            continue
        if width == 'hull_robust' and not np.isfinite(sec['W_hull'] if sec.get('W_hull') is not None else np.nan):
            c['planes'][n] = dict(G_hat=None, dropped='no_w_hull')
            continue
        ewz = PlaneFrame(fr['origin'], fr['normal']).ewz
        H, W_raw = float(h['estimate']), float(sec['W'])
        Hp = H / ewz
        fl, fw = float(d['FL']['raw_estimate']), float(d['FW']['raw_estimate'])
        W_rob = float(robust_w([W_raw], [fl], [fw], wprior[n])[0])
        g_raw, g_rob = (float(coef[n] @ np.array([1.0, w, Hp])) for w in (W_raw, W_rob))
        W, g = (W_raw, g_raw) if width == 'raw' else (W_rob, g_rob)
        if width == 'hull_robust':
            W_hull = float(sec['W_hull'])
            W_hull_rob = float(robust_w([W_hull], [fl], [fw], wprior[n])[0])
            W, g = W_hull_rob, float(coef[n] @ np.array([1.0, W_hull_rob, Hp]))
        c['planes'][n] = dict(G_hat=g, W=W, H=H, ewz=float(ewz), Hp=float(Hp), cls=h['uncertainty_class'], height_flags=list(h['flags']), height_method=h['method'],
                              W_raw=W_raw, W_robust=W_rob, G_hat_raw_w=g_raw, G_hat_robust_w=g_rob, W_sigma=sec.get('W_sigma'), H_sigma=h.get('sigma_total'),
                              b4_fl=fl, b4_fw=fw, b4_fl_fw_bounds_only=bool(d['FL'].get('bounds_only') or d['FW'].get('bounds_only')),
                              sigma_reg=reg[n]['sigma_reg'], b_MV=reg[n]['b_MV'], sigma_G=reg[n]['sigma_G'], k68=reg[n]['k68'], kappa_G=reg[n]['kappa_G'])
        if width == 'hull_robust':
            c['planes'][n].update(W_hull=W_hull, W_hull_robust=W_hull_rob, G_hat_hull_w=g)
        keep[PLANE_TAG[n]] = True
    c['b4_planes'] = {t: v for t, v in ge.b4_planes(d['axis'], parts, shift=A4_HALF).items() if t in keep}
    return c


def build_photo(data, sources, units='mm', width='raw', method=None):
    """`sources`: [(key prefix, direct_measurements.json of `b4_run_c5.py --heights`, chain meshes: dir or zip or None)] -> the targets file of the photo groups."""
    import b4_export_mvp as exp
    coef, reg = regression_header(data, method)
    wprior = width_prior(data, method)
    uq = json.load(open(f'{data}/derived/uq_foot/truth.json'))['scans']
    n_fit = sum(1 for r in uq if r['loading'] == 'fBW' and r.get('qc_ok', True))
    cases, used = {}, []
    for prefix, raw, meshes in sources:
        recs = json.load(open(os.path.join(raw, 'direct_measurements.json') if os.path.isdir(raw) else raw, encoding='utf-8'))
        used.append(dict(prefix=prefix, source=os.path.basename(os.path.normpath(raw)), chain_meshes=None if meshes is None else os.path.basename(os.path.normpath(meshes)), groups=len(recs)))
        for group, rec in sorted(recs.items()):
            key = prefix + group
            if key in cases:
                raise ValueError(f'{key} is in two sources')
            if 'error' in rec:
                cases[key] = dict(b4_qc=dict(flags=['b4_run_failed']), planes={n: dict(G_hat=None, dropped='b4_run_failed') for n in PLANES}, b4_planes={})
                continue
            if 'heights' not in rec['direct']:
                raise ValueError(f'{key}: no height block (run b4_run_c5.py with --heights)')
            cases[key] = photo_case(rec, coef, reg, wprior, width, exp.axis_of(rec, meshes, group.replace('/', '__'), units))
    return dict(schema='mvp_girth_targets/1', provenance='dev_estimate', width=width, w_prior=wprior,
                notes=['G = a + b W + c Hp (model m1), fitted on the UQ fBW scans with the true W and H\' of the scans; the inputs here are those of B4 (un-refined SAM 2.1 masks, default heights: E3 for BG, E1 for IG_GB).',
                       'W: `width` raw = the B4 section width (the Foot3D file of the E1 evaluation), robust = W_prior(FL, FW) + clip(W - W_prior, +-3 sd) with the UQ fBW prior `w_prior` (the width behind sigma_reg of the 5d analysis); '
                       'both widths and both centres are in every plane (`W_raw`, `W_robust`, `G_hat_raw_w`, `G_hat_robust_w`), `G_hat` follows `width`'
                       + (' (hull_robust: W_hull with the same clip, `W_hull`, `W_hull_robust`, `G_hat_hull_w`; a plane without W_hull is dropped as `no_w_hull`).' if width == 'hull_robust' else '.'),
                       'The coefficients, sigma_reg and k68 are those of the Foot3D file (`foot3d/<case>`): the regression does not depend on the photos.',
                       'Photo groups (`b4_run_c5.py --masks sam --heights`): W = section width of the B4 plane, H = the height estimate of the plane, ewz from the B4 plane, Hp = H / ewz.',
                       'A plane has no G_hat (`dropped`) for mask_anomaly, swapped B4 ends against the chain mesh (b4_axis_reversed) or no section / height.  The B4 FL / FW of the groups are those of `mvp_direct_measurements*.json`.',
                       '`b4_planes` of a case: the two B4 planes in the frame of the chain mesh (the B4 working frame minus the A4 half sizes (105, 148.5, 0)); the format of `export_foot_input.py --girth-planes`.'],
                training=dict(source='derived/uq_foot/truth.json (fBW, qc ok)', n_scans=n_fit, model='m1'), sources=used, regression=reg, cases=cases)


def markdown(out):
    """Table of a targets file: per case and plane G_hat, W, H, ewz, H', class and the height flags (or the reason the plane was dropped); the widths and centres of both width conventions for photo groups."""
    L = ['| case | plane | G_hat | W raw / robust | H | ewz | Hp | class | flags / dropped |', '|---|---|---:|---:|---:|---:|---:|---|---|']
    for k, c in out['cases'].items():
        for n, p in c['planes'].items():
            if p['G_hat'] is None:
                L.append(f"| {k} | {n} | - | - | - | - | - | - | {p['dropped']} |")
                continue
            w = f"{p['W_raw']:.1f} / {p['W_robust']:.1f}" if 'W_robust' in p else f"{p['W']:.1f}"
            L.append(f"| {k} | {n} | {p['G_hat']:.1f} | {w} | {p['H']:.1f} | {p['ewz']:.3f} | {p['Hp']:.1f} | {p['cls']} | {', '.join(p['height_flags'])} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', nargs=3, action='append', metavar=('PREFIX', 'B4_DIR', 'CHAIN_MESHES'), help='photo groups: key prefix (`c5/`), the output of `b4_run_c5.py --heights` (directory or direct_measurements.json) and the chain '
                    'meshes of its groups for the axis check (directory or zip; `none` = no check); repeat for several sources; without --source the Foot3D cases are exported')
    ap.add_argument('--axis-mesh-units', choices=['mm', 'm'], default='mm')
    ap.add_argument('--md', default=None, help='also write a table of the cases')
    ap.add_argument('--width', choices=['raw', 'robust', 'hull_robust'], default=None, help='the section width in G_hat: as B4 measures it (default; the file of the E1 evaluation) or robustified by the FL, FW prior (the 5d analysis)')
    ap.add_argument('--girth-method', choices=sorted(GIRTH_METHODS), default=None, help='v1 (default) = raw width; v2 = the robust width of the 5d analysis behind sigma_reg; v3 = W_hull with the same clip (decision thread 2026-10-23); '
                    'v4 = v2 width with coefficients and prior trained on W_rule (closed-loop route 2026-10-26)')
    a = ap.parse_args()
    try:
        width = width_of(a.girth_method, a.width)
    except ValueError as e:
        ap.error(str(e))
    if a.source:
        out = build_photo(a.data, [(p, r, None if m == 'none' else m) for p, r, m in a.source], a.axis_mesh_units, width, a.girth_method)
    else:
        out = build(a.data, width, a.girth_method)
    if a.girth_method == 'v2':
        out['girth_method'] = 'v2'
        out['notes'] += ['girth method v2 (decision thread 2026-10-23): robust width; sigma_reg, k68, k95 = the leave-one-person-out RMS (bias included) of this recipe on the 5d samples '
                         '(measurement/girth_sigma_v2.json), not the 5d values.'] + sigma_v2()[1]
    elif a.girth_method == 'v3':
        out['girth_method'] = 'v3'
        out['notes'] += ['girth method v3 (decision thread 2026-10-23, reports/围度_v3_W_hull_分析方案.md): W_hull (the definition of the training W) with the clip rule of v2, coefficients unchanged; '
                         'sigma_reg, k68, k95 = the leave-one-person-out RMS (bias included) of this recipe on the 5d samples (measurement/girth_sigma_v3.json).'] + sigma_v2(SIGMA_V3)[1]
    elif a.girth_method == 'v4':
        out['girth_method'] = 'v4'
        out['notes'] += ['girth method v4 (closed-loop route 2026-10-26, step 0): the v2 width; coefficients of m1 and the width prior fitted on W_rule (the scan width read at rho_med H\', rho_lat H\' as B4 does, '
                         'measurement/girth_coef_v4.json); sigma_reg, k68, k95 = the leave-one-person-out RMS (bias included) of this recipe on the 5d samples (measurement/girth_sigma_v4.json).'] + sigma_v2(SIGMA_V4)[1]
    json.dump(out, open(a.out, 'w'), indent=1)
    if a.md:
        with open(a.md, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(markdown(out)) + '\n')
    print(json.dumps(out['regression'], indent=1))
    for k, c in out['cases'].items():
        print(k, {n: (None if p['G_hat'] is None else round(p['G_hat'], 1)) for n, p in c['planes'].items()}, c['b4_qc']['mask_anomaly'])


if __name__ == '__main__':
    main()
