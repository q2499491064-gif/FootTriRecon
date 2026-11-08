"""B4 direct measurements in the format of the plan-A MVP (方案A最小可行版_MVP规格): one `mvp_direct_measurements.json` for the C5 groups and the Foot3D cases.

Per case and per size j in {FL, FW}: m_hat, L, U, the sigma by component with the shared / non-shared split of the 2026-10-16 decision, the quantity flags, and
per case the qc block (flags, `mask_anomaly`, view-level unsupported shares, `hull_reliable`) and the names of the starts to run.

Sigma convention (decision thread, 2026-10-16):
  shared      plane, block_scale           the same calibration moves B4 and the fit alike and cancels in their difference; not in kappa
  nonshared   fx, contour, mask, height    only B4 has them; kappa_j = min(tau_j, k * nonshared.rss)
              (`fx`: the focal length draw of the physical Monte Carlo, K scaled and the pose re-solved from the board plane; B4 reacts to it by
              about 0.0-0.3 mm per 1 % fx, `fx.mm_per_pct`.  `contour` holds the contour noise through the heel / toe tangent-sphere fits)
  pose        reported on its own: it is shared in principle (the fit uses the same cameras) but it is not in the decided shared list, because the
              sensitivities of B4 and of the fit to the pose need not be equal; `nonshared_rss_with_pose` is the conservative kappa source
  model_proxy B4 error that the Monte Carlo does not have (shape misfit), the residual spread of the raw estimate against the scan on Foot3D beyond the Monte-Carlo variance (`model_sigma_mm` of `foot3d_b4_error`, dev estimate)

    python scripts/b4_export_mvp.py --c5 <b4_run_c5 dir or direct_measurements.json> --foot3d <b4_eval_foot3d dir> --data <FootTriRecon-data> \\
        [--sensitivity focal_sensitivity.json] [--axis-meshes <dir or zip of chain meshes> [--axis-mesh-units mm|m]] --out mvp_direct_measurements.json

B4 axis check (v2, `measurement.b4_axis_check`): with --axis-meshes the direction of B4's heel-to-toe vector is compared with that of the chain mesh of the same case (the fitted mesh that exists before the MVP:
C5 `<group with __>/candidate_mm.obj` or `<group with __>.obj`; Foot3D `<case>/mesh.obj` or `<case>.obj`; a directory or a zip, mm or m).  More than 90 degrees is an end swap: the case gets `qc.b4_axis_reversed`
and the flag `b4_axis_reversed`, its FL and FW entries are taken out (the MVP reads a record without sizes as "B4 not available": no constraint) and kept as `b4_withheld` for diagnostics.  A case that cannot be checked
keeps its B4 (`qc.axis_check.checked` false).
"""
import argparse
import json
import math
import os
import sys
import tempfile
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement import b4_axis_check as axc  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
UNSUPPORTED_MAX = 0.25                                       # direct_measure.qc: share of unsupported pixels of a view above which `mask_anomaly` is set
SHARED = ('plane', 'block_scale')
NONSHARED = ('fx', 'contour', 'mask', 'height')
SIGMA_MODEL_FLOOR = 0.3
TAU = {'FL': 2.76, 'FW': 1.11}                               # sigma_req of C8 (FW: the BW value as proxy), the task tolerance of the MVP spec


def scrub(x):
    """NaN / inf -> None, numpy scalars -> python, recursively (strict JSON)."""
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [scrub(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def rss(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return float(math.sqrt(sum(x * x for x in v)))


def quantity(q, d, f_rel, slope):
    comp = d['sigma_components']
    sh, ns = comp['shared'], comp['nonshared']
    sigma = dict(
        shared=dict(plane=sh['plane'], block_scale=sh['block_scale'], rss=rss([sh['plane'], sh['block_scale']])),
        nonshared=dict(fx=sh['focal'], contour=ns['contour'], mask=ns['mask'], height=ns['height'], rss=rss([sh['focal'], ns['contour'], ns['mask'], ns['height']])),
        pose=sh['pose'])
    sigma['nonshared_rss'] = sigma['nonshared']['rss']
    sigma['nonshared_rss_with_pose'] = rss([sigma['nonshared']['rss'], sh['pose']])
    sigma['shared_rss'] = sigma['shared']['rss']
    sigma['total_rss'] = rss([sigma['shared']['rss'], sigma['nonshared']['rss'], sh['pose']])
    bounds_only = bool(d['bounds_only']) or d['raw_estimate'] is None or not math.isfinite(d['raw_estimate'])   # no estimate (failed MC draws, masks contradict): the hull is all there is
    out = dict(
        m_hat=None if bounds_only else d['raw_estimate'], m_hat_raw=d['raw_estimate'],
        L=0.0 if bounds_only else d['lower'], U=d['hull_upper'] if bounds_only else d['upper'], hull_upper=d['hull_upper'],
        bounds_only=bounds_only, flags=list(d['flags']) + (['no_estimate'] if bounds_only and not d['bounds_only'] else []), sigma=sigma, tau=TAU[q],
        fx=dict(rel_sigma=f_rel, mm_per_pct=slope.get(q) if slope else None, sigma_mm=sh['focal']))
    return out


def apply_axis(out, axis):
    """Put the result of `measurement.b4_axis_check.axis_check` into a case record of the MVP file (in place, returned; `axis` None: untouched).  An end swap of B4 (`axis['reversed']`) takes the FL and FW
    entries out of the record (kept under `b4_withheld`) and sets `qc.b4_axis_reversed` and the flag `b4_axis_reversed`, so that the MVP reads the case as one without B4; a case that could not be checked
    keeps its B4 (`qc.axis_check.checked` false, flag `b4_axis_unchecked`)."""
    if axis is None:
        return out
    swapped = bool(axis.get('reversed'))
    if axis.get('flag') and axis['flag'] not in out['qc']['flags']:
        out['qc']['flags'].append(axis['flag'])
    out['qc']['b4_axis_reversed'] = swapped
    out['qc']['axis_check'] = {k: axis.get(k) for k in ('checked', 'angle_deg', 'reversed', 'reason', 'b4_vector', 'mesh_vector')}
    if swapped:
        withheld = {q: out.pop(q) for q in ('FL', 'FW') if q in out}
        if withheld:
            out['b4_withheld'] = withheld                       # the numbers of a B4 whose ends are swapped: diagnostics only, not an input and not in the B4-alone column
    return out


def case_record(rec, dataset, hull_info, f_rel, slope, axis=None):
    """One case of the MVP file.  `axis`: result of `measurement.b4_axis_check.axis_check` (None: not checked), see `apply_axis`."""
    d = rec['direct']
    qc = d['qc']
    flags = list(qc['flags'])
    unsupported = qc['view_unsupported']
    names = list(unsupported)
    out = dict(
        dataset=dataset, footedness=rec.get('footedness') or rec.get('side'), views=names,
        FL=quantity('FL', d['FL'], f_rel, slope), FW=quantity('FW', d['FW'], f_rel, slope),
        qc=dict(flags=flags, mask_anomaly='mask_anomaly' in flags, view_unsupported=unsupported,
                mask_anomaly_views=[v for v, s in unsupported.items() if s > UNSUPPORTED_MAX],
                hull_reliable=hull_info['hull_reliable'], views_supporting=qc['views_supporting'],
                view_pose_uncertain=[f.split(':')[1] for f in flags if f.startswith('view_pose_uncertain:')],
                sam_low_score_views=[f.split(':')[1] for f in flags if f.startswith('sam_low_score:')]),
        starts=dict(
            official=dict(legacy_name='official', run=True),
            prior_fwd=dict(legacy_name=hull_info['prior_fwd'], run=True),
            prior_rev=dict(legacy_name=hull_info['prior_rev'], run=not hull_info['hull_reliable'])),
        starts_to_run=['official', 'prior_fwd'] + ([] if hull_info['hull_reliable'] else ['prior_rev']),
        method=dict(mask_source=rec.get('mask_source', rec.get('kind')), focal_model=rec.get('focal_model'), n_mc=d['mc']['n_samples'], mc_failed=d['mc']['n_failed']))
    apply_axis(out, axis)
    if rec.get('truth'):
        out['truth_dev'] = rec['truth']                      # Foot3D scan sizes, for the development evaluation only (never an input of the fit)
    return out


def foot3d_error(cases):
    """Error of the raw B4 estimate against the scan on the usable Foot3D cases (aggregate, dev estimate).  `model_sigma` = the part of the residual spread
    (about the mean error) beyond the Monte-Carlo variance of the same cases, floored at 0.3 mm: the convention of b4_analyze_foot3d.fit_intercept_calibration."""
    res = {}
    for q in ('FL', 'FW'):
        use = [c for c in cases.values() if c['dataset'] == 'foot3d' and c['truth_dev'] and not c['qc']['mask_anomaly'] and c.get(q) and not c[q]['bounds_only']]
        e = np.array([c[q]['m_hat_raw'] - c['truth_dev'][q] for c in use])
        mc = np.array([c[q]['sigma']['total_rss'] for c in use])
        model = float(np.sqrt(max(np.mean((e - e.mean()) ** 2) - np.mean(mc ** 2), SIGMA_MODEL_FLOOR ** 2)))
        res[q] = dict(n=int(len(e)), bias_mm=float(e.mean()), median_mm=float(np.median(e)), sd_mm=float(e.std(ddof=1)), mae_mm=float(np.abs(e).mean()), rmse_mm=float(np.sqrt((e ** 2).mean())),
                      mc_rms_mm=float(np.sqrt(np.mean(mc ** 2))), model_sigma_mm=model)
    return res


def load_dir_or_file(p):
    return json.load(open(os.path.join(p, 'direct_measurements.json') if os.path.isdir(p) else p))


def axis_mesh(src, name, units='mm'):
    """(V, F) in millimetres, ground at z = 0, of the chain mesh `name` (`people1__leftfoot__leftfoot2` or `0035`) in a directory or a zip: `<name>.obj`, `<name>/mesh.obj`, `<name>/candidate_mm.obj`
    (a zip may have a folder in front).  None where there is none."""
    cands = (f'{name}.obj', f'{name}/mesh.obj', f'{name}/candidate_mm.obj')
    if os.path.isdir(src):
        path = next((os.path.join(src, c) for c in cands if os.path.exists(os.path.join(src, c))), None)
        if path is None:
            return None
        V, F = load_obj(path)
    else:
        with zipfile.ZipFile(src) as z:
            member = next((n for n in z.namelist() if any(n == c or n.endswith('/' + c) for c in cands)), None)
            if member is None:
                return None
            with tempfile.TemporaryDirectory() as td:
                tmp = os.path.join(td, 'mesh.obj')
                with open(tmp, 'wb') as fh:
                    fh.write(z.read(member))
                V, F = load_obj(tmp)
    return axc.prepare_mesh(V, units), F


def axis_of(rec, src, name, units):
    """`axis_check` of one B4 record against the chain mesh `name` of `src` (None without `src`; a missing mesh is 'not checked')."""
    if not src:
        return None
    m = axis_mesh(src, name, units)
    if m is None:
        return dict(checked=False, angle_deg=None, reversed=False, flag=axc.FLAG_UNCHECKED, reason='no_axis_mesh')
    return axc.axis_check(rec['direct'].get('landmarks3d'), m[0], m[1], rec.get('footedness') or rec.get('side'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--c5', required=True, help='output of b4_run_c5.py (directory or direct_measurements.json)')
    ap.add_argument('--foot3d', required=True, help='output directory of b4_eval_foot3d.py (records <case>_<kind>.json)')
    ap.add_argument('--kind', default='sam')
    ap.add_argument('--data', required=True)
    ap.add_argument('--sensitivity', default=None, help='focal_sensitivity.json of b4_focal_sensitivity.py (deterministic slopes of the C5 groups)')
    ap.add_argument('--axis-meshes', default=None, help='directory or zip of the chain meshes of the cases (before the MVP): the B4 heel-to-toe direction is checked against them (v2)')
    ap.add_argument('--axis-mesh-units', choices=['mm', 'm'], default='mm')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    c5 = load_dir_or_file(a.c5)
    sens = {r['group']: r['slopes'] for r in json.load(open(a.sensitivity))['rows']} if a.sensitivity else {}
    names_c5 = json.load(open(os.path.join(a.data, 'derived', 'c5', 'multistart', 'start_names_c5.json')))
    names_f3 = json.load(open(os.path.join(a.data, 'derived', 'c2_foot3d', 'start_names_foot3d.json')))
    cases = {}
    for g, rec in sorted(c5.items()):
        if 'error' in rec:
            cases[f'c5/{g}'] = dict(dataset='c5', error=rec['error'][-300:])
            continue
        n = names_c5[g]
        hull = dict(hull_reliable='mask_anomaly' not in rec['direct']['qc']['flags'], prior_fwd=n['prior_fwd'], prior_rev=n['prior_rev'])
        s = sens.get(g)
        slope = dict(FL=s['B_FL'], FW=s['B_FW']) if s else None
        cases[f'c5/{g}'] = case_record(rec, 'c5', hull, rec['f_rel_sigma'], slope, axis_of(rec, a.axis_meshes, g.replace('/', '__'), a.axis_mesh_units))
    for f in sorted(os.listdir(a.foot3d)):
        if not f.endswith(f'_{a.kind}.json'):
            continue
        rec = json.load(open(os.path.join(a.foot3d, f)))
        sid = rec['sid']
        if 'error' in rec:
            cases[f'foot3d/{sid}'] = dict(dataset='foot3d', error=rec['error'][-300:])
            continue
        n = names_f3[sid]
        hull = dict(hull_reliable=bool(n['hull_reliable']), prior_fwd=n['prior_fwd'], prior_rev=n['prior_rev'])
        cases[f'foot3d/{sid}'] = case_record(rec, 'foot3d', hull, rec['f_rel_sigma'], None, axis_of(rec, a.axis_meshes, sid, a.axis_mesh_units))
    err = foot3d_error(cases)
    for c in cases.values():
        if 'error' in c:
            continue
        for q in ('FL', 'FW'):
            if q not in c:                                   # B4 withheld (axis reversed)
                continue
            c[q]['sigma']['model_proxy'] = err[q]['model_sigma_mm']
            c[q]['sigma']['nonshared_rss_with_model'] = rss([c[q]['sigma']['nonshared_rss'], err[q]['model_sigma_mm']])
    out = dict(
        schema='mvp_direct_measurements/1',
        convention=__doc__.split('\n\n')[1],
        notes=dict(
            m_hat='raw B4 estimate (no bias correction); null where the quantity is bounds_only (then [L, U] = [0, hull_upper] is all there is)',
            L_U='95 % Monte-Carlo interval of the estimate, upper clipped by the visual-hull bound; hull_upper is the hard bound. bounds_only: L = 0',
            hull_reliable='C5: no mask_anomaly (all three views usable); Foot3D: start_names_foot3d.json of the learning thread (three usable masks)',
            starts='official / prior_fwd / prior_rev; legacy_name is the name in the chain files (C5 prior_flip0/1, Foot3D prior_flip0_s1/prior_flip1_s1); prior_rev runs only where the hull is not reliable',
            mask_anomaly='set-level flag of direct_measure.qc (a view whose pixels are contradicted by the others, share > 0.25); mask_anomaly_views names the views above the threshold; B4 counts as missing',
            truth_dev='Foot3D scan FL, FW: development evaluation only',
            foot3d_error='error of m_hat_raw against the scan on the usable Foot3D cases (SAM unrefined); model_proxy = model_sigma_mm = sqrt(residual variance - mean MC variance), floor 0.3 mm'),
        provenance='dev_estimate', foot3d_b4_error=err, cases=cases)
    json.dump(scrub(out), open(a.out, 'w'), indent=1, allow_nan=False)
    print(f'{len(cases)} cases -> {a.out}')
    for q, v in err.items():
        print(q, v)


if __name__ == '__main__':
    main()
