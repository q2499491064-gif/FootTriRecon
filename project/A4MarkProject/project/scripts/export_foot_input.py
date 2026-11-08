"""Write the file contract `foot_input/` of one foot mesh (measurement, ground convention, uncertainty); see measurement/contract_export.py.

    python scripts/export_foot_input.py --mesh fit.obj --out foot_input [--unit auto|mm|m] [--footedness left|right] [--ground scene|contact]
        [--fit-json fit_mvp.json]                      flags of the fit (mvp_*, contact_fail, ...) are carried into qc.flags
        [--direct mvp_direct_measurements.json --case c5/people1/leftfoot/leftfoot2 [--tier tight|pose|model] [--bias-mode sigma|bias|none]
         [--fit-rms fit_rms.json] [--group-sd group_sd.json]]
                                                       {"FL": rms, "FW": rms}: RMS of the constrained fit on Foot3D (E1, without the shared terms; the larger of
                                                       sqrt(rms^2 + shared^2) and the B4 sigma is used); group_sd: pooled within-group SD of E2 (lower limit)
        [--table default|none|dev_table.json]          {"std": {...}, "bias": {...}, "source": "..."} for the quantities B4 does not give; default = the bundled
                                                       Foot3D table (measurement/dev_error_table.json)
        [--formal-cov formal_cov.json --group people1/leftfoot/leftfoot2 | --sigma-ground 0.4]
        [--rho 0.5]
        [--girth-targets mvp_girth_targets.json --girth-case foot3d/0035 [--girth-planes planes.json] [--girth-table girth_estimate_table.json]]
                                                       BG and IG_GB as the B4 regression centre (contract foot-input-v1.1, `girth_estimates` in foot_measure.json): the centre, inputs and sigma_reg of the
                                                       case from the girth targets file (`b4_export_girth_targets.py`), the hold-out term and the correlations from the table (default: the bundled one), the
                                                       measuring planes of B4 from planes.json ({"ball": {origin, normal}, "ig_gb": {...}} in the frame of the mesh, `girth_estimate.b4_planes`; the photo groups of the targets file carry them as `b4_planes`); --bias-mode
                                                       decides where the IG_GB hold-out term goes (sigma: into std, default).  A case whose B4 flags say axis_unstable or FL / FW bounds only (heel / toe / fw underconstrained) gets no block: the planes of B4 sit at fractions of the B4 FL
                                                       along the B4 axis, so they move with an FL that is only an interval (5 mm of FL: a station by about 3.5 mm, the girth by 1.5-2 mm, a term sigma_G does not have).
                                                       The group-level flags of B4 of the case (`b4_qc.flags` of the targets file, plus `b4_axis_reversed` / `mask_anomaly` where the case says so) go into `qc.flags` of
                                                       foot_measure.json behind the prefix `b4:`, with or without the block (`girth_estimate.b4_qc_flags`).

Exit code 2 when the case cannot be exported (a required quantity is undefined); the reason is printed.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from measurement import girth_estimate as ge  # noqa: E402
from measurement.contract_export import ASSUMED_RHO, ContractExportError, export_foot_input  # noqa: E402
from measurement.objio import load_obj  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--unit', default='auto', choices=['auto', 'mm', 'm'])
    ap.add_argument('--footedness', choices=['left', 'right'])
    ap.add_argument('--ground', default='scene', choices=['scene', 'contact'])
    ap.add_argument('--fit-json')
    ap.add_argument('--direct')
    ap.add_argument('--case')
    ap.add_argument('--tier', default='model', choices=['tight', 'pose', 'model'])
    ap.add_argument('--bias-mode', default='sigma', choices=['sigma', 'bias', 'none'], help='the mean error of B4 on Foot3D: as a sigma term (default), in bias, or left out')
    ap.add_argument('--fit-rms')
    ap.add_argument('--group-sd')
    ap.add_argument('--table', default='default')
    ap.add_argument('--formal-cov')
    ap.add_argument('--group')
    ap.add_argument('--sigma-ground', type=float)
    ap.add_argument('--rho', type=float, default=ASSUMED_RHO)
    ap.add_argument('--girth-targets')
    ap.add_argument('--girth-case')
    ap.add_argument('--girth-planes')
    ap.add_argument('--girth-table')
    a = ap.parse_args()
    V, F = load_obj(a.mesh)
    flags = []
    if a.fit_json:
        flags = list(json.load(open(a.fit_json)).get('flags', []))
    direct, b4_err = None, None
    if a.direct:
        if not a.case:
            ap.error('--direct needs --case')
        doc = json.load(open(a.direct))
        direct, b4_err = doc['cases'][a.case], doc.get('foot3d_b4_error')
    table = 'default' if a.table == 'default' else (None if a.table == 'none' else json.load(open(a.table)))
    fit_rms = json.load(open(a.fit_rms)) if a.fit_rms else None
    group_sd = json.load(open(a.group_sd)) if a.group_sd else None
    formal = None
    if a.formal_cov:
        if not a.group:
            ap.error('--formal-cov needs --group')
        formal = json.load(open(a.formal_cov))[a.group]
    girth, girth_skipped, b4_flags = None, None, ()
    if a.girth_targets:
        if not a.girth_case:
            ap.error('--girth-targets needs --girth-case')
        doc = json.load(open(a.girth_targets, encoding='utf-8'))
        if not str(doc.get('schema', '')).startswith('mvp_girth_targets/'):
            ap.error(f"--girth-targets: not a girth targets file (schema {doc.get('schema')!r})")
        if a.girth_case not in doc['cases']:
            ap.error(f'--girth-targets: no case {a.girth_case}')
        case = doc['cases'][a.girth_case]
        b4_flags = ge.b4_qc_flags(case.get('b4_qc'))                                                   # the flags of the B4 group, behind `b4:`, into qc.flags whether or not the block is written
        planes = json.load(open(a.girth_planes, encoding='utf-8')) if a.girth_planes else case.get('b4_planes')           # photo groups carry their planes
        gtable = json.load(open(a.girth_table, encoding='utf-8')) if a.girth_table else None
        unstable = ge.unreliable_planes(case.get('b4_qc', {}).get('flags'))
        if unstable:
            girth_skipped = dict(case=a.girth_case, reason='b4_planes_unreliable', flags=unstable)
            print(f"no girth estimate for {a.girth_case}: the planes of B4 are not reliable ({', '.join(unstable)}: FL / FW only as bounds or an unstable axis): exported without girth_estimates")
        else:
            try:
                gm = {'girth_method': doc['girth_method'], 'width': doc.get('width')} if doc.get('girth_method') else None       # v2 targets name their width rule in the block; v1 as before
                girth = ge.build_block(case['planes'], doc['regression'], gtable, a.bias_mode, planes, extra=gm)
            except ge.GirthEstimateError as e:
                print('NOT EXPORTED:', e)
                sys.exit(2)
            if girth is None:
                print(f'no girth estimate for {a.girth_case} (no usable B4 section): exported without girth_estimates')
    try:
        info = export_foot_input(a.out, V, F, a.footedness, a.unit, a.ground, flags, direct, a.tier, table, a.rho, formal, a.group, a.sigma_ground,
                                 extra_info=dict(mesh=os.path.basename(a.mesh), case=a.case, tier=a.tier, bias_mode=a.bias_mode, **({'girth_estimates_skipped': girth_skipped} if girth_skipped else {}), **({'b4_flags': list(b4_flags)} if b4_flags else {})), foot3d_b4_error=b4_err,
                                 bias_mode=a.bias_mode, fit_rms=fit_rms, group_sd=group_sd, girth_estimates=girth, b4_flags=b4_flags)
    except ContractExportError as e:
        print('NOT EXPORTED:', e)
        sys.exit(2)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
