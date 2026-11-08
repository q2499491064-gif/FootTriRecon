"""Part-1 -> part-2 file contract exporter: a foot mesh in, the directory `foot_input/` out.

    foot_input/
      foot_mm.obj            triangle mesh in millimetres, floor z = 0 (world frame)
      foot_measure.json      the specification v2.5 measurement of exactly this mesh, strict JSON, with the fields the loader requires; `contract_version` foot-input-v1.1; optional `girth_estimates`
      foot_uncertainty.json  uncertainty of the measured values: bias, std, corr, the common ground term, provenance, the components declaration; `version` uncertainty-v1.1, `std_source_kind` per quantity
      export_info.json       how the files were made (inputs, conventions, flags); not part of the contract

The contract is `project/shoe_cavity/src/shoe_cavity/contract.py` (module docstring); the quality rules are `quality.py` (P4).  This module imports
nothing from `shoe_cavity`; the two parts meet only in the files.

Gaps of the contract rehearsal (PR #31) that this exporter closes:

P1  `measure_foot` returns a dict that is not a loadable `foot_measure.json`: `footedness` (an input, not echoed), `units`, `frame`, `spec_version`
    are added; NaN values become null (strict JSON); `axis` gets its origin (the pternion); the station planes `m1_station` and `m5_station` are
    added; landmarks that are undefined (all NaN) are dropped.  A quantity the contract requires that is not finite is an error, not a null: the
    case cannot go to part 2 (`ContractExportError`).
P2  Ground convention.  `ground="scene"` (default): the mesh as it is; the floor is z = 0 (for the project chain the calibration paper plane), and
    the measured plantar contact height `qc.floor_offset` is written so that the loader's floor rules (P4 1.4) can act.  `ground="contact"`: the mesh
    is lowered by its own contact height first (Foot3D: z = 0 of the dataset is not the floor of the foot); the lowering is written to `qc.ground`.
    `sigma_ground` is max(sigma_plane of the group from the B2 formal covariance, 0.4 mm), the loader's own floor, with the coefficients of
    specification 6.4.
P3  The uncertainty file.  FL and FW come from the direct measurement (B4) when the fit was constrained by it.  Before the E1 evaluation (MVP specification
    section 6, correction of 2026-10-17): sigma^2 = (non-shared sigma of the chosen tier)^2 + (camera pose, when the tier does not hold it)^2 + the shared
    terms (paper plane, block scale)^2 [+ the mean error of B4 on Foot3D, see below], NOT truncated by kappa or tau (kappa is the half width of the constraint,
    tau a task tolerance, neither is an error: the fit is held within m_hat +- kappa and m_hat carries all the error of B4).  After E1: sigma = max(sqrt(RMS_E1^2 +
    shared^2), sigma_B4) with RMS_E1 the error of the constrained fit on Foot3D (`fit_rms`; the Foot3D cameras come from the truth, so the shared terms are not in
    that RMS and are added before the comparison).  The within-foot-group SD of E2 is a lower limit (`group_sd`, the pooled SD of the groups weighted by their degrees
    of freedom, per quantity).  Every other quantity comes from a table (bias and std): by default `dev_error_table.json` (the fit-minus-scan error of the 13 Foot3D
    cases of P0 step 1, convention 1a); a quantity that is in neither stays at the assumed development sigma of the contract and the case gets the flag
    `assumed_sigma_unvalidated:<q>`.  `provenance` stays `dev_estimate`.  The B4 error on Foot3D has a mean (SAM masks: FL +2.7, FW +1.4 mm) that is outside the
    Monte Carlo sigma and the model term (both are spreads about that mean); before E1 it is added to the sigma in quadrature (`bias_mode="sigma"`, default: the sign
    on the project photos is unknown until the rigid-object calibration), or written into `bias` (`"bias"`), or left out (`"none"`).  The same switch governs the
    bias of the table quantities (measured on Foot3D with unconstrained fits, not known to carry over to the project chain): by default sigma = sqrt(SD^2 + bias^2) and bias 0.
    The file declares `components: ["intrinsics"]` when the B4 sigma contains its own fx term (physical convention: K scaled, pose re-solved), so that a
    loader that reads the declaration does not add the fx term again; a loader that does not read it adds FL 0.30, FW 0.24, IG_GB 0.52 mm on top of a
    `dev_estimate` file (conservative; the file's notes say so).

v1.1 (decision thread 2026-10-19).  `std_source_kind` says per quantity where its std comes from: `b4` (the direct measurement), `table` (a development error table), `regression` (the B4 regression centre of
BG or IG_GB), `assumed` (the contract's assumed sigma); `std_source` stays the free text.  The block `girth_estimates` of `foot_measure.json` (`girth_estimate.py`) gives BG and IG_GB as the regression centre
G_hat of the B4 section width and height with std, bias and the correlations with the other quantities, the measuring planes B4 used, and `includes_intrinsics` (false: the std has no fx term; the loader adds it);
the top-level BG and IG_GB stay the values measured on the mesh.  With the block, BG and IG_GB of the uncertainty file take its std and bias (kind `regression`) and the correlations go into `corr`.  Files
without the block are written as before with the new version strings.

Flag names written here beyond those of `measure_foot`: `footedness_inferred` (the side comes from the mesh, not from the capture record);
`assumed_sigma_unvalidated:<q>` (the sigma of q is the contract's assumed value, not measured); `fit_*` flags passed through from the fit (`mvp_*`,
`start_ambiguous`, `contact_fail`, `penetration_fail`, ...) as they are; `b4:<flag>` the group-level flags of B4 behind the prefix, as they are (`girth_estimate.b4_qc_flags`: `b4:uncalibrated`,
`b4:hw_regression_estimate`, `b4:sam_low_score:<view>`, `b4:edge_contact_endpoint:<q>`, `b4:view_pose_uncertain:<view>`, `b4:b4_axis_reversed`, ...), written with or without a `girth_estimates` block, for the loader to
judge and for tracing a value back to its group.
"""
import json
import math
import os

import numpy as np

from . import girth_estimate as ge
from .foot_measure import DEFAULTS, SPEC_VERSION, measure_foot

CONTRACT_VERSION = 'foot-input-v1.1'          # foot_measure.json `contract_version`
UNCERTAINTY_VERSION = 'uncertainty-v1.1'     # foot_uncertainty.json `version`
STD_SOURCE_KINDS = ('b4', 'table', 'regression', 'assumed')   # foot_uncertainty.json `std_source_kind`, per quantity
KEY_QUANTITIES = ('FL', 'FW', 'BG', 'IG', 'IH', 'HW')
OPTIONAL_UNCERTAIN = ('BW', 'IG_GB', 'TH', 'BH', 'HPH')
UNCERTAIN = KEY_QUANTITIES + OPTIONAL_UNCERTAIN
ASSUMED_SIGMA = {'FL': 1.2, 'FW': 1.5, 'BG': 2.5, 'IG': 2.5, 'IH': 2.0, 'HW': 1.5, 'BW': 1.5, 'IG_GB': 2.5, 'TH': 2.0, 'BH': 2.0, 'HPH': 2.0}   # contract.ASSUMED_SIGMA
ASSUMED_RHO = 0.5
GROUND_COEFF = {'BG': 2.0, 'IG': 2.0, 'IG_GB': 1.9, 'IH': 1.0, 'TH': 1.0, 'BH': 1.0, 'HPH': 1.0, 'HW': 0.15}   # specification 6.4 (and the measured IG_GB 1.9)
GROUND_SIGMA_FLOOR = 0.4          # mm, the loader's floor for sigma_ground (paper flatness, thickness and contact deformation are not in the B2 Monte Carlo)
PLANE_HEIGHTS = ('0.0', '20.0', '40.0', '60.0', '80.0', '100.0')
TIERS = {'tight': 'nonshared_rss', 'pose': 'nonshared_rss_with_pose', 'model': 'nonshared_rss_with_model'}
UNCONSTRAINED_FLAGS = ('mvp_b4_bounds_only', 'mvp_interval_conflict', 'mvp_b4_unavailable', 'mvp_b4_mask_anomaly', 'mvp_constraint_unmet')


class ContractExportError(ValueError):
    """The case cannot be exported (a required quantity is undefined, the mesh is implausible)."""


def sanitise(o):
    """NaN / inf -> None, numpy -> python (what a strict JSON writer needs)."""
    if isinstance(o, dict):
        return {str(k): sanitise(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [sanitise(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def to_mm(V, unit='auto'):
    V = np.asarray(V, float)
    ext = float(np.ptp(V[:, :2], axis=0).max())
    if unit == 'auto':
        unit = 'm' if ext < 5.0 else 'mm'
    if unit == 'm':
        return V * 1000.0
    if unit != 'mm':
        raise ContractExportError(f'unit must be mm, m or auto, got {unit!r}')
    return V


def write_obj(path, V, F):
    with open(path, 'w') as fh:
        np.savetxt(fh, V, fmt='v %.4f %.4f %.4f')
        np.savetxt(fh, np.asarray(F, int) + 1, fmt='f %d %d %d')


def infer_footedness(medial_sign):
    """`measure_foot` gives the medial side as the sign of the axis normal: -1 is a left foot (the convention of the Foot3D evaluation)."""
    return 'left' if int(medial_sign) == -1 else 'right'


# ------------------------------------------------------------------------------------------------------------- P1 / P2: mesh and measurement

def measure_for_contract(V_mm, F, footedness=None, ground='scene', extra_flags=()):
    """Specification v2.5 measurement of the mesh in the ground convention; returns (V_exported, measure dict, ground info).

    footedness None: inferred from the mesh (flag `footedness_inferred`).  ground "scene" | "contact" (see the module docstring).
    """
    V = np.asarray(V_mm, float)
    F = np.asarray(F, int)
    inferred = footedness is None
    try:
        first = measure_foot(V, F, footedness)
        if inferred:
            footedness = infer_footedness(first['medial_sign'])
            first = measure_foot(V, F, footedness)
    except ValueError as e:                  # implausible extent (units) and the like
        raise ContractExportError(f'measurement failed: {e}') from e
    z_in = float(first['qc']['floor_offset'])
    lowered = 0.0
    if ground == 'contact':
        lowered = z_in
        V = V - np.array([0.0, 0.0, lowered])
        m = measure_foot(V, F, footedness)
    elif ground == 'scene':
        m = first
    else:
        raise ContractExportError(f'ground must be scene or contact, got {ground!r}')
    flags = sorted(set(m['qc']['flags']) | set(extra_flags) | ({'footedness_inferred'} if inferred else set()))
    info = dict(convention=ground, contact_height_input_mm=z_in, lowered_by_mm=lowered, footedness=footedness, footedness_inferred=inferred)
    out = sanitise({k: v for k, v in m.items() if k not in ('params', 'medial_sign')})
    out['spec_version'] = SPEC_VERSION
    out['version'] = SPEC_VERSION
    out['units'] = 'mm'
    out['footedness'] = footedness
    out['frame'] = 'world'
    out['floor_zone'] = None
    out['medial_sign'] = int(m['medial_sign'])
    # axis: origin = the pternion (rearmost heel point), direction = the toe direction in the floor plane
    pt = out['landmarks'].get('pternion')
    out['axis'] = dict(origin=pt, direction=out['axis']['direction'] + [0.0] if len(out['axis']['direction']) == 2 else out['axis']['direction'])
    # undefined landmarks (all NaN triples) are left out
    out['landmarks'] = {k: v for k, v in out['landmarks'].items() if v is not None and all(x is not None for x in v)}
    # station planes: vertical, normal = the axis direction, at u FL from the heel (the origin of plane "50" is at s0 + 0.5 FL)
    ax = np.array(out['axis']['direction'][:2], float)
    o50 = np.array(out['planes']['50']['origin'][:2], float)
    s0 = float(o50 @ ax) - 0.5 * out['FL']
    nax = [float(ax[0]), float(ax[1]), 0.0]
    for tag, u in (('m1_station', DEFAULTS['ball_u_m1']), ('m5_station', DEFAULTS['ball_u_m5'])):
        out['planes'][tag] = dict(origin=[float(ax[0] * (s0 + u * out['FL'])), float(ax[1] * (s0 + u * out['FL'])), 0.0], normal=nax)
    out['qc']['flags'] = flags
    out['qc']['ground'] = info
    missing = [q for q in KEY_QUANTITIES if out.get(q) is None]
    if missing:
        raise ContractExportError(f'required quantities undefined: {missing} (flags: {flags})')
    for tag in ('ball',):
        if tag not in out['planes']:
            raise ContractExportError('the ball plane is undefined (ball station empty): BG and BW have no definition')
    return V, out, info


# ------------------------------------------------------------------------------------------------------------- P2 / P3: uncertainty

def sigma_plane_of_group(entry):
    """sigma_plane of a capture group: the largest rms of the paper-plane height error over the heights 0..100 mm (B2 formal covariance, v2 lock)."""
    err = entry['err_z_by_height']
    return float(max(err[h]['rms'] for h in PLANE_HEIGHTS if h in err))


def ground_block(formal_entry=None, group=None, sigma_ground=None, floor=GROUND_SIGMA_FLOOR, why=''):
    if sigma_ground is not None:
        value, src = float(sigma_ground), f'given: {sigma_ground:g} mm. {why}'.strip()
    elif formal_entry is not None:
        sp = sigma_plane_of_group(formal_entry)
        value = max(sp, floor)
        src = (f'B2 locked v2 formal covariance, group {group}: sigma_plane = {sp:.3f} mm (rms of the paper-plane height error over 0-100 mm), raised to the '
               f'{floor:g} mm floor (flatness, thickness and contact deformation of the paper are not in the Monte Carlo)')
    else:
        value, src = float(floor), f'placeholder floor {floor:g} mm: no per-group Monte Carlo for this mesh. {why}'.strip()
    return dict(value=value, coefficients=dict(GROUND_COEFF), source=src)


def b4_std(entry, q, tier='model', bias_mm=0.0, fit_rms=None, group_sd=None):
    """Standard deviation of quantity q (FL or FW) of a fit constrained by its direct measurement (MVP specification 6, correction of 2026-10-17).

    sigma_B4 = sqrt(nonshared(tier)^2 + pose^2 [only when the tier does not hold the pose] + shared^2 + bias^2); `bias_mm` is the mean error of B4 on Foot3D when
    it is carried as a sigma term.  `fit_rms` = RMS_E1, the error of the constrained fit on Foot3D (without the shared terms): sigma = max(sqrt(RMS^2 + shared^2),
    sigma_B4).  `group_sd` = the pooled within-foot-group SD of E2: sigma is not below it.  Returns (std, components dict) or None if B4 has no estimate."""
    d = entry.get(q)
    if d is None or d.get('bounds_only') or d.get('m_hat') is None:
        return None
    s = d['sigma']
    ns = float(s[TIERS[tier]])
    pose = float(s['pose'])
    sh = float(s['shared_rss'])
    pose_extra = 0.0 if tier == 'pose' else pose          # the tier 'pose' holds the pose, 'tight' and 'model' do not: every component once
    std = math.sqrt(ns ** 2 + pose_extra ** 2 + sh ** 2 + float(bias_mm) ** 2)
    comp = dict(nonshared=ns, shared=sh, tier=tier, pose=pose, b4_bias_term=abs(float(bias_mm)), b4_total=std)
    comp.update({n: float(v) for n, v in s['nonshared'].items() if n != 'rss'})
    comp.update({'shared_' + n: float(v) for n, v in s['shared'].items() if n != 'rss'})
    if tier == 'model':
        comp['model'] = float(s['model_proxy'])
    if fit_rms is not None:
        e1 = math.hypot(float(fit_rms), sh)
        comp['fit_rms_with_shared'] = e1
        if e1 > std:
            std = e1
    if group_sd is not None and group_sd > std:
        comp['group_sd_floor'] = float(group_sd)
        std = float(group_sd)
    comp['std'] = std
    return std, comp


def default_table():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dev_error_table.json'), encoding='utf-8') as fh:
        return json.load(fh)


def build_uncertainty(measure, direct=None, tier='model', table='default', rho=ASSUMED_RHO, ground=None, fit_flags=(), source=None, foot3d_b4_error=None,
                      bias_mode='sigma', fit_rms=None, group_sd=None, girth=None):
    """The contents of `foot_uncertainty.json` (a dict) and the list of quantities that stayed at the unvalidated assumed sigma.

    direct: the entry of one case of `mvp_direct_measurements.json` (or None); table: {"std": {...}, "bias": {...}, "source": "..."} for the quantities that
    do not come from the direct measurement ('default': the bundled Foot3D table; None: no table); foot3d_b4_error: the top-level `foot3d_b4_error` of the
    direct measurements file (the mean error of B4 on Foot3D); bias_mode: 'sigma' | 'bias' | 'none' (see the module docstring); fit_rms: {'FL': .., 'FW': ..}
    (RMS_E1); group_sd: {'FL': .., 'FW': ..} (E2 pooled within-group SD); girth: the `girth_estimates` block (`girth_estimate.build_block`): BG and IG_GB take its std and bias (kind `regression`) and the
    correlations of its `corr` go into the matrix."""
    table = default_table() if table == 'default' else (table or {})
    quantities = [q for q in UNCERTAIN if measure.get(q) is not None]
    unconstrained = {f.split(':')[-1] if ':' in f else '*' for f in fit_flags if f.split(':')[0] in UNCONSTRAINED_FLAGS}
    std, bias, origin, comps, unvalidated, kinds = {}, {}, {}, {}, [], {}
    for q in quantities:
        got = None
        if direct is not None and q in ('FL', 'FW') and q not in unconstrained and '*' not in unconstrained:
            b4b = float(foot3d_b4_error[q]['bias_mm']) if foot3d_b4_error and q in foot3d_b4_error else 0.0
            got = b4_std(direct, q, tier, b4b if bias_mode == 'sigma' else 0.0, (fit_rms or {}).get(q), (group_sd or {}).get(q))
            if got is not None and bias_mode == 'bias':
                bias[q] = b4b
        if got is not None:
            std[q], comps[q] = got
            c = comps[q]
            origin[q] = (f'b4 Monte Carlo, tier {tier}' + (', Foot3D mean error of B4 as sigma term' if bias_mode == 'sigma' and foot3d_b4_error else '')
                         + (', RMS of the constrained fit on Foot3D (E1)' if c.get('fit_rms_with_shared', 0) >= c['b4_total'] else '')
                         + (', E2 within-group SD floor' if 'group_sd_floor' in c else ''))
            bias.setdefault(q, 0.0)
            kinds[q] = 'b4'
        elif girth is not None and q in ge.PLANES and q in girth:
            g = girth[q]
            std[q], bias[q] = float(g['std']), float(g['bias'])
            t = g.get('terms') or {}
            origin[q] = (f"regression: UQ fBW m1 on the B4 section width and height, sigma_reg {t.get('sigma_reg', float('nan')):.2f} mm and the hold-out term {t.get('b_mv', float('nan')):.2f} mm "
                         f"(bias_mode={girth.get('bias_mode', 'sigma')}), no fx term (includes_intrinsics {str(girth.get('includes_intrinsics', False)).lower()})")
            kinds[q] = 'regression'
        elif q in (table.get('std') or {}):
            sd, b = float(table['std'][q]), float((table.get('bias') or {}).get(q, 0.0))
            if bias_mode == 'sigma':               # the bias of a table measured on Foot3D may not carry over to the project chain: it widens sigma, bias stays 0
                std[q], bias[q] = math.hypot(sd, b), 0.0
            elif bias_mode == 'bias':
                std[q], bias[q] = sd, b
            else:
                std[q], bias[q] = sd, 0.0
            origin[q] = f"table: {table.get('source', 'given')} (bias_mode={bias_mode})"
            kinds[q] = 'table'
        else:
            std[q] = ASSUMED_SIGMA[q]
            bias[q] = 0.0
            origin[q] = 'assumed development sigma of the contract (unvalidated)'
            kinds[q] = 'assumed'
            unvalidated.append(q)
    if 'BW' in std and 'FW' in std and origin['FW'].startswith('b4'):
        std['BW'] = std['FW']        # BW follows FW when FW is held by the direct measurement (the contract's own assumption: BW := FW)
        bias['BW'] = bias['FW']
        origin['BW'] = 'FW (BW follows FW)'
        kinds['BW'] = kinds['FW']
        if 'BW' in unvalidated:
            unvalidated.remove('BW')
    n = len(quantities)
    corr = np.full((n, n), float(rho))
    np.fill_diagonal(corr, 1.0)
    corr_adjusted = False
    if girth is not None:
        corr, corr_adjusted = ge.apply_corr(corr, quantities, girth)
    b4_all = all(origin.get(q, '').startswith('b4') for q in ('FL', 'FW'))
    out = {
        'version': UNCERTAINTY_VERSION,
        'source': source or ('b4-mvp-dev' if b4_all else 'dev-table'),
        'provenance': 'dev_estimate',
        'spec_version': SPEC_VERSION,
        'quantities': quantities,
        'bias': {q: bias[q] for q in quantities},
        'std': {q: std[q] for q in quantities},
        'corr': corr.tolist(),
        'samples': None,
        'std_source': origin,
        'std_source_kind': {q: kinds[q] for q in quantities},
        'unvalidated': unvalidated,
        'ground_note': 'std and corr are the error without the ground term; sigma_ground below is added by the loader',
    }
    if ground is not None:
        out['sigma_ground'] = ground
    if girth is not None:
        out['corr_note'] = (girth.get('corr_note') or '') + (' The matrix was not positive semi-definite after the entries were set: the other entries were moved as little as needed to make it so (the entries of the block are kept).' if corr_adjusted else '')
    if b4_all:
        out['components'] = ['intrinsics']
        out['component_sigma'] = {q: {kk: vv for kk, vv in comps[q].items() if isinstance(vv, float)} for q in ('FL', 'FW')}
        out['notes'] = ('FL and FW: the full B4 sigma (not truncated by kappa or tau): '
                        f'nonshared tier "{tier}" (the "model" tier adds the B4 error beyond its Monte Carlo seen on Foot3D, a spread about the mean), plus the pose when the tier does not hold it, '
                        'plus the shared terms, plus the mean error of B4 on Foot3D as a sigma term (bias_mode=' + bias_mode + '); after E1 the larger of the measured error of the '
                        'constrained fit (with the shared terms) and the B4 sigma, never below the E2 within-group SD. The B4 sigma contains its own fx term '
                        '(physical convention, K scaled and pose re-solved: FL -0.04, FW +0.02 mm per 1 % fx), declared in "components". '
                        'A loader that does not read the declaration (shoe_cavity main before the components update) adds FL 0.30, FW 0.24, IG_GB 0.52 mm for fx '
                        'on a dev_estimate file: the sigma is then counted with a fx term too many (conservative). Other quantities: see std_source. '
                        'No field-acceptance data stand behind the numbers (dev_estimate).')
    else:
        out['notes'] = ('table / assumed sigma, no direct measurement behind FL or FW (not constrained, bounds only, or no B4); the loader adds the fx term itself. '
                        'No field-acceptance data stand behind the numbers (dev_estimate).')
    if girth is not None:
        out['notes'] += (' BG and IG_GB: the UQ regression centre of the B4 section width and height (std_source_kind regression); std = sqrt(sigma_reg^2 + hold-out term^2) without a camera-intrinsics term '
                         '(the loader adds it) and without the ground term; the values are in foot_measure.json girth_estimates.')
    return out, unvalidated


# ------------------------------------------------------------------------------------------------------------- the export

def export_foot_input(out_dir, V, F, footedness=None, unit='auto', ground='scene', fit_flags=(), direct=None, tier='model', table='default', rho=ASSUMED_RHO,
                      formal_entry=None, group=None, sigma_ground=None, sigma_ground_why='', extra_info=None, foot3d_b4_error=None, bias_mode='sigma', fit_rms=None, group_sd=None,
                      girth_estimates=None, b4_flags=()):
    """Write `foot_input/` and return the info dict.  See the module docstring for the conventions.

    b4_flags: the group-level flags of B4 already behind the prefix `b4:` (`girth_estimate.b4_qc_flags`); they are added to `qc.flags` as they are and play no part in the uncertainty.

    girth_estimates: the block of `girth_estimate.build_block` (BG and IG_GB as the B4 regression centre); its `planes`, when given, are in the frame of the mesh passed in and are lowered with the mesh
    for `ground="contact"`."""
    V_mm = to_mm(V, unit)
    V_out, measure, ginfo = measure_for_contract(V_mm, F, footedness, ground, fit_flags)
    measure['contract_version'] = CONTRACT_VERSION
    plane_check = None
    if girth_estimates is not None:
        girth_estimates = json.loads(json.dumps(girth_estimates))                        # the caller's block stays as it was
        for tag, pl in (girth_estimates.get('planes') or {}).items():
            pl['origin'][2] -= ginfo['lowered_by_mm']
        measure['girth_estimates'] = girth_estimates
        plane_check = {tag: dict(zip(('origin_to_mesh_plane_mm', 'normal_angle_deg'), ge.plane_offset(pl, measure['planes'][tag])))
                       for tag, pl in (girth_estimates.get('planes') or {}).items() if tag in measure['planes']}
    gb = ground_block(formal_entry, group, sigma_ground, why=sigma_ground_why)
    unc, unvalidated = build_uncertainty(measure, direct, tier, table, rho, gb, fit_flags, None, foot3d_b4_error, bias_mode, fit_rms, group_sd, girth_estimates)
    measure['qc']['flags'] = sorted(set(measure['qc']['flags']) | {f'assumed_sigma_unvalidated:{q}' for q in unvalidated} | set(b4_flags))
    os.makedirs(out_dir, exist_ok=True)
    write_obj(os.path.join(out_dir, 'foot_mm.obj'), V_out, F)
    for name, obj in (('foot_measure.json', measure), ('foot_uncertainty.json', unc)):
        with open(os.path.join(out_dir, name), 'w', encoding='utf-8') as fh:
            json.dump(obj, fh, indent=1, allow_nan=False)
    info = dict(spec_version=SPEC_VERSION, ground=ginfo, flags=measure['qc']['flags'], std=unc['std'], bias=unc['bias'], std_source=unc['std_source'],
                provenance=unc['provenance'], components=unc.get('components'), sigma_ground=gb['value'], std_source_kind=unc['std_source_kind'],
                contract_version=CONTRACT_VERSION, uncertainty_version=UNCERTAINTY_VERSION,
                girth_estimates=None if girth_estimates is None else dict({q: dict(value=girth_estimates[q]['value'], std=girth_estimates[q]['std'], bias=girth_estimates[q]['bias'])
                                                                          for q in ge.PLANES if q in girth_estimates}, corr=girth_estimates.get('corr'), plane_check=plane_check),
                **(extra_info or {}))
    with open(os.path.join(out_dir, 'export_info.json'), 'w', encoding='utf-8') as fh:
        json.dump(sanitise(info), fh, indent=1, allow_nan=False)
    return info
