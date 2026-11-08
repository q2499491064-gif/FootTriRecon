"""The `girth_estimates` block of `foot_measure.json` (file contract foot-input-v1.1, decision thread 2026-10-19): BG and IG_GB as the UQ regression centre G_hat of the B4 section width and height.

The MVP second version tried a girth soft constraint on the fit; it did not pass the E1 criteria (`reports/MVP第二版_围度软约束_E1评测.md`), so the girth numbers that go to part 2 are the regression centres
G_hat = a + b W + c H' (model m1, trained on the UQ fBW scans, spec v2.4; W and H' measured by B4 on the photos, `scripts/b4_export_girth_targets.py`), and the mesh only gives the shape.  The block carries, per
plane, the value, its standard deviation, the bias and the inputs; the correlations with the other quantities; the measuring planes B4 used; and the declaration that the sigma has no camera-intrinsics term.

sigma (specification 9.2, decision thread 2026-10-19).
  sigma_reg   the UQ leave-one-person-out SD of the regression with B4 inputs on synthetic masks (R2): BG 6.17, IG_GB 7.46 mm (`regression.<plane>.sigma_reg` of `mvp_girth_targets.json`).
  b term      sigma^2 = sigma_reg^2 + b^2.  BG: b = 0.1 mm (the Multiview hold-out bias is within 0.1 mm, specification 9.2).  IG_GB: b = 2.7 mm, the mean of G_hat - truth on the 13 Foot3D cases against the 6.2a
              rule-corrected truth (+2.67); whether it carries over to the standing domain is unknown, so it is carried like the other development biases (`bias_mode`): as a sigma term (default; `bias` 0 in the
              file), or in `bias` (signed, measured - true), or left out.
  intrinsics  the synthetic cameras of R2 are exact, so sigma has no fx term (`includes_intrinsics` false); the part-2 loader adds it (IG_GB 0.52 mm).  `std` is the error without the common ground term,
              which the loader adds as for every other quantity.
corr (error of G_hat = G_hat - truth; error of FL, FW = the direct B4 estimate - truth, the proxy of the error of the constrained fit): estimated on the UQ leave-one-person-out residuals, `scripts/girth_estimate_stats.py`
  -> `girth_estimate_table.json`; entries whose bootstrap interval is too wide are replaced by a stated conservative value there.  The other pairs of the uncertainty file keep the contract's default rho.
"""
import json
import math
import os

import numpy as np

from .foot_measure import SPEC_VERSION

MODEL_ID = 'uq-fbw-m1'
SOURCE = 'b4_regression'
STD_SOURCE_KIND = 'regression'
PLANES = ('BG', 'IG_GB')
PLANE_TAG = {'BG': 'ball', 'IG_GB': 'ig_gb'}
CORR_PAIRS = ('BG,IG_GB', 'BG,FL', 'BG,FW', 'IG_GB,FL', 'IG_GB,FW')
BIAS_MODES = ('sigma', 'bias', 'none')
# B4 flags with which the measuring planes of G_hat are not to be trusted.  The planes sit at fractions of the B4 FL along the B4 axis (BG at 0.635-0.725 FL, IG_GB at 0.41 / 0.553 FL), so an FL that is only used as an
# interval (`direct_measure.calibration.underconstrained`: heel / toe sphere at its radius bound, axis unstable; fw: the width bracket too wide) or an unstable axis moves the stations with it, even when the axis is stable:
# an FL error of 5 mm moves a station by about 3.5 mm and the girth by 1.5-2 mm, a term that sigma_G does not have.  The exporter writes no `girth_estimates` block for such a case (decision thread 2026-10-19, #75).
UNRELIABLE_PLANE_FLAGS = ('axis_unstable', 'heel_underconstrained', 'toe_underconstrained', 'fw_underconstrained')


def unreliable_planes(flags):
    """The flags of B4 (`b4_qc.flags` of a girth targets case) with which its measuring planes are not trusted; empty = the planes can be used."""
    return [f for f in UNRELIABLE_PLANE_FLAGS if f in (flags or ())]


B4_FLAG_PREFIX = 'b4:'


def b4_qc_flags(b4_qc):
    """The group-level flags of B4 (`b4_qc` of a girth targets case) as they go into `qc.flags` of `foot_measure.json`: every flag of `b4_qc.flags` as it is behind the prefix `b4:` (`b4:uncalibrated`, `b4:hw_regression_estimate`,
    `b4:sam_low_score:medial`, `b4:edge_contact_endpoint:FL`, `b4:view_pose_uncertain:lateral`, `b4:height_steep_view`, ...), and `b4:b4_axis_reversed` / `b4:mask_anomaly` where the record says so (a group B4 measured from ends swapped
    against the fitted mesh, silhouettes that contradict each other) and the list does not name it.  Written whether or not the case gets a `girth_estimates` block (decision thread 2026-10-19): the loader judges them, the
    exporter only carries them so that a value can be traced back to the flags of its group."""
    b4_qc = b4_qc or {}
    names = [str(f) for f in (b4_qc.get('flags') or ())]
    for key in ('b4_axis_reversed', 'mask_anomaly'):
        if b4_qc.get(key) is True and key not in names:
            names.append(key)
    return sorted({B4_FLAG_PREFIX + f for f in names})


class GirthEstimateError(ValueError):
    """The girth estimates cannot be written (a malformed input, a missing sigma)."""


def default_table():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'girth_estimate_table.json'), encoding='utf-8') as fh:
        return json.load(fh)


def _finite(v):
    return v is not None and math.isfinite(float(v))


def plane_terms(plane, sigma_reg, table, bias_mode='sigma'):
    """(std, bias, b) of one plane: `b` is the magnitude of the hold-out bias term of the table; `bias_mode` says where it goes (see the module docstring)."""
    if bias_mode not in BIAS_MODES:
        raise GirthEstimateError(f'bias_mode must be one of {BIAS_MODES}, got {bias_mode!r}')
    b = float(table['b_mv_mm'][plane])
    sign = float(table.get('b_mv_sign', {}).get(plane, 0.0))
    if bias_mode == 'sigma':
        return math.hypot(float(sigma_reg), b), 0.0, b
    if bias_mode == 'bias':
        return float(sigma_reg), sign * b, b
    return float(sigma_reg), 0.0, b


def check_plane(tag, p):
    """A measuring plane of the block: origin and normal, three finite numbers each, the normal of unit length (+-1e-6)."""
    try:
        o = np.asarray(p['origin'], float)
        n = np.asarray(p['normal'], float)
    except (KeyError, TypeError, ValueError) as e:
        raise GirthEstimateError(f'plane {tag}: needs origin and normal ({e})') from e
    if o.shape != (3,) or n.shape != (3,) or not (np.isfinite(o).all() and np.isfinite(n).all()):
        raise GirthEstimateError(f'plane {tag}: origin and normal must be three finite numbers each')
    if abs(float(np.linalg.norm(n)) - 1.0) > 1e-6:
        raise GirthEstimateError(f'plane {tag}: the normal must have unit length, got {float(np.linalg.norm(n)):.6f}')
    return dict(origin=[float(v) for v in o], normal=[float(v) for v in n])


def build_block(case_planes, regression, table=None, bias_mode='sigma', planes=None, model=MODEL_ID, extra=None):
    """The `girth_estimates` block, or None when no plane has a usable G_hat.

    case_planes  {plane: {G_hat, W, H, ewz, Hp, [cls, height_flags]}}: the `planes` of one case of `mvp_girth_targets.json` (G_hat None = no usable B4 section: the plane is left out).
    regression   the `regression` header of the same file: per plane a, b, c, sigma_reg (and k68, ...).
    table        `girth_estimate_table.json` (b terms, correlations; default: the bundled one).
    planes       {'ball': {origin, normal}, 'ig_gb': {...}}: the planes B4 measured W and H' in, in the frame of the exported mesh (`b4_planes`); optional.
    """
    table = default_table() if table is None else table
    block = dict(model=model, spec_version=SPEC_VERSION, provenance=table.get('provenance', 'dev_estimate'), includes_intrinsics=False, bias_mode=bias_mode)
    n_planes = 0
    for q in PLANES:
        p = (case_planes or {}).get(q)
        if not p or not _finite(p.get('G_hat')):
            continue
        reg = (regression or {}).get(q)
        if reg is None or not _finite(reg.get('sigma_reg')):
            raise GirthEstimateError(f'{q}: the regression header has no sigma_reg')
        std, bias, b = plane_terms(q, reg['sigma_reg'], table, bias_mode)
        ent = dict(value=float(p['G_hat']), std=std, bias=bias, source=SOURCE,
                   inputs=dict(W=float(p['W']), H=float(p['H']), H_prime=float(p['Hp']), ewz=float(p['ewz'])),
                   terms=dict(sigma_reg=float(reg['sigma_reg']), b_mv=b, coefficients=[float(reg[k]) for k in ('a', 'b', 'c') if k in reg]))
        if p.get('cls') is not None:
            ent['uncertainty_class'] = p['cls']
        if p.get('height_flags'):
            ent['flags'] = list(p['height_flags'])
        block[q] = ent
        n_planes += 1
    if not n_planes:
        return None
    block['corr'] = {k: float(table['corr'][k]) for k in CORR_PAIRS if k in table.get('corr', {})}
    block['corr_note'] = table.get('corr_note', '')
    if planes:
        block['planes'] = {tag: check_plane(tag, p) for tag, p in planes.items() if tag in PLANE_TAG.values()}
    block['notes'] = ('G_hat = a + b W + c H\' (UQ fBW, spec v2.4, 4 mm contact band) from the B4 section width and height on the photos; std = sqrt(sigma_reg^2 + b^2), sigma_reg the UQ leave-one-person-out SD '
                      'with B4 inputs on synthetic masks; the std has no camera-intrinsics term (includes_intrinsics false) and no ground term (the loader adds both); '
                      'the top-level BG and IG_GB of foot_measure.json stay the values measured on the mesh.  dev_estimate: no standing-domain truth stands behind the numbers.')
    if extra:
        block.update(extra)
    return block


def _psd_clip(C, floor=1e-9):
    w, V = np.linalg.eigh((C + C.T) / 2)
    return (V * np.maximum(w, floor)) @ V.T


def repair_corr(C, fixed, iters=2000, tol=1e-12):
    """The correlation matrix nearest to C (Frobenius norm) that is positive semi-definite, has a unit diagonal and keeps the entries `fixed` ({(i, j): r}, i < j) exactly: Dykstra's alternating projections between
    the cone of positive semi-definite matrices and the affine set (unit diagonal, fixed entries).  The result is the positive semi-definite iterate with its diagonal rescaled to 1; the fixed entries then agree to
    about 1e-8."""
    C = np.asarray(C, float)

    def pin(M):
        M = M.copy()
        np.fill_diagonal(M, 1.0)
        for (i, j), r in fixed.items():
            M[i, j] = M[j, i] = r
        return M

    Y, dS = pin(C), np.zeros_like(C)
    X = Y
    for _ in range(iters):
        R = Y - dS
        X = _psd_clip(R)
        dS = X - R
        Y_new = pin(X)
        done = float(np.abs(Y_new - Y).max()) < tol
        Y = Y_new
        if done:
            break
    d = np.sqrt(np.diag(X))
    X = X / np.outer(d, d)
    np.fill_diagonal(X, 1.0)
    return X


def apply_corr(corr, quantities, block):
    """Put the correlations of the block into the correlation matrix of the uncertainty file (`quantities`: its order).  Pairs with a quantity that is not in the file are skipped.  Returns (matrix, adjusted):
    when the result is not positive semi-definite, the other entries are moved as little as needed (`repair_corr`; the entries of the block stay) and `adjusted` is True."""
    C = np.array(corr, float)
    fixed = {}
    for k, r in (block.get('corr') or {}).items():
        a, b = k.split(',')
        if a in quantities and b in quantities:
            i, j = sorted((quantities.index(a), quantities.index(b)))
            C[i, j] = C[j, i] = float(r)
            fixed[(i, j)] = float(r)
    if not fixed:
        return C, False
    if float(np.linalg.eigvalsh(C).min()) < 1e-9:
        return repair_corr(C, fixed), True
    return C, False


def b4_planes(axis, heights, shift=(0.0, 0.0, 0.0)):
    """The BG ('ball') and IG_GB ('ig_gb') planes B4 measured W and H' in, from the output of `direct_measure.height.measure_heights` (its `M1s`, `M5s`, `O`, `D`) and the B4 axis, with the construction
    of `measure_heights` itself: BG vertical through M1s with the normal across M1s -> M5s; IG_GB through O (the floor line at 0.41 FL) and D (the top of the 0.553 FL section) with the floor line along the
    axis normal.  `shift` is subtracted from every point (the frame of B4 -> the frame of the exported mesh; the project chain: B4 working frame = chain world + (105, 148.5, 0)).  Missing parts are left out."""
    sh = np.asarray(shift, float)
    out = {}
    m1, m5 = heights.get('M1s'), heights.get('M5s')
    if m1 is not None and m5 is not None:
        m1, m5 = np.asarray(m1, float), np.asarray(m5, float)
        d = (m5 - m1)[:2]
        d = d / np.linalg.norm(d)
        out['ball'] = dict(origin=[float(v) for v in m1 - sh], normal=[float(-d[1]), float(d[0]), 0.0])
    O, D = heights.get('O'), heights.get('D')
    if O is not None and D is not None:
        O, D = np.asarray(O, float), np.asarray(D, float)
        ax = np.asarray(axis, float)[:2]
        n = np.cross(np.array([-ax[1], ax[0], 0.0]), D - O)
        n = n / np.linalg.norm(n)
        out['ig_gb'] = dict(origin=[float(v) for v in O - sh], normal=[float(v) for v in n])
    return out


def plane_offset(block_plane, mesh_plane):
    """Diagnostic: how far the B4 plane is from the plane the mesh was measured in: (distance of the B4 origin to the mesh plane, mm; angle between the normals, degrees)."""
    n = np.asarray(mesh_plane['normal'], float)
    n = n / np.linalg.norm(n)
    dist = float(abs((np.asarray(block_plane['origin'], float) - np.asarray(mesh_plane['origin'], float)) @ n))
    nb = np.asarray(block_plane['normal'], float)
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(nb @ n)) / float(np.linalg.norm(nb))))))
    return dist, ang
