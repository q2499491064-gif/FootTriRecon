"""Output check of the plan-A MVP fits (decision thread 2026-10-17, after Foot3D 0042): a fit that returns a mesh which is not a foot must be stopped, counted as a failure, and give no mesh.

    output_check(sizes, start_passed, b4)   -> dict(implausible, reasons, flags)

Checks (any one fails the output; the flag is `mvp_output_implausible`, with `mvp_output_implausible:<reason>` per reason):
  size_range      FL, FW or FW / FL outside the range of adult feet widened by about 10 %.  The range is the extreme of the 200 UQ scans (100 people; FL 216-306 mm, FW 82-122 mm, FW / FL 0.339-0.465)
                  widened to FL 190-340, FW 70-135, FW / FL 0.30-0.50; it is not tuned on the development cases.
  hull_bound      FL or FW above the upper bound of the B4 visual hull (`hull_upper`) by more than HULL_TOL_MM, where the B4 hull is reliable (no `mask_anomaly`, `qc.hull_reliable`).  The fit is constrained
                  to [0, hull_upper], so this catches a fit that left the constraint set.
  selected_start_failed   no start of the case satisfied the constraints (the selected start has `passed = False`).  Only where there were constraints (v2, `b4_status` given): a fit without any B4
                  constraint (B4 unavailable, a view-level mask anomaly, B4 axis reversed) has nothing for a start to pass or fail, the `passed = False` the packaging writes there is "not known",
                  not a failure, and does not trigger.  Without `b4_status` (v1, the frozen call) the check is as it was.
                  Tolerance: a selected start that misses its B4 interval by no more than START_TOL_MM (the largest FL / FW violation of the fit, `start_violation_mm`, in mm) does not trigger
                  (`start_within_tolerance` in the result); without `start_violation_mm` the check is strict as before.
  no_size         the exact sizes of the mesh could not be measured.
It is a method change after the development evaluation (E1): results with the check are reported beside the originals, the originals stay the main result.
"""
import numpy as np

POPULATION = dict(FL=(190.0, 340.0), FW=(70.0, 135.0), ratio=(0.30, 0.50))
HULL_TOL_MM = 2.0
START_TOL_MM = 0.1          # twice the convergence tolerance of the augmented Lagrangian (0.05 mm) and 0.4 of the half width of the pinned FL / FW interval (0.25 mm)


def start_passed_known(b4_status):
    """v2: whether `start_passed` means anything.  `b4_status` is the status of the B4 constraints of the fit (`parse_b4`: 'ok', 'unavailable', 'mask_anomaly'); only with 'ok' were there constraints for the start to pass
    or fail.  None (not given) keeps the v1 reading: `start_passed` counts as it is."""
    return b4_status is None or b4_status == 'ok'


def output_check(sizes, start_passed=None, b4=None, b4_status=None, start_violation_mm=None):
    """sizes: dict with FL, FW (mm) of the selected mesh, or None.  start_passed: bool or None (not known).  b4: the B4 record of the case (`mvp_direct_measurements`: FL.hull_upper, FW.hull_upper,
    qc.hull_reliable) or None.  b4_status: v2, the status of the B4 constraints of the fit; where it is not 'ok' (no constraint at all) `start_passed` is taken as not known and `selected_start_failed` does not
    trigger (the size range and the hull bound still do).  The result carries `start_passed_unknown` where that happened to a `False`.
    start_violation_mm: the largest violation (mm, > 0 outside) of the selected start's FL / FW intervals, or None (not known: the strict reading of `start_passed`)."""
    reasons = []
    fl = None if not sizes else sizes.get('FL')
    fw = None if not sizes else sizes.get('FW')
    if fl is None or fw is None or not (np.isfinite(fl) and np.isfinite(fw)):
        reasons.append('no_size')
    else:
        lo, hi = POPULATION['FL']
        lo_w, hi_w = POPULATION['FW']
        lo_r, hi_r = POPULATION['ratio']
        if not (lo <= fl <= hi and lo_w <= fw <= hi_w and lo_r <= fw / fl <= hi_r):
            reasons.append('size_range')
        if b4 is not None and (b4.get('qc') or {}).get('hull_reliable', True):
            for k, v in (('FL', fl), ('FW', fw)):
                ub = (b4.get(k) or {}).get('hull_upper')
                if ub is not None and v > ub + HULL_TOL_MM:
                    reasons.append(f'hull_bound:{k}')
    unknown = start_passed is False and not start_passed_known(b4_status)
    within = start_passed is False and not unknown and start_violation_mm is not None and start_violation_mm <= START_TOL_MM
    if start_passed is False and not unknown and not within:
        reasons.append('selected_start_failed')
    return dict(implausible=bool(reasons), reasons=reasons, flags=(['mvp_output_implausible'] + [f'mvp_output_implausible:{r}' for r in reasons]) if reasons else [], start_passed_unknown=bool(unknown),
                start_within_tolerance=bool(within))
