"""The registration share of sigma_edge: the SD of the scan registration (`measurement.sheet_registration.registration_sd`, mm over the foot) read in the Foot3D sensitivity runs of
`scripts/edge_bias_registration_sensitivity.py` as the extra sigma that a registration error of that size brings (acceptance analysis plan, section 5 item 4, main a5021cc).

This is a report, not a correction: the sigma_edge of P01 / P02 is the measured value (the contour comparison after the real registration already contains the scatter of that registration), the term
is **not added** to it, **not subtracted** from it and **not a gate** (b is made only where the registration SD is at most 1.5 mm, `sheet_registration.B_SD_MAX_MM`, the gate that sits there).  What
the module gives is "the part of sigma_edge that can be attributed to the registration" (`registration_share`), read as a pure translation.

The sensitivity runs move the scan rigidly by a known amount (1, 2, 3 mm with 0.5, 1, 1.5 degrees and 0.25, 0.5, 0.75 mm of height) and report, for every perturbation, sigma_edge; the extra sigma of a perturbation is
sqrt(max(sigma_edge(perturbed)^2 - sigma_edge(none)^2, 0)).  Per level the table keeps

    translation_only  the largest extra sigma over the pure shifts along and across the foot axis (displacement exactly the level).  The reading of the report, the default.
    envelope          the largest extra sigma over all perturbations of that level, the combinations of along + across + yaw included.  A combination moves the foot by more than the level (sqrt(2) times in
                      plane, plus the yaw), so this reading is conservative; kept for comparison.

The registration SD is the rms 2D displacement over the foot, the unit of the levels.  Between the levels the term is linear, through zero below the first; beyond the last level (3 mm, where there is no b
anyway) it continues with the slope of the last segment and says so (`extrapolated`).
"""
import numpy as np

LEVELS_MM = {'1mm': 1.0, '2mm': 2.0, '3mm': 3.0}


def extra_sigma(S):
    """name -> extra sigma (mm) of every perturbation of one sensitivity run `S` (the `registration_sensitivity.json` dict; needs 'none')."""
    base = S['none']['sigma_edge']
    return {n: float(np.sqrt(max(x['sigma_edge'] ** 2 - base ** 2, 0.0))) for n, x in S.items() if n != 'none'}


def is_pure_shift(name):
    return name.startswith('along ') or name.startswith('across ')


def build_table(runs):
    """`runs` = {level_mm: S}.  -> dict(levels_mm, envelope, translation_only, b_max_change_mm, baseline_sigma_edge_mm), lists in the order of the levels."""
    lv = sorted(runs)
    env, tr, db = [], [], []
    for x in lv:
        e = extra_sigma(runs[x])
        env.append(max(e.values()))
        tr.append(max(v for n, v in e.items() if is_pure_shift(n)))
        db.append(max(abs(runs[x][n]['b'] - runs[x]['none']['b']) for n in e))
    return dict(levels_mm=[float(x) for x in lv], envelope=env, translation_only=tr, b_max_change_mm=db, baseline_sigma_edge_mm=float(runs[lv[0]]['none']['sigma_edge']))


def registration_term(sd_mm, table, kind='translation_only'):
    """The extra sigma (mm) for a registration SD of `sd_mm`: dict(extra_sigma_mm, kind, extrapolated)."""
    xs = np.r_[0.0, np.asarray(table['levels_mm'], float)]
    ys = np.r_[0.0, np.asarray(table[kind], float)]
    sd = float(sd_mm)
    if sd <= xs[-1]:
        return dict(extra_sigma_mm=float(np.interp(sd, xs, ys)), kind=kind, extrapolated=False)
    slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return dict(extra_sigma_mm=float(ys[-1] + slope * (sd - xs[-1])), kind=kind, extrapolated=True)


def registration_share(sigma_edge_mm, sd_mm, table, kind='translation_only'):
    """The part of the measured `sigma_edge_mm` that can be attributed to a registration SD of `sd_mm`, for the report only: dict(sigma_edge_mm (the measured value, unchanged), extra_sigma_mm (the term of the table),
    registration_part_mm (the term, at most sigma_edge), share_of_variance (its square over sigma_edge squared, at most 1), kind, extrapolated).  Nothing is added to or taken from sigma_edge."""
    t = registration_term(sd_mm, table, kind)
    part = min(t['extra_sigma_mm'], float(sigma_edge_mm))
    return dict(t, sigma_edge_mm=float(sigma_edge_mm), registration_part_mm=float(part), share_of_variance=float(part ** 2 / sigma_edge_mm ** 2) if sigma_edge_mm > 0 else 0.0)
