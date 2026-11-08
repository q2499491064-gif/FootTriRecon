"""Shared constants for size evaluation runs (scripts/run_c3_eval.py, tests)."""
from .foot_measure import CONSTANT_SENSITIVITY, STABILITY_VARIANTS  # noqa: F401  (re-exported: spec 8.5 / 8.7)

# boundary variants of the girth floor-zone rule (spec 8.6, v2.2 draft); only meaningful when the rule is on (floor_zones set)
FLOOR_ZONE_VARIANTS = [dict(floor_zones=(0.20, 0.60)), dict(floor_zones=(0.30, 0.60)),
                       dict(floor_zones=(0.25, 0.55)), dict(floor_zones=(0.25, 0.65))]

KEYS = ['FL', 'FW', 'FWd', 'FBmax', 'BW', 'BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH', 'HW', 'AL']


def scalars(m):
    return {k: float(m[k]) for k in KEYS}


def infer_footedness(V, F, return_flags=False):
    """'left' or 'right' from the toe-line slope and the arch gap of spec-v2 (section 3), bands above the plantar contact height.

    Run on the GT scan once; the result is passed explicitly to every mesh of the scene. With return_flags=True the QC flags of
    the inference run are returned as well ('footedness_inferred', and 'medial_check_conflict' when the two checks disagree).
    """
    from .foot_measure import measure_foot
    m = measure_foot(V, F)
    side = 'left' if m['medial_sign'] == -1 else 'right'
    return (side, m['qc']['flags']) if return_flags else side
