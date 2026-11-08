"""The two end points of FL by the rules of the size specification, read on the visual hull (v2 candidate "端点按规格高度取", decision thread 2026-10-20; development set only).

The spheres of `tangent.fit_end_sphere` give the heel point at the height of the sphere centre (21-31 mm on the P01 photos) and the toe point at the centre of the toe sphere; the specification (`measurement/foot_measure.py`,
spec-v2.5) takes the pternion at the height where the posterior profile of the heel is rearmost (11-14 mm on the P01 scans) and the acropodion as the frontmost point at or below `TOE_CAP_FRAC` x FL.  The posterior
profile of the foot is not symmetric about the sphere centre, so the two definitions differ by a few mm along the axis (data repository 9998fa7, derived/p1scan_scan_side/endpoints).  Here both ends are read the way the
specification reads them, on the visual hull of the silhouettes instead of on a mesh:

* heel (pternion): the rearmost hull point of every 1 mm height bin from the floor to `HEEL_CAP_FRAC` x FL; the posterior profile of the hull goes through the same rule as the specification's `_pternion` (smoothing over +-1 bin,
  the heel prominence ends where the profile has stayed `HEEL_RISE` mm in front of its running minimum for `HEEL_PERSIST_BINS` bins, the pternion is the rearmost point at or below that bin and at or below the cap);
* toe (acropodion): the frontmost hull point at heights up to `TOE_CAP_FRAC` x FL.

The spheres stay: they give the initial axis and the starting points of the search, and they are kept in the record as a diagnostic.  The constants are the specification's (`DEFAULTS` of `measurement.foot_measure`); a test
compares the heel rule with the specification's function.  The hull is the one of the measurement (no margin).

`band_ends` is the same with a fixed height band instead of the profile rule (heel 11-14 mm, toe 5.8-8.2 mm, the heights of the specification on the P01 scans).

Status (2026-10-20, development sets only): neither reading met the adoption condition fixed before the runs (Foot3D FL bias and RMSE not worse, C5 same-foot SD at most 1.1 x): the three-view hull overshoots behind the heel, by
0-2 mm for the designed views of people1 / P01 and by 4-12 mm for people2, which the tangent sphere does not see.  They are options (`Params.end_mode`), off by default, kept so that the tables can be reproduced.
"""
import numpy as np

from .hull import end_apex, extreme_along

HEEL_BIN = 1.0                 # mm, height bin of the posterior profile (spec heel_bin)
HEEL_RISE = 1.0                # mm, forward rise above the running minimum that ends the heel prominence (spec heel_rise)
HEEL_PERSIST_BINS = 3          # ... sustained over this many consecutive height bins (spec heel_persist_bins)
HEEL_CAP_FRAC = 0.20           # the pternion lies at or below this height x FL (spec heel_cap_frac)
TOE_CAP_FRAC = 0.40            # the acropodion is searched at or below this height x FL (spec z_cap_frac)
HEEL_T_HALF = 32.0             # mm, half width of the lateral window searched around the heel sphere centre
HEEL_S_BEHIND = 14.0           # mm, search starts this far behind the rear of the heel sphere
HEEL_S_AHEAD = 30.0            # mm, ... and ends this far in front of it
PROFILE_DS = 0.25              # mm, step along the axis of the profile search
PROFILE_DT = 1.0               # mm, lateral step of the profile search
TOE_REACH = 16.0               # mm, search range of the toe point around the start point (as in the upper bound of FL)


def smooth_valid(v, k=1):
    """Moving average over +-k bins using the finite bins only (the specification's `_smooth` for a minimum profile): +inf stays +inf."""
    v = np.asarray(v, float)
    valid = np.isfinite(v)
    n = len(v)
    cs = np.r_[0.0, np.cumsum(np.where(valid, v, 0.0))]
    cc = np.r_[0, np.cumsum(valid)]
    lo = np.clip(np.arange(n) - k, 0, n)
    hi = np.clip(np.arange(n) + k + 1, 0, n)
    out = np.full(n, np.inf)
    out[valid] = (cs[hi] - cs[lo])[valid] / (cc[hi] - cc[lo])[valid]
    return out


def heel_bin_choice(rear_s, z_mid, cap, rise=HEEL_RISE, persist=HEEL_PERSIST_BINS):
    """Index of the height bin that holds the pternion, by the specification's rule (`foot_measure._pternion`) applied to a profile.

    rear_s  smallest axis coordinate of the foot per height bin (np.inf in an empty bin); z_mid  height of every bin (mm); cap  highest height allowed (HEEL_CAP_FRAC x FL).
    -> (index, info) with info = dict(stop = bin where the heel prominence ends (None: no concavity found), capped = the rearmost bin without the cap would have been higher).  None when no bin has a value."""
    rear_s, z_mid = np.asarray(rear_s, float), np.asarray(z_mid, float)
    valid = np.flatnonzero(np.isfinite(rear_s))
    if len(valid) == 0:
        return None, dict(stop=None, capped=False)
    back = smooth_valid(rear_s, 1)
    run, stop, streak = np.inf, None, 0
    for k in np.flatnonzero(np.isfinite(back)):
        if back[k] - run >= rise:
            streak += 1
            if streak >= persist:
                stop = int(k)
                break
        else:
            streak = 0
            run = min(run, back[k])
    cand = valid if stop is None else valid[valid <= stop]
    i_free = int(cand[np.argmin(rear_s[cand])])
    below = cand[z_mid[cand] <= cap]
    capped = bool(z_mid[i_free] > cap and len(below))
    i = int(below[np.argmin(rear_s[below])]) if capped else i_free
    return i, dict(stop=stop, capped=capped)


def spec_heel(hull, axis, rear_guess, fl, margin_px=0.0):
    """The pternion on the hull -> (point (3,), info) or (None, info).  rear_guess: 3-D point of the heel sphere (its rear on the axis, at the sphere centre height) that places the search window; fl: current FL (cap)."""
    axis = np.asarray(axis, float)
    perp = np.array([-axis[1], axis[0]])
    s_c, t_c = float(rear_guess[:2] @ axis), float(rear_guess[:2] @ perp)
    cap = HEEL_CAP_FRAC * fl
    n_bins = int(np.floor(cap / HEEL_BIN)) + 3
    z_mid = (np.arange(n_bins) + 0.5) * HEEL_BIN
    ts = np.arange(t_c - HEEL_T_HALF, t_c + HEEL_T_HALF + 1e-9, PROFILE_DT)
    rear = np.full(n_bins, np.inf)
    where = [None] * n_bins
    org = np.zeros(3)
    for k, z in enumerate(z_mid):
        r = extreme_along(hull, axis, org, ts, np.array([z]), s_c - HEEL_S_BEHIND, s_c + HEEL_S_AHEAD, PROFILE_DS, -1, margin_px)
        if r is not None:
            rear[k], where[k] = r[0], r
    i, info = heel_bin_choice(rear, z_mid, cap)
    info.update(n_bins=n_bins, n_empty=int(np.sum(~np.isfinite(rear))), cap_mm=float(cap))
    if i is None:
        return None, info
    s0, t0, z0 = where[i]
    r2 = extreme_along(hull, axis, org, np.arange(t0 - 1.5, t0 + 1.51, 0.1), np.arange(i * HEEL_BIN, (i + 1) * HEEL_BIN + 1e-9, 0.25), s0 - 0.6, s0 + 0.6, 0.05, -1, margin_px)
    s1, t1, z1 = r2 if r2 is not None else (s0, t0, z0)
    info.update(bin=int(i), z=float(z1))
    return s1 * np.array([axis[0], axis[1], 0.0]) + t1 * np.array([-axis[1], axis[0], 0.0]) + np.array([0.0, 0.0, z1]), info


def spec_toe(hull, axis, front_guess, fl, margin_px=0.0):
    """The acropodion on the hull: the frontmost hull point at heights up to TOE_CAP_FRAC x FL, searched around the toe sphere -> (point (3,), info)."""
    p = end_apex(hull, axis, +1, None, TOE_CAP_FRAC * fl, margin_px, guess=np.asarray(front_guess, float), reach=TOE_REACH)
    return p, dict(z=float(p[2]), cap_mm=float(TOE_CAP_FRAC * fl))


HEEL_BAND_MM = (11.0, 14.0)    # mm above the floor: where the specification puts the pternion on the P01 scans (data repository 9998fa7)
TOE_BAND_MM = (5.8, 8.2)       # ... and the acropodion


def band_point(hull, axis, guess, band, sign, margin_px=0.0, t_half=30.0, s_behind=14.0, s_ahead=30.0):
    """Rearmost (sign=-1) / frontmost (+1) hull point whose height lies in `band` (mm), searched around the sphere point `guess` -> (point, info)."""
    axis = np.asarray(axis, float)
    perp = np.array([-axis[1], axis[0]])
    s_c, t_c = float(guess[:2] @ axis), float(guess[:2] @ perp)
    org = np.zeros(3)
    zs = np.arange(band[0], band[1] + 1e-9, 1.0)
    lo, hi = (s_c - s_behind, s_c + s_ahead) if sign < 0 else (s_c - s_ahead, s_c + s_behind)
    r = extreme_along(hull, axis, org, np.arange(t_c - t_half, t_c + t_half + 1e-9, 1.0), zs, lo, hi, 0.25, sign, margin_px)
    if r is None:
        return None, dict(z=None)
    r2 = extreme_along(hull, axis, org, np.arange(r[1] - 1.0, r[1] + 1.01, 0.1), np.arange(band[0], band[1] + 1e-9, 0.25), r[0] - 0.6, r[0] + 0.6, 0.05, sign, margin_px)
    s1, t1, z1 = r2 if r2 is not None else r
    return s1 * np.array([axis[0], axis[1], 0.0]) + t1 * np.array([-axis[1], axis[0], 0.0]) + np.array([0.0, 0.0, z1]), dict(z=float(z1), band=list(band))


def band_ends(hull, axis, pternion_sphere, acropodion_sphere, fl, heel_band=HEEL_BAND_MM, toe_band=TOE_BAND_MM):
    """Both end points as the rearmost / frontmost hull point inside the height band of the specification (diagnostic variant of `spec_ends`)."""
    flags = []
    heel, hi = band_point(hull, axis, pternion_sphere, heel_band, -1)
    if heel is None:
        flags.append('spec_end_failed:heel')
        heel = np.asarray(pternion_sphere, float)
    toe, ti = band_point(hull, axis, acropodion_sphere, toe_band, +1, t_half=30.0, s_behind=16.0, s_ahead=16.0)
    if toe is None:
        flags.append('spec_end_failed:toe')
        toe = np.asarray(acropodion_sphere, float)
    return heel, toe, dict(heel=hi, toe=ti), flags


def spec_ends(hull, axis, pternion_sphere, acropodion_sphere, fl):
    """Both end points by the specification's rules on the hull -> (pternion, acropodion, info, flags).  A point that the search does not find falls back on the sphere point and says so in `flags`
    (`spec_end_failed:heel` / `:toe`, the only qc flags of this mode); `info['heel']['capped']` / `['stop']` (no concavity found) are diagnostics and not flags."""
    flags = []
    heel, hi = spec_heel(hull, axis, pternion_sphere, fl)
    if heel is None:
        flags.append('spec_end_failed:heel')
        heel = np.asarray(pternion_sphere, float)
    toe, ti = spec_toe(hull, axis, acropodion_sphere, fl)
    return heel, toe, dict(heel=hi, toe=ti), flags
