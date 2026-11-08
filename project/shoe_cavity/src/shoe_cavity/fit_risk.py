"""Literature-based geometric fit-risk proxy at the level of section girths and widths (closed-loop route, 2026-10-26).

A cavity is judged against the true foot by the differences  last − foot  of a few section quantities, each measured in the foot's own plane
(``last_metrics.evaluate_last``); no surface point is judged. The surface interference area and depth of ``wrap.py`` stay descriptive.

Tight side (the foot is pressed): the girth of the cavity section is smaller than the foot's by more than half a type of GB/T 3293 (3.5 mm);
for the widths (ball width BW, heel width HW, the section width at the first metatarsophalangeal station) half a type of the basic width, 1.25 mm (type step of the
basic width 2.5 mm, ``GradingSteps.type_basic_width``, an estimate from table 6 of the standard: ASSUMPTION, the literature criterion is stated for girths);
the toe allowance (last length − foot length + heel offset) is below the lower end of the 10–20 mm window.
Loose side (reference allowance, initial simulation threshold): ball girth 12.1 mm, waist girth 10.7 mm (the project's GB instep girth IG_GB is the waist-plane
girth, the alternative design already allows +10.7 mm there), width 6.4 mm (Au 2011); toe allowance above 20 mm. HW takes the width threshold (ASSUMPTION).
The plantar side is not judged (not visible in the reconstruction, fixed by the shoe type).

Design uses the error-driven margin (chance constraints with the compensated posterior, ``closed_loop``), evaluation uses these literature thresholds: the two are
kept apart. A *probability* of misfit is always a frequency over repeated draws of the frozen error distribution (fixed number and seed) or the analytic
Gaussian probability of a pre-print report; one geometric check of one cavity against one foot is an *event* (flag), not a probability.

Zones of the risk table: toes (toe allowance), forefoot (BG, BW), waist_instep (IG_GB: waist girth = instep girth of the GB plane; the medial / lateral halves of the
waist cannot be told apart by a girth), heel (HW), first_mth (section width at the first metatarsophalangeal station, the hallux valgus zone).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .config import ShoeConfig
from .geometry import plane_section
from .last_metrics import LatticeGeometry, evaluate_last, register_plane

QUANTITIES = ("toe_allowance", "ball_girth", "ball_width", "instep_girth", "heel_width", "mth_width")
QUANTITY_ZONE = {"toe_allowance": "toes", "ball_girth": "forefoot", "ball_width": "forefoot", "instep_girth": "waist_instep", "heel_width": "heel", "mth_width": "first_mth"}
DESIGNED_ZONES = tuple(z for z in ("toes", "forefoot", "waist_instep", "first_mth"))  # the zones whose quantities the scalar design acts on (the heel width is only reported in the v2 preset): the union over them is the whole-foot measure that does not depend on the undesigned heel width
RISK_ZONES = ("toes", "forefoot", "waist_instep", "heel", "first_mth")
ZONE_NAMES_ZH = {"toes": "趾区", "forefoot": "前掌", "waist_instep": "腰窝/脚背（跗围）", "heel": "后跟", "first_mth": "第一跖骨头区（拇外翻）"}
QUANTITY_NAMES_ZH = {"toe_allowance": "趾前余量", "ball_girth": "跖围", "ball_width": "跖趾宽", "instep_girth": "跗围", "heel_width": "后跟宽", "mth_width": "第一跖趾关节处截面宽"}
SIDES = ("tight", "loose")


@dataclass
class FitCriterion:
    """Thresholds of the proxy. ``tight[q]``: event if  last − foot < −tight[q];  ``loose[q]``: event if  last − foot > loose[q];  the toe allowance has the window ``toe_window``."""

    tight: dict = field(default_factory=lambda: {"ball_girth": 3.5, "instep_girth": 3.5, "ball_width": 1.25, "heel_width": 1.25, "mth_width": 1.25})
    loose: dict = field(default_factory=lambda: {"ball_girth": 12.1, "instep_girth": 10.7, "ball_width": 6.4, "heel_width": 6.4})
    toe_window: tuple = (10.0, 20.0)
    sources: dict = field(
        default_factory=lambda: {
            "tight girths": "half type of GB/T 3293-2017 (3.5 mm)",
            "tight widths": "half a type of the basic width, 2.5/2 = 1.25 mm (GradingSteps.type_basic_width, estimated from GB/T 3293 table 6): ASSUMPTION (the criterion is stated for girths)",
            "loose": "Au 2011 reference allowances: metatarsal girth 12.1, waist girth 10.7, width 6.4 mm (initial simulation thresholds); HW takes the width value: ASSUMPTION",
            "toe window": "10–20 mm in front of the longest toe (Menz 2014; GB/T 3293 table 6 for the running last)",
        }
    )

    def to_dict(self) -> dict:
        return {"tight": self.tight, "loose": self.loose, "toe_window": list(self.toe_window), "sources": self.sources}


# --------------------------------------------------------------------------------------
# differences last − foot and the events
# --------------------------------------------------------------------------------------


def foot_section_width(V: np.ndarray, F: np.ndarray, x: float, z_min: float = 2.0) -> float:
    """y extent of the foot's vertical section at x above the sole (an open sole leaves the section open; only the points above ``z_min`` count)."""
    loops = plane_section(V, F, [x, 0.0, 0.0], [1.0, 0.0, 0.0], z_max=110.0)
    if not loops:
        return float("nan")
    P = np.vstack([lp.points for lp in loops])
    P = P[P[:, 2] >= z_min]
    return float(P[:, 1].max() - P[:, 1].min()) if len(P) else float("nan")


def mth_last_width(lat, targets, cfg: ShoeConfig, geom: LatticeGeometry | None = None) -> float:
    """Width of the last section at the first metatarsophalangeal station (the plane ``m1_station`` of ``targets``, registered to the last)."""
    fp = targets.foot_planes()
    geom = geom or LatticeGeometry(lat)
    xl = register_plane(fp.origin("m1_station"), fp.normal("m1_station"), fp.FL, lat.length, cfg)[0][0]
    s = geom.section(xl)
    return float(s[:, 0].max() - s[:, 0].min())


def mth_foot_width(fi) -> float:
    """Width of the foot ``fi``'s section at its own first metatarsophalangeal station (measured on the mesh)."""
    return foot_section_width(fi.V, fi.F, float(fi.targets().foot_planes().origin("m1_station")[0]))


def mth_width_difference(lat, targets, cfg: ShoeConfig, V: np.ndarray, F: np.ndarray, geom: LatticeGeometry | None = None) -> float:
    """Width of the last section − width of the foot section at the first metatarsophalangeal station (the plane ``m1_station`` of the foot, registered to the last).
    The medial gap of a foot centred on the section is half of it."""
    w_foot = foot_section_width(V, F, float(targets.foot_planes().origin("m1_station")[0]))
    return mth_last_width(lat, targets, cfg, geom) - w_foot


def design_values(lat, targets, cfg: ShoeConfig) -> dict:
    """Quantities of the last measured in the planes of ``targets`` (a foot's ``FootTargets``): toe allowance, ball width, ball girth, instep girth, heel width."""
    q = evaluate_last(lat, targets.foot_planes(), cfg, only=("ball_width", "ball_girth", "instep_girth", "heel_width"))
    return {k: float(q[k]) for k in ("toe_allowance", "ball_width", "ball_girth", "instep_girth", "heel_width")}


def deltas(lat, truth, cfg: ShoeConfig) -> dict:
    """``last − foot`` of the criterion quantities against the true foot ``truth`` (a ``FootInput``); the toe allowance is the allowance itself."""
    tg = truth.targets()
    g = design_values(lat, tg, cfg)
    out = {"toe_allowance": g["toe_allowance"]}
    for q in ("ball_girth", "ball_width", "instep_girth", "heel_width"):
        out[q] = g[q] - float(tg.foot_value(q))
    out["mth_width"] = mth_width_difference(lat, tg, cfg, truth.V, truth.F)
    return out


def flags_from_deltas(d: dict, crit: FitCriterion) -> dict:
    """Events per quantity and side (``"ball_girth:tight"`` …) and per zone (``"forefoot:tight"``, ``"forefoot:loose"``, ``"forefoot:any"``), as 0/1 ints."""
    f = {}
    for q in QUANTITIES:
        v = d.get(q)
        if v is None or not np.isfinite(v):
            continue
        if q == "toe_allowance":
            f[f"{q}:tight"] = int(v < crit.toe_window[0])
            f[f"{q}:loose"] = int(v > crit.toe_window[1])
        else:
            f[f"{q}:tight"] = int(v < -crit.tight[q])
            f[f"{q}:loose"] = int(q in crit.loose and v > crit.loose[q])
    for z in RISK_ZONES:
        qs = [q for q in QUANTITIES if QUANTITY_ZONE[q] == z and f"{q}:tight" in f]
        if not qs:
            continue
        f[f"{z}:tight"] = int(any(f[f"{q}:tight"] for q in qs))
        f[f"{z}:loose"] = int(any(f[f"{q}:loose"] for q in qs))
        f[f"{z}:any"] = int(f[f"{z}:tight"] or f[f"{z}:loose"])
    f["all:tight"] = int(any(f[f"{z}:tight"] for z in RISK_ZONES if f"{z}:tight" in f))
    f["all:loose"] = int(any(f[f"{z}:loose"] for z in RISK_ZONES if f"{z}:loose" in f))
    f["all:any"] = int(f["all:tight"] or f["all:loose"])
    for side in ("tight", "loose"):
        f[f"designed:{side}"] = int(any(f[f"{z}:{side}"] for z in DESIGNED_ZONES if f"{z}:{side}" in f))
    f["designed:any"] = int(f["designed:tight"] or f["designed:loose"])
    return f


def misfit_score(d: dict, crit: FitCriterion) -> float:
    """How far a cavity is outside the criterion, in threshold units (0 = no event): used to pick the strongest standard-size control."""
    s = 0.0
    for q in QUANTITIES:
        v = d.get(q)
        if v is None or not np.isfinite(v):
            continue
        if q == "toe_allowance":
            lo, hi = crit.toe_window
            s += max(0.0, lo - v) / lo + max(0.0, v - hi) / hi
        else:
            s += max(0.0, -crit.tight[q] - v) / crit.tight[q]
            if q in crit.loose:
                s += max(0.0, v - crit.loose[q]) / crit.loose[q]
    return float(s)


# --------------------------------------------------------------------------------------
# pre-print report: probabilities of the events given the posterior of the true foot
# --------------------------------------------------------------------------------------


def predicted_probabilities(
    lat, targets, post, cfg: ShoeConfig, crit: FitCriterion, tolerance: dict | None = None, n: int = 4000, seed: int = 0, mth: dict | None = None
) -> dict:
    """Probability of every event of ``flags_from_deltas`` for the cavity ``lat`` when the true foot quantities are
    Q ~ N(post.mean, post.cov) and the last has the manufacturing tolerance ``tolerance`` (uniform half-widths, e.g. {"toe_allowance": 0.5, "ball_girth": 1.0}).
    The cavity is measured in the planes of ``targets`` (the reconstruction the report is made from); the probabilities are Monte-Carlo frequencies over ``n`` draws with the
    full posterior covariance (so the union over the quantities of a zone keeps their correlation). The first metatarsophalangeal width has no place in the posterior: with
    ``mth = {"w_foot": measured section width of the reconstruction, "bias": b, "sd": s}`` the true width is drawn N(w_foot − b, s²), independent of the other quantities."""
    tol = tolerance or {}
    g = design_values(lat, targets, cfg)
    keys = {"toe_allowance": "FL", "ball_girth": "BG", "ball_width": targets.foot_key("ball_width"), "instep_girth": "IG_GB", "heel_width": "HW"}
    idx = [post.names.index(k) for k in keys.values()]
    rng = np.random.default_rng(seed)
    Q = post.sample(n, rng)[:, idx]  # true values drawn from the posterior
    names = list(keys)
    d = {}
    for j, q in enumerate(names):
        e = tol.get(q, 0.0) * rng.uniform(-1.0, 1.0, n)  # the last's own error: g + e
        if q == "toe_allowance":
            d[q] = (g[q] + targets.FL) + e - Q[:, j]  # L + offset − FL_true  (g already holds L − FL_recon + offset)
        else:
            d[q] = g[q] + e - Q[:, j]
    ev = {}
    for q in names:
        if q == "toe_allowance":
            ev[f"{q}:tight"], ev[f"{q}:loose"] = d[q] < crit.toe_window[0], d[q] > crit.toe_window[1]
        else:
            ev[f"{q}:tight"] = d[q] < -crit.tight[q]
            ev[f"{q}:loose"] = (d[q] > crit.loose[q]) if q in crit.loose else np.zeros(n, bool)
    if mth is not None:
        w_true = rng.normal(float(mth["w_foot"]) - float(mth["bias"]), max(float(mth["sd"]), 1e-6), n)
        ev["mth_width:tight"] = (mth_last_width(lat, targets, cfg) - w_true) < -crit.tight["mth_width"]
        ev["mth_width:loose"] = np.zeros(n, bool)
        names = names + ["mth_width"]
    out = {k: float(v.mean()) for k, v in ev.items()}
    tz = {z: [q for q in names if QUANTITY_ZONE[q] == z] for z in RISK_ZONES}
    for z, qs in tz.items():
        if not qs:
            continue
        t = np.any([ev[f"{q}:tight"] for q in qs], axis=0)
        lo = np.any([ev[f"{q}:loose"] for q in qs], axis=0)
        out[f"{z}:tight"], out[f"{z}:loose"], out[f"{z}:any"] = float(t.mean()), float(lo.mean()), float((t | lo).mean())
    t_all = np.any([ev[f"{q}:tight"] for q in names], axis=0)
    l_all = np.any([ev[f"{q}:loose"] for q in names], axis=0)
    out["all:tight"], out["all:loose"], out["all:any"] = float(t_all.mean()), float(l_all.mean()), float((t_all | l_all).mean())
    dn = [q for q in names if QUANTITY_ZONE[q] in DESIGNED_ZONES]
    t_d = np.any([ev[f"{q}:tight"] for q in dn], axis=0)
    l_d = np.any([ev[f"{q}:loose"] for q in dn], axis=0)
    out["designed:tight"], out["designed:loose"], out["designed:any"] = float(t_d.mean()), float(l_d.mean()), float((t_d | l_d).mean())
    return out


# --------------------------------------------------------------------------------------
# calibration of predicted probabilities against realised events
# --------------------------------------------------------------------------------------

CAL_EDGES = (0.0, 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0000001)


def brier_score(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def reliability(p, y, edges=CAL_EDGES) -> list:
    """Grouped calibration: per probability bin the number of cases, the mean predicted probability and the realised frequency."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            rows.append({"lo": float(lo), "hi": float(min(hi, 1.0)), "n": int(m.sum()), "mean_pred": float(p[m].mean()), "freq": float(y[m].mean())})
    return rows


def reliability_equal_freq(p, y, n_bins: int = 10) -> list:
    """Grouped calibration with ``n_bins`` groups of (nearly) equal size, cut at the order of the predicted probability (ties at the cut are split in the order of the data):
    per group the number of cases, the range and mean of the predicted probability and the realised frequency."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) < n_bins:
        return []
    order = np.argsort(p, kind="stable")
    rows = []
    for idx in np.array_split(order, n_bins):
        rows.append({"lo": float(p[idx].min()), "hi": float(p[idx].max()), "n": int(len(idx)), "mean_pred": float(p[idx].mean()), "freq": float(y[idx].mean())})
    return rows


def calibration_summary(p, y) -> dict:
    """Brier score, its split against the constant-rate forecast (skill), mean predicted vs realised rate, and the grouped table."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if not len(p):
        return {"n": 0}
    base = float(y.mean())
    b, b0 = brier_score(p, y), brier_score(np.full_like(p, base), y)
    return {"n": int(len(p)), "mean_pred": float(p.mean()), "freq": base, "brier": b, "brier_constant_rate": b0, "brier_skill": float(1.0 - b / b0) if b0 > 0 else float("nan"), "bins": reliability(p, y), "bins_eqfreq": reliability_equal_freq(p, y)}


# --------------------------------------------------------------------------------------
# resampling over feet (the statistical unit) and the application tolerance τ
# --------------------------------------------------------------------------------------


def cluster_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean over the units (feet / persons) and its percentile bootstrap interval, resampling the units. ``values``: one number per unit."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def tau_rule(mults, diff, diff_lo, diff_hi, rms: float) -> dict:
    """Application tolerance τ of one zone: the largest error, counted continuously from 0, for which the zone risk of the compensated design is not higher than that of
    the standard-size cavity (allowed worsening 0). ``diff[k]`` = risk(C) − risk(A) at the error multiplier ``mults[k]`` (ascending, starting at 0), with the interval
    ``diff_lo`` … ``diff_hi``; ``rms`` = the zone's error at multiplier 1 in mm (τ is reported in mm = multiplier × rms).

    status: ``no_feasible_threshold`` (C is already worse than A at zero error), ``tau_ge_emax`` (never worse up to the largest tested error), ``determined`` (the
    first multiplier with diff > 0 has an interval above 0; τ interpolated linearly between it and the last passing one) or ``not_reliable`` (that interval contains 0: the
    crossing cannot be located; both neighbouring multipliers are returned)."""
    m, d, lo, hi = (np.asarray(a, float) for a in (mults, diff, diff_lo, diff_hi))
    if m[0] != 0.0:
        raise ValueError("the multipliers must start at 0")
    if d[0] > 0:
        return {"status": "no_feasible_threshold", "tau_mult": None, "tau_mm": None}
    bad = np.flatnonzero(d > 0)
    if not len(bad):
        return {"status": "tau_ge_emax", "tau_mult": float(m[-1]), "tau_mm": float(m[-1] * rms), "lower_bound": True}
    k = int(bad[0])
    t = float(m[k - 1] + (0.0 - d[k - 1]) / (d[k] - d[k - 1]) * (m[k] - m[k - 1]))
    out = {"tau_mult": t, "tau_mm": float(t * rms), "last_pass_mult": float(m[k - 1]), "first_fail_mult": float(m[k])}
    if lo[k] > 0:
        out["status"] = "determined"
    else:
        out["status"] = "not_reliable"
        out["range_mm"] = [float(m[k - 1] * rms), float(m[k] * rms)]
    return out
