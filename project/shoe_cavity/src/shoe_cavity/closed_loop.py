"""Closed-loop groups A / B / C / D around the project's scalar design, judged by the literature-based fit-risk proxy (``fit_risk``).

One true foot ``T`` (a scan, or a Foot3D / dataset foot in the simulation) and its reconstruction ``R`` (a simulated one: ``zone_error.ErrorDraw``) give four cavities
that are made with the SAME shoe type (the GB-aligned base last), toe allowance window, plantar handling and criterion:

* **A**  standard-size last: the base last graded to the nearest half size of the TRUE foot length and the nearest fit type (girth quantum of a full type, 7 mm)
         of its ball girth, no further design (``grading.grade``). ``A_best``: the least-misfitting of 9 neighbouring size × type choices (an oracle, the strongest
         control); ``A_recon``: the same rule applied to the reconstruction's measures.
* **B**  reconstruction, no error compensation: the scalar chance-constrained design (``chance.py``, Gaussian tier, the v2 preset) with the reconstruction's
         measures taken as exact (zero covariance, no bias removed).
* **C**  reconstruction, compensated: the same design with the posterior  mean = measured − b_q,  covariance = Σ_q  of the zone error propagated to the design
         quantities (``propagation``): the mean bias is subtracted first, the margin follows the fluctuation.
* **D**  the true foot (scan) with the ordinary design: the upper bound.

The core comparison is C against B (what the compensation buys); A says whether the digital route beats a shelf size at all; D how far the reconstruction is from a perfect scan.
"""
from __future__ import annotations

import dataclasses
import zlib
from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np
from scipy.stats import norm

from .cavity import CavityCase
from .chance import ChanceConfig, Posterior, size_levels
from .config import ShoeConfig
from .contract import FootInput, dev_foot_input
from .fit_risk import FitCriterion, deltas, flags_from_deltas, misfit_score, mth_foot_width, predicted_probabilities
from .grading import grade, grade_lattice, select_size, template_quantities
from .last_metrics import ball_quantities_at
from .last_param import LastLattice
from .zone_error import ZoneErrorSpec, draw_error, zone_weights

GROUPS = ("A", "A_best", "A_recon", "B", "C", "D")
GROUP_NOTES = {
    "A": "标准号型楦派生鞋腔（真实脚长最近半号、跖围最近一型）",
    "A_best": "标准号型中风险最小的号型（相邻 9 种，事后选，最强对照）",
    "A_recon": "标准号型，按重建结果选号型",
    "B": "重建 + 不启用误差补偿",
    "C": "重建 + 启用分区误差补偿",
    "D": "扫描 + 普通设计（上限）",
}
TYPE_QUANTUM = 7.0  # a full fit type of GB/T 3293-2017 4.2.3 (mm of ball girth)
TOLERANCE_KEYS = ("toe_allowance", "ball_girth")
PROP_NAMES = ("FL", "FW", "BG", "IG", "IH", "HW", "BW", "IG_GB", "TH", "BH", "HPH", "MTH_W")  # the design quantities whose error is propagated (an optional height can be missing on a foot; MTH_W = foot section width at the first MTP station)


# --------------------------------------------------------------------------------------
# configuration, measurement
# --------------------------------------------------------------------------------------


STD_SIZE_QUANTUM = 5.0  # mm: the length quantum of whole half sizes (the standard-size controls A always use it)


def scalar_config(hw_design: bool = False, alternative: bool = False, size_quantum: float | None = None) -> ShoeConfig:
    """The scalar design of B, C and D: the two-sided control ``ShoeConfig()`` (every band keeps both limits, no slack; decision thread 2026-10-26, set before any real result was seen),
    the heel width reported only (``hw_design``: designed on its tight side). ``alternative``: the earlier preset (BG, IG_GB tight side only, loose limit raised by the slack), kept as
    the sensitivity run. ``size_quantum``: the length quantum of the size decision of B, C and D (None: the preset's half size of 5 mm; 0: continuous length, a custom print is not
    bound to a size grid)."""
    cfg = ShoeConfig.alternative() if alternative else ShoeConfig()
    cfg.bands.report_only = ("heel_protrusion",) if hw_design else ("heel_protrusion", "heel_width")
    if size_quantum is not None:
        cfg = dataclasses.replace(cfg, steps=dataclasses.replace(cfg.steps, size_quantum=float(size_quantum)))
    return cfg


def standard_config(cfg: ShoeConfig, type_quantum: float = TYPE_QUANTUM) -> ShoeConfig:
    """``cfg`` with the fit type quantised (grading in whole types) and the length in whole half sizes."""
    c = dataclasses.replace(cfg, steps=dataclasses.replace(cfg.steps, type_quantum_girth=type_quantum, size_quantum=STD_SIZE_QUANTUM))
    return c


def measure_mesh(V: np.ndarray, F: np.ndarray, foot: str = "left", contact: bool = True, sigma: dict | None = None) -> FootInput:
    """Development measurement of a mesh (part-1 definitions, own implementation). ``contact``: the mesh is lowered by its own plantar contact height first, so that heights and
    girths are taken against the foot's own sole (a scan taken on a scene floor)."""
    fi = dev_foot_input(V, F, foot, sigma=sigma)
    if contact:
        z_c = float(fi.features.qc["floor_offset"])
        fi = dev_foot_input(V - np.array([0.0, 0.0, z_c]), F, foot, sigma=sigma)
    return fi


# --------------------------------------------------------------------------------------
# propagation of the zone error to the design quantities, the posteriors of B and C
# --------------------------------------------------------------------------------------


def measured_ext(fi: FootInput) -> dict:
    """The foot's measured design quantities plus the section width at the first metatarsophalangeal station (``MTH_W``)."""
    return {**fi.measured(), "MTH_W": mth_foot_width(fi)}


def mth_report(R: FootInput, prop: dict | None, mult: float, exact: bool = False, w_foot: float | None = None) -> dict | None:
    """Width of the first-MTP section of the reconstruction ``R`` (``w_foot``: the width given by ``world_shift``) with the bias and sd that the propagation gives it at amplitude ``mult``
    (None: the propagation has no ``MTH_W``)."""
    w = mth_foot_width(R) if w_foot is None else w_foot
    if exact:
        return {"w_foot": w, "bias": 0.0, "sd": SD_FLOOR}
    if not prop or "MTH_W" not in prop.get("names", ()):
        return None
    p, f = prop_at(prop, mult)
    j = list(p["names"]).index("MTH_W")
    return {"w_foot": w, "bias": f * p["bias"][j], "sd": max(f * p["sd"][j], SD_FLOOR)}


def propagation_errors(fi: FootInput, ti: int, spec: ZoneErrorSpec, n_draws: int, seed: int = 0, mult: float = 1.0, names=None, foot: str = "left") -> np.ndarray:
    """(n_draws, K) errors  measured(R) − measured(T)  of the design quantities for ``n_draws`` simulated reconstructions R of the foot ``fi`` (index ``ti`` in the seed)."""
    names = tuple(names or PROP_NAMES)
    tg = fi.targets()
    W = zone_weights(fi.V, fi.F, float(tg.FL))
    mt = measured_ext(fi)
    rows = []
    for k in range(n_draws):
        dr = draw_error(spec, fi.V, fi.F, float(tg.FL), float(tg.FW), np.random.default_rng([seed, ti, k]), weights=W)
        mr = measured_ext(measure_mesh(dr.apply(mult), fi.F, foot))
        rows.append([mr[n] - mt[n] if n in mr and n in mt else np.nan for n in names])  # an optional height measure can be missing on one foot
    return np.asarray(rows, float)


def bias_only_spec(spec: ZoneErrorSpec) -> ZoneErrorSpec:
    """``spec`` with the fluctuation switched off (no smooth part, no white noise, no far points): only the zones' biases remain."""
    zones = {z: dataclasses.replace(e, sd=0.0, p95_abs=None, far_ratio=None) for z, e in spec.zones.items()}
    return dataclasses.replace(spec, zones=zones, white=0.0, sd_FL=0.0, sd_FW=0.0)


def systematic_bias(truths: list[FootInput], spec: ZoneErrorSpec, mult: float = 1.0, names=None, seed: int = 0, foot: str = "left") -> np.ndarray:
    """Mean over the feet of the error of the design quantities that the zone biases alone produce (``bias_only_spec``; one deterministic reconstruction per foot). The propagated bias
    ``propagation`` also holds the shift that the random fluctuation gives the extent measures (FL, FW: maxima over the surface), which a real reconstruction error need not have; the
    correction of C subtracts this systematic part (decision thread 2026-10-26)."""
    bo = bias_only_spec(spec)
    return np.nanmean(np.vstack([propagation_errors(fi, ti, bo, 1, seed, mult, names, foot) for ti, fi in enumerate(truths)]), axis=0)


def propagation_from_errors(E: np.ndarray, names, spec: ZoneErrorSpec, mult: float, seed: int, n_feet: int, n_draws: int) -> dict:
    """Bias and covariance of the error rows ``E`` (NaN = not measured: means and covariances use the pairwise complete rows)."""
    K = len(names)
    bias = np.array([np.nanmean(E[:, i]) if np.isfinite(E[:, i]).any() else 0.0 for i in range(K)])
    cov = np.zeros((K, K))
    for i in range(K):
        for j in range(i, K):
            ok = np.isfinite(E[:, i]) & np.isfinite(E[:, j])
            if ok.sum() > 1:
                cov[i, j] = cov[j, i] = np.cov(E[ok, i], E[ok, j])[0, 1]
    return {"names": list(names), "bias": bias.tolist(), "cov": cov.tolist(), "sd": np.sqrt(np.diag(cov)).tolist(), "n": int(len(E)), "mult": float(mult), "seed": int(seed),
            "n_feet": int(n_feet), "n_draws": int(n_draws), "spec": spec.to_dict()}


def propagation(truths: list[FootInput], spec: ZoneErrorSpec, n_draws: int, seed: int = 0, mult: float = 1.0, names=None, foot: str = "left") -> dict:
    """Error of the measured design quantities that the zone error ``spec`` (at amplitude ``mult``) produces: simulate ``n_draws`` reconstructions of every foot, measure them
    again from scratch, and take the mean (bias b_q) and covariance (Σ_q) of  measured(R) − measured(T)  over all feet and draws. The same zone error acts on every foot; a
    different amplitude is, to first order, b → m·b, Σ → m²·Σ (``compensated_posterior`` rescales; ``linearity_check`` tests it)."""
    names = tuple(names or PROP_NAMES)
    E = np.vstack([propagation_errors(fi, ti, spec, n_draws, seed, mult, names, foot) for ti, fi in enumerate(truths)])
    return propagation_from_errors(E, names, spec, mult, seed, len(truths), n_draws)


def scale_fluctuation(prop: dict, k: float) -> dict:
    """The propagation with the fluctuation scaled by ``k`` (covariance × k², sd × k) at every amplitude; the bias is not touched. Amplitude calibration: ``k`` = spread of the real
    reconstruction errors of the development feet ÷ the propagated spread (the zone-error generator over-states the fluctuation of the design quantities; see the calibration note)."""
    def one(p):
        q = dict(p)
        q["cov"] = (np.array(p["cov"], float) * k * k).tolist()
        q["sd"] = [float(x) * k for x in p["sd"]]
        q["sd_scale"] = float(p.get("sd_scale", 1.0)) * k
        return q
    out = one(prop)
    if "by_mult" in prop:
        out["by_mult"] = {m: one(v) for m, v in prop["by_mult"].items()}
    return out


def measured_bias_table(prop: dict, bias: dict, sd_bias: dict, k: float, girth_sd: dict | None = None) -> dict:
    """The propagation for real persons (decision thread 2026-10-26): the fluctuation of ``prop`` scaled by ``k`` (``scale_fluctuation``), the bias of the quantities in ``bias`` replaced by
    the measured one (mean over the development persons), and the spread of that bias between persons ``sd_bias`` (σ_offset) added to the variance of the same quantity: σ² = (k·σ_prop)² +
    σ_offset², the rule of the girth calibration. The amplitude ``m`` of an entry multiplies bias and spread. The other quantities keep the propagated bias. ``girth_sd`` ({quantity: σ}): the
    girths that part 1 hands over as calibrated estimates Ĝ′ (bias 0, that σ, no cross terms): a design from Ĝ′ keeps its own rows, so these entries are not read, and the mesh-girth
    bias of the propagation must not be taken a second time. ``sd_offset`` and ``bias_total`` of an entry are what ``world_shift`` reads."""
    def one(p, m):
        q = dict(p)
        names = list(p["names"])
        b, C = np.array(p["bias"], float), np.array(p["cov"], float)
        for n, v in bias.items():
            j = names.index(n)
            b[j] = m * v
            C[j, j] += (m * sd_bias.get(n, 0.0)) ** 2
        for n, sd in (girth_sd or {}).items():
            j = names.index(n)
            b[j] = 0.0
            C[j, :] = C[:, j] = 0.0
            C[j, j] = (m * sd) ** 2
        q.update(bias=b.tolist(), cov=C.tolist(), sd=np.sqrt(np.diag(C)).tolist(), bias_measured=sorted(bias), sd_offset={n: m * float(sd_bias.get(n, 0.0)) for n in bias})
        return q
    out = scale_fluctuation(prop, k)
    res = one(out, float(out.get("mult", 1.0)))
    if "by_mult" in out:
        res["by_mult"] = {m: one(v, float(m)) for m, v in out["by_mult"].items()}
    return res


def world_shift(R: FootInput, truth: FootInput, prop: dict, mult: float, z, zeta=None) -> tuple[FootInput, float | None, list]:
    """``R`` (a simulated reconstruction) moved into the error world of the real persons (decision thread 2026-10-26): every design quantity q that the table covers gets the error
    f·b_q + f·s_q·z_q + k·(e_q − f·b̃_q)  (e_q = the generator's error of the quantity, b̃ = its mean ``bias_total``; b_q the table's bias, the measured one where there is one; s_q = ``sd_offset``,
    the between-person spread; z a standard normal draw per quantity: this person's offset; k = ``sd_scale``, the calibrated fluctuation scale; f = the factor of ``prop_at``). The bias and
    the person offsets are the measured ones, the fluctuation keeps the generator's correlation structure at k times its size. This is the world that C of the same table assumes.
    A quantity that the sheared simulated mesh cannot be measured for (a far-point patch can tear a sparse mesh: the heel width) has no generator error: it is drawn from the table,
    f·b_q + f·s_q·z_q + √((f·sd_q)² − (f·s_q)²)·ζ_q  (``zeta`` standard normal per quantity; independent of the other quantities), and is listed in the third return value.
    Returns the moved input, the moved width of the first-MTP section (None: not covered) and the filled quantities. The mesh is untouched; the design reads the measures only."""
    p, f = prop_at(prop, mult)
    names = list(p["names"])
    btot = p.get("bias_total", p["bias"])
    off = p.get("sd_offset", {})
    k = float(p.get("sd_scale", 1.0))
    zeta = np.zeros(len(names)) if zeta is None else zeta
    filled = {}
    for j, n in enumerate(names):
        if n in R.uncertainty.names and n not in R.measure and n in truth.measure:
            s_off = f * off.get(n, 0.0)
            filled[n] = float(truth.measure[n]) + f * p["bias"][j] + s_off * float(z[j]) + float(np.sqrt(max((f * p["sd"][j]) ** 2 - s_off**2, 0.0))) * float(zeta[j])
    if filled:
        R = dataclasses.replace(R, measure={**R.measure, **filled})
    mr, mt = measured_ext(R), measured_ext(truth)
    new = {n: mt[n] + f * p["bias"][j] + f * off.get(n, 0.0) * float(z[j]) + k * (mr[n] - mt[n] - f * btot[j]) for j, n in enumerate(names) if n in mr and n in mt and n not in filled}
    mth = new.pop("MTH_W", None)
    return dataclasses.replace(R, measure={**R.measure, **{n: v for n, v in new.items() if n in R.uncertainty.names}}), mth, sorted(filled)


def prop_at(prop: dict, mult: float):
    """(propagation, factor) for amplitude ``mult``: the propagation calibrated at that amplitude (``prop["by_mult"]``, factor 1) if there is one, else the base propagation scaled to first
    order (b → m·b, Σ → m²·Σ). The bias is not linear in the amplitude (``linearity_check``), so the simulation calibrates every amplitude it runs."""
    own = prop.get("by_mult", {}).get(f"{mult:g}")
    return (own, 1.0) if own is not None else (prop, mult)


# Girth calibration of part 1 (decision thread 2026-10-26, placeholder until the contract is frozen): the girth estimate Ĝ is moved by ``offset`` (Ĝ′ = Ĝ + offset) and its σ is
# √(σ_within² + σ_offset²); σ_within is the spread of the repeat photo groups of one foot (selection thread, 8 groups, 6 degrees of freedom).
GIRTH_CAL_DECISION = {"BG": {"offset": 6.41, "sd_offset": 0.86, "sd_within": 1.88}, "IG_GB": {"offset": -1.86, "sd_offset": 2.76, "sd_within": 2.40}}


GIRTH_SD_DECISION = {q: float(np.hypot(c["sd_within"], c["sd_offset"])) for q, c in GIRTH_CAL_DECISION.items()}  # σ of the calibrated girth estimates: BG 2.07, IG_GB 3.66 mm
GIRTH_RHO = 0.53  # correlation of the BG and IG_GB estimates under the deployed recipe (v2; 95 % interval 0.38–0.66; decision thread 2026-10-26; the old recipe gave 0.46)
GIRTH_FW_CORR = {"BG": 0.56, "IG_GB": 0.52}  # correlation of the girth estimates' error with the error of the foot width FW (measurement/girth_estimate_table.json, decision thread 2026-10-26). The correlations with FL (BG −0.12, IG_GB −0.03) are left out for now


def _chol_psd(C: np.ndarray) -> np.ndarray:
    """Lower factor L of a correlation matrix (L Lᵀ = C); an indefinite matrix is first clipped to its positive eigenvalues."""
    try:
        return np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(C)
        return v * np.sqrt(np.clip(w, 0.0, None))


def girth_draw(resid, x: float = 0.0, rho: float = GIRTH_RHO, fw_corr: dict | None = None) -> list:
    """Standard-normal errors (z_BG, z_IG_GB) of the two girth estimates given the standardised FW error ``x`` of the reconstruction mesh: correlated with ``rho`` with each other and with
    ``fw_corr`` = {quantity: r} with FW (conditional normal; ``resid`` = two independent standard normals). Without ``fw_corr`` it is the plain pair with correlation ``rho``."""
    fw_corr = GIRTH_FW_CORR if fw_corr is None else fw_corr
    rb, ri = fw_corr.get("BG", 0.0), fw_corr.get("IG_GB", 0.0)
    C = np.array([[1.0 - rb * rb, rho - rb * ri], [rho - rb * ri, 1.0 - ri * ri]])
    return list(np.array([rb, ri]) * x + _chol_psd(C) @ np.asarray(resid, float))


def girth_estimate_input(R: FootInput, truth: FootInput, z, sd: dict, mult: float = 1.0, rho: float = GIRTH_RHO, fw_corr: dict | None = None) -> FootInput:
    """``R`` with the girths the way part 1 hands them over after the calibration: BG and IG_GB are estimates  Ĝ′ = true + mult·sd·z  (unbiased, ``sd`` from ``GIRTH_SD_DECISION``,
    ``z`` standard normal: ``girth_draw``), their uncertainty rows std ``sd``, bias 0 and the correlations ``rho`` (BG–IG_GB) and ``fw_corr`` (with FW), marked as girth from the part-1
    estimate. The other quantities keep the values measured on the simulated reconstruction mesh."""
    fw_corr = GIRTH_FW_CORR if fw_corr is None else fw_corr
    rows = {q: {"std": float(sd[q]), "bias": 0.0} for q in sd if q in R.uncertainty.names}
    corr = {("BG", "IG_GB"): rho} if len(rows) == 2 else {}
    corr.update({(q, "FW"): r for q, r in fw_corr.items() if q in rows})
    unc, _ = R.uncertainty.with_girth_estimates(rows, corr or None)
    tm = truth.measured()
    m = dict(R.measure)
    for i, q in enumerate(sorted(rows)):
        m[q] = float(tm[q] + mult * sd[q] * z[i])
    return dataclasses.replace(R, measure=m, uncertainty=unc, girth={"used": sorted(rows), "model": "simulated calibrated estimate"})


def apply_girth_calibration(fi: FootInput, cal: dict | None = None, rho: float = GIRTH_RHO, fw_corr: dict | None = None) -> FootInput:
    """The foot input with the calibrated girth rows: the uncertainty takes bias −offset (true value = Ĝ + offset) and σ = √(σ_within² + σ_offset²) for the quantities in ``cal``
    (default ``GIRTH_CAL_DECISION``), the correlation ``rho`` between the two and ``fw_corr`` (default ``GIRTH_FW_CORR``) with FW; the measure stays Ĝ. Their provenance is marked as girth
    from the part-1 estimate, so that ``compensated_posterior`` keeps the rows."""
    cal = cal or GIRTH_CAL_DECISION
    fw_corr = GIRTH_FW_CORR if fw_corr is None else fw_corr
    rows = {q: {"std": float(np.hypot(c["sd_within"], c["sd_offset"])), "bias": -float(c["offset"])} for q, c in cal.items() if q in fi.uncertainty.names}
    corr = {("BG", "IG_GB"): rho} if len(rows) == 2 else {}
    corr.update({(q, "FW"): r for q, r in fw_corr.items() if q in rows})
    unc, _ = fi.uncertainty.with_girth_estimates(rows, corr or None)
    used = sorted(set((fi.girth or {}).get("used", ())) | set(rows))
    return dataclasses.replace(fi, uncertainty=unc, girth={**(fi.girth or {}), "used": used, "calibration": {q: dict(cal[q]) for q in rows}})


def compensated_posterior(fi: FootInput, prop: dict, mult: float = 1.0, fw_corr: dict | None = None) -> Posterior:
    """Posterior of the true quantities of the reconstruction ``fi`` for C: measured − b_q, covariance Σ_q of the propagation at amplitude ``mult`` (``prop_at``; quantities the propagation
    does not cover keep the foot input's own σ). A girth that comes from the part-1 estimate is correlated with the propagated foot width FW (``fw_corr``, default ``GIRTH_FW_CORR``):
    the cross term is  r·σ_girth·σ_FW  as far as the whole matrix stays positive semi-definite (otherwise scaled down)."""
    fw_corr = GIRTH_FW_CORR if fw_corr is None else fw_corr
    m0 = mult
    prop, mult = prop_at(prop, mult)
    names = tuple(fi.uncertainty.names)
    meas = fi.measured()
    pn = list(prop["names"])
    own = set((fi.girth or {}).get("used", ()))  # girths that come from the part-1 estimate keep their own calibrated bias and σ (the propagation is of the mesh girths)
    isown = np.array([n in own for n in names], float)
    b = np.array(fi.uncertainty.bias, float) * isown * m0 / mult  # (the rows that keep their own σ scale with the amplitude ``m0`` whichever propagation is used)
    S = np.array(fi.uncertainty.cov, float)
    P = np.array(prop["cov"], float)
    keep = [n for n in pn if n in names and n not in own]
    ii = [names.index(n) for n in keep]
    jj = [pn.index(n) for n in keep]
    for i, j in zip(ii, jj):
        b[i] = prop["bias"][j]
    rest = [k for k in range(len(names)) if k not in ii]
    S[np.ix_(ii, rest)] = S[np.ix_(rest, ii)] = 0.0  # the propagated block is independent of the rows that keep their own σ (a mix of two matrices need not be positive definite) ...
    S[np.ix_(ii, ii)] = P[np.ix_(jj, jj)]
    X = np.zeros_like(S)  # ... except the correlation of the girth estimates with the foot width
    if "FW" in keep:
        k = names.index("FW")
        for q, r in fw_corr.items():
            if q in own and q in names:
                i = names.index(q)
                X[i, k] = X[k, i] = r * sqrt(S[i, i] * S[k, k])
    mean = np.array([meas[n] for n in names]) - mult * b
    f = np.where(isown > 0, m0 / mult, 1.0)  # S rows/cols: propagation block × mult², own rows × m0²
    scale = mult * mult * np.outer(f, f)
    S, X = S * scale, X * scale
    if X.any():
        lo, hi = 0.0, 1.0  # the largest share t of the cross terms for which the matrix is positive semi-definite
        if np.linalg.eigvalsh(S + X).min() >= -1e-9:
            lo = 1.0
        else:
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.linalg.eigvalsh(S + mid * X).min() >= -1e-9 else (lo, mid)
        S = S + lo * X
    S = S + SD_FLOOR**2 * np.eye(len(names))
    return Posterior(names, mean, S, None, f"compensated: zone error propagated (n={prop['n']}, mult={mult:g})")


SD_FLOOR = 0.1  # mm: the measures taken as exact still carry this σ (the optimiser's relaxation units divide by σ, a zero would break them)


def part1_values(fi: FootInput) -> dict:
    """The measures as part 1 hands them over: a girth that comes from the part-1 estimate (``fi.girth["used"]``) is the calibrated Ĝ′ = measured − bias."""
    own = set((fi.girth or {}).get("used", ()))
    meas = fi.measured()
    return {n: meas[n] - (float(fi.uncertainty.bias[i]) if n in own else 0.0) for i, n in enumerate(fi.uncertainty.names)}


def naive_posterior(fi: FootInput, sd_floor: float = SD_FLOOR) -> Posterior:
    """The reconstruction's measures taken as exact (B, D): mean = ``part1_values``, covariance ``sd_floor``² on the diagonal."""
    names = tuple(fi.uncertainty.names)
    v = part1_values(fi)
    return Posterior(names, np.array([v[n] for n in names]), sd_floor**2 * np.eye(len(names)), None, "exact (no error compensation)")


# --------------------------------------------------------------------------------------
# the cavities
# --------------------------------------------------------------------------------------


class CompromiseCase(CavityCase):
    """``CavityCase`` whose size decision, when the two toe limits cannot both hold at the chance levels (status ``tight_first`` or ``capped``: the loose side is given up), takes the
    candidate size with the least total toe risk  P(allowance < lo) + P(allowance > hi)  instead; the status becomes ``compromise``. The rest of the design is unchanged."""

    def size_for(self, method, post=None, ch=None):
        sz = super().size_for(method, post, ch)
        if sz.status not in ("tight_first", "capped") or not sz.candidates:
            return sz
        post, ch = post or self.post, ch or self.ch
        b = self.cfg.bands.toe
        i = post.names.index("FL")
        sig = hypot(float(np.sqrt(post.cov[i, i])), ch.tolerance.get("toe_allowance", 0.0) / sqrt(3.0))
        n, a = min(sz.candidates, key=lambda c: norm.cdf((b.lo - c[1]) / sig) + norm.sf((b.hi - c[1]) / sig))
        L = a + float(post.mean[i]) - self.cfg.bands.frame_offset
        return dataclasses.replace(sz, n_size=float(n), L_last=float(L), allowance=float(a), status="compromise", levels=size_levels(a, sig, b.lo, b.hi))


def scalar_designs(fi: FootInput, posts: dict, base: LastLattice, cfg: ShoeConfig, ch: ChanceConfig | None = None) -> dict:
    """Scalar chance-constrained design (Gaussian tier) of the foot ``fi`` for every named posterior in ``posts`` (they share the size-wise Jacobian): name → (lattice, info).
    ``info["feasible"]`` is False when the limits could not all hold: the size decision had to compromise (``CompromiseCase``) or the optimiser relaxed the tight / loose limits
    (``delta_tight``, ``delta_loose`` in σ units)."""
    ch = ch or ChanceConfig(n_design_dim=cfg.ffd.n_var)
    case = CompromiseCase(fi.targets(), next(iter(posts.values())), base, cfg, ch)
    out = {}
    for k, post in posts.items():
        res = case.run("gauss", post=post, evaluate=False)
        d = res.design
        out[k] = (
            d.lattice,
            {
                "n_size": float(res.size.n_size), "L_last": float(res.size.L_last), "status": res.size.status, "toe_allowance_nominal": float(res.size.allowance),
                "delta_tight": float(d.delta_tight), "delta_loose": float(d.delta_loose),
                "feasible": bool(res.size.status in ("feasible", "nearest") and d.delta_tight <= 1e-6 and d.delta_loose <= 1e-6),
            },
        )
    return out


def standard_lattice(fi: FootInput, base: LastLattice, cfg_std: ShoeConfig, n_size: float | None = None, type_shift: float | None = None):
    """Graded base last of the standard-size control: the nearest half size and the nearest fit type of the foot ``fi`` (``type_shift`` / ``n_size`` force others). Returns (lattice, info)."""
    if type_shift is None:
        g = grade(fi.targets(), base, cfg_std, n_size)
        return g.lattice, {"n_size": float(g.choice.n_size), "type_shift_girth": float(g.choice.type_shift_girth), "L_last": float(g.choice.L_last)}
    tg = fi.targets()
    tmpl = template_quantities(base, cfg_std)
    ch = select_size(tg, tmpl, cfg_std, n_size)
    st = cfg_std.steps
    n = ch.n_size
    r_w, r_i = st.basic_width / st.ball_girth, st.instep_girth / st.ball_girth
    G_n = tmpl["ball_girth"] + n * st.ball_girth
    ch = dataclasses.replace(
        ch, type_shift_girth=float(type_shift), ball_girth=G_n + type_shift, ball_width=tmpl["ball_width"] + n * st.basic_width + type_shift * r_w, instep_girth=tmpl["instep_girth"] + n * st.instep_girth + type_shift * r_i
    )
    planes = tg.foot_planes()
    lat, _, _ = grade_lattice(base, ch, measure=lambda lat: ball_quantities_at(lat, planes, cfg_std))
    return lat, {"n_size": float(n), "type_shift_girth": float(type_shift), "L_last": float(ch.L_last)}


def best_standard(truth: FootInput, base: LastLattice, cfg_std: ShoeConfig, cfg: ShoeConfig, crit: FitCriterion):
    """The least-misfitting standard cavity among the nearest size ± 1 half size × the nearest fit type ± 1 type, judged against the true foot (an oracle control)."""
    lat0, info0 = standard_lattice(truth, base, cfg_std)
    best = None
    for dn in (-1.0, 0.0, 1.0):
        for dt in (-TYPE_QUANTUM, 0.0, TYPE_QUANTUM):
            if dn == 0.0 and dt == 0.0:
                lat, info = lat0, info0
            else:
                lat, info = standard_lattice(truth, base, cfg_std, n_size=info0["n_size"] + dn, type_shift=info0["type_shift_girth"] + dt)
            s = misfit_score(deltas(lat, truth, cfg), crit)
            if best is None or s < best[0] - 1e-9 or (abs(s - best[0]) <= 1e-9 and abs(dn) + abs(dt) < best[3]):
                best = (s, lat, {**info, "dn": dn, "dtype": dt, "score": float(s)}, abs(dn) + abs(dt))
    return best[1], best[2]


@dataclass
class FootGroups:
    """Cavities that do not depend on the reconstruction: A, A_best, D of one true foot."""

    lattices: dict
    info: dict


def foot_groups(truth: FootInput, base: LastLattice, cfg: ShoeConfig, crit: FitCriterion, ch: ChanceConfig | None = None, with_best: bool = True) -> FootGroups:
    cfg_std = standard_config(cfg)
    lat_A, info_A = standard_lattice(truth, base, cfg_std)
    lats, info = {"A": lat_A}, {"A": info_A}
    if with_best:
        lats["A_best"], info["A_best"] = best_standard(truth, base, cfg_std, cfg, crit)
    d = scalar_designs(truth, {"D": naive_posterior(truth)}, base, cfg, ch)["D"]
    lats["D"], info["D"] = d
    return FootGroups(lats, info)


def evaluate_cavity(lat: LastLattice, truth: FootInput, cfg: ShoeConfig, crit: FitCriterion) -> dict:
    d = deltas(lat, truth, cfg)
    return {"deltas": {k: float(v) for k, v in d.items()}, "flags": flags_from_deltas(d, crit)}


def tolerance_of(ch: ChanceConfig) -> dict:
    return {k: ch.tolerance.get(k, 0.0) for k in TOLERANCE_KEYS}


def assess_reconstruction(
    truth: FootInput, R: FootInput | None, fg: FootGroups, base: LastLattice, cfg: ShoeConfig, crit: FitCriterion, prop: dict, mult: float = 1.0, ch: ChanceConfig | None = None,
    n_pred: int = 4000, seed_key="0", posterior: str = "zone", with_lattices: bool = False, mth_w: float | None = None,
):
    """Make B, C and A_recon from the reconstruction ``R`` (None: no error, R = the foot), judge every group (``fg`` holds A, A_best, D) against the true foot ``truth`` and write the pre-print
    report of each cavity from the reconstruction. ``posterior``: ``"zone"`` = the zone error propagated to the design quantities, scaled by ``mult`` (C of the route); ``"contract"`` = the
    foot input's own uncertainty (the part-1 σ and bias, for a real reconstruction). Returns the record {"mult", "groups", "measured_error"} (and the lattices of all groups)."""
    ch = ch or ChanceConfig(n_design_dim=cfg.ffd.n_var)
    cfg_std = standard_config(cfg)
    tol = tolerance_of(ch)
    rec = {"mult": float(mult), "groups": {}}
    const = {k: evaluate_cavity(lat, truth, cfg, crit) for k, lat in fg.lattices.items()}
    if R is None:  # the reconstruction is the foot: B = C = D, A_recon = A
        R = truth
        post_C = naive_posterior(truth)
        lats = {"B": fg.lattices["D"], "C": fg.lattices["D"], "A_recon": fg.lattices["A"]}
        inf = {"B": fg.info["D"], "C": fg.info["D"], "A_recon": fg.info["A"]}
        rec["measured_error"] = {n: 0.0 for n in truth.measured()}
    else:
        post_C = compensated_posterior(R, prop, mult) if posterior == "zone" else Posterior.from_uncertainty(R.uncertainty, R.measured())
        des = scalar_designs(R, {"B": naive_posterior(R), "C": post_C}, base, cfg, ch)
        lats = {"B": des["B"][0], "C": des["C"][0]}
        inf = {"B": des["B"][1], "C": des["C"][1]}
        lats["A_recon"], inf["A_recon"] = standard_lattice(R, base, cfg_std)
        mt, mr = part1_values(truth), part1_values(R)
        rec["measured_error"] = {n: float(mr[n] - mt[n]) for n in mt if n in mr}
    rt = R.targets()
    mth = mth_report(R, prop, mult, exact=R is truth, w_foot=mth_w)
    allp = {**fg.lattices, **lats}
    for k, lat in allp.items():
        g = {"info": {**fg.info.get(k, {}), **inf.get(k, {})}}
        g.update(const[k] if k in const else evaluate_cavity(lat, truth, cfg, crit))
        g["pred"] = predicted_probabilities(lat, rt, post_C, cfg, crit, tol, n=n_pred, seed=zlib.crc32(f"{seed_key}|{k}".encode()), mth=mth)
        rec["groups"][k] = g
    return (rec, allp) if with_lattices else rec


def simulate_draw(
    truth: FootInput, fg: FootGroups, base: LastLattice, cfg: ShoeConfig, crit: FitCriterion, spec: ZoneErrorSpec, prop: dict, mults, seed_key, ch: ChanceConfig | None = None,
    n_pred: int = 4000, foot: str = "left", weights: np.ndarray | None = None, girth_sd: dict | None = None, girth_rho: float = GIRTH_RHO, fw_corr: dict | None = None,
    world: bool = False,
) -> list:
    """One random reconstruction error of the foot at every amplitude in ``mults`` (the same field scaled: paired across amplitudes), each assessed by ``assess_reconstruction``.
    ``girth_sd`` (e.g. ``GIRTH_SD_DECISION``): BG and IG_GB are not read off the simulated mesh but are calibrated estimates with that σ, correlated with each other (``girth_rho``) and with
    the width error of the simulated mesh (``fw_corr``, default ``GIRTH_FW_CORR``; {} = independent). ``world``: the design quantities of the simulated mesh are moved into the error world
    of the table ``prop`` (``world_shift``: measured bias, person offsets, fluctuation × k; the table is ``measured_bias_table``) before the girths are drawn and the groups made.
    Returns one record per amplitude; an amplitude that fails (the simulated mesh cannot be measured: ``failed`` holds the error) has no groups, ``filled`` lists the quantities that
    ``world_shift`` drew from the table."""
    tg = truth.targets()
    dr = draw_error(spec, truth.V, truth.F, float(tg.FL), float(tg.FW), np.random.default_rng(seed_key), weights=weights)
    fw_corr = GIRTH_FW_CORR if fw_corr is None else fw_corr
    resid = np.random.default_rng([*seed_key, 7]).standard_normal(2) if girth_sd else None  # one pair per draw, scaled with the amplitude
    fw_true = truth.measured()["FW"]
    z_off = np.random.default_rng([*seed_key, 11]).standard_normal(len(prop["names"]))  # this draw's person: the offsets of the bias (paired across amplitudes)
    zeta = np.random.default_rng([*seed_key, 13]).standard_normal(len(prop["names"]))  # for a quantity that the sheared mesh cannot be measured for
    mth_w, filled = {}, {}

    def reconstruction(m):
        if m == 0.0:
            return None
        R = measure_mesh(dr.apply(m), truth.F, foot)
        if world:
            R, mth_w[m], filled[m] = world_shift(R, truth, prop, m, z_off, zeta)
        if not girth_sd:
            return R
        x = 0.0  # the width error of this reconstruction in units of its propagated bias and sd: the girth estimates' error follows it with ``fw_corr``
        p, f = prop_at(prop, m)
        if fw_corr and "FW" in p["names"]:
            j = list(p["names"]).index("FW")
            x = (R.measured()["FW"] - fw_true - f * p["bias"][j]) / max(f * p["sd"][j], SD_FLOOR)
        return girth_estimate_input(R, truth, girth_draw(resid, x, girth_rho, fw_corr), girth_sd, m, girth_rho, fw_corr)

    out = []
    for m in mults:
        try:  # an amplitude whose reconstruction cannot be measured is recorded as failed, the others of the draw stay
            r = assess_reconstruction(truth, reconstruction(m), fg, base, cfg, crit, prop, m, ch, n_pred, seed_key, mth_w=mth_w.get(m))
            if filled.get(m):
                r["filled"] = filled[m]
        except Exception as e:  # noqa: BLE001
            r = {"mult": float(m), "failed": f"{type(e).__name__}: {e}"}
        out.append(r)
    return out


def linearity_check(truths: list[FootInput], spec: ZoneErrorSpec, mults=(1.0, 3.0), n_draws: int = 4, seed: int = 7, foot: str = "left") -> dict:
    """Is the propagation linear in the amplitude? Bias and sd of every design quantity at the multipliers, divided by the multiplier (equal if linear)."""
    out = {}
    for m in mults:
        p = propagation(truths, spec, n_draws, seed, m, foot=foot)
        out[f"{m:g}"] = {n: {"bias_per_mult": b / m, "sd_per_mult": s / m} for n, b, s in zip(p["names"], p["bias"], p["sd"])}
    return out
