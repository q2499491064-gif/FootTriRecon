"""Zone-wise reconstruction error: the input of the closed-loop simulation and the way it reaches the design quantities.

Part 1 reports its surface error per zone as a summary (mean bias, fluctuation, high quantile, far-point ratio, scan noise floor; the colour-map
thread's file). Part 2 needs it twice:

* **to simulate a reconstruction** of a foot of known shape (``ZoneErrorSpec.draw`` → ``ErrorDraw.apply(mult)``): a signed normal displacement
  e(v) = b_z(v) + σ_z(v)·g(v) + white, g a smooth unit-RMS random field (bumps of width ``ell``), b_z and σ_z blended smoothly between the zones, plus the global
  scale errors of FL and FW. ``mult`` scales every part together (0 = the reconstruction is the foot; 0.5 … 3 = the sensitivity analysis), and one draw
  gives the same field at every ``mult`` (paired comparison across amplitudes);
* **to compensate it in the design**: the error of the measured design quantities (FL, FW, BG, IG_GB, BW, HW, …) that a given zone error produces is
  estimated by simulation (``propagation``): mean bias b_q and covariance Σ_q of  measured(reconstruction) − measured(foot). The design then takes the
  posterior  mean = measured − b_q,  covariance = Σ_q  (`closed_loop.compensated_posterior`), i.e. it subtracts the mean bias first and keeps the margin for
  the fluctuation.

Sign convention: e > 0 = the reconstruction lies outside the foot (too large), e < 0 = inside (too narrow). Zones are those of the colour-map thread's ``region_sigma_r.json`` (sign + = the photo mesh lies outside the scan): heel u ≤ 0.20,
waist 0.20–0.62 (split medial / lateral by the normal), forefoot 0.62–0.80, toe > 0.80, dorsum = 0.20–0.80 with n_z ≥ 0.6 (takes precedence); the sole is not covered.
``ZoneErrorSpec.from_region_sigma`` reads that file (bias + sd_total per zone); the numbers of ``ZoneErrorSpec.placeholder`` are an assumption until it exists.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .foot_measure import resample_points
from .wrap import vertex_normals

ZONES = ("toe", "forefoot", "dorsum", "waist_medial", "waist_lateral", "heel")  # the keys of the colour-map thread's region_sigma_r.json (plus ``mth1``, which overlaps)
ZONE_NAMES_ZH = {"toe": "趾区", "forefoot": "前掌", "dorsum": "脚背", "waist_medial": "腰窝内侧", "waist_lateral": "腰窝外侧", "heel": "后跟", "mth1": "第一跖骨头"}
FAR_LIMIT = 10.0  # mm: a point farther than this from the reference is a far point (``params.far_mm`` of the colour-map thread's region_sigma_r.json); the far-point component is never smaller than this
FAR_RADIUS = 8.0  # mm: radius of one far-point patch (plateau, 2 mm cosine edge): ASSUMPTION, the colour-map file gives the share and the size of the error, not the shape
U_HEEL, U_FORE, U_TOES = 0.20, 0.62, 0.80  # zone borders along the foot (fractions of FL): heel u ≤ 0.20, waist 0.20–0.62, forefoot 0.62–0.80, toes > 0.80
NZ_DORSUM = 0.6  # dorsum = 0.20 ≤ u ≤ 0.80 and n_z ≥ 0.6 (takes precedence over waist and forefoot)


@dataclass
class ZoneError:
    """Error of one zone: signed mean ``bias`` (mm), fluctuation ``sd`` (mm, the smooth part), and the reported statistics that the generator does not use."""

    bias: float = 0.0
    sd: float = 1.5
    p95_abs: float | None = None  # 95th percentile of |error| (mm); with ``far_ratio`` it sets the size of the far-point component
    far_ratio: float | None = None  # share of the area farther than the far-point limit (``far_frac`` of the colour-map file): the share of the zone that gets a far-point error


@dataclass
class ZoneErrorSpec:
    zones: dict = field(default_factory=dict)  # zone → ZoneError
    ell: float = 25.0  # correlation length of the smooth part (mm)
    white: float = 0.5  # sd of the uncorrelated part (mm)
    sd_FL: float = 1.2  # global scale errors of the length and the width (mm of FL / FW)
    sd_FW: float = 1.5
    noise_floor: dict | float | None = None  # scan repeatability of the reference (mm; per zone), reported
    source: str = ""
    far_mm: float = FAR_LIMIT  # the colour-map thread's far-point limit: ``ZoneError.far_ratio`` is the area share beyond it

    @staticmethod
    def placeholder(sd: float = 1.5, bias: float = 0.0) -> "ZoneErrorSpec":
        """Same fluctuation and bias in every zone: the development assumption of ``foot_noise.perturb_foot`` until the measured zone error exists."""
        return ZoneErrorSpec({z: ZoneError(bias, sd) for z in ZONES}, source="placeholder (development assumption, not measured)")

    def zone(self, z: str) -> ZoneError:
        return self.zones.get(z) or ZoneError()

    def rms(self, z: str) -> float:
        """√(bias² + sd²) of a zone: the size of the zone's error at ``mult`` = 1 (the unit of the application tolerance τ)."""
        e = self.zone(z)
        return float(np.hypot(e.bias, e.sd))

    @staticmethod
    def from_region_sigma(d: dict | str | Path, white: float = 0.5, ell: float = 25.0, sd_key: str = "sd_total", sd_FL: float = 0.0, sd_FW: float = 0.0) -> "ZoneErrorSpec":
        """From the colour-map thread's ``region_sigma_r.json`` (dict or path): zone error = ``bias`` and ``sd_total`` (point deviation around the bias, all variance
        components); the smooth part of the generator gets  √(sd² − white²)  so that the total fluctuation matches. ``mth1`` is kept for reporting and τ (the generator does not use
        it: it overlaps the forefoot and the medial waist). The global FL / FW scale errors are 0 by default: the zone errors already hold them (the toe zone's front face)."""
        if not isinstance(d, dict):
            d = json.loads(Path(d).read_text(encoding="utf-8"))
        sr = d["sigma_r"]
        zones = {}
        for z in (*ZONES, "mth1"):
            if z in sr:
                e = sr[z]
                sd = float(e[sd_key])
                zones[z] = ZoneError(float(e["bias"]), float(np.sqrt(max(sd * sd - white * white, 0.0))), e.get("p95_abs"), e.get("far_frac"))
        floor = {z: float(v.get("sd_total", v.get("sd", np.nan))) for z, v in (d.get("noise_floor") or {}).items() if isinstance(v, dict)}
        # correlation length of the point deviations (mm): the file's whole-foot value, else the mean of the zones that have one; ``ell`` stays when the file has none (null: not reached within 60 mm)
        cl = (sr.get("whole") or {}).get("corr_length_mm")
        if cl is None:
            zs = [e["corr_length_mm"] for z, e in sr.items() if isinstance(e, dict) and z in ZONES and e.get("corr_length_mm")]
            cl = float(np.mean(zs)) if zs else None
        if cl:
            ell = float(cl)
        far_mm = float((d.get("params") or {}).get("far_mm", FAR_LIMIT))
        src = f"region_sigma_r.json (mode {d.get('mode')}, direction {d.get('direction')}, n_runs {d.get('n_runs')}; {sd_key})"
        return ZoneErrorSpec(zones, ell=ell, white=white, sd_FL=sd_FL, sd_FW=sd_FW, noise_floor=floor or None, source=src, far_mm=far_mm)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["zones"] = {z: asdict(e) for z, e in self.zones.items()}
        return d

    @staticmethod
    def from_dict(d: dict) -> "ZoneErrorSpec":
        zones = {z: ZoneError(**{k: v for k, v in e.items() if k in ZoneError.__dataclass_fields__}) for z, e in (d.get("zones") or {}).items()}
        extra = {k: d[k] for k in ("ell", "white", "sd_FL", "sd_FW", "noise_floor", "source", "far_mm") if k in d}
        return ZoneErrorSpec(zones, **extra)

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def from_json(path) -> "ZoneErrorSpec":
        return ZoneErrorSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _logistic(x: np.ndarray, edge: float, h: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(x - edge) / h))


def zone_weights(V: np.ndarray, F: np.ndarray, FL: float, h: float = 0.02, N: np.ndarray | None = None) -> np.ndarray:
    """(n_vertices, 6) soft membership of every vertex in the ``ZONES`` (rows sum to 1): heel / waist / forefoot / toe along the foot with logistic borders (width ``h``·FL), dorsum
    (surface facing up, n_z ≥ 0.6) over 0.20–0.80 taking precedence over waist and forefoot, the waist split medial / lateral by the normal."""
    N = vertex_normals(V, F) if N is None else N
    u = V[:, 0] / FL
    s_h, s_f, s_t = _logistic(u, U_HEEL, h), _logistic(u, U_FORE, h), _logistic(u, U_TOES, h)
    d = _logistic(N[:, 2], NZ_DORSUM, 0.05)
    lat = _logistic(N[:, 1], 0.0, 0.15)  # left foot: lateral = +y
    inner = s_h - s_t
    w_waist = (s_h - s_f) * (1 - d)
    W = np.stack([s_t, (s_f - s_t) * (1 - d), inner * d, w_waist * (1 - lat), w_waist * lat, 1.0 - s_h], axis=1)
    return W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)


@dataclass
class ErrorDraw:
    """One random draw of the reconstruction error, independent of the amplitude: ``apply(mult)`` scales it."""

    V: np.ndarray
    N: np.ndarray
    bias: np.ndarray  # (n,) mm at mult = 1
    smooth: np.ndarray  # (n,) mm at mult = 1 (σ_z(v)·g(v))
    white: np.ndarray  # (n,) mm at mult = 1
    far: np.ndarray  # (n,) mm at mult = 1: the far-point patches (zeros when the zone error file has no far-point share)
    e_FL: float
    e_FW: float
    FL: float
    FW: float

    def displacement(self, mult: float = 1.0) -> np.ndarray:
        return mult * (self.bias + self.smooth + self.white + self.far)

    def apply(self, mult: float = 1.0) -> np.ndarray:
        """Vertices of the simulated reconstruction (same connectivity): normal displacement, then the global FL / FW scaling."""
        W = self.V + self.N * self.displacement(mult)[:, None]
        W[:, 0] *= 1.0 + mult * self.e_FL / self.FL
        W[:, 1] *= 1.0 + mult * self.e_FW / self.FW
        return W


def draw_error(
    spec: ZoneErrorSpec, V: np.ndarray, F: np.ndarray, FL: float, FW: float, rng: np.random.Generator, n_centres: int = 90, z_max: float = 110.0,
    weights: np.ndarray | None = None,
) -> ErrorDraw:
    """Draw a reconstruction error of the foot ``V`` (canonical frame, pternion at x = 0, floor z = 0). The smooth field is a sum of Gaussian bumps (width ``spec.ell``) at random
    surface points below ``z_max``, scaled to unit RMS over those vertices and then to the zone's σ; ``weights`` (``zone_weights``) can be passed to save the recomputation."""
    N = vertex_normals(V, F)
    W = zone_weights(V, F, FL, N=N) if weights is None else weights
    zs = [spec.zone(z) for z in ZONES]
    f_far = np.array([(e.far_ratio or 0.0) for e in zs])
    M_far = np.array([max(float(e.p95_abs or 0.0), spec.far_mm) for e in zs])
    # the far points are part of the measured spread: the Gaussian core keeps what is left of the zone's variance
    sd_core = np.sqrt(np.maximum(np.array([e.sd for e in zs]) ** 2 - f_far * M_far**2, 0.0))
    sd = W @ sd_core
    b = W @ np.array([e.bias for e in zs])
    low = np.flatnonzero(V[:, 2] < z_max)
    cen = V[rng.choice(low, size=min(n_centres, len(low)), replace=False)]
    g = np.zeros(len(V))
    for c in cen:
        g += rng.standard_normal() * np.exp(-0.5 * np.sum((V - c) ** 2, axis=1) / spec.ell**2)
    g = g / max(float(np.sqrt(np.mean(g[low] ** 2))), 1e-12)
    white = spec.white * rng.standard_normal(len(V))
    far = np.zeros(len(V))
    if f_far.any():  # drawn after the Gaussian part, so that a file without far points gives the draws it always gave
        far = _far_patches(V, F, W, f_far, M_far, low, rng)
    return ErrorDraw(V, N, b, sd * g, white, far, float(rng.normal(0.0, spec.sd_FL)), float(rng.normal(0.0, spec.sd_FW)), float(FL), float(FW))


def _far_patches(V, F, W, f_far, M_far, low, rng) -> np.ndarray:
    """Far-point component: per zone a Poisson number of patches (radius ``FAR_RADIUS``) whose area adds up to the zone's far-point share, each at a vertex drawn by area and zone
    membership, with the error ±M_z (random sign, plateau and a 2 mm cosine edge); where patches overlap the larger magnitude counts."""
    tri = V[F]
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    area = np.zeros(len(V))
    for k in range(3):
        np.add.at(area, F[:, k], a / 3.0)
    area[V[:, 2] >= V[low, 2].max() + 1e-9] = 0.0
    inside = np.zeros(len(V), bool)
    inside[low] = True
    area = area * inside
    far = np.zeros(len(V))
    for k in range(W.shape[1]):
        if f_far[k] <= 0:
            continue
        w = area * W[:, k]
        A = float(w.sum())
        n = rng.poisson(f_far[k] * A / (np.pi * FAR_RADIUS**2)) if A > 0 else 0
        if n == 0:
            continue
        for c in rng.choice(len(V), size=n, p=w / A):
            d = np.linalg.norm(V - V[c], axis=1)
            prof = np.clip((FAR_RADIUS - d) / 2.0, 0.0, 1.0)
            prof = 0.5 - 0.5 * np.cos(np.pi * prof)
            val = rng.choice([-1.0, 1.0]) * M_far[k] * prof
            far = np.where(np.abs(val) > np.abs(far), val, far)
    return far


def match_nearest(V_obs: np.ndarray, F_obs: np.ndarray, V_true: np.ndarray, h: float = 1.0) -> np.ndarray:
    """Nearest-point correspondence: for every vertex of the true mesh the nearest point of the observed surface (a reconstruction and its scan share no vertices). The observed surface
    is sampled at spacing ≤ ``h`` (vertices, edge and face points), so a match is within h/2 of the true closest point."""
    P = resample_points(V_obs, F_obs, h)
    return P[cKDTree(P).query(V_true)[1]]


def zone_error_of(V_obs: np.ndarray, V_true: np.ndarray, F: np.ndarray, FL: float, F_obs: np.ndarray | None = None) -> dict:
    """Per-zone summary of the error  e = (V_obs − V_true)·n  of an observed surface against the true mesh (``F``): area-free mean, sd, P95 of |e| per zone (soft-membership weighted). With
    ``F_obs`` the observed mesh need not share vertices with the true one: each true vertex is matched to the nearest point of the observed surface (``match_nearest``) and only the part of the
    gap along the true normal counts; without it the two meshes have the same connectivity (the simulated error; used to check that ``draw_error`` produces the zone statistics put in)."""
    if F_obs is not None:
        V_obs = match_nearest(V_obs, F_obs, V_true)
    N = vertex_normals(V_true, F)
    e = np.einsum("ij,ij->i", V_obs - V_true, N)
    W = zone_weights(V_true, F, FL, N=N)
    ok = V_true[:, 2] < 110.0
    out = {}
    for k, z in enumerate(ZONES):
        w = W[ok, k]
        if w.sum() < 1e-6:
            continue
        m = float((w * e[ok]).sum() / w.sum())
        sd = float(np.sqrt((w * (e[ok] - m) ** 2).sum() / w.sum()))
        sel = w > 0.5
        out[z] = {"bias": m, "sd": sd, "p95_abs": float(np.quantile(np.abs(e[ok][sel]), 0.95)) if sel.sum() >= 20 else None, "weight_sum": float(w.sum())}
    return out
