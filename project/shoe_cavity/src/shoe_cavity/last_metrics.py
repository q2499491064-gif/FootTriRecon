"""Evaluation of last quantities directly on the section control-point lattice (no re-meshing).

Everything the grading, the FFD and the optimiser need from a last is computed here from a
:class:`~shoe_cavity.last_param.LastLattice`:

* ``LatticeGeometry``   fast section curves at arbitrary x (spline in τ through the stations, periodic
                        cubic B-spline in the section angle) — the same skin as ``LastLattice.to_mesh``;
* ``lattice_style``     style invariants (bottom profile, heel rise, toe spring, pitch, ball contact);
* ``FootPlanes``        the measuring planes of the foot (part-1 spec v2.2, ``foot_features``): taken from the foot
                        features, or the nominal ones when only FL is known;
* ``evaluate_last``     the quantities that are compared with the foot (``QUANTITY_NAMES``), measured **in the foot's
                        planes applied to the registered last**;
* ``ball_quantities``   the last's *own* ball width / girth (planes through its own widest points) — template
                        invariants of the grading steps only.

Foot ↔ last registration (``cfg.section_pairing``): ``"absolute"`` (default, spec 4.5 "same position") puts the foot's
pternion ``heel_clearance`` behind the last's heel point (the rear endpoint of the bottom, ``heel_point_x`` in front of the
lattice origin), so a foot plane at x_foot is the last plane at x_foot − frame_offset, frame_offset = heel_clearance −
heel_point_x (``AllowanceBands``; ``heel_point_x`` = 0 is the frame version 1 of earlier results) — local allowances last − foot are then at the same physical place. ``"fraction"`` (legacy)
scales the foot's x by L_last / FL (same fraction of the own length). The lateral axes coincide (y = 0). Oblique planes
(the GB instep girth) keep the foot's normal; their origin is the foot's floor point at the waist station moved onto the
last's bottom at that station (the foot's "ground" under the waist is the last bottom).

Girth floor rule: the foot's girth projects the plantar-contact points onto the floor (a taut tape bridges the arch; spec 6.2).
The last is a closed rigid body: its section is a closed ring, the only points that touch the ground are sole points, and
they are part of the ring, so the hull perimeter of the closed section *is* the taut tape around the last. The foot's
``floor_zone`` (a comparison option of part 1, default None) is therefore never applied to the last (part-1 spec v2.2, 14).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from .config import ShoeConfig
from .foot_measure import DEFAULT_PARAMS, MeasureParams
from .geometry import grid_to_mesh, plane_section
from .last_features import LastStyle, ball_section, style_from_profile
from .last_param import LastLattice, bspline_basis
from .sections import SectionMetrics, closed_plane_metrics, closed_section_metrics, largest_closed_loop

QUANTITY_NAMES = (
    "toe_allowance",
    "ball_width",
    "ball_girth",
    "instep_girth",
    "heel_width",
    "instep_height",
    "toe_thickness",
    "heel_protrusion",
    "ball_height",
)
BAND_NAMES = ("toe_allowance", "ball_width", "ball_girth", "instep_girth", "heel_width", "toe_thickness", "heel_protrusion")  # have an allowance band
HEIGHT_NAMES = ("instep_height", "toe_thickness", "heel_protrusion", "ball_height")  # last height − insole thickness
REQUIRED_PLANES = ("m1_station", "m5_station", "ball", "ig_gb", "50", "heel", "th")
FOOT_PLANES = ("ball", "ig_gb")  # depend on the foot's shape (measured points); the other five are vertical stations at fixed fractions of FL


@dataclass
class FootPlanes:
    """Measuring planes of a foot in the canonical foot frame (x from the pternion along the axis, medial = −y, floor z = 0):
    ``planes[name] = {"origin": [x, y, z], "normal": [nx, ny, nz]}`` for ``REQUIRED_PLANES`` (m1/m5 station planes, ball
    plane through the GB station points, GB instep plane, u = 0.50, 0.16 and 0.90 sections)."""

    FL: float
    planes: dict
    source: str = "measured"

    def origin(self, name: str) -> np.ndarray:
        return np.asarray(self.planes[name]["origin"], float)

    def normal(self, name: str) -> np.ndarray:
        n = np.asarray(self.planes[name]["normal"], float)
        return n / np.linalg.norm(n)

    @staticmethod
    def default(FL: float, FW: float | None = None, p: MeasureParams = DEFAULT_PARAMS) -> "FootPlanes":
        """Nominal planes from FL (and FW) only: vertical sections at the stations, the ball plane through nominal station
        points (medial 0.51 FW at 0.725 FL, lateral 0.49 FW at 0.635 FL) and the GB instep plane through the waist (0.41 FL)
        and the nominal tarsal point (0.553 FL at 0.2344 FL height, S1)."""
        FW = 0.375 * FL if FW is None else FW
        ex = [1.0, 0.0, 0.0]
        pl = {
            "m1_station": {"origin": [p.u_m1 * FL, 0.0, 0.0], "normal": ex},
            "m5_station": {"origin": [p.u_m5 * FL, 0.0, 0.0], "normal": ex},
            "50": {"origin": [p.u_instep * FL, 0.0, 0.0], "normal": ex},
            "heel": {"origin": [p.u_heel * FL, 0.0, 0.0], "normal": ex},
            "th": {"origin": [p.u_toe * FL, 0.0, 0.0], "normal": ex},
        }
        m1s = np.array([p.u_m1 * FL, -0.51 * FW])
        m5s = np.array([p.u_m5 * FL, 0.49 * FW])
        d = (m5s - m1s) / np.linalg.norm(m5s - m1s)
        pl["ball"] = {"origin": [m1s[0], m1s[1], 0.0], "normal": [-d[1], d[0], 0.0]}
        dx, dz = (p.u_tarsal - p.u_waist) * FL, 0.2344 * FL
        n = np.cross([0.0, 1.0, 0.0], [dx, 0.0, dz])
        pl["ig_gb"] = {"origin": [p.u_waist * FL, 0.0, 0.0], "normal": (n / np.linalg.norm(n)).tolist()}
        return FootPlanes(float(FL), pl, "default (nominal landmarks from FL)")

    @staticmethod
    def from_planes(FL: float, planes: dict, FW: float | None = None, require: tuple = FOOT_PLANES) -> "FootPlanes":
        """Measured planes. The vertical station planes (m1 / m5 / 50 / heel / th) that are missing are completed from FL, which is
        exact (they sit at fixed fractions of FL along the axis); the planes in ``require`` depend on the foot's shape, have no
        nominal stand-in and raise ``ValueError`` when missing (the ball plane, and the instep plane when the instep girth is used)."""
        gone = [n for n in require if n not in planes]
        if gone:
            raise ValueError(f"measuring plane(s) {', '.join(gone)} missing: they depend on the foot's shape and have no nominal stand-in")
        miss = [n for n in REQUIRED_PLANES if n not in planes]
        if not miss:
            return FootPlanes(float(FL), {k: planes[k] for k in planes}, "measured")
        base = FootPlanes.default(FL, FW)
        merged = {**base.planes, **{k: v for k, v in planes.items() if k in REQUIRED_PLANES}}
        return FootPlanes(float(FL), merged, "measured, vertical station planes from FL for " + ", ".join(miss))

    def to_dict(self) -> dict:
        return {"FL": self.FL, "source": self.source, "planes": self.planes}


def register_plane(origin, normal, FL: float, L_last: float, cfg: ShoeConfig):
    """Foot plane → last frame (see the module docstring); returns (origin, unit normal)."""
    o = np.array(origin, float)
    if cfg.section_pairing == "fraction":
        o[0] = o[0] * L_last / FL
    else:
        o[0] = o[0] - cfg.bands.frame_offset
    n = np.asarray(normal, float)
    return o, n / np.linalg.norm(n)


class LatticeGeometry:
    """Section curves of a lattice at arbitrary positions x (cached splines)."""

    def __init__(self, lat: LastLattice, n_t: int = 480):
        self.lat = lat
        S, M, _ = lat.P.shape
        self._spl = CubicSpline(lat.tau, lat.P.reshape(S, -1), bc_type="natural")
        # x is identical for all control points of a station (the FFD never moves x) → one spline
        self._xspl = CubicSpline(lat.tau, lat.P[:, 0, 0], bc_type="natural")
        self._tg = np.linspace(0.0, 1.0, 2001)
        self._xg = self._xspl(self._tg)
        if np.any(np.diff(self._xg) <= 0):
            raise ValueError("station positions x(τ) are not monotone")
        self.B = bspline_basis(np.linspace(0.0, M, n_t, endpoint=False), M)
        self.n_t = n_t

    def tau_of_x(self, xs) -> np.ndarray:
        xs = np.clip(np.atleast_1d(np.asarray(xs, float)), self._xg[0] + 1e-6, self._xg[-1] - 1e-6)
        tau = np.interp(xs, self._xg, self._tg)
        for _ in range(2):  # Newton polish on the exact spline
            tau = np.clip(tau - (self._xspl(tau) - xs) / self._xspl(tau, 1), 0.0, 1.0)
        return tau

    def curves(self, xs) -> np.ndarray:
        """(len(xs), n_t, 3): the section curves at x = xs (all points have that x)."""
        tau = self.tau_of_x(xs)
        S, M, _ = self.lat.P.shape
        Q = self._spl(tau).reshape(len(tau), M, 3)
        return np.einsum("tm,rmk->rtk", self.B, Q)

    def section(self, x: float) -> np.ndarray:
        """(n_t, 2) (y, z) points of the section at x."""
        return self.curves([x])[0, :, 1:]


def section_metrics_at(geom: LatticeGeometry, x: float) -> SectionMetrics:
    return closed_section_metrics(geom.section(x), float(x))


def profile(geom: LatticeGeometry, fr: np.ndarray):
    """Bottom z, bottom-patch y (z ≤ z_min + 3 mm) and width of the sections at fractions ``fr`` of L."""
    C = geom.curves(fr * geom.lat.length)
    y, z = C[:, :, 1], C[:, :, 2]
    zb = z.min(axis=1)
    patch = z <= (zb + 3.0)[:, None]
    ym = (y * patch).sum(axis=1) / patch.sum(axis=1)
    wd = y.max(axis=1) - y.min(axis=1)
    return zb, ym, wd


def station_refs(lat: LastLattice, geom: LatticeGeometry | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-station bottom z_b and bottom-patch midline y_m, from the station curves of the lattice itself."""
    geom = geom or LatticeGeometry(lat)
    C = np.einsum("tm,smk->stk", geom.B, lat.P)
    y, z = C[:, :, 1], C[:, :, 2]
    zb = z.min(axis=1)
    patch = z <= (zb + 3.0)[:, None]
    ym = (y * patch).sum(axis=1) / patch.sum(axis=1)
    return zb, ym


def lattice_style(lat: LastLattice, n: int = 99, geom: LatticeGeometry | None = None) -> LastStyle:
    """Same definition as ``last_features.last_style`` but evaluated on the lattice."""
    geom = geom or LatticeGeometry(lat)
    fr = np.linspace(0.01, 0.99, n)
    zb, ym, wd = profile(geom, fr)
    apex = lat.P[-1, 0]
    return style_from_profile(fr, zb, ym, wd, lat.length, (float(apex[1]), float(apex[2])))


def ball_contact_x(style: LastStyle, tol: float = 0.5, window: tuple[float, float] = (0.55, 0.85)) -> float:
    """Centre (x, mm) of the ball contact patch: centroid of the bottom profile where
    z_bottom ≤ z_ball + tol within ``window`` (fractions of L). Robust against flat contact plateaus."""
    fr = style.x / style.length
    sel = (fr >= window[0]) & (fr <= window[1]) & (style.z_bottom <= style.z_ball + tol)
    return float(style.x[sel].mean())


def style_vector(style: LastStyle) -> dict:
    """The invariants that grading/FFD must keep (heel rise, toe spring, pitch, ball contact)."""
    return {
        "heel_rise": style.heel_rise,
        "toe_spring": style.toe_spring,
        "pitch_deg": style.pitch_deg,
        "ball_contact_x": ball_contact_x(style),
    }


def _extreme_point(geom: LatticeGeometry, x_lo: float, x_hi: float, sign: float, z_max: float, n_rows: int = 161):
    """Continuous lateral-most (sign = +1) or medial-most (sign = −1) point of the skin for x ∈ [x_lo, x_hi],
    z ≤ z_max: per-row maxima over the section angle and then over x, each refined by a parabola through
    the three samples around the maximum (the plain vertex maximum jumps by a grid step on flat plateaus)."""
    xs = np.linspace(x_lo, x_hi, n_rows)
    C = geom.curves(xs)
    n_t = C.shape[1]
    y = np.where(C[:, :, 2] <= z_max, sign * C[:, :, 1], -np.inf)
    rows = np.arange(n_rows)
    k = y.argmax(axis=1)
    ym, y0, yp = y[rows, (k - 1) % n_t], y[rows, k], y[rows, (k + 1) % n_t]
    with np.errstate(invalid="ignore"):  # −inf − (−inf) at masked neighbours; those rows are excluded by `ok`
        ok = np.isfinite(ym) & np.isfinite(yp) & (ym - 2 * y0 + yp < 0)
        den = np.where(ok, ym - 2 * y0 + yp, -1.0)
        off = np.where(ok, np.clip(0.5 * (ym - yp) / den, -1, 1), 0.0)  # peak offset in index units
        ypk = np.where(ok, y0 - 0.25 * (ym - yp) * off, y0)
    r = int(ypk.argmax())
    xr, dr = float(xs[r]), 0.0
    if 0 < r < n_rows - 1 and np.isfinite(ypk[r - 1]) and np.isfinite(ypk[r + 1]) and ypk[r - 1] - 2 * ypk[r] + ypk[r + 1] < 0:
        dr = float(np.clip(0.5 * (ypk[r - 1] - ypk[r + 1]) / (ypk[r - 1] - 2 * ypk[r] + ypk[r + 1]), -1, 1))
        yst = ypk[r] - 0.25 * (ypk[r - 1] - ypk[r + 1]) * dr
    else:
        yst = ypk[r]
    dx = xs[1] - xs[0]

    def z_at(rr: int) -> float:  # z of the refined peak of row rr (linear along the section angle)
        kr = int(k[rr])
        zs = [C[rr, (kr - 1) % n_t, 2], C[rr, kr, 2], C[rr, (kr + 1) % n_t, 2]]
        return float(np.interp(off[rr], [-1, 0, 1], zs))

    z0 = z_at(r)
    if dr != 0.0:
        z0 = float(np.interp(dr, [-1, 0, 1], [z_at(r - 1), z0, z_at(r + 1)]))
    return np.array([xr + dr * dx, sign * yst, z0])


def ball_quantities(lat: LastLattice, geom: LatticeGeometry | None = None, n_tau: int = 160, n_t: int = 240) -> dict:
    """Ball width / girth / height of the lattice skin (plane through the widest points).

    Same definition as ``last_features.ball_line`` (lateral-most point u ∈ [0.52, 0.76], medial-most
    u ∈ [0.60, 0.82], both within z ≤ 0.12 L of the lowest point) but with continuous extremes so that
    the quantities vary smoothly with the control points.
    """
    geom = geom or LatticeGeometry(lat)
    L = lat.length
    zref = float(geom.curves(np.linspace(0.5 * L, 0.9 * L, 81))[:, :, 2].min())
    zmax = zref + 0.12 * L
    P5 = _extreme_point(geom, 0.52 * L, 0.76 * L, +1.0, zmax)
    P1 = _extreme_point(geom, 0.60 * L, 0.82 * L, -1.0, zmax)
    V, F = grid_to_mesh(lat.surface_grid(n_tau, n_t))
    bl = ball_section(V, F, P1, P5)
    s = bl["section"]
    return {"ball_width": bl["width"], "ball_girth": s.girth, "ball_height": s.height, "M1": P1, "M5": P5}


def paired_x(u: float, FL: float, L_last: float, cfg: ShoeConfig) -> float:
    """Position on the last (mm from the heel point) that pairs with the foot section at u·FL."""
    if cfg.section_pairing == "fraction":
        return u * L_last
    return u * FL - cfg.bands.frame_offset


# --------------------------------------------------------------------------------------
# measurement in the foot's planes
# --------------------------------------------------------------------------------------


def width_in_height_band(yz: np.ndarray, z_lo: float, z_hi: float) -> float:
    """y extent of the closed section polyline ``yz`` (k, 2) restricted to the heights z_lo ≤ z ≤ z_hi (the part of every
    segment inside the band is clipped exactly, so the value is continuous in the control points)."""
    a, b = yz, np.roll(yz, -1, axis=0)
    dz = b[:, 1] - a[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (z_lo - a[:, 1]) / dz, (z_hi - a[:, 1]) / dz
    flat = np.abs(dz) < 1e-12
    t_lo = np.where(flat, 0.0, np.maximum(0.0, np.minimum(t1, t2)))
    t_hi = np.where(flat, 1.0, np.minimum(1.0, np.maximum(t1, t2)))
    ok = (t_lo <= t_hi) & (~flat | ((a[:, 1] >= z_lo) & (a[:, 1] <= z_hi)))
    if not ok.any():
        return float("nan")
    ya = a[ok, 0] + t_lo[ok] * (b[ok, 0] - a[ok, 0])
    yb = a[ok, 0] + t_hi[ok] * (b[ok, 0] - a[ok, 0])
    return float(max(ya.max(), yb.max()) - min(ya.min(), yb.min()))


def rear_contour(geom: LatticeGeometry, z_floor: float, z_top: float, dz: float = 0.25, x_hi: float | None = None, dx: float = 0.25):
    """Rear contour of the last: for heights z = z_floor + (0.5 + k) dz up to ``z_top`` the rearmost x of the skin (+inf where the
    skin has no point at that height). The height range of the section at x is [z_min(x), z_max(x)] (the section is a closed
    curve), so b(z) = first x whose range contains z, with the crossing interpolated linearly between the two x samples."""
    x_hi = 0.22 * geom.lat.length if x_hi is None else x_hi
    xs = np.arange(0.0, x_hi + dx, dx)
    C = geom.curves(xs)
    zmin, zmax = C[:, :, 2].min(axis=1), C[:, :, 2].max(axis=1)
    zg = z_floor + (np.arange(int((z_top - z_floor) / dz)) + 0.5) * dz
    f = np.minimum(zg[None, :] - zmin[:, None], zmax[:, None] - zg[None, :])  # ≥ 0 inside the range
    inside = f >= 0.0
    first = inside.argmax(axis=0)
    cols = np.arange(len(zg))
    f1 = f[first, cols]
    f0 = f[np.maximum(first - 1, 0), cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(first > 0, -f0 / (f1 - f0), 1.0)
    xb = xs[np.maximum(first - 1, 0)] + t * (xs[first] - xs[np.maximum(first - 1, 0)])
    xb = np.where(first > 0, xb, xs[0])
    return zg, np.where(inside.any(axis=0), xb, np.inf)


def heel_point_height(geom: LatticeGeometry, z_floor: float, FL: float, p: MeasureParams = DEFAULT_PARAMS, dz: float = 0.25):
    """Heel point height of the last by the foot's rule (spec 2.2/2.8), above ``z_floor`` (the heel seat): rear contour
    b(z), smoothed over 3 mm, heel prominence = heights below the first sustained forward rise (≥ ``heel_rise`` for
    ``heel_persist`` mm) of b above its running minimum, HPH = middle of the heights where b ≤ b_min + ``hph_band``. The
    foot rule works on 1 mm bins; here the same rule is applied to the continuous contour (threshold crossings interpolated)
    so that the value is smooth in the control points. Returns (HPH above z_floor, band_open)."""
    zg, b = rear_contour(geom, z_floor, z_floor + p.heel_zmax_frac * FL, dz)
    valid = np.isfinite(b)
    k = max(int(round(p.bin_mm * 3 / dz)), 1)
    # moving average over the finite samples only
    bb = np.where(valid, b, 0.0)
    cs, cc = np.r_[0.0, np.cumsum(bb)], np.r_[0, np.cumsum(valid)]
    idx = np.arange(len(b))
    lo, hi = np.clip(idx - k // 2, 0, len(b)), np.clip(idx + k // 2 + 1, 0, len(b))
    sm = np.where(valid, (cs[hi] - cs[lo]) / np.maximum(cc[hi] - cc[lo], 1), np.inf)
    run, stop, streak = np.inf, None, 0
    need = int(round(p.heel_persist * p.bin_mm / dz))
    for i in np.flatnonzero(valid):
        if sm[i] - run >= p.heel_rise:
            streak += 1
            if streak >= need:
                stop = int(i)
                break
        else:
            streak = 0
            run = min(run, sm[i])
    lim = len(sm) - 1 if stop is None else stop
    ks = np.flatnonzero(valid[: lim + 1])
    if len(ks) == 0:
        return float("nan"), True
    k0 = int(ks[np.argmin(sm[ks])])
    thr = sm[k0] + p.hph_band
    i_lo = k0
    while i_lo - 1 >= 0 and valid[i_lo - 1] and sm[i_lo - 1] <= thr:
        i_lo -= 1
    i_hi = k0
    while i_hi + 1 < len(sm) and valid[i_hi + 1] and sm[i_hi + 1] <= thr:
        i_hi += 1
    open_top = i_hi + 1 >= len(sm) or not valid[i_hi + 1]
    z_lo, z_hi = zg[i_lo], zg[i_hi]
    if i_lo > 0 and valid[i_lo - 1]:
        z_lo = zg[i_lo - 1] + dz * (thr - sm[i_lo - 1]) / (sm[i_lo] - sm[i_lo - 1])
    if not open_top:
        z_hi = zg[i_hi] + dz * (thr - sm[i_hi]) / (sm[i_hi + 1] - sm[i_hi])
    return float(0.5 * (z_lo + z_hi) - z_floor), bool(open_top)


class _Skin:
    """Triangle mesh of a lattice skin (cached for the oblique sections of one evaluation)."""

    def __init__(self, lat: LastLattice, n_tau: int = 160, n_t: int = 240):
        self.V, self.F = grid_to_mesh(lat.surface_grid(n_tau, n_t))

    def section(self, origin, normal) -> SectionMetrics:
        loops = plane_section(self.V, self.F, origin, normal)
        pts = largest_closed_loop(loops, origin, normal)
        if pts is None:
            raise ValueError("the measuring plane does not cut the last in a closed section")
        return closed_plane_metrics(pts, origin, normal, float(np.asarray(origin)[0]))


def ball_quantities_at(lat: LastLattice, foot: "FootPlanes | float", cfg: ShoeConfig, geom: LatticeGeometry | None = None, skin: _Skin | None = None) -> dict:
    """Ball width / girth / height of the last in the foot's GB station planes: ``ball_width`` = y extent between the lateral
    extreme of the section at the fifth and the medial extreme of the section at the first metatarsophalangeal station
    (the foot's BW), ``ball_girth`` / ``ball_height`` = girth / height of the section in the ball plane through the foot's
    station points."""
    fp = foot if isinstance(foot, FootPlanes) else FootPlanes.default(float(foot))
    geom = geom or LatticeGeometry(lat)
    L = lat.length
    xs = {n: register_plane(fp.origin(n), fp.normal(n), fp.FL, L, cfg)[0][0] for n in ("m1_station", "m5_station")}
    bw = float(geom.section(xs["m5_station"])[:, 0].max() - geom.section(xs["m1_station"])[:, 0].min())
    o, n = register_plane(fp.origin("ball"), fp.normal("ball"), fp.FL, L, cfg)
    sec = (skin or _Skin(lat)).section(o, n)
    return {"ball_width": bw, "ball_girth": sec.girth, "ball_height": sec.height}


# which evaluate_last outputs each measuring block produces (``only`` skips the blocks that no wanted output needs)
_BLOCKS = {
    "ball": ("ball_width", "ball_girth", "ball_height"),
    "s50": ("instep_height", "instep_girth_50"),
    "heel": ("heel_width",),
    "th": ("toe_thickness",),
    "ig": ("instep_girth",),
    "hph": ("heel_protrusion", "heel_band_open"),
}


def evaluate_last(
    lat: LastLattice, foot: "FootPlanes | float", cfg: ShoeConfig, geom: LatticeGeometry | None = None, only=None
) -> dict:
    """Quantities of the last that the allowance bands refer to (all in mm), each measured in the foot's plane
    (``FootPlanes``; a float is taken as FL and gives the nominal planes) applied to the registered last::

        toe_allowance    L_last − FL + frame_offset       (independent of the design variables; the room in front of the longest toe)
        toe_allowance_legacy  L_last − FL + heel_clearance  (frame version 1: the lattice origin as the heel point; diagnostic, transition only)
        ball_width       y extent between the fifth-station lateral and the first-station medial extreme (foot BW)
        ball_girth       girth in the ball plane (foot BG)
        instep_girth     girth in the GB instep plane through the waist and the tarsal station (foot IG_GB)
        heel_width       width of the u = 0.16 section for 1 mm ≤ height above the section bottom ≤ 25 mm (foot HW)
        instep_height    height of the u = 0.50 section − insole thickness                                  (foot IH)
        toe_thickness    height of the u = 0.90 section − insole thickness                                  (foot TH)
        ball_height      height of the ball section − insole thickness                                      (foot BH)
        heel_protrusion  heel point height above the heel seat (lowest sole point for x ∈ [3, 22] % L) by the foot's
                         2 mm-band rule − insole thickness                                                  (foot HPH)

    plus the diagnostics ``instep_girth_50`` (girth of the vertical u = 0.50 section, the hand-measure proxy IG) and
    ``heel_band_open``. Heights of the last include the inner structure of the shoe, hence ``cfg.insole_thickness`` is
    subtracted. Section heights are measured above the section's own bottom (a last has toe spring and heel pitch).

    ``only`` (names of the outputs wanted; default all) skips the measuring blocks no wanted output needs; the outputs of a
    skipped block are NaN. The finite-difference Jacobian uses it to leave out the report-only quantities.
    """
    fp = foot if isinstance(foot, FootPlanes) else FootPlanes.default(float(foot))
    geom = geom or LatticeGeometry(lat)
    L, FL, ins = lat.length, fp.FL, cfg.insole_thickness
    p = DEFAULT_PARAMS
    reg = lambda name: register_plane(fp.origin(name), fp.normal(name), FL, L, cfg)  # noqa: E731
    skin = _Skin(lat)
    need = {k: only is None or any(n in only for n in v) for k, v in _BLOCKS.items()}
    q = {
        "toe_allowance": L - FL + cfg.bands.frame_offset,
        "toe_allowance_legacy": L - FL + cfg.bands.heel_clearance,
        "ball_width": np.nan, "ball_girth": np.nan, "instep_girth": np.nan, "heel_width": np.nan, "instep_height": np.nan,
        "toe_thickness": np.nan, "ball_height": np.nan, "heel_protrusion": np.nan, "instep_girth_50": np.nan, "heel_band_open": np.nan,
    }
    if need["ball"]:
        b = ball_quantities_at(lat, fp, cfg, geom, skin)
        q.update(ball_width=b["ball_width"], ball_girth=b["ball_girth"], ball_height=b["ball_height"] - ins)
    if need["s50"]:
        s50 = section_metrics_at(geom, reg("50")[0][0])
        q.update(instep_height=s50.z_max - s50.z_min - ins, instep_girth_50=s50.girth)
    if need["heel"]:
        sH = geom.section(reg("heel")[0][0])
        q["heel_width"] = width_in_height_band(sH, float(sH[:, 1].min()) + p.width_zmin, float(sH[:, 1].min()) + p.hw_zmax)
    if need["th"]:
        sT = section_metrics_at(geom, reg("th")[0][0])
        q["toe_thickness"] = sT.z_max - sT.z_min - ins
    if need["ig"]:
        o_ig, n_ig = reg("ig_gb")
        o_ig[2] = float(geom.section(o_ig[0])[:, 1].min())  # the foot's floor under the waist is the last bottom there
        q["instep_girth"] = skin.section(o_ig, n_ig).girth
    if need["hph"]:
        zb, _, _ = profile(geom, np.linspace(0.03, 0.22, 9))
        hph, hph_open = heel_point_height(geom, float(zb.min()), FL, p)
        q.update(heel_protrusion=hph - ins, heel_band_open=float(hph_open))
    return q


@dataclass
class FootTargets:
    """Foot-side values the last is compared with (from ``foot_measure.json`` or the foot features) and the foot's measuring
    planes. FL, FW, BG, IG, HW are the required measures of the file contract; BW (basic width, preferred over FW for the width
    band), IG_GB (the GB instep girth, the only instep girth that is compared with the last) and the height measures are
    optional: a band whose foot value is missing is skipped."""

    FL: float
    FW: float
    BG: float
    IG: float
    HW: float
    IH: float | None = None
    TH: float | None = None  # height of the u = 0.90 section
    BH: float | None = None  # ball-section height
    HPH: float | None = None  # heel point height
    BW: float | None = None  # basic width (distance across the axis of the GB station points)
    IG_GB: float | None = None  # GB instep girth
    planes: FootPlanes | None = None  # the foot's measuring planes (None: hand-built targets, e.g. the template last → nominal planes from FL, FW)

    @staticmethod
    def from_measure(m: dict) -> "FootTargets":
        if not m.get("planes"):
            raise ValueError("the measure has no 'planes': a foot from a file needs its measuring planes (hand-built FootTargets use the nominal ones)")
        planes = FootPlanes.from_planes(m["FL"], m["planes"], m.get("FW"), require=("ball", "ig_gb") if m.get("IG_GB") is not None else ("ball",))
        return FootTargets(
            FL=m["FL"], FW=m["FW"], BG=m["BG"], IG=m["IG"], HW=m["HW"], IH=m.get("IH"), TH=m.get("TH"), BH=m.get("BH"), HPH=m.get("HPH"),
            BW=m.get("BW"), IG_GB=m.get("IG_GB"), planes=planes,
        )

    @staticmethod
    def from_features(f) -> "FootTargets":
        """From ``foot_features.FootFeatures`` (key measures, height measures and planes)."""
        return FootTargets(
            FL=f.FL, FW=f.FW, BG=f.BG, IG=f.IG, HW=f.HW, IH=f.IH, TH=_opt(f.TH), BH=_opt(f.BH), HPH=_opt(f.HPH), BW=_opt(f.BW), IG_GB=_opt(f.IG_GB),
            planes=FootPlanes.from_planes(f.FL, f.planes, f.FW, require=("ball", "ig_gb") if _opt(f.IG_GB) is not None else ("ball",)) if f.planes else None,
        )

    def foot_planes(self) -> FootPlanes:
        return self.planes or FootPlanes.default(self.FL, self.FW)

    def has(self, name: str) -> bool:
        return self._values()[name] is not None

    def _values(self) -> dict:
        return {
            "toe_allowance": self.FL,
            "ball_width": self.BW if self.BW is not None else self.FW,
            "ball_girth": self.BG,
            "instep_girth": self.IG_GB,
            "heel_width": self.HW,
            "instep_height": self.IH,
            "toe_thickness": self.TH,
            "heel_protrusion": self.HPH,
            "ball_height": self.BH,
        }

    def foot_value(self, name: str) -> float:
        v = self._values()[name]
        if v is None:
            raise ValueError(f"foot value for {name!r} is not available (optional measure missing)")
        return v

    def foot_key(self, name: str) -> str:
        """Name of the contract quantity (uncertainty model / posterior) that the foot value of ``name`` is."""
        return {
            "toe_allowance": "FL",
            "ball_width": "BW" if self.BW is not None else "FW",
            "ball_girth": "BG",
            "instep_girth": "IG_GB",
            "heel_width": "HW",
            "instep_height": "IH",
            "toe_thickness": "TH",
            "heel_protrusion": "HPH",
            "ball_height": "BH",
        }[name]


def _opt(v) -> float | None:
    return float(v) if v is not None and np.isfinite(v) else None


def allowances(last_q: dict, foot: FootTargets, cfg: ShoeConfig) -> dict:
    """``last − foot`` per banded quantity (``BAND_NAMES``), with band limits and compliance (mm). Quantities whose foot
    measure is missing are skipped; a band without upper limit (``hi is None``) only has a tight side; a quantity without a
    band (the toe thickness by default) is listed with ``lo = hi = None``. The instep height and the ball-section height are
    not listed."""
    out = {}
    for name in BAND_NAMES:
        if not foot.has(name):
            continue
        a = last_q[name] if name == "toe_allowance" else last_q[name] - foot.foot_value(name)
        bname = name if name != "toe_allowance" else "toe"
        if not cfg.bands.active(bname):  # reported without a band (toe thickness by default)
            out[name] = {"allowance": float(a), "lo": None, "hi": None, "centre": None, "inside": None}
            continue
        band = cfg.bands.band(bname)
        out[name] = {
            "allowance": float(a),
            "lo": band.lo,
            "hi": band.hi,
            "centre": band.centre,
            "inside": bool(a >= band.lo and (band.hi is None or a <= band.hi)),
        }
    return out
