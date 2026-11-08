"""One-piece lattice shoe designs built on the optimised last (signed-distance composition, same frame as ``build.py``).

The cavity is the optimised last, as everywhere in this package: nothing here may enter it (``finish`` subtracts it last).
All lengths in mm; x heel-back → toe, y left, z up, ball of the last at z ≈ 0.

Layout of the module
  * ``Frame``            grid + signed distance of the last + 2-D silhouette distance + the last's underside height map;
  * ``sole_envelope``    smooth outer shape of the midsole/outsole (plan outline, rocker, heel bevel, rounded edges, rim);
  * ``upper_envelope``   offset shell of the last, opened by a style topline;
  * lattice fields       gyroid sheet with graded thickness, Voronoi web, perforation patterns;
  * the three style directions A / B / C (see ``STYLES``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter, uniform_filter1d

from ..last_param import LastLattice
from .build import last_profiles
from .voxel import Grid, signed_distance_from_lattice, smoothstep


# --------------------------------------------------------------------------------------------------------------------
# small SDF helpers (negative inside)
# --------------------------------------------------------------------------------------------------------------------


def smin(a, b, k):
    """Smooth minimum (union) with blend width ``k`` mm."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - 0.25 * k * h * h


def smax(a, b, k):
    """Smooth maximum (intersection)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + 0.25 * k * h * h


# --------------------------------------------------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Frame:
    lat: LastLattice
    grid: Grid
    sdL: np.ndarray  # signed distance to the last (negative inside)
    d2: np.ndarray  # (nx, ny) signed distance of the last's plan silhouette, smoothed (negative inside)
    zb: np.ndarray  # (nx, ny) lowest z of the last in each column (nan outside the silhouette)
    prof: object  # Profiles of the last
    L: float
    z_ball: float = 0.0

    @property
    def X(self):
        return self.grid.X()

    @property
    def Y(self):
        return self.grid.Y()

    @property
    def Z(self):
        return self.grid.Z()


def make_frame(lat: LastLattice, h: float = 0.8, pad_xy: float = 16.0, z_below: float = 34.0, z_above: float = 6.0) -> Frame:
    S = lat.surface_grid(240, 360).reshape(-1, 3)
    lo = np.array([-pad_xy, S[:, 1].min() - pad_xy, -z_below])
    hi = np.array([lat.length + pad_xy, S[:, 1].max() + pad_xy, S[:, 2].max() + z_above])
    grid = Grid.from_bounds(lo, hi, h)
    sdL = signed_distance_from_lattice(lat, grid, band_out=14.0, band_in=3.0)
    inside = sdL < 0
    sil = inside.any(axis=2)
    d_in = ndimage.distance_transform_edt(sil, sampling=h)
    d_out = ndimage.distance_transform_edt(~sil, sampling=h)
    d2 = np.where(sil, -(d_in - 0.5 * h), d_out - 0.5 * h)
    d2 = gaussian_filter(d2, 2.0 / h).astype(np.float32)
    k0 = inside.argmax(axis=2)
    zb = np.where(sil, grid.z[k0], np.nan)
    return Frame(lat, grid, sdL, d2, zb, last_profiles(lat), float(lat.length))


# --------------------------------------------------------------------------------------------------------------------
# sole
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class SoleParams:
    stack_fore: float = 15.0  # last bottom at the ball → ground
    toe_spring: float = 9.0  # rise of the ground at the toe tip
    toe_spring_start: float = 0.74  # fraction of L
    heel_bevel: float = 6.0  # rise of the ground at the heel back
    heel_bevel_len: float = 26.0
    flare: tuple = (5.0, 3.5, 6.5, 5.0)  # plan offset beyond the last silhouette at heel / waist / ball / toe
    wall_h: tuple = (21.0, 15.0, 13.0, 10.0)  # sidewall height above the last's lowest line at heel / waist / ball / toe
    r_bottom: float = 7.0  # rounding of the ground edge (blend width)
    r_top: float = 3.0  # rounding of the rim


def _x_nodes(L):
    return np.array([-60.0, 0.10 * L, 0.45 * L, 0.72 * L, L, L + 60.0])


def sole_envelope(fr: Frame, sp: SoleParams) -> np.ndarray:
    g, L = fr.grid, fr.L
    x = g.x
    xn = _x_nodes(fr.L)
    flare = np.interp(x, xn, (sp.flare[0], sp.flare[0], sp.flare[1], sp.flare[2], sp.flare[3], sp.flare[3]))
    wall = np.interp(x, xn, (sp.wall_h[0], sp.wall_h[0], sp.wall_h[1], sp.wall_h[2], sp.wall_h[3], sp.wall_h[3]))
    z_low = uniform_filter1d(fr.prof.at("z_low", np.clip(x, 0, L)), max(int(6 / g.h), 1), mode="nearest")
    zr = z_low + wall  # rim line
    zg = -sp.stack_fore + sp.toe_spring * np.clip((x - sp.toe_spring_start * L) / (L + 8 - sp.toe_spring_start * L), 0, 1.6) ** 2
    zg = zg + sp.heel_bevel * np.clip((sp.heel_bevel_len - x) / sp.heel_bevel_len, 0, 2) ** 2
    d2 = fr.d2
    # underside of the last: fill under the interior of the foot (the arch), only the rim line near the outline
    w = smoothstep(-d2 / 7.0)
    zb = np.nan_to_num(fr.zb, nan=-1e3)
    ztop = zr[:, None] + w * np.maximum(zb - zr[:, None], 0.0)
    side = d2 - flare[:, None]
    slab = smax(smax(side[:, :, None], (zg[:, None, None] - fr.Z), sp.r_bottom), fr.Z - ztop[:, :, None].astype(np.float32), sp.r_top)
    return slab.astype(np.float32), dict(zr=zr, zg=zg, flare=flare, ztop=ztop)


# --------------------------------------------------------------------------------------------------------------------
# upper
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class UpperParams:
    t: float = 2.6  # shell thickness (offset of the outer face from the last)
    topline_x: tuple = (-10.0, 6.0, 22.0, 45.0, 75.0, 100.0, 125.0)  # side topline control points (x, z)
    topline_z: tuple = (70.0, 70.0, 63.0, 58.0, 54.0, 48.0, 40.0)
    collar_band: float = 1.6  # extra thickness of the rolled collar band along the topline
    collar_band_w: float = 7.0  # its height below the topline
    counter_extra: float = 1.2  # extra thickness of the heel counter
    counter_x: float = 0.27  # fraction of L
    counter_h: float = 34.0  # above the heel seat
    throat_x: float = 0.54  # fraction of L, front end of the opening at the centre line
    throat_curve: float = 0.16  # fraction of L the front edge moves back at the sides (U shape)
    r_edge: float = 2.0


def topline_cut(fr: Frame, up: UpperParams) -> np.ndarray:
    """SDF (negative inside) of the removed region above the topline: x < x_front(y) and z > z_cut(x)."""
    g = fr.grid
    L = fr.L
    zc = np.interp(g.x, up.topline_x, up.topline_z)
    zc = uniform_filter1d(zc, max(int(8 / g.h), 1), mode="nearest")
    # centre line of the last in plan: mid of the silhouette extent at every x
    prof = fr.prof
    yc = 0.5 * (prof.at("y_lo", g.x) + prof.at("y_hi", g.x))
    hw = 0.5 * (prof.at("y_hi", g.x) - prof.at("y_lo", g.x))
    xT = up.throat_x * L
    u = (g.y[None, :] - yc[:, None]) / np.maximum(hw[:, None], 1.0)
    # front edge position as a function of y: a parabola (U shape); expressed as a signed distance-ish value in x
    xf = xT - up.throat_curve * L * np.clip(np.abs(g.y[None, :] - float(np.median(yc))) / 30.0, 0, 1.6) ** 2
    plan = (g.x[:, None] - xf).astype(np.float32)  # < 0: inside the opening plan
    zside = (zc[:, None, None] - fr.Z)  # < 0 above the topline
    return smax(plan[:, :, None], zside, 3.0)


def side_topline(fr: Frame, up: UpperParams) -> np.ndarray:
    zc = np.interp(fr.grid.x, up.topline_x, up.topline_z)
    return uniform_filter1d(zc, max(int(8 / fr.grid.h), 1), mode="nearest")


def upper_envelope(fr: Frame, up: UpperParams, sole_sd: np.ndarray, k_fillet: float = 4.0):
    """Outer envelope of upper + sole: offset surface of the last blended into the sole slab, opened by the topline cut.
    Returns the SDF of the whole shoe body *including* the volume the foot occupies (the last is subtracted by ``finish``)."""
    g, L = fr.grid, fr.L
    zc = side_topline(fr, up)[:, None, None]
    z_h = float(fr.prof.at("z_low", np.array([0.1 * L]))[0])
    t = np.float32(up.t) + up.collar_band * smoothstep((fr.Z - (zc - up.collar_band_w)) / 4.0)
    t = t + up.counter_extra * smoothstep((up.counter_x * L - fr.X) / 12.0) * smoothstep(((z_h + up.counter_h) - fr.Z) / 8.0)
    outer = (fr.sdL - t).astype(np.float32)
    cut = topline_cut(fr, up)
    upper = smax(outer, -cut, 1.5)  # removed region has cut < 0 → keep where cut > 0
    return smin(upper, sole_sd, k_fillet)


def finish(fr: Frame, body: np.ndarray, gap: float = 0.0) -> np.ndarray:
    """Subtract the cavity (the last, optionally offset by ``gap``) — nothing of the shoe may enter the cavity."""
    return smax(body, -(fr.sdL - gap), 0.6)


# --------------------------------------------------------------------------------------------------------------------
# lattice fields
# --------------------------------------------------------------------------------------------------------------------


def gyroid_sd(fr: Frame, period: float, thickness, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """First-order distance to the gyroid sheet |g| = 0 minus half the sheet thickness (negative inside the sheet). ``thickness`` is a
    scalar or an array broadcastable to the grid (graded sheets)."""
    k = 2.0 * np.pi / period
    x, y, z = (fr.X - origin[0]) * k, (fr.Y - origin[1]) * k, (fr.Z - origin[2]) * k
    sx, cx, sy, cy, sz, cz = np.sin(x), np.cos(x), np.sin(y), np.cos(y), np.sin(z), np.cos(z)
    g = sx * cy + sy * cz + sz * cx
    gx, gy, gz = cx * cy - sz * sx, cy * cz - sx * sy, cz * cx - sy * sz
    gn = k * np.sqrt(gx * gx + gy * gy + gz * gz)
    return (np.abs(g) / np.maximum(gn, 0.25 * k) - 0.5 * np.asarray(thickness, np.float32)).astype(np.float32)


def poisson_points(P: np.ndarray, radius: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Greedy Poisson-disk selection among candidate points ``P`` with a per-point exclusion radius (grid hash)."""
    cell = float(radius.min())
    hashed: dict = {}
    keep = []
    for i in rng.permutation(len(P)):
        p, r = P[i], radius[i]
        c = np.floor(p / cell).astype(int)
        m = int(np.ceil(r / cell))
        ok = True
        for dx in range(-m, m + 1):
            for dy in range(-m, m + 1):
                for dz in range(-m, m + 1):
                    for j in hashed.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                        if np.sum((P[j] - p) ** 2) < r * r:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            keep.append(i)
            hashed.setdefault((c[0], c[1], c[2]), []).append(i)
    return P[np.array(keep)]


def surface_seeds(fr: Frame, level: np.ndarray, radius_fn, seed: int = 1, n_cand: int = 120000) -> np.ndarray:
    """Poisson-disk seeds on the zero level set of ``level`` (an SDF on the frame grid): irregular, density-graded points."""
    from .voxel import march

    V, _ = march(level, fr.grid, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    if len(V) > n_cand:
        V = V[rng.choice(len(V), n_cand, replace=False)]
    return poisson_points(V, radius_fn(V), rng)


def voronoi_web_sd(fr: Frame, seeds: np.ndarray, width, band: np.ndarray, reach: float = 8.0) -> np.ndarray:
    """Distance to the Voronoi bisectors of ``seeds`` minus half ``width`` (negative inside the walls), evaluated where ``band`` < reach."""
    from scipy.spatial import cKDTree

    out = np.full(fr.grid.shape, 1e3, np.float32)
    idx = np.nonzero(band < reach)
    g = fr.grid
    q = np.c_[g.origin[0] + g.h * idx[0], g.origin[1] + g.h * idx[1], g.origin[2] + g.h * idx[2]]
    d, j = cKDTree(seeds).query(q, k=2, workers=-1)
    s1, s2 = seeds[j[:, 0]], seeds[j[:, 1]]
    db = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2.0 * np.maximum(np.linalg.norm(s2 - s1, axis=1), 1e-6))
    w = np.asarray(width, np.float32)
    if w.ndim:
        w = np.broadcast_to(w, g.shape)[idx]
    out[idx] = (db - 0.5 * w).astype(np.float32)
    return out


def seed_holes_sd(fr: Frame, seeds: np.ndarray, radius, band: np.ndarray, reach: float = 6.0) -> np.ndarray:
    """Round holes of radius ``radius`` centred on ``seeds``: distance to the nearest seed minus the radius (negative inside a hole)."""
    from scipy.spatial import cKDTree

    out = np.full(fr.grid.shape, 1e3, np.float32)
    idx = np.nonzero(band < reach)
    g = fr.grid
    q = np.c_[g.origin[0] + g.h * idx[0], g.origin[1] + g.h * idx[1], g.origin[2] + g.h * idx[2]]
    d, j = cKDTree(seeds).query(q, workers=-1)
    r = np.asarray(radius, np.float32)
    if r.ndim:
        r = np.broadcast_to(r, g.shape)[idx]
    out[idx] = (d - r).astype(np.float32)
    return out


# --------------------------------------------------------------------------------------------------------------------
# style directions
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Ctx:
    fr: Frame
    E: np.ndarray  # shoe body incl. the cavity volume (neg inside)
    info: dict  # zr, zg, ... from sole_envelope
    up: UpperParams
    sp: SoleParams
    sole_t: np.ndarray | None = None  # (nx, ny, 1) gyroid sheet thickness of the sole from the footbed design (nan: the style's own)

    def __post_init__(self):
        fr = self.fr
        self.dO = -self.E  # depth below the outer surface
        self.zr = self.info["zr"][:, None, None].astype(np.float32)
        self.zg = self.info["zg"][:, None, None].astype(np.float32)
        self.zc = side_topline(fr, self.up)[:, None, None].astype(np.float32)
        self.cut = topline_cut(fr, self.up)  # < 0 inside the removed opening region
        self.z_h = float(fr.prof.at("z_low", np.array([0.1 * fr.L]))[0])
        self.sole_z = (fr.Z - (self.zr + 1.0)).astype(np.float32)  # < 0 in the sole zone


def _xprof(fr: Frame, fx, vals):
    return np.interp(fr.grid.x, np.asarray(fx) * fr.L, vals).astype(np.float32)[:, None, None]


def _sole_t(c: Ctx, fx, vals):
    """Sheet thickness of the sole lattice: the style's profile along x, replaced under the footbed by the designed one."""
    ts = _xprof(c.fr, fx, vals)
    return ts if c.sole_t is None else np.where(np.isfinite(c.sole_t), c.sole_t, ts)


def _bands(c: Ctx, foot_skin=1.6, out_skin=1.6, rim_w=3.0):
    """Skins shared by all styles: footbed/inner liner in the sole zone and the outsole base band."""
    fr = c.fr
    inner = np.maximum(np.maximum(c.E, fr.sdL - foot_skin), c.sole_z)
    base = np.maximum(np.maximum(c.E, c.dO - out_skin), fr.Z - (c.zg + rim_w))
    return inner, base


def style_gyro(c: Ctx, period=10.0, t_up=1.5, t_sole=(2.4, 2.0, 1.5, 1.4), collar_w=4.5, cap_x=0.87, counter=(0.17, 24.0), skin=1.7) -> np.ndarray:
    """A: one gyroid sheet network through upper and sole (adidas-Climacool-like open lattice), graded sheet thickness, solid collar,
    heel counter skin, toe cap skin, footbed liner and an outsole base band."""
    fr = c.fr
    ts = _sole_t(c, (0.0, 0.45, 0.72, 1.0), t_sole)
    thick = t_up + (ts - t_up) * smoothstep(-c.sole_z / 8.0)
    lat = np.maximum(c.E, gyroid_sd(fr, period, thick))
    inner, base = _bands(c, foot_skin=1.6)
    collar = np.maximum(c.E, c.cut - collar_w)
    cap = np.maximum(np.maximum(c.E, c.dO - skin), cap_x * fr.L - fr.X)
    cnt = np.maximum(np.maximum(c.E, c.dO - skin), np.maximum(fr.X - counter[0] * fr.L, fr.Z - (c.z_h + counter[1])))
    out = np.minimum(np.minimum(lat, inner), np.minimum(base, np.minimum(collar, np.minimum(cap, cnt))))
    return out


def _window(fr: Frame, c: Ctx, x0: float, x1: float, z_lo: float = 7.5, z_hi: float = 4.5, r: float = 4.5) -> np.ndarray:
    """Rounded rectangle window (x, z) through the sidewall, negative inside."""
    xc, a = 0.5 * (x0 + x1) * fr.L, 0.5 * (x1 - x0) * fr.L
    zlo, zhi = c.zg + z_lo, c.zr - z_hi
    zm, b = 0.5 * (zlo + zhi), 0.5 * (zhi - zlo)
    return smax(np.abs(fr.X - xc) - a, np.abs(fr.Z - zm) - b, r)


def _no_vent_zone(c: Ctx, collar_w=8.0, cap_x=0.87, counter=(0.26, 34.0)) -> np.ndarray:
    fr = c.fr
    return (c.cut < collar_w) | (fr.X > cap_x * fr.L) | ((fr.X < counter[0] * fr.L) & (fr.Z < c.z_h + counter[1]))


def _lug_cut(c: Ctx, lug) -> np.ndarray:
    """Region (negative inside) removed from the outsole skin: the grooves between transverse lugs, ``depth`` deep."""
    pitch, bar, depth = lug
    gap = 0.5 * bar - np.abs(np.mod(c.fr.X, pitch) - 0.5 * pitch)  # < 0 in the gaps between the lug bars
    return np.maximum(c.fr.Z - c.zg - depth, gap)


def style_skin(c: Ctx, period=10.5, skin=1.7, windows=((0.07, 0.36), (0.50, 0.90)), lug=(9.0, 6.0, 1.1), vent=(2.0, 3.0), seed=3) -> np.ndarray:
    """B: sneaker: thin skin upper with graded round vents (Poisson-spaced), solid heel counter / toe cap / collar, midsole = skin with
    side windows onto a gyroid core, footbed liner, lugged outsole."""
    fr = c.fr
    L = fr.L
    inner, base = _bands(c, foot_skin=1.6, out_skin=2.6)
    base = np.maximum(base, -_lug_cut(c, lug))
    # upper skin with vents
    up_zone = np.maximum(np.maximum(c.E, c.dO - skin), -(c.sole_z - 3.0))
    mid = (c.E + 0.5 * skin).astype(np.float32)  # zero level = mid-surface of the skin

    def r_ex(P):
        return np.interp(P[:, 0], [0, 0.35 * L, 0.7 * L, L], [4.6, 5.0, 6.0, 6.6])

    seeds = surface_seeds(fr, mid, r_ex, seed=seed)
    seeds = seeds[seeds[:, 2] > np.interp(seeds[:, 0], fr.grid.x, c.zr[:, 0, 0]) + 6.0]
    rh = _xprof(fr, (0.0, 0.35, 0.7, 1.0), (vent[0], vent[0], 0.5 * (vent[0] + vent[1]), vent[1]))
    holes = seed_holes_sd(fr, seeds, rh, np.abs(mid), reach=4.0)
    upper = np.where(_no_vent_zone(c), up_zone, np.maximum(up_zone, -holes))
    # midsole skin with windows over a gyroid core
    sole_skin = np.maximum(np.maximum(c.E, c.dO - 1.6), c.sole_z)
    for x0, x1 in windows:
        sole_skin = np.maximum(sole_skin, -_window(fr, c, x0, x1))
    ts = _sole_t(c, (0.0, 0.45, 0.72, 1.0), (2.2, 1.9, 1.5, 1.4))
    core = np.maximum(np.maximum(c.E, c.sole_z), gyroid_sd(fr, period, ts))
    out = np.minimum(np.minimum(upper, sole_skin), np.minimum(core, np.minimum(inner, base)))
    return np.maximum(out, -_lug_cut(c, lug))


def style_web(c: Ctx, period=10.5, cell=(7.5, 9.5, 11.0), wall=(2.8, 2.4, 2.2), seed=5, lug=(9.0, 6.0, 1.1)) -> np.ndarray:
    """C: Voronoi exoskeleton: density-graded Voronoi walls (surface-seeded, denser at the heel and toe) form the upper and the
    sidewall of the midsole, a gyroid core fills the sole, solid collar rim, footbed liner, lugged outsole."""
    fr = c.fr
    L = fr.L
    inner, base = _bands(c, foot_skin=1.6, out_skin=2.6)
    base = np.maximum(base, -_lug_cut(c, lug))
    depth = 2.2 + 1.4 * smoothstep((c.sole_z - 2.0) / 6.0)  # shell depth: 2.2 in the sole zone, 3.6 above it
    shell = np.maximum(c.E, c.dO - depth)
    mid = (c.E + 1.6).astype(np.float32)

    def r_ex(P):
        u = P[:, 0] / L
        return np.interp(u, [0.0, 0.2, 0.5, 0.85, 1.0], [cell[0], cell[0], cell[1], cell[2], cell[0]])

    seeds = surface_seeds(fr, mid, r_ex, seed=seed)
    wd = _xprof(fr, (0.0, 0.25, 0.6, 1.0), (wall[0], wall[0], wall[1], wall[2]))
    web = voronoi_web_sd(fr, seeds, wd, np.abs(c.E + 1.6), reach=3.0)
    skin_web = np.maximum(shell, web)
    collar = np.maximum(c.E, c.cut - 4.0)
    ts = _sole_t(c, (0.0, 0.45, 0.72, 1.0), (2.2, 1.9, 1.5, 1.4))
    core = np.maximum(np.maximum(c.E, c.sole_z + 2.0), gyroid_sd(fr, period, ts))
    out = np.minimum(np.minimum(skin_web, collar), np.minimum(core, np.minimum(inner, base)))
    return np.maximum(out, -_lug_cut(c, lug))
