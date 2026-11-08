"""Sock-like whole-shoe lattice in the style of the one-piece photopolymer sample shoe (Suzhou Boli / PollyFab, 2026): one
continuous elastomer part, a perforated Voronoi skin over the foot, an open-cell Voronoi strut foam in a rounded midsole, a solid
collar band with a heel pull tab, a footbed skin and a treaded outsole skin.

Separation of concerns (cavity ↔ body): the cavity is the designed last (``Frame.sdL``, optionally with the footbed of
``footbed_geom.raise_cavity_floor`` as its floor) and is subtracted last by ``lattice_shoe.finish``; nothing here changes it, so a
new body style never re-runs the cavity design. Everything below only decides material *outside* the last.

Fields are signed distances on the frame grid (negative inside, mm). Voronoi features are evaluated only in thin bands
(the ``skin < 0.6`` / ``region < 0.6`` voxels) to keep memory and time bounded.

  * ``SockParams``       all style numbers (cell sizes, wall / strut widths, collar, tab, sole shape)
  * ``sock_seeds``       Lloyd-relaxed seeds: on the mid-surface of the upper skin and of the liner, in the volume of the sole foam,
                         and the near-surface sole seeds projected onto the side skin
  * ``skin_web``         perforated skin (Voronoi walls with rounded hole corners)
  * ``strut_foam``       open-cell Voronoi strut foam
  * ``style_sock``       composition → SDF of the shoe body (cavity not yet subtracted)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .lattice_shoe import Ctx, Frame, SoleParams, UpperParams, poisson_points, smax
from .voxel import smoothstep


@dataclass
class SockParams:
    # upper skin: perforated Voronoi web on the offset shell of the last
    t_upper: float = 2.6  # shell thickness (mm)
    cell_upper: tuple = ((0.0, 5.2), (0.15, 5.6), (0.5, 6.4), (0.8, 5.8), (1.0, 4.8))  # (x/L, Poisson radius mm): smaller at heel and toe
    web_upper: float = 1.7  # wall width of the web between holes (mm)
    fillet: float = 0.8  # soft-minimum blend of the wall distances (mm): rounds the hole corners
    # collar and heel tab
    collar_w: float = 7.0  # width of the solid band below the topline (mm)
    collar_extra: float = 0.6  # extra thickness of the band (rolled edge)
    tab_h: float = 20.0  # heel pull tab: height above the topline at the back (mm)
    tab_w: float = 30.0  # its width at the base (mm)
    tab_lean: float = 7.0  # backward lean at the top (mm)
    # sole: open-cell Voronoi foam behind a perforated side skin
    cell_sole: tuple = ((0.0, 9.0), (0.45, 9.5), (0.75, 8.5), (1.0, 7.5))  # Poisson radius of the volume seeds (mm)
    strut_r: tuple = ((0.0, 1.25), (0.45, 1.15), (0.75, 1.1), (1.0, 1.0))  # strut radius (mm) where no footbed design is given
    t_side: float = 1.8  # side skin of the midsole
    web_side: float = 1.8  # face walls of the side skin
    t_bed: float = 1.8  # footbed skin under the foot
    bed_hole: float = 1.3  # radius of the footbed vent / drain holes (mm)
    t_out: float = 2.4  # outsole skin
    tread_depth: float = 0.9  # depth of the Voronoi tread grooves in the outsole
    tread_w: float = 1.4  # their width
    seed: int = 7


SOCK_SOLE = SoleParams(stack_fore=20.0, toe_spring=13.0, toe_spring_start=0.72, heel_bevel=9.0, heel_bevel_len=34.0,
                       flare=(7.0, 4.0, 7.5, 5.5), wall_h=(20.0, 15.0, 13.0, 11.0), r_bottom=14.0, r_top=8.0)
SOCK_UPPER = UpperParams(t=2.6, topline_x=(-10.0, 6.0, 24.0, 48.0, 78.0, 104.0, 128.0), topline_z=(68.0, 67.0, 60.0, 53.0, 48.0, 44.0, 40.0),
                         collar_band=0.0, counter_extra=0.0, throat_x=0.55, throat_curve=0.15)


def _prof(u: np.ndarray, knots) -> np.ndarray:
    k = np.asarray(knots, float)
    return np.interp(u, k[:, 0], k[:, 1])


def _band_idx(mask: np.ndarray):
    return np.nonzero(mask)


def _pts(fr: Frame, idx) -> np.ndarray:
    g = fr.grid
    return np.c_[g.origin[0] + g.h * idx[0], g.origin[1] + g.h * idx[1], g.origin[2] + g.h * idx[2]].astype(np.float64)


def _put(shape, idx, vals, fill=1e3) -> np.ndarray:
    out = np.full(shape, fill, np.float32)
    out[idx] = vals.astype(np.float32)
    return out


def lloyd(seeds: np.ndarray, cand: np.ndarray, radius_fn, dim: int, iters: int = 6) -> np.ndarray:
    """Density-weighted Lloyd relaxation of ``seeds`` over the sample points ``cand`` (a surface or a volume): every seed moves to the
    centroid of its Voronoi region, weighted by ρ ∝ r^−(dim+2) so that the relaxed cells keep the graded size r(x) (CVT: cell size ∝
    ρ^(−1/(dim+2))); surface seeds are snapped back to the nearest sample point. Gives the near-hexagonal, even cells of the sample shoe
    instead of the ragged cells of a plain Poisson disk."""
    w = radius_fn(cand) ** -(dim + 2.0)
    snap = cKDTree(cand)
    for _ in range(iters):
        _, lab = cKDTree(seeds).query(cand, workers=-1)
        W = np.bincount(lab, w, minlength=len(seeds))
        ok = W > 0
        C = np.stack([np.bincount(lab, w * cand[:, i], minlength=len(seeds)) for i in range(3)], axis=1)
        new = seeds.copy()
        new[ok] = C[ok] / W[ok, None]
        if dim == 2:
            new = cand[snap.query(new, workers=-1)[1]]
        seeds = new
    return seeds


def _surface_cvt(fr: Frame, level: np.ndarray, radius_fn, seed: int, n_cand: int = 200_000, iters: int = 6) -> np.ndarray:
    from .voxel import march

    V, _ = march(level, fr.grid, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    if len(V) > n_cand:
        V = V[rng.choice(len(V), n_cand, replace=False)]
    S = poisson_points(V, radius_fn(V), rng)
    return lloyd(S, V, radius_fn, 2, iters)


@dataclass
class SockSeeds:
    upper: np.ndarray  # (n, 3) on the mid-surface of the upper shell
    sole: np.ndarray  # (m, 3) in the volume of the midsole
    liner: np.ndarray  # (k, 3) on the mid-surface of the liner that faces the sides of the foot inside the sole zone
    sole_skin: np.ndarray  # (l, 3) sole seeds near the outer surface, moved onto the mid-surface of the side skin

    @property
    def skin(self) -> np.ndarray:
        """Seeds of the outer skin. All lie on its mid-surface, so every bisector crosses the skin at a right angle (a volume seed
        under a surface seed would put a bisector parallel to the skin and close it)."""
        return np.r_[self.upper, self.sole_skin]


def _floor_z(c: Ctx) -> np.ndarray:
    """(nx, ny, 1) height below which the cavity wall is its floor (the footbed, raised where a footbed was designed); above it the
    wall faces the sides of the foot."""
    fr = c.fr
    inside = fr.sdL < 0
    has = inside.any(axis=2)
    zb = np.where(has, fr.grid.z[inside.argmax(axis=2)], -1e3)
    return (zb + 3.0).astype(np.float32)[:, :, None]


def sock_seeds(c: Ctx, sp: SockParams) -> SockSeeds:
    fr = c.fr
    L = fr.L
    cell = lambda P: _prof(P[:, 0] / L, sp.cell_upper)  # noqa: E731
    mid = (c.E + 0.5 * sp.t_upper).astype(np.float32)  # zero level: mid-surface of the shell
    up = _surface_cvt(fr, mid, cell, seed=sp.seed)
    zr = np.interp(up[:, 0], fr.grid.x, c.zr[:, 0, 0])
    up = up[up[:, 2] > zr - 2.0]
    # sole: Poisson disk among random candidates inside the sole envelope, below the rim line
    rng = np.random.default_rng(sp.seed + 1)
    inside = np.nonzero((c.E < -0.5) & (c.sole_z < 2.0) & (fr.sdL > 0.5))
    n = len(inside[0])
    pick = rng.choice(n, min(n, 400_000), replace=False)
    P = _pts(fr, tuple(a[pick] for a in inside)) + rng.uniform(-0.5, 0.5, (len(pick), 3)) * fr.grid.h
    rs = lambda Q: _prof(Q[:, 0] / L, sp.cell_sole)  # noqa: E731
    so = lloyd(poisson_points(P, rs(P), rng), P, rs, 3)
    # no sole seed closer to an upper seed than the smaller of their radii (smooth hand-over at the rim)
    if len(up):
        d, _ = cKDTree(up).query(so)
        so = so[d > 0.8 * cell(so)]
    # the sole seeds near the outer surface, projected onto the mid-surface of the side skin (windows of the skin ≈ foam cells)
    from scipy.ndimage import map_coordinates

    g = fr.grid
    t_mid = 0.5 * sp.t_side

    def E_at(P):
        return map_coordinates(c.E, ((P - g.origin) / g.h).T, order=1, mode="nearest")

    e0 = E_at(so)
    near = -e0 < 0.7 * _prof(so[:, 0] / L, sp.cell_sole)
    P = so[near]
    for _ in range(3):  # a few Newton steps onto the level E = −t_mid
        grad = np.stack([(E_at(P + g.h * ei) - E_at(P - g.h * ei)) / (2 * g.h) for ei in np.eye(3)], axis=1)
        n = grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-6)
        P = P - (E_at(P) + t_mid)[:, None] * n
    P = P[np.abs(E_at(P) + t_mid) < 0.5 * g.h + 0.2]
    if len(up):
        d, _ = cKDTree(up).query(P)
        P = P[d > 0.9 * cell(P)]
    sk = poisson_points(P, 0.7 * _prof(P[:, 0] / L, sp.cell_sole), rng) if len(P) else P
    # liner: the cavity wall inside the sole zone above the floor
    lmid = np.where(c.sole_z < 1.0, fr.sdL - 0.5 * sp.t_upper, 1e3).astype(np.float32)
    li = _surface_cvt(fr, lmid, cell, seed=sp.seed + 2)
    ii = np.clip(np.rint((li[:, :2] - g.origin[:2]) / g.h).astype(int), 0, np.array(g.shape[:2]) - 1)
    li = li[li[:, 2] > _floor_z(c)[ii[:, 0], ii[:, 1], 0] - 1.0]
    return SockSeeds(up, so, li, sk)


def skin_web(fr: Frame, skin: np.ndarray, S: np.ndarray, width: np.ndarray, fillet: float, k: int = 5) -> np.ndarray:
    """Perforated skin: inside ``skin`` (SDF), material on the Voronoi walls of the seeds ``S`` (wall width ``width`` per seed). The
    distance to the walls is a soft minimum over the bisectors with the ``k − 1`` next seeds (blend ``fillet`` mm), which rounds the
    corners of every hole by an amount that scales with the corner angle, not with the cell size."""
    idx = _band_idx(skin < 0.6)
    q = _pts(fr, idx)
    d, j = cKDTree(S).query(q, k=k, workers=-1)
    s1 = S[j[:, 0]]
    acc = np.zeros(len(q))
    for i in range(1, k):
        si = S[j[:, i]]
        db = (d[:, i] ** 2 - d[:, 0] ** 2) / (2.0 * np.maximum(np.linalg.norm(si - s1, axis=1), 1e-6))
        acc += np.exp(-db / fillet)
    db_soft = -fillet * np.log(acc)  # ≤ the distance to the nearest bisector
    hole = db_soft - 0.5 * width[j[:, 0]]  # > 0 inside the hole
    return np.maximum(skin, _put(fr.grid.shape, idx, hole, fill=-1e3))


def strut_foam(c: Ctx, seeds: SockSeeds, region: np.ndarray, radius) -> np.ndarray:
    """Open-cell Voronoi foam: struts along the Voronoi edges of the sole seeds (edge distance ≈ √(b12² + b13²))."""
    fr = c.fr
    idx = _band_idx(region < 0.6)
    q = _pts(fr, idx)
    S = seeds.sole
    d, j = cKDTree(S).query(q, k=3, workers=-1)
    s1 = S[j[:, 0]]
    b = []
    for k in (1, 2):
        sk = S[j[:, k]]
        b.append((d[:, k] ** 2 - d[:, 0] ** 2) / (2.0 * np.maximum(np.linalg.norm(sk - s1, axis=1), 1e-6)))
    e = np.sqrt(b[0] ** 2 + b[1] ** 2)
    r = np.asarray(radius, np.float32)
    if r.ndim:
        r = np.broadcast_to(r, fr.grid.shape)[idx]
    return np.maximum(region, _put(fr.grid.shape, idx, e - r))


def heel_tab(c: Ctx, sp: SockParams) -> np.ndarray:
    """Pull tab: the heel shell continued above the topline as a rounded fin that leans backwards."""
    fr = c.fr
    L = fr.L
    yc = 0.5 * (fr.prof.at("y_lo", np.array([0.04 * L])) + fr.prof.at("y_hi", np.array([0.04 * L])))[0]
    zt = c.zc  # topline height (x)
    hz = (fr.Z - zt) / sp.tab_h  # 0 at the topline, 1 at the top of the tab
    lean = sp.tab_lean * np.clip(hz, 0.0, 1.2) ** 2
    shell = np.abs(fr.sdL - lean - 0.5 * sp.t_upper) - 0.5 * (sp.t_upper + sp.collar_extra)
    ell = np.sqrt(((fr.Y - yc) / (0.5 * sp.tab_w)) ** 2 + np.maximum(hz, 0.0) ** 2) - 1.0  # semi-ellipse in (y, z)
    back = fr.X - 0.16 * L
    tab = smax(smax(shell, ell * 0.5 * sp.tab_w, 1.5), back, 4.0)
    return np.maximum(tab, (zt - 6.0) - fr.Z)  # starts just below the topline, where it overlaps the collar band


def style_sock(c: Ctx, sp: SockParams | None = None, seeds: SockSeeds | None = None, strut_r: np.ndarray | None = None, return_parts: bool = False):
    """Body of the sock-lattice shoe (SDF, cavity not yet subtracted). ``strut_r`` (nx, ny, 1; nan = style default) overrides the
    strut radius under the footbed (from the footbed modulus, see ``strut_radius_from_modulus``)."""
    sp = sp or SockParams()
    fr = c.fr
    L = fr.L
    seeds = seeds if seeds is not None else sock_seeds(c, sp)
    in_sole = smoothstep(-c.sole_z / 6.0)  # 1 deep in the sole zone, 0 above the rim
    t_skin = (sp.t_upper + (sp.t_side - sp.t_upper) * in_sole).astype(np.float32)
    skin = np.maximum(c.E, c.dO - t_skin)
    nu, ns = len(seeds.upper), len(seeds.sole_skin)
    web = skin_web(fr, skin, seeds.skin, np.r_[np.full(nu, sp.web_upper), np.full(ns, sp.web_side)], sp.fillet)
    # liner facing the sides of the foot inside the sole zone (perforated like the upper), floor = footbed skin
    zf = _floor_z(c)
    liner_sk = np.maximum(np.maximum(-fr.sdL, fr.sdL - sp.t_upper), np.maximum(c.sole_z, zf - fr.Z))
    liner_sk = np.maximum(liner_sk, (sp.t_upper + sp.t_side) - c.dO)  # only where the outer skin is not already the wall (near the rim it is)
    nl = len(seeds.liner)
    liner = skin_web(fr, np.maximum(liner_sk, c.E), seeds.liner, np.full(nl, sp.web_upper), sp.fillet)
    web = np.minimum(web, liner)
    # solid collar band along the topline (with a rolled edge) and the heel tab
    collar = np.maximum(np.maximum(c.E - sp.collar_extra, c.dO - sp.t_upper - sp.collar_extra), c.cut - sp.collar_w)
    tab = heel_tab(c, sp)
    # sole: footbed skin, outsole skin with tread, strut foam in between
    bed_sk = np.maximum(np.maximum(c.E, fr.sdL - sp.t_bed), np.maximum(c.sole_z, fr.Z - zf))
    gxy = _bottom_xy(c, seeds.sole, sp.bed_hole)
    bed = bed_sk
    out = np.maximum(np.maximum(c.E, fr.Z - (c.zg + sp.t_out)), c.sole_z)
    tread = np.maximum(fr.Z - (c.zg + sp.tread_depth), gxy["tread"] - 0.5 * sp.tread_w)  # < 0 in the groove
    out = np.maximum(out, -tread)
    region = np.maximum(np.maximum(c.E + 0.2, c.sole_z + 1.0), -(fr.sdL - 0.2))
    r = _prof(fr.grid.x / L, sp.strut_r).astype(np.float32)[:, None, None]
    if strut_r is not None:
        r = np.where(np.isfinite(strut_r), strut_r, r)
    foam = strut_foam(c, seeds, region, r)
    body = np.minimum(np.minimum(web, collar), np.minimum(tab, np.minimum(foam, np.minimum(bed, out))))
    body = np.maximum(body, -gxy["bed_cut"])  # vent holes through the footbed skin only
    if return_parts:
        return body, dict(seeds=seeds, web=web, liner=liner, collar=collar, tab=tab, foam=foam, bed=bed, out=out)
    return body


def _bottom_xy(c: Ctx, sole_seeds: np.ndarray, bed_hole: float, vent_r: float = 7.0) -> dict:
    """2-D Voronoi of the sole seeds projected on the plan: tread grooves of the outsole and vent holes of the footbed."""
    fr = c.fr
    g = fr.grid
    X, Y = np.meshgrid(g.x, g.y, indexing="ij")
    q = np.c_[X.ravel(), Y.ravel()]
    S2 = sole_seeds[:, :2]
    d, j = cKDTree(S2).query(q, k=2, workers=-1)
    db = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2.0 * np.maximum(np.linalg.norm(S2[j[:, 1]] - S2[j[:, 0]], axis=1), 1e-6))
    tread = db.reshape(X.shape).astype(np.float32)[:, :, None]
    # vents: a 2-D Poisson set of the projected seeds (one hole per ~vent_r² of footbed, not one per seed of every layer)
    rng = np.random.default_rng(11)
    V2 = poisson_points(np.c_[S2, np.zeros(len(S2))], np.full(len(S2), vent_r), rng)[:, :2]
    d, _ = cKDTree(V2).query(q, workers=-1)
    # footbed vent holes: round, at the projected seeds, as vertical cylinders limited to the footbed skin band
    zb = np.nan_to_num(fr.zb, nan=-1e3).astype(np.float32)[:, :, None]
    hole = d.reshape(X.shape).astype(np.float32)[:, :, None] - bed_hole
    band = np.maximum(fr.Z - (zb + 0.5), (zb - 6.0) - fr.Z)  # the skin under the last bottom
    bed_cut = np.maximum(hole, band)  # < 0 inside a vent hole
    return dict(tread=tread, bed_cut=bed_cut)


def strut_radius_from_modulus(fr: Frame, fp, fb, seeds_sole: np.ndarray, sole_volume_mm3: float, E_solid: float = 8.0, exponent: float = 2.0,
                              r_min: float = 1.0, r_max: float = 1.8) -> np.ndarray:
    """Strut radius under the footbed from the bed modulus E(x, y) of ``plantar.design_footbed``: relative density ρ = (E/E_s)^(1/n)
    (Gibson–Ashby, open cells: n = 2), and for a Poisson–Voronoi foam of seed density λ the edge length per volume is 5.83 λ^(2/3)
    (Meijering), so ρ ≈ π r² · 5.83 λ^(2/3). E_s and n are assumptions until a printed coupon is tested."""
    from ..plantar import lattice_density
    from .footbed_geom import _to_frame
    from scipy.ndimage import gaussian_filter

    E = _to_frame(fr, fp, fb.E, np.nan)
    inside = np.isfinite(E)
    Ef = gaussian_filter(np.where(inside, E, np.nanmean(E)), 6.0 / fr.grid.h)
    rho = lattice_density(Ef, E_solid, exponent)
    lam = len(seeds_sole) / max(sole_volume_mm3, 1.0)
    r = np.sqrt(rho / (np.pi * 5.83 * lam ** (2.0 / 3.0)))
    return np.where(inside, np.clip(r, r_min, r_max), np.nan).astype(np.float32)[:, :, None]
