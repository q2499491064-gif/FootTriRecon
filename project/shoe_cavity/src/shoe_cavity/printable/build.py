"""Shoe geometry from the optimised last: TPU shell upper and cup sole as signed-distance fields.

Frame: last frame (x heel-back → toe, y left, z up, ball of the last at z ≈ 0). The inner face of the shell *is* the
optimised last (``ShoeStyle.cavity_offset`` shifts it for printing compensation); the outer face is the offset surface
``wall_upper`` away (thicker in the heel-counter zone).

Bodies (disjoint, they touch along the glue faces):

* ``upper``  = the shell band 0 ≤ sd_last ≤ t(x, z) above the lasting edge ``z_edge(x)`` (= lowest line of the last +
  ``edge_height``), below the topline. The topline is a style curve in the (x, z) plane: the rear collar plateau at
  ``collar_height`` above the heel seat, falling to the throat (opening end) ``throat_depth`` below the dorsum top at
  ``throat_x``, with a rounded front end; everything above it (the tooling "chimney" of the last, the part of the instep
  above the throat curve) is removed, which is the foot opening.
* ``sole``   = the cup under and around the lower shell edge: outline = silhouette of the shell up to the cup rim plus a
  flare, between the ground line (flat, with heel bevel and toe rocker, ``forefoot_stack`` below the ball) and the cup rim
  ``cup_wrap`` above the lasting edge, minus the last (the foot rests on the sole top, which *is* the last bottom) and minus
  the pocket for the shell above the lasting edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from ..last_param import LastLattice
from .style import ShoeStyle
from .voxel import BIG, Grid, march, signed_distance_from_lattice, smoothstep, tau_of_x


@dataclass
class Profiles:
    """x-profiles of the last on a fine table (``at`` interpolates them to any x)."""

    x: np.ndarray
    z_low: np.ndarray  # lowest z of the skin at x
    z_top: np.ndarray  # highest z of the skin at x
    y_lo: np.ndarray
    y_hi: np.ndarray
    length: float

    def at(self, name: str, xs: np.ndarray) -> np.ndarray:
        return np.interp(xs, self.x, getattr(self, name))


def last_profiles(lat: LastLattice, dx: float = 0.25, smooth_mm: float = 4.0) -> Profiles:
    S = lat.surface_grid(1400, 1800).reshape(-1, 3)
    xb = np.arange(0.0, lat.length + dx, dx)
    ib = np.clip(np.rint(S[:, 0] / dx).astype(int), 0, len(xb) - 1)
    arrs = {}
    for name, col, fn, init in (("z_low", 2, np.minimum, np.inf), ("z_top", 2, np.maximum, -np.inf), ("y_lo", 1, np.minimum, np.inf), ("y_hi", 1, np.maximum, -np.inf)):
        a = np.full(len(xb), init)
        fn.at(a, ib, S[:, col])
        ok = np.isfinite(a)
        a = np.interp(xb, xb[ok], a[ok])
        arrs[name] = uniform_filter1d(a, max(int(round(smooth_mm / dx)), 1), mode="nearest")
    return Profiles(xb, length=lat.length, **arrs)


@dataclass
class ShoeModel:
    grid: Grid
    style: ShoeStyle
    lattice: LastLattice
    sd_last: np.ndarray
    profiles: Profiles
    prof: dict  # 1-D arrays on grid.x: z_low, z_top, z_edge, z_rim, z_ground, flare, t_x, ring_y, ring_z
    topline: np.ndarray  # (n, 2) polyline in (x, z)
    tool2d: np.ndarray  # (nx, nz) signed distance to the opening tool (negative inside = removed)
    t2d: np.ndarray  # (nx, nz) wall thickness
    fields: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    edge_plane: tuple = (0.0, 0.0)  # z_edge(x) = a + b x of the shell's lower edge (a plane in "plane" mode)

    def base_up(self, body: str) -> np.ndarray:
        """Unit vector of the flat print base of ``body`` in the assembled frame (the shell stands on its edge plane, the
        sole on the ground)."""
        if body == "upper" and self.style.edge_mode == "plane":
            n = np.array([-self.edge_plane[1], 0.0, 1.0])
            return n / np.linalg.norm(n)
        return np.array([0.0, 0.0, 1.0])

    def mesh(self, name: str, min_volume: float = 20.0):
        return march(self.fields[name], self.grid, 0.0, min_volume)


# --------------------------------------------------------------------------------------------------------------------


def _flare_profile(xs: np.ndarray, L: float, st: ShoeStyle) -> np.ndarray:
    nodes_x = np.array([-50.0, 0.0, 0.12 * L, 0.50 * L, 0.80 * L, L, L + 50.0])
    nodes_f = np.array([st.flare_heel, st.flare_heel, st.flare_heel, st.flare_mid, st.flare_fore, st.flare_fore, st.flare_fore])
    f = np.interp(xs, nodes_x, nodes_f)
    return uniform_filter1d(f, 9, mode="nearest")


def _ground_profile(xs: np.ndarray, L: float, z_ball: float, st: ShoeStyle) -> np.ndarray:
    z0 = z_ball - st.forefoot_stack
    xr = st.rocker_start * L
    rock = st.toe_spring * np.clip((xs - xr) / max(L - xr, 1.0), 0.0, 1.5) ** 2
    bev = st.heel_bevel_height * np.clip((st.heel_bevel_length - xs) / st.heel_bevel_length, 0.0, 2.0) ** 2
    return z0 + rock + bev


def _edge_plane(prof: Profiles, st: ShoeStyle, L: float, span: tuple = (0.10, 0.88)) -> tuple[float, float]:
    """Lowest plane z = a + b x above ``z_low + edge_height`` over the body of the last (``span`` of the length, i.e. not the
    steep heel-back and toe-cap ends), through the highest points of its rear and front thirds (slope b), lifted until nothing
    in the span is below it. At the two ends the shell edge leaves the plane and follows ``z_low + edge_height`` upwards."""
    e = prof.z_low + st.edge_height
    x = prof.x
    sel = np.nonzero((x >= span[0] * L) & (x <= span[1] * L))[0]
    third = max(len(sel) // 3, 1)
    iL = sel[int(np.argmax(e[sel[:third]]))]
    iR = sel[-third:][int(np.argmax(e[sel[-third:]]))]
    b = float(np.clip((e[iR] - e[iL]) / max(x[iR] - x[iL], 1.0), -0.15, 0.15))
    return float(np.max(e[sel] - b * x[sel])), b


def _limit_slope(z: np.ndarray, h: float, slope: float) -> np.ndarray:
    """Smallest function ≥ ``z`` whose slope is at most ``slope`` (cone dilation, two sweeps)."""
    z = z.copy()
    d = slope * h
    for i in range(1, len(z)):
        z[i] = max(z[i], z[i - 1] - d)
    for i in range(len(z) - 2, -1, -1):
        z[i] = max(z[i], z[i + 1] - d)
    return z


def _topline(prof: Profiles, st: ShoeStyle, L: float, z_heel_seat: float, n: int = 3000) -> np.ndarray:
    """Boundary polyline (x, z) of the opening tool: the region above/left of it is removed from the shell."""
    h_c = z_heel_seat + st.collar_height
    x_a, x_t = st.collar_plateau_x * L, st.throat_x * L
    z_t = min(float(prof.at("z_top", np.array([x_t]))[0]) - st.throat_depth, h_c)
    r = st.throat_radius
    xs0 = np.linspace(-60.0, x_a, 200)
    seg0 = np.c_[xs0, np.full_like(xs0, h_c)]
    x1 = x_t - r
    xs1 = np.linspace(x_a, x1, 800)[1:]
    seg1 = np.c_[xs1, h_c + (z_t - h_c) * smoothstep((xs1 - x_a) / max(x1 - x_a, 1e-6))]
    phi = np.linspace(0.0, np.pi / 2, 120)[1:]
    cx, cz = x1, z_t + r
    seg2 = np.c_[cx + r * np.sin(phi), cz - r * np.cos(phi)]
    zs3 = np.linspace(z_t + r, z_t + r + 400.0, 400)[1:]
    seg3 = np.c_[np.full_like(zs3, x_t), zs3]
    return np.vstack([seg0, seg1, seg2, seg3])


def _tool_sd(topline: np.ndarray, xs: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Signed distance (negative inside = removed) of the opening tool region on the (x, z) node grid."""
    poly = np.vstack([topline, [topline[-1, 0], topline[-1, 1] + 1000.0], [topline[0, 0], topline[-1, 1] + 1000.0]])
    XX, ZZ = np.meshgrid(xs, zs, indexing="ij")
    P = np.c_[XX.ravel(), ZZ.ravel()]
    # densify the polyline to 0.1 mm for the nearest-point distance
    seg = np.diff(topline, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    pts = [topline[:1]]
    for a, s, l in zip(topline[:-1], seg, ln):
        k = max(int(np.ceil(l / 0.1)), 1)
        pts.append(a + s * (np.arange(1, k + 1) / k)[:, None])
    d = cKDTree(np.vstack(pts)).query(P)[0]
    inside = MplPath(poly, closed=True).contains_points(P)
    return np.where(inside, -d, d).reshape(XX.shape).astype(np.float32)


def build_shoe(lat: LastLattice, style: ShoeStyle | None = None, h: float = 0.5, band: float = 10.0) -> ShoeModel:
    st = style or ShoeStyle()
    warnings = list(st.validate())
    L = lat.length
    prof = last_profiles(lat)
    z_ball = float(prof.z_low.min())
    z_hs = float(prof.at("z_low", np.array([0.12 * L]))[0])
    z_g_all = _ground_profile(np.linspace(-20, L + 20, 400), L, z_ball, st)
    topline = _topline(prof, st, L, z_hs)
    t_max = max(st.wall_upper, st.wall_heel_counter)
    f_max = max(st.flare_heel, st.flare_mid, st.flare_fore)
    pad = t_max + f_max + st.ground_chamfer + 4.0
    lo = np.array([-pad, prof.y_lo.min() - pad, z_g_all.min() - 3.0])
    z_dorsum = float(prof.z_top[prof.x >= st.throat_x * L - st.throat_radius].max())  # the shell covers the dorsum in front of the throat
    hi = np.array([L + pad, prof.y_hi.max() + pad, max(float(topline[0, 1]), z_dorsum + t_max) + 6.0])  # (the collar plateau is the top of the topline)
    grid = Grid.from_bounds(lo, hi, h)
    xs, zs = grid.x, grid.z
    sd = signed_distance_from_lattice(lat, grid, band_out=band)
    if st.cavity_offset:
        sd = sd - np.float32(st.cavity_offset)

    z_low = prof.at("z_low", xs)
    if st.edge_mode == "plane":
        plane = _edge_plane(prof, st, L)
        z_edge = np.maximum(plane[0] + plane[1] * xs, z_low + st.edge_height)
    else:
        plane = (0.0, 0.0)
        z_edge = z_low + st.edge_height
    z_edge = _limit_slope(z_edge, grid.h, st.edge_slope)
    z_rim = z_edge + st.cup_wrap
    z_g = _ground_profile(xs, L, z_ball, st)
    flare = _flare_profile(xs, L, st)

    # wall thickness t(x, z): thicker around the heel counter, smooth fade in x and z
    x_hc = st.heel_counter_x * L
    fx = 1.0 - smoothstep((xs - (x_hc - 6.0)) / 12.0)
    fz = 1.0 - smoothstep((zs[None, :] - (z_edge[:, None] + st.heel_counter_height - 4.0)) / 8.0)
    t2d = (st.wall_upper + (st.wall_heel_counter - st.wall_upper) * fx[:, None] * fz).astype(np.float32)

    tool2d = _tool_sd(topline, xs, zs)

    # --- upper ---------------------------------------------------------------------------------------------------
    W = np.maximum(-sd, sd - t2d[:, None, :])
    upper = np.maximum(W, -tool2d[:, None, :])
    np.maximum(upper, (z_edge.astype(np.float32)[:, None, None] - grid.Z()), out=upper)
    del W

    # --- sole ----------------------------------------------------------------------------------------------------
    Zb = grid.Z()
    below_rim = Zb <= z_rim.astype(np.float32)[:, None, None]
    sd_xy = np.where(below_rim, sd, np.float32(BIG)).min(axis=2)  # silhouette distance (negative inside), (nx, ny)
    t_x = np.where(zs[None, :] <= z_rim[:, None], t2d, 0.0).max(axis=1)
    foot = sd_xy - t_x.astype(np.float32)[:, None] - flare.astype(np.float32)[:, None]
    zg32 = z_g.astype(np.float32)[:, None, None]
    chamfer = np.maximum(0.0, st.ground_chamfer - (Zb - zg32))
    sole = foot[:, :, None] + chamfer
    np.maximum(sole, zg32 - Zb, out=sole)
    np.maximum(sole, Zb - z_rim.astype(np.float32)[:, None, None], out=sole)
    np.maximum(sole, -sd, out=sole)  # not inside the last
    pocket = np.maximum(sd - t2d[:, None, :], z_edge.astype(np.float32)[:, None, None] - Zb)  # shell region above the lasting edge
    np.maximum(sole, -pocket, out=sole)
    del pocket, below_rim

    # ring centre of the sections (tab positions of the shell joint)
    tau_t, x_t = tau_of_x(lat)
    ok = (xs > 0) & (xs < L)
    ring = np.zeros((len(xs), 2))
    Q = lat.rows(np.interp(xs[ok], x_t, tau_t))
    ring[ok] = Q[:, :, 1:].mean(axis=1)
    ring[~ok] = ring[ok][0] if xs[0] <= 0 else ring[ok][-1]
    first, last = np.nonzero(ok)[0][[0, -1]]
    ring[:first] = ring[first]
    ring[last + 1:] = ring[last]

    heel_stack = float(prof.at("z_low", np.array([0.12 * L]))[0] - _ground_profile(np.array([0.12 * L]), L, z_ball, st)[0])
    m = ShoeModel(
        grid, st, lat, sd, prof,
        {"x": xs, "z_low": z_low, "z_top": prof.at("z_top", xs), "z_edge": z_edge, "z_rim": z_rim, "z_ground": z_g, "flare": flare, "t_x": t_x,
         "ring_y": ring[:, 0], "ring_z": ring[:, 1]},
        topline, tool2d, t2d, {"upper": upper.astype(np.float32), "sole": sole.astype(np.float32)}, warnings, plane,
    )
    m.info = {  # type: ignore[attr-defined]
        "heel_stack": heel_stack,
        "ball_stack": st.forefoot_stack,
        "drop": heel_stack - st.forefoot_stack,
        "z_ball": z_ball,
        "z_heel_seat": z_hs,
        "collar_z": float(z_hs + st.collar_height),
        "edge_plane": [float(plane[0]), float(plane[1])],
        "edge_z_ball": float(np.interp(xs[np.argmin(z_low)], xs, z_edge)),
        "shell_height_heel": float(z_hs + st.collar_height - np.interp(0.12 * L, xs, z_edge)),
        "min_sole": float(np.min(z_low - z_g)),
        "length_last": L,
        "grid_shape": list(grid.shape),
        "h": h,
    }
    if m.info["min_sole"] < st.min_sole:  # type: ignore[attr-defined]
        warnings.append(f"sole thinner than min_sole: {m.info['min_sole']:.1f} mm")  # type: ignore[attr-defined]
    return m
