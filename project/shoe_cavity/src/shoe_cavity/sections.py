"""Cross-section metrics shared by feet and lasts (width, height, girth, top curvature).

A section lives in a plane ``(origin, normal)``. In-plane coordinates are ``l`` along the horizontal direction of the
plane and ``w`` along the in-plane direction that points up (``geometry.plane_basis``); both axes are orthonormal, so
lengths and perimeters in ``(l, w)`` are true lengths. A vertical plane has ``w = z``; an oblique plane (the GB
instep girth) has ``w = z / cos(tilt)`` — using ``z`` there would shorten the sloping direction by up to 13 %.

* feet (``foot_plane_metrics``): open at the sole and cut at the shin, floor z = 0. Girth = convex-hull perimeter of the
  section points plus the ground projection of the *plantar-contact* points only (part-1 spec v2.2 6.2): a taut tape
  lies on the floor where the foot touches it and bridges the arch elsewhere;
* lasts (``closed_plane_metrics`` / ``closed_section_metrics``): closed sections, girth = convex-hull perimeter.

Re-implemented here independently of part 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Loop, hull_perimeter, plane_basis, plane_section, polygon_area, polygon_perimeter


@dataclass
class SectionMetrics:
    x: float  # plane position along the length axis (mm)
    width: float  # extent along l of the part above ``z_floor_clip`` (mm)
    height: float  # max z (mm)
    girth: float  # tape-measure girth: convex-hull perimeter in (l, w) (mm)
    girth_true: float  # actual perimeter incl. ground chord (feet) / closed loop length (lasts)
    area: float  # area enclosed (mm²), NaN if the section is open
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    R_top: float  # radius of the circle fitted to the top ±10 mm (NaN if < 8 points)
    flags: list[str] = field(default_factory=list)
    tilt_cos: float = 1.0  # cos of the plane's tilt from the vertical (1 for a vertical plane)

    @property
    def shape_index(self) -> float:
        """girth / (2 (width + height / cos tilt)): ≈ 1 for rectangular, smaller for round sections."""
        d = 2.0 * (self.width + self.height / self.tilt_cos)
        return float(self.girth / d) if d > 0 else float("nan")

    def as_dict(self) -> dict:
        d = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in self.__dict__.items()}
        d["shape_index"] = None if np.isnan(self.shape_index) else self.shape_index
        return d


def circle_fit(p: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic (Kåsa) least-squares circle through 2-D points → (centre, radius)."""
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p**2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    return c, r


def top_curvature_radius(yz: np.ndarray, half_window: float = 10.0, min_pts: int = 8) -> float:
    """Radius of the circle fitted to the section points (l, w) within ±half_window (in l) of the highest point."""
    i = int(np.argmax(yz[:, 1]))
    # dorsal points only: the flat sole / ground chord must not enter the circle fit
    m = (np.abs(yz[:, 0] - yz[i, 0]) <= half_window) & (yz[:, 1] >= 0.5 * yz[i, 1])
    if m.sum() < min_pts:
        return float("nan")
    q = yz[m]
    if np.ptp(q[:, 0]) < 1e-6:
        return float("nan")
    return circle_fit(q)[1]


def vertical_section_loops(V: np.ndarray, F: np.ndarray, x: float) -> list[Loop]:
    """Polylines of the mesh in the plane ⟂ x at position ``x`` (3-D points)."""
    return plane_section(V, F, [x, 0.0, 0.0], [1.0, 0.0, 0.0])


def outer_loop_yz(V: np.ndarray, F: np.ndarray, x: float) -> np.ndarray | None:
    """(y, z) points of the largest closed loop of the section at ``x`` (None if empty)."""
    loops = [L for L in vertical_section_loops(V, F, x) if L.closed and len(L.points) >= 3]
    if not loops:
        return None
    best = max(loops, key=lambda L: abs(polygon_area(L.points[:, 1:3])))
    return best.points[:, 1:3]


def closed_section_metrics(yz: np.ndarray, x: float = float("nan")) -> SectionMetrics:
    """Metrics of a closed section polygon in a vertical plane (last, or a foot section with a sole cap); ``yz``: (y, z)."""
    return SectionMetrics(
        x=x,
        width=float(np.ptp(yz[:, 0])),
        height=float(yz[:, 1].max()),
        girth=hull_perimeter(yz),
        girth_true=polygon_perimeter(yz, True),
        area=abs(polygon_area(yz)),
        y_min=float(yz[:, 0].min()),
        y_max=float(yz[:, 0].max()),
        z_min=float(yz[:, 1].min()),
        z_max=float(yz[:, 1].max()),
        R_top=top_curvature_radius(yz),
    )


def closed_plane_metrics(points: np.ndarray, origin, normal, x: float = float("nan")) -> SectionMetrics:
    """Metrics of a closed section polygon (3-D points) in an arbitrary plane. Width = extent along l, height = z range
    (vertical distance, also for an oblique plane), girth = convex-hull perimeter in the plane's (l, w) coordinates. A last is
    a closed rigid body: only the sole points that touch the ground would be projected, and they are part of the polygon,
    so the hull perimeter is the taut tape around the last (part-1 spec v2.2, 6.2 / 14)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    e1, e2 = plane_basis(n)
    d = np.asarray(points, float) - np.asarray(origin, float)
    lw = np.c_[d @ e1, d @ e2]
    z = np.asarray(points, float)[:, 2]
    return SectionMetrics(
        x=x,
        width=float(np.ptp(lw[:, 0])),
        height=float(z.max() - z.min()),
        girth=hull_perimeter(lw),
        girth_true=polygon_perimeter(lw, True),
        area=abs(polygon_area(lw)),
        y_min=float(lw[:, 0].min()),
        y_max=float(lw[:, 0].max()),
        z_min=float(z.min()),
        z_max=float(z.max()),
        R_top=top_curvature_radius(lw - np.array([0.0, lw[:, 1].min()])),
        tilt_cos=float(e2[2]),
    )


def largest_closed_loop(loops: list[Loop], origin, normal) -> np.ndarray | None:
    """3-D points of the closed loop of largest enclosed area (in the plane's coordinates), None if there is none."""
    e1, e2 = plane_basis(normal)
    cl = [L for L in loops if L.closed and len(L.points) >= 3]
    if not cl:
        return None
    o = np.asarray(origin, float)
    best = max(cl, key=lambda L: abs(polygon_area(np.c_[(L.points - o) @ e1, (L.points - o) @ e2])))
    return best.points


def foot_plane_metrics(
    V: np.ndarray,
    F: np.ndarray,
    origin,
    normal,
    FL: float,
    z_c: float = 0.0,
    *,
    x: float = float("nan"),
    z_cap_frac: float = 0.40,
    leg_frac: float = 0.30,
    contact_band: float = 4.0,
    width_zmin: float = 1.0,
    width_zmax: float | None = None,
    rtop_half: float = 10.0,
    zone: tuple | None = None,
    project_all: bool = False,
) -> SectionMetrics | None:
    """Metrics of a *foot* section (feet are open at the sole and cut at the shin) in the plane ``(origin, normal)``.

    ``V`` is the mesh as measured with ``z < 0`` already clipped to 0 (the floor bounds the foot); ``z_c`` is the
    plantar contact height (classification only: shin cut-off ``z_cap_frac·FL``, leg-component test ``leg_frac·FL``,
    contact band — all measured from ``max(z_c, 0)`` since spec v2.3, so that a fit sunk into the floor keeps its dorsum;
    the reported heights are scene heights). The section segments above the cut-off are dropped *before* they are chained
    into components (spec 6.1), so a leg cut that lies wholly above the cap is never a component.

    * ``girth``: convex hull of the section points (l, w) plus the ground projection (l, 0) of the contact points
      (scene z ≤ max(z_c, 0) + ``contact_band``) — a taut tape bridges the arch, it does not lie on the floor under it;
      ``zone = (u_lo, u_hi)`` (v2.2 comparison option, default off): section points with u = x / FL ≤ u_lo (heel) or ≥ u_hi
      (forefoot) are load-bearing and are all projected (``V`` is in the canonical foot frame, x from the pternion);
      ``project_all`` (diagnostic ``BG_allproj``): the v2 rule, every point projected — the upper bound when all the tissue
      below the widest points spreads onto the floor under load;
    * ``girth_true`` (diagnostic): polyline length in (l, w) plus the floor chord between the outermost contact points;
    * ``width``: extent in l of the points with ``width_zmin`` ≤ z (≤ ``width_zmax`` if given);
    * ``height``: highest section point (scene z).
    """
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    o = np.asarray(origin, float)
    z_ref = max(z_c, 0.0)
    z_lim = z_ref + z_cap_frac * FL
    loops = plane_section(V, F, o, n, z_max=z_lim)
    flags: list[str] = []
    kept: list[Loop] = []
    for L in loops:
        if L.points[:, 2].min() > z_ref + leg_frac * FL:
            flags.append("leg_component_removed")
            continue
        kept.append(L)
    if not kept:
        return None
    e1, e2 = plane_basis(n)
    ewz = float(e2[2])
    pts = np.vstack([L.points for L in kept])
    pts = pts[pts[:, 2] <= z_lim]
    if len(pts) < 3 or pts[:, 2].max() <= 0.0:  # (v2.2) a section entirely below the floor is empty
        return None
    l = (pts - o) @ e1
    zs = np.clip(pts[:, 2], 0.0, None)
    w = zs / ewz  # in-plane distance from the line where the plane meets the floor
    contact = zs <= z_ref + contact_band
    project = np.ones_like(contact) if project_all else contact.copy()
    if zone is not None:
        uu = pts[:, 0] / FL
        project |= (uu <= zone[0]) | (uu >= zone[1])
    q = np.vstack([np.c_[l, w], np.c_[l[project], np.zeros(int(project.sum()))]])
    if len(np.unique(np.round(q, 9), axis=0)) < 3:
        return None
    try:
        girth = hull_perimeter(q)
    except Exception:  # degenerate (collinear) section
        return None
    true = 0.0
    for L in kept:
        p = L.points
        lw = np.c_[(p - o) @ e1, np.clip(p[:, 2], 0.0, None) / ewz]
        ok = p[:, 2] <= z_lim
        seg = np.linalg.norm(np.diff(lw, axis=0), axis=1)
        good = ok[:-1] & ok[1:]
        true += float(seg[good].sum())
        if L.closed and ok[0] and ok[-1]:
            true += float(np.linalg.norm(lw[0] - lw[-1]))
    true += float(np.ptp(l[contact])) if contact.sum() >= 2 else 0.0
    up = zs >= width_zmin
    if width_zmax is not None:
        up &= zs <= width_zmax
    wsrc = l[up]
    height = float(zs.max())
    top = int(np.argmax(zs))
    near = np.abs(l - l[top]) <= rtop_half
    R = float("nan")
    if near.sum() >= 8:
        R = top_curvature_radius(np.c_[l, w], rtop_half)
    return SectionMetrics(
        x=x,
        width=float(np.ptp(wsrc)) if len(wsrc) else float("nan"),
        height=height,
        girth=float(girth),
        girth_true=float(true),
        area=float("nan"),
        y_min=float(wsrc.min()) if len(wsrc) else float("nan"),
        y_max=float(wsrc.max()) if len(wsrc) else float("nan"),
        z_min=0.0,
        z_max=height,
        R_top=R,
        flags=flags,
        tilt_cos=ewz,
    )
