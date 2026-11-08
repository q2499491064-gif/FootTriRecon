"""Girths of the specification v2.4 (BG, IG_GB) as a differentiable operator for the MVP second version (spec section 9, MVP specification).

The exact girth of ``foot_measure.section_metrics`` is the perimeter of the 2-D convex hull of the section points in the plane coordinates (l, w) together with the plantar-contact
points dropped onto the floor line (taut-tape rule, spec 6.2).  Between two exact measurements the discrete structure of that computation is fixed:

* the section points are the crossings of mesh edges (vertex pairs ``(i, j)``) with the measuring plane (origin, normal taken from ``measure_foot(...)['planes']``),
* which of them survive the height cap and the leg-component rule, which of them are plantar-contact points (projected onto the floor line), and which points form the hull
  are fixed at the exact measurement.

``girth_structure`` builds that structure on the mesh that was just measured exactly (and reproduces ``section_metrics``' girth: ``exact``), ``soft_girth`` evaluates the hull
perimeter of the same structure on the vertices of the current iterate (torch, differentiable in every vertex coordinate).  The difference ``delta = exact - soft`` of the
measured mesh is added to the soft value (as for FL and FW), so the constraint reads ``soft_girth + delta`` and the structure is refreshed with every exact measurement.
"""
from dataclasses import dataclass

import numpy as np
import torch

GIRTH_PLANES = {'BG': 'ball', 'IG_GB': 'ig_gb'}            # girth name -> key of ``measure_foot(...)['planes']``


@dataclass
class GirthStructure:
    origin: np.ndarray            # (3,) plane origin (mm)
    normal: np.ndarray            # (3,) plane normal
    h: np.ndarray                 # (3,) in-plane horizontal direction
    ewz: float                    # vertical component of the in-plane "up" direction
    edge: np.ndarray              # (n, 2) vertex pairs of the surviving section points
    project: np.ndarray           # (m,) indices (into the n points) of the plantar-contact points dropped onto the floor line
    order: np.ndarray             # (k,) indices into q = [points ; projected points] in hull order (counter-clockwise)
    exact: float                  # girth of ``section_metrics`` (hull perimeter) on the mesh the structure was built from
    z_shift: float = 0.0          # mm: the mesh was lowered by this before measuring (contact-plane grounding, see ``soft_measure.exact_context``); soft_girth applies the same shift


def _plane_section_edges(Vc, F, origin, normal):
    """``plane_section`` of the prototype, additionally returning the vertex pair of every section point.  Returns (segments (n, 2, 3), pairs (n, 2, 2), origin used)."""
    d = (Vc - origin) @ normal
    if np.any(np.abs(d) < 1e-9):
        origin = origin + 1e-6 * normal
        d = (Vc - origin) @ normal
    df = d[F]
    cross = (df.max(1) > 0) & (df.min(1) < 0)
    segs, pairs = [], []
    for tri, dd in zip(F[cross], df[cross]):
        pts, pr = [], []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (dd[i] > 0) != (dd[j] > 0):
                t = dd[i] / (dd[i] - dd[j])
                pts.append(Vc[tri[i]] + t * (Vc[tri[j]] - Vc[tri[i]]))
                pr.append((tri[i], tri[j]))
        if len(pts) == 2:
            segs.append(pts)
            pairs.append(pr)
    if not segs:
        return np.zeros((0, 2, 3)), np.zeros((0, 2, 2), int), origin
    return np.array(segs), np.array(pairs, int), origin


def girth_structure(fm, Vc, F, plane, L, z_ref, p=None, z_shift=0.0):
    """Structure of the girth of ``section_metrics`` (no load zone, the v2.1 taut-tape rule) on the section mesh ``Vc`` (z < 0 set to 0) of a mesh just measured exactly.

    fm: the prototype module (``foot_measure``); plane: ``measure_foot(...)['planes'][tag]``; L: its FL; z_ref: max(z_c, 0) of the measurement; p: its parameters (default ``fm.DEFAULTS``).
    Returns None where the section is empty (no girth)."""
    from scipy.spatial import ConvexHull
    p = dict(fm.DEFAULTS) if p is None else p
    if p.get('floor_zones'):
        raise NotImplementedError('girth structure for the load-zone comparison option')
    Vc, F = np.asarray(Vc, float), np.asarray(F, int)
    origin, normal = np.asarray(plane['origin'], float), np.asarray(plane['normal'], float)
    segs, pairs, origin = _plane_section_edges(Vc, F, origin, normal)
    z_cap = z_ref + p['z_cap_frac'] * L
    if len(segs):
        keep = segs[:, :, 2].min(1) <= z_cap
        segs, pairs = segs[keep], pairs[keep]
    if len(segs) == 0:
        return None
    lab = fm._components(segs)
    keep = np.ones(len(segs), bool)
    for c in np.unique(lab):
        sel = lab == c
        if segs[sel][:, :, 2].min() > z_ref + p['leg_component_zmin_frac'] * L:
            keep[sel] = False
    segs, pairs = segs[keep], pairs[keep]
    h = np.cross([0.0, 0.0, 1.0], normal)
    h /= np.linalg.norm(h)
    ew = np.cross(normal, h)
    ew /= np.linalg.norm(ew)
    if ew[2] < 0:
        ew = -ew
    ewz = float(ew[2])
    pts, pair_pts = segs.reshape(-1, 3), pairs.reshape(-1, 2)
    below = pts[:, 2] <= z_cap
    pts, pair_pts = pts[below], pair_pts[below]
    if len(pts) == 0 or pts[:, 2].max() <= 0.0:
        return None
    l = (pts - origin) @ h
    zs = np.clip(pts[:, 2], 0.0, None)
    w = zs / ewz
    contact = zs <= max(z_ref, 0.0) + p['z_footprint']
    project = np.flatnonzero(contact)
    q = np.vstack([np.c_[l, w], np.c_[l[project], np.zeros(len(project))]])
    if len(np.unique(q, axis=0)) < 3:
        return None
    hull = ConvexHull(q)
    return GirthStructure(origin=origin, normal=normal, h=h, ewz=ewz, edge=pair_pts, project=project, order=np.asarray(hull.vertices, int), exact=float(hull.area), z_shift=float(z_shift))


GIRTH_TAU_MM = 0.05            # temperature of the soft support function (mm); bias of the soft girth about 0.8 mm on a 235 mm section, removed by delta
GIRTH_DIRECTIONS = 720         # directions of the Cauchy integral (0.5 degree)


def soft_girth(vertices_mm, st, tau=GIRTH_TAU_MM, directions=GIRTH_DIRECTIONS):
    """Smooth hull perimeter of the structure ``st`` on the vertices (n, 3) (mm; torch tensor; z < 0 is set to 0 as in the section mesh, after the shift of the structure).

    The points are the crossings of the fixed edges with the plane plus the projected contact points; the perimeter of their convex hull is evaluated by Cauchy's formula
    ``perimeter = integral of the support function h(theta) d theta`` with the maximum replaced by a log-sum-exp of temperature ``tau`` (a Riemann sum over ``directions``).  Unlike the
    perimeter of a fixed ordered hull this does not depend on which points are the hull vertices, so it follows the exact girth for the small steps of the optimiser even though the hull
    of a section of a triangle mesh changes its vertex set at the 0.1 mm scale (the fixed ordered polygon overshoots by 100 % at 1 mm of deformation).  The soft value exceeds the exact one by a
    small, slowly varying bias (about tau * 2 pi * log of the number of near-extreme points), which the delta of the exact measurement removes.  Differentiable in every vertex coordinate."""
    dev, dt = vertices_mm.device, vertices_mm.dtype
    z = (vertices_mm[:, 2] - st.z_shift).clamp(min=0.0)
    Vc = torch.stack([vertices_mm[:, 0], vertices_mm[:, 1], z], dim=1)
    origin = torch.as_tensor(st.origin, device=dev, dtype=dt)
    horizontal = torch.as_tensor(st.h, device=dev, dtype=dt)
    d = (Vc - origin) @ torch.as_tensor(st.normal, device=dev, dtype=dt)
    i, j = torch.as_tensor(st.edge[:, 0], device=dev, dtype=torch.long), torch.as_tensor(st.edge[:, 1], device=dev, dtype=torch.long)
    t = d[i] / (d[i] - d[j])
    pts = Vc[i] + t[:, None] * (Vc[j] - Vc[i])
    l = (pts - origin) @ horizontal
    w = pts[:, 2].clamp(min=0.0) / st.ewz
    project = torch.as_tensor(st.project, device=dev, dtype=torch.long)
    q = torch.cat([torch.stack([l, w], dim=1), torch.stack([l[project], torch.zeros_like(l[project])], dim=1)], dim=0)
    theta = torch.arange(directions, device=dev, dtype=dt) * (2.0 * np.pi / directions)
    u = torch.stack([torch.cos(theta), torch.sin(theta)], dim=0)                 # (2, K)
    support = tau * torch.logsumexp((q @ u) / tau, dim=0)                         # (K,)
    return support.sum() * (2.0 * np.pi / directions)
