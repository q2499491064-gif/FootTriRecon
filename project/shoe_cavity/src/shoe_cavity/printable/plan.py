"""Cutting into pieces that fit the build volume, print orientation, plates, and material/time estimates.

A whole running-shoe sole of EU 42 is ≈ 290 mm long and does not fit a 256 × 256 mm plate even diagonally ((L + w)/√2 > 256),
so the sole and the shell are cut by dovetail ("puzzle") joints — tabs of the rear piece reach into pockets of the front piece
(``JointSpec``) — into the fewest pieces that fit. Each piece gets the orientation that fits and needs the least support.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull

from .build import ShoeModel
from .checks import cavity_deviation, face_normals_areas, mesh_report, overhang_stats, self_intersections, wall_thickness
from .style import JointSpec, PrinterSpec, SlicerProfile
from .voxel import march


def rot_x(a_deg: float) -> np.ndarray:
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a_deg: float) -> np.ndarray:
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a_deg: float) -> np.ndarray:
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


GAMMAS = (0, 90, 180, 270)  # roll about the length axis: sole down, medial down, inverted, lateral down
BETAS = (-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90)  # pitch about the width axis: toe down … toe up
ALPHA_STEP = 5


# --------------------------------------------------------------------------------------------------------------------
# orientation
# --------------------------------------------------------------------------------------------------------------------


def hull_points(V: np.ndarray) -> np.ndarray:
    return V[ConvexHull(V).vertices]


def align_z(u: np.ndarray) -> np.ndarray:
    """Smallest rotation taking the unit vector ``u`` to +z."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    c = float(u @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else rot_x(180.0)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def orientation_search(V: np.ndarray, F: np.ndarray, printer: PrinterSpec, angle: float = 45.0, hull: np.ndarray | None = None, extra_up=(), bed_tol: float = 0.4) -> dict:
    """Best way to put the piece on the plate: among roll γ, pitch β and yaw α (and the given ``extra_up`` directions, e.g. the
    plane the shell was designed to stand on), those whose bounding box fits the usable volume; among the *stable* ones (a flat
    contact of at least ``min_bed_contact`` mm² whose convex hull covers ``min_support_ratio`` of the footprint) the one with
    the least overhang area (slope below ``angle`` from the horizontal; differences below ``printer.overhang_bin`` are ties), then the
    largest bed contact; orientations taller than ``printer.preferred_height`` come last.
    Returns ``{"fits": bool, "stable": bool, "R": 3×3, "best": …}``; ``fits`` means a stable orientation within the volume
    exists; when none does, the best orientation that at least fits (``stable`` False) or the one with the smallest excess is
    returned."""
    H = hull_points(V) if hull is None else hull
    N, A = face_normals_areas(V, F)
    C = V[F].mean(axis=1)
    usable = np.array(printer.usable)
    rots = [(g, b, None, rot_y(b) @ rot_x(g)) for g in GAMMAS for b in BETAS]
    rots += [(None, None, k, align_z(u)) for k, u in enumerate(extra_up)]
    cands = []
    for g, b, k, Rb in rots:
        zH = H @ Rb[2]
        height = float(zH.max() - zH.min())
        st = overhang_stats(N, A, C, Rb, float(zH.min()), (angle,), bed_tol)
        hp = (H @ Rb.T)[:, :2]
        foot = float(ConvexHull(hp).volume)
        best = None
        for al in range(0, 180, ALPHA_STEP):
            q = hp @ rot_z(al)[:2, :2].T
            ext = q.max(0) - q.min(0)
            margin = float(min(usable[0] - ext[0], usable[1] - ext[1]))
            if best is None or margin > best[0]:
                best = (margin, al, ext)
        support = st["bed_hull_mm2"] / max(foot, 1.0)
        cands.append({
            "gamma": g, "beta": b, "extra": k, "alpha": best[1], "height": height, "extent_xy": best[2].tolist(),
            "margin": min(best[0], float(usable[2] - height)), "overhang_mm2": st[f"overhang_{int(angle)}_mm2"], "bed_contact_mm2": st["bed_contact_mm2"],
            "footprint_mm2": foot, "support_ratio": float(support), "_R0": Rb,
        })
    fit = [c for c in cands if c["margin"] >= 0]
    ok = [c for c in cands if c["bed_contact_mm2"] >= printer.min_bed_contact and c["support_ratio"] >= printer.min_support_ratio]
    viable = [c for c in fit if c in ok]
    key = lambda c: (c["height"] > printer.preferred_height, int(c["overhang_mm2"] // printer.overhang_bin), -c["bed_contact_mm2"])  # noqa: E731
    if viable:
        best, fits, stable = min(viable, key=key), True, True
    elif fit:
        best, fits, stable = min(fit, key=key), False, False  # fits the volume but has no stable base in any orientation that does
    else:
        best, fits, stable = max(cands, key=lambda c: c["margin"]), False, False
    R = rot_z(best["alpha"]) @ best["_R0"]
    best = {k: v for k, v in best.items() if k != "_R0"}
    top = [{k: v for k, v in c.items() if k != "_R0"} for c in sorted(viable or fit, key=key)[:6]]
    return {"fits": fits, "stable": stable, "R": R, "best": best, "top": top, "n_fit": len(fit), "n_viable": len(viable), "has_flat_base": bool(ok),
            "bed_ok": bool(best["bed_contact_mm2"] >= printer.min_bed_contact)}


# --------------------------------------------------------------------------------------------------------------------
# cutting with dovetail joints
# --------------------------------------------------------------------------------------------------------------------


def _box_sd(qx, qy):
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)


def _tab_sd(u: np.ndarray, s: np.ndarray, pitch: float, j: JointSpec) -> np.ndarray:
    """Signed distance (negative inside) of the periodic tab pattern: u along the length from the cut, s along the cut."""
    sp = ((s + 0.5 * pitch) % pitch) - 0.5 * pitch
    d, r = j.depth, j.head_radius
    sd_c = np.hypot(u - d, sp) - r
    cu, hu = 0.5 * (d - 2.0), 0.5 * (d + 2.0)
    sd_r = _box_sd(np.abs(u - cu) - hu, np.abs(sp) - 0.5 * j.neck)
    return np.minimum(sd_c, sd_r)


def _ring_s(model: ShoeModel, joint: JointSpec) -> tuple[np.ndarray, float]:
    g = model.grid
    yc = model.prof["ring_y"].astype(np.float32)[:, None, None]
    zc = model.prof["ring_z"].astype(np.float32)[:, None, None]
    theta = np.arctan2(g.Z() - zc, g.Y() - yc)
    n = max(int(round(2 * np.pi * joint.ring_radius / joint.pitch)), 3)
    return (theta * np.float32(joint.ring_radius)).astype(np.float32), 2 * np.pi * joint.ring_radius / n


def cut_body(model: ShoeModel, body: str, cuts: list[float], joint: JointSpec) -> list[np.ndarray]:
    """Fields of the pieces of ``body`` cut at x = ``cuts`` (ascending) with dovetail joints. Rear pieces carry the tabs."""
    parent = model.fields[body]
    if not cuts:
        return [parent]
    g = model.grid
    xs = g.x.astype(np.float32)
    if body == "upper":
        s_full, pitch = _ring_s(model, joint)
    else:
        s_full = (g.Y() - np.float32(0.5 * (model.profiles.y_lo.mean() + model.profiles.y_hi.mean()))) * np.ones((1, 1, g.shape[2]), np.float32)
        pitch = joint.pitch
    pieces = []
    rest = parent
    reach = joint.depth + joint.head_radius + joint.gap + 3.0
    for c in cuts:
        u = xs - np.float32(c)
        A = np.maximum(rest, u[:, None, None])
        B = np.maximum(rest, -u[:, None, None])
        sl = np.nonzero((u > -3.0) & (u < reach))[0]
        i0, i1 = sl[0], sl[-1] + 1
        s_slab = s_full[i0:i1] if s_full.shape[0] > 1 else s_full
        sd_tab = _tab_sd(u[i0:i1, None, None], s_slab, pitch, joint).astype(np.float32)
        A[i0:i1] = np.maximum(rest[i0:i1], np.minimum(u[i0:i1, None, None], sd_tab))
        B[i0:i1] = np.maximum(rest[i0:i1], np.maximum(-u[i0:i1, None, None], np.float32(joint.gap) - sd_tab))
        pieces.append(A)
        rest = B
    pieces.append(rest)
    return pieces


# --------------------------------------------------------------------------------------------------------------------
# planning
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Piece:
    name: str
    body: str
    index: int
    V: np.ndarray
    F: np.ndarray
    R: np.ndarray | None = None
    orient: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


@dataclass
class PrintPlan:
    pieces: list
    plates: list
    cuts: dict
    study: dict
    printer: PrinterSpec
    joint: JointSpec
    slicer: SlicerProfile


def _clip_piece(V, F, x0, x1):
    c = V[F].mean(axis=1)[:, 0]
    return F[(c >= x0) & (c <= x1)]


def _candidate_cut_sets(x0: float, x1: float, n: int, window: tuple, step: float) -> list[list[float]]:
    L = x1 - x0
    if n == 1:
        return [[x0 + f * L] for f in np.arange(window[0], window[1] + 1e-9, step / L)]
    out = []
    w = np.linspace(window[0], window[1], 4)
    w1 = (np.linspace(0.30, 0.42, 3) if n == 2 else w)
    w2 = np.linspace(0.62, 0.76, 3)
    for a in w1:
        for b in w2:
            out.append([x0 + a * L, x0 + b * L])
    return out


def plan_cuts(
    V: np.ndarray, F: np.ndarray, printer: PrinterSpec, joint: JointSpec, window=(0.42, 0.68), max_cuts: int = 2, step: float = 6.0, keep_away=None,
    extra_up=(), bed_tol: float = 0.4,
) -> dict:
    """Fewest cuts such that every piece fits the volume *and* stands on a stable base, with the cut positions that minimise the
    total overhang. ``keep_away`` (optional list of x) pushes the cuts at least 15 mm away from the cuts of another body
    (staggered seams). When no cut set up to ``max_cuts`` gives stable pieces, the fewest cuts whose pieces merely fit are
    returned with ``stable = False``."""
    x0, x1 = float(V[:, 0].min()), float(V[:, 0].max())
    reach = joint.depth + joint.head_radius + joint.gap
    study = []
    relaxed = None
    for n in range(0, max_cuts + 1):
        sets = [[]] if n == 0 else _candidate_cut_sets(x0, x1, n, window, step)
        best = best_relaxed = None
        n_fit = n_stable = 0
        for cuts in sets:
            if keep_away is not None and any(abs(c - k) < 15.0 for c in cuts for k in keep_away):
                continue
            edges = [x0 - 1.0] + list(cuts) + [x1 + 1.0]
            res, tot, ok_fit, ok_stable = [], 0.0, True, True
            for i in range(len(edges) - 1):
                a = edges[i]
                b = edges[i + 1] + (reach if i < len(cuts) else 0.0)
                Fi = _clip_piece(V, F, a, b)
                if len(Fi) < 50:
                    ok_fit = ok_stable = False
                    break
                used = np.unique(Fi)
                Vi = V[used]
                remap = -np.ones(len(V), np.int64)
                remap[used] = np.arange(len(used))
                r = orientation_search(Vi, remap[Fi], printer, extra_up=extra_up, bed_tol=bed_tol)
                res.append(r)
                ok_stable &= r["fits"]
                ok_fit &= r["fits"] or r["n_fit"] > 0
                tot += r["best"]["overhang_mm2"]
            if ok_fit:
                n_fit += 1
                if best_relaxed is None or tot < best_relaxed[0]:
                    best_relaxed = (tot, cuts)
            if ok_stable:
                n_stable += 1
                if best is None or tot < best[0]:
                    best = (tot, cuts)
        study.append({"cuts": n, "feasible_sets": n_stable, "fit_sets": n_fit, "best_cuts": None if best is None else [float(c) for c in best[1]],
                      "overhang_mm2": None if best is None else float(best[0])})
        if best is not None:
            return {"cuts": [float(c) for c in best[1]], "study": study, "extent": [x0, x1], "stable": True}
        if relaxed is None and best_relaxed is not None:
            relaxed = best_relaxed
    if relaxed is not None:
        return {"cuts": [float(c) for c in relaxed[1]], "study": study, "extent": [x0, x1], "stable": False}
    return {"cuts": None, "study": study, "extent": [x0, x1], "stable": False}


def estimate_print(piece_V, piece_F, field_piece, grid, body_x: tuple, slicer: SlicerProfile, body: str) -> dict:
    """Mass and print-time order of magnitude of one piece. Skin = walls/top/bottom layers at 100 %; the interior of the sole
    follows the gyroid density of its zone; the shell is treated as solid."""
    h = grid.h
    skin = (slicer.wall_loops_sole if body == "sole" else slicer.wall_loops_upper) * slicer.line_width
    N, A = face_normals_areas(piece_V, piece_F)
    xc = piece_V[piece_F].mean(axis=1)[:, 0]
    solid = field_piece < 0
    x = grid.x
    vol_total = float(solid.sum() * h**3)
    mass = 0.0
    extruded = 0.0
    zones = {}
    if body == "sole":
        x0, x1 = body_x
        for name, (a, b, dens) in slicer.zones.items():
            xa, xb = x0 + a * (x1 - x0), x0 + b * (x1 - x0)
            ix = (x >= xa) & (x < xb + (1e-6 if b < 1.0 else 1e9))
            v = float(solid[ix].sum() * h**3)
            ar = float(A[(xc >= xa) & (xc < xb)].sum()) if v > 0 else 0.0
            vs = min(ar * skin, v)
            ext = vs + dens / 100.0 * (v - vs)
            zones[name] = {"volume_cm3": v / 1e3, "skin_cm3": vs / 1e3, "infill_percent": dens, "extruded_cm3": ext / 1e3}
            extruded += ext
    else:
        extruded = vol_total
    mass = extruded / 1e3 * slicer.density
    hours = extruded / (0.6 * slicer.max_volumetric_speed) / 3600.0
    return {"volume_cm3": vol_total / 1e3, "extruded_cm3": extruded / 1e3, "mass_g": mass, "print_hours_rough": hours, "zones": zones}


def pack_plates(pieces: list, printer: PrinterSpec) -> list:
    """Shelf packing of the oriented footprints (bounding boxes) onto plates; returns [[(piece index, x, y), …], …]."""
    usable = printer.usable
    items = []
    for k, p in enumerate(pieces):
        ext = p.orient["extent_xy"]
        items.append((k, float(ext[0]), float(ext[1])))
    items.sort(key=lambda t: -t[1] * t[2])
    plates: list = []
    gap = 6.0
    for k, w, d in items:
        placed = False
        for plate in plates:
            for row in plate["rows"]:
                if row["h"] >= d and row["x"] + w <= usable[0]:
                    plate["items"].append((k, row["x"], row["y"]))
                    row["x"] += w + gap
                    placed = True
                    break
            if placed:
                break
            ymax = sum(r["h"] + gap for r in plate["rows"])
            if ymax + d <= usable[1] and w <= usable[0]:
                plate["rows"].append({"x": w + gap, "y": ymax, "h": d})
                plate["items"].append((k, 0.0, ymax))
                placed = True
                break
        if not placed:
            plates.append({"rows": [{"x": w + gap, "y": 0.0, "h": d}], "items": [(k, 0.0, 0.0)]})
    return [pl["items"] for pl in plates]


def make_print_plan(
    model: ShoeModel, printer: PrinterSpec | None = None, joint: JointSpec | None = None, slicer: SlicerProfile | None = None,
    max_cuts: int = 2, min_volume: float = 20.0, checks: bool = True,
) -> PrintPlan:
    printer = printer or PrinterSpec()
    joint = joint or JointSpec()
    slicer = slicer or SlicerProfile()
    bed_tol = 0.4 + 0.5 * model.grid.h  # faces of a flat cut deviate from the plane by up to about half a node spacing (marching cubes)
    full = {b: march(model.fields[b], model.grid, 0.0, min_volume) for b in ("sole", "upper")}
    cut_study = {}
    cuts = {}
    stable = {}
    for body, window in (("sole", (0.42, 0.68)), ("upper", (0.45, 0.72))):
        V, F = full[body]
        r = plan_cuts(V, F, printer, joint, window, max_cuts, keep_away=cuts.get("sole") if body == "upper" else None, extra_up=[model.base_up(body)], bed_tol=bed_tol)
        cut_study[body] = r["study"]
        stable[body] = r["stable"]
        if r["cuts"] is None:
            raise RuntimeError(f"{body}: no cut set with ≤ {max_cuts} cuts fits the build volume: {r['study']}")
        cuts[body] = r["cuts"]
    pieces = []
    samples = model.lattice.surface_grid(2400, 3000).reshape(-1, 3)  # ≈ 0.1–0.15 mm apart: the nearest-sample distance is then a distance to the surface
    for body in ("sole", "upper"):
        fields = cut_body(model, body, cuts[body], joint)
        x0, x1 = float(full[body][0][:, 0].min()), float(full[body][0][:, 0].max())
        for i, fld in enumerate(fields):
            V, F = march(fld, model.grid, 0.0, min_volume, min_rel_volume=0.01)  # a sliver cut off the main body cannot be printed
            name = body if len(fields) == 1 else f"{body}_{i + 1}"
            p = Piece(name, body, i, V, F)
            p.orient = orientation_search(V, F, printer, extra_up=[model.base_up(body)], bed_tol=bed_tol)
            p.R = p.orient["R"]
            p.orient["extent_xy"] = p.orient["best"]["extent_xy"]
            p.info = {"mesh": mesh_report(V, F), "estimate": estimate_print(V, F, fld, model.grid, (x0, x1), slicer, body)}
            if checks:
                p.info["self_intersections"] = self_intersections(V, F)
                p.info["wall"] = wall_thickness(V, F, fld, model.grid, slicer.min_wall)
                if body == "upper":
                    p.info["cavity"] = cavity_deviation(V, model.sd_last, model.grid, samples, max_sd=0.6 * model.grid.h)
            pieces.append(p)
    plates = pack_plates(pieces, printer)
    plan = PrintPlan(pieces, plates, cuts, cut_study, printer, joint, slicer)
    plan.stable = stable  # type: ignore[attr-defined]
    return plan


def placed_vertices(p: Piece, printer: PrinterSpec, offset_xy=(0.0, 0.0)) -> np.ndarray:
    """Piece vertices in print pose: rotated, min z on the plate, bounding box lower-left corner at ``offset_xy`` + margin."""
    Q = p.V @ p.R.T
    lo = Q.min(0)
    Q = Q - lo + np.array([printer.margin + offset_xy[0], printer.margin + offset_xy[1], 0.0])
    return Q
