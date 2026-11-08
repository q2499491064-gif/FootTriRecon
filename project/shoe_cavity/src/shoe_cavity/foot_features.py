"""Foot features and key cross-sections (independent implementation of the part-1 definitions, spec v2.2).

The measurement itself lives in ``foot_measure`` (definition version ``SPEC_VERSION``); this module is the interface of
the rest of the package: canonical frame, ``align_foot`` / ``canonicalize`` and ``extract_features`` → ``FootFeatures``.

Canonical foot frame (``canonicalize`` produces it, ``extract_features`` accepts any pose):

* **left-foot orientation**: x runs along the foot axis (pternion → second toe tip) from the pternion (x = 0) towards the
  toes, y points to the left of the direction of travel (= lateral for a left foot, so medial is −y), z is up with the
  floor at z = 0. Right feet are mirrored to this orientation (recorded in ``FootFrame`` so results can be mirrored back).
  Units: millimetres.

Definitions (u = x / FL, spec v2.2; everything below the plantar contact height + 0.40 FL; see ``foot_measure``):

* FL   pternion (first minimum of the rear contour) → longest toe tip, along the axis pternion → 2nd toe tip;
* FW   caliper width: medial minus lateral outline extreme in the windows u ∈ [0.55, 0.95] / [0.50, 0.90];
* BG   girth of the vertical plane through the points of maximum medial / lateral extent of the sections at the GB/T 3293
       stations u = 0.725 (first metatarsophalangeal) and u = 0.635 (fifth); BW = their distance across the axis;
* IG, IH  hand-measure proxy: girth / height of the vertical section at u = 0.50;
* IG_GB   GB instep girth ("跗围"): plane through the floor line at the waist (u = 0.41) and the highest point of the
          section at u = 0.553, tilted ≈ 30° forward; in-plane (l, w) coordinates;
* HW   width of the section at u = 0.16 for 1 mm ≤ z ≤ 25 mm;  AL arch length (diagnostic only);
* girth = convex-hull perimeter of the section points plus the ground projection of the *plantar-contact* points (a
  taut tape bridges the arch; spec 6.2); ``BG_allproj`` is the ball girth with every point projected (v2 rule, diagnostic:
  the upper bound when the tissue below the widest points spreads onto the floor under load); sections at every 5 % of FL
  (0 % / 100 % at u = 0.02 / 0.98);
* height measures for the cavity height bands (part 2): TH height of the section at u = 0.90, BH height of the ball
  section, HPH heel point height = middle of the heights where the rear contour lies within 2 mm of its rearmost value.

``features.planes`` holds every measuring plane (origin, normal) in the canonical frame: the last is measured in the same
planes (``last_metrics``; as a closed ring, so its girth is the plain hull perimeter) so that last − foot is the allowance at
the same place. ``features.floor_zone`` is the comparison-option zone rule of the foot's girth (None by default; never
applied to the last).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .foot_measure import (
    DEFAULT_PARAMS,
    END_PROXY,
    GRID_STATIONS_PCT,
    SPEC_VERSION,
    FootFrame,
    MeasureParams,
    Measurement,
    fit_axis,
    frame_from_fit,
    measure_foot,
    measurement_points,
    second_toe_flags,
    station_u,
)
from .sections import SectionMetrics

__all__ = [
    "END_PROXY",
    "GRID_STATIONS_PCT",
    "SPEC_STATIONS_PCT",
    "SPEC_VERSION",
    "FootFeatures",
    "FootFrame",
    "align_foot",
    "canonicalize",
    "extract_features",
    "station_u",
]

SPEC_STATIONS_PCT = (0, 20, 40, 60, 80, 100)
TOE_U = DEFAULT_PARAMS.u_toe  # toe height: section height at this fraction of the length


# --------------------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------------------


def align_foot(V: np.ndarray, F: np.ndarray, footedness: str | None = "left", floor: str = "given"):
    """Bring a foot scan/model (mm, arbitrary yaw/position) into the canonical frame.

    ``floor="given"``: z = 0 is the floor (typical for the paper board / Foot3D multiview scans);
    ``floor="lowest"``: shift so that the lowest vertex is at z = 0. The axis iteration is that of the spec (pternion,
    longest toe, second toe by the two-level rule (spec v2.4), medial side from ``footedness`` with the toe-line and arch-gap
    checks; ``None`` infers it). Returns (V_canonical, FootFrame, info) with ``info["flags"]`` (e.g. ``toe2_window``,
    ``axis_not_converged``), ``info["iterations"]`` and ``info["axis_deg"]``. The vertices are returned unclipped.
    """
    V = np.asarray(V, float).copy()
    if floor == "lowest":
        V[:, 2] -= V[:, 2].min()
    p = DEFAULT_PARAMS
    _, P, z_c, _, _ = measurement_points(V, F, p)
    fit = fit_axis(P, P[:, 2] - z_c, footedness, p, float(np.ptp(V[np.unique(np.asarray(F).ravel()), :2], axis=0).max()))
    frame = frame_from_fit(P, fit)
    lm = fit.pass_
    flags = list(fit.flags) + ([lm.heel_flag] if lm.heel_flag else []) + second_toe_flags(lm, p)
    info = {"flags": sorted(set(flags)), "iterations": fit.iterations, "axis_deg": float(np.degrees(np.arctan2(fit.ax[1], fit.ax[0]))), "toe2_method": lm.how}
    return frame.apply(V), frame, info


def canonicalize(V: np.ndarray, F: np.ndarray, footedness: str | None = "left", floor: str = "given"):
    """world mesh → canonical mesh (mirrors right feet, flipping the winding). Returns (V, F, frame, info)."""
    Vc, frame, info = align_foot(V, F, footedness, floor)
    Fc = F[:, ::-1].copy() if frame.mirrored else F.copy()
    return Vc, Fc, frame, info


# --------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------


@dataclass
class FootFeatures:
    FL: float
    FW: float
    FWd: float
    FBmax: float
    BG: float
    IG: float
    IH: float
    AL: float
    HW: float
    landmarks: dict
    sections: dict  # percent (float) → SectionMetrics
    ball_section: SectionMetrics | None
    flags: list = field(default_factory=list)
    TH: float = float("nan")  # height of the section at u = 0.90
    BH: float = float("nan")  # ball-section height
    HPH: float = float("nan")  # heel point height (middle of the 2 mm band of the rear contour)
    BW: float = float("nan")  # basic width: distance across the axis of the two GB station points
    IG_GB: float = float("nan")  # GB instep girth (oblique plane through the waist and the anterior tarsal station)
    BG_allproj: float = float("nan")  # diagnostic: the ball girth under the v2 rule (every section point projected)
    planes: dict = field(default_factory=dict)  # measuring planes {name: {"origin", "normal"}}, canonical frame
    floor_zone: dict | None = None  # girth floor rule by zone {"u_lo", "u_hi"}; None: contact points only (v2.2 default)
    qc: dict = field(default_factory=dict)
    axis_deg: float = 0.0
    version: str = SPEC_VERSION
    frame: FootFrame | None = None  # input pose → canonical (identity-like if the input was canonical)

    def key_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in ("FL", "FW", "FWd", "FBmax", "BG", "BW", "IG", "IG_GB", "IH", "AL", "HW")}

    def diagnostics(self) -> dict:
        """Diagnostic values that are not evidence and not constrained (the finite ones)."""
        return {k: float(getattr(self, k)) for k in ("BG_allproj",) if np.isfinite(getattr(self, k))}

    def height_dict(self) -> dict:
        """Optional height measures TH, BH, HPH (only the finite ones)."""
        return {k: float(getattr(self, k)) for k in ("TH", "BH", "HPH") if np.isfinite(getattr(self, k))}

    def section_arrays(self, pcts=None) -> dict:
        pcts = sorted(self.sections) if pcts is None else list(pcts)
        g = lambda f: np.array([getattr(self.sections[p], f) for p in pcts], float)  # noqa: E731
        return {"pct": np.array(pcts, float), "x": g("x"), "width": g("width"), "height": g("height"), "girth": g("girth"), "R_top": g("R_top")}


def features_from_measurement(ms: Measurement) -> FootFeatures:
    v = ms.values
    return FootFeatures(
        FL=v["FL"], FW=v["FW"], FWd=v["FWd"], FBmax=v["FBmax"], BG=v["BG"], IG=v["IG"], IH=v["IH"], AL=v["AL"], HW=v["HW"],
        landmarks=ms.landmarks, sections=ms.sections, ball_section=ms.ball_section, flags=list(ms.flags),
        TH=v["TH"], BH=v["BH"], HPH=v["HPH"], BW=v["BW"], IG_GB=v["IG_GB"], BG_allproj=v["BG_allproj"], planes=ms.planes, floor_zone=ms.floor_zone, qc=ms.qc,
        axis_deg=ms.axis_deg, version=ms.version, frame=ms.frame,
    )


def extract_features(
    V: np.ndarray, F: np.ndarray, stations_pct=GRID_STATIONS_PCT, toe_u: float | None = None, footedness: str | None = "left",
    params: MeasureParams | None = None, axis: str = "fit",
) -> FootFeatures:
    """Features of a foot mesh. The mesh is normally in the canonical frame (``canonicalize``; left-foot orientation, so
    ``footedness="left"``) but any pose works: the measurement re-derives its own axis, and landmarks / planes are
    reported in the canonical frame of that measurement (``features.frame`` maps the input into it). ``axis="given"``
    takes the mesh's +x axis as the foot axis instead of iterating it from the second toe (development feet built in the
    canonical frame, axes supplied by part 1)."""
    p = params or DEFAULT_PARAMS
    if toe_u is not None and toe_u != p.u_toe:
        p = replace(p, u_toe=float(toe_u))
    return features_from_measurement(measure_foot(V, F, footedness, p, stations_pct, axis=axis))
