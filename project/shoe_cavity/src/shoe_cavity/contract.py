"""File contract between part 1 (foot reconstruction) and part 2 (shoe cavity).

A *foot input* is a directory::

    foot_input/
      foot_mm.obj            triangle mesh in millimetres; floor z = 0 (world frame or canonical frame)
      foot_measure.json      measured key dimensions (+ sections, landmarks, axis, footedness)
      foot_uncertainty.json  uncertainty of the *measured* values (bias, std, correlation, samples)

``foot_measure.json`` (part-1 measurement, definition version ``spec_version`` = "spec-v2.4" or "spec-v2.5" — the definitions are in
``foot_measure``; units mm / degrees)::

    {"spec_version": "spec-v2.4",              # definition version of every number in the file (legacy alias: "version")
     "units": "mm", "footedness": "left"|"right",
     "frame": "world"|"canonical",             # frame of foot_mm.obj
     "FL": .., "FW": .., "BG": .., "IG": .., "IH": .., "HW": ..,      # required
     "BW": .., "IG_GB": ..,                                           # optional, uncertain (v2.2)
     "TH": .., "BH": .., "HPH": ..,                                   # optional, uncertain (heights, v2.2)
     "FWd":.., "FBmax":.., "AL":.., "AHI":.., "BG_allproj":..,        # optional diagnostics (BG_allproj: v2 rule, all projected)
     "floor_zone": null | {"u_lo": 0.25, "u_hi": 0.60, ..},            # comparison option of part 1 (default null); not used for the last
     "planes": {"ball": {"origin":[x,y,z], "normal":[nx,ny,nz]}, "ig_gb": {..}, "m1_station": {..}, "m5_station": {..},
                "50": {..}, "heel": {..}, "th": {..}},                # required: the foot's measuring planes, in the frame of ``frame``
     "sections": {"0": {"width":.., "height":.., "girth":.., "R_top":..}, "20": {...}, ...},  # optional
     "landmarks": {"pternion":[x,y,z], "acropodion":[..], "M1":[..], "M5":[..], ..},         # optional
     "axis": {"origin":[x,y,z], "direction":[dx,dy,0]},   # world frame, toe direction; required for frame "world"
     "qc": {"flags": [], "floor_offset": z_c}}   # z_c: plantar contact height (> 0 floats above the floor, < 0 sunk in)

Required fields (a missing one blocks the case): ``spec_version`` (or ``version``), ``units``, ``footedness``, ``frame``,
``planes``, and ``axis`` for the world frame. ``spec_version`` is compared with the definition version of this package's own
measurement (``foot_measure.SPEC_VERSION``): older than spec-v2.4 blocks (the second-toe rule changed, FL and the axis are not
comparable); v2.4 and v2.5 are accepted against each other (``quality.COMPATIBLE_SPECS``: v2.5 differs only in flagged meshes), any other
difference warns.

Quality flags (``qc.flags``), the floor offset and the uncertainty provenance go through ``quality`` (rules P4): every flag is
*blocked* (no design from this case, ``ContractBlocked``), *warned* (design made, the flag travels with the result, a σ term is
added: ``extra_sigma`` of the uncertainty model) or *ignored* (logged). ``load_foot_input(..., mode="development" | "print")``
selects the path: ``footedness_inferred``, ``provenance = dev_estimate`` and a missing uncertainty file warn on the development
path and block on the print path (a physical shoe). A mesh that floats more than 3 mm above the floor, or sinks more than 2 mm into
it, blocks; 2–3 mm warns and raises σ_ground to |z_c|.

An optional quantity may be ``null`` (undefined for this foot, e.g. HPH when the heel band is open) and counts as absent: the
loader drops it from the measure and from the uncertainty model (a warning says so).
BW (basic width) and IG_GB (GB instep girth) replace FW and IG in the width and instep bands (a missing BW → FW is used;
a missing IG_GB → the instep band is skipped: IG is the hand-measure proxy and is not compared with the last). TH, BH and
HPH are the height measures of the cavity height bands (TH and BH are reported, HPH is a tight-side constraint). ``planes``
are the planes the last is measured in (``last_metrics.FootPlanes``); they are required. The planes that depend on the foot's
shape (``ball``, and ``ig_gb`` when IG_GB is present) must be in the file (a missing one blocks); the vertical station planes
(m1_station, m5_station, 50, heel, th) sit at fixed fractions of FL along the axis and are completed from FL when absent
(exact, the result says so). Nominal planes of a whole foot exist only for hand-built ``FootTargets`` (tests, the template last).

``frame == "canonical"``: pternion at x = 0, toe towards +x, left-foot orientation (a right foot
is mirrored), floor z = 0 — see ``foot_features``. In the ``world`` frame the loader brings the
mesh to the canonical frame, using ``axis`` + ``landmarks.pternion`` when present, otherwise the
aligner of ``foot_features``. ``planes`` are given in the frame the file declares (``frame``) and the loader brings
them to the canonical frame together with the mesh (``FootInput.measure["planes"]`` is canonical; the file's own planes
are kept as ``planes_input``); ``landmarks`` and ``axis`` are never used after the frame is fixed.

Frame check: the design takes x = 0 as the foot's pternion, whichever way the frame came about. ``load_foot_input`` therefore lets the
built-in aligner find the pternion and the axis on the same mesh and **warns** (nothing else changes) when the frame in use — the file's
``landmarks.pternion`` + ``axis`` of a world input, or the origin and the +x axis of a declared canonical input — differs from it by more than
``PTERNION_TOL_MM`` (position, in the floor plane) or ``AXIS_TOL_DEG`` (the axis only when the aligner does not flag its own axis as uncertain:
``axis_reference_uncertain``). A rigid shift of the foot along the axis is harmless when the pternion
is the mesh's own (the aligner finds it again); a pternion from another source (photo measurement, scan frame) puts the foot that much off
the nominal seat in the last (toe room changes by the same amount, the stations completed from FL sit off the anatomy).

File contract version 1.1 (``contract_version`` = "foot-input-v1.1" in ``foot_measure.json``, ``version`` = "uncertainty-v1.1" in
``foot_uncertainty.json``; an absent ``contract_version`` is the first contract, v1; ``spec_version`` is the definition version and does not change).
It adds, all optional and backward compatible, the block ``girth_estimates`` to ``foot_measure.json``::

    "girth_estimates": {"model": "uq-fbw-m1", "includes_intrinsics": false,       # the σ below has no camera-intrinsics (fx) term
        "BG":    {"value": Ĝ, "std": σ, "bias": 0.0, "source": "b4_regression", "inputs": {..}, "flags": [..]},   # σ without the ground term
        "IG_GB": {...},
        "corr":  {"BG,IG_GB": .., "BG,FL": .., "BG,FW": .., "IG_GB,FL": .., "IG_GB,FW": ..},   # correlations of the errors, optional
        "planes": {"ball": {"origin": .., "normal": ..}, "ig_gb": {..}}}           # the planes B4 measured the section width and height in, optional

and ``std_source_kind`` (quantity → ``"b4"`` | ``"table"`` | ``"regression"`` | ``"assumed"``: where the σ comes from) to ``foot_uncertainty.json``. BG and
IG_GB of the girth route are the regression centre Ĝ of the B4 section width and height (UQ model), not the girth measured on the mesh: the MVP's girth
soft constraint did not pass the E1 criteria, so the mesh gives the shape and the numbers come from the block. The top-level BG and IG_GB of the file stay
the values measured on the mesh. ``load_foot_input(..., girth_source="estimate")`` (the default) puts the block into the input: ``measure["BG"]`` /
``["IG_GB"]`` are Ĝ (the mesh values are kept as ``measure["mesh_values"]``), the two rows of the uncertainty model take the block's std, bias and
correlations (the ground term is added as for every quantity; the fx term for IG_GB unless ``includes_intrinsics``), the measuring planes of the block
replace the mesh's two planes, and ``FootInput.girth`` reports the difference mesh − Ĝ with its sign (no gate on it). A quantity without an estimate
keeps its mesh number: a warning on the development path, a block on the print path (so does a plane flagged ``station_empty`` or
``height_null_contour_truncated``: it has no estimate, whatever the block carries for it). ``girth_source="mesh"`` keeps the mesh numbers (the comparison route;
a block on the print path). The 1 mm consistency check below compares the loader's re-measurement of the mesh with the file's mesh values, as before.
What the girth rows of the input are built on is labelled ``measure["girth_source"]`` (per quantity ``FootInput.girth["sources"]``; decision thread 2026-10-19):
``"estimate"`` (the block), ``"mesh_table_sigma"`` (no estimate, the mesh number with a σ the file declares as ``"table"``: a development fallback, its design
numbers are not quoted as design results), ``"mesh"`` (the control route, or a σ of unknown origin) or ``"mixed"`` (the two girths differ).

``foot_uncertainty.json``::

    {"version": "uncertainty-v1" | "uncertainty-v1.1", "source": "assumed-dev"|"part1-mc"|..,
     "provenance": "measured"|"dev_estimate",  # a development estimate (assumed σ) is no basis for a printed shoe
     "spec_version": "spec-v2.4",              # optional: definition version the errors were estimated for
     "quantities": ["FL","FW","BG","IG","IH","HW"],
     "bias": {"FL": 0.0, ...},      # measured − true; true value = measured − bias
     "std":  {"FL": 1.2, ...},      # standard deviation of the error (mm)
     "corr": [[1, .5, ...], ...],   # K × K  (or "cov": K × K in mm²)
     "samples": {"quantities": [...], "values": [[...], ...]}   # optional posterior samples of TRUE values
     "components": ["pose", "triangulation", "intrinsics", ...],   # the error sources Σ is made of (part 1, E1)
     "std_source": {"FL": "b4 constrained (model, k=1)", "IG_GB": "assumed ..", ..},   # optional: where the σ of each quantity comes from (text)
     "std_source_kind": {"FL": "b4", "BG": "regression", "IH": "table", "IG": "assumed", ..},   # v1.1, optional: the same as an enum
     "sigma_ground": {"value": 0.4, "coefficients": {"BG": 2.0, "IG": 2.0, "IH": 1.0, ..},   # optional, mm
                      "source": "placeholder: sigma_plane, pending the per-group part-1 Monte Carlo"},
     "notes": "..."}

``sigma_ground`` is the standard deviation of the common ground / paper-plane height error, i.e. of the height of the
reconstruction relative to the paper surface (σ_plane: the triangulation Monte Carlo of the part-1 B2 calibration gives
0.035–0.14 mm, which covers the triangulation only). The contract value is max(per-group σ_plane, 0.4 mm): the paper's
flatness, thickness and contact deformation are 0.1–0.4 mm each and are not in the Monte Carlo, so the loader raises a smaller
file value (or a missing block) to 0.4 mm (``quality.GROUND_SIGMA_FLOOR``). It is NOT the standard deviation of the
camera-to-plane distance that the C5 contact tolerance uses (0.76–1.89 mm), and it does not carry the camera-intrinsics
error: an fx error (±1 % → FL 0.30, FW 0.24, IG_GB 0.52 mm) is its own budget item (``quality.SIGMA_TERMS["intrinsics"]``).
``components`` is the list of the components Σ is made of (names, or an object keyed by name; the part-1 E1 file lists them,
the shared intrinsics component included). **A file that declares a component whose name starts with "intrinsics" carries the
fx error in its Σ; a file that does not (a development estimate, any provenance, a file without a ``components`` list) gets the
term from the loader, as does a missing file.** The declaration is written once for the whole file, but only some σ contain the
fx term. Where the file gives ``std_source_kind`` (v1.1) or ``std_source`` per quantity, the loader reads the declaration per quantity: a quantity
of kind "b4" or whose source text starts with "b4" (the direct measurement, whose σ has its own fx term; a quantity that "follows" a B4 quantity, e.g.
"FW (BW follows FW)", counts too) carries it and is left alone; every other quantity (a table, a regression, the assumed development σ) gets the
term from the loader (``UncertaintyModel.carries_intrinsics``; the kind wins over the text where both are given). Without either the declaration holds
for every quantity; the girth estimates say for themselves whether their σ has the fx term (``includes_intrinsics``).
Heights are measured from the scene floor z = 0, so an error g of the
floor level shifts the heights (IH, TH, BH, HPH) by ≈ 1·g and the girths (convex hull incl. the ground projection) by ≈ 2·g
(part-1 spec v2.2, 6.4; the oblique GB instep girth by 1.9·g (measured by part 1; 2/cos 30° ≈ 2.3 is the upper bound); HW by ≈ 0.15·g). It adds the variance (c_k σ_ground)² to quantity k and the covariance
c_k c_l σ_ground² between the quantities that share it; ``std`` / ``corr`` in the file describe the error *without*
this term, the loader adds it (``UncertaintyModel.cov_total``).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .foot_features import SPEC_VERSION, FootFeatures, FootFrame, align_foot, extract_features, features_from_measurement
from .foot_measure import measure_foot
from .meshio import is_watertight, read_obj, write_obj
from .quality import B4_SOURCE, GIRTH_QUANTITIES, GIRTH_SOURCES, GROUND_SIGMA_FLOOR, INTRINSICS_COMPONENT, MODES, SIGMA_TERMS, Disposition, assess, log_ignored, no_estimate_flags

log = logging.getLogger(__name__)

KEY_QUANTITIES = ("FL", "FW", "BG", "IG", "IH", "HW")
OPTIONAL_QUANTITIES = ("FWd", "FBmax", "AL", "AHI")
# diagnostics of the part-1 measurement (not evidence, not constrained, not uncertain quantities): BG_allproj is the ball
# girth under the v2 rule (every section point projected onto the floor); BG_allproj − BG is the sensitivity of BG to the weight
# bearing at the scan
DIAGNOSTIC_QUANTITIES = ("BG_allproj",)
# optional *uncertain* quantities of the part-1 spec v2.2 (absent → the rows that need them are skipped):
# BW basic width (distance across the axis of the GB station points; the width band compares it with the last),
# IG_GB GB instep girth (oblique plane through the waist and the anterior tarsal station), and the height measures
# TH height of the u = 0.90 section, BH height of the ball section, HPH heel point height
V21_QUANTITIES = ("BW", "IG_GB")
HEIGHT_QUANTITIES = ("TH", "BH", "HPH")
UNCERTAIN_OPTIONAL = V21_QUANTITIES + HEIGHT_QUANTITIES
PLAUSIBLE_RANGE = {  # mm — guards against unit mix-ups and index errors
    "FL": (150.0, 350.0),
    "FW": (50.0, 150.0),
    "BG": (150.0, 400.0),
    "IG": (150.0, 400.0),
    "IH": (30.0, 120.0),
    "HW": (30.0, 110.0),
    "BW": (40.0, 140.0),
    "IG_GB": (150.0, 400.0),
    "TH": (8.0, 60.0),
    "BH": (15.0, 90.0),
    "HPH": (5.0, 60.0),
    "BG_allproj": (150.0, 450.0),
}
# development-time assumed measurement standard deviations (mm). FL, FW, BG, IH are the values
# fixed in the part-2 design / task brief; IG, IG_GB and HW were not specified and are set equal to
# the like-natured quantity (girth ← BG, width ← FW, BW ← FW) — explicit assumption, replace when part 1
# provides measured values. The three height measures TH, BH, HPH are set equal to σ(IH) (same assumption).
ASSUMED_SIGMA = {
    "FL": 1.2, "FW": 1.5, "BG": 2.5, "IG": 2.5, "IH": 2.0, "HW": 1.5, "BW": 1.5, "IG_GB": 2.5, "TH": 2.0, "BH": 2.0, "HPH": 2.0,
}
ASSUMED_RHO = 0.5
STD_SOURCE_KINDS = ("b4", "table", "regression", "assumed")  # foot_uncertainty.json ``std_source_kind`` (file contract v1.1)
ESTIMATED_QUANTITIES = GIRTH_QUANTITIES  # the quantities a ``girth_estimates`` block can carry
ESTIMATE_PLANE = {"BG": "ball", "IG_GB": "ig_gb"}  # the measuring plane of each (the key of ``planes``)
ESTIMATE_PLANE_WARN = (10.0, 10.0)  # mm, degrees: a block plane farther from the mesh's plane than this is reported (placeholder: 2 mm moves the base-last girths by ≤ 0.2 mm)
# common ground / paper-plane height error: coefficient of each quantity on the floor-level error g (part-1 spec v2.2
# 6.4, decision thread 2026-10-16): heights ≈ 1, girths ≈ 2 (convex hull incl. the ground projection), HW ≈ 0–0.3
# (midpoint), FL / FW / BW 0. The oblique GB instep girth is measured in the plane's own (l, w) coordinates, so a lifted
# floor shifts each side by up to δ / cos(tilt): 2 / cos 30° ≈ 2.3 is an upper bound (derived by this package); the part-1
# measurement (shifting the ground-truth, COLMAP and FOCUS_SFM meshes by ±2 mm, median) gives 1.9, the same as IG, so 1.9
# is used [learning thread note 2026-10-16]; with σ_ground = 0.4 mm the choice moves the ground term from 0.92 to 0.76 mm.
GROUND_COEFF = {"BG": 2.0, "IG": 2.0, "IG_GB": 1.9, "IH": 1.0, "TH": 1.0, "BH": 1.0, "HPH": 1.0, "HW": 0.15}
GROUND_COEFF_UPPER_BOUND = {"IG_GB": 2.3}  # 2 / cos 30°
GROUND_COEFF_SOURCE = "part-1 spec v2.2 6.4 (BG, IG, heights, HW midpoint of 0–0.3); IG_GB 1.9 measured by part 1 (upper bound 2/cos 30° = 2.3)"
GROUND_SIGMA_PLACEHOLDER = GROUND_SIGMA_FLOOR  # mm, σ_plane placeholder = the floor: σ_ground = max(per-group σ_plane, 0.4 mm)
GROUND_SOURCE_PLACEHOLDER = "placeholder (σ_plane, paper-surface height uncertainty; pending the per-group part-1 Monte Carlo)"


class ContractError(ValueError):
    """Raised when a foot input violates the file contract."""


class ContractBlocked(ContractError):
    """The input is readable but the quality rules (``quality``) forbid a design from it. ``reasons`` are the block-level
    decisions, ``foot_input`` the loaded input (``foot_input.disposition`` has all the decisions)."""

    def __init__(self, reasons, foot_input=None):
        self.reasons = list(reasons)
        self.foot_input = foot_input
        super().__init__("foot input blocked: " + "; ".join(str(r) for r in self.reasons))

    def __reduce__(self):  # survives a process boundary (the default would rebuild it from the message string, one reason per character)
        return (self.__class__, (self.reasons, None))


# --------------------------------------------------------------------------------------
# uncertainty
# --------------------------------------------------------------------------------------


def _component_names(raw) -> tuple | None:
    """The component names of ``foot_uncertainty.json["components"]``: a list of names (or of objects with a ``name``), or an
    object keyed by name. None when the file does not declare any."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return tuple(str(k) for k in raw)
    if isinstance(raw, (list, tuple)):
        names = []
        for c in raw:
            if isinstance(c, dict) and "name" in c:
                names.append(str(c["name"]))
            elif isinstance(c, str):
                names.append(c)
            else:
                raise ContractError(f"foot_uncertainty.json: components must be names or objects with a name, got {c!r}")
        return tuple(names)
    raise ContractError("foot_uncertainty.json: components must be a list of names or an object keyed by name")


def _std_source(raw) -> dict | None:
    """``foot_uncertainty.json["std_source"]``: quantity → where its σ comes from (text). None when the file does not give it."""
    if raw is None:
        return None
    if isinstance(raw, dict) and all(isinstance(v, str) for v in raw.values()):
        return {str(k): v for k, v in raw.items()}
    raise ContractError("foot_uncertainty.json: std_source must be an object quantity → text")


def _std_source_kind(raw) -> dict | None:
    """``foot_uncertainty.json["std_source_kind"]``: quantity → one of ``STD_SOURCE_KINDS``. None when the file does not give it."""
    if raw is None:
        return None
    if isinstance(raw, dict) and all(v in STD_SOURCE_KINDS for v in raw.values()):
        return {str(k): v for k, v in raw.items()}
    raise ContractError(f"foot_uncertainty.json: std_source_kind must be an object quantity → one of {STD_SOURCE_KINDS}")


@dataclass
class UncertaintyModel:
    """Error model of the measured key quantities: measured = true + bias + e,  e ~ (0, Σ)."""

    names: tuple
    bias: np.ndarray
    cov: np.ndarray
    source: str = "assumed-dev"
    samples: np.ndarray | None = None  # (N, K) posterior samples of the TRUE values
    notes: str = ""
    sigma_ground: float = 0.0  # sd of the common ground / paper-plane height error (mm); 0 = none
    ground_coeff: dict | None = None  # quantity → coefficient on the floor-level error (default ``GROUND_COEFF``)
    ground_source: str = ""
    provenance: str | None = None  # "measured" | "dev_estimate" (a development estimate is no basis for a printed shoe)
    spec_version: str | None = None  # definition version the errors were estimated for
    extra_sigma: dict | None = None  # named σ terms added by the quality rules {term: {quantity: sd}}; derived at load, not in the file
    components: tuple | None = None  # names of the error components Σ is made of, as the file declares them (None = not declared)
    std_source: dict | None = None  # quantity → where its σ comes from (free text; "b4 ..." = the direct measurement); None = not given
    version: str | None = None  # the file's own version ("uncertainty-v1" | "uncertainty-v1.1"); None = not given
    std_source_kind: dict | None = None  # quantity → "b4" | "table" | "regression" | "assumed" (v1.1); None = not given
    intrinsics_declared: dict | None = None  # quantity → True / False: the girth estimates say themselves whether their σ has the fx term (set at load, not in the file)

    def __post_init__(self):
        self.names = tuple(self.names)
        self.bias = np.asarray(self.bias, float)
        self.cov = np.asarray(self.cov, float)  # error covariance WITHOUT the common ground term
        self.sigma_ground = float(self.sigma_ground)
        self.ground_coeff = dict(GROUND_COEFF if self.ground_coeff is None else self.ground_coeff)
        self.extra_sigma = {t: dict(v) for t, v in (self.extra_sigma or {}).items()}
        self.components = None if self.components is None else tuple(str(c) for c in self.components)
        self.std_source = None if self.std_source is None else {str(q): str(v) for q, v in self.std_source.items()}
        self.std_source_kind = None if self.std_source_kind is None else {str(q): str(v) for q, v in self.std_source_kind.items()}
        self.intrinsics_declared = {str(q): bool(v) for q, v in (self.intrinsics_declared or {}).items()}
        k = len(self.names)
        if self.bias.shape != (k,) or self.cov.shape != (k, k):
            raise ContractError("uncertainty: bias/cov shapes do not match the quantity list")
        if not np.allclose(self.cov, self.cov.T, atol=1e-9):
            raise ContractError("uncertainty: covariance is not symmetric")
        if np.linalg.eigvalsh(self.cov).min() < -1e-9:
            raise ContractError("uncertainty: covariance is not positive semi-definite")
        if self.sigma_ground < 0.0:
            raise ContractError("uncertainty: sigma_ground must be non-negative")

    @property
    def ground_vector(self) -> np.ndarray:
        """Coefficients of the quantities on the floor-level error (0 for quantities that do not depend on it)."""
        return np.array([float(self.ground_coeff.get(n, 0.0)) for n in self.names])

    @property
    def extra_var(self) -> np.ndarray:
        """Variance per quantity of the σ terms added by the quality rules (independent terms: they add in quadrature)."""
        v = np.zeros(len(self.names))
        for term in self.extra_sigma.values():
            v += np.array([float(term.get(n, 0.0)) ** 2 for n in self.names])
        return v

    @property
    def cov_total(self) -> np.ndarray:
        """Error covariance including the common ground-height term σ_g² c cᵀ and the diagonal σ terms of the quality rules
        (what the optimiser uses)."""
        c = self.ground_vector
        return self.cov + self.sigma_ground**2 * np.outer(c, c) + np.diag(self.extra_var)

    @property
    def std(self) -> np.ndarray:
        """Total standard deviations (ground term included)."""
        return np.sqrt(np.diag(self.cov_total))

    @property
    def corr(self) -> np.ndarray:
        s = self.std
        return self.cov_total / np.outer(s, s)

    @property
    def declares_intrinsics(self) -> bool:
        """The file declares an intrinsics component (a name starting with ``INTRINSICS_COMPONENT``): Σ carries the fx error."""
        return any(c.strip().lower().startswith(INTRINSICS_COMPONENT) for c in (self.components or ()))

    def carries_intrinsics(self, name: str, _depth: int = 0) -> bool:
        """The σ of quantity ``name`` contains the fx error. The girth estimates say for themselves (``intrinsics_declared``). Otherwise: the file declares
        an intrinsics component and, if it gives ``std_source_kind`` or ``std_source``, the quantity's source is the direct measurement (B4: kind "b4", or a
        text starting with "b4") or follows a quantity whose source is (the first word of the text names it: "FW (BW follows FW)"). The kind wins over the
        text. A quantity the source lists do not mention does not carry it."""
        if name in self.intrinsics_declared:
            return self.intrinsics_declared[name]
        if not self.declares_intrinsics:
            return False
        if not self.std_source and not self.std_source_kind:
            return True
        kind = (self.std_source_kind or {}).get(name)
        if kind is not None:
            return kind == "b4"
        src = (self.std_source or {}).get(name)
        if src is None:
            return False
        if src.strip().lower().startswith(B4_SOURCE):
            return True
        head = src.strip().split(" ")[0]
        return _depth < 2 and head in self.names and head != name and self.carries_intrinsics(head, _depth + 1)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def subset(self, names) -> "UncertaintyModel":
        """The model of a subset of the quantities (marginal: rows/columns, bias, posterior-sample columns)."""
        idx = [self.names.index(n) for n in names]

        def keep(d):
            return None if d is None else {q: v for q, v in d.items() if q in names}

        return replace(
            self, names=tuple(names), bias=self.bias[idx], cov=self.cov[np.ix_(idx, idx)], samples=None if self.samples is None else self.samples[:, idx],
            std_source=keep(self.std_source), std_source_kind=keep(self.std_source_kind), intrinsics_declared=keep(self.intrinsics_declared),
        )

    def with_girth_estimates(self, rows: dict, corr: dict | None = None, includes_intrinsics: bool = False) -> tuple["UncertaintyModel", list]:
        """The model with the rows of the girth estimates: ``rows`` = {quantity: {"std", "bias"}} replace the standard deviation and the bias of these
        quantities (their source becomes "regression"; ``includes_intrinsics`` says whether that σ has the fx term), ``corr`` = {(a, b): r} the correlations
        with the other quantities (a pair with a girth quantity that has no row here is skipped: its error is not the estimate's). The ground term stays out
        of ``std`` as always. Posterior samples are dropped (they describe the mesh girths). If the entries do not give a positive semi-definite matrix, the
        entries that are not given are scaled towards 0 as little as needed. Returns (model, notes)."""
        idx = {q: self.names.index(q) for q in rows if q in self.names}
        if not idx:
            return self, []
        notes = []
        sd = np.sqrt(np.diag(self.cov))
        safe = np.where(sd > 0, sd, 1.0)
        C = self.cov / np.outer(safe, safe)
        np.fill_diagonal(C, 1.0)
        bias = self.bias.copy()
        for q, i in idx.items():
            sd[i], bias[i] = float(rows[q]["std"]), float(rows[q]["bias"])
        fixed = np.zeros(C.shape, bool)
        for (a, b), r in (corr or {}).items():
            if a in self.names and b in self.names and all(e in idx or e not in ESTIMATED_QUANTITIES for e in (a, b)):
                i, j = self.names.index(a), self.names.index(b)
                C[i, j] = C[j, i] = float(r)
                fixed[i, j] = fixed[j, i] = True
        cov = C * np.outer(sd, sd)
        if np.linalg.eigvalsh(cov).min() < -1e-9:
            free = ~fixed & ~np.eye(len(sd), dtype=bool)
            C0 = np.where(free, 0.0, C)
            if np.linalg.eigvalsh(C0 * np.outer(sd, sd)).min() < -1e-9:
                raise ContractError("uncertainty: the correlations of girth_estimates are not positive semi-definite among themselves")
            lo, hi = 0.0, 1.0  # the largest factor on the entries that are not given for which the matrix is positive semi-definite
            for _ in range(40):
                mid = (lo + hi) / 2
                if np.linalg.eigvalsh((C0 + mid * (C - C0)) * np.outer(sd, sd)).min() >= -1e-9:
                    lo = mid
                else:
                    hi = mid
            cov = (C0 + lo * (C - C0)) * np.outer(sd, sd)
            notes.append(f"correlations of foot_uncertainty.json that girth_estimates does not give were scaled by {lo:.3f} so that the matrix stays positive semi-definite")
        if self.samples is not None:
            notes.append("posterior samples of foot_uncertainty.json dropped (they describe the mesh girths): the true values are drawn from the covariance")
        text = {q: f"regression: girth_estimates of foot_measure.json (std {rows[q]['std']:.2f} mm)" for q in idx}
        src = None if self.std_source is None else {**self.std_source, **{q: t for q, t in text.items() if not self.std_source.get(q, "").startswith("regression")}}
        kinds = None if self.std_source_kind is None else {**self.std_source_kind, **{q: "regression" for q in idx}}
        decl = {**self.intrinsics_declared, **{q: bool(includes_intrinsics) for q in idx}}
        return replace(self, bias=bias, cov=cov, samples=None, std_source=src, std_source_kind=kinds, intrinsics_declared=decl), notes

    def true_mean(self, measured: dict) -> np.ndarray:
        """Best estimate of the true values: measured − bias."""
        return np.array([measured[n] for n in self.names], float) - self.bias

    def sample_true(self, measured: dict, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """(n, K) samples of the true quantities. Posterior samples if provided (resampled), else Gaussian."""
        rng = rng or np.random.default_rng(0)
        if self.samples is not None:
            x = self.samples[rng.integers(0, len(self.samples), size=n)]
            ev = self.extra_var
            return x + rng.standard_normal(x.shape) * np.sqrt(ev) if ev.any() else x  # the quality-rule σ terms widen the samples
        mu = self.true_mean(measured)
        L = np.linalg.cholesky(self.cov_total + 1e-12 * np.eye(len(mu)))
        return mu + rng.standard_normal((n, len(mu))) @ L.T

    def to_dict(self) -> dict:
        sd = np.sqrt(np.diag(self.cov))  # the file holds the error WITHOUT the ground term (see module doc)
        d = {
            "version": self.version or "uncertainty-v1",
            "source": self.source,
            "quantities": list(self.names),
            "bias": {n: float(b) for n, b in zip(self.names, self.bias)},
            "std": {n: float(x) for n, x in zip(self.names, sd)},
            "corr": (self.cov / np.outer(sd, sd)).tolist(),
            "samples": None,
            "notes": self.notes,
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance
        if self.spec_version is not None:
            d["spec_version"] = self.spec_version
        if self.components is not None:
            d["components"] = list(self.components)
        if self.std_source is not None:
            d["std_source"] = dict(self.std_source)
        if self.std_source_kind is not None:
            d["std_source_kind"] = dict(self.std_source_kind)
        if self.sigma_ground > 0.0 or self.ground_source:
            d["sigma_ground"] = {"value": self.sigma_ground, "coefficients": dict(self.ground_coeff), "source": self.ground_source}
        if self.samples is not None:
            d["samples"] = {"quantities": list(self.names), "values": self.samples.tolist()}
        return d

    @staticmethod
    def from_dict(d: dict) -> "UncertaintyModel":
        try:
            names = list(d["quantities"])
            bias = np.array([float(d.get("bias", {}).get(n, 0.0)) for n in names])
            if "cov" in d:
                cov = np.asarray(d["cov"], float)
            else:
                std = np.array([float(d["std"][n]) for n in names])
                corr = np.asarray(d["corr"], float) if "corr" in d else np.eye(len(names))
                cov = corr * np.outer(std, std)
            samples = None
            sm = d.get("samples")
            if sm:
                sn = list(sm["quantities"])
                arr = np.asarray(sm["values"], float)
                samples = arr[:, [sn.index(n) for n in names]]
        except KeyError as e:  # pragma: no cover - message path
            raise ContractError(f"foot_uncertainty.json: missing field {e}") from e
        sg = d.get("sigma_ground") or {}
        if isinstance(sg, (int, float)):
            sg = {"value": float(sg)}
        return UncertaintyModel(
            names, bias, cov, d.get("source", "unknown"), samples, d.get("notes", ""),
            sigma_ground=float(sg.get("value", 0.0)), ground_coeff=sg.get("coefficients"), ground_source=str(sg.get("source", "")),
            provenance=d.get("provenance"), spec_version=d.get("spec_version"), components=_component_names(d.get("components")),
            std_source=_std_source(d.get("std_source")), version=None if d.get("version") is None else str(d["version"]), std_source_kind=_std_source_kind(d.get("std_source_kind")),
        )


def assumed_uncertainty(
    sigma: dict | None = None, rho: float = ASSUMED_RHO, names=KEY_QUANTITIES, sigma_ground: float = GROUND_SIGMA_PLACEHOLDER
) -> UncertaintyModel:
    """Development-time uncertainty: zero bias, the assumed σ and a constant positive correlation ρ
    (errors of length, width and girth of the same foot share the global scale error), plus the common ground-height
    error ``sigma_ground`` (placeholder value; coefficients ``GROUND_COEFF``: girths ×2, heights ×1) on top of the assumed σ."""
    sig = {**ASSUMED_SIGMA, **(sigma or {})}
    s = np.array([sig[n] for n in names], float)
    corr = np.full((len(names), len(names)), float(rho))
    np.fill_diagonal(corr, 1.0)
    return UncertaintyModel(
        names,
        np.zeros(len(names)),
        corr * np.outer(s, s),
        source="assumed-dev",
        provenance="dev_estimate",
        notes="assumed values: FL/FW/BG/IH from the part-2 design, IG:=IG_GB:=BG, HW:=BW:=FW, TH:=BH:=HPH:=IH sigma; rho constant; "
        "the ground-height term (sigma_ground) is added on top",
        sigma_ground=sigma_ground,
        ground_source=GROUND_SOURCE_PLACEHOLDER if sigma_ground > 0 else "",
    )


# --------------------------------------------------------------------------------------
# measure + foot input
# --------------------------------------------------------------------------------------


def _finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def parse_girth_estimates(m: dict) -> dict | None:
    """The validated ``girth_estimates`` block of a parsed ``foot_measure.json`` (file contract v1.1), or None when the file has none:
    ``{"model", "includes_intrinsics", "rows": {q: {"value", "std", "bias", "source", "flags"}}, "corr": {(a, b): r}, "planes": {tag: {"origin", "normal"}}}``.
    A malformed block raises ``ContractError``; a block without a row for BG or IG_GB is valid (it gives nothing for that quantity). A row whose flags say the
    plane has no estimate (``quality.NO_ESTIMATE_FLAGS``) is kept as ``{"value": None, "std": None, "unusable": True, ...}`` and its numbers are not read."""
    raw = m.get("girth_estimates")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ContractError("foot_measure.json: girth_estimates must be an object")
    inc = raw.get("includes_intrinsics", False)
    if not isinstance(inc, bool):
        raise ContractError("foot_measure.json: girth_estimates.includes_intrinsics must be true or false")
    rows = {}
    for q in ESTIMATED_QUANTITIES:
        e = raw.get(q)
        if e is None:
            continue
        if not isinstance(e, dict):
            raise ContractError(f"foot_measure.json: girth_estimates.{q} must be an object")
        flags = e.get("flags") or []
        if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
            raise ContractError(f"foot_measure.json: girth_estimates.{q}.flags must be a list of names")
        if no_estimate_flags(flags):  # the plane has no estimate (station_empty, height_null_contour_truncated): whatever it carries is not read
            rows[q] = {"value": None, "std": None, "bias": 0.0, "source": str(e.get("source", "")), "flags": list(flags), "unusable": True}
            continue
        value, std, bias = e.get("value"), e.get("std"), e.get("bias", 0.0)
        lo, hi = PLAUSIBLE_RANGE[q]
        if not _finite_number(value) or not lo <= value <= hi:
            raise ContractError(f"foot_measure.json: girth_estimates.{q}.value = {value!r} is not a finite number in [{lo}, {hi}] mm")
        if not _finite_number(std) or std <= 0:
            raise ContractError(f"foot_measure.json: girth_estimates.{q}.std = {std!r} must be a positive finite number (mm)")
        if not _finite_number(bias):
            raise ContractError(f"foot_measure.json: girth_estimates.{q}.bias = {bias!r} must be a finite number (mm)")
        rows[q] = {"value": float(value), "std": float(std), "bias": float(bias), "source": str(e.get("source", "")), "flags": list(flags)}
    known = KEY_QUANTITIES + UNCERTAIN_OPTIONAL
    corr: dict = {}
    for key, r in (raw.get("corr") or {}).items():
        a, _, b = (str(key).partition(","))
        a, b = a.strip(), b.strip()
        if a not in known or b not in known or a == b or not _finite_number(r) or abs(r) > 1.0:
            raise ContractError(f"foot_measure.json: girth_estimates.corr[{key!r}] must be 'A,B' with two different quantities and a correlation in [-1, 1]")
        if (b, a) in corr and abs(corr[(b, a)] - float(r)) > 1e-9:
            raise ContractError(f"foot_measure.json: girth_estimates.corr gives {a},{b} and {b},{a} with different values")
        corr[(a, b)] = float(r)
    planes = {}
    for tag, pl in (raw.get("planes") or {}).items():
        if tag not in ESTIMATE_PLANE.values():
            continue
        try:
            o, n = np.asarray(pl["origin"], float), np.asarray(pl["normal"], float)
        except (KeyError, TypeError, ValueError) as e:
            raise ContractError(f"foot_measure.json: girth_estimates.planes.{tag} needs numeric 'origin' and 'normal'") from e
        if o.shape != (3,) or n.shape != (3,) or not (np.isfinite(o).all() and np.isfinite(n).all()) or np.linalg.norm(n) < 1e-9:
            raise ContractError(f"foot_measure.json: girth_estimates.planes.{tag}: origin/normal must be finite 3-vectors, normal non-zero")
        planes[tag] = {"origin": o.tolist(), "normal": (n / np.linalg.norm(n)).tolist()}
    return {"model": raw.get("model"), "includes_intrinsics": inc, "rows": rows, "corr": corr, "planes": planes}


def validate_measure(m: dict) -> None:
    for k in KEY_QUANTITIES:
        if k not in m:
            raise ContractError(f"foot_measure.json: required quantity {k!r} missing")
        v = m[k]
        if not isinstance(v, (int, float)) or not np.isfinite(v):
            raise ContractError(f"foot_measure.json: {k} is not a finite number")
        lo, hi = PLAUSIBLE_RANGE[k]
        if not lo <= v <= hi:
            raise ContractError(f"foot_measure.json: {k} = {v} mm outside plausible range [{lo}, {hi}] (unit mix-up?)")
    for k in UNCERTAIN_OPTIONAL:  # BW, IG_GB, TH, BH, HPH: optional (null = undefined), validated only when defined
        if m.get(k) is not None:
            v = m[k]
            lo, hi = PLAUSIBLE_RANGE[k]
            if not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
                raise ContractError(f"foot_measure.json: optional {k} = {v!r} is not a finite number in [{lo}, {hi}] mm")
    for k in DIAGNOSTIC_QUANTITIES:  # optional diagnostics: validated only when present
        v = m.get(k)
        if v is not None:
            lo, hi = PLAUSIBLE_RANGE[k]
            if not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
                raise ContractError(f"foot_measure.json: optional {k} = {v!r} is not a finite number in [{lo}, {hi}] mm")
    fz = m.get("floor_zone")
    if fz is not None and not (isinstance(fz, dict) and 0.0 < float(fz.get("u_lo", -1)) < float(fz.get("u_hi", -1)) < 1.0):
        raise ContractError("foot_measure.json: floor_zone must be null or {'u_lo': a, 'u_hi': b} with 0 < a < b < 1")
    for name, pl in (m.get("planes") or {}).items():  # optional measuring planes: origin and a non-zero normal, finite
        try:
            o, n = np.asarray(pl["origin"], float), np.asarray(pl["normal"], float)
        except (KeyError, TypeError, ValueError) as e:
            raise ContractError(f"foot_measure.json: plane {name!r} needs numeric 'origin' and 'normal'") from e
        if o.shape != (3,) or n.shape != (3,) or not (np.isfinite(o).all() and np.isfinite(n).all()) or np.linalg.norm(n) < 1e-9:
            raise ContractError(f"foot_measure.json: plane {name!r}: origin/normal must be finite 3-vectors, normal non-zero")
    if str(m.get("footedness", "")).lower()[:1] not in ("l", "r"):
        raise ContractError("foot_measure.json: footedness must be 'left' or 'right'")
    if m.get("units", "mm") != "mm":
        raise ContractError("foot_measure.json: units must be 'mm'")
    if m.get("frame", "world") not in ("world", "canonical"):
        raise ContractError("foot_measure.json: frame must be 'world' or 'canonical'")
    if m.get("contract_version") is not None and not isinstance(m["contract_version"], str):
        raise ContractError("foot_measure.json: contract_version must be a string (e.g. 'foot-input-v1.1')")
    parse_girth_estimates(m)  # (validates the block when there is one)


@dataclass
class FootInput:
    V: np.ndarray  # canonical frame, mm
    F: np.ndarray
    measure: dict  # parsed + validated foot_measure.json
    uncertainty: UncertaintyModel
    frame: FootFrame | None  # world → canonical (None if the file was already canonical)
    footedness: str
    watertight: bool
    features: FootFeatures | None = None
    consistency: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    disposition: Disposition | None = None  # what the quality rules made of the part-1 flags (``quality``)
    spec_version: str | None = None  # definition version the file declares (``spec_version``, else the legacy ``version``)
    girth: dict = field(default_factory=dict)  # where BG and IG_GB come from (``load_foot_input``, file contract v1.1): see ``apply_girth_estimates``

    @property
    def blocked(self) -> bool:
        """True if the quality rules forbid a design from this input (only an input loaded with ``on_block="return"`` can be)."""
        return bool(self.disposition and self.disposition.blocked)

    def measured(self) -> dict:
        return {k: float(self.measure[k]) for k in self.uncertainty.names}

    def targets(self):
        """The foot-side values and measuring planes the last is compared with (``last_metrics.FootTargets``)."""
        from .last_metrics import FootTargets

        return FootTargets.from_measure(self.measure)


def _frame_from_axis(m: dict, footedness: str) -> FootFrame | None:
    ax, lm = m.get("axis"), m.get("landmarks", {})
    if not ax or "direction" not in ax or "pternion" not in lm:
        return None
    d = np.asarray(ax["direction"], float)[:2]
    if np.linalg.norm(d) < 1e-9:
        raise ContractError("foot_measure.json: axis.direction has zero horizontal length")
    d = d / np.linalg.norm(d)
    R = np.array([[d[0], d[1], 0.0], [-d[1], d[0], 0.0], [0.0, 0.0, 1.0]])
    p = np.asarray(lm["pternion"], float)
    return FootFrame(R=R, origin=np.array([p[0], p[1], 0.0]), mirrored=not footedness.lower().startswith("l"))


def _planes_to_canonical(planes: dict, frame: FootFrame) -> dict:
    """Measuring planes (origin + normal) of the input frame → canonical frame: points like the mesh, normals by the rotation
    (and the mirror of a right foot)."""
    sgn = np.array([1.0, -1.0, 1.0]) if frame.mirrored else np.ones(3)
    out = {}
    for name, pl in planes.items():
        o = frame.apply(np.asarray(pl["origin"], float)[None, :])[0]
        n = (frame.R @ np.asarray(pl["normal"], float)) * sgn
        out[name] = {"origin": o.tolist(), "normal": (n / np.linalg.norm(n)).tolist()}
    return out


def apply_disposition(m: dict, unc: UncertaintyModel, disp: Disposition) -> tuple[dict, UncertaintyModel]:
    """Carry the decisions of the quality rules into the input: report-only quantities that a warning sets to null are dropped
    (from the measure and from the uncertainty model), the σ terms of the warnings are added (``SIGMA_TERMS``, independent,
    in quadrature) and σ_ground is raised to |z_c| for a mesh that floats 2–3 mm above the floor."""
    drop = [q for q in disp.nulled if q in m]
    if drop:
        m = {k: v for k, v in m.items() if k not in drop}
    gone = [n for n in unc.names if n in disp.nulled]
    if gone:
        unc = unc.subset([n for n in unc.names if n not in gone])
    kw: dict = {}
    terms = {t: {q: sd for q, sd in SIGMA_TERMS[t].items() if q in unc.names and not (t == "intrinsics" and unc.carries_intrinsics(q))} for t in disp.sigma_terms}
    if terms:
        kw["extra_sigma"] = {**unc.extra_sigma, **terms}
    if disp.ground_sigma_min > unc.sigma_ground:
        kw["sigma_ground"] = disp.ground_sigma_min
        why = (
            f"raised to the {GROUND_SIGMA_FLOOR:g} mm floor (max of the per-group σ_plane and the floor: the triangulation Monte Carlo alone misses paper flatness, thickness and contact deformation)"
            if disp.ground_sigma_min <= GROUND_SIGMA_FLOOR
            else f"raised to |z_c| = {disp.ground_sigma_min:.1f} mm (mesh floats above the floor)"
        )
        kw["ground_source"] = f"{unc.ground_source}; {why}".lstrip("; ")
    return m, (replace(unc, **kw) if kw else unc)


def _plane_offset(p: dict, q: dict) -> tuple[float, float]:
    """(distance of the origin of plane ``p`` from plane ``q`` in mm, angle between the normals in degrees)."""
    nq = np.asarray(q["normal"], float)
    nq = nq / np.linalg.norm(nq)
    npl = np.asarray(p["normal"], float)
    dist = float(abs((np.asarray(p["origin"], float) - np.asarray(q["origin"], float)) @ nq))
    return dist, float(np.degrees(np.arccos(min(1.0, abs(float(npl @ nq)) / float(np.linalg.norm(npl))))))


def apply_girth_estimates(m: dict, unc: UncertaintyModel, unc_file: UncertaintyModel | None, est: dict, frame: FootFrame | None, remeasured: dict | None = None):
    """Put the girth estimates (``parse_girth_estimates``) into a foot input: for BG and IG_GB (those that have a value in ``m`` and a row in the uncertainty
    model) the measure takes Ĝ (``m["mesh_values"]`` keeps the mesh numbers), the uncertainty rows take the block's std, bias and correlations
    (``UncertaintyModel.with_girth_estimates``) and the planes of the block, brought to the canonical frame, replace the mesh's. Returns
    ``(m, unc, unc_file, girth, notes)``; ``girth`` = ``{"used": [...], "quantities": {q: {estimate, std, bias, mesh, mesh_minus_estimate, ...}}}`` (the signed
    difference mesh − Ĝ is reported, it is not judged)."""
    rows = {q: r for q, r in est["rows"].items() if m.get(q) is not None and q in unc.names and not r.get("unusable")}
    girth: dict = {"used": sorted(rows), "model": est.get("model"), "includes_intrinsics": est["includes_intrinsics"], "quantities": {},
                   "unusable": {q: r["flags"] for q, r in est["rows"].items() if r.get("unusable")}}
    if not rows:
        return m, unc, unc_file, girth, []
    planes = dict(m.get("planes") or {})
    mesh_values = {q: float(m[q]) for q in rows}
    out = {**m, **{q: r["value"] for q, r in rows.items()}, "mesh_values": mesh_values, "girth_source": "estimate"}
    for q, r in rows.items():
        info = {"estimate": r["value"], "std": r["std"], "bias": r["bias"], "source": r["source"], "mesh": mesh_values[q], "mesh_minus_estimate": mesh_values[q] - r["value"], "flags": r["flags"]}
        if remeasured and remeasured.get(q) is not None:
            info["mesh_remeasured"] = float(remeasured[q])
        tag = ESTIMATE_PLANE[q]
        if tag in est["planes"]:
            pl = est["planes"][tag]
            pl_c = _planes_to_canonical({tag: pl}, frame)[tag] if frame is not None else pl
            info["plane"] = "girth_estimates"
            if tag in planes:
                info["plane_offset_mm"], info["plane_angle_deg"] = _plane_offset(pl_c, planes[tag])
            planes[tag] = pl_c
        else:
            info["plane"] = "mesh"
        girth["quantities"][q] = info
    out["planes"] = planes
    notes = []
    for q, info in girth["quantities"].items():
        log.info("%s: Ĝ %.1f mm (std %.2f), mesh %.1f mm, mesh − Ĝ = %+.1f mm", q, info["estimate"], info["std"], info["mesh"], info["mesh_minus_estimate"])
        if "plane_offset_mm" in info and (info["plane_offset_mm"] > ESTIMATE_PLANE_WARN[0] or info["plane_angle_deg"] > ESTIMATE_PLANE_WARN[1]):
            notes.append(
                f"the {ESTIMATE_PLANE[q]} plane of girth_estimates is {info['plane_offset_mm']:.1f} mm and {info['plane_angle_deg']:.1f}° from the plane the mesh was measured in: "
                "the last is measured in the plane of the estimate"
            )
    sel = {q: {"std": r["std"], "bias": r["bias"]} for q, r in rows.items()}
    unc, n1 = unc.with_girth_estimates(sel, est["corr"], est["includes_intrinsics"])
    if unc_file is not None:
        unc_file, _ = unc_file.with_girth_estimates(sel, est["corr"], est["includes_intrinsics"])
    return out, unc, unc_file, girth, n1 + notes


def girth_sources(requested: str, measure: dict, unc: UncertaintyModel, used) -> tuple[dict, str | None]:
    """Where the BG and IG_GB of the input come from, per quantity and overall (decision thread 2026-10-19). ``"estimate"``: the ``girth_estimates`` block.
    ``"mesh_table_sigma"``: the number measured on the mesh with a σ from the table (the file declares ``std_source_kind`` "table" for it; this happens when part 1
    wrote no block): a development fallback whose design numbers are not quoted as design results. ``"mesh"``: the mesh number with any other σ (the control route
    ``girth_source="mesh"``, or a file that does not say where its σ comes from). Overall: the common value, ``"mixed"`` when the two girths differ, None without a girth row."""
    kinds = unc.std_source_kind or {}
    per = {}
    for q in ESTIMATED_QUANTITIES:
        if measure.get(q) is None or q not in unc.names:
            continue
        per[q] = "estimate" if q in used else ("mesh_table_sigma" if requested == "estimate" and kinds.get(q) == "table" else "mesh")
    vals = set(per.values())
    return per, (vals.pop() if len(vals) == 1 else ("mixed" if vals else None))


def _s2(x: float) -> str:
    return f"{round(float(x), 2) + 0.0:+.2f}"  # (+ 0.0: no "-0.00")


PTERNION_TOL_MM = 1.0  # frame check: position tolerance of the pternion (floor plane)
AXIS_TOL_DEG = 1.0  # frame check: tolerance of the axis direction


def axis_reference_uncertain(flags) -> bool:
    """The aligner's own axis is not a reference when it flags the second toe (the axis runs pternion → second toe; the quality rules add an axis σ
    term for it) or has not converged: an axis difference is then reported but not warned about. The pternion position does not depend on it."""
    return any(str(f).startswith("toe2") or f == "axis_not_converged" for f in flags)


def frame_consistency(V: np.ndarray, F: np.ndarray, footedness: str, frame: FootFrame | None) -> dict:
    """The frame in use against the one the built-in aligner finds on the same mesh.

    ``V`` is the mesh as the file gives it; ``frame`` is the world → canonical frame the loader uses (``None``: the mesh is declared canonical,
    i.e. the identity with the pternion at the origin and the axis along +x). Returns where the mesh's own pternion (the aligner's) lies in the
    frame in use: ``along_mm`` (along its axis, + towards the toes; 0 expected), ``across_mm``, ``dist_mm`` (floor-plane distance), the angle
    ``axis_deg`` between the two axes and the aligner's flags. Needs the aligner's axis iteration (a few seconds on a scan-resolution mesh)."""
    if frame is None:
        _, ref, info = align_foot(V, F, "left")
        used_o, used_ax = np.zeros(2), np.array([1.0, 0.0])
    else:
        _, ref, info = align_foot(V, F, footedness)
        used_o, used_ax = frame.origin[:2], frame.R[0, :2]
    ax = used_ax / np.linalg.norm(used_ax)
    d = ref.origin[:2] - used_o  # the mesh's own pternion relative to the origin in use
    ref_ax = ref.R[0, :2] / np.linalg.norm(ref.R[0, :2])
    return {
        "along_mm": float(d @ ax), "across_mm": float(ax[0] * d[1] - ax[1] * d[0]), "dist_mm": float(np.linalg.norm(d)),
        "axis_deg": float(np.degrees(np.arccos(np.clip(ax @ ref_ax, -1.0, 1.0)))), "flags": list(info.get("flags", [])),
    }


def load_foot_input(
    path, compute_features: bool = True, consistency_tol_mm: float = 1.0, mode: str = "development", on_block: str = "raise", tight_only=(), girth_source: str = "estimate",
    check_frame: bool = True, report_only=(),
) -> FootInput:
    """Read and validate a foot input directory and bring the mesh into the canonical frame.

    The part-1 quality flags, the definition version and the uncertainty provenance go through the disposition rules of
    ``quality``: ``ignore`` decisions are logged, ``warn`` decisions are added to ``FootInput.warnings`` (and add their σ term /
    set report-only quantities to null), ``block`` decisions make the case produce no design — ``ContractBlocked`` is raised
    (``on_block="return"`` returns the input with ``disposition.blocked`` set instead, for tabulating many cases).
    ``mode="development"`` (default) or ``"print"`` (a physical shoe: inferred footedness, a development-estimate or missing
    uncertainty file also block). ``tight_only``: the contract names of the rows the design keeps on their tight side only
    (``AllowanceBands.tight_only_quantities()``): their σ-exceeds-task flags warn on the print path instead of blocking.
    ``report_only``: the contract names of the rows that are reported, not designed on (``AllowanceBands.report_only_quantities()``, e.g. HW in the
    alternative design): their σ-exceeds-task flags are information only.
    ``girth_source`` (file contract v1.1, see the module docstring): ``"estimate"`` (default) takes BG and IG_GB, their σ, bias, correlations and
    measuring planes from the ``girth_estimates`` block of ``foot_measure.json``; a quantity without an estimate keeps its mesh number (a warning on the
    development path, a block on the print path). ``"mesh"`` keeps the numbers measured on the mesh (the comparison route; blocks on the print path).
    ``FootInput.girth`` says what was used and reports mesh − Ĝ with its sign.
    ``check_frame`` (default on; it only adds a warning, see "Frame check" in the module docstring): compare the frame in use with the pternion and
    axis the built-in aligner finds on the mesh; ``False`` skips it (it costs one aligner run)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if on_block not in ("raise", "return"):
        raise ValueError(f"on_block must be 'raise' or 'return', got {on_block!r}")
    if girth_source not in GIRTH_SOURCES:
        raise ValueError(f"girth_source must be one of {GIRTH_SOURCES}, got {girth_source!r}")
    root = Path(path)
    mesh_p = root / "foot_mm.obj"
    for f in (mesh_p, root / "foot_measure.json"):
        if not f.exists():
            raise ContractError(f"foot input: {f} not found")
    V, F = read_obj(mesh_p)
    if len(V) == 0 or len(F) == 0:
        raise ContractError("foot_mm.obj: empty mesh")
    ext = float(np.ptp(V, axis=0).max())
    if not 150.0 <= ext <= 450.0:
        raise ContractError(f"foot_mm.obj: longest bounding-box edge {ext:.1f} mm — wrong units (expected mm)?")
    m = json.loads((root / "foot_measure.json").read_text(encoding="utf-8"))
    validate_measure(m)
    foot = m["footedness"]
    warnings: list[str] = []
    undefined = [k for k in UNCERTAIN_OPTIONAL if k in m and m[k] is None]  # null = not defined for this foot
    if undefined:
        m = {k: v for k, v in m.items() if k not in undefined}
        warnings.append(f"undefined in foot_measure.json (null): {', '.join(undefined)}; the rows that need them are skipped")
    un_p = root / "foot_uncertainty.json"
    unc_file: UncertaintyModel | None = None
    if un_p.exists():
        unc = unc_file = UncertaintyModel.from_dict(json.loads(un_p.read_text(encoding="utf-8")))
        dropped = [n for n in unc.names if n in undefined]
        if dropped:
            unc = unc.subset([n for n in unc.names if n not in dropped])
        missing = [n for n in unc.names if n not in m]
        if missing:
            raise ContractError(f"foot_uncertainty.json lists {missing}, absent from foot_measure.json")
    else:
        unc = assumed_uncertainty()
    frame: FootFrame | None = None
    aligned_here = False  # True: the frame is the built-in aligner's own (the frame check would compare it with itself)
    if m.get("frame", "world") == "canonical":
        Vc, Fc = V, F
    else:
        frame = _frame_from_axis(m, foot)
        if frame is not None:
            Vc = frame.apply(V)
            Fc = F[:, ::-1].copy() if frame.mirrored else F.copy()
        else:
            ms = measure_foot(V, F, foot)  # the built-in measurement iterates the axis itself
            Vc = ms.frame.apply(np.asarray(V, float))
            Fc = F[:, ::-1].copy() if ms.frame.mirrored else F.copy()
            frame = ms.frame
            aligned_here = True
            warnings.append(f"world frame aligned by the built-in aligner ({', '.join(ms.flags) or 'ok'})")
    if check_frame and not aligned_here:
        try:
            fc = frame_consistency(V if frame is not None else Vc, F if frame is not None else Fc, foot, frame)
        except Exception as e:  # a failing check must not stop the loader
            warnings.append(f"frame check skipped: {type(e).__name__}: {e}")
        else:
            if fc["dist_mm"] > PTERNION_TOL_MM or (fc["axis_deg"] > AXIS_TOL_DEG and not axis_reference_uncertain(fc["flags"])):
                what = "the pternion and axis of foot_measure.json (landmarks, axis)" if frame is not None else "the declared canonical frame (pternion at the origin, axis along +x)"
                warnings.append(
                    f"frame check: {what} differ from the pternion and axis the built-in aligner finds on the mesh: the mesh's own pternion lies {_s2(fc['along_mm'])} mm along the axis "
                    f"(+ towards the toes) and {_s2(fc['across_mm'])} mm across the origin in use, the axes differ by {fc['axis_deg']:.2f}° (tolerance {PTERNION_TOL_MM:g} mm / {AXIS_TOL_DEG:g}°); "
                    f"the design takes x = 0 as the pternion, so the foot sits {round(fc['along_mm'], 1) + 0.0:+.1f} mm off the nominal seat in the last"
                    + (f" (aligner flags: {', '.join(fc['flags'])})" if fc["flags"] else "")
                )
    if frame is not None and m.get("planes"):  # the planes follow the mesh into the canonical frame
        m = {**m, "planes_input": m["planes"], "planes": _planes_to_canonical(m["planes"], frame)}
    feats = extract_features(Vc, Fc, axis="given") if compute_features else None  # the mesh is canonical here: axis = +x
    cons: dict = {}
    if feats is not None:
        meas = {**feats.key_dict(), **feats.height_dict()}
        for k in KEY_QUANTITIES + tuple(k for k in UNCERTAIN_OPTIONAL if k in m and k in meas):
            cons[k] = float(meas[k] - m[k])
        bad = {k: v for k, v in cons.items() if abs(v) > consistency_tol_mm}
        if bad:
            warnings.append(f"mesh-derived values differ from foot_measure.json by more than {consistency_tol_mm} mm: {bad}")
    # ---- girth route (file contract v1.1): BG and IG_GB from the girth estimates (the check above compared the mesh values of the file with the re-measured mesh)
    girth: dict = {"requested": girth_source, "used": [], "quantities": {}}
    est = parse_girth_estimates(m) if girth_source == "estimate" else None
    if est is not None:
        if "contract_version" not in m:
            warnings.append("girth_estimates in a file without contract_version: read as foot-input-v1.1")
        remeasured = None if feats is None else {**feats.key_dict(), **feats.height_dict()}
        m, unc, unc_file, girth_est, notes = apply_girth_estimates(m, unc, unc_file, est, frame, remeasured)
        girth.update(girth_est)
        warnings += notes
    girth["sources"], girth["source"] = girth_sources(girth_source, m, unc, girth["used"])
    if girth["source"] is not None:
        m = {**m, "girth_source": girth["source"]}  # what the design is built on travels with the input: "estimate", "mesh_table_sigma", "mesh" or "mixed"
    # ---- quality rules: the part-1 flags, the definition version, the floor offset and the uncertainty provenance
    z_file = (m.get("qc") or {}).get("floor_offset")
    z_c = float(z_file) if isinstance(z_file, (int, float)) and np.isfinite(z_file) else (float(feats.qc["floor_offset"]) if feats is not None else None)
    disp = assess(
        m, mode=mode, implementation_version=SPEC_VERSION, floor_offset=z_c, uncertainty=unc_file,
        uncertainty_spec_version=None if unc_file is None else unc_file.spec_version, tight_only=tight_only, report_only=report_only, girth_source=girth_source, girth_used=girth["used"],
    )
    log_ignored(disp, root.name)
    warnings += [f"[{d.level}] {d}" for d in disp.warnings]
    declared = m.get("spec_version", m.get("version"))
    fi = FootInput(Vc, Fc, m, unc, frame, foot, is_watertight(Fc), feats, cons, warnings, disp, None if declared is None else str(declared), girth)
    if disp.blocked:
        if on_block == "raise":
            raise ContractBlocked(disp.blocks, fi)
        fi.warnings += [f"[block] {d}" for d in disp.blocks]
        return fi
    fi.measure, fi.uncertainty = apply_disposition(m, unc, disp)
    return fi


def save_foot_input(path, V: np.ndarray, F: np.ndarray, measure: dict, uncertainty: UncertaintyModel) -> None:
    """Write a foot input directory (mesh in the frame named by ``measure['frame']``)."""
    validate_measure(measure)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    write_obj(root / "foot_mm.obj", V, F)
    (root / "foot_measure.json").write_text(json.dumps(measure, indent=1, ensure_ascii=False), encoding="utf-8")
    (root / "foot_uncertainty.json").write_text(json.dumps(uncertainty.to_dict(), indent=1), encoding="utf-8")


def _json_vec(v) -> list:
    return [None if not np.isfinite(c) else float(c) for c in v]


def measure_from_features(f: FootFeatures, footedness: str = "left", frame: str = "canonical") -> dict:
    """Build a ``foot_measure.json`` dict from mesh-derived features (development stand-in for part 1)."""
    d = {"spec_version": f.version, "version": f"{f.version}-dev", "units": "mm", "footedness": footedness, "frame": frame}
    d.update({k: float(v) for k, v in f.key_dict().items() if np.isfinite(v)})
    d["AHI"] = float(f.IH / f.AL) if f.AL else None
    d.update(f.height_dict())  # TH, BH, HPH (optional)
    d.update(f.diagnostics())  # BG_allproj (diagnostic)
    d["floor_zone"] = None if f.floor_zone is None else dict(f.floor_zone)  # part-1 comparison option; the last ignores it
    d["planes"] = {k: {"origin": _json_vec(v["origin"]), "normal": _json_vec(v["normal"])} for k, v in f.planes.items()}
    d["sections"] = {str(int(p)): {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in
                                  {"width": s.width, "height": s.height, "girth": s.girth, "girth_true": s.girth_true, "R_top": s.R_top}.items()}
                     for p, s in f.sections.items() if p in (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)}
    d["landmarks"] = {k: _json_vec(v) for k, v in f.landmarks.items()}
    d["qc"] = {"flags": list(f.flags), **{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.qc.items() if isinstance(v, (int, float, str))}}
    return d


def dev_foot_input(
    V_world: np.ndarray, F: np.ndarray, footedness: str = "left", sigma: dict | None = None, rho: float = ASSUMED_RHO, axis: str = "fit",
    sigma_ground: float = GROUND_SIGMA_PLACEHOLDER,
) -> FootInput:
    """Development input from a mesh alone (e.g. a Foot3D scan): measure with the local implementation of the part-1
    definitions (spec v2.2: the axis is iterated from the second toe; ``axis="given"`` takes the mesh's +x as the axis for
    development feet built in the canonical frame), canonicalise, attach assumed uncertainty. Same object as
    ``load_foot_input`` returns."""
    V_world = np.asarray(V_world, float)
    ms = measure_foot(V_world, F, footedness, axis=axis)
    feats = features_from_measurement(ms)
    Vc = ms.frame.apply(V_world)
    Fc = np.asarray(F)[:, ::-1].copy() if ms.frame.mirrored else np.asarray(F).copy()
    m = measure_from_features(feats, footedness, "canonical")
    warn = [f"development input: dimensions measured by shoe_cavity.foot_measure ({SPEC_VERSION}, own implementation of the part-1 definitions)"]
    if ms.flags:
        warn.append("measurement flags: " + ", ".join(ms.flags))
    names = KEY_QUANTITIES + tuple(k for k in UNCERTAIN_OPTIONAL if k in m)
    unc = assumed_uncertainty(sigma, rho, names, sigma_ground)
    # informational only: the dispositions of the own measurement's flags are recorded, but neither σ terms nor nulls are applied and
    # nothing is blocked (the development stand-in keeps its assumed σ; the Foot3D demos screen their scans themselves)
    disp = assess(m, mode="development", implementation_version=SPEC_VERSION, floor_offset=float(feats.qc["floor_offset"]), uncertainty=unc)
    return FootInput(Vc, Fc, m, unc, ms.frame, footedness, is_watertight(Fc), feats, {}, warn, disp, SPEC_VERSION)
