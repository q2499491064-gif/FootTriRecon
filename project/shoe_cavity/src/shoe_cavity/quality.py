"""Quality-flag disposition of a part-1 foot input (rules "质量标志处置规则_P4", decision thread 2026-10-17).

Part 1 reports quality flags in ``foot_measure.json`` (``qc.flags``) and the provenance of the uncertainty in
``foot_uncertainty.json``. Part 2 turns every one of them into one of three dispositions:

* **block** — the case produces no design and the reason is reported. The constrained rows are coupled, so one broken row stops
  the case: some constrained row's input is undefined, or the problem biases towards a foot *smaller* than the true one (a tight
  shoe that does not go on). A problem that only touches a *report-only* quantity does not block: the quantity is set to null;
* **warn** — the quantity is defined but less certain, or the bias is towards a larger foot (loose, still wearable): the design
  is made, the flag travels with the result and the σ term named in ``SIGMA_TERMS`` is added to the uncertainty;
* **ignore** — information or diagnostics, logged only.

Two paths: ``mode="development"`` (the default) and ``mode="print"`` (a physical shoe). ``footedness_inferred``, an uncertainty
file with ``provenance = dev_estimate`` and a missing uncertainty file only warn on the development path and block on the print
path. A flag that is not in the table is a warning on the development path and blocks on the print path (not vetted).

Constrained rows of the cavity design: allowance (size from FL), ball width BW, ball girth BG, heel width HW; IG_GB, HPH, TH, IH,
BH are reported or checked only. The tables below are plain data: a flag name that part 1 fixes later is added to ``RULES`` and nothing else
changes (the C5 chain flags of ``scripts/c5_qc_flags.py`` are in, and since the photo-group rehearsal the flags of the part-1 exporter and of the MVP fit
(``assumed_sigma_unvalidated``, ``mvp_b4_bounds_only``, ``mvp_b4_mask_anomaly``, ``start_ambiguous``) and the group-level B4 flags the exporter carries
with the prefix ``b4:``).

File contract foot-input-v1.1 (decision thread 2026-10-19): BG and IG_GB come from the ``girth_estimates`` block of ``foot_measure.json`` (the regression
centre of the B4 section width and height); the mesh only gives the shape. The loader's decisions about it, next to the flags: ``girth_from_regression``
(ignore: where the numbers come from), ``girth_estimate_missing:<q>`` (warn on the development path, where the mesh number stays; block on the print path),
``girth_source=mesh`` (the control switch: ignore on the development path, block on the print path), the per-plane flags of the block (the same table; a plane
flagged ``station_empty`` or ``height_null_contour_truncated`` has no estimate and counts as missing),
and ``contract_version`` / ``uncertainty version`` (an unknown major version blocks). The difference mesh − estimate is reported, not judged.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

BLOCK, WARN, IGNORE = "block", "warn", "ignore"
MODES = ("development", "print")

GROUND_SIGMA_FLOOR = 0.4  # σ_ground = max(per-group σ_plane, this): the per-group Monte Carlo covers the triangulation only (0.035–0.14 mm),
# not the paper's flatness, thickness and contact deformation, which are 0.1–0.4 mm each (decision thread 2026-10-16)

FLOAT_WARN_MM = 2.0  # mesh floating above the floor by more than this: warn and widen σ_ground
FLOAT_BLOCK_MM = 3.0  # ... by more than this: the floor is not pinned, block
SUNK_BLOCK_MM = 2.0  # mesh sunk into the floor by more than this: block (girths and heights come out too small)
MIN_SPEC = (2, 4)  # the second-toe rule changed in spec v2.4: older FL and axis are not comparable
COMPATIBLE_SPECS = ((2, 4), (2, 5))  # a file of one against this package's measurement of the other raises no warning: v2.5 differs from v2.4 only in
# meshes that carry a v2.5 flag (heel_capped, toe2_profile_rejected, toe2_window_unstable) and in open-bottom meshes (a part-1 reference-scan path)

# σ terms added (in quadrature, independent) for the flags that name them: standard deviations in mm per quantity.
# Placeholders until the E1 measurement; part 1 is to give the alternative-tip FL / BW / BG (``qc.toe2_alt``), whose half
# difference / √3 then replaces the axis term (P4 section 2).
INTRINSICS_COMPONENT = "intrinsics"  # a component of the uncertainty file whose name starts with this carries the fx error in Σ
B4_SOURCE = "b4"  # a quantity whose ``std_source`` starts with this has its σ from the direct measurement (B4), which has its own fx term
SIGMA_TERMS = {
    "axis": {"FL": 1.0, "BW": 1.0, "BG": 2.0},  # second toe not unique / axis not converged
    "heel": {"FL": 1.0},  # rearmost heel point uncertain (no Achilles concavity, or above the calcaneus cap)
    # camera-intrinsics (fx) error: fx ±1 % moves FL by 0.30, FW by 0.24 and IG_GB by 0.52 mm (part-1 sensitivity; BW follows FW;
    # the other quantities are not measured yet). A separate budget item, NOT part of σ_ground (σ_ground is the paper-surface
    # height uncertainty σ_plane). A file that DECLARES an intrinsics component carries it in its Σ (the part-1 E1 file lists its
    # components); where it also gives ``std_source`` per quantity, only the quantities with a B4 source carry it (a σ from a
    # table or the assumed development σ does not). What is not carried, the loader adds, whatever the provenance says.
    "intrinsics": {"FL": 0.30, "FW": 0.24, "BW": 0.24, "IG_GB": 0.52},
}
SIGMA_TERMS_SOURCE = "placeholder, to be replaced after the E1 measurement (rules P4, section 2)"

FLOOR_FLAGS = ("floor_offset_gt_2mm", "contact_fail")  # decided by the numeric floor-offset rule, not by the name

GIRTH_QUANTITIES = ("BG", "IG_GB")  # the quantities a ``girth_estimates`` block can carry
GIRTH_SOURCES = ("estimate", "mesh")  # where the girth numbers of the design come from: the block (default) or the mesh (control)
CONTRACT_PREFIX, UNCERTAINTY_PREFIX = "foot-input-v", "uncertainty-v"  # ``contract_version`` / the uncertainty file's ``version``
CONTRACT_MAJOR = 1  # an unknown major version blocks
CONTRACT_KNOWN = (1, 1)  # newest minor version this reader knows (foot-input-v1.1 / uncertainty-v1.1); a newer minor of the same major warns


@dataclass(frozen=True)
class Rule:
    dev: str  # disposition on the development path
    print: str  # ... on the physical-print path
    why: str
    sigma: str | None = None  # key of ``SIGMA_TERMS``
    null: tuple = ()  # report-only quantities that become undefined


def _r(level: str, why: str, sigma: str | None = None, null: tuple = (), print_level: str | None = None) -> Rule:
    return Rule(level, print_level or level, why, sigma, null)


_OLD_DEFINITION = "written by a definition older than spec v2.4 (v2.4 no longer produces this flag): recompute with v2.4 or later"
RULES: dict[str, Rule] = {
    # second toe and foot axis (FL, and through the axis BG, BW, IG_GB)
    "toe2_window": _r(IGNORE, "level-2 anatomical window: the normal rule when the toe tips are together"),
    "toe2_profile_rejected": _r(IGNORE, "false peak rejected, the result comes from the window"),
    "toe2_profile_outside_window": _r(IGNORE, "diagnostic, for hand review"),
    "toe2_skyline_disagrees": _r(IGNORE, "diagnostic, for hand review"),
    "toe2_split": _r(WARN, "two near-equal toe tips in the window: two possible foot axes", "axis"),
    "toe2_window_edge": _r(WARN, "the toe tip may lie outside the window", "axis"),
    "toe2_window_unstable": _r(WARN, "the toe changes when the window moves by ±0.02·FW", "axis"),
    "axis_not_converged": _r(WARN, "the axis iteration did not converge: FL is uncertain", "axis"),
    "axis_oscillation": _r(IGNORE, "two-state axis taken as the bisector, FL differs by < 0.05 mm"),
    "toe2_undefined": _r(BLOCK, "no second toe: the axis, FL and every section position are undefined"),
    "toe2_fallback": _r(BLOCK, _OLD_DEFINITION),
    "toe2_from_skyline": _r(BLOCK, _OLD_DEFINITION),
    "toe2_skyline_split": _r(BLOCK, _OLD_DEFINITION),
    "medial_check_conflict": _r(BLOCK, "the toe-line / arch checks contradict the recorded footedness: a mislabelled foot would give the other foot's shoe; confirm by hand and recompute"),
    "footedness_inferred": _r(WARN, "left / right was inferred, not recorded", print_level=BLOCK),
    # heel
    "heel_no_concavity": _r(WARN, "no Achilles concavity: the rearmost heel point is uncertain", "heel"),
    "heel_capped": _r(WARN, "the rear contour reaches back above the calcaneus cap (shin bulge or tilted fit)", "heel"),
    "hph_band_open": _r(WARN, "no identifiable heel prominence: HPH is undefined, the heel-point check is skipped", null=("HPH",)),
    # widths and sections
    "m1_window_edge": _r(WARN, "medial caliper point on its search-window edge (FW; BW and BG use the GB station points)"),
    "m5_window_edge": _r(WARN, "lateral caliper point on its search-window edge (FW; BW and BG use the GB station points)"),
    "ball_plane_oblique": _r(BLOCK, "the ball section is oblique: BG and BW are not reliable and BG is the main tight-side row"),
    "ball_station_empty": _r(BLOCK, "a GB station section is empty: BG and BW are undefined"),
    "section_empty:ball": _r(BLOCK, "the ball section is empty: BG is undefined"),
    "section_empty:heel": _r(BLOCK, "the heel section is empty: HW (a constrained row) is undefined"),
    "section_empty:ig_gb": _r(WARN, "the GB instep section is empty: IG_GB is undefined (report-only)", null=("IG_GB",)),
    "section_empty:ig_gb_top": _r(WARN, "the section at the anterior tarsal station is empty: IG_GB is undefined (report-only)", null=("IG_GB",)),
    "section_empty:th": _r(WARN, "the toe-height section is empty: TH is undefined (report-only)", null=("TH",)),
    "section_empty:50": _r(WARN, "the u = 0.50 section is empty: IG and IH are undefined", null=("IG", "IH")),
    "leg_component_removed": _r(IGNORE, "the shin cut was removed from a section as intended"),
    "fragment_removed": _r(IGNORE, "scan fragments were dropped, the main mesh is unchanged"),
    "coarse_mesh": _r(IGNORE, "only coarse scans carry it; reconstructed meshes are fine enough"),
    # floor and contact (the numeric floor-offset rule decides the floor flags)
    "penetration_gt_2mm": _r(BLOCK, "the part sunk into the floor was cut off: BG and IG come out too small and the design too tight"),
    "penetration_fail": _r(BLOCK, "the reconstruction penetrates the floor: BG and IG come out too small and the design too tight"),
    # C5 reconstruction chain (part 1 ``scripts/c5_qc_flags.py``; ``contact_fail`` is the floating rule above, decided by z_c)
    "hard_fail": _r(BLOCK, "penetration deeper than max(5 mm, 5·σ_ground): the reconstruction chain stopped, the mesh is not a foot"),
    "optimizer_not_converged": _r(WARN, "the contact-stage optimiser did not converge: the floor contact is less certain (no geometry statement)", print_level=BLOCK),
    "view_missing": _r(WARN, "fewer than three views reached the reconstruction: the shape is less constrained", print_level=BLOCK),
    "orientation_ambiguous_view": _r(WARN, "a portrait view whose clockwise / counter-clockwise hypothesis could not be told apart (B2)"),
    "calibration_indistinguishable_fallback": _r(WARN, "the calibration in use had no distinguishable distortion model (B2 fallback)"),
    "hull_fallback_n_minus_1": _r(WARN, "the visual hull needed one view less than the usable ones"),
    "view_pose_uncertain": _r(WARN, "the pose term of a view is above 0.5 mm: part 1 down-weights it by 1/σ² in the fit (the decision thread has not fixed its handling in part 2: warning, like orientation_ambiguous_view)"),
    "registration_start_prior": _r(IGNORE, "the multi-start prior was selected (information only)"),
    # part-1 flags of the girth / height / heel-width route (decision thread 2026-10-16/17); the σ of the contract already carries them
    "hw_direct_leg_bias": _r(IGNORE, "the direct HW reading is widened by the calf: HW is not read from the silhouette (information only)"),
    "hw_regression_estimate": _r(IGNORE, "HW is the population regression estimate, not a measurement (information only; its σ is in the uncertainty file)"),
    "hw_sigma_exceeds_task": _r(WARN, "the σ of HW is above what a two-sided HW band needs", print_level=BLOCK),
    "girth_sigma_exceeds_task": _r(WARN, "the σ of the girth (the quantity after the colon) is above what a two-sided band needs", print_level=BLOCK),
    "height_steep_view": _r(WARN, "a height was read from a side view steeper than 30° (part 1 enlarges the σ; heights are not a contract row yet)"),
    "height_single_side": _r(WARN, "only one roof line was usable for a height (part 1 enlarges the σ; the B4 height report: warning, not nulled)"),
    # the flags of the B4 heights that go into the girth estimates (decision thread 2026-10-19): σ_G already carries the geometry classes as model error, so no σ term is added
    "height_radius_clipped": _r(WARN, "the radius of the height section was clipped (σ_G already carries the geometry class as model error; no extra σ)"),
    "height_above_hull": _r(WARN, "a height came out above the visual-hull bound (σ_G already carries the geometry class as model error; no extra σ)"),
    "height_conic_not_ellipse": _r(IGNORE, "the conic of the height section is not an ellipse: E2 falls back to E1 (information only)"),
    "edge_bias_uncalibrated": _r(IGNORE, "the segmentation edge bias of these photos is not calibrated (information only)"),
    # flags of the part-1 exporter and of the MVP fit (decision thread 2026-10-19, photo-group rehearsal): FL and FW were not held by a reliable B4 measurement,
    # or the two start points disagree on the foot length, or the σ is only the contract's assumed value: no basis for a physical shoe
    "assumed_sigma_unvalidated": _r(WARN, "the σ of this quantity (the tag after the colon) is the contract's assumed value, not a measurement", print_level=BLOCK),
    "mvp_b4_bounds_only": _r(WARN, "B4 gave only bounds for this quantity (FL or FW): the fit has no reliable point constraint on it and the σ falls back to the table", print_level=BLOCK),
    "mvp_b4_mask_anomaly": _r(WARN, "B4 judged a mask anomalous and treats it as missing: FL and FW are not held by a reliable B4 measurement", print_level=BLOCK),
    "start_ambiguous": _r(WARN, "the start points of the fit disagree on the foot length (B4 missing, bounds only or a mask anomaly: the start was chosen by TOC alone)", print_level=BLOCK),
}

# Group-level B4 flags that the part-1 exporter writes into ``qc.flags`` with the prefix ``b4:`` (``b4:sam_low_score:top``; decision thread 2026-10-19). Looked up
# by the name after the prefix, exact first and then the name before the next colon; a ``b4:`` flag that is not here is not vetted like any other.
B4_PREFIX = "b4:"
B4_RULES: dict[str, Rule] = {
    "sam_low_score": _r(IGNORE, "the SAM mask of this view scored below 0.8 (information only; part 1 carries the effect in the B4 σ)"),
    "edge_contact_endpoint": _r(IGNORE, "an end point of FL or FW (the tag) lies at z ≤ 4 mm, where the contour meets the ground (diagnostic only, no σ term in part 1; information only)"),
    "uncalibrated": _r(IGNORE, "the error model of this B4 measurement is not calibrated (information only; the provenance of the uncertainty file says it already)"),
    "hw_regression_estimate": _r(IGNORE, "HW is the population regression estimate, not a measurement (information only)"),
    "hw_direct_leg_bias": _r(IGNORE, "the direct HW reading is widened by the calf (information only)"),
    "view_pose_uncertain": RULES["view_pose_uncertain"],
    "b4_axis_reversed": _r(WARN, "B4 was withdrawn for this group (its foot axis is reversed against the chain mesh): FL and FW come from the unconstrained fit", print_level=BLOCK),
    # the intrinsics of a zoom class (decision thread 2026-10-19; part 1, PR #80): a two-group class is calibrated as usual and its intrinsics σ is already in the
    # non-shared σ of B4 (one consequence, one flag: information only); more than 5 % of the intrinsics draws gave B4 only bounds, so the end points depend on the
    # intrinsics: handled like mvp_b4_bounds_only
    "zoom_class_small_n": _r(IGNORE, "the zoom class of this group has only two groups: its pooled calibration is used as usual and the intrinsics σ is already in the non-shared σ of B4 (information only)"),
    "intrinsics_mc_unstable": _r(WARN, "B4 gave only bounds for more than 5 % of the draws of the pooled intrinsics: the end points of FL and FW are sensitive to the intrinsics, the fit has no reliable point constraint on them", print_level=BLOCK),
    # What a group-level flag means for the design is decided by another flag (decision thread 2026-10-19: a consequence that another flag already carries is not
    # handled twice): the b4: copy is information only
    "axis_unstable": _r(IGNORE, "B4's foot axis of this group is unstable (information only; the consequence is carried by mvp_b4_bounds_only, mvp_b4_mask_anomaly, b4_axis_reversed and the missing girth_estimates block)"),
    "heel_underconstrained": _r(IGNORE, "the heel end of the B4 fit is underconstrained (information only; carried by the flags named for axis_unstable)"),
    "fw_underconstrained": _r(IGNORE, "the FW of the B4 fit is underconstrained (information only; carried by the flags named for axis_unstable)"),
    "toe_underconstrained": _r(IGNORE, "the toe end of the B4 fit is underconstrained (information only; carried by the flags named for axis_unstable)"),
    "mask_anomaly": _r(IGNORE, "B4 judged a mask anomalous (information only; carried by mvp_b4_mask_anomaly)"),
    "heel_radius_at_bound": _r(IGNORE, "the heel radius of the B4 fit sits on its bound (information only; carried by the flags named for axis_unstable)"),
    "toe_radius_at_bound": _r(IGNORE, "the toe radius of the B4 fit sits on its bound (information only; carried by the flags named for axis_unstable)"),
    "edge_bias_uncalibrated": RULES["edge_bias_uncalibrated"],
    # the height flags that Ĝ uses are decided with the girth_estimates block (its rows carry them); the group-level copy is information only
    "height_steep_view": _r(IGNORE, "a height of this group was read from a steep view (information only; the flag of the girth_estimates row carries the disposition)"),
    "height_radius_clipped": _r(IGNORE, "the radius of a height section of this group was clipped (information only; the flag of the girth_estimates row carries the disposition)"),
    "height_single_side": _r(IGNORE, "only one roof line of a height of this group was usable (information only; the flag of the girth_estimates row carries the disposition)"),
    "height_above_hull": _r(IGNORE, "a height of this group came out above the visual-hull bound (information only; the flag of the girth_estimates row carries the disposition)"),
    # the σ-exceeds-task flags keep the rule of the unprefixed flag, including the tight-only exception on the print path (``EXCEEDS_TASK``)
    "hw_sigma_exceeds_task": RULES["hw_sigma_exceeds_task"],
    "girth_sigma_exceeds_task": RULES["girth_sigma_exceeds_task"],
}

# Flags of a ``girth_estimates`` plane that leave the plane without an estimate (decision thread 2026-10-19: no disposition of their own, the plane is treated as
# missing from the block: ``girth_estimate_missing:<q>``). Matched by the name before the colon (``station_empty:BG``).
NO_ESTIMATE_FLAGS = ("height_null_contour_truncated", "station_empty")


def no_estimate_flags(flags) -> list:
    """The flags of ``flags`` that leave a girth-estimate plane without an estimate."""
    return [str(f) for f in flags or [] if str(f).partition(":")[0] in NO_ESTIMATE_FLAGS]

# σ-exceeds-task flags and the quantity each names (None: the quantity is the tag after the colon). On the print path they block,
# unless that quantity is designed on its tight side only (``assess(tight_only=...)``): the design never promised the loose side. A quantity that is
# reported only (``assess(report_only=...)``, e.g. the heel width in the alternative design) is not designed on at all: its flag is information only.
EXCEEDS_TASK = {"hw_sigma_exceeds_task": "HW", "girth_sigma_exceeds_task": None}


def lookup(flag: str) -> Rule | None:
    """The rule of a flag: the exact name, a ``section_empty:<percent>`` of the shape description, then the name before the
    colon (``ball_station_empty:m1`` → ``ball_station_empty``); a ``b4:`` flag by the name after the prefix (``B4_RULES``).
    None for a flag that is not in the table."""
    if flag.startswith(B4_PREFIX):
        rest = flag[len(B4_PREFIX):]
        return B4_RULES.get(rest) or B4_RULES.get(rest.partition(":")[0])
    if flag in RULES:
        return RULES[flag]
    kind, _, tag = flag.partition(":")
    if kind == "section_empty" and tag.isdigit():
        return Rule(IGNORE, IGNORE, "a section of the shape description (not a constraint)")
    return RULES.get(kind)


def parse_version(v, prefix: str) -> tuple[int, int] | None:
    """``"foot-input-v1.1"`` → (1, 1) for ``prefix`` ``"foot-input-v"``, ``"uncertainty-v1"`` → (1, 0); None if it does not parse."""
    mt = re.fullmatch(rf"\s*{re.escape(prefix)}(\d+)(?:\.(\d+))?\s*", str(v))
    return None if mt is None else (int(mt.group(1)), int(mt.group(2) or 0))


def required_foot_planes(measure: dict) -> tuple:
    """Measuring planes that must come from the file: the ball plane (through the measured GB station points), and the GB instep
    plane (through the measured tarsal point) when IG_GB is present. The vertical station planes (m1 / m5 / 50 / heel / th are at
    fixed fractions of FL along the axis) are exact from FL and may be left out."""
    return ("ball", "ig_gb") if measure.get("IG_GB") is not None else ("ball",)


def parse_spec_version(v) -> tuple[int, int] | None:
    """``"spec-v2.4"`` → (2, 4); a suffix (``-dev``, ``-r1``) is ignored; None if it does not parse."""
    mt = re.fullmatch(r"\s*spec-v(\d+)(?:\.(\d+))?(?:-[\w.]+)?\s*", str(v))
    return None if mt is None else (int(mt.group(1)), int(mt.group(2) or 0))


@dataclass
class Decision:
    item: str  # the flag or the rule that was applied
    level: str  # BLOCK | WARN | IGNORE
    why: str
    sigma: str | None = None  # σ term added by this decision
    null: tuple = ()  # quantities set to undefined by this decision

    def __str__(self) -> str:
        extra = (f"; σ term {self.sigma}" if self.sigma else "") + (f"; {', '.join(self.null)} set to null" if self.null else "")
        return f"{self.item}: {self.why}{extra}"


@dataclass
class Disposition:
    """What the quality rules make of one foot input."""

    mode: str
    decisions: list = field(default_factory=list)
    floor_offset: float | None = None  # plantar contact height z_c used by the floor rule (None: unknown)
    ground_sigma_min: float = GROUND_SIGMA_FLOOR  # σ_ground is raised to at least this (mm): the floor, or |z_c| of a floating mesh

    @property
    def blocks(self) -> list:
        return [d for d in self.decisions if d.level == BLOCK]

    @property
    def warnings(self) -> list:
        return [d for d in self.decisions if d.level == WARN]

    @property
    def ignored(self) -> list:
        return [d for d in self.decisions if d.level == IGNORE]

    @property
    def blocked(self) -> bool:
        return bool(self.blocks)

    @property
    def sigma_terms(self) -> list:
        """The σ terms (keys of ``SIGMA_TERMS``) that apply, each once however many flags name it."""
        return sorted({d.sigma for d in self.decisions if d.sigma and d.level != BLOCK})

    @property
    def nulled(self) -> list:
        """Quantities set to undefined (not for a blocked case)."""
        return sorted({q for d in self.decisions if d.level == WARN for q in d.null})

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "blocked": self.blocked,
            "block": [str(d) for d in self.blocks],
            "block_items": [d.item for d in self.blocks],
            "warn": [str(d) for d in self.warnings],
            "warn_items": [d.item for d in self.warnings],
            "ignore": [d.item for d in self.ignored],
            "sigma_terms": self.sigma_terms,
            "nulled": self.nulled,
            "floor_offset": self.floor_offset,
            "ground_sigma_min": self.ground_sigma_min,
        }


def assess(
    measure: dict,
    *,
    mode: str = "development",
    implementation_version: str,
    floor_offset: float | None = None,
    uncertainty=None,
    uncertainty_spec_version: str | None = None,
    tight_only=(),
    report_only=(),
    girth_source: str | None = None,
    girth_used=(),
) -> Disposition:
    """Dispositions of the flags and the file-level conditions of a foot input.

    ``measure`` is the parsed ``foot_measure.json``; ``implementation_version`` the definition version of part 2's own
    measurement (``foot_measure.SPEC_VERSION``); ``floor_offset`` the plantar contact height z_c (the file's
    ``qc.floor_offset``, else the loader's re-measure); ``uncertainty`` the uncertainty model, or None when the file is missing;
    ``tight_only`` the contract names of the rows the design keeps on their tight side only (``AllowanceBands.tight_only_quantities()``):
    a σ-exceeds-task flag of such a row warns on the print path as well, instead of blocking. ``report_only`` the contract names of the rows that are
    reported, not designed on (``AllowanceBands.report_only_quantities()``): their σ-exceeds-task flags are information only on both paths. ``girth_source`` (None: the file contract's girth route is not
    checked, as for a development input built from a mesh alone) is ``"estimate"`` or ``"mesh"`` (``load_foot_input(girth_source=...)``); ``girth_used`` the girth
    quantities whose number and σ come from the ``girth_estimates`` block.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    dev = mode == "development"
    out = Disposition(mode, floor_offset=floor_offset)

    def add(item, level, why, sigma=None, null=()):
        out.decisions.append(Decision(item, level, why, sigma, tuple(null)))

    def by_mode(dev_level: str, print_level: str) -> str:
        return dev_level if dev else print_level

    # ---- file: required fields and the definition version
    frame = measure.get("frame")
    for key in ("units", "frame", "planes"):
        if not measure.get(key):
            add(f"missing {key}", BLOCK, f"required field {key!r} is missing from foot_measure.json")
    planes = measure.get("planes") or {}
    if planes:  # the planes that depend on the foot's shape have no nominal stand-in (the vertical station planes do)
        for name in required_foot_planes(measure):
            if name not in planes:
                add(f"missing planes.{name}", BLOCK, f"required plane {name!r} is missing from 'planes' (it depends on the foot's shape and has no nominal stand-in)")
    if frame == "world" and not measure.get("axis"):
        add("missing axis", BLOCK, "required field 'axis' is missing (the mesh is in the world frame)")
    sv, ver = measure.get("spec_version"), measure.get("version")
    declared = sv if sv is not None else ver
    parsed = parse_spec_version(declared)
    impl = parse_spec_version(implementation_version)
    if declared is None:
        add("missing spec_version", BLOCK, "required field 'spec_version' (or 'version') is missing: the definition version is unknown")
    elif parsed is None:
        add("spec_version", BLOCK, f"definition version {declared!r} is not of the form 'spec-vX.Y'")
    elif parsed < MIN_SPEC:
        add("spec_version", BLOCK, f"measured with spec-v{parsed[0]}.{parsed[1]}; the second-toe rule changed in spec-v{MIN_SPEC[0]}.{MIN_SPEC[1]}, so FL and the axis are not comparable: recompute")
    elif impl is not None and parsed != impl and not (parsed in COMPATIBLE_SPECS and impl in COMPATIBLE_SPECS):
        add("spec_version", WARN, f"file measured with spec-v{parsed[0]}.{parsed[1]}, part 2 re-measures with {implementation_version}: the definitions differ in a few meshes (every difference carries a flag)")
    if sv is not None and ver is not None and parse_spec_version(sv) != parse_spec_version(ver):
        add("spec_version/version", WARN, f"spec_version {sv!r} and version {ver!r} disagree; spec_version is used")

    # ---- file contract version (foot-input-v1.1 added girth_estimates and std_source_kind; an absent version is the first contract, v1)
    for what, got, prefix in (("contract_version", measure.get("contract_version"), CONTRACT_PREFIX), ("uncertainty version", getattr(uncertainty, "version", None), UNCERTAINTY_PREFIX)):
        if got is None:
            continue
        pv = parse_version(got, prefix)
        if pv is None:
            add(what, BLOCK, f"{what} {got!r} is not of the form '{prefix}X.Y'")
        elif pv[0] != CONTRACT_MAJOR:
            add(what, BLOCK, f"{what} {got!r}: this reader knows major version {CONTRACT_MAJOR} of the file contract")
        elif pv > CONTRACT_KNOWN:
            add(what, WARN, f"{what} {got!r} is newer than this reader knows ({prefix}{CONTRACT_KNOWN[0]}.{CONTRACT_KNOWN[1]}): the fields it adds are ignored")

    # ---- quality flags
    flags = []
    for f in (measure.get("qc") or {}).get("flags") or []:
        if str(f) not in flags:
            flags.append(str(f))
    for flag in flags:
        if flag in FLOOR_FLAGS:
            continue
        rule = lookup(flag)
        kind, _, tag = (flag[len(B4_PREFIX):] if flag.startswith(B4_PREFIX) else flag).partition(":")  # (a b4: flag by its name: b4:hw_sigma_exceeds_task is read like hw_sigma_exceeds_task)
        if rule is not None and kind in EXCEEDS_TASK and (EXCEEDS_TASK[kind] or tag) in report_only:
            add(flag, IGNORE, f"{rule.why}; {EXCEEDS_TASK[kind] or tag} is reported, not designed on: information only")
        elif rule is not None and kind in EXCEEDS_TASK and not dev and (EXCEEDS_TASK[kind] or tag) in tight_only:
            add(flag, WARN, f"{rule.why}; {EXCEEDS_TASK[kind] or tag} is designed on its tight side only (loose limit raised): the loose side is not promised, so the flag warns on the print path too")
        elif rule is None:
            add(flag, by_mode(WARN, BLOCK), "flag not in the disposition table (not vetted)")
        else:
            add(flag, rule.dev if dev else rule.print, rule.why, rule.sigma, rule.null)

    # ---- the girth route (foot-input-v1.1): BG and IG_GB from the regression centre of the B4 section width and height, the mesh gives the shape only
    if girth_source is not None:
        if girth_source not in GIRTH_SOURCES:
            raise ValueError(f"girth_source must be one of {GIRTH_SOURCES}, got {girth_source!r}")
        block = measure.get("girth_estimates") if isinstance(measure.get("girth_estimates"), dict) else {}
        from .contract import KEY_QUANTITIES as _key  # (late: contract imports this module)

        in_design = set(_key) if uncertainty is None else set(uncertainty.names)  # a quantity has a row of the design when the uncertainty model has one
        rows = [q for q in GIRTH_QUANTITIES if measure.get(q) is not None and q in in_design]
        if girth_source == "mesh":
            add("girth_source=mesh", by_mode(IGNORE, BLOCK), "BG and IG_GB are the numbers measured on the mesh (the comparison route, not the girth estimates): the mesh girths of the E1 comparison were biased (IG_GB 7–14 mm too narrow), no basis for a printed shoe")
        else:
            used = [q for q in rows if q in girth_used]
            if used:
                add("girth_from_regression", IGNORE, f"{', '.join(used)} come from the regression centre of the B4 section width and height (girth_estimates); the mesh gives the shape only")
            for q in rows:
                if q not in used:
                    gone = no_estimate_flags((block.get(q) or {}).get("flags"))
                    why = f"the B4 section of {q} has no estimate ({', '.join(gone)})" if gone else "a file of the first contract, or part 1 had no usable B4 section"
                    add(f"girth_estimate_missing:{q}", by_mode(WARN, BLOCK), f"foot_measure.json has no girth_estimates for {q} ({why}): "
                        f"{'the number measured on the mesh is used, whose girth was biased in the E1 comparison (a development fallback: the design numbers built on it are not design results)' if dev else 'a printed shoe needs the regression estimate'}")
            for q in used:  # the flags of the B4 height measurement travel with the estimate: the same table
                for flag in (block.get(q) or {}).get("flags") or []:
                    rule = lookup(str(flag))
                    item = f"{flag} (girth_estimates.{q})"
                    if rule is None:
                        add(item, by_mode(WARN, BLOCK), "flag not in the disposition table (not vetted)")
                    else:
                        add(item, rule.dev if dev else rule.print, rule.why, rule.sigma, rule.null)

    # ---- floor: the numeric rule (the sign tells floating from sunk; the flags carry only |z_c| > 2 mm)
    z_c = floor_offset
    if z_c is None:
        named = [f for f in flags if f in FLOOR_FLAGS]
        if named:
            add(named[0], by_mode(WARN, BLOCK), "the floor offset is flagged but its value is neither in the file (qc.floor_offset) nor measured here")
    else:
        if z_c > FLOAT_BLOCK_MM:
            add("floor_offset", BLOCK, f"the mesh floats {z_c:.1f} mm above the floor (> {FLOAT_BLOCK_MM:g} mm): the floor is not pinned")
        elif z_c < -SUNK_BLOCK_MM:
            add("floor_offset", BLOCK, f"the mesh is sunk {-z_c:.1f} mm into the floor (> {SUNK_BLOCK_MM:g} mm): girths and heights come out too small, the design too tight")
        elif z_c > FLOAT_WARN_MM or "contact_fail" in flags:
            add("floor_offset" if z_c > FLOAT_WARN_MM else "contact_fail", WARN, f"the mesh floats {z_c:.1f} mm above the floor: heights and girths come out large (loose); σ_ground widened to ≥ {abs(z_c):.1f} mm")
            out.ground_sigma_min = abs(z_c)

    # ---- uncertainty file
    intrinsics = ("intrinsics", IGNORE, "the camera-intrinsics (fx ±1 %) error is not a declared component of the uncertainty: added here as its own term (a file that declares an intrinsics component carries it in Σ)")
    if uncertainty is None:
        add("uncertainty file missing", by_mode(WARN, BLOCK), "foot_uncertainty.json is missing: the assumed development σ is used, which is no guarantee for a printed shoe")
        add(*intrinsics, sigma="intrinsics")
    else:
        prov = getattr(uncertainty, "provenance", None)
        if not getattr(uncertainty, "declares_intrinsics", False):  # the file's own component list decides, not the provenance
            add(*intrinsics, sigma="intrinsics")
        else:  # declared once for the whole file: the quantities whose σ does not come from the direct measurement do not carry it
            lacking = [q for q in SIGMA_TERMS["intrinsics"] if q in uncertainty.names and not uncertainty.carries_intrinsics(q)]
            if lacking:
                add("intrinsics", IGNORE, f"the file declares an intrinsics component, but the σ of {', '.join(lacking)} does not come from the direct measurement (std_source): the camera-intrinsics (fx) term is added to these", sigma="intrinsics")
        if prov == "dev_estimate":
            add("provenance=dev_estimate", by_mode(WARN, BLOCK), "the uncertainty is a development estimate (the measured error was far larger than the assumed σ and its bias is not zero): not an acceptance or print basis")
        elif prov != "measured":
            add("provenance", by_mode(WARN, BLOCK), f"uncertainty provenance {prov!r} is not 'measured'")
        usv = uncertainty_spec_version
        if usv is not None and declared is not None and parse_spec_version(usv) != parsed:
            add("uncertainty spec_version", WARN, f"the uncertainty was estimated for {usv!r}, the measurement is {declared!r}")

    # ---- a required quantity cannot be set to null: the contract needs it (IG, IH are key quantities)
    from .contract import KEY_QUANTITIES  # (late: contract imports this module)

    for d in list(out.decisions):
        gone = [q for q in d.null if q in KEY_QUANTITIES]
        if d.level == WARN and gone:
            add(f"{'/'.join(gone)} undefined", BLOCK, f"{', '.join(gone)} is a required quantity of the contract and cannot be null (raised by {d.item})")
    return out


def log_ignored(disp: Disposition, case: str = "") -> None:
    """The ignore-level decisions go to the log only."""
    for d in disp.ignored:
        log.info("%sflag %s ignored: %s", f"{case}: " if case else "", d.item, d.why)
