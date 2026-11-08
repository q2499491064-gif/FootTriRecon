"""Configuration of size selection, grading, allowance bands and the FFD (every number replaceable).

Numbers come from GB/T 3293-2017 (``G``, table 6: running-shoe last, men 255 / type 2.5, women 235 / type 1.5, and
chapter 4) wherever the standard has them; the foot side of the allowances is the foot-type table of the
China Leather Industry Association draft (``S1``); remaining values are literature (``lit``, ``S4``) or estimates
(``est``). Every number carries a source tag (``SOURCES``). The allowance document is
``鞋楦余量带补强_高度型差放码`` (learning thread, 2026-10-16, updated from the national standard). The numbers
can be replaced by a JSON file::

    cfg = ShoeConfig.from_json("shoe_config.json")      # or ShoeConfig() for the defaults
    cfg.to_json("shoe_config.json")

Sign convention of an allowance band: ``last − foot`` (positive = the last is larger than the foot).
The *tight side* is the lower limit (``lo``): violating it presses the foot, which is the more serious
failure; the *loose side* is the upper limit (``hi``). Heights are compared as ``last height − insole thickness
− foot height``; the last dimensions of the standard already include the inner structure of the shoe, so the
default insole thickness is 0 (a printed shoe with an extra insole subtracts its thickness from the bottom
allowance in task 7).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

SOURCES = {
    "G": "GB/T 3293-2017 'Chinese shoe lasts series', chapter 4 (steps, manufacturing tolerances) and table 6 "
    "(running-shoe last, men 255 / type 2.5, women 235 / type 1.5) — high",
    "S1": "China Leather Industry Association group standard draft 'Hiking-shoe design guide' (2024-04), tables 1–4: foot-type "
    "coefficients (the foot side of last − foot) — medium–high",
    "S4": "industry tutorials and fit studies (last design principles, Menz 2014, Witana 2004) — low–medium",
    "lit": "literature of the part-2 design: Menz 2014, Witana 2004, Hillstrom 2014",
    "est": "estimate or derivation by the project (stated in the source text of the value) — low–medium",
}

# running-shoe last of GB/T 3293-2017 table 6 [G], the targets of the allowance bands by sex (last − foot, S1 foot side);
# toe_thickness: GB head thickness − hallux height at the toe end — documentation only, it is not a target of the u = 0.90 section
GB_TARGETS = {
    "male": {"toe_allowance": 18.4, "heel_clearance": 6.5, "ball_girth": 2.5, "toe_thickness": 7.2, "heel_protrusion": 4.3},
    "female": {"toe_allowance": 10.8, "heel_clearance": 4.5, "ball_girth": -2.5, "toe_thickness": 3.9, "heel_protrusion": 3.9},
}


@dataclass
class Band:
    """Allowance band [lo, hi] of ``last − foot`` in mm; ``hi = None`` means one-sided (no loose limit).
    ``target`` (optional) is the value the centring term aims at, default the band centre."""

    lo: float
    hi: float | None
    source: str = ""
    target: float | None = None
    loose_slack: float = 0.0  # mm the loose limit was raised over its original value (alternative design: the row keeps its tight side, the loose side is tolerated looseness)

    @property
    def centre(self) -> float:
        if self.target is not None:
            return float(self.target)
        return float("nan") if self.hi is None else 0.5 * (self.lo + self.hi)

    @property
    def width(self) -> float:
        return float("inf") if self.hi is None else self.hi - self.lo

    def __post_init__(self):
        if self.hi is not None and self.hi < self.lo:
            raise ValueError(f"band upper limit {self.hi} below lower limit {self.lo}")


# Alternative design (decision thread 2026-10-17: the default design when the two parts are connected, the two-sided design is the control):
# BG, IG_GB and HW keep their tight side, the loose limit is the band's upper limit + this slack (mm): BG +7.5, IG_GB +10.7 and HW +4 mm of last − foot
# (HW's band is [−2, +2], so its slack is 2 mm: the +4 is an absolute amount, "the counter is more than 3–4 mm wider than the heel"). PLACEHOLDERS: the laces' and the upper's
# share Δ_adj of the girths and the heel counter's tolerance of HW are to be measured on printed uppers (report ``shoe_cavity_围度松侧备选设计``).
# FL (through the size), FW and BW keep both sides.
ALTERNATIVE_SLACK = {"ball_girth": 3.5, "instep_girth": 3.7, "heel_width": 2.0}


def widen_loose_limits(bands: "AllowanceBands", slack: dict, keep_centre: bool = True) -> None:
    """Raise the loose limit of the named rows by ``slack`` (row → mm) in place and record it in ``Band.loose_slack``. The centring target stays the
    ORIGINAL band centre (``keep_centre``) or becomes the centre of the widened band."""
    for q, extra in slack.items():
        b = getattr(bands, q)
        if b.hi is None:
            raise ValueError(f"{q} has no loose limit to raise")
        what = "laces / upper elasticity, placeholder" if q in ("ball_girth", "instep_girth") else "tolerated looseness, placeholder"
        setattr(bands, q, Band(b.lo, b.hi + float(extra), f"{b.source} [loose limit + {float(extra):g} mm: {what}]", b.centre if keep_centre else None, b.loose_slack + float(extra)))


@dataclass
class AllowanceBands:
    """Allowance bands for  quantity(last) − quantity(foot), millimetres.

    Chance-constrained in the optimiser: ``toe`` (length, through the size), ``ball_width`` (foot BW), ``ball_girth``
    (BG), ``heel_width`` (HW) and, unless listed in ``report_only``, ``instep_girth`` (the GB instep girth IG_GB),
    ``heel_protrusion`` (HPH; tight side only: the loose side of the names in ``loose_report_only`` is reported, not
    constrained) and ``instep_height`` (IH; tight side only, see below). ``report_only`` switches whole rows off (reported,
    not constrained); by default it holds ``heel_protrusion`` (a design check on the style parameter, decision thread
    2026-10-16). The instep girth is constrained on the GB-aligned base last (``base_last``); on the unreshaped Open Run
    template put it into ``report_only`` (that template needs +19 mm and lifts the instep by 9–12 mm to get it). Only if a
    band is set, ``toe_thickness`` (TH, the height of the u = 0.90 section) is constrained; the ball-section height and (by
    default) the toe thickness have no band and are reported as diagnostics.

    ``instep_height`` (IH, u = 0.50) has a one-sided floor ``Band(-1, None)`` (tight side only; ``None`` reports the height as
    a diagnostic): a geometric guard, not a fit band (the earlier two-sided instep-height band was voided with the update
    from the national standard, which has no instep height). Without the floor the design flattens the instep to 3–6 mm
    below the foot's when it widens the ball section of a foot that is wider than the template at the same ball girth
    (M3 report, section 8); with it the design costs almost nothing more.

    The GB band for the toe is "last head thickness − hallux height" at the toe end (+3 … +9, GB/T 3294 6.10); the TH of
    the part-1 spec v2.2 is the height of the u = 0.90 section, a different place, so that band does not apply and
    ``toe_thickness`` is ``None`` until a band is derived for that section (see ``docs``/report).
    """

    toe: Band = field(
        default_factory=lambda: Band(
            10.0, 20.0, "[G table 6, lit] length allowance beyond the longest toe: 18.4 (men) / 10.8 (women) in the standard, "
            "literature 10–20 mm (Menz 2014); runs lengthen 3.6–4.8 mm under load (Hillstrom 2014)"
        )
    )
    heel_clearance: float = 5.5  # 后容差: GB/T 3293-2017 table 6 gives 6.5 (men) / 4.5 (women) (``ShoeConfig.for_sex``); 5.5 = their mean, used when the sex is unknown (source of the mean: T/CIDADS hiking-shoe guide, draft — not a GB value); the foot's pternion lies this far behind the heel point
    # Last frame version 2 (2026-10-22): the "heel point" of GB/T 3293-2017 is the rear endpoint of the last bottom, which lies
    # ``heel_point_x`` in front of the lattice origin x = 0 — the rear pole, the extreme heel point of the cap (the cap climbs
    # behind the bottom). The pternion therefore lies at x = heel_point_x − heel_clearance in the lattice frame and every
    # foot ↔ last offset (registration, template foot, size choice, toe allowance) uses ``frame_offset`` = heel_clearance − heel_point_x.
    # 4.75 mm = where the bottom curve z_b(x) of the GB-aligned base last stops climbing faster than 45° going forward (the
    # convention of ``wrap.heel_point_x``; 0.5 / 2.0 as the slope give 7.0 / 2.75 mm). The original definition (GB/T 2703) is NOT checked.
    # 0.0 reproduces frame version 1 (the lattice origin taken as the heel point), kept for the transition and for old results.
    heel_point_x: float = 4.75
    ball_girth: Band = field(
        default_factory=lambda: Band(
            -3.0, 4.0, "[G, S1, S4] running last − foot ball girth: +2.5 (men) / −2.5 (women); the upper tensions on the foot"
        )
    )
    ball_width: Band = field(
        default_factory=lambda: Band(
            0.0, 4.0, "[lit] Witana 2004 neutral fit ≈ 8 mm total (2-D outline); Menz 2014 ball width +1.4; sport: tighter"
        )
    )
    instep_girth: Band = field(
        default_factory=lambda: Band(
            0.0, 7.0, "[G, S1] running last instep girth (跗围) − foot instep girth (跗围, GB oblique section IG_GB): +5.5 (men) / +1.0 (women); "
            "laces adjust, wide loose side"
        )
    )
    heel_width: Band = field(default_factory=lambda: Band(-2.0, 2.0, "[est] the heel cup must hold the heel"))
    toe_thickness: Band | None = None  # last − foot height of the u = 0.90 section: report only (see the class docstring)
    instep_height: Band | None = field(
        default_factory=lambda: Band(
            -1.0, None, "[est] geometric guard, not a fit band: the last may not be lower than the foot's instep (1 mm for the soft "
            "tissue); the lower limit of the learning thread's working band [-1, +4] (low confidence; the GB standard has no instep height); "
            "tight side only; ``None`` reports the instep height as a diagnostic"
        )
    )
    heel_protrusion: Band = field(
        default_factory=lambda: Band(
            3.0, 5.5, "[G, S1] running last − foot heel protrusion height: +4.3 (men) / +3.9 (women), the last value already includes "
            "the insole (no insole thickness is added again); the band is only 2.5 mm wide, so only the tight side is constrained"
        )
    )
    loose_report_only: tuple = ("heel_protrusion",)  # quantities whose loose side is reported, not constrained
    # quantities whose two sides are both reported, not constrained. Default: the heel protrusion only (a design check on the
    # style parameter, decision thread 2026-10-16). The GB instep girth is constrained again now that the base last is the
    # GB-aligned one (``base_last``); with the unreshaped Open Run template put ``instep_girth`` here (it needs +19 mm and lifts
    # the instep by 9–12 mm to get it)
    report_only: tuple = ("heel_protrusion",)

    @property
    def frame_offset(self) -> float:
        """The pternion's distance behind the lattice origin: x_last = x_foot − frame_offset (= heel_clearance − heel_point_x)."""
        return self.heel_clearance - self.heel_point_x

    @property
    def frame_version(self) -> int:
        """1: the lattice origin is taken as the last's heel point (heel_point_x = 0); 2: the GB bottom endpoint is heel_point_x ahead of it."""
        return 1 if self.heel_point_x == 0.0 else 2

    def band(self, name: str) -> Band:
        b = getattr(self, name)
        if not isinstance(b, Band):
            raise KeyError(name)
        return b

    def tight_only_quantities(self) -> frozenset:
        """Contract names (BG, IG_GB, HW, BW) of the rows designed on their tight side only: the loose limit was raised (``Band.loose_slack`` > 0, the
        alternative design) or is absent. The loose side of such a row is tolerated looseness, not a promise (``quality.assess(tight_only=...)``)."""
        out = set()
        for row, name in (("ball_girth", "BG"), ("instep_girth", "IG_GB"), ("heel_width", "HW"), ("ball_width", "BW")):
            b = getattr(self, row, None)
            if isinstance(b, Band) and row not in self.report_only and (b.loose_slack > 0 or b.hi is None):
                out.add(name)
        return frozenset(out)

    def report_only_quantities(self) -> frozenset:
        """Contract names (BG, IG_GB, HW, BW) of the rows that are reported, not designed on (``report_only``): a σ-exceeds-task flag of such a row
        changes nothing in the design, so it is information only (``quality.assess(report_only=...)``)."""
        rows = (("ball_girth", "BG"), ("instep_girth", "IG_GB"), ("heel_width", "HW"), ("ball_width", "BW"))
        return frozenset(name for row, name in rows if row in self.report_only)

    def names(self) -> list[str]:
        """Names of all bands (the quantities of the optimiser, except the toe allowance → size)."""
        return [f.name for f in fields(self) if isinstance(getattr(self, f.name), Band)]

    def active(self, name: str) -> bool:
        """The quantity has a band (``toe_thickness`` has none by default; ``instep_height`` has the tight-side floor)."""
        return isinstance(getattr(self, name, None), Band)


@dataclass
class GradingSteps:
    """Increments of the base last (mm). ``length`` … ``size_quantum`` act in ``grading.py``; the other per-size and
    per-type steps are held here (tagged with their source) for the height controls and for the discrete type
    selection (``type_quantum_girth``) but are not applied by the grading itself."""

    # per half-size (5 mm of foot length): GB/T 3293-2017 table 6, men 255 column [G]
    length: float = 5.0  # last bottom length
    ball_girth: float = 3.5
    instep_girth: float = 3.6
    basic_width: float = 1.3
    forefoot_width: float = 1.3
    toe_thickness: float = 0.4  # 头厚 (women 0.3)
    heel_protrusion_height: float = 0.3  # 后跟突点高
    back_height: float = 1.4  # 后身高
    total_front_spring: float = 0.4  # 总前跷
    size_quantum: float = 5.0  # length quantum of whole half-sizes (mm); 0 = continuous size
    # per fit type (a half type is half of it)
    type_ball_girth: float = 7.0  # [G 4.2.3]
    type_instep_girth: float = 7.0  # [est] same as the ball girth (S1: instep coefficient = ball-girth coefficient)
    type_basic_width: float = 2.5  # [est] 89/249 × 7 (G table 6: basic width / ball girth); G 4.5.1 only allows ± half a type
    type_height: float = 0.7  # [est, low] toe thickness / heel protrusion height per type; adjustable
    # fit-type quantum on the ball girth (mm); None = continuous fit type (development default; 7.0 would be
    # the full type, 3.5 the half type)
    type_quantum_girth: float | None = None
    source: str = "G (per-size steps, ball-girth type step), est (instep girth, width and height type steps)"


@dataclass
class FFDConfig:
    """FFD control lattice (Sederberg, Bernstein) and design-variable policy."""

    length_basis: str = "bspline"  # along the length: "bspline" (local support, default) or "bernstein" (global, first version)
    bspline_degree: int = 3  # degree of the length B-spline
    n_length: int = 11  # control planes along the length (11 with the cubic B-spline: full decoupling of the instep and ball sections; six with the Bernstein basis)
    n_width: int = 4  # across the width (degree 3)
    n_height: int = 4  # in height (degree 3)
    d_max: float = 8.0  # cumulative bound |d_i| ≤ d_max, mm (guards against over-deformation) [decision thread 2026-10-16]
    d_step: float = 4.0  # bound of one linearisation round, mm: |d − d_lin| ≤ d_step (trust region of the sequential solve)
    pad: float = 2.0  # lattice box padding around the last, mm
    toe_weight: float = 25.0  # extra weight on the toe-box variables (style: keep the toe shape)
    w_second_diff: float = 1.0  # weight of the lattice second-difference smoothness energy
    w_arap: float = 1.0  # weight of the linearised ARAP energy on the section control net
    w_ridge: float = 1e-3  # tiny ridge so that the Hessian stays positive definite

    @property
    def n_var(self) -> int:
        """Number of design variables of ``SectionFFD``: per control plane 4 stretches, a lift and a dome, and a shift on
        the interior planes (7·n_length − 2: 75 for the default 11 planes, 40 for the six-plane Bernstein layout)."""
        return 7 * int(self.n_length) - 2


@dataclass
class ShoeConfig:
    bands: AllowanceBands = field(default_factory=AllowanceBands)
    steps: GradingSteps = field(default_factory=GradingSteps)
    ffd: FFDConfig = field(default_factory=FFDConfig)
    # insole thickness (mm): heights are compared as last height − insole − foot height. The last dimensions of the
    # standard already include the inner structure of the shoe → 0 [decision thread 2026-10-16]
    insole_thickness: float = 0.0
    # registration of the foot's measuring planes on the last (part-1 spec v2.2 4.5, "same position"): "absolute" →
    # x_last = x_foot − frame_offset (the pternion lies heel_clearance behind the last's bottom endpoint), "fraction" (legacy)
    # → x_last = x_foot · L_last / FL (same fraction of the own length)
    section_pairing: str = "absolute"
    sex: str | None = None  # None: band centres are the targets; "male" / "female": GB table 6 targets (``for_sex``)
    sources: dict = field(default_factory=lambda: dict(SOURCES))  # meaning of the source tags in the bands/steps

    @staticmethod
    def alternative(slack: dict | None = None, heel_width: str = "report") -> "ShoeConfig":
        """The alternative design (the default when the parts are connected; ``ShoeConfig()`` is the two-sided control): BG and IG_GB keep their
        tight side, the loose limit is raised by ``slack`` (default ``ALTERNATIVE_SLACK``, placeholders). Load the foot input with
        ``load_foot_input(..., tight_only=cfg.bands.tight_only_quantities(), report_only=cfg.bands.report_only_quantities())``.

        ``heel_width`` (decision thread 2026-10-23): ``"report"`` (default) leaves the heel width HW out of the design — the row is reported, not
        constrained (``report_only``), and the heel width of the last is that of the graded base last. None of the HW sources measured so far
        (fitted mesh, B4 regression, shell section, shell direct reading) is an unbiased input for the tight side: against the scans all are off by
        more than 3.5 mm (selection thread, 2026-10-23), too narrow ones press the heel and too wide ones let it slip. ``"tight"`` is the earlier alternative design (HW on its tight side, loose limit raised by ``slack["heel_width"]``), kept for the
        stored HW studies (``alt_width_slack.py``) and the paper C8 numbers."""
        if heel_width not in ("report", "tight"):
            raise ValueError(f"heel_width must be 'report' or 'tight', got {heel_width!r}")
        cfg = ShoeConfig()
        widen_loose_limits(cfg.bands, ALTERNATIVE_SLACK if slack is None else slack)
        if heel_width == "report":
            cfg.bands.report_only = tuple(dict.fromkeys((*cfg.bands.report_only, "heel_width")))
        return cfg

    @staticmethod
    def for_sex(sex: str) -> "ShoeConfig":
        """Defaults with the targets and the 后容差 of GB/T 3293-2017 table 6 for ``"male"`` (255, type 2.5) or
        ``"female"`` (235, type 1.5)."""
        if sex not in GB_TARGETS:
            raise ValueError(f"sex must be one of {sorted(GB_TARGETS)}, got {sex!r}")
        t = GB_TARGETS[sex]
        cfg = ShoeConfig(sex=sex)
        cfg.bands.heel_clearance = t["heel_clearance"]
        cfg.bands.toe.target = t["toe_allowance"]
        cfg.bands.ball_girth.target = t["ball_girth"]
        cfg.bands.heel_protrusion.target = t["heel_protrusion"]
        if sex == "female":
            cfg.steps.toe_thickness = 0.3
        return cfg

    # -- I/O ------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ShoeConfig":
        """Missing keys keep their defaults; unknown keys are ignored."""

        def flat(cls, dd):
            return cls(**{f.name: dd[f.name] for f in fields(cls) if f.name in dd})

        cfg = ShoeConfig()
        if "bands" in d:
            kw = {}
            for f in fields(AllowanceBands):
                if f.name not in d["bands"]:
                    continue
                v = d["bands"][f.name]
                kw[f.name] = Band(**v) if isinstance(v, dict) else (tuple(v) if f.name in ("loose_report_only", "report_only") else v)
            cfg.bands = AllowanceBands(**kw)
        if "steps" in d:
            cfg.steps = flat(GradingSteps, d["steps"])
        if "ffd" in d:
            cfg.ffd = flat(FFDConfig, d["ffd"])
        for k in ("section_pairing", "insole_thickness", "sex"):
            if k in d:
                setattr(cfg, k, d[k])
        if cfg.section_pairing not in ("absolute", "fraction"):
            raise ValueError(f"section_pairing must be 'absolute' or 'fraction', got {cfg.section_pairing!r}")
        return cfg

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def from_json(path) -> "ShoeConfig":
        return ShoeConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
