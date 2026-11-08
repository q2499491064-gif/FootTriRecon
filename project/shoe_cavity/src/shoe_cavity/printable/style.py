"""Style, printer and material parameters of the printable shoe (task 7). Every number is a field; nothing is hard-coded
in the geometry code. All lengths in mm. The last frame is used throughout: x from the heel-back to the toe, y to the
left (lateral for a left foot), z up, the ball of the last at z ≈ 0.

Sources of the defaults: wall 1.5–2.5 mm is the decision-thread range for a TPU shell; the build volume of the Bambu Lab
X1-Carbon and P2S is 256 × 256 × 256 mm (manufacturer FAQ/specification pages, 2026); the TPU 95A values are starting
points from the filament maker's page and community practice, not calibrated (see ``SlicerProfile.notes``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

WALL_RANGE_RECOMMENDED = (1.5, 2.5)  # cavity-face offset of the TPU shell (decision thread 2026-10-16)
WALL_RANGE_HARD = (1.2, 3.5)  # outside this the style is rejected


@dataclass
class ShoeStyle:
    """Style parameters. The cavity (inner face of the shell) is the optimised last; nothing here changes the fit."""

    # --- upper shell -------------------------------------------------------------------------------------------
    wall_upper: float = 2.0  # offset of the outer face from the cavity (recommended 1.5–2.5)
    wall_heel_counter: float = 2.5  # thicker shell around the heel (counter)
    heel_counter_x: float = 0.30  # counter reaches this fraction of the last length from the heel back
    heel_counter_height: float = 40.0  # … and this high above the lasting edge (smooth fade over 8 mm)
    cavity_offset: float = 0.0  # added to the cavity (outward), the printing compensation of the first print
    # --- collar / opening (style, set separately from the fit: task 7 requirement) ---------------------------------
    collar_height: float = 55.0  # rear topline above the heel seat of the last (lowest point at x = 0.12 L)
    collar_plateau_x: float = 0.30  # the topline stays at the collar height up to this fraction of L, then falls
    throat_x: float = 0.52  # front end of the opening, fraction of L
    throat_depth: float = 12.0  # the opening ends this far below the dorsum top at throat_x
    throat_radius: float = 8.0  # rounding of the opening's front end
    # --- lasting edge and sole ----------------------------------------------------------------------------------
    edge_mode: str = "plane"  # "plane": the shell's lower edge lies in ONE plane (the shell stands on it when printed, the sole cup
    # is higher where the last bottom is lower); "follow": the edge follows the last bottom (curved, no flat print base)
    edge_height: float = 8.0  # lasting edge (shell/sole boundary) above the lowest line of the last (the plane touches the highest point)
    edge_slope: float = 1.0  # steepest rise of the lower shell edge along x (45°): the steep heel-back / toe-cap ends of the last bottom
    # would otherwise leave a knife-edge cliff
    cup_wrap: float = 10.0  # the sole cup reaches this far above the lasting edge (glue overlap with the shell)
    flare_heel: float = 2.5  # outsole outline beyond the shell at the heel back
    flare_mid: float = 4.0  # … at the waist
    flare_fore: float = 3.0  # … at the forefoot
    forefoot_stack: float = 22.0  # sole thickness under the ball (last bottom → ground); heel stack = this + heel rise of the last
    toe_spring: float = 8.0  # rise of the ground line at the toe tip
    rocker_start: float = 0.72  # fraction of L where the ground line starts to rise
    heel_bevel_length: float = 25.0  # heel-strike bevel: length along x …
    heel_bevel_height: float = 8.0  # … and rise of the ground line at the heel back
    ground_chamfer: float = 2.0  # 45° chamfer of the outsole edge on the build plate side
    min_sole: float = 8.0  # smallest allowed sole thickness under the foot (checked)

    def validate(self) -> list[str]:
        """Raises on impossible values, returns warnings for values outside the recommended ranges."""
        warn = []
        for name in ("wall_upper", "wall_heel_counter"):
            v = getattr(self, name)
            if not WALL_RANGE_HARD[0] <= v <= WALL_RANGE_HARD[1]:
                raise ValueError(f"{name} = {v} mm outside {WALL_RANGE_HARD}")
            if not WALL_RANGE_RECOMMENDED[0] <= v <= WALL_RANGE_RECOMMENDED[1]:
                warn.append(f"{name} = {v} mm outside the recommended {WALL_RANGE_RECOMMENDED} mm")
        for name in ("collar_height", "throat_depth", "edge_height", "cup_wrap", "forefoot_stack", "min_sole"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.1 < self.collar_plateau_x < self.throat_x < 0.9:
            raise ValueError("need 0.1 < collar_plateau_x < throat_x < 0.9")
        if self.edge_mode not in ("plane", "follow"):
            raise ValueError("edge_mode must be 'plane' or 'follow'")
        if min(self.flare_heel, self.flare_mid, self.flare_fore) < 2.0:
            raise ValueError("flare < 2 mm leaves a cup wall too thin to print")
        return warn

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ShoeStyle":
        names = {f.name for f in fields(ShoeStyle)}
        extra = set(d) - names
        if extra:
            raise KeyError(f"unknown style keys: {sorted(extra)}")
        return ShoeStyle(**d)

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @staticmethod
    def from_json(path) -> "ShoeStyle":
        return ShoeStyle.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class JointSpec:
    """Dovetail ("puzzle") joint where a piece is cut to fit the build volume: tabs of the rear piece reach into pockets
    of the front piece, pocket = tab + ``gap`` all round (glue clearance)."""

    pitch: float = 36.0  # tab spacing along the cut (ring length of the shell, y of the sole)
    neck: float = 7.0  # tab neck width
    head_radius: float = 6.0  # tab head radius (head wider than neck → undercut)
    depth: float = 9.0  # head centre distance behind… in front of the cut plane
    gap: float = 0.3  # clearance of the pocket
    ring_radius: float = 45.0  # unwrapping radius of the shell sections (tab positions only)


@dataclass
class PrinterSpec:
    name: str = "Bambu Lab X1-Carbon / P2S"
    volume: tuple = (256.0, 256.0, 256.0)
    margin: float = 4.0  # unusable strip on every side (skirt, purge, nozzle clearance)
    min_bed_contact: float = 150.0  # mm², smallest flat area on the plate (a ring base of a thin shell is 400-700 mm²; add a brim)
    min_support_ratio: float = 0.5  # the convex hull of the flat contact must cover this fraction of the footprint
    overhang_bin: float = 2000.0  # mm²: overhang differences below this are ties, the larger flat contact then wins
    preferred_height: float = 130.0  # TPU parts taller than this wobble under the print head: lower orientations are preferred

    @property
    def usable(self) -> tuple:
        return tuple(v - 2 * self.margin for v in self.volume)


@dataclass
class SlicerProfile:
    """Starting values for TPU 95A on the X1-Carbon / P2S, to be calibrated on the first prints (documentation only: the
    package does not run a slicer). Zones are x ranges (fraction of the sole length) of the sole body."""

    material: str = "TPU 95A (Bambu TPU 95A HF as the reference)"
    density: float = 1.20  # g/cm³
    nozzle_temp: float = 230.0
    bed_temp: float = 35.0
    layer_height: float = 0.20
    line_width: float = 0.42
    max_volumetric_speed: float = 6.0  # mm³/s (maker rating 12 for the HF grade; 3.6 for ordinary 95A)
    outer_speed: float = 40.0  # mm/s
    min_wall: float = 1.2  # thinnest wall the plan accepts (three loops of 0.42 mm + rounding)
    wall_loops_upper: int = 4
    wall_loops_sole: int = 3
    top_bottom_layers: int = 5
    infill_pattern: str = "gyroid"
    zones: dict = field(default_factory=lambda: {"heel": (0.0, 0.30, 25.0), "mid": (0.30, 0.62, 20.0), "fore": (0.62, 1.0, 15.0)})
    notes: str = (
        "Starting values, not calibrated: dry the filament first (70 °C, 8 h); keep retraction short and slow or off; "
        "check cooling and bed adhesion on the first plate; raise infill in the heel zone first if the sole feels soft."
    )
