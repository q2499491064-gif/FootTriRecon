"""The base lasts that the cavity design starts from (committed lattices, no STL needed).

``"openrun"``  the Open Run EU42 template as fitted (``openrun.py`` / ``last_param.fit_lattice``);
``"gb"``       the same template reshaped once, smoothly, to the GB/T 3293 running-last proportions ("GB-aligned base last",
               ``scripts/build_gb_base_last.py``): instep girth (GB oblique section) = ball girth + 3 mm, instep height =
               a reference foot's + 5 mm; ball width, ball girth, heel width, toe thickness, ball height, heel protrusion and
               the sole (heel rise, toe spring, pitch) unchanged.

Both are derivative data of Open Run (CC BY-SA 4.0, see ``docs/NOTICE.md``).
"""
from __future__ import annotations

from pathlib import Path

from .config import ShoeConfig
from .last_param import LastLattice

DOCS = Path(__file__).resolve().parents[2] / "docs"
BASE_LASTS = {
    "openrun": DOCS / "openrun42_lattice_S21_M32.npz",
    "gb": DOCS / "openrun42_gb_lattice_S21_M32.npz",
}
DEFAULT_BASE_LAST = "gb"


def load_base_last(name: str = DEFAULT_BASE_LAST) -> LastLattice:
    """The committed base-last lattice ``name`` (``"gb"`` default, ``"openrun"`` the unreshaped template)."""
    try:
        return LastLattice.load(BASE_LASTS[name])
    except KeyError:
        raise KeyError(f"unknown base last {name!r}; choose from {sorted(BASE_LASTS)}") from None


def reference_foot(L: float, cfg: ShoeConfig | None = None, fw_frac: float = 100.0 / 272.0, ih_frac: float = 0.265):
    """Synthetic foot (``foot_dev``, measured with the spec-v2.2 implementation) that a last of length ``L`` fits at the centre
    of the toe-allowance band: FL = L + heel clearance − band centre, FW = ``fw_frac``·FL, IH = ``ih_frac``·FL. Its measuring
    planes are the ones the GB-aligned base last is shaped in; nothing in it comes from a real person."""
    from .contract import dev_foot_input
    from .foot_dev import SyntheticFootParams, synthetic_foot

    cfg = cfg or ShoeConfig()
    fl = L + cfg.bands.frame_offset - cfg.bands.toe.centre
    V, F = synthetic_foot(SyntheticFootParams(FL=fl, FW=fw_frac * fl, IH=ih_frac * fl))
    return dev_foot_input(V, F, "left", axis="given")
