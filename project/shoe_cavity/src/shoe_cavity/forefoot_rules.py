"""Design rules that use the forefoot input (``forefoot_input``): building blocks only, no numbers.

The sizes (how much room at which HV, where the HV class line lies, how far the toe row may turn) come from the development set of the top-view forefoot
measurement and from Yu's decision; this module holds the geometry that turns a chosen amount into an extra target room (``WrapSpec.relief``) so that the rules
can be tested with synthetic samples now and wired to the numbers later.
"""
from __future__ import annotations

import numpy as np

from .wrap import SIDES, FootSamples


def _smooth_window(t: np.ndarray) -> np.ndarray:
    """1 at t = 0, 0 for |t| ≥ 1, cosine in between."""
    a = np.clip(np.abs(t), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * a)


def relief_bump(S: FootSamples, side: str, x_center: float, half_len: float, z_lo: float, z_hi: float, amount_mm: float, z_fade: float = 6.0) -> np.ndarray:
    """Extra room (mm) on one side of the foot around a station: ``amount_mm`` at ``x_center`` (foot canonical frame, mm from the pternion), falling to 0 with a
    cosine at ``half_len`` in front of and behind it; limited to the samples of that ``side`` (``wrap.SIDES``) between the heights ``z_lo`` and ``z_hi``
    above the floor, with a cosine fade of ``z_fade`` at both height ends. Use as ``WrapSpec(relief=lambda S: relief_bump(S, "medial", x_m1, ...))``."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if amount_mm < 0 or half_len <= 0 or z_hi <= z_lo:
        raise ValueError("amount_mm must be ≥ 0, half_len > 0 and z_hi > z_lo")
    on_side = S.side == SIDES.index(side)
    wx = _smooth_window((S.X[:, 0] - x_center) / half_len)
    z = S.X[:, 2]
    wz = np.clip((z - z_lo) / max(z_fade, 1e-9), 0.0, 1.0) * np.clip((z_hi - z) / max(z_fade, 1e-9), 0.0, 1.0)
    wz = 0.5 - 0.5 * np.cos(np.pi * wz)
    return amount_mm * on_side * wx * wz
