"""The footbed of ``plantar.design_footbed`` on the voxel frame of ``lattice_shoe``: support surface cut into the cavity and sheet
thickness of the sole lattice from the bed modulus.

    fr2 = raise_cavity_floor(fr, fp, fb)          # cavity = last with the support surface as its floor where b > 0
    c.sole_t = sole_sheet_thickness(fr, fp, fb)   # (nx, ny, 1) gyroid sheet thickness (mm) under the footbed; nan elsewhere
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from ..plantar import Footbed, Footprint, lattice_density
from .lattice_shoe import Frame, smax


def _to_frame(fr: Frame, fp: Footprint, cell_values: np.ndarray, fill: float) -> np.ndarray:
    """Cell values of the footprint → (nx, ny) on the frame grid (bilinear; ``fill`` outside the footprint)."""
    F = np.full(fp.mask.shape, fill, float)
    F.reshape(-1)[fp.cells] = cell_values
    itp = RegularGridInterpolator((fp.x, fp.y), F, bounds_error=False, fill_value=fill)
    X, Y = np.meshgrid(fr.grid.x, fr.grid.y, indexing="ij")
    return itp(np.c_[X.reshape(-1), Y.reshape(-1)]).reshape(X.shape)


def support_height(fr: Frame, fp: Footprint, fb: Footbed, smooth_mm: float = 3.0) -> np.ndarray:
    """(nx, ny) height (mm) of the support surface above the cavity floor on the frame grid, smoothed so that no step is printed."""
    b = _to_frame(fr, fp, fb.b, 0.0)
    return gaussian_filter(b, smooth_mm / fr.grid.h).astype(np.float32)


def raise_cavity_floor(fr: Frame, fp: Footprint, fb: Footbed, smooth_mm: float = 3.0, min_b: float = 0.15) -> Frame:
    """A frame whose last SDF has the footbed as its floor: the cavity is the last, intersected with the half space above the support
    surface (zb(x, y) + b(x, y)) where b > ``min_b``. Everything that is built from ``sdL`` (shell offset, liner, subtraction of the
    cavity) follows."""
    b = support_height(fr, fp, fb, smooth_mm)
    zs = np.where((b > min_b) & np.isfinite(fr.zb), np.nan_to_num(fr.zb, nan=0.0) + b, -1e3).astype(np.float32)
    sd = smax(fr.sdL, zs[:, :, None] - fr.Z, 0.8).astype(np.float32)
    return dataclasses.replace(fr, sdL=sd)


def sole_sheet_thickness(fr: Frame, fp: Footprint, fb: Footbed, period: float = 10.0, E_solid: float = 8.0, exponent: float = 2.0, t_min: float = 0.4, t_max: float = 1.6) -> np.ndarray:
    """Gyroid sheet thickness (mm) under the footbed that gives the bed modulus E(x, y):  ρ = (E / E_s)^(1/n),  t = ρ · period / 3.09
    (volume fraction of a thin gyroid sheet, checked against the SDF used here). nan outside the footprint (the style's own profile
    applies there). E_s and n are assumptions until a coupon is tested."""
    E = _to_frame(fr, fp, fb.E, np.nan)
    inside = np.isfinite(E)
    Ef = np.where(inside, E, np.nanmean(E))
    Ef = gaussian_filter(Ef, 6.0 / fr.grid.h)
    t = np.clip(lattice_density(Ef, E_solid, exponent) * period / 3.09, t_min, t_max)
    return np.where(inside, t, np.nan).astype(np.float32)[:, :, None]
