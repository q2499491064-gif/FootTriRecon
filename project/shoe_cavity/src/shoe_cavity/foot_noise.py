"""Simulated observation error of a foot surface (for the wrap evaluation): what a reconstruction of the foot gets wrong.

The error along the normal is a smooth random field (a bulge or a hollow that spans a few centimetres: shape the observation
cannot tell from the foot itself) plus white noise, and the whole foot is scaled a little in length and width (the global
errors of FL and FW). ``sigma`` is the RMS of the smooth part over the covered surface in mm; every number is an assumption
until the part-1 reconstruction error has been measured on the surface (not only on FL / FW / girths).
"""
from __future__ import annotations

import numpy as np

from .wrap import vertex_normals


def perturb_foot(
    V: np.ndarray,
    F: np.ndarray,
    FL: float,
    FW: float,
    rng: np.random.Generator,
    sigma: float = 1.5,
    ell: float = 25.0,
    sigma_white: float = 0.5,
    sd_FL: float = 1.2,
    sd_FW: float = 1.5,
    n_centres: int = 90,
    z_max: float = 110.0,
) -> np.ndarray:
    """Perturbed vertices (same connectivity). Smooth field: Gaussian bumps (width ``ell``) at random surface points with
    N(0, 1) weights, scaled to RMS ``sigma`` over the vertices below ``z_max``; plus ``sigma_white``; plus a scaling of x by
    1 + e_FL/FL and of y about the foot axis by 1 + e_FW/FW."""
    N = vertex_normals(V, F)
    low = np.flatnonzero(V[:, 2] < z_max)
    cen = V[rng.choice(low, size=n_centres, replace=False)]
    f = np.zeros(len(V))
    for c in cen:
        f += rng.standard_normal() * np.exp(-0.5 * np.sum((V - c) ** 2, axis=1) / ell**2)
    rms = float(np.sqrt(np.mean(f[low] ** 2)))
    f = f / max(rms, 1e-12) * sigma + sigma_white * rng.standard_normal(len(V))
    W = V + N * f[:, None]
    W[:, 0] *= 1.0 + rng.normal(0.0, sd_FL) / FL
    W[:, 1] *= 1.0 + rng.normal(0.0, sd_FW) / FW
    return W


def _smooth_ramp(t: np.ndarray) -> np.ndarray:
    """0 → 1 cosine ramp for t in [0, 1]."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


def heel_shape_bias(
    V: np.ndarray,
    FL: float,
    low_mm: float = 0.0,
    mid_mm: float = 0.0,
    hw_mm: float = 0.0,
    rear_frac: float = 0.30,
    z_low: float = 25.0,
    z_mid: tuple[float, float] = (25.0, 75.0),
    z_top: float = 110.0,
    u_hw: float = 0.16,
    hw_z: tuple[float, float] = (1.0, 25.0),
    hw_fade: tuple[float, float] = (0.24, 0.36),
) -> np.ndarray:
    """A systematic heel error of a reconstructed foot (canonical frame of the true foot: x = 0 at the pternion, +x towards the toes, z up).

    ``low_mm`` moves the rear surface below ``z_low`` forward by that much (the lower heel is cut short), ``mid_mm`` the rear surface
    between the heights ``z_mid`` (positive forward, negative backward); the displacement is along x, 1 at the rear and fading with
    a cosine to 0 at ``rear_frac``·FL in front of the pternion, linear in z between the plateaus and fading to 0 at ``z_top``. The
    rearmost point therefore moves up when ``low_mm`` > ``mid_mm`` (HPH grows). ``hw_mm`` narrows the heel: the section at u = ``u_hw``
    (points ``hw_z`` above the floor) loses that much width, scaled about its centre line; the scaling is 1 up to x = ``hw_fade[0]``·FL, fades to 0 at ``hw_fade[1]``·FL (the zone border
    of the midfoot is 0.22·FL; the section itself must lie inside the plateau) and fades over z ∈ [30, 70] mm. All three are zero → V is returned unchanged. Pure geometry, no noise: the observed foot is measured again
    from scratch by the caller, so a rigid part of the error disappears in the foot's own frame and only the shape change stays."""
    W = np.array(V, float, copy=True)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    if low_mm != 0.0 or mid_mm != 0.0:
        z_a, z_b = z_mid
        d = np.interp(z, [0.0, z_low, z_a, z_b, z_top], [low_mm, low_mm, mid_mm, mid_mm, 0.0])
        d = np.where(z < z_a, low_mm + (mid_mm - low_mm) * _smooth_ramp((z - z_low) / max(z_a - z_low, 1e-9)), d)
        g = 1.0 - _smooth_ramp(x / (rear_frac * FL))
        W[:, 0] = x + d * g
    if hw_mm != 0.0:
        sec = (np.abs(x - u_hw * FL) < 2.0) & (z >= hw_z[0]) & (z <= hw_z[1])
        if not sec.any():
            raise ValueError("no vertices in the heel-width section")
        y_c = 0.5 * (y[sec].min() + y[sec].max())
        HW0 = float(y[sec].max() - y[sec].min())
        phi = _smooth_ramp(x / (0.10 * FL)) * (1.0 - _smooth_ramp((x - hw_fade[0] * FL) / ((hw_fade[1] - hw_fade[0]) * FL))) * (1.0 - _smooth_ramp((z - 30.0) / 40.0))
        W[:, 1] = y - (y - y_c) * (hw_mm / HW0 * phi)
    return W


def toe_shape_bias(V: np.ndarray, FL: float, shear_deg: float = 0.0, tip_mm: float = 0.0, u_from: float = 0.72, u_full: float = 0.86) -> np.ndarray:
    """A systematic toe error of a reconstructed foot (canonical frame of the true foot): the toe part is fitted with the wrong direction and length.

    ``shear_deg`` turns the part in front of x = ``u_from``·FL about the vertical axis through the section centre at that station by an angle that grows with a
    cosine ramp from 0 at ``u_from``·FL to ``shear_deg`` at ``u_full``·FL (positive towards +y, the lateral side of the left foot), so a toe row that points
    lateral or medial more than the true one; ``tip_mm`` moves the same part forward (negative: the toes are cut short) with the same ramp. Both zero → V is
    returned unchanged. Pure geometry, no noise, like ``heel_shape_bias``: the observed foot is measured again from scratch by the caller. The size of the
    error is a parameter, not a default: take it from the deviation of the reconstructed forefoot against the scan (top-view forefoot thread)."""
    W = np.array(V, float, copy=True)
    if shear_deg == 0.0 and tip_mm == 0.0:
        return W
    x, y = V[:, 0], V[:, 1]
    phi = _smooth_ramp((x - u_from * FL) / ((u_full - u_from) * FL))
    sec = np.abs(x - u_from * FL) < 2.0
    if not sec.any():
        raise ValueError("no vertices at the pivot station of the toe bias")
    y_p = 0.5 * (y[sec].min() + y[sec].max())
    x_p = u_from * FL
    a = np.deg2rad(shear_deg) * phi
    dx, dy = x - x_p, y - y_p
    inside = x > x_p
    W[:, 0] = np.where(inside, x_p + dx * np.cos(a) - dy * np.sin(a), x) + tip_mm * phi
    W[:, 1] = np.where(inside, y_p + dx * np.sin(a) + dy * np.cos(a), y)
    return W
