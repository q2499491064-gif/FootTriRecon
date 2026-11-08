"""Correct the forefoot of an observed foot mesh towards the top-view photo outline (the "D" entry of the forefoot interface).

The photo outline is the outermost envelope of the forefoot as the top camera sees it, not a section at one height. What it is compared with must therefore be
the same kind of quantity taken from the mesh: ``outline_fn(V, F) → (M, 2)`` returns the outline of a mesh as the photo pipeline would extract it (render the mesh
with the same top camera and intersect the rays with the plane z = z_ref; supplied by the top-view forefoot code and injected here so that this package does not
import it). ``plan_envelope`` is an orthographic stand-in (tests, synthetic feet) that takes the outermost points of the mesh seen from above.

Everything is in the canonical left-foot frame (pternion at the origin, +x towards the toes, lateral +y). Both outlines are put on the same polar grid about a centre
``c`` at the station where the outlines start (u = ``u_from``): r(θ), θ from −90° (medial) through 0° (the toes) to +90° (lateral); the radial difference
δ(θ) = r_photo − r_mesh is the deviation along the outline normal to a good approximation for a forefoot (star-shaped about c). δ is shrunk by the inverse-variance
weight σ_m² / (σ_m² + σ_o²) (σ_m: σ of the mesh forefoot against the scan, from the development set; σ_o: σ of the photo outline, from the file), set to 0 where the
file marks the outline unvalidated, smoothed along the arc, and applied to the vertices in front of the station as a radial change r' = r + δ*(θ)·(r / r_env(θ))·h,
h = a ramp in x (0 at ``u_from``, 1 at ``u_full``) times a fade in height (1 up to ``z_fade[0]``, 0 from ``z_fade[1]``). The step is repeated while the residual falls.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .foot_measure import resample_points


@dataclass
class WarpInfo:
    rms_before: float  # mm, radial difference photo − mesh over the validated part, before the first step
    rms_after: float
    iterations: int
    applied: bool  # False if the step did not reduce the residual and the mesh was returned unchanged
    max_shift: float  # mm, largest vertex displacement


def _polar(xy: np.ndarray, c: np.ndarray):
    d = xy - c
    return np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])


def _radial_profile(xy: np.ndarray, c: np.ndarray, th_grid: np.ndarray, how: str) -> np.ndarray:
    """r(θ) of an outline on ``th_grid``: 'interp' for an ordered polyline, 'envelope' for a point cloud (largest r per bin)."""
    th, r = _polar(xy, c)
    if how == "interp":
        o = np.argsort(th)
        return np.interp(th_grid, th[o], r[o])
    bins = np.clip(np.searchsorted(th_grid, th), 0, len(th_grid) - 1)
    env = np.full(len(th_grid), -np.inf)
    np.maximum.at(env, bins, r)
    ok = np.isfinite(env)
    if not ok.any():
        raise ValueError("no points in front of the centre")
    return np.interp(th_grid, th_grid[ok], env[ok])


def plan_envelope(V: np.ndarray, F: np.ndarray, centre: np.ndarray, n_theta: int = 181, h: float = 1.0) -> np.ndarray:
    """Orthographic outline of a mesh seen from above: for every direction θ in front of ``centre`` the outermost surface point (the polar envelope of the
    mesh points projected on the floor), returned as an ordered (n_theta, 2) polyline medial → toe → lateral."""
    P = resample_points(V, F, h)[:, :2]
    P = P[P[:, 0] >= centre[0]]
    th_grid = np.linspace(-np.pi / 2, np.pi / 2, n_theta)
    r = _radial_profile(P, centre, th_grid, "envelope")
    return centre + np.c_[r * np.cos(th_grid), r * np.sin(th_grid)]


def _ramp(t: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


def warp_forefoot(
    V: np.ndarray,
    F: np.ndarray,
    photo_xy: np.ndarray,
    photo_sigma: np.ndarray | float,
    sigma_mesh: float,
    FL: float,
    outline_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    photo_weight: np.ndarray | None = None,
    u_from: float = 0.55,
    u_full: float = 0.70,
    z_fade: tuple = (40.0, 70.0),
    smooth_mm: float = 4.0,
    max_iter: int = 3,
    n_theta: int = 181,
) -> tuple[np.ndarray, WarpInfo]:
    """Return the vertices of the mesh with its forefoot (x ≥ ``u_from``·FL) moved so that its outline meets the photo outline, and a ``WarpInfo``.

    ``photo_xy`` (N, 2): the photo outline in the canonical frame, medial → toe → lateral; ``photo_sigma``: its σ (mm, scalar or per point); ``photo_weight``: 1 where
    the outline is validated, 0 where not (``ForefootInput.outline_weight``); ``sigma_mesh``: σ of the mesh forefoot outline against the scan (mm, no default: it comes
    from the development set); ``outline_fn``: the mesh outline as the photo pipeline would see it (default ``plan_envelope`` about the same centre)."""
    V = np.asarray(V, float)
    c = np.array([u_from * FL, 0.5 * (photo_xy[0, 1] + photo_xy[-1, 1])])
    th_grid = np.linspace(-np.pi / 2, np.pi / 2, n_theta)
    r_photo = _radial_profile(np.asarray(photo_xy, float), c, th_grid, "interp")
    th_p, _ = _polar(np.asarray(photo_xy, float), c)
    w_val = np.ones(len(th_grid)) if photo_weight is None else np.interp(th_grid, np.sort(th_p), np.asarray(photo_weight, float)[np.argsort(th_p)])
    sig_o = np.interp(th_grid, np.sort(th_p), np.broadcast_to(np.asarray(photo_sigma, float), (len(th_p),))[np.argsort(th_p)])
    shrink = sigma_mesh**2 / (sigma_mesh**2 + sig_o**2) * (w_val > 0.5)
    if outline_fn is None:
        outline_fn = lambda V_, F_: plan_envelope(V_, F_, c, n_theta)  # noqa: E731
    arc = r_photo * (th_grid[1] - th_grid[0])  # mm per grid step
    k = max(1, int(round(smooth_mm / max(arc.mean(), 1e-9))))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    ker /= ker.sum()

    def smooth(a):
        pad = np.pad(a, 3 * k, mode="edge")
        return np.convolve(pad, ker, mode="valid")

    def residual(W_):
        r_m = _radial_profile(outline_fn(W_, F), c, th_grid, "interp")
        d = r_photo - r_m
        return r_m, d, (float(np.sqrt(np.mean(d[w_val > 0.5] ** 2))) if (w_val > 0.5).any() else 0.0)

    W = V.copy()
    r_mesh, delta, rms0 = residual(W)
    rms = [rms0]
    for _ in range(max_iter):
        d_star = smooth(delta * shrink)
        th, r = _polar(W[:, :2], c)
        r_env = np.interp(th, th_grid, r_mesh)
        dv = np.interp(th, th_grid, d_star)
        hx = _ramp((W[:, 0] - c[0]) / max((u_full - u_from) * FL, 1e-9))
        hz = 1.0 - _ramp((W[:, 2] - z_fade[0]) / max(z_fade[1] - z_fade[0], 1e-9))
        gain = np.where((W[:, 0] > c[0]) & (np.abs(th) <= np.pi / 2), dv * np.clip(r / np.maximum(r_env, 1e-9), 0.0, 1.2) * hx * hz, 0.0)
        Wn = W.copy()
        Wn[:, 0] += gain * np.cos(th)
        Wn[:, 1] += gain * np.sin(th)
        r_new, d_new, rms_new = residual(Wn)
        if rms_new >= rms[-1] - 1e-9:  # no better: keep the mesh of the last good step
            break
        W, r_mesh, delta = Wn, r_new, d_new
        rms.append(rms_new)
    return W, WarpInfo(rms_before=rms[0], rms_after=rms[-1], iterations=len(rms) - 1, applied=len(rms) > 1, max_shift=float(np.linalg.norm(W - V, axis=1).max()))
