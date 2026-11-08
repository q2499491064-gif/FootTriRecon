"""Exact (specification v2.4) and soft (log-sum-exp) FL / FW for the MVP (spec 2.3).

Outer (exact): ``measure_foot`` of the specification prototype on the current mesh gives FL, FW, the foot axis, the pternion and the medial side. From
the same run the landmark bands are fixed as vertex index sets of the current mesh:

* ``front``: vertices below ``z_cap_frac * FL`` above the plantar contact in the toe region ``u >= 0.8`` (the acropodion is the foremost of them),
* ``heel``:  vertices up to the top of the heel window (the height where the pternion search stops: Achilles concavity or the calcaneus cap) with ``u <= 0.2``,
* ``m1`` / ``m5``: vertices below ``z_cap_frac * FL`` inside the medial / lateral ball windows of the specification (``u`` in ``m1_window`` / ``m5_window``).

Inner (soft): ``FL_soft = LSE_max(s[front]) - LSE_min(s[heel])`` with ``s`` the coordinate along the fixed axis, ``FW_soft = LSE_max(m[m1]) - LSE_min(m[m5])`` with
``m`` the medial coordinate, temperature ``tau_s`` (0.5 mm); the soft extremes overshoot the exact ones, ``delta_j = M_exact - M_soft`` at the current mesh
removes that bias in the constraint ``M_soft + delta_j``.
"""
import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from reconstruction.mvp.girth_measure import GIRTH_PLANES, girth_structure, soft_girth

TAU_SOFT_MM = 0.5
REPO_PROTOTYPE = Path(__file__).resolve().parents[5] / 'literature/notes/measurement_spec_prototype'


def import_prototype(path=None):
    """The specification prototype module ``foot_measure`` (default: the version committed in this repository)."""
    folder = str(Path(path) if path else REPO_PROTOTYPE)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module('foot_measure')


@dataclass
class MeasureContext:
    ax: np.ndarray
    perp: np.ndarray
    medial_sign: int
    s0: float
    L: float
    z_c: float
    z_cap: float
    z_heel_top: float
    front: np.ndarray
    heel: np.ndarray
    m1: np.ndarray
    m5: np.ndarray
    girth: dict = field(default_factory=dict)         # name (BG, IG_GB) -> GirthStructure of the current mesh (second version, spec 9)
    heel_axis: np.ndarray = None                      # H1 (v3 candidate V3-1): fixed unit axis (x, y) of the heel pin; None = no heel pin
    exact: dict = field(default_factory=dict)         # FL, FW and the other outputs of measure_foot (scalars)
    flags: list = field(default_factory=list)
    version: str = ''


def exact_context(V_mm, F, footedness, prototype, girth_names=(), ground='contact', heel_axis=None):
    """Run the specification on ``V_mm`` (mm, floor z = 0) and fix the landmark bands for the soft operator (and, for ``girth_names``, the girth structures).

    Girth grounding (second version): ``ground='contact'`` lowers the mesh by its plantar contact height z_c before measuring, so the floor line of the girth sections is the sole of the fit
    (the Foot3D fits have no floor term and sit 2-7 mm below or above the dataset floor); FL and FW do not depend on the vertical position.  ``ground='scene'``: the mesh as it is (floor z = 0,
    a sunk mesh is cut by the floor).  Only used when ``girth_names`` is not empty; without girths the mesh is measured as given.

    ``heel_axis`` (H1, v3 candidate V3-1): unit vector (x, y) in the mesh frame; adds the exact size ``HEEL`` = (specification pternion) . heel_axis to ``exact`` and makes ``soft_sizes`` return
    ``HEEL`` = LSE_min over the heel band of (vertex xy) . heel_axis.  Without it nothing changes."""
    fm = prototype
    p = dict(fm.DEFAULTS)
    z_shift = 0.0
    if girth_names and ground == 'contact':
        z_shift = float(fm.measurement_points(V_mm, F, p['resample_h'], p['contact_q'])[2])
        V_mm = np.asarray(V_mm, float) - np.array([0.0, 0.0, z_shift])
    out = fm.measure_foot(V_mm, F, footedness=footedness)
    Vc, P, z_c, _, _ = fm.measurement_points(V_mm, F, p['resample_h'], p['contact_q'])
    ax = np.array(out['axis']['direction'], float)
    perp = fm._perp(ax)
    sign = int(out['medial_sign'])
    L = float(out['FL'])
    hz_P = P[:, 2] - z_c
    s_P = P[:, :2] @ ax
    _, _, info = fm._pternion(s_P, hz_P, L, p)
    cap, stop = info.get('cap'), info['stop']                # 'cap' exists from v2.5 on (calcaneus cap), v2.4 searches the whole heel window
    top = cap if stop is None else (stop if cap is None else min(stop, cap))
    z_heel_top = float(p['heel_zmax_frac'] * L) if top is None else float((top + info['b0'] + 1) * p['heel_bin'])
    s0 = float(np.asarray(out['landmarks']['pternion'], float)[:2] @ ax)
    V = np.asarray(V_mm, float)
    hz = V[:, 2] - z_c
    s = V[:, :2] @ ax
    u = (s - s0) / L
    m = sign * (V[:, :2] @ perp)
    z_cap = p['z_cap_frac'] * L
    low = hz <= z_cap
    sets = dict(front=np.flatnonzero(low & (u >= 0.8)), heel=np.flatnonzero((hz <= z_heel_top) & (u <= 0.2)),
                m1=np.flatnonzero(low & (u >= p['m1_window'][0]) & (u <= p['m1_window'][1])),
                m5=np.flatnonzero(low & (u >= p['m5_window'][0]) & (u <= p['m5_window'][1])))
    scalars = {k: float(v) for k, v in out.items() if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}
    heel_ax = None
    if heel_axis is not None:
        heel_ax = np.asarray(heel_axis, float)
        heel_ax = heel_ax / np.linalg.norm(heel_ax)
        scalars['HEEL'] = float(np.asarray(out['landmarks']['pternion'], float)[:2] @ heel_ax)
    girth = {}
    for name in girth_names:
        plane = (out.get('planes') or {}).get(GIRTH_PLANES[name])
        structure = None if plane is None else girth_structure(fm, Vc, np.asarray(F, int), plane, L, max(float(z_c), 0.0), p, z_shift=z_shift)
        if structure is None:
            raise RuntimeError(f'girth {name}: empty section on the current mesh')
        girth[name] = structure
    return MeasureContext(ax=ax, perp=perp, medial_sign=sign, s0=s0, L=L, z_c=float(z_c), z_cap=float(z_cap), z_heel_top=z_heel_top,
                          exact=scalars, girth=girth, heel_axis=heel_ax, flags=list(out['qc'].get('flags', [])) if 'qc' in out else [], version=str(out.get('version', '')), **sets)


def lse_max(x, tau):
    return tau * torch.logsumexp(x / tau, dim=0)


def lse_min(x, tau):
    return -tau * torch.logsumexp(-x / tau, dim=0)


def soft_sizes(vertices_mm, ctx, tau=TAU_SOFT_MM):
    """Soft FL and FW (torch scalars) of the vertices (n, 3) in mm with the bands of ``ctx``."""
    dev, dt = vertices_mm.device, vertices_mm.dtype
    ax = torch.tensor(ctx.ax, device=dev, dtype=dt)
    perp = torch.tensor(ctx.perp, device=dev, dtype=dt)
    xy = vertices_mm[:, :2]
    s = xy @ ax
    m = ctx.medial_sign * (xy @ perp)
    index = {k: torch.as_tensor(getattr(ctx, k), device=dev, dtype=torch.long) for k in ('front', 'heel', 'm1', 'm5')}
    out = dict(FL=lse_max(s[index['front']], tau) - lse_min(s[index['heel']], tau),
               FW=lse_max(m[index['m1']], tau) - lse_min(m[index['m5']], tau))
    for name, structure in ctx.girth.items():
        out[name] = soft_girth(vertices_mm, structure)
    if ctx.heel_axis is not None:                                  # H1 V3-1: along-axis position of the heel end on the fixed axis of the pin
        axis_pin = torch.tensor(ctx.heel_axis, device=dev, dtype=dt)
        out['HEEL'] = lse_min((xy @ axis_pin)[index['heel']], tau)
    return out


def deltas(vertices_mm, ctx, tau=TAU_SOFT_MM):
    """delta_j = exact - soft at the mesh the context was built from (mm), as floats."""
    with torch.no_grad():
        soft = soft_sizes(vertices_mm, ctx, tau)
    return {k: float(ctx.exact[k]) - float(soft[k]) for k in soft}
