"""Linearisation of the last quantities in the FFD design variables (design §4, "g_k(d) ≈ g_k(d₀) + G_k (d − d₀)").

The skin surface is linear in the control points, which in turn are linear in ``d`` (``SectionFFD.A``).
Widths and heights of a section are therefore linear in ``d``; girths, the ball line and the style
invariants are not, so they are linearised by central differences about the current ``d₀`` and
re-linearised in the outer iterations of the optimiser (2–3 rounds suffice).

``QuantityTable`` collects, for the quantities that depend on ``d``, the foot-side value, the band
limits and the sign convention, ready for the chance-constrained optimisation of the next step::

    tight side  :  g_k(d) − Q_k ≥ lo_k          (last must not be smaller than foot + lo)
    loose side  :  g_k(d) − Q_k ≤ hi_k
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import ShoeConfig
from .ffd import SectionFFD
from .last_metrics import (
    FootPlanes,
    FootTargets,
    LatticeGeometry,
    evaluate_last,
    lattice_style,
    style_vector,
)
from .last_param import LastLattice

_DEFAULT_KEYS = {
    "ball_width": "BW", "ball_girth": "BG", "instep_girth": "IG_GB", "heel_width": "HW", "toe_thickness": "TH", "heel_protrusion": "HPH",
    "instep_height": "IH",
}
# quantities with an allowance band that depend on d (the toe allowance depends on the size only)
DESIGN_QUANTITIES = ("ball_width", "ball_girth", "instep_girth", "heel_width", "toe_thickness", "heel_protrusion", "instep_height")
STYLE_NAMES = ("heel_rise", "toe_spring", "pitch_deg", "ball_contact_x")


@dataclass
class Linearization:
    names: list[str]
    d0: np.ndarray
    g0: np.ndarray  # (n_q,)
    G: np.ndarray  # (n_q, n_var)
    step: float

    def predict(self, d: np.ndarray) -> np.ndarray:
        return self.g0 + self.G @ (np.asarray(d, float) - self.d0)

    def row(self, name: str) -> np.ndarray:
        return self.G[self.names.index(name)]

    def value(self, name: str) -> float:
        return float(self.g0[self.names.index(name)])


_STYLE_FROM = ("heel_rise", "toe_spring", "pitch_deg", "ball_contact_x")


def make_evaluator(foot: "FootTargets | FootPlanes | float", cfg: ShoeConfig) -> Callable[[LastLattice], dict]:
    """lattice → {design quantities, diagnostics, style invariants} (floats), measured in the foot's planes (``FootTargets``
    or ``FootPlanes``; a float is FL and gives the nominal planes).

    ``ev.subset(names)`` is a cheaper evaluator that measures only the named quantities (the others are NaN); the
    finite-difference Jacobian uses it for the rows that are chance-constrained."""
    planes = foot.foot_planes() if isinstance(foot, FootTargets) else foot

    def ev(lat: LastLattice) -> dict:
        geom = LatticeGeometry(lat)
        q = evaluate_last(lat, planes, cfg, geom)
        q.update(style_vector(lattice_style(lat, geom=geom)))
        return q

    def subset(names) -> Callable[[LastLattice], dict]:
        names = tuple(names)
        want_style = any(n in _STYLE_FROM for n in names)

        def ev_sub(lat: LastLattice) -> dict:
            geom = LatticeGeometry(lat)
            q = evaluate_last(lat, planes, cfg, geom, only=names)
            if want_style:
                q.update(style_vector(lattice_style(lat, geom=geom)))
            return q

        return ev_sub

    ev.subset = subset
    return ev


def linearize(
    ffd: SectionFFD,
    evaluate: Callable[[LastLattice], dict],
    d0: np.ndarray | None = None,
    step: float = 0.25,
    names: tuple[str, ...] = DESIGN_QUANTITIES + STYLE_NAMES,
) -> Linearization:
    """Central-difference Jacobian of ``evaluate(ffd.apply(d))`` at ``d0`` (default 0)."""
    d0 = np.zeros(ffd.n_var) if d0 is None else np.asarray(d0, float)
    base = evaluate(ffd.apply(d0))
    g0 = np.array([base[n] for n in names])
    G = np.zeros((len(names), ffd.n_var))
    for v in range(ffd.n_var):
        e = np.zeros(ffd.n_var)
        e[v] = step
        gp = evaluate(ffd.apply(d0 + e))
        gm = evaluate(ffd.apply(d0 - e))
        G[:, v] = [(gp[n] - gm[n]) / (2 * step) for n in names]
    return Linearization(list(names), d0, g0, G, step)


@dataclass
class QuantityTable:
    """Foot-side data of the quantities that depend on d (the optimiser's constraints and the reported ones).

    ``hi = +inf`` marks a one-sided (tight only) quantity, its ``centre`` is NaN (no centring term).
    ``constrained`` / ``loose_constrained`` say which side of a row is chance-constrained; the loose side of the heel
    protrusion is report-only (its violation rate is reported, no limit in the optimisation). Rows whose foot
    measure is missing (optional heights) are absent.
    """

    names: list[str]
    foot: np.ndarray  # Q_k (mm), the measured foot values
    lo: np.ndarray  # tight limit of last − foot
    hi: np.ndarray  # loose limit (inf: none)
    centre: np.ndarray  # band centre (NaN: none)
    constrained: np.ndarray = None  # tight side chance-constrained, bool per row; None → all True
    loose_constrained: np.ndarray = None  # loose side chance-constrained; None → all True where hi is finite
    keys: list = None  # contract quantity (posterior / uncertainty name) of the foot value of each row

    def __post_init__(self):
        if self.keys is None:
            self.keys = [_DEFAULT_KEYS[n] for n in self.names]
        if self.constrained is None:
            self.constrained = np.ones(len(self.names), bool)
        if self.loose_constrained is None:
            self.loose_constrained = np.isfinite(self.hi) & self.constrained

    @staticmethod
    def build(foot: FootTargets, cfg: ShoeConfig) -> "QuantityTable":
        names = [n for n in DESIGN_QUANTITIES if foot.has(n) and cfg.bands.active(n)]
        bands = [cfg.bands.band(n) for n in names]
        hi = np.array([np.inf if b.hi is None else b.hi for b in bands])
        on = np.array([n not in cfg.bands.report_only for n in names], bool)  # rows that are chance-constrained at all
        return QuantityTable(
            names=names,
            foot=np.array([foot.foot_value(n) for n in names]),
            lo=np.array([b.lo for b in bands]),
            hi=hi,
            centre=np.array([b.centre for b in bands]),
            constrained=on,
            loose_constrained=np.isfinite(hi) & on & np.array([n not in cfg.bands.loose_report_only for n in names]),
            keys=[foot.foot_key(n) for n in names],
        )

    @property
    def width(self) -> np.ndarray:
        return self.hi - self.lo

    def index(self, name: str) -> int:
        return self.names.index(name)

    def _sub(self, m: np.ndarray) -> "QuantityTable":
        return QuantityTable(
            [n for n, k in zip(self.names, m) if k], self.foot[m], self.lo[m], self.hi[m], self.centre[m], self.constrained[m],
            self.loose_constrained[m], [k_ for k_, k in zip(self.keys, m) if k],
        )

    def select(self, names) -> "QuantityTable":
        """Sub-table with the named rows (table order)."""
        return self._sub(np.array([n in names for n in self.names]))

    def centred(self) -> "QuantityTable":
        """Sub-table of the quantities that are constrained on both sides (those centred by the centring term)."""
        return self._sub(np.isfinite(self.centre) & self.constrained & self.loose_constrained)


def style_leakage(ffd: SectionFFD, evaluate: Callable[[LastLattice], dict], d: np.ndarray, d_ref=None) -> dict:
    """Change of the style invariants between ``d_ref`` (default 0) and ``d`` (nonlinear evaluation)."""
    d_ref = np.zeros(ffd.n_var) if d_ref is None else d_ref
    a, b = evaluate(ffd.apply(d_ref)), evaluate(ffd.apply(d))
    return {n: float(b[n] - a[n]) for n in STYLE_NAMES}
