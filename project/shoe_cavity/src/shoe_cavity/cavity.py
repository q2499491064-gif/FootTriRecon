"""One foot, one tier: size choice → grading → FFD → linearisation → chance-constrained design → Monte-Carlo.

``CavityCase`` ties the modules together for a foot (``FootTargets`` + its uncertainty ``Posterior``)::

    case = CavityCase(foot, post, base_lattice, cfg, ChanceConfig())
    res = case.run("gauss")                    # CaseResult: size decision, design, Monte-Carlo (Gaussian and t5 feet)

The size is chosen per tier (``chance.choose_size``: the chance constraint of the toe allowance is a limit on the
discrete last length), the graded lattice, the FFD and the Jacobian are cached per size, so tiers that pick the same
size share them. ``"gauss_joint"`` is the Gaussian tier with the ε split over the quantities (Bonferroni).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .chance import (
    ChanceConfig,
    DesignResult,
    LinearModel,
    Posterior,
    SizeDecision,
    choose_size,
    design,
    jacobian_model,
    monte_carlo,
)
from .config import ShoeConfig
from .ffd import SectionFFD
from .grading import GradeResult, grade
from .last_metrics import FootTargets
from .last_param import LastLattice
from .linearize import QuantityTable, make_evaluator, style_leakage

ALL_METHODS = ("c1", "c2", "c3", "gauss", "dr", "scenario", "gauss_joint")


@dataclass
class Prepared:
    n_size: float
    grade: GradeResult
    ffd: SectionFFD
    ev: object
    table: QuantityTable
    model: LinearModel


@dataclass
class CaseResult:
    method: str
    size: SizeDecision
    prepared: Prepared
    design: DesignResult
    mc: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def allowances(self) -> dict:
        t, g = self.prepared.table, self.design.g
        return {n: float(g[n] - t.foot[k]) for k, n in enumerate(t.names)}


class CavityCase:
    def __init__(self, foot: FootTargets, post: Posterior, base: LastLattice, cfg: ShoeConfig | None = None, ch: ChanceConfig | None = None):
        self.foot, self.post, self.base = foot, post, base
        self.cfg = cfg or ShoeConfig()
        self.ch = ch or ChanceConfig(n_design_dim=self.cfg.ffd.n_var)
        self._prep: dict[float, Prepared] = {}

    # -- cached per size -------------------------------------------------------------
    def prepared(self, n_size: float | None = None) -> Prepared:
        key = -999.0 if n_size is None else float(n_size)
        if key not in self._prep:
            g = grade(self.foot, self.base, self.cfg, n_size)
            ffd = SectionFFD(g.lattice, self.cfg.ffd)
            ev = make_evaluator(self.foot, self.cfg)
            tab = QuantityTable.build(self.foot, self.cfg)
            model = jacobian_model(ffd, ev, None, self.ch.jac_step, tab)
            p = Prepared(g.choice.n_size, g, ffd, ev, tab, model)
            self._prep[key] = p
            self._prep[float(g.choice.n_size)] = p
        return self._prep[key]

    def size_for(self, method: str, post: Posterior | None = None, ch: ChanceConfig | None = None) -> SizeDecision:
        post, ch = post or self.post, ch or self.ch
        tab = self.prepared().table  # rows only (the nearest size is prepared first)
        m = "gauss" if method == "gauss_joint" else method
        if method == "gauss_joint":
            ch = replace(ch, bonferroni=True)
        b = self.cfg.bands.toe
        template = self.base.length
        return choose_size(
            m, post, ch, (b.lo, b.hi, b.centre), self.cfg.bands.frame_offset, template, self.cfg.steps.length, self.cfg.steps.size_quantum,
            n_tight_rows=int(tab.constrained.sum()), n_loose_rows=int(tab.loose_constrained.sum()),
        )

    # -- one tier ---------------------------------------------------------------------
    def run(self, method: str, post: Posterior | None = None, ch: ChanceConfig | None = None, warm: dict | None = None, evaluate: bool = True) -> CaseResult:
        """Design with ``method``. ``post`` / ``ch`` override the case's (σ sweep); ``warm`` maps n_size → LinearModel
        of an earlier neighbouring solve (warm start of the Jacobian)."""
        post, ch = post or self.post, ch or self.ch
        size = self.size_for(method, post, ch)
        prep = self.prepared(size.n_size)
        model = (warm or {}).get(float(size.n_size), prep.model)
        m = "gauss" if method == "gauss_joint" else method
        chm = replace(ch, bonferroni=True) if method == "gauss_joint" else ch
        d = design(m, prep.ffd, model, prep.ev, prep.table, post, chm, base_lattice=prep.grade.lattice)
        res = CaseResult(method, size, prep, d)
        if warm is not None:
            warm[float(size.n_size)] = d.model
        if evaluate:
            self.evaluate(res, post, ch)
        return res

    def evaluate(self, res: CaseResult, post: Posterior | None = None, ch: ChanceConfig | None = None, kinds=("gauss", "t"), seed: int = 12345) -> None:
        post, ch = post or self.post, ch or self.ch
        prep, d = res.prepared, res.design
        toe = (self.cfg.bands.toe.lo, self.cfg.bands.toe.hi)
        res.mc = {
            k: monte_carlo(d.g, prep.table, post, prep.grade.choice.L_last, self.cfg.bands.frame_offset, toe, ch, kind=k, seed=seed)
            for k in kinds
        }
        diag = {"style_leakage": style_leakage(prep.ffd, prep.ev, d.d)}
        for name, val in (("instep_height", self.foot.IH), ("ball_height", self.foot.BH), ("toe_thickness", self.foot.TH)):  # unbanded diagnostics
            if val is not None:
                diag[name + "_allowance"] = float(d.g[name] - val)
                diag["graded_" + name + "_allowance"] = float(prep.grade.quantities[name] - val)  # before the FFD design
        res.diagnostics = diag
