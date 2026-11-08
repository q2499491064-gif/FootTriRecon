"""Size selection and restricted grading of the base last (design §3).

Selection (``select_size``)::

    L_target = FL + a_toe − a_heel         a_toe = centre of the length-allowance band, a_heel = 后容差
    size     = nearest whole size (``steps.size_quantum``, 5 mm) to L_target relative to the template
    fit type = girth offset on top of the size step so that  ball girth = BG + centre of its band
               (continuous unless ``steps.type_quantum_girth`` is set)

All quantities are those of ``last_metrics.evaluate_last``: measured in the foot's planes applied to the registered last
(the template: in the nominal planes of its nominal foot).

Grading (``grade_lattice``) is a linear map of the control points, station by station::

    x' = s_x x                          s_x = L'/L_template (length step)
    y' = y_m + s_y (y − y_m)            about the bottom-patch midline y_m of the station
    z' = z_b + s_z (z − z_b)            above the station's lowest point z_b

``s_y`` and ``s_z`` are solved so that the **ball width** and **ball girth** of the graded last hit the
size/type targets (template + n·step; widths and the other girths follow the same per-size ratios for
the fit-type offset). Because heights are measured above the station bottom, the absolute bottom
profile — heel rise, toe spring — does not change with the size; the pitch angle changes only through
the longer base. The instep girth is *not* a free parameter (one more equation than unknowns); its
deviation from the step target is reported in ``GradeResult.instep_girth_residual`` and left to the FFD.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import ShoeConfig
from .last_metrics import (
    FootPlanes,
    FootTargets,
    LatticeGeometry,
    allowances,
    ball_quantities,
    ball_quantities_at,
    evaluate_last,
    lattice_style,
    station_refs,
    style_vector,
)
from .last_param import LastLattice


@dataclass
class SizeChoice:
    L_target: float  # FL + a_toe − a_heel (mm)
    n_size: float  # size steps relative to the template (integer unless size_quantum == 0)
    L_last: float
    type_shift_girth: float  # fit-type girth offset (mm)
    ball_girth: float  # targets after grading
    ball_width: float
    instep_girth: float  # step-ratio target (diagnostic, not enforced)
    template_quantities: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["template_quantities"] = {k: float(v) for k, v in self.template_quantities.items()}
        return d


@dataclass
class GradeResult:
    lattice: LastLattice
    choice: SizeChoice
    scales: dict  # {"sx", "sy", "sz"}
    quantities: dict  # evaluate_last of the graded last
    allowances: dict  # last − foot with band compliance
    style_before: dict
    style_after: dict
    instep_girth_residual: float  # achieved − step target (mm)
    solver: dict = field(default_factory=dict)


def template_quantities(lat0: LastLattice, cfg: ShoeConfig) -> dict:
    """Quantities of the template last in the same definitions, in the nominal planes of the foot it is made for
    (FL = L − centre of the length band + heel clearance); independent of any actual foot."""
    fl_nom = lat0.length - cfg.bands.toe.centre + cfg.bands.frame_offset
    q = evaluate_last(lat0, FootPlanes.default(fl_nom), cfg)
    q.pop("toe_allowance")
    q["L"] = lat0.length
    return q


def select_size(foot: FootTargets, tmpl: dict, cfg: ShoeConfig, n_size: float | None = None) -> SizeChoice:
    """``n_size`` (optional) forces the size steps relative to the template (chance-aware size selection of the
    optimiser); by default the nearest whole size to the target length is taken."""
    st, bd = cfg.steps, cfg.bands
    L_target = foot.FL + bd.toe.centre - bd.frame_offset
    d = (L_target - tmpl["L"]) / st.length
    if n_size is not None:
        n = float(n_size)
    elif st.size_quantum > 0:
        n = round((L_target - tmpl["L"]) / st.size_quantum) * (st.size_quantum / st.length)
    else:
        n = d
    G_n = tmpl["ball_girth"] + n * st.ball_girth
    G_t = foot.BG + bd.ball_girth.centre
    shift = G_t - G_n
    if st.type_quantum_girth:
        shift = round(shift / st.type_quantum_girth) * st.type_quantum_girth
    r_w, r_i = st.basic_width / st.ball_girth, st.instep_girth / st.ball_girth
    return SizeChoice(
        L_target=L_target,
        n_size=float(n),
        L_last=tmpl["L"] + n * st.length,
        type_shift_girth=float(shift),
        ball_girth=G_n + shift,
        ball_width=tmpl["ball_width"] + n * st.basic_width + shift * r_w,
        instep_girth=tmpl["instep_girth"] + n * st.instep_girth + shift * r_i,
        template_quantities=tmpl,
    )


def scale_lattice(lat: LastLattice, sx: float, sy: float, sz: float, refs=None) -> LastLattice:
    """Anisotropic scaling about the heel point (x), station midline (y) and station bottom (z)."""
    zb, ym = refs if refs is not None else station_refs(lat, LatticeGeometry(lat))
    P = lat.P.copy()
    P[:, :, 0] *= sx
    P[:, :, 1] = ym[:, None] + sy * (P[:, :, 1] - ym[:, None])
    P[:, :, 2] = zb[:, None] + sz * (P[:, :, 2] - zb[:, None])
    out = lat.copy(P)
    out.length = lat.length * sx
    return out


def grade_lattice(
    lat0: LastLattice, choice: SizeChoice, tol: float = 1e-3, max_iter: int = 12, measure=None
) -> tuple[LastLattice, dict, dict]:
    """Solve s_y, s_z for the ball width / girth targets; returns (graded lattice, scales, solver info). ``measure``:
    lattice → dict with ``ball_width`` and ``ball_girth`` (``grade`` passes the foot's GB station planes; default: the last's
    own widest points, ``last_metrics.ball_quantities``)."""
    tmpl = choice.template_quantities
    sx = choice.L_last / lat0.length
    refs = station_refs(lat0, LatticeGeometry(lat0))
    target = np.array([choice.ball_width, choice.ball_girth])
    if measure is None:
        measure = ball_quantities  # the last's own widest points (no foot given)

    def f(th):
        b = measure(scale_lattice(lat0, sx, th[0], th[1], refs))
        return np.array([b["ball_width"], b["ball_girth"]]) - target

    th = np.array([choice.ball_width / tmpl["ball_width"], choice.ball_girth / tmpl["ball_girth"]])
    hist = []
    for it in range(max_iter):
        r = f(th)
        hist.append(float(np.abs(r).max()))
        if hist[-1] < tol:
            break
        J = np.empty((2, 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = 1e-3
            J[:, k] = (f(th + e) - r) / 1e-3
        th = th - np.linalg.solve(J, r)
    graded = scale_lattice(lat0, sx, th[0], th[1], refs)
    return graded, {"sx": float(sx), "sy": float(th[0]), "sz": float(th[1])}, {"iterations": it + 1, "max_residual_history": hist}


def grade(foot: FootTargets, lat0: LastLattice, cfg: ShoeConfig | None = None, n_size: float | None = None) -> GradeResult:
    """Select size and fit type for ``foot`` and grade the template lattice ``lat0`` (``n_size`` forces the size)."""
    cfg = cfg or ShoeConfig()
    tmpl = template_quantities(lat0, cfg)
    choice = select_size(foot, tmpl, cfg, n_size)
    planes = foot.foot_planes()
    graded, scales, info = grade_lattice(lat0, choice, measure=lambda lat: ball_quantities_at(lat, planes, cfg))
    q = evaluate_last(graded, planes, cfg)
    return GradeResult(
        lattice=graded,
        choice=choice,
        scales=scales,
        quantities=q,
        allowances=allowances(q, foot, cfg),
        style_before=style_vector(lattice_style(lat0)),
        style_after=style_vector(lattice_style(graded)),
        instep_girth_residual=float(q["instep_girth"] - choice.instep_girth),
        solver=info,
    )
