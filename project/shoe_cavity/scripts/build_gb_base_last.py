#!/usr/bin/env python3
"""Pre-shape the Open Run template to the GB/T 3293 running-last proportions ("GB-aligned base last").

The Open Run EU42 last is tall and narrow at the instep: graded to a foot of the same width and ball girth it leaves the
instep girth (跗围) 4–10 mm below the GB proportion and the instep height 10–15 mm above a reference foot's (M3 report,
learning-thread check 2026-10-16). Constraining the instep girth in the per-foot optimisation then makes that one row fight
the ball-section rows for the same design variables. Before the per-foot chance-constrained design, the template is therefore
reshaped **once**, smoothly, to the GB proportions:

* instep girth (the GB oblique section, IG_GB) = ball girth + 3.0 mm (GB/T 3293-2017 table 6, men 255: 252 − 249;
  women 235: 226.5 − 223 = +3.5);
* instep height (u = 0.50) = the reference foot's instep height + 5 mm (the GB standard has no instep height; the +5 is the
  learning thread's working value, band [−1, +4] of low confidence in the allowance note);
* ball girth, ball width, heel width, toe thickness, ball height and heel protrusion unchanged; the sole is locked by the
  FFD, so heel rise, toe spring and pitch stay as they are (verified).

The reshaping is the minimum-energy FFD displacement (the same cubic B-spline FFD, smoothness energy as in the per-foot
design, cumulative bound lifted to ``--d-max``) that meets these equalities, found by sequential linearisation. The measuring
planes are those of a synthetic reference foot (``foot_dev``) of the length that the template fits at the centre of the toe
allowance band (FL_ref = L + heel clearance − allowance centre); nothing in it comes from a real person. Output: ``docs/openrun42_gb_lattice_S21_M32.npz`` (CC BY-SA 4.0 derivative of Open Run, see docs/NOTICE.md) and
``docs/openrun42_gb_preshape.json`` (before/after quantities, deformation, reference foot, variables).

Usage: python scripts/build_gb_base_last.py [--proportion 3.0] [--ih-allowance 5.0] [--d-max 25]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shoe_cavity.base_last import reference_foot  # noqa: E402
from shoe_cavity.chance import deformation_stats  # noqa: E402
from shoe_cavity.config import ShoeConfig  # noqa: E402
from shoe_cavity.ffd import SectionFFD  # noqa: E402
from shoe_cavity.last_metrics import LatticeGeometry, evaluate_last, lattice_style, paired_x, style_vector  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.linearize import linearize, make_evaluator  # noqa: E402
from shoe_cavity.openrun import OPENRUN_ATTRIBUTION  # noqa: E402
from shoe_cavity.sections import outer_loop_yz  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

KEEP = ("ball_width", "ball_girth", "heel_width", "toe_thickness", "ball_height", "heel_protrusion")  # unchanged by the reshaping
FREE = ("instep_girth", "instep_height")  # set to the GB targets
SRC = ROOT / "docs" / "openrun42_lattice_S21_M32.npz"
OUT = ROOT / "docs" / "openrun42_gb_lattice_S21_M32.npz"


def solve(ffd: SectionFFD, ev, target: dict, names: tuple, free: np.ndarray, tol: float = 0.02, max_iter: int = 10, step: float = 0.25):
    """min ½ dᵀHd  s.t. g_k(d) = target_k, by sequential linearisation (full Newton steps on the equality constraints).
    Only the variables ``free`` (indices) move; the others stay 0."""
    d = np.zeros(ffd.n_var)
    Hinv = np.linalg.inv(ffd.H[np.ix_(free, free)])
    hist = []
    for it in range(max_iter):
        lin = linearize(ffd, ev, d, step=step, names=names)
        g = lin.g0
        t = np.array([target[n] for n in names])
        res = float(np.abs(g - t).max())
        hist.append(res)
        print(f"  iter {it}: max residual {res:.4f} mm  |d|max {np.abs(d).max():.2f}  energy {ffd.energy(d):.1f}", flush=True)
        if res < tol:
            break
        J = lin.G[:, free]
        K = J @ Hinv @ J.T
        lam = np.linalg.solve(K, t - g + J @ d[free])
        d = np.zeros(ffd.n_var)
        d[free] = Hinv @ J.T @ lam
    return d, hist


def figure(base: LastLattice, lat: LastLattice, fi, cfg: ShoeConfig, path: Path):
    """Sections of the reference foot, the template and the reshaped last (sole midline and sole level aligned)."""
    g0, g1 = LatticeGeometry(base), LatticeGeometry(lat)
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.4))
    for ax, u in zip(axs, (0.30, 0.41, 0.50, 0.553, 0.68)):
        curves = {
            "reference foot (synthetic)": ("k", outer_loop_yz(fi.V, fi.F, u * fi.targets().FL)),
            "Open Run template": ("0.55", g0.section(paired_x(u, fi.targets().FL, base.length, cfg))),
            "GB-aligned base last": ("C3", g1.section(paired_x(u, fi.targets().FL, lat.length, cfg))),
        }
        for lab, (col, yz) in curves.items():
            z = yz[:, 1]
            sh = yz[z <= z.min() + 3.0][:, 0].mean()
            ax.plot(np.r_[yz[:, 0] - sh, yz[0, 0] - sh], np.r_[z - z.min(), z[0] - z.min()], color=col, lw=1.6, label=lab)
        ax.set_aspect("equal")
        ax.set_title(f"{100 * u:.1f} % of the foot length", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"GB-aligned base last: sections before / after the reshaping (illustration)\n{OPENRUN_ATTRIBUTION}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proportion", type=float, default=3.0, help="IG_GB − BG of the base last (GB/T 3293 table 6: +3 men / +3.5 women)")
    ap.add_argument("--ih-allowance", type=float, default=5.0, help="instep height of the base last − the reference foot's, mm")
    ap.add_argument("--d-max", type=float, default=25.0, help="cumulative FFD bound for the reshaping, mm")
    ap.add_argument("--s-range", type=float, nargs=2, default=(0.2, 0.8), help="only control planes with s = x/L in this range are reshaped (the waist-to-forefoot zone; the heel cup and the toe box keep their shape)")
    ap.add_argument("--no-write", action="store_true", help="do not write the lattice and the record (trial runs)")
    a = ap.parse_args()
    cfg = ShoeConfig()
    cfg.ffd.d_max = a.d_max
    base = LastLattice.load(SRC)
    fi = reference_foot(base.length, cfg)
    foot = fi.targets()
    planes = foot.foot_planes()
    print(f"template L = {base.length:.2f} mm; reference foot FL = {foot.FL:.1f}, FW = {foot.FW:.1f}, IH = {foot.IH:.1f}, BG = {foot.BG:.1f}, IG_GB = {foot.IG_GB:.1f}")
    ev = make_evaluator(planes, cfg)
    q0 = evaluate_last(base, planes, cfg)
    target = {n: q0[n] for n in KEEP}
    target["instep_girth"] = q0["ball_girth"] + a.proportion
    target["instep_height"] = foot.IH + a.ih_allowance
    names = KEEP + FREE
    ffd = SectionFFD(base, cfg.ffd)
    print(f"{ffd.n_var} variables; solving for IG_GB = BG + {a.proportion}, IH = IH_ref + {a.ih_allowance}")
    free = np.array([v for v in range(ffd.n_var) if a.s_range[0] - 1e-9 <= ffd.node_s[ffd.planes[v]] <= a.s_range[1] + 1e-9])
    print(f"{len(free)} of {ffd.n_var} variables free (control planes with s in {a.s_range})")
    d, hist = solve(ffd, ev, target, names, free)
    lat = ffd.apply(d)
    q1 = evaluate_last(lat, planes, cfg)
    s0, s1 = style_vector(lattice_style(base)), style_vector(lattice_style(lat))
    dfm = deformation_stats(ffd, d, base)
    dfm["d_max_bound_mm"] = a.d_max
    sole_shift = float(np.abs(lat.P[:, :, 2].min(axis=1) - base.P[:, :, 2].min(axis=1)).max())
    rec = {
        "source": "docs/openrun42_lattice_S21_M32.npz (Open Run EU42, CC BY-SA 4.0)",
        "targets": {"IG_GB_minus_BG": a.proportion, "instep_height_minus_reference_foot": a.ih_allowance},
        "reference_foot": {"kind": "synthetic (foot_dev), measured with the spec-v2.2 implementation", "FL": foot.FL, "FW": foot.FW, "IH": foot.IH, "BG": foot.BG, "IG_GB": foot.IG_GB, "BW": foot.BW, "HW": foot.HW},
        "before": {k: float(v) for k, v in q0.items()},
        "after": {k: float(v) for k, v in q1.items()},
        "IG_GB_minus_BG": {"before": float(q0["instep_girth"] - q0["ball_girth"]), "after": float(q1["instep_girth"] - q1["ball_girth"])},
        "instep_height_minus_reference_foot": {"before": float(q0["instep_height"] - foot.IH), "after": float(q1["instep_height"] - foot.IH)},
        "style_before": {k: float(v) for k, v in s0.items()},
        "style_after": {k: float(v) for k, v in s1.items()},
        "max_sole_shift_mm": sole_shift,
        "deformation": dfm,
        "converged_residual_history_mm": hist,
        "n_variables": int(ffd.n_var),
        "variables_largest": [{"name": ffd.names[i], "d_mm": float(d[i])} for i in np.argsort(-np.abs(d))[:12]],
        "d": [float(x) for x in d],
    }
    lat.meta = dict(lat.meta)
    lat.meta["preshape"] = {"proportion": a.proportion, "ih_allowance": a.ih_allowance, "from": "openrun42_lattice_S21_M32.npz"}
    rec["s_range"] = list(a.s_range)
    if not a.no_write:
        lat.save(OUT)
        (ROOT / "docs" / "openrun42_gb_preshape.json").write_text(json.dumps(with_environment(rec), indent=1, ensure_ascii=False), encoding="utf-8")
        figure(base, lat, fi, cfg, ROOT / "docs" / "figs" / "gb_base_last_sections.png")
    print("\nquantity            before     after")
    for k in ("ball_width", "ball_girth", "instep_girth", "heel_width", "instep_height", "toe_thickness", "ball_height", "heel_protrusion", "instep_girth_50"):
        print(f"  {k:18s} {q0[k]:8.2f} {q1[k]:8.2f}")
    print(f"IG_GB − BG: {rec['IG_GB_minus_BG']}  IH − IH_ref: {rec['instep_height_minus_reference_foot']}")
    print("style:", {k: (round(s0[k], 3), round(s1[k], 3)) for k in s0}, "sole shift", sole_shift)
    print("deformation:", {k: round(v, 2) for k, v in dfm.items() if isinstance(v, float)})
    print("largest variables:", rec["variables_largest"][:6])


if __name__ == "__main__":
    main()
