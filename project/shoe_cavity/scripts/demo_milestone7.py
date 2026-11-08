#!/usr/bin/env python3
"""Milestone 7 demo: from the optimised cavity to a printable shoe body (digital flow only, nothing is printed).

For one development foot (a synthetic one, or ``f3d_<case>`` = a Foot3D scan, internal data) the script

1. designs the cavity with the Gaussian chance-constrained tier (the M3 main run: assumed σ, GB-aligned base last, instep-height
   floor) and takes the optimised last lattice (``--lattice`` reuses a stored one);
2. builds the printable shoe on a signed-distance grid (``printable.build``): TPU shell upper whose inner face is the optimised
   last (wall thickness, heel-counter zone, collar height, throat opening are style parameters, ``ShoeStyle``) and the cup
   sole (last-bottom outline, flare, forefoot stack, heel drop, toe spring);
3. plans the print for a Bambu Lab X1-Carbon / P2S (256³ mm): fewest dovetail cuts so that every piece fits, print orientation
   per piece, plate layout, mass / time estimate (``printable.plan``);
4. runs the printability checks (watertight, manifold, self-intersection, wall thickness, overhang, cavity deviation from the
   optimised last) and writes STL (per piece, print pose) and 3MF (per plate) and a plan JSON;
5. draws the figures: sections, shaded views, annotated style parameters, style variants, exploded view, plate layout.

Synthetic foot: figures → docs/figs/m7_*.png, numbers → docs/M7_results.json (STL/3MF are not stored in the repository).
Foot3D foot: *everything* goes to ``--out`` (default /mnt/project-files/shoe_cavity/printable_<case>/); nothing of a real
person's geometry or per-person numbers enters the repository.

Usage: python scripts/demo_milestone7.py [--foot regular] [--h 0.5] [--out DIR] [--lattice FILE] [--skip-variants]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.chance import ChanceConfig  # noqa: E402
from shoe_cavity.config import ShoeConfig  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.printable import JointSpec, PrinterSpec, ShoeStyle, SlicerProfile  # noqa: E402
from shoe_cavity.printable.build import build_shoe  # noqa: E402
from shoe_cavity.printable.export import plan_to_json, write_3mf, write_json, write_stl  # noqa: E402
from shoe_cavity.printable.plan import cut_body, make_print_plan, placed_vertices  # noqa: E402
from shoe_cavity.printable.render import draw_meshes  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

FIGS = ROOT / "docs" / "figs"
UPPER_RGB = (0.30, 0.62, 0.90)
SOLE_RGB = (0.93, 0.58, 0.25)
PIECE_RGB = [(0.30, 0.62, 0.90), (0.55, 0.78, 0.45), (0.85, 0.45, 0.55), (0.93, 0.58, 0.25), (0.60, 0.50, 0.80), (0.40, 0.75, 0.75)]


# ---------------------------------------------------------------------------------------------------------
# cavity
# ---------------------------------------------------------------------------------------------------------


def design_cavity(foot: str, lattice_file: str | None, ground: str = "scene") -> tuple[LastLattice, dict]:
    """Optimised last of the Gaussian tier (M3 main configuration), or a stored lattice."""
    cfg = ShoeConfig()
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    t0 = time.time()
    _, _, case = D.build_case(foot, cfg, ch, ground)
    if lattice_file and Path(lattice_file).exists():
        lat = LastLattice.load(lattice_file)
        info = {"source": "stored lattice", "file": Path(lattice_file).name}
        return lat, info
    res = case.run("gauss", evaluate=False)
    lat = res.prepared.ffd.apply(res.design.d)
    sz = res.size
    info = {
        "source": "gauss tier of the M3 main run", "n_size": float(sz.n_size), "L_last": float(sz.L_last), "toe_allowance": float(sz.allowance),
        "converged": bool(res.design.converged), "allowance": {k: float(v) for k, v in res.allowances().items()},
        "n_at_bound": int(res.design.deformation["n_at_bound"]), "surface_max_mm": float(res.design.deformation["surface_max_mm"]),
        "runtime_s": time.time() - t0,
    }
    if lattice_file:
        lat.save(lattice_file)
    return lat, info


# ---------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------


def slice_fill(ax, model, ix, key, colour, alpha=1.0):
    g = model.grid
    ax.contourf(g.y, g.z, model.fields[key][ix].T, levels=[-1e6, 0.0], colors=[colour], alpha=alpha)


def fig_sections(model, path, fracs=(0.08, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92)):
    g, L = model.grid, model.lattice.length
    fig, axs = plt.subplots(1, len(fracs), figsize=(2.4 * len(fracs), 3.6), sharey=True)
    for ax, fr in zip(axs, fracs):
        ix = int(np.argmin(np.abs(g.x - fr * L)))
        slice_fill(ax, model, ix, "sole", SOLE_RGB)
        slice_fill(ax, model, ix, "upper", UPPER_RGB)
        ax.contour(g.y, g.z, model.sd_last[ix].T, levels=[0.0], colors="k", linewidths=0.7, linestyles="--")
        ax.set_aspect("equal")
        ax.set_title(f"x = {fr * 100:.0f} % L", fontsize=9)
        ax.set_xlim(model.profiles.y_lo.min() - 12, model.profiles.y_hi.max() + 12)
        ax.set_xlabel("y (mm)", fontsize=8)
    axs[0].set_ylabel("z (mm)", fontsize=8)
    axs[0].set_ylim(model.grid.z.min() - 2, model.info["collar_z"] + 8)
    fig.suptitle("Cross sections of the printable shoe (blue: TPU shell, orange: cup sole, dashed: optimised last)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_views(upper, sole, path):
    views = (("medial", -90, 8), ("lateral", 90, 8), ("front three-quarter", 40, 28), ("rear three-quarter", -140, 30))
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (name, az, el) in zip(axs.ravel(), views):
        draw_meshes(ax, [(*upper, UPPER_RGB), (*sole, SOLE_RGB)], az, el, cell=1.0)
        ax.set_title(name, fontsize=10)
    fig.suptitle("Printable shoe built on the optimised last (assembled, before cutting)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_style(model, path):
    """Sagittal section with the style parameters annotated."""
    g, st, L = model.grid, model.style, model.lattice.length
    mid = slice(int(0.1 * len(g.x)), int(0.9 * len(g.x)))
    yc = float(np.median(model.prof["ring_y"][mid]))
    iy = int(np.argmin(np.abs(g.y - yc)))
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.contourf(g.x, g.z, model.fields["sole"][:, iy, :].T, levels=[-1e6, 0.0], colors=[SOLE_RGB])
    ax.contourf(g.x, g.z, model.fields["upper"][:, iy, :].T, levels=[-1e6, 0.0], colors=[UPPER_RGB])
    ax.contour(g.x, g.z, model.sd_last[:, iy, :].T, levels=[0.0], colors="k", linewidths=0.7, linestyles="--")
    tl = model.topline
    ax.plot(tl[:1100, 0], tl[:1100, 1], color="C3", lw=1.2, label="topline (opening tool)")
    a_e, b_e = model.edge_plane
    if st.edge_mode == "plane":
        ax.plot([0, L], [a_e, a_e + b_e * L], color="C2", lw=1.0, ls="-.", label="lower edge of the shell = print base plane")
    z_hs, collar, ball = model.info["z_heel_seat"], model.info["collar_z"], model.info["z_ball"]
    x_hc, x_t = st.heel_counter_x * L, st.throat_x * L
    ar = dict(arrowstyle="<->", lw=1.0, color="0.15")
    ax.annotate("", xy=(-14, z_hs), xytext=(-14, collar), arrowprops=ar)
    ax.text(-17, 0.5 * (z_hs + collar), f"collar_height\n{st.collar_height:.0f} mm", ha="right", va="center", fontsize=8)
    ax.annotate("", xy=(0.82 * L, ball - st.forefoot_stack), xytext=(0.82 * L, ball), arrowprops=ar)
    ax.text(0.82 * L + 3, ball - 0.5 * st.forefoot_stack, f"forefoot_stack {st.forefoot_stack:.0f} mm", fontsize=8, va="center")
    ax.annotate("", xy=(0.1 * L, z_hs - model.info["heel_stack"]), xytext=(0.1 * L, z_hs), arrowprops=ar)
    ax.text(0.1 * L + 3, z_hs - 0.5 * model.info["heel_stack"], f"heel stack {model.info['heel_stack']:.1f} mm\n(drop {model.info['drop']:.1f})", fontsize=8, va="center")
    ax.plot([x_hc, x_hc], [a_e, a_e + st.heel_counter_height], color="C2", lw=1.0, ls=":")
    ax.text(x_hc + 2, a_e + 12, f"heel_counter_x {st.heel_counter_x:.2f} L\nwall {st.wall_heel_counter:.1f} mm, height {st.heel_counter_height:.0f} mm", fontsize=8, color="C2")
    ax.plot([x_t, x_t], [tl[1100:, 1].min() - 3, tl[1100:, 1].min() + 14], color="C1", lw=1.0, ls=":")
    ax.text(x_t + 2, tl[1100:, 1].min() + 6, f"throat_x {st.throat_x:.2f} L\nthroat_depth {st.throat_depth:.0f} mm", fontsize=8, color="C1")
    ax.text(0.5 * L, ball - st.forefoot_stack - 6, f"wall_upper {st.wall_upper:.1f} mm   cup_wrap {st.cup_wrap:.0f} mm   edge_height {st.edge_height:.0f} mm   toe_spring {st.toe_spring:.0f} mm   flare {st.flare_heel:.1f}/{st.flare_mid:.1f}/{st.flare_fore:.1f} mm", fontsize=8, ha="center")
    ax.set_ylim(ball - st.forefoot_stack - 14, collar + 40)
    ax.set_aspect("equal")
    ax.set_xlabel("x along the last, heel → toe (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_title("Sagittal section and the style parameters (blue: shell, orange: sole, dashed: optimised last)", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_variants(lat, base_style, h, path, log):
    """Style variants (built at coarse h): collar height (side views) and wall thickness (zoomed section of the side wall)."""
    specs = [("collar_height", v) for v in (35.0, 55.0, 80.0)] + [("wall_upper", v) for v in (1.5, 2.0, 2.5)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.2))
    for ax, (name, v) in zip(axs.ravel(), specs):
        st = ShoeStyle(**{**base_style.to_dict(), name: v})
        t0 = time.time()
        m = build_shoe(lat, st, h=h)
        log(f"  variant {name}={v}: {time.time() - t0:.0f} s, warnings {m.warnings}")
        if name == "collar_height":
            UV, SV = m.mesh("upper"), m.mesh("sole")
            draw_meshes(ax, [(*UV, UPPER_RGB), (*SV, SOLE_RGB)], 90, 8, cell=1.0)
            ax.set_title(f"collar_height = {v:g} mm (above the heel seat)", fontsize=10)
        else:
            g = m.grid
            ix = int(np.argmin(np.abs(g.x - 0.55 * m.lattice.length)))
            iz = int(np.argmin(np.abs(g.z - 32.0)))
            row = m.sd_last[ix, :, iz]
            y0 = float(g.y[np.nonzero(row < 0)[0][0]])  # medial wall of the last at z = 32 mm
            ax.contourf(g.y, g.z, m.fields["upper"][ix].T, levels=[-1e6, 0.0], colors=[UPPER_RGB])
            ax.contourf(g.y, g.z, m.fields["sole"][ix].T, levels=[-1e6, 0.0], colors=[SOLE_RGB])
            ax.contour(g.y, g.z, m.sd_last[ix].T, levels=[0.0], colors="k", linewidths=0.8, linestyles="--")
            ax.set_xlim(y0 - 9, y0 + 9)
            ax.set_ylim(14, 46)
            ax.set_aspect("equal")
            ax.set_title(f"wall_upper = {v:g} mm (section at 0.55 L, zoom on the medial wall)", fontsize=10)
            ax.set_xlabel("y (mm)")
            ax.set_ylabel("z (mm)")
        del m
    fig.suptitle("Style parameters are independent of the optimised cavity (dashed: the last, unchanged in every panel)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_exploded(plan, path):
    fig, ax = plt.subplots(figsize=(13, 5.6))
    meshes = []
    for k, p in enumerate(plan.pieces):
        shift = np.array([20.0 * p.index, 0.0, 30.0 * (p.body == "upper")])
        meshes.append((p.V + shift, p.F, PIECE_RGB[k % len(PIECE_RGB)]))
    draw_meshes(ax, meshes, -75, 22, cell=1.0)
    ax.set_title("Pieces in assembled pose, pulled apart (sole below, shell above; one colour per piece)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_plates(plan, path):
    n = len(plan.plates)
    fig, axs = plt.subplots(2, n, figsize=(6.4 * n, 11.5), squeeze=False)
    pr = plan.printer
    for j, items in enumerate(plan.plates):
        ax = axs[0, j]
        ax.add_patch(plt.Rectangle((0, 0), pr.volume[0], pr.volume[1], fill=False, ec="k", lw=1.5))
        ax.add_patch(plt.Rectangle((pr.margin, pr.margin), *pr.usable[:2], fill=False, ec="0.5", ls="--", lw=0.8))
        meshes = []
        for k, x, y in items:
            p = plan.pieces[k]
            Q = placed_vertices(p, pr, (x, y))
            hull = ConvexHull(Q[:, :2])
            pts = Q[hull.vertices, :2]
            ax.add_patch(plt.Polygon(pts, closed=True, fc=PIECE_RGB[k % len(PIECE_RGB)], alpha=0.55, ec="k"))
            c = pts.mean(axis=0)
            e = p.orient["best"]
            ax.text(c[0], c[1], f"{p.name}\n{e['extent_xy'][0]:.0f}×{e['extent_xy'][1]:.0f}×{e['height']:.0f} mm", ha="center", va="center", fontsize=8)
            meshes.append((Q, p.F, PIECE_RGB[k % len(PIECE_RGB)]))
        ax.set_xlim(-6, pr.volume[0] + 6)
        ax.set_ylim(-6, pr.volume[1] + 6)
        ax.set_aspect("equal")
        ax.set_title(f"plate {j + 1}: footprint on the {pr.volume[0]:.0f} × {pr.volume[1]:.0f} mm bed", fontsize=10)
        ax2 = axs[1, j]
        Q0 = np.vstack([m[0] for m in meshes])
        draw_meshes(ax2, meshes, -90, 55, cell=1.0)
        ax2.set_title("print pose (build direction up)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--foot", default="regular")
    ap.add_argument("--h", type=float, default=0.5, help="node spacing of the shoe grid (mm)")
    ap.add_argument("--h-variants", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lattice", default=None)
    ap.add_argument("--scale-demo", type=float, default=1.0, help="scale the last (length and width) to show the cutting on a bigger size")
    ap.add_argument("--skip-variants", action="store_true")
    ap.add_argument("--only-variants", action="store_true", help="draw only the style-variants figure")
    ap.add_argument("--tag", default=None, help="name of this run (default: the foot); other than the foot → figure prefix m7_<tag>_, docs/M7_results_<tag>.json")
    ap.add_argument("--figs", default="sections,views,style,exploded,plates", help="comma list of the figures to draw")
    ap.add_argument("--ground", default=None, help="Foot3D ground convention of the design (default: contact for f3d_*, scene otherwise)")
    args = ap.parse_args()
    real = args.foot.startswith("f3d_")
    tag = args.tag or args.foot
    out = Path(args.out) if args.out else Path("/mnt/project-files/shoe_cavity") / f"printable_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out if real else FIGS
    t_all = time.time()

    def log(msg):
        print(f"[{time.time() - t_all:6.0f} s] {msg}", flush=True)

    lat, cav = design_cavity(args.foot, args.lattice, args.ground or ("contact" if real else "scene"))
    if args.scale_demo != 1.0:
        P = lat.P.copy()
        P = P * args.scale_demo
        lat = lat.copy(P)
        lat.length = lat.length * args.scale_demo
        cav["scale_demo"] = args.scale_demo
    log(f"cavity ready: {cav}")
    if args.only_variants:
        fig_variants(lat, ShoeStyle(), args.h_variants, fig_dir / f"{'m7_' if tag == args.foot else f'm7_{tag}_'}variants.png", log)
        return
    style, printer, joint, slicer = ShoeStyle(), PrinterSpec(), JointSpec(), SlicerProfile()
    model = build_shoe(lat, style, h=args.h)
    log(f"shoe built, grid {model.grid.shape}, info {model.info}, warnings {model.warnings}")
    plan = make_print_plan(model, printer, joint, slicer)
    log(f"plan: cuts {plan.cuts}, plates {len(plan.plates)}")

    # exports
    objs_all = []
    for i, items in enumerate(plan.plates):
        objs = []
        for k, x, y in items:
            p = plan.pieces[k]
            Q = placed_vertices(p, printer, (x, y))
            objs.append((p.name, Q, p.F))
            write_stl(out / f"{p.name}_print_pose.stl", placed_vertices(p, printer), p.F, p.name)
        write_3mf(out / f"plate_{i + 1}.3mf", objs, f"shoe plate {i + 1}")
        objs_all += objs
    full = {b: model.mesh(b) for b in ("upper", "sole")}
    for b, (V, F) in full.items():
        write_stl(out / f"{b}_assembled.stl", V, F, b)
    log("exported STL / 3MF")
    summary = plan_to_json(plan, {"cavity": cav, "style": style.to_dict(), "shoe": model.info, "warnings": model.warnings, "runtime_s": time.time() - t_all})
    write_json(out / "plan.json", summary)

    # figures
    prefix = "m7_" if tag == args.foot else f"m7_{tag}_"
    figs = set(args.figs.split(","))
    if "sections" in figs:
        fig_sections(model, fig_dir / f"{prefix}sections.png")
    if "views" in figs:
        fig_views(full["upper"], full["sole"], fig_dir / f"{prefix}views.png")
    if "style" in figs:
        fig_style(model, fig_dir / f"{prefix}style.png")
    if "exploded" in figs:
        fig_exploded(plan, fig_dir / f"{prefix}exploded.png")
    if "plates" in figs:
        fig_plates(plan, fig_dir / f"{prefix}plates.png")
    log("figures done")
    if not args.skip_variants:
        del model
        fig_variants(lat, style, args.h_variants, fig_dir / f"{prefix}variants.png", log)
    summary["runtime_s"] = time.time() - t_all
    if not real:
        write_json(ROOT / "docs" / ("M7_results.json" if tag == args.foot else f"M7_results_{tag}.json"), with_environment(summary))
    write_json(out / "plan.json", summary)
    log("done")


if __name__ == "__main__":
    main()
