#!/usr/bin/env python3
"""Milestone 1 demo: input contract, foot features, parametric Open Run last.

Runs on CPU in about two minutes. Writes

    docs/M1_results.json       all numbers quoted in the report
    docs/figs/*.png            figures (English labels; no subject data)

Usage:  python scripts/demo_milestone1.py [--foot-dir DIR]   (DIR: optional foot input directory)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shoe_cavity.contract import dev_foot_input, load_foot_input, save_foot_input  # noqa: E402
from shoe_cavity.foot_dev import SyntheticFootParams, random_pose, synthetic_foot  # noqa: E402
from shoe_cavity.foot_features import extract_features  # noqa: E402
from shoe_cavity.geometry import bidirectional_distance  # noqa: E402
from shoe_cavity.last_features import last_key_quantities, last_station_metrics, last_style  # noqa: E402
from shoe_cavity.last_param import body_mask, fit_lattice, reconstruction_error, station_positions  # noqa: E402
from shoe_cavity.meshio import mesh_volume  # noqa: E402
from shoe_cavity.openrun import OPENRUN_ATTRIBUTION, defeature_openrun, load_openrun_last, sha256_file, default_openrun_path  # noqa: E402
from shoe_cavity.meshio import read_stl  # noqa: E402
from shoe_cavity.sections import outer_loop_yz  # noqa: E402
from shoe_cavity.envinfo import with_environment  # noqa: E402

FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
RESULTS: dict = {}


def section_fit_figure(W, F, lat):
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    for ax, i in zip(axs.ravel(), (2, 4, 6, 8, 10, 12, 14, 17)):
        x = lat.P[i, 0, 0]
        yz = outer_loop_yz(W, F, x)
        c = lat.station_curve(i)
        ax.plot(np.r_[yz[:, 0], yz[0, 0]], np.r_[yz[:, 1], yz[0, 1]], "-", color="0.55", lw=2.2, label="mesh section")
        ax.plot(np.r_[c[:, 1], c[0, 1]], np.r_[c[:, 2], c[0, 2]], "-", color="C3", lw=1.0, label=f"B-spline, M={lat.n_ctrl}")
        ax.plot(lat.P[i, :, 1], lat.P[i, :, 2], ".", color="C0", ms=4, label="control points")
        ax.plot(*lat.P[i, 0, 1:], "s", color="C2", ms=5)
        ax.set_aspect("equal")
        ax.set_title(f"station {i}: x = {x:.0f} mm ({100 * x / lat.length:.0f} % L)", fontsize=9)
    axs[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Open Run EU42 last (left foot), sections perpendicular to the heel-toe axis; y = lateral →, green square = control point 0\n{OPENRUN_ATTRIBUTION}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "openrun_section_fits.png", dpi=90)
    plt.close(fig)


def error_profile_figure(W, F, configs):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (spacing, S, M), lat in configs.items():
        Vr, Fr = lat.to_mesh()
        r = bidirectional_distance(W, F, Vr, Fr, n=60000)
        P, d = np.vstack([r["PA"], r["PB"]]), np.concatenate([r["dA"], r["dB"]])
        m = body_mask(P, lat.length)
        edges = np.linspace(0, 1, 21)
        p99 = [np.percentile(d[m & (P[:, 0] >= a * lat.length) & (P[:, 0] < b * lat.length)], 99) if (m & (P[:, 0] >= a * lat.length) & (P[:, 0] < b * lat.length)).sum() > 20 else np.nan for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(0.5 * (edges[:-1] + edges[1:]) * 100, p99, "o-", ms=3, label=f"{spacing}, S={S}, M={M}")
    ax.axhline(0.3, color="k", ls="--", lw=0.8)
    ax.text(1, 0.31, "0.3 mm target", fontsize=8)
    ax.set_xlabel("position along last, % of length")
    ax.set_ylabel("99th percentile surface distance, mm (body region)")
    ax.legend(fontsize=8)
    ax.set_title("Reconstruction error of the section-lattice skin vs the original mesh")
    fig.tight_layout()
    fig.savefig(FIGS / "openrun_error_profile.png", dpi=90)
    plt.close(fig)


def foot_vs_last_figure(foot_V, foot_F, ffeat, W, F):
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.2))
    for ax, pct in zip(axs, (20, 40, 60, 80, 100)):
        sm = ffeat.sections[float(pct)]
        yz_f = outer_loop_yz(foot_V, foot_F, sm.x)
        ax.plot(np.r_[yz_f[:, 0], yz_f[0, 0]], np.r_[yz_f[:, 1], yz_f[0, 1]], color="C1", label="foot (synthetic)")
        yz_l = outer_loop_yz(W, F, min(pct, 98) / 100 * float(W[:, 0].max()))
        yz_l = yz_l - np.array([0.0, yz_l[:, 1].min()])
        ax.plot(np.r_[yz_l[:, 0], yz_l[0, 0]], np.r_[yz_l[:, 1], yz_l[0, 1]], color="C0", label="last (Open Run)")
        ax.set_aspect("equal")
        ax.set_title(f"{pct} % of length", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle("Same-station sections (foot axis and last axis both at y = 0; last sections shifted to z_min = 0) — illustration only, matching is step 4", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "foot_vs_last_sections.png", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--foot-dir", default=None, help="foot input directory (contract); default: synthetic development foot")
    args = ap.parse_args()
    t_all = time.time()

    # ------------------------------------------------------------------ Open Run
    stl = default_openrun_path()
    if stl is None:
        raise SystemExit("Open Run STL missing: run scripts/fetch_openrun.py")
    Vn, Fn = read_stl(stl)
    W, F, frame = load_openrun_last(stl)
    Vd, Fd = defeature_openrun(Vn, Fn)
    RESULTS["openrun"] = {
        "sha256": sha256_file(stl),
        "triangles_raw": int(len(Fn)),
        "triangles_defeatured": int(len(F)),
        "volume_raw_mm3": mesh_volume(Vn, Fn),
        "volume_defeatured_mm3": mesh_volume(W, F),
        "frame_alpha_deg": frame.alpha_deg,
        "length_mm": frame.length,
        "bbox_last_frame_mm": np.ptp(W, axis=0).tolist(),
    }
    low = W[W[:, 2] < 40]
    RESULTS["openrun"]["handedness_evidence"] = {
        "x_frac_of_widest_lateral(+y)": float(low[np.argmax(low[:, 1]), 0] / frame.length),
        "x_frac_of_widest_medial(-y)": float(low[np.argmin(low[:, 1]), 0] / frame.length),
    }
    st = last_style(W, F)
    RESULTS["last_style"] = st.as_dict()
    RESULTS["last_key_quantities"] = last_key_quantities(W, F)
    RESULTS["last_stations"] = {
        str(p): {k: v for k, v in sm.as_dict().items() if k in ("x", "width", "height", "girth", "R_top")}
        for p, sm in zip((20, 40, 60, 80), last_station_metrics(W, F, [0.2, 0.4, 0.6, 0.8]))
    }

    # ------------------------------------------------------------------ lattice ablation
    rows = []
    configs = {}
    for spacing in ("uniform", "cosine"):
        for S in (21, 41):
            for M in (16, 24, 32, 48):
                t0 = time.time()
                lat = fit_lattice(W, F, S, M, spacing)
                tf = time.time() - t0
                e = reconstruction_error(lat, W, F, n_samples=60000)
                fit = [d["max_err"] for d in lat.meta["section_fit"]]
                rows.append(
                    {
                        "spacing": spacing,
                        "S": S,
                        "M": M,
                        "n_ctrl_total": S * M,
                        "fit_s": tf,
                        "section_fit_max_mm": float(np.max(fit)),
                        "section_fit_median_mm": float(np.median(fit)),
                        **{k: e[k] for k in ("body_mean", "body_rms", "body_p99", "body_max", "all_mean", "all_p99", "all_max")},
                        "volume_ratio": e["recon_volume"] / mesh_volume(W, F),
                        "watertight": e["recon_watertight"],
                    }
                )
                if (spacing, S, M) in (("cosine", 21, 16), ("cosine", 21, 24), ("cosine", 21, 32), ("uniform", 21, 32)):
                    configs[(spacing, S, M)] = lat
                print(f"{spacing:8s} S={S} M={M:2d}  body p99 {e['body_p99']:.3f}  mean {e['body_mean']:.3f}  max {e['body_max']:.2f}  all p99 {e['all_p99']:.2f}", flush=True)
    RESULTS["lattice_ablation"] = rows
    default = fit_lattice(W, F, 21, 32, "cosine")
    default.save(ROOT / "docs" / "openrun42_lattice_S21_M32.npz")
    section_fit_figure(W, F, default)
    error_profile_figure(W, F, configs)

    # ------------------------------------------------------------------ foot input
    if args.foot_dir:
        fi = load_foot_input(args.foot_dir)
        origin = f"contract directory {args.foot_dir}"
    else:
        V, Fm = synthetic_foot(SyntheticFootParams())
        Wf, Gf = random_pose(V, Fm, np.random.default_rng(11), mirror=True)  # right foot in an arbitrary pose
        fi = dev_foot_input(Wf, Gf, "right")
        tmp = ROOT / "outputs" / "dev_foot_input"
        save_foot_input(tmp, fi.V, fi.F, fi.measure, fi.uncertainty)
        fi2 = load_foot_input(tmp)  # round trip through the file contract
        RESULTS["contract_roundtrip_max_abs_mm"] = float(np.abs(fi2.V - fi.V).max())
        origin = "synthetic development foot (right foot, random pose, mirrored to the canonical left-foot frame)"
    f = fi.features or extract_features(fi.V, fi.F)
    RESULTS["foot"] = {
        "origin": origin,
        "keys": f.key_dict(),
        "flags": f.flags,
        "watertight": fi.watertight,
        "mirrored_to_canonical": bool(fi.frame.mirrored) if fi.frame else False,
        "sections": {str(int(p)): {k: v for k, v in s.as_dict().items() if k in ("x", "width", "height", "girth", "girth_true", "R_top")} for p, s in f.sections.items() if p in (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)},
        "uncertainty_std": dict(zip(fi.uncertainty.names, fi.uncertainty.std.tolist())),
        "uncertainty_corr_offdiag": float(fi.uncertainty.corr[0, 1]),
        "warnings": fi.warnings,
    }
    foot_vs_last_figure(fi.V, fi.F, f, W, F)
    RESULTS["runtime_s"] = time.time() - t_all
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "M1_results.json").write_text(json.dumps(with_environment(RESULTS), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"done in {RESULTS['runtime_s']:.0f} s -> docs/M1_results.json, docs/figs/")


if __name__ == "__main__":
    main()
