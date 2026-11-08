#!/usr/bin/env python3
"""Report figures of the wrap design: room maps of one Foot3D foot (scalar design vs wrap design) and the per-foot statistics.

    python scripts/fig_wrap_report.py EVAL_DIR/final OUTDIR [--foot 0045] [--noise 1.5] [--seed 1]

``EVAL_DIR/final`` is a ``wrap_eval.py`` output folder (``result_*.json``, ``lattices_*.npz``; the seating range of the foot is read from the result). Foot3D scans are development input:
the figures go to the shared project folder, not into the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask  # noqa: E402

BINS = [-20, -2, 0, 3, 8, 12, 40]
COLORS = ["#b2182b", "#ef8a62", "#d9d9d9", "#a6cee3", "#4f8fc7", "#1f4e8c"]
LABELS = ["< −2 mm  presses", "−2…0  touches", "0…3  snug", "3…8  ease", "8…12  loose", "> 12  very loose"]
NAMES = {"scalar": "Scalar design (9 section numbers)", "wrap": "Wrap design (surface chance constraint)"}


def room_maps(evdir: Path, out: Path, foot: str, noise: float, seed: int):
    truth = D.load_foot("f3d_" + foot, "contact")
    z = np.load(evdir / f"lattices_{foot}_s{noise:g}_seed{seed}.npz")
    res = json.load(open(evdir / f"result_s{noise:g}_seed{seed}.json"))["feet"][foot]
    base = D.load_base_last("gb")
    S = sample_foot(truth.V, truth.F, float(truth.targets().FL))
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 6.0), constrained_layout=True)
    cmap, norm = ListedColormap(COLORS), BoundaryNorm(BINS, len(COLORS))
    for r, meth in enumerate(("scalar", "wrap")):
        lat = base.copy(z[meth])
        lat.tau = z["tau"]
        lat.length = float(res["L_last"])
        cover = covered_mask(lat, UpperParams())
        pr = Projector(lat)
        pl = best_placement(S, truth.V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=tuple(res["frame"]["dx_range"]))
        X = pl.apply(S.X)
        c = pr.query(X)[0]
        m = cover(X, S)
        s = 2.0 + 1.6 * np.sqrt(S.area)
        for a, (view, sel, xy) in zip(axes[r], (("lateral", S.N[:, 1] > 0.3, (0, 2)), ("medial", S.N[:, 1] < -0.3, (0, 2)), ("dorsal", S.N[:, 2] > 0.5, (0, 1)))):
            k = m & sel
            sc = a.scatter(S.X[k, xy[0]], S.X[k, xy[1]], c=np.clip(c[k], -19, 39), s=s[k], cmap=cmap, norm=norm, linewidths=0)
            a.set_aspect("equal")
            if r == 0:
                a.set_title(view + " view", fontsize=10)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        axes[r][0].set_ylabel(f"{NAMES[meth]}\npressing > 2 mm: {100 * np.average(c[m] < -2, weights=S.area[m]):.1f} % of the area\nloose > 8 mm: {100 * np.average(c[m] > 8, weights=S.area[m]):.1f} %", fontsize=9, labelpad=8)
    cb = fig.colorbar(sc, ax=axes, ticks=[(BINS[i] + BINS[i + 1]) / 2 for i in range(len(COLORS))], shrink=0.7, pad=0.01)
    cb.ax.set_yticklabels(LABELS, fontsize=8)
    cb.set_label("room between foot and cavity wall along the wall normal", fontsize=8)
    fig.suptitle("Where the foot lies relative to the cavity wall (one Foot3D foot, reconstruction error 1.5 mm simulated; judged against the true scan)", fontsize=11)
    fig.savefig(out / f"wrap_room_maps_{foot}.png", dpi=140)
    plt.close(fig)


def per_foot(evdir: Path, out: Path, noise: float, seed: int):
    res = json.load(open(evdir / f"result_s{noise:g}_seed{seed}.json"))["feet"]
    feet = sorted(res)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for ax, (key, title, thr) in zip(axes, (("pressed", "share of wall area pressing > 2 mm", None), ("loose", "share of wall area loose > 8 mm", None), ("pressure_mm", "RMS penetration of the wall (mm)", None))):
        for i, f in enumerate(feet):
            a, b = res[f]["methods"]["scalar"]["all"][key], res[f]["methods"]["wrap"]["all"][key]
            ax.plot([a, b], [i, i], color="#bbbbbb", lw=1.2, zorder=1)
            ax.scatter([a], [i], color="#e08a2c", s=34, zorder=2, label="scalar design" if i == 0 else None)
            ax.scatter([b], [i], color="#1f6f8b", s=34, zorder=3, label="wrap design" if i == 0 else None)
        ax.set_yticks(range(len(feet)))
        ax.set_yticklabels([f"foot {f}" for f in feet], fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(out / "wrap_per_foot.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evdir")
    ap.add_argument("out")
    ap.add_argument("--foot", default="0045")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_foot(Path(a.evdir), out, a.noise, a.seed)
    room_maps(Path(a.evdir), out, a.foot, a.noise, a.seed)


if __name__ == "__main__":
    main()
