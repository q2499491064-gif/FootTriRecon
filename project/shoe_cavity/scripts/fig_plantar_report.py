#!/usr/bin/env python3
"""Report figure of the footbed design for a foot whose sole was not seen.

    python scripts/fig_plantar_report.py PLANTAR.json OUT.png [--sweep sigma1.json sigma5.json ...]

``PLANTAR.json`` / ``PLANTAR.npz`` are written by ``plantar_eval.py``. Panels: the plantar prior (mean height, σ), the designed support
height and bed modulus, peak pressure of the designs on fresh samples and on the stress fields, and (with ``--sweep``) peak pressure
against the prior σ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {"flat": "template floor", "flat+E": "template floor\n+ best uniform E", "conformal": "copy of mean sole", "conformal+E": "copy of mean sole\n+ best uniform E", "lower_bound": "lower-bound support", "lower_bound+E": "lower-bound support\n+ best uniform E", "robust": "designed footbed\n(quantile support + variable E)"}
COL = {"flat": "#c9c9c9", "flat+E": "#9a9a9a", "conformal": "#f1c27d", "conformal+E": "#e0902c", "lower_bound": "#a9cfe6", "lower_bound+E": "#5b9bc7", "robust": "#1f6f8b"}


def grid(npz, key):
    a = np.full(npz["mask"].shape, np.nan)
    a.reshape(-1)[npz["cells"]] = npz[key]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("out")
    ap.add_argument("--sweep", nargs="*", default=[])
    a = ap.parse_args()
    js = json.load(open(a.json))
    nz = np.load(Path(a.json).with_suffix(".npz"))
    x, y = nz["x"], nz["y"]
    fig = plt.figure(figsize=(15, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.25, 1.6])
    maps = (("mu", "plantar height, mean (mm)", "viridis", None), ("sigma", "plantar height, 1σ (mm)", "magma", None), ("b_robust", "designed support height above the floor (mm)", "cividis", None), ("E_robust", "designed bed modulus (MPa)", "plasma", None))
    for i, (key, title, cm, _) in enumerate(maps):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        if key in ("mu", "sigma"):
            F = np.where(nz["mask"], nz[key], np.nan)
        else:
            F = grid(nz, key)
        im = ax.imshow(F, origin="lower", extent=[y[-1], y[0], x[0], x[-1]], cmap=cm, aspect="equal")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.8)
    ax = fig.add_subplot(gs[:, 2])
    names = [n for n in LABELS if n in js["rows"]]
    held = [js["rows"][n]["peak_mean"] for n in names]
    stress = {k[7:-1]: [js["rows"][n][k]["peak"] for n in names] for k in js["rows"][names[0]] if k.startswith("stress[")}
    yy = np.arange(len(names))[::-1]
    ax.barh(yy, held, color=[COL[n] for n in names], height=0.62)
    for yi, v in zip(yy, held):
        ax.text(1.5, yi + 0.36, f"{v:.0f} kPa", va="bottom", fontsize=8)
    ax.set_yticks(yy)
    ax.set_yticklabels([LABELS[n] for n in names], fontsize=8)
    ax.set_title("peak pressure (highest 10 % of the area, kPa)\nbars: 200 fresh prior samples\nmarkers: four stress fields", fontsize=9, loc="left")
    marks = ("o", "s", "^", "D")
    for (k, v), mk in zip(stress.items(), marks):
        ax.scatter(v, yy, marker=mk, s=22, color="black", zorder=3, label=k)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.04), ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax = fig.add_subplot(gs[:, 3])
    if a.sweep:
        pts = []
        for f in a.sweep:
            j = json.load(open(f))
            pts.append((j["prior"]["sigma_free"], {n: j["rows"][n]["peak_mean"] for n in j["rows"]}))
        pts.sort()
        for n in ("flat+E", "conformal+E", "lower_bound+E", "robust"):
            ax.plot([p[0] for p in pts], [p[1][n] for p in pts], marker="o", color=COL[n], label=LABELS[n].replace("\n", " "), lw=2)
        ax.set_xlabel("assumed 1σ in the free arch zone (mm)")
        ax.set_ylabel("peak pressure on fresh samples (kPa)")
        ax.set_title("the less is known about the sole, the higher the peak pressure", fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    else:
        ax.axis("off")
    fig.suptitle("Footbed for a foot whose sole was not seen (sole view: toe up, medial on the left; Winkler bed model, model pressure not a measurement, prior numbers are assumptions)", fontsize=11)
    fig.savefig(a.out, dpi=140)


if __name__ == "__main__":
    main()
