#!/usr/bin/env python3
"""Figures of the sock-lattice shoe written by ``build_sock_shoe.py`` (three.js through headless Chromium, ``render3d``).

    python scripts/render_sock_shoe.py OUTDIR [--views hero,lateral,...] [--color "#060607"]

Reads ``OUTDIR/shoe_sock.npz`` (and ``OUTDIR/foot_in_shoe.npz`` for the cut-away), writes ``OUTDIR/renders/sock_<view>.png``.
``render3d/three.min.js`` (three.js r128) has to sit next to ``scene.html``; ``CHROMIUM`` points at the browser if it is not the default.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "render3d"))

import numpy as np  # noqa: E402
from scene3d import Mesh, render  # noqa: E402

VIEWS = dict(hero=(-125, 16), lateral=(-90, 4), medial=(90, 4), top=(-90, 80), back=(180, 18), front=(-20, 14), bottom=(-90, -70))
LIGHT = dict(background="#c9ccd1", shadow_opacity=0.28, hemi=0.7, key=1.5, fill=0.5, rim=1.2, exposure=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--views", default=",".join(list(VIEWS) + ["cutaway"]))
    ap.add_argument("--color", default="#060607")  # three.js r128 takes the hex as linear: near-black renders as the black resin of the sample
    a = ap.parse_args()
    d = Path(a.outdir)
    s = np.load(d / "shoe_sock.npz")
    V, F = s["V"], s["F"]
    for k in a.views.split(","):
        out = d / "renders" / f"sock_{k}.png"
        if k == "cutaway":
            if not (d / "foot_in_shoe.npz").exists():
                continue
            f = np.load(d / "foot_in_shoe.npz")
            fV, fF = f["V"], f["F"]
            yc = float(np.median(fV[:, 1]))
            keep = V[F].mean(axis=1)[:, 1] > yc  # the medial half removed (left foot, y to the left: medial = −y), seen from the medial side
            render([Mesh(V, F[keep], a.color, roughness=0.38), Mesh(fV, fF, "#c98a66", roughness=0.75, opacity=0.45)], out, azim=-90, elev=10,
                   size=(1800, 1000), dist=2.0, fov=24, **LIGHT)
        else:
            az, el = VIEWS[k]
            render([Mesh(V, F, a.color, roughness=0.38)], out, azim=az, elev=el, size=(1800, 1100), dist=2.05, fov=24, floor=el > 0, **LIGHT)
        print("written", out, flush=True)


if __name__ == "__main__":
    main()
