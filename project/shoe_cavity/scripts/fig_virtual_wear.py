#!/usr/bin/env python3
"""Fit maps of the designed lasts on the true foot (3D renders): the true scan, seated in each design at its own best placement, coloured by the room to the wall.

    red: pressed (room < −2 mm)   orange: touching (−2…0)   green: fitting (0…8)   blue: loose (> 8 mm)   grey: not covered by the upper / sole

One row per design (graded base last, scalar design, wrap design), two views each (lateral, top-front three-quarter). Usage:

    python scripts/fig_virtual_wear.py RUN_DIR FOOT OUT.png [--noise 1.5] [--seed 1] [--methods graded,scalar,wrap]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "render3d"))

import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from scene3d import Mesh, render  # noqa: E402
from shoe_cavity.last_param import LastLattice  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot  # noqa: E402
from shoe_cavity.wrap_design import best_placement, covered_mask  # noqa: E402

COLORS = {"pressed": "#d1342b", "touch": "#f09a2e", "fit": "#74b66a", "loose": "#4a86c5", "off": "#c9ccd1"}
LABEL = {"graded": "分级基础楦", "scalar": "标量设计", "wrap": "包裹设计"}


def bins(c: np.ndarray, covered: np.ndarray) -> np.ndarray:
    b = np.full(len(c), 3)
    b[c <= 8.0] = 2
    b[c < 0.0] = 1
    b[c < -2.0] = 0
    b[~covered] = 4
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("foot")
    ap.add_argument("out")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--methods", default="graded,scalar,wrap")
    a = ap.parse_args()
    run = Path(a.run_dir)
    res = json.loads(next(run.glob(f"result_s{a.noise:g}_seed{a.seed}.json")).read_text())["feet"][a.foot]
    z = np.load(run / f"lattices_{a.foot}_s{a.noise:g}_seed{a.seed}.npz")
    truth = D.load_foot("f3d_" + a.foot, "contact")
    FL = float(truth.targets().FL)
    S = sample_foot(truth.V, truth.F, FL)
    base = LastLattice(P=z["graded"], tau=z["tau"], length=float(z["length"]))
    cover = covered_mask(base, UpperParams())
    names = ("pressed", "touch", "fit", "loose", "off")
    out_dir = Path(a.out).resolve().parent
    tiles = []
    for m in a.methods.split(","):
        lat = LastLattice(P=z[m], tau=z["tau"], length=float(z["length"]))
        pr = Projector(lat)
        pl = best_placement(S, truth.V, lat, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=tuple(res["frame"]["dx_range"]))
        Vp = pl.apply(truth.V)
        c = pr.query(Vp)[0]
        # covered vertices: the sample rule (above the plantar 12 mm, under the shank cut) and the opening of the upper
        from shoe_cavity.wrap import vertex_normals

        N = vertex_normals(truth.V, truth.F)
        ok = (truth.V[:, 0] > 2.0) & (truth.V[:, 0] < FL - 1.0) & (truth.V[:, 2] < 110.0) & ~((N[:, 2] < -0.3) & (truth.V[:, 2] < 12.0))
        # the opening uses the sample's foot-frame height: build a pseudo FootSamples only for the fields the mask reads
        class _S:  # noqa: N801
            pass

        s = _S()
        s.X = truth.V
        ok &= cover(Vp, s)
        b = bins(c, ok)
        fb = b[truth.F].max(axis=1)  # a face takes its worst vertex bin
        fb = np.where((b[truth.F] == 4).any(axis=1), 4, fb)
        for view, (az, el, dist) in {"lateral": (90.0, 6.0, 2.0), "top": (-52.0, 38.0, 2.5)}.items():
            keep = (truth.V[truth.F][:, :, 2] < 112.0).all(axis=1)  # the shank above the opening is not part of the picture
            meshes = [Mesh(Vp, truth.F[(fb == k) & keep], COLORS[names[k]], roughness=0.7) for k in range(5) if ((fb == k) & keep).any()]
            p = out_dir / f"_tmp_{a.foot}_{m}_{view}.png"
            render(meshes, p, azim=az, elev=el, size=(900, 700), dist=dist, background="#f4f5f7", exposure=0.7, hemi=0.6, key=1.0, fill=0.4, rim=0.3, floor=False)
            tiles.append((m, view, p))
    from PIL import Image, ImageDraw, ImageFont

    W, H = 900, 700
    methods = a.methods.split(",")
    sheet = Image.new("RGB", (2 * W, len(methods) * H + 60), "#f4f5f7")
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 34)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    for i, (m, view, p) in enumerate(tiles):
        r, cidx = divmod(i, 2)
        im = Image.open(p).convert("RGBA")
        bg = Image.new("RGBA", im.size, "#f4f5f7")
        sheet.paste(Image.alpha_composite(bg, im).convert("RGB"), (cidx * W, 60 + r * H))
        if cidx == 0:
            dr.text((12, 70 + r * H), LABEL.get(m, m), fill="#222", font=font)
    x = 12
    for col, t in zip(("pressed", "touch", "fit", "loose", "off"), ("压脚 < -2 mm", "贴 -2…0", "合适 0…8", "过松 > 8", "未覆盖")):
        dr.rectangle([x, 16, x + 30, 46], fill=COLORS[col])
        dr.text((x + 38, 10), t, fill="#222", font=font)
        x += 38 + int(dr.textlength(t, font=font)) + 30
    sheet.save(a.out)
    for _, _, p in tiles:
        p.unlink(missing_ok=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
