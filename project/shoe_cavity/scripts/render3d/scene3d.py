"""Write a triangle-mesh scene for scene.html (three.js) and render it with render.mjs (headless Chromium).

    from scene3d import Mesh, render
    render([Mesh(V, F, "#d9d4cc")], "out.png", azim=-50, elev=18, size=(1600, 1000))
"""
from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


@dataclass
class Mesh:
    V: np.ndarray
    F: np.ndarray
    color: str = "#cccccc"
    roughness: float = 0.55
    metalness: float = 0.0
    flat: bool = False
    opacity: float = 1.0


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def render(meshes, out, azim=-50.0, elev=18.0, size=(1600, 1000), dist=2.2, fov=26.0, workdir=None, **kw) -> Path:
    """Render ``meshes`` (z up) to a png with a transparent or ``background``-coloured backdrop."""
    out = Path(out).resolve()
    work = Path(workdir).resolve() if workdir else out.parent / (out.stem + "_work")  # one folder per image: parallel renders must not share scene_data.js
    work.mkdir(parents=True, exist_ok=True)
    for name in ("scene.html", "three.min.js"):
        dst = work / name
        if not dst.exists() or dst.read_bytes() != (HERE / name).read_bytes():
            dst.write_bytes((HERE / name).read_bytes())
    scene = dict(width=int(size[0]), height=int(size[1]), azim=float(azim), elev=float(elev), dist=dist, fov=fov, **kw)
    scene["meshes"] = [dict(pos=_b64(np.asarray(m.V, np.float32)), idx=_b64(np.asarray(m.F, np.uint32)), color=m.color, roughness=m.roughness,
                            metalness=m.metalness, flat=m.flat, opacity=m.opacity) for m in meshes]
    (work / "scene_data.js").write_text("window.SCENE = " + json.dumps(scene) + ";\n")
    r = subprocess.run(["node", str(HERE / "render.mjs"), str(work / "scene.html"), str(out), str(size[0]), str(size[1])], capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"render failed: {r.stdout[-800:]} {r.stderr[-800:]}")
    return out
