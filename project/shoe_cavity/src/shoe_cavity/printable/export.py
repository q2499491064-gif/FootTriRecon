"""STL / 3MF writers (mm), plan JSON."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np


def write_stl(path, V: np.ndarray, F: np.ndarray, name: str = "shoe") -> None:
    """Binary STL, outward normals (counter-clockwise faces)."""
    tri = V[F].astype("<f4")
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n.astype("<f4"), tri
    with open(path, "wb") as f:
        f.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())


def write_3mf(path, objects: list[tuple[str, np.ndarray, np.ndarray]], title: str = "shoe") -> None:
    """3MF (core spec, unit millimetre) with one named object per mesh; meshes are written as given (already placed)."""
    parts = ['<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n']
    parts.append(f' <metadata name="Title">{title}</metadata>\n <resources>\n')
    for k, (name, V, F) in enumerate(objects, start=1):
        parts.append(f'  <object id="{k}" name="{name}" type="model">\n   <mesh>\n    <vertices>\n')
        parts.append("".join(f'     <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n' for x, y, z in V))
        parts.append("    </vertices>\n    <triangles>\n")
        parts.append("".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in F))
        parts.append("    </triangles>\n   </mesh>\n  </object>\n")
    parts.append(" </resources>\n <build>\n")
    parts.append("".join(f'  <item objectid="{k}"/>\n' for k in range(1, len(objects) + 1)))
    parts.append(" </build>\n</model>\n")
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", "".join(parts))


def read_3mf(path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Minimal reader (for the round-trip test): objects of the core model file."""
    import xml.etree.ElementTree as ET

    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    out = []
    for obj in root.findall(".//m:object", ns):
        V = np.array([[float(v.get(a)) for a in "xyz"] for v in obj.findall(".//m:vertex", ns)])
        F = np.array([[int(t.get(a)) for a in ("v1", "v2", "v3")] for t in obj.findall(".//m:triangle", ns)])
        out.append((obj.get("name"), V, F))
    return out


def plan_to_json(plan, extra: dict | None = None) -> dict:
    """JSON-ready summary of a ``PrintPlan`` (numbers only, no meshes)."""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "R"}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    pieces = []
    for p in plan.pieces:
        pieces.append({
            "name": p.name, "body": p.body, "orientation": clean({k: v for k, v in p.orient["best"].items()}), "fits": bool(p.orient["fits"]),
            "stable": bool(p.orient["stable"]), "bed_ok": bool(p.orient["bed_ok"]), "top_orientations": clean(p.orient.get("top", [])), "rotation": p.R.tolist(), "info": clean(p.info),
        })
    out = {
        "cuts_mm": plan.cuts, "stable_by_body": getattr(plan, "stable", {}), "cut_study": clean(plan.study),
        "printer": {"name": plan.printer.name, "volume": list(plan.printer.volume), "margin": plan.printer.margin, "usable": list(plan.printer.usable)},
        "joint": plan.joint.__dict__, "slicer": {k: (list(v) if isinstance(v, tuple) else v) for k, v in plan.slicer.__dict__.items()},
        "pieces": pieces,
        "plates": [[{"piece": plan.pieces[k].name, "x": x, "y": y} for k, x, y in plate] for plate in plan.plates],
    }
    if extra:
        out.update(extra)
    return out


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
