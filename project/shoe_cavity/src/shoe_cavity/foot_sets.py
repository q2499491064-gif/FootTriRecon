"""Development foot sets of the closed-loop simulation beyond Foot3D Multiview: the UQ foot scans (100 feet) and the Ningbo scans (50 feet).

Names (the ``--feet`` / ``--set`` vocabulary of ``scripts/closed_loop_sim.py``):

    0035 ... 0048   Foot3D Multiview (``demo_milestone3.load_foot("f3d_<case>")``, unchanged)
    uq<pid>         UQ foot scans (uq001 ... uq103, 100 participants), loading fBW (full body weight), 12 000-face meshes of the data repository: ``<UQ_FOOT_ROOT>/manifest.json`` + ``meshes/<pid>_fBW.ply``
    nb01 ... nb50   Ningbo 50, ``<NINGBO_DIR>/<n>.stl`` (mm, closed, sole at z = 0, cut at z = 150 mm; Zenodo 10.5281/zenodo.13297928)

Both external sets are right feet; ``dev_foot_input(..., "right")`` mirrors them into the canonical left-foot frame, so everything downstream (``zone_weights``, ``closed_loop``) sees
the same frame as for Foot3D. ``ground="contact"`` lowers the scan by its own plantar contact height before the final measurement (the Foot3D convention of ``demo_milestone3``).
The scans are development input: the UQ meshes are CC0, the Ningbo scans stay in the container (not in the repository); per-foot numbers go to the run directory, not to the repository.

    python -m shoe_cavity.foot_sets [--set uq,ningbo] [--out census.json]    # census of the sets: size, closed, frame, flags
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .contract import FootInput, dev_foot_input
from .meshio import read_stl

SETS = ("foot3d", "uq", "ningbo")
UQ_LOADING = "fBW"
_SEED_BASE = {"foot3d": 0, "uq": 1000, "ningbo": 2000}  # foot3d: int(case) as before, so the Foot3D draws do not change

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4", "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def uq_root() -> Path:
    return Path(os.environ.get("UQ_FOOT_ROOT", "/home/user/foottrirecon-data/UQ_foot"))


def ningbo_dir() -> Path:
    return Path(os.environ.get("NINGBO_DIR", "/home/user/ningbo50"))


# ---------------------------------------------------------------------------- names


def set_of(name: str) -> str:
    """The set a foot name belongs to: ``foot3d`` (digits only), ``uq`` (``uq<pid>``) or ``ningbo`` (``nb<nn>``)."""
    if name.isdigit():
        return "foot3d"
    if name.startswith("uq") and name[2:].isdigit():
        return "uq"
    if name.startswith("nb") and name[2:].isdigit():
        return "ningbo"
    raise KeyError(name)


def foot_seed(name: str) -> int:
    """Integer that enters the draw seed of the foot (``[seed, 100 + foot_seed, draw]``): ``int(case)`` for Foot3D (35 ... 48, as before), 1000 + pid for UQ, 2000 + n for Ningbo."""
    s = set_of(name)
    return _SEED_BASE[s] + int(name if s == "foot3d" else name[2:])


def uq_names(root=None) -> list[str]:
    """``uq<pid>`` of the UQ feet with loading fBW and ``qc_ok`` in the manifest, sorted (100 for the data repository; the pids run 001 ... 103 with gaps)."""
    root = Path(root) if root else uq_root()
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return sorted("uq" + r["pid"] for r in man if r["loading"] == UQ_LOADING and r.get("qc_ok", True))


def ningbo_names(root=None) -> list[str]:
    """``nb<nn>`` of the STL files ``<n>.stl`` of the Ningbo folder, numerically sorted (50 for the Zenodo record)."""
    root = Path(root) if root else ningbo_dir()
    names = ["nb%02d" % n for n in sorted(int(p.stem) for p in root.glob("*.stl") if p.stem.isdigit())]
    if not names:
        raise FileNotFoundError("no <n>.stl in %s (NINGBO_DIR: the folder that holds 1.stl ... 50.stl)" % root)
    return names


NINGBO_EXCLUDED = ("nb07", "nb47")  # the two STL files of the Zenodo record that are not closed meshes (decision thread 2026-10-26: left out, not repaired; 48 feet remain); a single foot can still be named with ``--feet``


def set_names(sets, foot3d=()) -> list[str]:
    """Feet of the comma list / sequence ``sets`` of {foot3d, uq, ningbo}; ``foot3d`` stands for the names given in ``foot3d`` (the script's default 13)."""
    if isinstance(sets, str):
        sets = [s for s in sets.split(",") if s]
    out: list[str] = []
    for s in sets:
        if s == "foot3d":
            out += list(foot3d)
        elif s == "uq":
            out += uq_names()
        elif s == "ningbo":
            out += [n for n in ningbo_names() if n not in NINGBO_EXCLUDED]
        else:
            raise ValueError("unknown foot set %r (choose from %s)" % (s, ", ".join(SETS)))
    return out


def resolve_feet(set_arg, feet_arg, foot3d_default) -> list[str]:
    """Feet of a run: the sets of ``set_arg`` first, then the single feet of ``feet_arg``; without either the ``foot3d_default`` feet. Duplicates drop out (first one stays); a name of no set raises ``KeyError``."""
    names = set_names(set_arg, foot3d=foot3d_default) if set_arg else []
    if feet_arg:
        names += [f for f in feet_arg.split(",") if f]
    elif not set_arg:
        names += list(foot3d_default)
    names = list(dict.fromkeys(names))
    for n in names:
        set_of(n)
    return names


# ---------------------------------------------------------------------------- readers


def read_ply(path) -> tuple[np.ndarray, np.ndarray]:
    """Binary little-endian PLY with one vertex element of scalar properties (x, y, z first) and triangle faces (``list <count> <index> vertex_indices``), as written for the data repository."""
    with open(path, "rb") as fh:
        data = fh.read()
    end = data.find(b"end_header")
    if end < 0:
        raise ValueError("%s: no PLY header" % path)
    nl = data.index(b"\n", end)
    head = data[:nl].decode("ascii").splitlines()
    if not head or head[0].strip() != "ply" or "format binary_little_endian 1.0" not in [h.strip() for h in head]:
        raise ValueError("%s: only binary_little_endian PLY is supported" % path)
    elems: list[tuple[str, int, list]] = []
    for line in head[1:]:
        w = line.split()
        if not w:
            continue
        if w[0] == "element":
            elems.append((w[1], int(w[2]), []))
        elif w[0] == "property" and elems:
            elems[-1][2].append(w[1:])
    pos = nl + 1
    V = F = None
    for name, n, props in elems:
        if name == "vertex":
            if any(p[0] == "list" for p in props):
                raise ValueError("%s: list property on vertices" % path)
            dt = np.dtype([(p[1], _PLY_TYPES[p[0]]) for p in props])
            rec = np.frombuffer(data, dt, n, pos)
            pos += n * dt.itemsize
            V = np.stack([rec[k].astype(np.float64) for k in ("x", "y", "z")], axis=1)
        elif name == "face":
            if len(props) != 1 or props[0][0] != "list":
                raise ValueError("%s: faces need exactly one list property" % path)
            dt = np.dtype([("n", _PLY_TYPES[props[0][1]]), ("i", _PLY_TYPES[props[0][2]], 3)])
            rec = np.frombuffer(data, dt, n, pos)
            pos += n * dt.itemsize
            if not (rec["n"] == 3).all():
                raise ValueError("%s: non-triangle faces" % path)
            F = rec["i"].astype(np.int64)
        else:
            raise ValueError("%s: unexpected PLY element %r" % (path, name))
    if V is None or F is None:
        raise ValueError("%s: vertex or face element missing" % path)
    return V, F


def write_ply(path, V: np.ndarray, F: np.ndarray) -> None:
    """Binary little-endian PLY (float x y z, ``uchar int`` faces): the format of the data repository's meshes."""
    V, F = np.asarray(V, "<f4"), np.asarray(F, "<i4")
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n" % (len(V), len(F))
    fr = np.empty(len(F), np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    fr["n"], fr["i"] = 3, F
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(V.tobytes())
        fh.write(fr.tobytes())


def clean_mesh(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop faces with a repeated vertex and the vertices no face uses (an STL read leaves both behind only for degenerate triangles)."""
    F = np.asarray(F, np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(V, float)[used], remap[F]


def read_foot_mesh(name: str) -> tuple[np.ndarray, np.ndarray]:
    """World-frame mesh (mm) of a UQ or Ningbo foot, a right foot with the sole at z ~ 0 (not yet lowered to its own contact height)."""
    s = set_of(name)
    if s == "uq":
        path = uq_root() / "meshes" / ("%s_%s.ply" % (name[2:], UQ_LOADING))
        V, F = read_ply(path)
    elif s == "ningbo":
        path = ningbo_dir() / ("%d.stl" % int(name[2:]))
        V, F = read_stl(path)
    else:
        raise KeyError("%s is a Foot3D case: use demo_milestone3.load_foot('f3d_%s')" % (name, name))
    return clean_mesh(V, F)


def load_foot(name: str, ground: str = "contact") -> FootInput:
    """Development foot input of a UQ (``uq001``) or Ningbo (``nb01``) foot: ``dev_foot_input(V, F, "right")`` (the canonical left-foot frame, axis iterated from the second toe, assumed uncertainty),
    ``ground="contact"`` lowering the scan by its own plantar contact height first (as ``demo_milestone3.load_foot`` does for Foot3D), ``"scene"`` measuring against z = 0 as given.
    A mesh that is not closed raises ``ValueError`` (the part-1 definitions and the fit-risk volumes need a closed surface)."""
    V, F = read_foot_mesh(name)
    fi = dev_foot_input(V, F, "right")
    if ground == "contact":
        z_c = float(fi.features.qc["floor_offset"])
        fi = dev_foot_input(V - np.array([0.0, 0.0, z_c]), F, "right")
    elif ground != "scene":
        raise ValueError("ground must be 'contact' or 'scene'")
    if not fi.watertight:
        raise ValueError("%s: the mesh is not closed" % name)
    return fi


# ---------------------------------------------------------------------------- census


def measurement_flags(fi: FootInput) -> list[str]:
    """The flags of the foot measurement (``dev_foot_input`` records them in the warnings)."""
    for w in fi.warnings:
        if w.startswith("measurement flags: "):
            return w[len("measurement flags: "):].split(", ")
    return []


def census(names, ground: str = "contact") -> list[dict]:
    """One row per foot: set, FL, FW, closed, mirrored, flags, faces; a foot that does not load gets ``error``."""
    rows = []
    for n in names:
        try:
            fi = load_foot(n, ground)
            tg = fi.targets()
            rows.append(dict(foot=n, set=set_of(n), FL=float(tg.FL), FW=float(tg.FW), closed=bool(fi.watertight), mirrored=bool(fi.frame.mirrored), n_faces=int(len(fi.F)),
                             flags=measurement_flags(fi)))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(foot=n, set=set_of(n), error="%s: %s" % (type(e).__name__, e)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="uq,ningbo", help="comma list of uq, ningbo (Foot3D is loaded by demo_milestone3)")
    ap.add_argument("--feet", default=None, help="explicit names (uq001,nb01,...) instead of --set")
    ap.add_argument("--ground", default="contact", choices=("contact", "scene"))
    ap.add_argument("--out", default=None, help="write the census as JSON (per-foot numbers: keep it out of the repository)")
    a = ap.parse_args(argv)
    names = [f for f in a.feet.split(",") if f] if a.feet else set_names(a.set)
    rows = census(names, a.ground)
    bad = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    for s in SETS:
        r = [x for x in ok if x["set"] == s]
        if r:
            fl, fw = np.array([x["FL"] for x in r]), np.array([x["FW"] for x in r])
            print("%-7s n=%d  FL %.1f-%.1f (mean %.1f)  FW %.1f-%.1f (mean %.1f)  closed %d  mirrored %d  with flags %d" % (
                s, len(r), fl.min(), fl.max(), fl.mean(), fw.min(), fw.max(), fw.mean(), sum(x["closed"] for x in r), sum(x["mirrored"] for x in r), sum(bool(x["flags"]) for x in r)))
    for r in bad:
        print("FAILED", r["foot"], r["error"])
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
