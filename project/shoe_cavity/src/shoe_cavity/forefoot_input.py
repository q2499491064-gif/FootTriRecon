"""Forefoot input of the foot-input contract v1.2: ``forefoot_measure.json``, written by the top-view forefoot measurement (definition ``ff-v0.1``).

The file sits next to ``foot_measure.json`` and is optional; without it nothing downstream changes. It carries one measured thing, the outline of the
forefoot in the top-view photo (the outermost envelope of the forefoot as the top camera sees it, projected onto the plane z = ``z_ref``), and three
summaries of the same outline: the hallux valgus angle ``HV`` (and its footprint-style variant ``HV_m``), the fifth-toe angle ``V5`` and the toe type
(``d12`` = hallux tip − second toe tip along the B4 axis, positive = hallux longer). Angles are in degrees, lengths in mm::

    {"contract_version": "foot-input-v1.2", "forefoot_spec_version": "ff-v0.1", "frame": "world", "footedness": "left"|"right",
     "axis_b4": {"origin": [x, y, 0], "direction": [dx, dy, 0], "FL_b4": ..},
     "camera_top": {"K": .., "dist": .., "R": .., "t": .., "image_size": [w, h]},                 # world frame, kept as is
     "HV":   {"value": .., "std": .., "std_repeat": .., "def_id": "ff-v0.1:HVa", "flags": []},    # hallux towards the lateral side: positive
     "HV_m": {"value": .., "std": .., "std_repeat": .., "def_id": "ff-v0.1:HVm", "flags": []},
     "V5":   {"value": .., "std": .., "std_repeat": .., "def_id": "ff-v0.1:QVa", "flags": []},    # little toe towards the medial side: positive
     "toe_type": {"class": "egyptian"|"greek"|"square"|"unknown", "p": {..},
                  "d12": {"value": .., "std": .., "std_repeat": .., "def_id": "ff-v0.1:D12"}},
     "outline": {"z_ref": 15.0, "points_world": [[x, y], ..],      # every 1 mm along the arc, medial u = 0.55 → toe → lateral u = 0.55
                 "segments": {"unvalidated": [[i0, i1], ..]},       # index ranges (inclusive) of the 0.55–0.70 FL part
                 "std": {"medial": .., "toe": .., "lateral": ..}},  # σ along the outline normal, mm
     "qc": {"flags": [..], "n_views": 1}}

``frame == "world"`` is authoritative: the points are in the frame of ``foot_mm.obj`` (floor z = 0) and are brought to the canonical frame (pternion at the
origin, +x towards the toes, left-foot orientation) with the same ``FootFrame`` as the mesh. ``frame == "canonical"`` (synthetic feet, tests) is accepted on
the development path only.

Quality flags (``qc.flags`` and the flags of the items) go through the table ``FLAG_RULES``: ``off`` names what a flag switches off, ``print`` says what
the print path does (a block, or the same as the development path). Unknown flags warn on the development path and block on the print path.
``ForefootInput.use(name)`` says whether an item (``"HV"``, ``"HV_m"``, ``"V5"``, ``"d12"``) may enter a design rule, ``use_outline`` whether the outline may
correct the observed foot. An item flagged ``dev_not_met:<item>`` is reported and never used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contract import ContractBlocked, ContractError
from .foot_measure import FootFrame

FILE_NAME = "forefoot_measure.json"
SPEC_VERSION = "ff-v0.1"
CONTRACT_MAJOR, CONTRACT_KNOWN_MINOR = 1, 2
ITEM_IDS = {"HV": "ff-v0.1:HVa", "HV_m": "ff-v0.1:HVm", "V5": "ff-v0.1:QVa", "d12": "ff-v0.1:D12"}
TOE_CLASSES = ("egyptian", "greek", "square", "unknown")
U_TOE = 0.85  # outline points at x/FL ≥ this belong to the toe part (σ of the "toe" entry), the points before the first / after the last to the medial / lateral part
U_UNVALIDATED = (0.55, 0.70)  # the part of the outline that may be hidden by the lower leg (when the file flags it but names no index range)
OUTLINE_MIN_POINTS = 20

# flag → what it switches off ("all": the whole file, "outline": the outline correction, or item names) and what the print path does ("block" or "same")
FLAG_RULES = {
    "forefoot_outline_missing": {"off": ("all",), "print": "block"},
    "mask_clipped": {"off": ("outline",), "print": "block"},
    "hv_no_notch": {"off": ("HV", "HV_m"), "print": "same"},
    "qv_no_notch": {"off": ("V5",), "print": "same"},
    "toe_peaks_missing": {"off": ("d12",), "print": "same"},
    "outline_unvalidated_segment": {"off": (), "print": "same"},
    "a2_refine_missing": {"off": ("outline",), "print": "same"},
    "scan_toes_merged": {"off": ("d12",), "print": "block"},  # a flag of the scan reference files; in a design input it is a mix-up
}


class ForefootBlocked(ContractBlocked):
    """The forefoot file is readable but the rules forbid using it on this path (print mode)."""


@dataclass
class Item:
    value: float | None
    std: float | None
    std_repeat: float | None
    def_id: str
    flags: tuple = ()


@dataclass
class ForefootInput:
    spec_version: str
    footedness: str
    frame_source: str  # "world" (brought to canonical with the mesh's FootFrame) | "canonical"
    items: dict  # name → Item
    toe_class: str
    toe_p: dict
    z_ref: float
    outline_xy: np.ndarray | None  # (N, 2) canonical frame, medial → toe → lateral
    outline_weight: np.ndarray | None  # (N,) 1 = validated, 0 = unvalidated segment
    outline_sigma: np.ndarray | None  # (N,) σ along the outline normal, mm
    axis_b4: dict | None  # canonical frame: origin (3,), direction (3,), FL_b4
    camera_top: dict | None  # world frame, as in the file
    flags: tuple
    off: frozenset
    warnings: list = field(default_factory=list)
    blocks: list = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return bool(self.blocks)

    def use(self, name: str) -> bool:
        """May the item (``"HV"``, ``"HV_m"``, ``"V5"``, ``"d12"``) enter a design rule?"""
        it = self.items.get(name)
        return bool(not self.blocked and "all" not in self.off and name not in self.off and it is not None and it.value is not None and it.std is not None and it.std > 0)

    @property
    def use_outline(self) -> bool:
        return bool(not self.blocked and "all" not in self.off and "outline" not in self.off and self.outline_xy is not None and len(self.outline_xy) >= OUTLINE_MIN_POINTS)


def _item(d, name: str, warnings: list, extra_flags=()) -> Item | None:
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ContractError(f"forefoot_measure.json: {name} must be an object with value / std / def_id")
    v, s, sr = d.get("value"), d.get("std"), d.get("std_repeat")
    flags = tuple(d.get("flags") or ()) + tuple(extra_flags)
    def_id = d.get("def_id", "")
    if def_id != ITEM_IDS[name]:
        warnings.append(f"{name}: def_id {def_id!r} is not {ITEM_IDS[name]!r}; the item is not used")
        flags = flags + ("def_id_mismatch",)
    for k, x in (("value", v), ("std", s), ("std_repeat", sr)):
        if x is not None and not np.isfinite(x):
            raise ContractError(f"forefoot_measure.json: {name}.{k} is not finite")
    return Item(None if v is None else float(v), None if s is None else float(s), None if sr is None else float(sr), def_id, flags)


def _dispose(flags, mode: str, off: set, warnings: list, blocks: list, item: str | None = None):
    """Apply ``FLAG_RULES`` to ``flags``; ``item`` is the item a flag of an item belongs to (such a flag switches off that item only)."""
    for f in flags:
        name, _, arg = f.partition(":")
        if f == "def_id_mismatch":
            off.add(item)
        elif name == "dev_not_met":
            tgt = item or arg or "all"
            off.add(tgt)
            warnings.append(f"flag {f}: {tgt} did not meet its development criterion, it is reported but not used")
        elif f in FLAG_RULES:
            rule = FLAG_RULES[f]
            if rule["print"] == "block" and mode == "print":
                blocks.append(f"flag {f} blocks the print path")
            else:
                targets = {item} if (item and rule["off"]) else set(rule["off"])
                off.update(targets)
                warnings.append(f"flag {f}" + (f": {', '.join(sorted(targets))} off" if targets else ""))
        else:
            (blocks if mode == "print" else warnings).append(f"unknown forefoot flag {f!r}")


def load_forefoot_input(src, frame: FootFrame | None, FL: float, footedness: str | None = None, mode: str = "development", on_block: str = "raise") -> ForefootInput | None:
    """Read ``forefoot_measure.json`` (a file, a foot-input directory, or the parsed dict) and bring the outline into the canonical frame.

    ``frame``: the world → canonical frame of the mesh (``FootInput.frame``; None if the mesh was canonical already); ``FL`` the foot length of the
    mesh (mm); ``footedness`` that of the foot input, cross-checked with the file. Returns None when a directory has no such file.
    ``mode="development"`` or ``"print"``; ``on_block="raise"`` raises ``ForefootBlocked``, ``"return"`` returns the input with ``blocks`` set.
    """
    if mode not in ("development", "print"):
        raise ValueError(f"mode must be 'development' or 'print', got {mode!r}")
    if isinstance(src, dict):
        m = src
    else:
        p = Path(src)
        p = p / FILE_NAME if p.is_dir() else p
        if not p.exists():
            return None
        m = json.loads(p.read_text(encoding="utf-8"))
    cv = m.get("contract_version", "")
    try:
        major, minor = (int(x) for x in cv.rsplit("-v", 1)[1].split("."))
    except (IndexError, ValueError):
        raise ContractError(f"forefoot_measure.json: contract_version {cv!r} is not 'foot-input-v<major>.<minor>'") from None
    if major != CONTRACT_MAJOR or minor < 2:
        raise ContractError(f"forefoot_measure.json: contract_version {cv!r} is not foot-input-v1.2 or a newer v1 minor")
    warnings, blocks, off = [], [], set()
    if minor > CONTRACT_KNOWN_MINOR:
        warnings.append(f"contract_version {cv!r} is newer than foot-input-v1.{CONTRACT_KNOWN_MINOR}: unknown fields are ignored")
    spec = m.get("forefoot_spec_version")
    if spec != SPEC_VERSION:
        raise ContractError(f"forefoot_measure.json: forefoot_spec_version {spec!r} is not {SPEC_VERSION!r}")
    fo = str(m.get("footedness", "")).lower()
    if fo not in ("left", "right"):
        raise ContractError("forefoot_measure.json: footedness must be 'left' or 'right'")
    if footedness is not None and not str(footedness).lower().startswith(fo[0]):
        raise ContractError(f"forefoot_measure.json: footedness {fo!r} differs from the foot input's {footedness!r}")
    src_frame = m.get("frame")
    if src_frame not in ("world", "canonical"):
        raise ContractError("forefoot_measure.json: frame must be 'world' or 'canonical'")
    if src_frame == "world":
        if frame is None:
            raise ContractError("forefoot_measure.json is in the world frame but the foot input has no world → canonical frame (FootInput.frame is None)")
        if frame.mirrored != (fo == "right"):
            raise ContractError(f"forefoot_measure.json: footedness {fo!r} does not match the foot input's frame (mirrored = {frame.mirrored})")
        to_c = frame.apply
    else:
        if mode == "print":
            blocks.append("a canonical-frame forefoot file is for synthetic feet; the print path needs the world frame")
        to_c = lambda P: np.asarray(P, float)  # noqa: E731

    items = {}
    for name in ("HV", "HV_m", "V5"):
        items[name] = _item(m.get(name), name, warnings)
    tt = m.get("toe_type") or {}
    cls = tt.get("class", "unknown")
    if cls not in TOE_CLASSES:
        raise ContractError(f"forefoot_measure.json: toe_type.class {cls!r} is not one of {TOE_CLASSES}")
    items["d12"] = _item(tt.get("d12"), "d12", warnings)

    qc = m.get("qc") or {}
    flags = tuple(qc.get("flags") or ())
    _dispose(flags, mode, off, warnings, blocks)
    for name, it in items.items():
        if it is not None and it.flags:
            _dispose(it.flags, mode, off, warnings, blocks, item=name)

    o = m.get("outline")
    xy = w = sg = None
    z_ref = float(o["z_ref"]) if o and "z_ref" in o else float("nan")
    if o is not None and o.get("points_world") is not None:
        P = np.asarray(o["points_world"], float)
        if P.ndim != 2 or P.shape[1] != 2 or not np.isfinite(P).all():
            raise ContractError("forefoot_measure.json: outline.points_world must be a finite (N, 2) array")
        if not np.isfinite(z_ref):
            raise ContractError("forefoot_measure.json: outline.z_ref is required")
        xy = to_c(np.c_[P, np.full(len(P), z_ref)])[:, :2]
        if len(xy) < OUTLINE_MIN_POINTS:
            warnings.append(f"outline has only {len(xy)} points (< {OUTLINE_MIN_POINTS}): not used")
            off.add("outline")
        else:
            if xy[0, 1] >= xy[-1, 1]:
                raise ContractError("forefoot_measure.json: the outline must run medial → toe → lateral (in the canonical left-foot frame the first point must have the smaller y)")
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            if not 0.5 <= float(np.median(seg)) <= 2.0:
                warnings.append(f"outline point spacing {np.median(seg):.2f} mm (expected 1 mm)")
            u = xy[:, 0] / FL
            if not (0.45 <= min(u[0], u[-1]) and max(u[0], u[-1]) <= 0.70):
                warnings.append(f"outline starts at u = {u[0]:.2f} / ends at u = {u[-1]:.2f} (expected 0.55)")
            if u.max() > 1.10:
                warnings.append(f"outline reaches u = {u.max():.2f}: the foot length of the mesh and of the photo differ by more than 10 %")
            std = o.get("std") or {}
            try:
                s_med, s_toe, s_lat = (float(std[k]) for k in ("medial", "toe", "lateral"))
            except (KeyError, TypeError, ValueError):
                raise ContractError("forefoot_measure.json: outline.std needs medial / toe / lateral") from None
            if min(s_med, s_toe, s_lat) <= 0:
                raise ContractError("forefoot_measure.json: outline.std must be positive")
            toe_idx = np.flatnonzero(u >= U_TOE)
            sg = np.full(len(xy), s_med)
            if len(toe_idx):
                sg[toe_idx[0] : toe_idx[-1] + 1] = s_toe
                sg[toe_idx[-1] + 1 :] = s_lat
            else:
                warnings.append(f"no outline point beyond u = {U_TOE}: the toe σ is not used")
                sg[len(xy) // 2 :] = s_lat
            w = np.ones(len(xy))
            ranges = ((o.get("segments") or {}).get("unvalidated")) or []
            for i0, i1 in ranges:
                w[max(int(i0), 0) : int(i1) + 1] = 0.0
            if "outline_unvalidated_segment" in flags and not ranges:
                w[(u >= U_UNVALIDATED[0]) & (u <= U_UNVALIDATED[1])] = 0.0
    elif "all" not in off:
        warnings.append("no outline in the file: only the summaries are available")
        off.add("outline")

    axis = m.get("axis_b4")
    axis_c = None
    if axis:
        o3 = np.asarray(axis["origin"], float)
        d3 = np.asarray(axis["direction"], float)
        pc = to_c(np.vstack([o3, o3 + d3]))
        axis_c = {"origin": pc[0], "direction": pc[1] - pc[0], "FL_b4": float(axis["FL_b4"]) if "FL_b4" in axis else None}

    fi = ForefootInput(
        spec_version=spec, footedness=fo, frame_source=src_frame, items=items, toe_class=cls, toe_p=dict(tt.get("p") or {}), z_ref=z_ref,
        outline_xy=xy, outline_weight=w, outline_sigma=sg, axis_b4=axis_c, camera_top=m.get("camera_top"), flags=flags, off=frozenset(off), warnings=warnings, blocks=blocks,
    )
    if fi.blocked and on_block == "raise":
        raise ForefootBlocked(blocks, None)
    return fi


def from_foot_input(foot_input, src, mode: str = "development", on_block: str = "raise") -> ForefootInput | None:
    """``load_forefoot_input`` for a loaded ``contract.FootInput`` (its frame, footedness and the foot length of the mesh measurement)."""
    return load_forefoot_input(src, foot_input.frame, float(foot_input.measure["FL"]), foot_input.footedness, mode, on_block)
