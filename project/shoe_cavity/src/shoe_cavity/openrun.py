"""Open Run (EU 42) running-shoe last: download, verification, de-featuring, last frame.

Source: "Open Run" by "Open Footwear" (https://www.openfootwear.com/openrun.html), licence
CC BY-SA 4.0 — attribution is required in figures; a derived last that is published must be
shared under the same licence. The STL is *not* stored in the code repository (``data/`` is
git-ignored); ``fetch_openrun`` downloads it and checks the SHA-256 values below.

Facts established from the file (checked by ``tests/test_openrun.py`` when the file is present):

* binary STL, mm, 116 744 triangles, watertight, one shell, 279.9 mm long along the native Y axis;
* the toe is at −Y (native), the heel-back at +Y, native +X is the **lateral** side, so the
  last is a **left-foot** last (see ``LAST_IS_LEFT_FOOT`` evidence below);
* three tooling features that are irrelevant for foot fit and are removed ("de-featuring"):
  a blind pin hole in the leg (r ≈ 5.2 mm, from the flat top z≈107 down to z≈66) and two small
  dimples in the sole (under the ball and under the heel, r ≈ 2.5 mm, 3–4 mm deep).

Evidence for the left-foot orientation: the widest point on the +X side lies at 68 % of the
length from the heel (≈ fifth metatarsal head, anatomical 0.62–0.68) and the widest point on
the −X side at 76 % (first metatarsal head, anatomical 0.70–0.75); the medial widest point is
the one closer to the toe, so −X is medial. With x forward (−Y native) and z up, +y (left of
travel) is then lateral, i.e. a left foot.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import _chain
from .meshio import is_watertight, read_stl

OPENRUN_ZIP_URL = "https://www.openfootwear.com/files/OpenRun_ver1_size42.zip"
OPENRUN_ZIP_SHA256 = "513754b4d4513615cfc8891723ea37066674cd3ebb8c20d2eed6cf507de88337"
OPENRUN_LAST_NAME = "OpenRun_42_LAST.stl"
OPENRUN_LAST_SHA256 = "3b9451c316cff378b8ba77945eebaca8b10216751df22e8327a8e8d0c0d63645"
OPENRUN_ATTRIBUTION = '"Open Run" by "Open Footwear" (openfootwear.com), CC BY-SA 4.0'
LAST_IS_LEFT_FOOT = True

# Tooling features of OpenRun_42_LAST.stl, in *native* STL coordinates (mm). Each entry removes
# every face whose centroid lies within ``radius`` of the axis line p0→p1 and inside [zmin, zmax],
# then closes the rim with a fan cap.
OPENRUN_FEATURES = (
    dict(  # blind pin hole in the leg ("chimney"): r ≈ 5.2 mm, z ≈ 66 … 107 mm, axis ≈ vertical
        name="leg_pin_hole",
        p0=(6.3, 67.4, 60.0),
        p1=(6.3, 67.4, 100.0),
        radius=6.6,
        zmin=62.0,
        zmax=200.0,
    ),
    dict(  # dimple in the sole under the ball: r ≈ 2.7 mm, 3–4 mm deep
        name="ball_dimple",
        p0=(-1.55, -98.5, 0.0),
        p1=(-1.55, -98.5, 20.0),
        radius=3.8,
        zmin=0.0,
        zmax=12.0,
    ),
    dict(  # dimple in the sole under the heel: r ≈ 2.4 mm, 3 mm deep
        name="heel_dimple",
        p0=(5.7, 72.0, 0.0),
        p1=(5.7, 72.0, 30.0),
        radius=4.0,
        zmin=0.0,
        zmax=23.0,
    ),
)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_openrun(dest_dir, url: str = OPENRUN_ZIP_URL) -> Path:
    """Download and unpack the Open Run EU 42 archive; return the path of the last STL.

    Verifies the archive hash. Re-uses an existing, verified STL.
    """
    import zipfile

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    stl = dest / OPENRUN_LAST_NAME
    if stl.exists() and sha256_file(stl) == OPENRUN_LAST_SHA256:
        return stl
    zpath = dest / "OpenRun_ver1_size42.zip"
    if not zpath.exists() or sha256_file(zpath) != OPENRUN_ZIP_SHA256:
        urllib.request.urlretrieve(url, zpath)  # noqa: S310 (fixed https URL)
    if sha256_file(zpath) != OPENRUN_ZIP_SHA256:
        raise RuntimeError("OpenRun archive hash mismatch — refusing to use it")
    with zipfile.ZipFile(zpath) as z:
        for name in (OPENRUN_LAST_NAME, "LICENSE.txt", "README.txt"):
            with z.open(name) as src, open(dest / name, "wb") as out:
                out.write(src.read())
    if sha256_file(stl) != OPENRUN_LAST_SHA256:
        raise RuntimeError("OpenRun STL hash mismatch")
    return stl


def default_openrun_path() -> Path | None:
    """Locate the STL: $OPENRUN_STL, ``<package>/data/openrun`` or ``datasets/OpenRun/size42``."""
    env = os.environ.get("OPENRUN_STL")
    cands = [Path(env)] if env else []
    here = Path(__file__).resolve()
    pkg_root = here.parents[2]  # project/shoe_cavity
    cands += [
        pkg_root / "data" / "openrun" / OPENRUN_LAST_NAME,
        pkg_root.parents[1] / "datasets" / "OpenRun" / "size42" / OPENRUN_LAST_NAME,
    ]
    for c in cands:
        if c.exists():
            return c
    return None


# --------------------------------------------------------------------------------------
# de-featuring
# --------------------------------------------------------------------------------------


def _remove_and_cap(V, F, p0, p1, radius, zmin, zmax):
    """Delete faces whose centroid is inside the cylinder (axis p0→p1, ``radius``, z-range) and
    close each resulting rim loop with a fan to its centroid (rims here are nearly planar)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    cen = V[F].mean(axis=1)
    rel = cen - p0
    perp = rel - np.outer(rel @ d, d)
    inside = (np.linalg.norm(perp, axis=1) < radius) & (cen[:, 2] >= zmin) & (cen[:, 2] <= zmax)
    if not inside.any():
        return V, F
    Fk = F[~inside]
    # directed boundary edges of the kept mesh (edge a->b whose reverse b->a is absent)
    e = np.concatenate([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]])
    key = e[:, 0].astype(np.int64) * len(V) + e[:, 1]
    rkey = e[:, 1].astype(np.int64) * len(V) + e[:, 0]
    bnd = e[~np.isin(key, rkey)]
    nxt = {int(a): int(b) for a, b in bnd}
    Vn, caps = V, []
    for ids, closed in _chain(bnd):
        if not closed or len(ids) < 3:
            continue
        c = V[ids].mean(axis=0)
        rr = c - p0
        if np.linalg.norm(rr - (rr @ d) * d) > radius + 3.0:  # a rim that is not ours
            continue
        centre_idx = len(Vn)
        Vn = np.vstack([Vn, c])
        for a in ids:  # kept face has a->b, so the cap uses b->a
            caps.append([nxt[int(a)], int(a), centre_idx])
    if not caps:
        return V, F
    return Vn, np.vstack([Fk, np.asarray(caps, np.int64)])


def defeature_openrun(V: np.ndarray, F: np.ndarray, features=OPENRUN_FEATURES):
    """Remove the tooling pin hole and sole dimple (native STL coordinates)."""
    for f in features:
        V, F = _remove_and_cap(V, F, f["p0"], f["p1"], f["radius"], f["zmin"], f["zmax"])
    # drop unreferenced vertices
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


# --------------------------------------------------------------------------------------
# last frame
# --------------------------------------------------------------------------------------


@dataclass
class LastFrame:
    """Rigid map  native STL → last frame:  p_last = R @ (p_native − origin).

    Last frame: x forward from the heel-back (x = 0) to the toe (x = L), y to the left of the
    direction of travel (= lateral side for the left-foot Open Run last), z up; the x axis is the
    heel-back → toe-apex line projected on the horizontal plane.
    """

    R: np.ndarray
    origin: np.ndarray
    alpha_deg: float
    length: float

    def apply(self, V: np.ndarray) -> np.ndarray:
        return (V - self.origin) @ self.R.T

    def invert(self, W: np.ndarray) -> np.ndarray:
        return W @ self.R + self.origin


def native_to_last_frame(V_native: np.ndarray) -> tuple[np.ndarray, LastFrame]:
    """Map the native Open Run STL (toe at −Y, +X lateral) to the last frame (see ``LastFrame``)."""
    # step 1: x = −Y_native (forward), y = X_native (left), z = Z  (proper rotation)
    R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    W0 = V_native @ R0.T
    i_heel, i_toe = W0[:, 0].argmin(), W0[:, 0].argmax()  # extreme points along native −Y
    heel, toe = W0[i_heel], W0[i_toe]
    alpha = float(np.arctan2(toe[1] - heel[1], toe[0] - heel[0]))
    c, s = np.cos(-alpha), np.sin(-alpha)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ R0
    W = V_native @ R.T
    # x = 0 at the rearmost point, y = 0 on the heel–toe axis, z = 0 at the lowest point
    shift = np.array([W[:, 0].min(), (R @ V_native[i_heel])[1], W[:, 2].min()])
    origin_native = R.T @ shift  # p_last = R (p − origin) = R p − shift
    W = W - shift
    return W, LastFrame(R=R, origin=origin_native, alpha_deg=float(np.degrees(alpha)), length=float(W[:, 0].max()))


def load_openrun_last(path=None, defeature: bool = True, verify: bool = True):
    """Load the Open Run STL → (V_last_frame, F, LastFrame). ``path=None`` searches the usual places."""
    if path is None:
        path = default_openrun_path()
        if path is None:
            raise FileNotFoundError(
                "Open Run STL not found. Run `python scripts/fetch_openrun.py` (downloads and verifies it) "
                "or set OPENRUN_STL."
            )
    if verify and sha256_file(path) != OPENRUN_LAST_SHA256:
        raise RuntimeError(f"{path}: SHA-256 differs from the verified Open Run EU42 last")
    V, F = read_stl(path)
    if defeature:
        V, F = defeature_openrun(V, F)
    W, frame = native_to_last_frame(V)
    return W, F, frame


def check_last_mesh(V: np.ndarray, F: np.ndarray) -> dict:
    return {"watertight": is_watertight(F), "n_vertices": len(V), "n_faces": len(F)}
