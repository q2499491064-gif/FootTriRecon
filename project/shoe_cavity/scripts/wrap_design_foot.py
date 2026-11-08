#!/usr/bin/env python3
"""Design the wrap cavity of one foot mesh (mm, any world frame, sole on the floor; a left foot, or a right foot mirrored by the
caller) and write the lattice.

    python scripts/wrap_design_foot.py MESH.obj OUT.npz [--foot left] [--set key=value ...]

The size comes from the scalar chance-constrained logic of ``chance.py`` (Gaussian tier: the toe allowance is a chance constraint on
the discrete last length), the cavity from ``wrap_design.design_wrap`` on the graded last of that size. ``OUT.npz`` holds the
lattice (``P``, ``tau``, ``length``) in the last frame, the placement of the foot in it and the room at the design samples.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import demo_milestone3 as D  # noqa: E402
from shoe_cavity.cavity import CavityCase  # noqa: E402
from shoe_cavity.chance import ChanceConfig, Posterior  # noqa: E402
from shoe_cavity.contract import dev_foot_input  # noqa: E402
from shoe_cavity.meshio import read_obj  # noqa: E402
from shoe_cavity.printable.lattice_shoe import UpperParams  # noqa: E402
from shoe_cavity.config import ShoeConfig  # noqa: E402
from shoe_cavity.wrap import Projector, sample_foot, seat_range, wrap_metrics  # noqa: E402
from shoe_cavity.wrap_design import WrapSpec, best_placement, covered_mask, design_wrap  # noqa: E402

SPEC_KEYS = set(WrapSpec.__dataclass_fields__)
DESIGN_KEYS = {"n_rounds", "r_max", "step", "lam_d", "lam_r", "lam_r0", "lock_bottom", "lock_margin", "use_ffd"}


HEEL_EXTRA_MM = 2.0  # the constant of the heel cup guard B, chosen before the comparison (heel_guard_20261023); the label of the wall there is HEEL_LABEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--foot", default="left", choices=("left",))
    ap.add_argument("--scale", type=float, default=1.0, help="factor that turns the mesh coordinates into mm (1000 for a metre mesh)")
    ap.add_argument("--sex", choices=("unknown", "male", "female"), default="unknown", help="GB/T 3293-2017 table 6 running-shoe last: male / female take its 後容差 (6.5 / 4.5 mm) and allowance targets through ShoeConfig.for_sex; unknown keeps the project default 5.5 mm (mean of the two; the learning thread traced the 5.5 to the T/CIDADS draft)")
    ap.add_argument("--heel-clearance", type=float, default=None, help="後容差 (mm) overriding the sex default")
    ap.add_argument("--dx-tol", type=float, default=1.5, help="how far (mm) the placement search may move the foot from the nominal seat along the last")
    ap.add_argument("--heel-extra", type=float, default=HEEL_EXTRA_MM, help="σ (mm) added in quadrature to the foot samples of the heel cup (x/FL < 0.20, below 25 mm): the heel of the reconstructed foot is not to be trusted (decision thread 2026-10-23); 0 = off, --set sigma_heel_extra=.. overrides")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    kv = dict(s.split("=", 1) for s in a.set)
    cast = lambda v: v.lower() == "true" if v.lower() in ("true", "false") else (float(v) if "." in v or "e" in v else int(v))  # noqa: E731
    spec = WrapSpec(**{"sigma_heel_extra": a.heel_extra, **{k: cast(v) for k, v in kv.items() if k in SPEC_KEYS}})
    dkw = {k: cast(v) for k, v in kv.items() if k in DESIGN_KEYS}
    V, F = read_obj(a.mesh)
    fi = dev_foot_input(V * a.scale, F, a.foot)
    cfg = D.make_config({"ground": "contact"})
    if a.sex != "unknown":
        cfg.bands = ShoeConfig.for_sex(a.sex).bands
        cfg.sex = a.sex
    if a.heel_clearance is not None:
        cfg.bands.heel_clearance = a.heel_clearance
    from shoe_cavity.base_last import load_base_last

    # GB seating: the pternion lies heel_clearance behind the bottom endpoint, which lies heel_point_x in front of the lattice origin
    dx_lo, dx_hi = seat_range(cfg.bands, a.dx_tol)
    spec = dataclasses.replace(spec, dx_min=dx_lo, dx_max=dx_hi)
    heel_label = f"后跟区加余量（σ +{spec.sigma_heel_extra:g} mm），待 v3-H1" if spec.sigma_heel_extra else "后跟区无保护"
    print(f"后跟杯：{heel_label}")
    print(f"後容差 {cfg.bands.heel_clearance:.1f} mm（{a.sex}），底后端点在原点前 {cfg.bands.heel_point_x:.2f} mm → 脚后跟名义 dx = {-cfg.bands.frame_offset:.2f}，摆位 dx ∈ [{dx_lo:.2f}, {dx_hi:.2f}]")
    ch = ChanceConfig(n_design_dim=cfg.ffd.n_var)
    post = Posterior.from_uncertainty(fi.uncertainty, fi.measured())
    case = CavityCase(fi.targets(), post, load_base_last("gb"), cfg, ch)
    size = case.size_for("gauss")
    prep = case.prepared(size.n_size)
    S = sample_foot(fi.V, fi.F, float(fi.targets().FL))
    up = UpperParams()
    cover = covered_mask(prep.grade.lattice, up)
    wd = design_wrap(prep.grade.lattice, prep.ffd, S, fi.V, spec, cover, upper=up, verbose=True, **dkw)
    pr = Projector(wd.lattice)
    pl = best_placement(S, fi.V, wd.lattice, mask_fn=lambda X, S_: cover(X, S_), proj=pr, dx_range=(spec.dx_min, spec.dx_max))
    X = pl.apply(S.X)
    c = pr.query(X)[0]
    m = cover(X, S)
    mm = wrap_metrics(c[m], S.subset(m), spec.target(S)[m])["all"]
    print("toe room (last length − foot length − dx): %.1f mm" % (wd.lattice.length - float(fi.targets().FL) + pl.heel_clearance))
    print("room statistics:", {k: round(v, 3) for k, v in mm.items() if isinstance(v, float)})
    np.savez_compressed(a.out, P=wd.lattice.P, tau=wd.lattice.tau, length=wd.lattice.length, placement=np.array([-pl.heel_clearance, pl.dy, pl.yaw]), dx_range=np.array([spec.dx_min, spec.dx_max]), heel_clearance_gb=cfg.bands.heel_clearance, heel_point_x=cfg.bands.heel_point_x, n_size=size.n_size, sigma_heel_extra=spec.sigma_heel_extra, heel_label=heel_label)
    print("written", a.out)


if __name__ == "__main__":
    main()
