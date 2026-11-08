"""closed_loop_summary.py: the per-set tables on synthetic records (the script is loaded from scripts/)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from shoe_cavity.closed_loop import GROUPS
from shoe_cavity.fit_risk import DESIGNED_ZONES, RISK_ZONES

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FEET = {"foot3d": ["0035", "0036", "0037"], "uq": ["uq001", "uq002", "uq003", "uq004"], "ningbo": ["nb01", "nb02", "nb03"]}


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("closed_loop_summary_under_test", SCRIPTS / "closed_loop_summary.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_records(rng, with_set=True):
    recs = []
    for s, names in FEET.items():
        for f in names:
            for k in range(3):
                for m in (0.0, 1.0):
                    groups = {}
                    for g in GROUPS:
                        p = 0.3 + (0.2 if g == "B" else 0.0) * (-1 if s == "ningbo" else 1)  # B worse than C in two sets, better in one
                        fl = {}
                        for side in ("tight", "loose"):
                            for z in RISK_ZONES:
                                fl[f"{z}:{side}"] = int(rng.random() < p / 2)
                            fl[f"designed:{side}"] = int(any(fl[f"{z}:{side}"] for z in DESIGNED_ZONES))
                            fl[f"all:{side}"] = int(any(fl[f"{z}:{side}"] for z in RISK_ZONES))
                        for z in list(RISK_ZONES) + ["designed", "all"]:
                            fl[f"{z}:any"] = int(fl[f"{z}:tight"] or fl[f"{z}:loose"])
                        groups[g] = {"flags": fl, "pred": {}, "info": {}}
                    r = {"foot": f, "draw": k, "mult": m, "groups": groups}
                    if with_set:
                        r["set"] = s
                    recs.append(r)
    return recs


def test_by_set_has_a_table_per_set_and_a_total(S):
    recs = make_records(np.random.default_rng(1))
    bs = S.by_set(recs, [0.0, 1.0], 50, 0)
    assert list(bs) == ["foot3d", "uq", "ningbo", "total"]
    assert [bs[s]["n_feet"] for s in bs] == [3, 4, 3, 10]
    pf = S.per_foot(recs, "C", "designed:any", 1.0)  # the total pools the feet, one vote each
    assert len(pf) == 10 and abs(bs["total"]["rates"]["1|C|designed:any"]["rate"] - np.mean(list(pf.values()))) < 1e-12
    uq = [v for f, v in pf.items() if f.startswith("uq")]
    assert abs(bs["uq"]["rates"]["1|C|designed:any"]["rate"] - np.mean(uq)) < 1e-12
    assert bs["uq"]["paired"]["1|C-B|designed:any"]["n_feet"] == 4 and bs["total"]["paired"]["1|C-B|all:any"]["n_feet"] == 10
    md = "\n".join(S.by_set_markdown(bs, [0.0, 1.0]))
    for name in ("Foot3D Multiview（3 只脚）", "UQ（4 只脚）", "宁波（3 只脚）", "合计（10 只脚）", "C 对 B 的频率之差"):
        assert name in md
    json.dumps(bs, default=float)


def test_records_without_set_field_use_the_foot_name(S):
    recs = make_records(np.random.default_rng(1), with_set=False)
    assert [r["foot"] for r in recs[:1]] == ["0035"]
    bs = S.by_set(recs, [1.0], 20, 0)
    assert [bs[s]["n_feet"] for s in bs] == [3, 4, 3, 10]
    assert S.record_set({"foot": "0040", "set": "uq"}) == "uq"  # an explicit field wins


def test_one_set_only_has_no_by_set_section(S):
    recs = [r for r in make_records(np.random.default_rng(1)) if r["set"] == "foot3d"]
    bs = S.by_set(recs, [1.0], 20, 0)
    assert list(bs) == ["foot3d", "total"]
