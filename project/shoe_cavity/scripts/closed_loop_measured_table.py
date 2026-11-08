#!/usr/bin/env python3
"""Propagation table for real persons from the measured reconstruction errors of the development feet (decision thread 2026-10-26).

    python scripts/closed_loop_measured_table.py --prop propagation_systematic.json --errors ERRORS.json --out propagation_measured.json [--k K] [--k-sensitivity 0.14 0.9]

``ERRORS.json``: {"names": ["FL", ...], "feet": {"P01L": [e_FL, ...], "P01R": [...], "P02L": [...], ...}}, the error (reconstruction − scan, mm) of every development foot, or of every
selected photo group of a foot (keys such as "P01L2", "P01L4", "P01R3", "P01R4": one row per group, two groups per foot in the plan); the first three characters of a key name the person, the
first four the foot. Every quantity of the file is a measured one: its bias is the mean over the persons of their mean error, its person offset the spread of those means, and it is
used for k. The file stays on the machine that has it; only the aggregates printed here and the table leave.

Writes ``--out`` (fluctuation × k, bias of the listed quantities = mean over persons of the person means, plus the between-person spread of that bias in the variance: ``measured_bias_table``;
σ_offset = sd of the person means × √(1 + 1/n persons), σ² = (k·σ_prop)² + σ_offset², the rule of the girth calibration; the girths BG and IG_GB, which part 1 hands over as Ĝ′ with their own bias
and σ, are cleared to bias 0 and σ 2.07 / 3.66) and, for every ``--k-sensitivity`` value, the same table with that k (``<out stem>_k<value>.json``). k is the one of the spread of the two feet
of a person (default; ``--k`` sets it). Prints the coefficient from all feet, from the left/right spread within a person, and per person with the cross prediction (k of one person against the
spread of the other). The same table is the error world of ``closed_loop_sim.py --world measured``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.closed_loop import GIRTH_SD_DECISION, measured_bias_table  # noqa: E402


def rms_ratio(obs, sd_prop):
    return float(np.sqrt(np.mean((np.asarray(obs, float) / np.asarray(sd_prop, float)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prop", required=True, help="propagation table with the systematic bias (uncalibrated fluctuation)")
    ap.add_argument("--errors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=float, default=None, help="amplitude coefficient; default: from the left/right spread within the persons")
    ap.add_argument("--k-sensitivity", type=float, nargs="*", default=[])
    a = ap.parse_args()
    prop = json.loads(Path(a.prop).read_text(encoding="utf-8"))
    err = json.loads(Path(a.errors).read_text(encoding="utf-8"))
    names = list(err["names"])
    feet = {f: np.asarray(v, float) for f, v in err["feet"].items()}
    persons = sorted({f[:3] for f in feet})
    sd_prop = np.array([prop["sd"][list(prop["names"]).index(n)] for n in names])

    by_person = {p: np.vstack([v for f, v in feet.items() if f[:3] == p]) for p in persons}
    pm = np.vstack([by_person[p].mean(axis=0) for p in persons])  # person means
    bias = pm.mean(axis=0)
    sd_between = pm.std(axis=0, ddof=1)
    sd_all = np.vstack(list(feet.values())).std(axis=0, ddof=1)
    within = {p: by_person[p].std(axis=0, ddof=1) for p in persons}
    df = {p: len(by_person[p]) - 1 for p in persons}
    sd_within = np.sqrt(sum(df[p] * within[p] ** 2 for p in persons) / sum(df.values()))

    print(f"persons {persons}, rows {len(feet)} ({len({f[:4] for f in feet})} feet); quantities {names}")
    print("bias (mean of person means):", np.round(bias, 2).tolist())
    print("between-person spread of the bias (sample sd of the person means):", np.round(sd_between, 2).tolist())
    print("propagated sd (amplitude 1):", np.round(sd_prop, 2).tolist())
    print(f"k from all rows {rms_ratio(sd_all, sd_prop):.3f}; from the spread within persons (all rows of a person, the k used) {rms_ratio(sd_within, sd_prop):.3f}")
    foots = sorted({f[:4] for f in feet})
    if len(foots) < len(feet):  # more than one row per foot: the two parts of the spread within a person, for the record
        fm = {t: np.vstack([v for f, v in feet.items() if f[:4] == t]) for t in foots}
        rep = [(len(m) - 1, m.var(axis=0, ddof=1)) for m in fm.values() if len(m) > 1]
        if rep:
            sd_rep = np.sqrt(sum(d * v for d, v in rep) / sum(d for d, _ in rep))
            print(f"  repeat spread within a foot (groups of one foot, pooled over {sum(d for d, _ in rep)} degrees of freedom): k {rms_ratio(sd_rep, sd_prop):.3f}")
        lr = {p: np.vstack([fm[t].mean(axis=0) for t in foots if t[:3] == p]) for p in persons}
        lr = {p: v for p, v in lr.items() if len(v) > 1}
        if lr:
            sd_lr = np.sqrt(sum((len(v) - 1) * v.var(axis=0, ddof=1) for v in lr.values()) / sum(len(v) - 1 for v in lr.values()))
            print(f"  spread of the foot means within a person (left/right, groups averaged): k {rms_ratio(sd_lr, sd_prop):.3f}")
    k_p = {p: rms_ratio(within[p], sd_prop) for p in persons}
    print("k per person (spread within the person):", {p: round(v, 3) for p, v in k_p.items()})
    for p in persons:
        for q in persons:
            if q != p:
                pred = k_p[p] * sd_prop
                print(f"  k of {p} against the spread of {q}: observed ÷ predicted spread (rms over the quantities) {rms_ratio(within[q], pred):.2f}; per quantity {np.round(within[q] / pred, 2).tolist()}")

    ok = [i for i, n in enumerate(names) if n not in GIRTH_SD_DECISION]
    print(f"k from the spread within persons without the mesh girths: {rms_ratio(sd_within[ok], sd_prop[ok]):.3f}")
    k_main = a.k if a.k is not None else rms_ratio(sd_within, sd_prop)
    sd_offset = sd_between * float(np.sqrt(1.0 + 1.0 / len(persons)))
    print(f"σ_offset = sd of the person means × √(1 + 1/{len(persons)}):", np.round(sd_offset, 2).tolist(), f"; k used {k_main:.3f}")
    ngirth = {n: q for n, q in GIRTH_SD_DECISION.items() if n in prop["names"]}  # BG and IG_GB come from part 1 as Ĝ′ whether or not the error file lists the mesh girths
    bias_d, sd_d = {n: v for n, v in zip(names, bias.tolist()) if n not in ngirth}, {n: v for n, v in zip(names, sd_offset.tolist()) if n not in ngirth}
    out = Path(a.out)
    for k, path in [(k_main, out)] + [(k, out.with_name(f"{out.stem}_k{k:g}{out.suffix}")) for k in a.k_sensitivity]:
        t = measured_bias_table(prop, bias_d, sd_d, k, girth_sd=ngirth)
        t["note"] = (f"for real persons: fluctuation × k = {k:g} (sd_scale); bias of {', '.join(bias_d)} = mean over {len(persons)} development persons of their measured error (reconstruction − scan), "
                     f"the other quantities ({', '.join(n for n in prop['names'] if n not in bias_d and n not in ngirth)}) keep the propagated systematic bias, no measurement; the between-person spread of the measured bias (sd of the person means × sqrt(1 + 1/n), sd_offset) is added to the variance "
                     "of the same quantity; BG and IG_GB (part-1 estimates Ĝ′) cleared: bias 0, the sigma of the calibrated estimates. k comes from the same feet as the zone error file: not an independent test.")
        path.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {path}  (sd of the measured quantities at amplitude 1: {dict(zip(names, np.round([t['sd'][t['names'].index(n)] for n in names], 2).tolist()))})")


if __name__ == "__main__":
    main()
