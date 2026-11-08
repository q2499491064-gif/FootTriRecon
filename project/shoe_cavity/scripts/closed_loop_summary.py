#!/usr/bin/env python3
"""Tables, calibration check and application tolerances τ of a closed-loop run.

    python scripts/closed_loop_summary.py DIR [--n-boot 2000] [--seed 0]

Reads ``DIR/records.jsonl``, ``DIR/config.json`` (``closed_loop_sim.py``) and writes ``summary.json``, ``summary.md`` and ``figs/`` next to them.

* **risk table**: for every amplitude, group (A, A_best, A_recon, B, C, D) and zone the frequency of the pressing event, the loose event and of any misfit (``fit_risk``) over the random draws,
  first averaged per foot, then over feet; intervals resample the feet (the statistical unit), paired where two groups are compared.
* **calibration**: the pre-print probability of each zone event (computed from the reconstruction under the compensated posterior) against the realised 0/1 event in the same draw:
  Brier score (and against the constant-rate forecast), grouped calibration table; pooled over feet and draws, intervals over feet.
* **by set**: the risk table (pressing or loose, per zone and whole foot) and the paired C − B difference for every foot set present (Foot3D, UQ, Ningbo; ``shoe_cavity.foot_sets``) and for all feet together.
* **τ**: per zone, the largest error (counted from 0) at which the risk of C is not higher than that of the standard-size cavity A (allowed worsening 0), with the special cases of
  ``fit_risk.tau_rule``; the unit is mm of zone error (multiplier × the zone's RMS error at multiplier 1).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from shoe_cavity.closed_loop import GROUP_NOTES, GROUPS  # noqa: E402
from shoe_cavity.fit_risk import DESIGNED_ZONES, QUANTITY_NAMES_ZH, RISK_ZONES, ZONE_NAMES_ZH, calibration_summary, cluster_ci, tau_rule  # noqa: E402
from shoe_cavity.foot_sets import SETS, set_of  # noqa: E402
from shoe_cavity.zone_error import ZoneErrorSpec  # noqa: E402

SIDES = ("tight", "loose", "any")
# zone error that sets the unit of τ of each risk zone (mean square of the colour-map zones it is made of)
TAU_UNIT = {"toes": ("toe",), "forefoot": ("forefoot",), "waist_instep": ("waist_medial", "waist_lateral", "dorsum"), "heel": ("heel",), "first_mth": ("mth1",)}


def load(dirp: Path):
    recs = [json.loads(line) for line in (dirp / "records.jsonl").read_text().splitlines() if line.strip()]
    cfg = json.loads((dirp / "config.json").read_text())
    cfg["failed"] = [{"set": r.get("set"), "foot": r["foot"], "draw": r["draw"], "mult": r["mult"], "error": r["failed"]} for r in recs if "failed" in r]  # amplitudes whose simulated mesh could not be measured
    cfg["filled"] = [{"set": r.get("set"), "foot": r["foot"], "mult": r["mult"], "names": r["filled"]} for r in recs if r.get("filled")]
    recs = [r for r in recs if "failed" not in r]
    for r in recs:  # records of a run before the "designed" union existed: rebuild its flags from the zone flags
        for g in r["groups"].values():
            f = g["flags"]
            if "designed:any" not in f:
                for side in ("tight", "loose"):
                    f[f"designed:{side}"] = int(any(f.get(f"{z}:{side}", 0) for z in DESIGNED_ZONES))
                f["designed:any"] = int(f["designed:tight"] or f["designed:loose"])
    return recs, cfg


def per_foot(recs, group, key, mult):
    """foot → mean over draws of the 0/1 flag."""
    acc = defaultdict(list)
    for r in recs:
        if r["mult"] == mult and group in r["groups"] and key in r["groups"][group]["flags"]:
            acc[r["foot"]].append(r["groups"][group]["flags"][key])
    return {f: float(np.mean(v)) for f, v in acc.items()}


def rate_table(recs, mults, n_boot, seed, sides=SIDES):
    keys = [f"{z}:{s}" for z in RISK_ZONES for s in sides] + [f"{z}:{s}" for z in ("all", "designed") for s in sides]
    out = {}
    for m in mults:
        for g in GROUPS:
            for k in keys:
                pf = per_foot(recs, g, k, m)
                if pf:
                    mean, lo, hi = cluster_ci(np.array(list(pf.values())), n_boot, seed)
                    out[f"{m:g}|{g}|{k}"] = {"mult": m, "group": g, "key": k, "rate": mean, "lo": lo, "hi": hi, "n_feet": len(pf)}
    return out


WHOLE_FOOT_ZH = {"designed": "整脚，不含后跟区", "all": "整脚（任一区）"}
SET_ZH = {"foot3d": "Foot3D Multiview", "uq": "UQ", "ningbo": "宁波", "total": "合计"}


def record_set(r):
    return r.get("set") or set_of(r["foot"])


def by_set(recs, mults, n_boot, seed):
    """Per foot set present (and ``total`` = all feet): number of feet, the rates of the any-event table and the paired C − B differences."""
    sets = [s for s in SETS if any(record_set(r) == s for r in recs)]
    out = {}
    for s in sets + ["total"]:
        sub = recs if s == "total" else [r for r in recs if record_set(r) == s]
        paired = {}
        for m in mults:
            for z in list(RISK_ZONES) + ["all", "designed"]:
                d = paired_diff(sub, "C", "B", f"{z}:any", m, n_boot, seed)
                if d:
                    paired[f"{m:g}|C-B|{z}:any"] = d
        out[s] = {"n_feet": len({r["foot"] for r in sub}), "rates": rate_table(sub, mults, n_boot, seed, sides=("any",)), "paired": paired}
    return out


def paired_diff(recs, ga, gb, key, mult, n_boot, seed):
    """risk(ga) − risk(gb), paired per foot."""
    a, b = per_foot(recs, ga, key, mult), per_foot(recs, gb, key, mult)
    feet = sorted(set(a) & set(b))
    if not feet:
        return None
    mean, lo, hi = cluster_ci(np.array([a[f] - b[f] for f in feet]), n_boot, seed)
    return {"diff": mean, "lo": lo, "hi": hi, "n_feet": len(feet)}


def feasibility(recs, mults, groups=("B", "C", "D")):
    """Share of the designs (per foot over draws, then over feet) whose limits could not all hold: the size decision compromised (``status`` "compromise") or the optimiser relaxed a limit
    (``feasible`` False). Records of an older run without the ``feasible`` key are skipped."""
    out = {}
    for m in mults:
        for g in groups:
            acc = defaultdict(list)
            for r in recs:
                i = r["groups"].get(g, {}).get("info", {}) if r["mult"] == m else {}
                if "feasible" in i:
                    acc[r["foot"]].append((not i["feasible"], i.get("status") == "compromise", i.get("delta_loose", 0.0) > 1e-6 or i.get("delta_tight", 0.0) > 1e-6))
            if acc:
                col = lambda k: float(np.mean([np.mean([v[k] for v in vs]) for vs in acc.values()]))  # noqa: E731
                out[f"{m:g}|{g}"] = {"mult": m, "group": g, "infeasible": col(0), "size_compromise": col(1), "limit_relaxed": col(2), "n_feet": len(acc)}
    return out


def calibration(recs, group, mults, n_boot, seed, keys=None):
    keys = keys or [f"{z}:{s}" for z in RISK_ZONES for s in SIDES] + [f"all:{s}" for s in SIDES]
    p, y, foot = [], [], []
    for r in recs:
        if r["mult"] not in mults or group not in r["groups"]:
            continue
        g = r["groups"][group]
        for k in keys:
            if k in g["pred"] and k in g["flags"]:
                p.append(g["pred"][k])
                y.append(g["flags"][k])
                foot.append(r["foot"])
    p, y, foot = np.array(p), np.array(y), np.array(foot)
    res = calibration_summary(p, y)
    if len(p):
        feet = sorted(set(foot))
        sq = np.array([float(np.sum((p[foot == f] - y[foot == f]) ** 2)) for f in feet])  # per foot: squared errors and their number, so that a resample of the feet is a sum
        cnt = np.array([float(np.sum(foot == f)) for f in feet])
        idx = np.random.default_rng(seed).integers(0, len(feet), size=(n_boot, len(feet)))
        bs = sq[idx].sum(axis=1) / cnt[idx].sum(axis=1)
        res["brier_ci"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    return res


def tau_table(recs, mults, spec, n_boot, seed):
    out = {}
    ms = sorted(mults)
    if len(ms) < 2 or ms[0] != 0.0:  # τ is read off the curve from error 0: a run of one amplitude has none
        return out
    for z in RISK_ZONES:
        units = [u for u in TAU_UNIT[z] if u in spec.zones] or (["forefoot"] if z == "first_mth" else list(TAU_UNIT[z]))
        rms = float(np.sqrt(np.mean([spec.rms(u) ** 2 for u in units])))
        for side in ("any", "tight"):
            key = f"{z}:{side}"
            ds = [paired_diff(recs, "C", "A", key, m, n_boot, seed) for m in ms]
            if any(d is None for d in ds):
                continue
            t = tau_rule(ms, [d["diff"] for d in ds], [d["lo"] for d in ds], [d["hi"] for d in ds], rms)
            t["unit_rms_mm"] = rms
            t["diff_by_mult"] = {f"{m:g}": d for m, d in zip(ms, ds)}
            out[key] = t
    return out


# ------------------------------------------------------------------------------------ figures


def figures(recs, mults, rates, cal, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei"], "axes.unicode_minus": False})
    INK, MUTE, GRID = "#1f2933", "#5f6b7a", "#e3e6ea"
    STY = {"A": ("#6b7787", "-", "s", "A 标准号型"), "A_best": ("#9aa5b4", "--", "D", "A 最佳号型"), "B": ("#eb6834", "-", "^", "B 不补偿"), "C": ("#2a78d6", "-", "o", "C 补偿"), "D": ("#1baf7a", ":", "v", "D 扫描")}
    zones = list(RISK_ZONES) + ["designed"]
    fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.0), sharex=True)
    for ax, z in zip(axs.ravel(), zones):
        key = f"{z}:any"
        for g, (col, ls, mk, lab) in STY.items():
            pts = [(m, rates.get(f"{m:g}|{g}|{key}")) for m in mults]
            pts = [(m, r) for m, r in pts if r]
            if not pts:
                continue
            x = [m for m, _ in pts]
            y = [100 * r["rate"] for _, r in pts]
            ax.plot(x, y, color=col, ls=ls, marker=mk, ms=5, lw=2.0 if g == "C" else 1.5, label=lab)
            if g in ("B", "C"):
                ax.fill_between(x, [100 * r["lo"] for _, r in pts], [100 * r["hi"] for _, r in pts], color=col, alpha=0.12, lw=0)
        ax.set_title(ZONE_NAMES_ZH.get(z, "整脚（不含后跟区）"), loc="left", fontsize=11, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=MUTE, labelsize=9.5)
        ax.set_ylim(-3, 103)
    for ax in axs[1]:
        ax.set_xlabel("误差倍数（1 = 区误差的基准设定）", color=INK, fontsize=10)
    for ax in axs[:, 0]:
        ax.set_ylabel("不适配频率（%）", color=INK, fontsize=10)
    axs[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("各区不适配频率随重建误差的变化（压脚或过松，按脚汇总，带为 B、C 的 95 % 区间）", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "fig_zone_risk_vs_error.png", dpi=150)
    plt.close(fig)
    # calibration (group C, pooled)
    c = cal.get("C")
    if c and c.get("bins"):
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5)
        b = c["bins"]
        ax.plot([r["mean_pred"] for r in b], [r["freq"] for r in b], color="#2a78d6", marker="o", lw=1.8, label="C，等宽分组")
        for i, r in enumerate(b):
            low = r["mean_pred"] < 0.1  # the points crowd the corner: stagger their labels upwards
            ax.annotate(f"n={r['n']}", (r["mean_pred"], r["freq"]), textcoords="offset points", xytext=(6, 6 + 11 * (i % 3)) if low else (5, -11), fontsize=8, color=MUTE)
        for g, col, mk in (("C", "#0b3d91", "s"), ("B", "#eb6834", "^")):
            e = (cal.get(g) or {}).get("bins_eqfreq")
            if e:
                ax.plot([r["mean_pred"] for r in e], [r["freq"] for r in e], color=col, marker=mk, ms=5, lw=1.0, ls="--", label=f"{g}，10 组等频")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_xlabel("打印前预测概率", color=INK)
        ax.set_ylabel("同一次抽样中实际发生的频率", color=INK)
        ax.set_title(f"C 组的预测校准（Brier {c['brier']:.3f}，常数预测 {c['brier_constant_rate']:.3f}）", loc="left", fontsize=10.5, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_calibration_C.png", dpi=150)
        plt.close(fig)


# ------------------------------------------------------------------------------------ markdown


ZONE_FOOT_ZH = {"all": "整脚（任一区）", "designed": "整脚，不含后跟区（设计起作用的区：趾、前掌、腰窝/脚背、第一跖骨头区；后跟宽 v2 只报告）"}


def pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def ci(r):
    return f"{pct(r['rate'])} [{pct(r['lo'])}, {pct(r['hi'])}]"


def by_set_markdown(bs, mults) -> list:
    """One table per foot set and one for all feet together (pressing or loose, per zone and whole foot, at the base amplitude 1 or else the largest), then the C − B difference of the sets side by side."""
    m1 = 1.0 if 1.0 in mults else max(mults)
    L = ["## 按足集分表（压脚或过松，误差倍数 %g）" % m1, "", "每个集一张表，最后一张是全部脚合在一起（每只脚一票，所以样本多的集占的份额大）；区间对脚重抽。", ""]
    zones = list(RISK_ZONES) + ["designed", "all"]
    for s, d in bs.items():
        L += ["### %s（%d 只脚）" % (SET_ZH[s], d["n_feet"]), "", "| 区 | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for z in zones:
            row = [ci(d["rates"][f"{m1:g}|{g}|{z}:any"]) if f"{m1:g}|{g}|{z}:any" in d["rates"] else "–" for g in GROUPS]
            L.append("| " + (ZONE_NAMES_ZH.get(z) or WHOLE_FOOT_ZH[z]) + " | " + " | ".join(row) + " |")
        L.append("")
    for z, lab in (("designed", "整脚，不含后跟区"), ("all", "整脚（任一区）")):
        L += ["### C 对 B 的频率之差（%s），各集并列" % lab, "", "| 误差倍数 | " + " | ".join("%s（%d）" % (SET_ZH[s], d["n_feet"]) for s, d in bs.items()) + " |", "|---|" + "---|" * len(bs)]
        for m in mults:
            row = []
            for d in bs.values():
                x = d["paired"].get(f"{m:g}|C-B|{z}:any")
                row.append("–" if not x else f"{100 * x['diff']:+.0f} pt [{100 * x['lo']:+.0f}, {100 * x['hi']:+.0f}]")
            L.append(f"| {m:g} | " + " | ".join(row) + " |")
        L += ["", "负值 = C 比 B 少。", ""]
    return L


def markdown(summ, cfg) -> str:
    mults, rates, taus, cal = summ["mults"], summ["rates"], summ["tau"], summ["calibration"]
    sets = [s for s in summ.get("by_set", {}) if s != "total"]
    L = ["# 闭环仿真汇总（" + ("、".join(SET_ZH[s] for s in sets) if sets else "Foot3D") + "）", ""]
    L.append(f"{summ['n_feet']} 只脚，每脚 {summ['n_draws']} 次误差抽样，误差倍数 {', '.join(f'{m:g}' for m in mults)}。统计单位是脚，区间对脚重抽；误差输入：{cfg['zone_error'].get('source')}。")
    args = cfg.get("args", {})
    gm = args.get("girth_model", "mesh")
    rho = args.get("girth_rho", 0.46)
    L.append("跖围和跗围：" + (f"第一部分校准后的估计 Ĝ′（无偏，σ 2.07 / 3.66 mm，BG–IG_GB 相关 {rho:g}，与宽度误差的相关 BG 0.56、IG_GB 0.52，决策线程 10-26）。" if gm == "estimate" else "在模拟的重建网格上直接量（误差由区域误差经网格传播）。"))
    L.append("鞋腔设计（B、C、D 同一设计）：" + ("双侧控制，每个带保留紧侧和松侧两条限，无放松余量（决策线程 10-26，看到任何真人结果之前定的）。" if args.get("design", "two-sided") == "two-sided" else "对照设置（alternative）：跖围、跗围只设计紧侧，松侧限按余量放宽；这是敏感性运行，不是主结果。"))
    L.append("误差世界：" + ("主仿真的设计量取实测误差世界（开发脚的实测偏差 + 人间偏移 + 波动 × k，C 扣同一张表的偏差；`--world measured`）。" if args.get("world", "generator") == "measured" else "分区误差生成器（偏差与起伏经同一测量路径传播，`--world generator`）。"))
    L.append("判据：基于文献的几何适配风险代理指标，截面围度和宽度层面，足底不算（阈值见 config.json 的 criterion）。概率 = 固定误差分布下重复抽样的不适配频率。")
    L.append(f"误差世界：{'实测偏差 + 人间偏移 + 波动×k（--world measured）' if args.get('world') == 'measured' else '生成器自己的偏差和波动'}；设计行带宽容不下两条机会约束时：{'落在总风险最小的位置（--compromise on）' if args.get('compromise', 'off') == 'on' else '紧侧优先放松（旧做法）'}。")
    L.append("")
    if cfg.get("failed") or cfg.get("filled"):
        L += ["## 量不出来的重建", "", "远点斑块可能撕碎稀疏网格（UQ 的约 6000 个顶点），使某个设计量量不出来。量不出来的幅度记为失败、不进汇总（按集、按幅度列出）；measured 世界里缺的量按表补上（偏差 + 人间偏移 + 表里的波动），补过的列在“补量”。", "",
              "| 集 | 误差倍数 | 失败（剔除） | 补量 |", "|---|---|---|---|"]
        keys = sorted({(r["set"], r["mult"]) for r in cfg.get("failed", []) + cfg.get("filled", [])}, key=lambda t: (str(t[0]), t[1]))
        for st, m in keys:
            L.append(f"| {st} | {m:g} | {sum(1 for r in cfg.get('failed', []) if (r['set'], r['mult']) == (st, m))} | {sum(1 for r in cfg.get('filled', []) if (r['set'], r['mult']) == (st, m))} |")
        L.append("")
    if summ.get("feasibility"):
        L += ["## 设计的限能否同时满足（B、C、D）", "", "双侧设计在号型层面两条趾端限不能同时成立（或优化器放松了某条限）时，号型取总风险最小的候选并记为折中，优化器的放松另计；表中是这类设计占的比例（按脚平均）。", "",
              "| 误差倍数 | 组 | 限不能同时满足 | 其中号型折中 | 优化器放松了限 |", "|---|---|---|---|---|"]
        for k, f in summ["feasibility"].items():
            L.append(f"| {f['mult']:g} | {f['group']} | {pct(f['infeasible'])} | {pct(f['size_compromise'])} | {pct(f['limit_relaxed'])} |")
        L.append("")
    L.append("## 各区不适配频率（压脚或过松）")
    for z in list(RISK_ZONES) + ["all", "designed"]:
        L += ["", f"### {ZONE_NAMES_ZH.get(z) or ZONE_FOOT_ZH[z]}", "", "| 误差倍数 | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for m in mults:
            row = [ci(rates[f"{m:g}|{g}|{z}:any"]) if f"{m:g}|{g}|{z}:any" in rates else "–" for g in GROUPS]
            L.append(f"| {m:g} | " + " | ".join(row) + " |")
    L += ["", "组别：" + "；".join(f"{g} = {GROUP_NOTES[g]}" for g in GROUPS), ""]
    if len(summ.get("by_set", {})) > 2:  # more than one set present (+ the total)
        L += by_set_markdown(summ["by_set"], mults)
    L.append("## 压脚和过松分开（整脚，任一区）")
    for side, lab in (("tight", "压脚"), ("loose", "过松")):
        L += ["", f"### {lab}", "", "| 误差倍数 | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for m in mults:
            L.append(f"| {m:g} | " + " | ".join(ci(rates[f"{m:g}|{g}|all:{side}"]) if f"{m:g}|{g}|all:{side}" in rates else "–" for g in GROUPS) + " |")
    L.append("")
    for side, lab in (("any", "压脚或过松"), ("tight", "只压脚"), ("loose", "只过松")):
        L.append(f"## C 对 B（补偿带来什么），按脚配对，{lab}频率之差")
        L += ["", "| 误差倍数 | " + " | ".join(ZONE_NAMES_ZH.get(z, "整脚" if z == "all" else "整脚不含后跟") for z in list(RISK_ZONES) + ["all", "designed"]) + " |", "|---|" + "---|" * (len(RISK_ZONES) + 2)]
        for m in mults:
            row = []
            for z in list(RISK_ZONES) + ["all", "designed"]:
                d = summ["paired"].get(f"{m:g}|C-B|{z}:{side}")
                row.append("–" if not d else f"{100 * d['diff']:+.0f} pt [{100 * d['lo']:+.0f}, {100 * d['hi']:+.0f}]")
            L.append(f"| {m:g} | " + " | ".join(row) + " |")
        L += ["", "负值 = C 比 B 少。", ""]
    L.append("## 应用允许误差 τ（C 的区风险不高于标准号型楦派生鞋腔 A 的最大误差）")
    L += ["", "| 区 | 口径 | 结论 | τ（mm） | 备注 |", "|---|---|---|---|---|"]
    names = {"no_feasible_threshold": "不存在可行阈值（零误差时 C 已比 A 差）", "tau_ge_emax": "τ ≥ 最大测试误差", "determined": "已确定", "not_reliable": "无法可靠确定"}
    for z in RISK_ZONES:
        for side, lab in (("any", "压脚或过松"), ("tight", "仅压脚")):
            t = taus.get(f"{z}:{side}")
            if not t:
                continue
            tm = "–" if t.get("tau_mm") is None else f"{t['tau_mm']:.1f}"
            note = f"区误差基准 {t['unit_rms_mm']:.2f} mm" + (f"；落在 {t['range_mm'][0]:.1f}–{t['range_mm'][1]:.1f} mm 之间" if t.get("range_mm") else "")
            L.append(f"| {ZONE_NAMES_ZH[z]} | {lab} | {names[t['status']]} | {tm} | {note} |")
    L += ["", "## 打印前预测概率的校准（仿真内）", "", "只列打印前看不到真脚的三组（C、B、A_recon）：A、A_best、D 的号型或设计用了真脚，打印前预测对它们没有意义。", ""]
    if cal:
        L += ["| 组 | 样本数 | 平均预测 | 实际频率 | Brier [95 %] | 常数预测 Brier | 技能 |", "|---|---|---|---|---|---|---|"]
        for g, c in cal.items():
            if not c.get("n"):
                continue
            b = c.get("brier_ci", [float("nan")] * 2)
            L.append(f"| {g} | {c['n']} | {c['mean_pred']:.3f} | {c['freq']:.3f} | {c['brier']:.3f} [{b[0]:.3f}, {b[1]:.3f}] | {c['brier_constant_rate']:.3f} | {c['brier_skill']:.2f} |")
        c = cal.get("C")
        if c and c.get("bins"):
            L += ["", "C 组分组校准：", "", "| 预测区间 | 次数 | 平均预测 | 实际频率 |", "|---|---|---|---|"]
            for r in c["bins"]:
                L.append(f"| {r['lo']:.2f}–{r['hi']:.2f} | {r['n']} | {r['mean_pred']:.3f} | {r['freq']:.3f} |")
    for g in ("C", "B"):
        c = cal.get(g)
        if c and c.get("bins_eqfreq"):
            L += ["", f"{g} 组 10 组等频校准（每组样本数相同，按预测概率排序切分；预案 7.1 的 S2）：", "", "| 组序 | 次数 | 预测范围 | 平均预测 | 实际频率 |", "|---|---|---|---|---|"]
            for i, r in enumerate(c["bins_eqfreq"], 1):
                L.append(f"| {i} | {r['n']} | {r['lo']:.3f}–{r['hi']:.3f} | {r['mean_pred']:.3f} | {r['freq']:.3f} |")
    L += ["", "![各区不适配频率](figs/fig_zone_risk_vs_error.png)", "", "![校准](figs/fig_calibration_C.png)", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    recs, cfg = load(d)
    mults = sorted({r["mult"] for r in recs})
    spec = ZoneErrorSpec.from_dict(cfg["zone_error"])
    rates = rate_table(recs, mults, a.n_boot, a.seed)
    paired = {}
    for m in mults:
        for z in list(RISK_ZONES) + ["all", "designed"]:
            for side in SIDES:
                for ga, gb in (("C", "B"), ("C", "A"), ("C", "A_best"), ("B", "A"), ("C", "D")):
                    r = paired_diff(recs, ga, gb, f"{z}:{side}", m, a.n_boot, a.seed)
                    if r:
                        paired[f"{m:g}|{ga}-{gb}|{z}:{side}"] = r
    cal = {g: calibration(recs, g, [m for m in mults if m > 0], a.n_boot, a.seed) for g in ("C", "B", "A_recon")}
    cal_by_mult = {f"{m:g}": calibration(recs, "C", [m], a.n_boot, a.seed) for m in mults if m > 0}
    summ = {"n_feet": len({r["foot"] for r in recs}), "n_draws": len({(r["foot"], r["draw"]) for r in recs}) // max(len({r["foot"] for r in recs}), 1), "mults": mults, "rates": rates, "paired": paired, "calibration": cal,
            "calibration_C_by_mult": cal_by_mult, "tau": tau_table(recs, mults, spec, a.n_boot, a.seed), "feasibility": feasibility(recs, mults), "by_set": by_set(recs, mults, a.n_boot, a.seed)}
    (d / "figs").mkdir(exist_ok=True)
    try:
        figures(recs, mults, rates, cal, d / "figs")
    except Exception as e:  # noqa: BLE001
        print("figures failed:", e)
    (d / "summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    (d / "summary.md").write_text(markdown(summ, cfg), encoding="utf-8")
    print(f"→ {d / 'summary.md'}")


if __name__ == "__main__":
    main()
