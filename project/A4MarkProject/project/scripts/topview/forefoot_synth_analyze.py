"""Aggregates of the synthetic development of the top-view forefoot items (`forefoot_synth.py` records) against the gates of section 2 of `reports/俯视前掌指标_分析方案.md`:
d0 error SD (photo pipeline - orthographic truth) HVa <= 2.0 deg, QVa <= 2.5 deg, D12 <= 1.5 mm (Ningbo), median per-sample outline RMS distance <= 1.0 mm.  The main row is d0 at z0 = 15 mm;
d1 and z0 = 10 / 20 mm are reported for sensitivity.  Only aggregates are written (the Ningbo data stay internal).

    python scripts/topview/forefoot_synth_analyze.py --sim <dir> [<dir> ...] --out <json> [--report <md>] [--tilts <top_tilt.json>]

`--tilts` (analysis plan section 8.3): the gates again with the samples weighted to the measured top-camera tilts (`derived/v3_dev_checks/top_tilt/top_tilt.json`): per dataset and item, every
measured tilt t_i gets weight 1, shared equally by the synthetic d0 samples with |tilt - t_i| <= 2 deg (3 deg when fewer than 5; a t_i with fewer than 5 then is left out and listed); weighted bias and
SD (reliability weights), weighted median of the outline RMS, effective n.  Main distribution: all groups of the file; sensitivity: without the old P01 left batch.  z0 15 and 10 mm.

Per item: n with both values, the rate at which the photo gives no value (leg occlusion, no toe peaks, ...), bias, SD, RMS, |error| p95; HVa / QVa also the rate at which the photo and the
truth disagree on `no_notch`.  An item counts in the gate only where both photo and truth give a value; how often the photo gives none is reported next to it.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from measurement.topview_forefoot import outline_distance  # noqa: E402

ITEMS = ('HVa', 'HVm', 'QVa', 'D12', 'W80', 'W90')
GATES = {'HVa': ('sd', 2.0, ('uq', 'ningbo')), 'QVa': ('sd', 2.5, ('uq', 'ningbo')), 'D12': ('sd', 1.5, ('ningbo',)), 'outline': ('median_rms', 1.0, ('uq', 'ningbo'))}
NOTCH_FLAG = {'HVa': 'hv_no_notch', 'QVa': 'qv_no_notch'}
TILT_BANDS = ((0.0, 8.0), (8.0, 16.0), (16.0, 26.0))         # deg, tilt of the top camera from the vertical (the G tier draws up to 25)


def fin(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def stats(e):
    e = np.asarray(e, float)
    if len(e) < 2:
        return dict(n=int(len(e)))
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)), rms=float(np.sqrt(np.mean(e ** 2))), p95=float(np.quantile(np.abs(e), 0.95)))


def load(dirs):
    recs = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.json'))):
            r = json.load(open(f))
            recs.append(r)
    return recs


def analyze(recs):
    ok = [r for r in recs if 'error' not in r]
    out = dict(n_records=len(recs), n_errors=len(recs) - len(ok), runs={})
    keys = sorted({k for r in ok for k in r['runs']})
    for key in keys:
        ent = {}
        for ds in ('uq', 'ningbo', 'all'):
            R = [r for r in ok if key in r['runs'] and (ds == 'all' or r['dataset'] == ds)]
            if not R:
                continue
            e = dict(n_samples=len(R), persons=len({r['sid'] for r in R}), items={})
            for it in ITEMS:
                err, none_photo, none_truth, disagree = [], 0, 0, 0
                for r in R:
                    x, t = r['runs'][key].get(it), r['truth'].get(it)
                    if not fin(t):
                        none_truth += 1
                        continue
                    if not fin(x):
                        none_photo += 1
                        continue
                    err.append(x - t)
                    if it in NOTCH_FLAG and ((NOTCH_FLAG[it] in r['runs'][key]['flags']) != (NOTCH_FLAG[it] in r['truth']['flags'])):
                        disagree += 1
                s = stats(err)
                s.update(no_value_photo=none_photo, no_value_truth=none_truth)
                if it in NOTCH_FLAG:
                    s['notch_flag_disagree'] = disagree
                e['items'][it] = s
            d = [outline_distance(r['runs'][key]['outline'], r['truth']['outline']) for r in R
                 if len(r['runs'][key]['outline']) >= 2 and len(r['truth']['outline']) >= 2 and 'outline_leg_occluded' not in r['runs'][key]['flags']]
            d = np.array([v for v in d if np.isfinite(v)])
            e['outline'] = dict(n=int(len(d)), median_rms=float(np.median(d)) if len(d) else None, p90_rms=float(np.quantile(d, 0.9)) if len(d) else None,
                                max_rms=float(d.max()) if len(d) else None, occluded=sum('outline_leg_occluded' in r['runs'][key]['flags'] for r in R))
            flags = {}
            for r in R:
                for f in r['runs'][key]['flags']:
                    flags[f] = flags.get(f, 0) + 1
            e['flags'] = dict(sorted(flags.items()))
            ent[ds] = e
        out['runs'][key] = ent
    # by the tilt of the top camera (d0, z0 = 15 mm, both datasets): the perspective of a tilted top view is the main error source
    out['by_tilt'] = {}
    for lo, hi in TILT_BANDS:
        R = [r for r in ok if 'd0|z15' in r['runs'] and lo <= r['top_camera']['tilt_deg'] < hi]
        ent = dict(n_samples=len(R))
        for it in ('HVa', 'QVa', 'D12', 'W80', 'W90'):
            ent[it] = stats([r['runs']['d0|z15'][it] - r['truth'][it] for r in R if fin(r['runs']['d0|z15'].get(it)) and fin(r['truth'].get(it))])
        d = [outline_distance(r['runs']['d0|z15']['outline'], r['truth']['outline']) for r in R
             if len(r['runs']['d0|z15']['outline']) >= 2 and len(r['truth']['outline']) >= 2 and 'outline_leg_occluded' not in r['runs']['d0|z15']['flags']]
        d = [v for v in d if np.isfinite(v)]
        ent['outline_median_rms'] = float(np.median(d)) if d else None
        out['by_tilt'][f'{lo}-{hi}'] = ent
    main = out['runs'].get('d0|z15', {})
    gates = {}
    for it, (stat, lim, dss) in GATES.items():
        for ds in dss:
            v = (main.get(ds, {}).get('outline', {}) if it == 'outline' else main.get(ds, {}).get('items', {}).get(it, {})).get(stat)
            gates[f'{it}:{ds}'] = dict(stat=stat, value=v, limit=lim, passed=None if v is None else bool(v <= lim))
    out['gates'] = gates
    return out


TILT_SETS = {'all_14': None, 'valid_11': 'P01 old left'}           # name -> batch left out (the old P01 left batch: reference only)


def measured_tilts(path, leave_out=None):
    doc = json.load(open(path, encoding='utf-8'))
    return [g['tilt_deg'] for batch, groups in doc.items() if batch != leave_out and not batch.startswith(leave_out or '\0') for g in groups.values()]


def tilt_weights(tilts_syn, tilts_meas, win=2.0, win_wide=3.0, n_min=5):
    """Weights of the synthetic samples (tilts `tilts_syn`) that match the measured tilts: each measured tilt gives weight 1, shared equally by the samples within `win` deg (`win_wide` when fewer
    than `n_min`); a measured tilt with fewer than `n_min` samples even then is left out.  Returns (weights, left-out measured tilts, widened measured tilts)."""
    ts = np.asarray(tilts_syn, float)
    w = np.zeros(len(ts))
    out, wide = [], []
    for t in tilts_meas:
        m = np.abs(ts - t) <= win
        if m.sum() < n_min:
            m = np.abs(ts - t) <= win_wide
            wide.append(t)
            if m.sum() < n_min:
                out.append(t)
                continue
        w[m] += 1.0 / m.sum()
    return w, out, wide


def wstats(e, w):
    """Weighted bias, SD (reliability weights: sum w (e - mu)^2 / (V1 - V2 / V1)), RMS and the effective n (V1^2 / V2) of the errors `e`."""
    e, w = np.asarray(e, float), np.asarray(w, float)
    k = w > 0
    e, w = e[k], w[k]
    if len(e) < 2:
        return dict(n=int(len(e)))
    V1, V2 = w.sum(), (w ** 2).sum()
    mu = float((w * e).sum() / V1)
    return dict(n=int(len(e)), n_eff=float(V1 ** 2 / V2), bias=mu, sd=float(np.sqrt((w * (e - mu) ** 2).sum() / (V1 - V2 / V1))), rms=float(np.sqrt((w * e ** 2).sum() / V1)))


def wmedian(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    k = w > 0
    x, w = x[k], w[k]
    if not len(x):
        return None
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def analyze_tilts(recs, tilt_path, keys=('d0|z15', 'd0|z10')):
    """The gates of section 2 under the measured tilt distributions (analysis plan section 8.3)."""
    ok = [r for r in recs if 'error' not in r]
    out = {}
    for name, leave in TILT_SETS.items():
        tm = measured_tilts(tilt_path, leave)
        ent = dict(tilts=tm, runs={})
        for key in keys:
            ek = {}
            for ds in ('uq', 'ningbo'):
                R = [r for r in ok if r['dataset'] == ds and key in r['runs']]
                e = dict(items={})
                for it in ('HVa', 'QVa', 'D12', 'W80', 'W90'):
                    U = [r for r in R if fin(r['runs'][key].get(it)) and fin(r['truth'].get(it))]
                    w, left, wide = tilt_weights([r['top_camera']['tilt_deg'] for r in U], tm)
                    s = wstats([r['runs'][key][it] - r['truth'][it] for r in U], w)
                    s.update(left_out=left, widened=wide)
                    e['items'][it] = s
                U = [r for r in R if len(r['runs'][key]['outline']) >= 2 and len(r['truth']['outline']) >= 2 and 'outline_leg_occluded' not in r['runs'][key]['flags']]
                d = np.array([outline_distance(r['runs'][key]['outline'], r['truth']['outline']) for r in U])
                fin_d = np.isfinite(d)
                U, d = [r for r, k in zip(U, fin_d) if k], d[fin_d]
                w, left, wide = tilt_weights([r['top_camera']['tilt_deg'] for r in U], tm)
                e['outline'] = dict(weighted_median_rms=wmedian(d, w), n=int((w > 0).sum()), n_eff=float(w.sum() ** 2 / (w ** 2).sum()) if w.sum() else None, left_out=left, widened=wide)
                e['camera_height_mm'] = dict(median=float(np.median([r['top_camera']['height'] for r in R])), p10=float(np.quantile([r['top_camera']['height'] for r in R], .1)),
                                             p90=float(np.quantile([r['top_camera']['height'] for r in R], .9)))
                ek[ds] = e
            gates = {}
            for it, (stat, lim, dss) in GATES.items():
                for ds in dss:
                    v = ek[ds]['outline']['weighted_median_rms'] if it == 'outline' else ek[ds]['items'][it].get('sd')
                    gates[f'{it}:{ds}'] = dict(value=v, limit=lim, passed=None if v is None else bool(v <= lim))
            ek['gates'] = gates
            ent['runs'][key] = ek
        out[name] = ent
    return out


def report_tilts(o, uniform):
    L = ['', '## 按实拍倾角分布加权（分析方案第 8.3 节）', '']
    for name, ent in o.items():
        t = np.array(ent['tilts'])
        L += [f"### {name}：{len(t)} 组，均值 {t.mean():.1f}°，范围 {t.min():.1f}–{t.max():.1f}°", '', '| 项 | 数据 | z0 15 加权 | z0 10 加权 | z0 15 均匀 0–25° | 线 |', '|---|---|---:|---:|---:|---:|']
        for g in ent['runs']['d0|z15']['gates']:
            it, ds = g.split(':')
            cell = lambda key: ('-' if ent['runs'][key]['gates'][g]['value'] is None else f"{ent['runs'][key]['gates'][g]['value']:.2f}" + ('' if ent['runs'][key]['gates'][g]['passed'] else ' ✗'))   # noqa: E731
            u = uniform['gates'][g]['value']
            L.append(f"| {it} | {ds} | {cell('d0|z15')} | {cell('d0|z10')} | {'-' if u is None else f'{u:.2f}'} | {ent['runs']['d0|z15']['gates'][g]['limit']} |")
        L += ['', '偏差 / 加权 SD / 有效 n（z0 15 | z0 10）：', '', '| 数据 | 项 | z0 15 | z0 10 |', '|---|---|---|---|']
        for ds in ('uq', 'ningbo'):
            for it in ('HVa', 'QVa', 'D12', 'W80', 'W90'):
                c = lambda key: (lambda s: f"{s['bias']:+.2f} / {s['sd']:.2f} / {s['n_eff']:.0f}" if s.get('n', 0) >= 2 else '-')(ent['runs'][key][ds]['items'][it])   # noqa: E731
                L.append(f'| {ds} | {it} | {c("d0|z15")} | {c("d0|z10")} |')
        left = sorted({x for key in ent['runs'] for ds in ('uq', 'ningbo') for s in list(ent['runs'][key][ds]['items'].values()) + [ent['runs'][key][ds]['outline']] for x in s['left_out']})
        wide = sorted({x for key in ent['runs'] for ds in ('uq', 'ningbo') for s in list(ent['runs'][key][ds]['items'].values()) + [ent['runs'][key][ds]['outline']] for x in s['widened']})
        L += ['', f"放宽到 ±3° 的实拍倾角：{', '.join(f'{x:.1f}' for x in wide) or '无'}；放宽后仍不足 5 个样本而不计的：{', '.join(f'{x:.1f}' for x in left) or '无'}。"]
    return L


def report(o):
    L = ['# 俯视前掌指标：合成开发结果（分析方案第 2 节门槛）', '',
         f"记录 {o['n_records']}（出错 {o['n_errors']}）。误差 = 照片管线 − 正投影真值；角度 °，长度 mm。门槛只看 d0、z0 = 15 mm。", '',
         '## 门槛', '', '| 项 | 数据 | 统计量 | 值 | 线 | 结果 |', '|---|---|---|---:|---:|---|']
    for k, g in o['gates'].items():
        it, ds = k.split(':')
        val = '-' if g['value'] is None else f"{g['value']:.2f}"
        res = '-' if g['passed'] is None else ('过' if g['passed'] else '不过')
        L.append(f"| {it} | {ds} | {g['stat']} | {val} | {g['limit']} | {res} |")
    L += ['', '## 按俯视相机倾角（d0，z0 = 15 mm，UQ + 宁波）', '', '| 倾角 ° | 样本 | HVa 偏差 / SD | QVa 偏差 / SD | D12 偏差 / SD | W80 偏差 / SD | W90 偏差 / SD | 轮廓 RMS 中位 |', '|---|---:|---|---|---|---|---|---:|']
    for band, e in o['by_tilt'].items():
        cell = lambda s: f"{s['bias']:+.2f} / {s['sd']:.2f}" if s.get('n', 0) >= 2 else '-'          # noqa: E731
        om = '-' if e['outline_median_rms'] is None else f"{e['outline_median_rms']:.2f}"
        L.append(f"| {band} | {e['n_samples']} | {cell(e['HVa'])} | {cell(e['QVa'])} | {cell(e['D12'])} | {cell(e['W80'])} | {cell(e['W90'])} | {om} |")
    for key, ent in o['runs'].items():
        L += ['', f'## {key}', '', '| 数据 | 项 | n | 照片无值 | 偏差 | SD | RMS | p95 | 凹陷判断不一致 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for ds, e in ent.items():
            for it, s in e['items'].items():
                if s['n'] < 2:
                    L.append(f"| {ds} | {it} | {s['n']} | {s['no_value_photo']} | - | - | - | - | |")
                    continue
                L.append(f"| {ds} | {it} | {s['n']} | {s['no_value_photo']} | {s['bias']:+.2f} | {s['sd']:.2f} | {s['rms']:.2f} | {s['p95']:.2f} | {s.get('notch_flag_disagree', '')} |")
            ol = e['outline']
            if ol['n']:
                L.append(f"| {ds} | 轮廓 RMS 距离 | {ol['n']} | {ol['occluded']}（小腿遮挡） | 中位 {ol['median_rms']:.2f} | p90 {ol['p90_rms']:.2f} | 最大 {ol['max_rms']:.2f} | | |")
        L += ['', '标记计数（全部样本）：' + '，'.join(f'{k} {v}' for k, v in ent.get('all', {}).get('flags', {}).items())]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sim', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--tilts', help='top_tilt.json of the measured top-camera tilts (analysis plan section 8.3)')
    a = ap.parse_args(argv)
    recs = load(a.sim)
    o = analyze(recs)
    if a.tilts:
        o['by_measured_tilt'] = analyze_tilts(recs, a.tilts)
    json.dump(o, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    md = report(o)
    if a.tilts:
        md += '\n'.join(report_tilts(o['by_measured_tilt'], o['runs']['d0|z15'] and dict(gates=o['gates']))) + '\n'
    if a.report:
        open(a.report, 'w', encoding='utf-8').write(md)
    print(md[:4000])


if __name__ == '__main__':
    main()
