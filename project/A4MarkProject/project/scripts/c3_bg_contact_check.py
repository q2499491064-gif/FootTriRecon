"""Why does BG get smaller when only contact points are projected onto the floor (v2 -> v2.1)?

Usage (from the code root): python scripts/c3_bg_contact_check.py <P> --out <OUT> [--methods FOUND ...]

For every GT scan and fit the ball section (the vertical plane through the GB/T 3293 stations, planes['ball']) is cut again and the
lowest point of its medial and its lateral half is read off, in height above max(z_c, 0). The girth is evaluated twice:
all section points projected onto the floor (spec-v2 rule) and only contact points (z <= max(z_c, 0) + 4 mm, spec-v2.1 rule).
If both halves sit more than 4 mm above that reference, the open scan has a blind band under the ball and the v2.1 rule bridges it like an arch.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import ConvexHull

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement.evaluation import infer_footedness  # noqa: E402
from measurement.foot_measure import (DEFAULTS, _components, measure_foot, measurement_points,  # noqa: E402
                                      plane_section)
from measurement.objio import gt_root, load_obj  # noqa: E402

METHODS = ['FOUND', 'FOCUS_O', 'FOCUS_SFM', 'COLMAP']


def ball_section(V, F, side):
    pts = measurement_points(V, F, DEFAULTS['resample_h'], DEFAULTS['contact_q'])
    Vc, P, zc, _, _ = pts
    m = measure_foot(V, F, footedness=side, points=pts)
    pl = m['planes']['ball']
    o, n = np.array(pl['origin']), np.array(pl['normal'])
    L = m['FL']
    segs = plane_section(Vc, F, o, n)
    segs = segs[segs[:, :, 2].min(1) <= zc + DEFAULTS['z_cap_frac'] * L]
    lab = _components(segs)
    keep = np.ones(len(segs), bool)
    for c in np.unique(lab):
        sel = lab == c
        if segs[sel][:, :, 2].min() > zc + DEFAULTS['leg_component_zmin_frac'] * L:
            keep[sel] = False
    pts3 = segs[keep].reshape(-1, 3)
    h = np.cross([0.0, 0.0, 1.0], n)
    h /= np.linalg.norm(h)
    l = (pts3 - o) @ h
    z = np.clip(pts3[:, 2], 0.0, None)
    m1, m5 = np.array(m['landmarks']['M1_station']), np.array(m['landmarks']['M5_station'])
    l1, l5 = (m1 - o) @ h, (m5 - o) @ h
    return m, zc, l, z, l1, l5


def girth(l, z, mask):
    q = np.vstack([np.c_[l, z], np.c_[l[mask], np.zeros(int(mask.sum()))]])
    return float(ConvexHull(q).area)


def check(V, F, side):
    m, zc, l, z, l1, l5 = ball_section(V, F, side)
    mid = 0.5 * (l1 + l5)
    med = (l - mid) * np.sign(l1 - l5) > 0
    contact_thr = max(zc, 0.0) + DEFAULTS['z_footprint']
    g_all = girth(l, z, np.ones(len(l), bool))
    g_contact = girth(l, z, z <= contact_thr)
    ref = max(zc, 0.0)
    cm = z <= contact_thr
    lo_m, hi_m = l[med].min(), l[med].max()
    lat_extreme = l[~med].min() if l1 > l5 else l[~med].max()
    med_extreme = l[med].max() if l1 > l5 else l[med].min()
    out = dict(BG=m['BG'], BG_all_projected=g_all, BG_contact_only=g_contact, z_c=zc,
               section_width=float(np.ptp(l)), contact_chord=float(np.ptp(l[cm])) if cm.sum() >= 2 else 0.0,
               medial_widest_height=float(z[np.argmin(np.abs(l - med_extreme))] - ref),
               lateral_widest_height=float(z[np.argmin(np.abs(l - lat_extreme))] - ref),
               medial_lowest_above_zc=float(z[med].min() - max(zc, 0.0)), lateral_lowest_above_zc=float(z[~med].min() - max(zc, 0.0)),
               medial_contact_pts=int((z[med] <= contact_thr).sum()), lateral_contact_pts=int((z[~med] <= contact_thr).sum()),
               contact_threshold_above_zc=float(contact_thr - max(zc, 0.0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--methods', nargs='*', default=METHODS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for sid in sorted(os.listdir(gt_root(a.data))):
        V, F = load_obj(f'{gt_root(a.data)}/{sid}/mesh.obj')
        V = V * 1000.0
        side = infer_footedness(V, F)
        for nm in ['GT'] + a.methods:
            if nm == 'GT':
                Vm, Fm = V, F
            else:
                pth = f'{a.data}/paper_fits/{nm}/{sid}/mesh.obj'
                if not os.path.exists(pth):
                    continue
                Vm, Fm = load_obj(pth)
                Vm = Vm * 1000.0
            r = check(Vm, Fm, side)
            r.update(mesh=nm, sid=sid, change=r['BG_contact_only'] - r['BG_all_projected'])
            rows.append(r)
            print(nm, sid, f"change {r['change']:+.1f}  medial/lateral lowest above ref {r['medial_lowest_above_zc']:.1f} / {r['lateral_lowest_above_zc']:.1f}", flush=True)
    json.dump(rows, open(os.path.join(a.out, 'bg_contact_check.json'), 'w'), indent=1)
    lines = ['# BG: all points projected (v2) vs contact points only (v2.1)', '',
             'Heights are above the contact reference max(z_c, 0) (z_c for a mesh above the floor, the floor itself for a sunk one); contact = height <= 4 mm.', '']
    for nm in ['GT'] + a.methods:
        sel = sorted([r for r in rows if r['mesh'] == nm], key=lambda r: r['change'])
        if not sel:
            continue
        lines += [f'## {nm}', '', '| scene | BG v2 (all projected) | BG v2.1 (contact only) | change | medial lowest above ref | lateral lowest above ref | contact points med / lat | section width / contact chord | widest point above ref med / lat |',
                  '|---|---|---|---|---|---|---|---|---|']
        for r in sel:
            lines.append(f"| {r['sid']} | {r['BG_all_projected']:.1f} | {r['BG_contact_only']:.1f} | {r['change']:+.1f} | {r['medial_lowest_above_zc']:.1f} | "
                         f"{r['lateral_lowest_above_zc']:.1f} | {r['medial_contact_pts']} / {r['lateral_contact_pts']} | "
                         f"{r['section_width']:.1f} / {r['contact_chord']:.1f} | {r['medial_widest_height']:.1f} / {r['lateral_widest_height']:.1f} |")
        lines.append('')
    open(os.path.join(a.out, 'bg_contact_check.md'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
