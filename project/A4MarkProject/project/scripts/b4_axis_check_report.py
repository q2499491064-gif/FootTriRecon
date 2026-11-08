"""Table of the B4 heel-to-toe direction against the chain meshes (`measurement.b4_axis_check`), for a set of B4 records and the zip / directory of their chain meshes.  Directions only: no size, no reference value.

    python scripts/b4_axis_check_report.py --b4 <direct_measurements.json of b4_run_c5.py> --axis-meshes <dir or zip> [--label c5] [--out table.md]
    python scripts/b4_axis_check_report.py --foot3d-records <b4_eval_foot3d dir> [--kind sam] --axis-meshes <zip> --axis-mesh-units m [--label foot3d]

Per case: the angle between B4's pternion -> acropodion and the mesh's pternion -> second toe (horizontal), whether it is more than 90 degrees (`b4_axis_reversed`), and the flags of B4.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import b4_export_mvp as exp  # noqa: E402


def c5_cases(path):
    d = json.load(open(os.path.join(path, 'direct_measurements.json') if os.path.isdir(path) else path, encoding='utf-8'))
    return [(g, g.replace('/', '__'), rec) for g, rec in sorted(d.items()) if 'error' not in rec]


def foot3d_cases(folder, kind='sam'):
    out = []
    for f in sorted(os.listdir(folder)):
        if f.endswith(f'_{kind}.json'):
            rec = json.load(open(os.path.join(folder, f), encoding='utf-8'))
            if 'error' not in rec:
                out.append((rec['sid'], rec['sid'], rec))
    return out


def table(cases, src, units):
    rows = []
    for label, name, rec in cases:
        c = exp.axis_of(rec, src, name, units)
        flags = [x for x in rec['direct']['qc']['flags'] if not x.startswith(('sam_low_score', 'view_pose_uncertain')) and x != 'uncalibrated']
        rows.append(dict(case=label, checked=bool(c['checked']), angle_deg=c['angle_deg'], reversed=bool(c['reversed']), reason=c['reason'], flags=flags))
    return rows


def markdown(rows, label):
    L = [f'## {label}', '', '| 例 | 夹角（°） | 反向（> 90°） | B4 标志 |', '|---|---:|---|---|']
    for r in rows:
        ang = '未核对（%s）' % r['reason'] if r['angle_deg'] is None else f"{r['angle_deg']:.1f}"
        L.append(f"| {r['case']} | {ang} | {'**是**' if r['reversed'] else '否'} | {', '.join(r['flags']) or '-'} |")
    ok = [r['angle_deg'] for r in rows if r['angle_deg'] is not None]
    L += ['', f"最大夹角 {max(ok):.1f}°（{len(ok)} 例已核对，{sum(r['reversed'] for r in rows)} 例反向）" if ok else '没有可核对的例', '']
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--b4')
    ap.add_argument('--foot3d-records')
    ap.add_argument('--kind', default='sam')
    ap.add_argument('--axis-meshes', required=True)
    ap.add_argument('--axis-mesh-units', choices=['mm', 'm'], default='mm')
    ap.add_argument('--label', default='')
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    cases = c5_cases(a.b4) if a.b4 else foot3d_cases(a.foot3d_records, a.kind)
    rows = table(cases, a.axis_meshes, a.axis_mesh_units)
    text = '\n'.join(markdown(rows, a.label or ('C5' if a.b4 else 'Foot3D')))
    print(text)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text)
    return rows


if __name__ == '__main__':
    main()
