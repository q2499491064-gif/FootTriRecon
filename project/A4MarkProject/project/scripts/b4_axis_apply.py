"""B4 axis check (v2, `measurement.b4_axis_check`) applied to an MVP-format B4 file that already exists, without a new B4 export: the file keeps every number, only the cases whose B4 ends are swapped change.

    python scripts/b4_axis_apply.py --mvp-file mvp_direct_measurements_p01.json --b4 <direct_measurements.json of b4_run_c5.py> --axis-meshes <chain meshes: dir or zip> \\
        [--axis-mesh-units mm|m] [--key-prefix c5/] --out mvp_direct_measurements_p01_axis.json [--md table.md]

For every case `<key-prefix><group>` of the file whose raw B4 record `<group>` is in `--b4`, the direction of B4's heel-to-toe vector is compared with the chain mesh `<group with __>` (`<name>.obj`,
`<name>/mesh.obj` or `<name>/candidate_mm.obj`, see `b4_export_mvp.axis_mesh`).  More than 90 degrees: the FL and FW entries of the case move to `b4_withheld`, `qc.b4_axis_reversed` is true and the flag
`b4_axis_reversed` is added, so the MVP reads the case as one without B4 (`b4_status` unavailable: no constraint; with the v2 output check the start check is then not known).  The other cases get
`qc.axis_check` only.  A case without raw record or chain mesh is left as it is and listed.  The header gets `b4_axis_check` (limit, counts, the cases withheld).  Directions only: no size, no reference value.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import b4_export_mvp as exp  # noqa: E402
from measurement import b4_axis_check as axc  # noqa: E402


def apply(mvp, raw, axis_meshes, units='mm', key_prefix='c5/'):
    """-> (new file as a dict, rows).  `mvp` is the loaded MVP file, `raw` the loaded `direct_measurements.json` ({group: B4 record}); the input is not changed."""
    out = json.loads(json.dumps(mvp))
    rows = []
    for key, case in out['cases'].items():
        group = key[len(key_prefix):] if key.startswith(key_prefix) else None
        if group is None or group not in raw or 'error' in raw[group]:
            rows.append(dict(case=key, checked=False, angle_deg=None, reversed=False, reason='no_raw_b4_record'))
            continue
        if 'axis_check' in case['qc']:
            raise ValueError(f'{key} has been checked already: start from the file without the check')
        axis = exp.axis_of(raw[group], axis_meshes, group.replace('/', '__'), units)
        exp.apply_axis(case, axis)
        rows.append(dict(case=key, checked=bool(axis['checked']), angle_deg=axis['angle_deg'], reversed=bool(axis['reversed']), reason=axis['reason']))
    out['b4_axis_check'] = dict(max_angle_deg=axc.MAX_ANGLE_DEG, n_cases=len(rows), n_checked=sum(r['checked'] for r in rows), withheld=[r['case'] for r in rows if r['reversed']],
                                not_checked=[r['case'] for r in rows if not r['checked']])
    return out, rows


def markdown(rows, label=''):
    L = [f'## B4 方向一致性{(" · " + label) if label else ""}', '', '| 例 | 夹角（°） | 反向（> 90°） | 说明 |', '|---|---:|---|---|']
    for r in rows:
        ang = '-' if r['angle_deg'] is None else f"{r['angle_deg']:.1f}"
        L.append(f"| {r['case']} | {ang} | {'**是**' if r['reversed'] else ('否' if r['checked'] else '-')} | {'' if r['checked'] else '没核对：' + str(r['reason'])} |")
    n = sum(r['reversed'] for r in rows)
    return L + ['', f'{sum(r["checked"] for r in rows)} 例已核对，{n} 例反向。']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mvp-file', required=True, help='MVP-format B4 file (mvp_direct_measurements*.json) without the axis check')
    ap.add_argument('--b4', required=True, help='direct_measurements.json (b4_run_c5.py) with the raw B4 records, landmarks3d included')
    ap.add_argument('--axis-meshes', required=True, help='directory or zip of the chain meshes')
    ap.add_argument('--axis-mesh-units', choices=['mm', 'm'], default='mm')
    ap.add_argument('--key-prefix', default='c5/', help='prefix of the case keys of the MVP file in front of the group name of --b4')
    ap.add_argument('--out', required=True)
    ap.add_argument('--md', default=None)
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    raw_path = os.path.join(a.b4, 'direct_measurements.json') if os.path.isdir(a.b4) else a.b4
    out, rows = apply(json.load(open(a.mvp_file, encoding='utf-8')), json.load(open(raw_path, encoding='utf-8')), a.axis_meshes, a.axis_mesh_units, a.key_prefix)
    json.dump(out, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    text = '\n'.join(markdown(rows, a.label)) + '\n'
    if a.md:
        open(a.md, 'w', encoding='utf-8').write(text)
    print(text)


if __name__ == '__main__':
    main()
