"""Replay of the MVP output check over stored results, with the v1 reading of `start_passed` and the v2 one (`measurement.mvp_qc`, decision thread 2026-10-19): a fit without any B4 constraint has no start that
could pass or fail, so its `passed = False` is not a failure.

    python scripts/mvp_output_check_replay.py --data <FootTriRecon-data> [--out <dir>] [--summaries label=<path under derived/> ...]

Reads the `summary.json` of packaged MVP results (`groups[].measurement` sizes, `groups[].starts`, `groups[].b4_status`) and the B4 file of their cases for the hull bound; nothing is fitted.  Per group:
the reasons of the check as stored (v1), the reasons with `b4_status` given (v2), and whether the group changed from stopped to released.  No reference value is read.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement.mvp_qc import output_check  # noqa: E402

DEFAULTS = {
    'foot3d_tight': ('derived/c2_foot3d/mvp/tight/summary.json', 'derived/b4_mvp/mvp_direct_measurements.json', 'foot3d/'),
    'foot3d_recommended': ('derived/c2_foot3d/mvp/recommended/summary.json', 'derived/b4_mvp/mvp_direct_measurements.json', 'foot3d/'),
    'c5_tight': ('derived/c5/mvp/tight/summary.json', 'derived/b4_mvp/mvp_direct_measurements.json', 'c5/'),
    'c5_v2_tight': ('derived/c5/mvp/v2_tight/summary.json', 'derived/b4_mvp/mvp_direct_measurements_v2.json', 'c5/'),
    'p01_tight': ('derived/p01_photo_compare/mvp_tight/summary.json', 'derived/p01_photo_compare/mvp_direct_measurements_p01.json', 'c5/'),
    'p01_recommended': ('derived/p01_photo_compare/mvp_recommended/summary.json', 'derived/p01_photo_compare/mvp_direct_measurements_p01.json', 'c5/'),
}


def selected_passed(g):
    return next((s.get('passed') for s in g.get('starts', []) if s.get('name') == g.get('selected')), None)


def replay_group(g, b4_cases, prefix):
    """-> dict(group, b4_status, start_passed, v1 reasons, v2 reasons, released)."""
    name = g['group']
    key = prefix + (name if prefix == 'foot3d/' else name.replace('__', '/'))
    sizes = {k: (g.get('measurement') or {}).get(k) for k in ('FL', 'FW')} if g.get('measurement') else None
    sp = selected_passed(g)
    v1 = output_check(sizes, sp, b4_cases.get(key))
    v2 = output_check(sizes, sp, b4_cases.get(key), b4_status=g.get('b4_status'))
    return dict(group=name, b4_status=g.get('b4_status'), start_passed=sp, stored=(g.get('output_check') or {}).get('reasons'), v1=v1['reasons'], v2=v2['reasons'],
                start_passed_unknown=v2['start_passed_unknown'], released=bool(v1['implausible'] and not v2['implausible']))


def replay(data, spec):
    path, b4_path, prefix = spec
    summ = json.load(open(os.path.join(data, path), encoding='utf-8'))
    b4 = json.load(open(os.path.join(data, b4_path), encoding='utf-8')).get('cases', {})
    return [replay_group(g, b4, prefix) for g in summ['groups']]


def markdown(res):
    L = ['# MVP 输出检查重放：selected_start_failed 在无约束拟合上记为未知（v2）', '',
         'v1 = 打包时存下的检查（`start_passed = False` 就触发）；v2 = 同样输入，`b4_status` 不是 ok（没有任何 B4 约束）时 `start_passed` 记为未知。尺寸范围、外壳两项不变。只读已存结果，没有拟合，也没有读任何参考值。', '',
         '| 结果 | 组数 | B4 无约束的组 | 检查结果改变（拦下 → 放行） | v2 仍被拦 |', '|---|---:|---:|---|---|']
    for label, rows in res.items():
        un = [r for r in rows if r['b4_status'] != 'ok']
        rel = [r['group'] for r in rows if r['released']]
        still = [f"{r['group']}（{'、'.join(r['v2'])}）" for r in rows if r['v2']]
        unc = ', '.join('%s（%s）' % (r['group'], r['b4_status']) for r in un)
        L.append(f"| {label} | {len(rows)} | {unc or '无'} | {', '.join(rel) or '无'} | {', '.join(still) or '无'} |")
    L.append('')
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out')
    ap.add_argument('--only', nargs='*', help='labels of DEFAULTS to replay (default: all that exist)')
    a = ap.parse_args(argv)
    res = {}
    for label, spec in DEFAULTS.items():
        if a.only and label not in a.only:
            continue
        if not all(os.path.exists(os.path.join(a.data, p)) for p in spec[:2]):
            print(f'{label}: not in the data repository, skipped')
            continue
        res[label] = replay(a.data, spec)
    text = '\n'.join(markdown(res))
    print(text)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, 'mvp_output_check_replay.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        open(os.path.join(a.out, 'mvp_output_check_replay.md'), 'w', encoding='utf-8').write(text)
    return res


if __name__ == '__main__':
    main()
