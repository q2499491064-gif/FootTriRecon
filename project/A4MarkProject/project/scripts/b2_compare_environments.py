"""Compare two B2 runs (e.g. local report vs cloud rerun) per group: selected model, fx, cx, cy.

``--local-md`` reads the per-group Markdown table written by ``calibrate_new_board_batch.py`` (the committed
``B2_逐组标定明细_*.md``); ``--cloud`` is the output directory of a rerun (``groups.json``, ``pooled.json``).
Acceptance (B2 cross-environment): fx within 0.2 % and the same selected model for every group and for the pooled fits.

    python scripts/b2_compare_environments.py --local-md ../../reports/B2_逐组标定明细_刚性板.md \
        --cloud outputs/b2_cloud_rigid --out outputs/b2_compare_rigid.md
"""
import argparse
import json
import re
from pathlib import Path

FX_TOL = 0.002


def parse_markdown(path):
    """-> (groups {id: dict(model, fx, cx, cy, heldout)}, pooled {zoom_key: dict(model, fx, cx, cy, heldout)})."""
    groups, pooled, section = {}, {}, None
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('## 逐组'):
            section = 'groups'
        elif line.startswith('## 合并'):
            section = 'pooled'
        elif line.startswith('| ') and not line.startswith('| 组') and not line.startswith('| zoom') and '---' not in line[:6]:
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if section == 'groups' and c[4] not in ('—', ''):
                groups[c[0]] = dict(model=c[4], fx=float(c[5]), cx=float(c[7]), cy=float(c[8]), heldout=float(c[14]))
            elif section == 'pooled':
                pooled[re.sub(r'[^0-9.,]', '', c[0])] = dict(model=c[2], fx=float(c[3]), cx=float(c[5]), cy=float(c[6]),
                                                         heldout=float(c[10]))
    return groups, pooled


def load_cloud(directory):
    d = Path(directory)
    raw = json.loads((d / 'groups.json').read_text(encoding='utf-8'))
    groups = {}
    for gid, e in raw.items():
        fit = e.get('selected_fit')
        if fit:
            groups[gid] = dict(model=fit['model'], fx=fit['fx'], cx=fit['cx'], cy=fit['cy'], heldout=fit.get('heldout_rms_px'),
                               rule=(e.get('selection') or {}).get('rule'), status=(e.get('selection') or {}).get('status'))
    pooled = {}
    for key, p in json.loads((d / 'pooled.json').read_text(encoding='utf-8')).items():
        fit = p['fit']
        if fit:
            held = fit.get('heldout_rms_px') or (p.get('heldout_selected') or {}).get('mean_rms_px')
            pooled[re.sub(r'[^0-9.,]', '', key)] = dict(model=fit['model'], fx=fit['fx'], cx=fit['cx'], cy=fit['cy'],
                                                        heldout=held, status=p.get('status'))
    env = d / 'environment.json'
    return groups, pooled, json.loads(env.read_text()) if env.exists() else None


def compare(local, cloud):
    rows = []
    for key in sorted(set(local) & set(cloud)):
        a, b = local[key], cloud[key]
        rows.append(dict(key=key, local_model=a['model'], cloud_model=b['model'], same_model=a['model'] == b['model'],
                         fx_local=a['fx'], fx_cloud=b['fx'], fx_diff=(b['fx'] - a['fx']) / a['fx'],
                         cx_diff=b['cx'] - a['cx'], cy_diff=b['cy'] - a['cy'],
                         heldout_local=a['heldout'], heldout_cloud=b['heldout'],
                         fragile=bool((b.get('rule') or {}).get('fragile', False)),
                         margin_to_flip=(b.get('rule') or {}).get('margin_to_flip')))
    return rows, sorted(set(local) ^ set(cloud))


def table(rows, label):
    lines = [f'### {label}', '', '| 组 | 模型 本机 / 云端 | fx 本机 | fx 云端 | fx 差 | cx 差 px | cy 差 px | 留出 本机 / 云端 | 选择余量 |',
             '|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        mark = '' if r['same_model'] else ' **不同**'
        flag = '' if r['margin_to_flip'] is None else f"{r['margin_to_flip'] * 100:.1f}%" + (' 脆弱' if r['fragile'] else '')
        lines.append(f"| {r['key']} | {r['local_model']} / {r['cloud_model']}{mark} | {r['fx_local']:.1f} | {r['fx_cloud']:.1f} | "
                     f"{r['fx_diff'] * 100:+.3f}%{'' if abs(r['fx_diff']) <= FX_TOL else ' **超**'} | {r['cx_diff']:+.2f} | "
                     f"{r['cy_diff']:+.2f} | {r['heldout_local']:.2f} / {(r['heldout_cloud'] if r['heldout_cloud'] is not None else float('nan')):.2f} | {flag} |")
    n = len(rows)
    bad_fx = sum(abs(r['fx_diff']) > FX_TOL for r in rows)
    bad_model = sum(not r['same_model'] for r in rows)
    worst = max(rows, key=lambda r: abs(r['fx_diff']))
    lines += ['', f'{label}：{n} 项，fx 差超过 0.2% 的 {bad_fx} 项，选中模型不同的 {bad_model} 项；fx 差最大 '
                  f"{abs(worst['fx_diff']) * 100:.3f}%（{worst['key']}）。", '']
    return lines, bad_fx, bad_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-md', type=Path, required=True)
    parser.add_argument('--cloud', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    local_groups, local_pooled = parse_markdown(args.local_md)
    cloud_groups, cloud_pooled, env = load_cloud(args.cloud)
    g_rows, g_missing = compare(local_groups, cloud_groups)
    p_rows, p_missing = compare(local_pooled, cloud_pooled)
    lines, bad_fx_g, bad_model_g = table(g_rows, '逐组')
    more, bad_fx_p, bad_model_p = table(p_rows, '合并标定')
    lines += more
    if g_missing or p_missing:
        lines.append(f'只在一侧出现的项：{g_missing + p_missing}')
    if env:
        lines.append(f"云端环境：{json.dumps(env, ensure_ascii=False)}")
    accepted = not (bad_fx_g or bad_model_g or bad_fx_p or bad_model_p)
    lines.append(f"验收（fx 差 ≤ 0.2% 且模型一致）：{'通过' if accepted else '未通过'}")
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
