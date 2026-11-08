"""C5: raw values of the contact / non-penetration gate for every run, next to the ground-plane uncertainty (CPU).

Per run (locked pooled calibration and own-group calibration): contact stage (optimizer success, message, iterations,
minimum world z), final mesh (minimum z, sole-vertex height statistics above the paper), refit history (last maximum
penetration) and the ground-plane height uncertainty camera-height sd of the locked B2 release (the distance camera - paper, earlier called sigma_ground; camera height above the
paper, pose-only and total including the intrinsic uncertainty, mean over the three views).

    python scripts/c5_gate_table.py --runs outputs/c5 --locked <FootTriRecon-data>/derived/b1_b2_locked --output outputs/c5_gate_table
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def obj_vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith('v ')])


def obj_faces(path):
    return np.array([[int(p.split('/')[0]) - 1 for p in line.split()[1:4]] for line in open(path) if line.startswith('f ')])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True, help='folder with locked/ and group/ run folders')
    parser.add_argument('--locked', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sole_faces = np.load(ROOT / 'third_party/FOCUS/FOCUS-runtime/data/find/templ_sole_faces.npy')
    extrinsics = json.loads((args.locked / 'rigid/locked_extrinsics.json').read_text(encoding='utf-8'))
    rows = []
    for source in ('locked', 'group'):
        for run in sorted(p for p in (args.runs / source).iterdir() if p.is_dir() and '_killed' not in p.name):
            group = run.name.replace('__', '/')
            row = dict(source=source, group=group)
            heights = extrinsics[group]['views']
            row['camera_height_sd_total_mm'] = float(np.mean([v['camera_height_total_std_mm'] for v in heights]))
            row['camera_height_sd_pose_only_mm'] = float(np.mean([v['camera_height_std_mm'] for v in heights]))
            for folder in ('contact', 'contact_gate_rejected'):
                result = run / folder / 'result.json'
                if result.exists():
                    c = json.loads(result.read_text())
                    qc = c.get('contact_qc') or {}
                    row.update(contact_folder=folder, contact_success=c.get('optimizer_success'),
                               contact_message=c.get('optimizer_message'), contact_iterations=qc.get('iterations'),
                               contact_min_z_mm=c.get('min_world_z_mm'), contact_flags={k: qc.get(k) for k in (
                                   'penetration_fail', 'contact_fail', 'hard_fail', 'legacy_gate_would_reject')} if qc else None,
                               optimizer_not_converged=not c.get('optimizer_success'))
                    break
            final = run / 'final' / 'candidate_mm.obj'
            if final.exists():
                v = obj_vertices(final)
                faces = obj_faces(final)
                sole = np.unique(faces[sole_faces])
                z = v[sole, 2]
                result = json.loads((run / 'final/result.json').read_text())
                row.update(final_min_z_mm=float(v[:, 2].min()), sole_z_min_mm=float(z.min()), sole_z_p1_mm=float(np.percentile(z, 1)),
                           sole_z_median_mm=float(np.median(z)), sole_z_p99_mm=float(np.percentile(z, 99)),
                           sole_fraction_within_1mm=float((np.abs(z) <= 1.0).mean()),
                           refit_last_max_penetration_mm=result['history'][-1]['max_penetration_mm'],
                           extent_mm=[round(float(x), 1) for x in np.ptp(v, axis=0)])
            rows.append(row)
    (args.output / 'gate_table.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    lines = ['| 标定 | 组 | camera_height_sd 总/仅位姿 (mm) | 接触阶段 | 迭代 | 接触阶段最低 z (mm) | 终网格最低 z | 足底点 z 最低 / 1% / 中位 (mm) | 足底点 |z|≤1 mm | 精拟合末次穿透 (mm) | 标记 |',
             '|---|---|---|---|---:|---:|---:|---|---:|---:|---|']
    for r in rows:
        flags = r.get('contact_flags')
        flag_text = '' if not flags else ' '.join(k for k, v in flags.items() if v and k != 'contact_fail')
        if r.get('optimizer_not_converged'):
            flag_text = ('optimizer_not_converged ' + flag_text).strip()
        message = (r.get('contact_message') or '')[:28]
        lines.append(f"| {r['source']} | {r['group']} | {r['camera_height_sd_total_mm']:.2f} / {r['camera_height_sd_pose_only_mm']:.2f} | "
                     f"{'成功' if r.get('contact_success') else '未收敛'}（{message}） | {r.get('contact_iterations', '')} | "
                     f"{r.get('contact_min_z_mm', float('nan')):.3f} | {r.get('final_min_z_mm', float('nan')):.3f} | "
                     f"{r.get('sole_z_min_mm', float('nan')):.2f} / {r.get('sole_z_p1_mm', float('nan')):.2f} / {r.get('sole_z_median_mm', float('nan')):.2f} | "
                     f"{100 * r.get('sole_fraction_within_1mm', float('nan')):.0f}% | {r.get('refit_last_max_penetration_mm', float('nan')):.3f} | {flag_text} |")
    (args.output / 'gate_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
