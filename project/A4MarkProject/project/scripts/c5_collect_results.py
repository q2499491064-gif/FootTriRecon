"""C5: collect the finished runs into one folder for the private data repository (CPU).

Writes ``summary.json`` / ``summary.md`` (one record per run: calibration source, portrait hypothesis and ambiguous views,
registration starts and TOC residuals, hull fallback, contact QC flags, QC acceptance, bounding-box extents, mesh hash) and zips
with the final meshes (``candidate_mm.obj``: millimetres, world = A4 centre, x toward the paper's right, y toward the
paper's top, z out of the paper, sole near z = 0) of the locked runs, the own-group runs and the normal-term ablation.

    python scripts/c5_collect_results.py --runs outputs/c5 --output outputs/c5_collected
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def run_record(run, source):
    record = dict(source=source, group=run.name.replace('__', '/'))
    frozen = read_json(run / 'prediction_frozen.json')
    if frozen:
        record.update(selected_calibration=frozen['selected_model'], portrait_hypothesis=frozen['portrait_hypothesis'],
                      orientation_ambiguous_views=frozen['orientation_ambiguous_views'], registration=frozen['registration'])
    multistart = read_json(run / 'base/focus_runtime/multistart.json')
    if multistart:
        record.update(selected_start=multistart['selected'], footedness=multistart['footedness'],
                      toc_residual_px={k: round(v['toc_residual_px'], 2) for k, v in multistart['starts'].items()},
                      hull_fallback=multistart['hull_fallback'], hull_usable_views=multistart['prior']['usable_views'],
                      hull_min_views=multistart['prior']['hull_min_views'])
    camera = read_json(run / 'base/camera_estimate.json')
    if camera:
        record['board_reprojection_focus_px'] = {v: round(c['board_reprojection_rms_focus_px'], 3) for v, c in camera['views'].items()}
    for folder in ('contact', 'contact_gate_rejected'):
        contact = read_json(run / folder / 'result.json')
        if contact:
            qc = contact.get('contact_qc')
            if qc is not None:          # runs completed before the flags were separated: derive the same flags from the optimizer result
                qc = dict(qc, optimizer_not_converged=not contact.get('optimizer_success'),
                          contact_fail=bool(qc.get('penetration_fail')))
            record.update(contact_folder=folder, contact_optimizer_success=contact.get('optimizer_success'),
                          contact_optimizer_message=contact.get('optimizer_message'), contact_min_world_z_mm=contact.get('min_world_z_mm'),
                          contact_qc=qc)
            break
    qc = [json.loads(p.read_text(encoding='utf-8')) for p in (run / 'final/qc').glob('*.json')] if (run / 'final/qc').exists() else []
    record['qc_acceptance'] = [q['acceptance'] for q in qc if 'acceptance' in q]
    record['legacy_gate_rejected_then_completed'] = (run / 'contact_gate_rejected').exists()
    flags = read_json(run / 'final/c5_qc_flags.json')
    if flags:
        record['qc_flags'] = flags['flags']
        record['qc_info'] = flags['info']
        record['qc_values'] = flags['values']
    final = run / 'final/candidate_mm.obj'
    if final.exists():
        result = read_json(run / 'final/result.json')
        record.update(final_extent_mm_bbox=[round(x, 2) for x in result['diagnostic_extent_mm']], final_mesh_sha256=sha(final),
                      refit_last=result['history'][-1])
    variants = {}
    for variant in ('final_a20', 'final_all'):
        path = run / variant / 'result.json'
        if path.exists():
            result = read_json(path)
            variants[variant] = dict(extent_mm_bbox=[round(x, 2) for x in result['diagnostic_extent_mm']],
                                     normal_term=result['normal_term'], last=result['history'][-1], first=result['history'][0],
                                     mesh_sha256=sha(run / variant / 'candidate_mm.obj'))
    if variants:
        record['normal_term_variants'] = variants
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    records, zips = [], {}
    for source in ('locked', 'group'):
        zips[source] = zipfile.ZipFile(args.output / f'c5_{source}_final_meshes.zip', 'w', zipfile.ZIP_DEFLATED)
        for run in sorted(p for p in (args.runs / source).iterdir() if p.is_dir() and '_killed' not in p.name):
            record = run_record(run, source)
            records.append(record)
            if (run / 'final/candidate_mm.obj').exists():
                zips[source].write(run / 'final/candidate_mm.obj', f'c5_{source}/{run.name}/candidate_mm.obj')
        zips[source].close()
    ablation = zipfile.ZipFile(args.output / 'c5_locked_normal_term_meshes.zip', 'w', zipfile.ZIP_DEFLATED)
    for run in sorted(p for p in (args.runs / 'locked').iterdir() if p.is_dir() and '_killed' not in p.name):
        for variant in ('final_a20', 'final_all'):
            mesh = run / variant / 'candidate_mm.obj'
            if mesh.exists():
                ablation.write(mesh, f'c5_locked_{variant}/{run.name}/candidate_mm.obj')
    ablation.close()
    (args.output / 'summary.json').write_text(json.dumps(records, indent=1), encoding='utf-8')
    lines = ['| 标定 | 组 | 选中起点 | TOC 残差 官方 / 先验0 / 先验1 (px) | 外壳回退 | 接触标记 | 包围盒 x/y/z (mm) |', '|---|---|---|---|---|---|---|']
    for r in records:
        residual = r.get('toc_residual_px', {})
        flags = r.get('contact_qc') or {}
        flag_text = ' '.join(r.get('qc_flags', []))
        lines.append(f"| {r['source']} | {r['group']} | {r.get('selected_start', '')} | "
                     f"{residual.get('official', '')} / {residual.get('prior_flip0', '')} / {residual.get('prior_flip1', '')} | "
                     f"{'是' if r.get('hull_fallback') else '否'} | {flag_text} | {r.get('final_extent_mm_bbox', '')} |")
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
