"""Read-only automatic/manual comparison; absent metrics stay empty, never zero."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import csv
import json
from pathlib import Path

METRICS = ('line_rms_px', 'toc_median_before_px', 'toc_median_after_px',
           'scale_relative_std', 'leave_one_view_out_max_relative_change',
           'contact_rms_mm', 'max_penetration_mm')
FIELDS = ('subject', 'line_source', 'status', 'accepted', *METRICS, 'reasons',
          'same_inputs_and_thresholds', 'result_path')


def _base_sources(result):
    # Manual annotation evidence is the only permitted difference in input files.
    ignored = {'top.npy', 'medial.npy', 'lateral.npy', 'annotation_metadata.json'}
    source = result.get('source', {})
    return {path: digest for path, digest in source.get('files', {}).items()
            if Path(path).name not in ignored}


def summarize(automatic_root, manual_root, output, subjects=None):
    automatic_root, manual_root, output = map(Path, (automatic_root, manual_root, output))
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite summary: {output}')
    subjects = subjects or [f'subject_real_{index:03d}' for index in range(1, 6)]
    rows = []
    for subject in subjects:
        results = {}
        for source, root in (('automatic', automatic_root), ('manual', manual_root)):
            path = root / subject / 'result.json'
            results[source] = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
        auto, manual = results['automatic'], results['manual']
        fair = ''
        if auto is not None and manual is not None:
            fair = bool(_base_sources(auto) and _base_sources(auto) == _base_sources(manual)
                        and auto.get('thresholds') is not None
                        and auto['thresholds'] == manual.get('thresholds')
                        and auto['source'].get('source_run') == manual['source'].get('source_run'))
        for source, root in (('automatic', automatic_root), ('manual', manual_root)):
            result = results[source]
            row = {name: '' for name in FIELDS}
            row.update(subject=subject, line_source=source, same_inputs_and_thresholds=fair,
                       result_path=str((root / subject / 'result.json').resolve()))
            if result is None:
                row.update(status='MISSING', reasons='["RESULT_NOT_AVAILABLE"]')
            else:
                row.update(status=result.get('SCALE_STATUS', result.get('status', 'UNKNOWN')),
                           accepted=result.get('SCALE_STATUS') == 'AVAILABLE',
                           reasons=json.dumps(result.get('reasons', []), ensure_ascii=False))
                for name in METRICS:
                    value = result.get(name)
                    row[name] = '' if value is None else (json.dumps(value) if isinstance(value, list) else value)
            rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--automatic-root', type=Path, default=Path('outputs/partial_a4_automatic'))
    parser.add_argument('--manual-root', type=Path, default=Path('outputs/partial_a4_manual'))
    parser.add_argument('--output', type=Path, default=Path('outputs/manual_a4_ablation_summary.csv'))
    args = parser.parse_args(argv)
    rows = summarize(args.automatic_root, args.manual_root, args.output)
    print(f'{len(rows)} comparison rows written to {args.output.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
