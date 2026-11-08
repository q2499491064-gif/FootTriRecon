"""Run the new-board detector over datasets/MarkA4photos-new (via manifest.json).

Writes, per image, a JSON observation and an overlay JPEG, plus a summary table
(``summary.json`` / ``summary.md``). Originals are only read.

    python scripts/detect_new_board_batch.py \
        --manifest D:/LQQ/FootTriRecon/datasets/MarkA4photos-new/manifest.json \
        --output outputs/b1_detect_YYYYMMDD
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reconstruction.marked_a4_v2 import detect_board, draw_observation, load_board_spec  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv, environment_stamp  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', nargs='*', default=None, help='restrict to these group ids')
    parser.add_argument('--no-overlay', action='store_true')
    parser.add_argument('--allow-other-opencv', action='store_true',
                        help='run with an OpenCV other than the pinned 4.10.0.84 (results then differ; for comparisons only)')
    args = parser.parse_args()
    check_opencv(strict=not args.allow_other_opencv)
    if args.output.exists():
        parser.error('output directory must not exist (fresh run)')
    args.output.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    root = args.manifest.parent
    spec = load_board_spec()
    rows = []
    for group in manifest['groups']:
        if args.groups and group['group_id'] not in args.groups:
            continue
        for view, record in group['views'].items():
            path = root / record['path']
            started = time.time()
            try:
                obs = detect_board(path, spec)
                error = None
            except Exception as exc:  # keep batch going; record the reason
                obs, error = None, f'{type(exc).__name__}: {exc}'
            name = group['group_id'].replace('/', '__') + f'__{view}'
            row = dict(group_id=group['group_id'], view=view, role=group['role'],
                       width=record['width'], height=record['height'],
                       seconds=round(time.time() - started, 2), error=error)
            if obs is not None:
                row.update(status=obs['status'], reason=obs['reason'],
                           n_markers=obs['n_markers'], n_saddles=obs['n_saddles'],
                           n_points=obs['n_points'], visible_diamonds=obs['visible_diamonds'],
                           markers_per_diamond=obs['markers_per_diamond'],
                           guided=obs['guided_marker_ids'], rms_px=obs['homography_rms_px'],
                           px_per_mm=obs['mean_px_per_mm'])
                (args.output / f'{name}.json').write_text(json.dumps(obs, indent=1), encoding='utf-8')
                if not args.no_overlay:
                    image = cv2.imread(str(path))
                    cv2.imwrite(str(args.output / f'{name}.jpg'), draw_observation(image, obs, 1600),
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
            else:
                row.update(status='error')
            rows.append(row)
            print(f"{row['group_id']:34s} {view:8s} {row['status']:12s} "
                  f"pts={row.get('n_points')} mk={row.get('n_markers')} sad={row.get('n_saddles')} "
                  f"dia={len(row.get('visible_diamonds') or [])} rms={row.get('rms_px')} {row['seconds']}s "
                  f"{row.get('reason') or error or ''}", flush=True)
    (args.output / 'summary.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    (args.output / 'environment.json').write_text(json.dumps(environment_stamp(), indent=1), encoding='utf-8')
    ok = [r for r in rows if r['status'] == 'ok']
    print(f'\nok {len(ok)}/{len(rows)} images')


if __name__ == '__main__':
    main()
