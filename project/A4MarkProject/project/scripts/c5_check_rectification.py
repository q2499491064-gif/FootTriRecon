"""C5 CPU check: new-board calibration -> FOCUS camera for every usable group (no network, no GPU).

For each group and calibration source (pooled / group) build the calibration structure, run the rectification of
``run_marked_a4_v2_reconstruction.prepare_rectification`` and report how well the FOCUS cameras re-project the measured
board points (``board_reprojection_rms_focus_px``) and the source-pixel RMS of the pose estimate.

    python scripts/c5_check_rectification.py --manifest <manifest.json> --b2 outputs/b2_calib_v2_rigid/groups.json \
        --pooled outputs/b2_calib_v2_rigid/pooled.json --b1-dir outputs/b1_detect_v2 --output outputs/c5_rect_check
"""
import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))
from reconstruction.marked_a4_v2_chain.calibration_adapter import (VIEWS, build_legacy_calibration,  # noqa: E402
                                                                   build_pooled_legacy_calibration)

reconstruction = importlib.import_module('run_marked_a4_v2_reconstruction')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--b2', type=Path, required=True)
    parser.add_argument('--pooled', type=Path, required=True)
    parser.add_argument('--b1-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', nargs='*', default=None)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    b2 = json.loads(args.b2.read_text(encoding='utf-8'))
    pooled = json.loads(args.pooled.read_text(encoding='utf-8'))
    rows = {}
    for group in manifest['groups']:
        gid = group['group_id']
        entry = b2.get(gid, {})
        if args.groups and gid not in args.groups:
            continue
        if group['split'] != 'dev' or not entry.get('selected'):
            continue
        source = args.output / gid.replace('/', '__') / 'frozen_input'      # views renamed to <view>.jpg (a raw file may be misspelt)
        source.mkdir(parents=True)
        for view in VIEWS:
            shutil.copy2(args.manifest.parent / group['views'][view]['path'], source / f'{view}.jpg')
        detections = {}
        try:
            for view in VIEWS:
                detections[view] = json.loads((args.b1_dir / (gid.replace('/', '__') + f'__{view}.json')).read_text(encoding='utf-8'))
            zoom_key = str(tuple(entry['digital_zoom']))
            variants = {'pooled': build_pooled_legacy_calibration(pooled[zoom_key]['fit'], entry, detections, source),
                        'group': build_legacy_calibration(entry, detections, source)}
        except Exception as exc:  # report and go on
            rows[gid] = dict(error=f'{type(exc).__name__}: {exc}')
            print(gid, rows[gid], flush=True)
            continue
        rows[gid] = dict(portrait_hypothesis=entry.get('portrait_hypothesis'), zoom=entry['digital_zoom'])
        for name, calibration in variants.items():
            work = args.output / gid.replace('/', '__') / name
            work.mkdir(parents=True)
            _, record = reconstruction.prepare_rectification(source, work, calibration)
            rows[gid][name] = dict(
                model=record['calibration_model'],
                focus_px={v: round(record['views'][v]['board_reprojection_rms_focus_px'], 3) for v in VIEWS},
                source_px={v: round(record['views'][v]['board_reprojection_rms_source_px'], 3) for v in VIEWS},
                fx=record['calibration']['K'][0][0])
            shutil.rmtree(work / 'rectified_input')           # images are not needed for the check
            shutil.rmtree(work / 'input')
        print(gid, json.dumps(rows[gid]), flush=True)
    (args.output / 'check.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
