"""MVP on Foot3D: fit the FOCUS-O latents of every start the B4 file asks for, except the one already stored by ``h2_foot3d.py`` (GPU, short).

For every case of the B4 file (``foot3d/<case>``) the starts of ``starts_to_run`` are mapped to the chain names (``start_names_foot3d.json``); each start whose latents
are not in ``<h2>/focus/<case>`` (the start with the smallest TOC residual) is fitted alone with ``focus_multistart.py --force-start`` into ``<h2>/starts/<case>/<name>``.

    python scripts/run_with_memory_guard.py -- python scripts/mvp_prepare_foot3d_starts.py --h2 outputs/h2_foot3d --b4-file <mvp_direct_measurements.json> \
        --start-names <start_names_foot3d.json>
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvp_run_foot3d import chain_name, start_runtime  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--h2', type=Path, required=True)
    parser.add_argument('--b4-file', type=Path, required=True)
    parser.add_argument('--start-names', type=Path, required=True)
    args = parser.parse_args()
    h2 = args.h2.resolve()
    cases = json.loads(args.b4_file.read_text(encoding='utf-8'))['cases']
    names = json.loads(args.start_names.read_text(encoding='utf-8'))
    started = time.time()
    for key in sorted(k for k in cases if k.startswith('foot3d/')):
        case = key.split('/')[1]
        selected = json.loads((h2 / 'focus' / case / 'multistart.json').read_text(encoding='utf-8'))['selected']
        for start in cases[key]['starts_to_run']:
            old = chain_name(start, names[case])
            runtime = start_runtime(h2, case, old, selected, h2 / 'logs')
            print(f'{case} {start} ({old}): {runtime.relative_to(h2)}  {time.time() - started:.0f}s', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
